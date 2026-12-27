"""Funding-aware EUR/USD European call hedging simulator and cash reconciliation ledger."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from engine.config import NOTIONAL_EUR, RECON_TOL_USD
from engine.pricing import days_to_tau, gk_call_price_and_greeks

# Policy signature: (deviation, tau_frac, rate_gap_pct, cost_bps, gk_delta, step, total_steps) -> target_hedge_ratio
PolicyFn = Callable[[float, float, float, float, float, int, int], float]


@dataclass(frozen=True)
class HedgePathData:
    """One self-contained hedging path (either real historical window or simulated path)."""

    path_id: str
    source_type: str  # "historical" or "simulated"
    dates: tuple[str, ...]  # length T + 1 (t = 0 .. T)
    spots: tuple[float, ...]  # length T + 1 (USD per EUR)
    cal_days_step: tuple[
        int | float, ...
    ]  # length T + 1; index 0 unused (0), t>=1 is days from t-1 to t
    # Strictly lagged observable rates at decision date t (percent p.a.)
    r_eur_avail_pct: tuple[float, ...]
    r_usd_avail_pct: tuple[float, ...]
    # Ex-post overnight accrual rates held over interval [t-1, t) (percent p.a.); index t>=1 used
    r_eur_accrual_pct: tuple[float, ...]
    r_usd_accrual_pct: tuple[float, ...]
    # Fixed pricing/hedging volatility set strictly at t=0 (no future leakage)
    sigma_0: float
    # ATM strike set at t=0
    strike: float
    notional_eur: float = NOTIONAL_EUR
    estr_avail_dates: tuple[str, ...] = ()
    effr_avail_dates: tuple[str, ...] = ()
    label: str = ""
    split: str = ""


@dataclass(frozen=True)
class StepRecord:
    step: int
    date: str
    spot: float
    tau_days: float
    gk_delta: float
    prev_hedge_ratio: float
    target_hedge_ratio: float
    trade_eur: float
    trade_notional_usd: float
    tx_cost_usd: float
    usd_funding_usd: float
    eur_funding_eur: float
    eur_funding_usd: float
    option_mark_usd: float
    cash_balance_usd: float
    hedge_value_usd: float
    mtm_pnl_usd: float
    action_label: str
    rate_gap_pct: float
    r_eur_avail_pct: float
    r_usd_avail_pct: float


@dataclass(frozen=True)
class HedgeResult:
    path_id: str
    policy: str
    cost_bps: float
    notional_eur: float
    strike: float
    sigma_0: float
    premium_received_usd: float
    payoff_settled_usd: float
    spot_trading_pnl_usd: float
    usd_funding_total_usd: float
    eur_funding_total_usd: float
    tx_cost_total_usd: float
    net_pnl_usd: float
    reconciled_pnl_usd: float
    recon_residual_usd: float
    turnover_pct: float
    rebalance_count: int
    max_abs_delta_gap: float
    mean_abs_delta_gap: float
    steps: tuple[StepRecord, ...]


def make_daily_gk_policy() -> PolicyFn:
    """Daily Garman-Kohlhagen delta benchmark (always rebalances to exact spot delta)."""

    def _policy(
        deviation: float,
        tau_frac: float,
        rate_gap_pct: float,
        cost_bps: float,
        gk_delta: float,
        step: int,
        total_steps: int,
    ) -> float:
        return gk_delta

    return _policy


def make_band_policy(band_half_width: float) -> PolicyFn:
    """No-trade band benchmark: hold if |h_prev - delta_gk| <= band, else rebalance to delta_gk."""
    if band_half_width < 0.0:
        raise ValueError("Band half-width must be non-negative")

    def _policy(
        deviation: float,
        tau_frac: float,
        rate_gap_pct: float,
        cost_bps: float,
        gk_delta: float,
        step: int,
        total_steps: int,
    ) -> float:
        if step == 0:
            return gk_delta
        if abs(deviation) <= band_half_width:
            return gk_delta + deviation
        return gk_delta

    return _policy


def simulate_hedge_path(
    path: HedgePathData,
    policy_name: str,
    policy_fn: PolicyFn,
    cost_bps: float,
    record_steps: bool = True,
) -> HedgeResult:
    """Simulate a short European call hedge with dual-leg funding and exact cash reconciliation.

    Accounting identity checked on every run:
      net_pnl_usd == premium_received_usd
                   + sum_{t=0}^{T-1} h_t * (S_{t+1} - S_t)
                   + sum_{t=1}^{T} usd_funding_t
                   + sum_{t=1}^{T} eur_funding_usd_t
                   - sum_{t=0}^{T} tx_cost_t
                   - payoff_settled_usd
    """
    if cost_bps < 0.0:
        raise ValueError(f"cost_bps must be >= 0; got {cost_bps}")

    n_steps = len(path.spots) - 1
    if n_steps < 1:
        raise ValueError("Path must contain at least 2 observations (t=0 and expiry)")

    notional = path.notional_eur
    cost_rate = cost_bps / 10_000.0

    # Compute remaining calendar days at each step backward from expiry
    rem_days = [0.0] * (n_steps + 1)
    for t in range(n_steps - 1, -1, -1):
        rem_days[t] = rem_days[t + 1] + float(path.cal_days_step[t + 1])
    total_cal_days = max(rem_days[0], 1e-9)

    # Inception option sale (simulated Garman-Kohlhagen mark using lagged rates and sigma_0)
    c0_per_eur, d0, _ = gk_call_price_and_greeks(
        spot=path.spots[0],
        strike=path.strike,
        tau=days_to_tau(rem_days[0]),
        r_usd_decimal=path.r_usd_avail_pct[0] / 100.0,
        r_eur_decimal=path.r_eur_avail_pct[0] / 100.0,
        sigma=path.sigma_0,
    )
    premium_received = c0_per_eur * notional

    cash_usd = premium_received
    h_eur = 0.0
    usd_funding_total = 0.0
    eur_funding_total = 0.0
    tx_cost_total = 0.0
    spot_trading_pnl = 0.0
    abs_traded_eur = 0.0
    rebalance_count = 0
    delta_gaps: list[float] = []
    step_records: list[StepRecord] = []

    for t in range(n_steps):
        spot = path.spots[t]
        r_usd_avail = path.r_usd_avail_pct[t]
        r_eur_avail = path.r_eur_avail_pct[t]
        gap_pct = r_usd_avail - r_eur_avail
        tau_t = days_to_tau(rem_days[t])
        tau_frac = rem_days[t] / total_cal_days

        if t == 0:
            usd_fund = 0.0
            eur_fund_eur = 0.0
            eur_fund_usd = 0.0
            c_per_eur, gk_delta = c0_per_eur, d0
        else:
            dt_days = float(path.cal_days_step[t])
            # Accrual uses realized overnight rates for interval [t-1, t)
            r_usd_acc = path.r_usd_accrual_pct[t - 1] / 100.0
            r_eur_acc = path.r_eur_accrual_pct[t - 1] / 100.0
            usd_fund = cash_usd * r_usd_acc * (dt_days / 360.0)
            eur_fund_eur = h_eur * r_eur_acc * (dt_days / 360.0)
            eur_fund_usd = eur_fund_eur * spot
            cash_usd += usd_fund + eur_fund_usd
            usd_funding_total += usd_fund
            eur_funding_total += eur_fund_usd
            spot_trading_pnl += h_eur * (spot - path.spots[t - 1])

            c_per_eur, gk_delta, _ = gk_call_price_and_greeks(
                spot=spot,
                strike=path.strike,
                tau=tau_t,
                r_usd_decimal=r_usd_avail / 100.0,
                r_eur_decimal=r_eur_avail / 100.0,
                sigma=path.sigma_0,
            )

        prev_ratio = h_eur / notional
        deviation = prev_ratio - gk_delta
        target_ratio = float(
            np.clip(
                policy_fn(deviation, tau_frac, gap_pct, cost_bps, gk_delta, t, n_steps),
                0.0,
                1.0,
            )
        )
        new_h_eur = target_ratio * notional
        trade_eur = new_h_eur - h_eur
        trade_notional_usd = abs(trade_eur) * spot
        tx_cost = trade_notional_usd * cost_rate

        if abs(trade_eur) > 1e-6:
            rebalance_count += 1
            action_label = "buy_eur" if trade_eur > 0 else "sell_eur"
        else:
            action_label = "hold"

        cash_usd -= trade_eur * spot + tx_cost
        tx_cost_total += tx_cost
        abs_traded_eur += abs(trade_eur)
        h_eur = new_h_eur
        delta_gaps.append(abs(target_ratio - gk_delta))

        option_mark_usd = c_per_eur * notional
        hedge_value_usd = h_eur * spot
        mtm_pnl_usd = cash_usd + hedge_value_usd - option_mark_usd

        if record_steps:
            step_records.append(
                StepRecord(
                    step=t,
                    date=path.dates[t],
                    spot=spot,
                    tau_days=rem_days[t],
                    gk_delta=gk_delta,
                    prev_hedge_ratio=prev_ratio,
                    target_hedge_ratio=target_ratio,
                    trade_eur=trade_eur,
                    trade_notional_usd=trade_notional_usd,
                    tx_cost_usd=tx_cost,
                    usd_funding_usd=usd_fund,
                    eur_funding_eur=eur_fund_eur,
                    eur_funding_usd=eur_fund_usd,
                    option_mark_usd=option_mark_usd,
                    cash_balance_usd=cash_usd,
                    hedge_value_usd=hedge_value_usd,
                    mtm_pnl_usd=mtm_pnl_usd,
                    action_label=action_label,
                    rate_gap_pct=gap_pct,
                    r_eur_avail_pct=r_eur_avail,
                    r_usd_avail_pct=r_usd_avail,
                )
            )

    # Expiry step t = T: final funding, unwind hedge, settle European call payoff
    spot_T = path.spots[n_steps]
    dt_days_T = float(path.cal_days_step[n_steps])
    r_usd_acc_T = path.r_usd_accrual_pct[n_steps - 1] / 100.0
    r_eur_acc_T = path.r_eur_accrual_pct[n_steps - 1] / 100.0
    usd_fund_T = cash_usd * r_usd_acc_T * (dt_days_T / 360.0)
    eur_fund_eur_T = h_eur * r_eur_acc_T * (dt_days_T / 360.0)
    eur_fund_usd_T = eur_fund_eur_T * spot_T
    cash_usd += usd_fund_T + eur_fund_usd_T
    usd_funding_total += usd_fund_T
    eur_funding_total += eur_fund_usd_T
    spot_trading_pnl += h_eur * (spot_T - path.spots[n_steps - 1])

    prev_ratio_T = h_eur / notional
    trade_eur_T = -h_eur
    trade_notional_T = abs(trade_eur_T) * spot_T
    tx_cost_T = trade_notional_T * cost_rate
    cash_usd -= trade_eur_T * spot_T + tx_cost_T
    tx_cost_total += tx_cost_T
    abs_traded_eur += abs(trade_eur_T)
    h_eur = 0.0

    payoff_usd = notional * max(spot_T - path.strike, 0.0)
    cash_usd -= payoff_usd

    reconciled_pnl = (
        premium_received
        + spot_trading_pnl
        + usd_funding_total
        + eur_funding_total
        - tx_cost_total
        - payoff_usd
    )
    recon_residual = cash_usd - reconciled_pnl
    if abs(recon_residual) > RECON_TOL_USD:
        raise AssertionError(
            f"Cash reconciliation failed on {path.path_id}/{policy_name}: residual={recon_residual:.6e} USD"
        )

    if record_steps:
        step_records.append(
            StepRecord(
                step=n_steps,
                date=path.dates[n_steps],
                spot=spot_T,
                tau_days=0.0,
                gk_delta=1.0 if spot_T > path.strike else 0.0,
                prev_hedge_ratio=prev_ratio_T,
                target_hedge_ratio=0.0,
                trade_eur=trade_eur_T,
                trade_notional_usd=trade_notional_T,
                tx_cost_usd=tx_cost_T,
                usd_funding_usd=usd_fund_T,
                eur_funding_eur=eur_fund_eur_T,
                eur_funding_usd=eur_fund_usd_T,
                option_mark_usd=payoff_usd,
                cash_balance_usd=cash_usd,
                hedge_value_usd=0.0,
                mtm_pnl_usd=cash_usd,
                action_label="unwind_settle",
                rate_gap_pct=path.r_usd_avail_pct[n_steps] - path.r_eur_avail_pct[n_steps],
                r_eur_avail_pct=path.r_eur_avail_pct[n_steps],
                r_usd_avail_pct=path.r_usd_avail_pct[n_steps],
            )
        )

    return HedgeResult(
        path_id=path.path_id,
        policy=policy_name,
        cost_bps=cost_bps,
        notional_eur=notional,
        strike=path.strike,
        sigma_0=path.sigma_0,
        premium_received_usd=premium_received,
        payoff_settled_usd=payoff_usd,
        spot_trading_pnl_usd=spot_trading_pnl,
        usd_funding_total_usd=usd_funding_total,
        eur_funding_total_usd=eur_funding_total,
        tx_cost_total_usd=tx_cost_total,
        net_pnl_usd=cash_usd,
        reconciled_pnl_usd=reconciled_pnl,
        recon_residual_usd=recon_residual,
        turnover_pct=100.0 * abs_traded_eur / notional,
        rebalance_count=rebalance_count,
        max_abs_delta_gap=max(delta_gaps) if delta_gaps else 0.0,
        mean_abs_delta_gap=float(np.mean(delta_gaps)) if delta_gaps else 0.0,
        steps=tuple(step_records),
    )


def summarize_results(results: list[HedgeResult]) -> dict[str, float | int]:
    """Compute aggregate metrics across matched paths: mean, std, RMSE, MAE, worst 5% CVaR, turnover."""
    if not results:
        raise ValueError("Cannot summarize empty results list")
    pnls = np.asarray([r.net_pnl_usd for r in results], dtype=np.float64)
    turnovers = np.asarray([r.turnover_pct for r in results], dtype=np.float64)
    tx_costs = np.asarray([r.tx_cost_total_usd for r in results], dtype=np.float64)
    rebalances = np.asarray([r.rebalance_count for r in results], dtype=np.float64)
    usd_fund = np.asarray([r.usd_funding_total_usd for r in results], dtype=np.float64)
    eur_fund = np.asarray([r.eur_funding_total_usd for r in results], dtype=np.float64)
    max_resid = max(abs(r.recon_residual_usd) for r in results)

    # Worst 5% tail (Expected Shortfall / CVaR 5% of net P&L; lower = worse loss)
    q05_idx = max(1, int(math.ceil(0.05 * len(pnls))))
    sorted_pnls = np.sort(pnls)
    cvar_5_pnl = float(np.mean(sorted_pnls[:q05_idx]))
    p05_pnl = float(np.percentile(pnls, 5))

    return {
        "n_paths": len(results),
        "mean_net_pnl_usd": float(np.mean(pnls)),
        "median_net_pnl_usd": float(np.median(pnls)),
        "std_net_pnl_usd": float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0,
        "mae_error_usd": float(np.mean(np.abs(pnls))),
        "rmse_error_usd": float(math.sqrt(np.mean(pnls * pnls))),
        "p05_net_pnl_usd": p05_pnl,
        "cvar_5_net_pnl_usd": cvar_5_pnl,
        "worst_net_pnl_usd": float(np.min(pnls)),
        "best_net_pnl_usd": float(np.max(pnls)),
        "mean_turnover_pct": float(np.mean(turnovers)),
        "mean_tx_cost_usd": float(np.mean(tx_costs)),
        "mean_rebalance_count": float(np.mean(rebalances)),
        "mean_usd_funding_usd": float(np.mean(usd_fund)),
        "mean_eur_funding_usd": float(np.mean(eur_fund)),
        "max_recon_residual_usd": float(max_resid),
    }
