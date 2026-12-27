"""Public analytical contract: catalog() and analyze(params) with zero I/O or training per call."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

import numpy as np

from engine.config import (
    DEFAULT_PARAMS,
    ECB_EXR_BASE_URL,
    EVAL_SEED,
    HISTORICAL_WINDOWS,
    MANIFEST_PATH,
    N_EVAL_PATHS,
    NOTIONAL_EUR,
    OPTION_HORIZON_STEPS,
    RATE_GAP_EDGES,
)
from engine.data import MarketRow, load_market_series
from engine.ledger import (
    HedgePathData,
    HedgeResult,
    make_band_policy,
    make_daily_gk_policy,
    simulate_hedge_path,
    summarize_results,
)
from engine.rl import TrainedQPolicy, load_q_policy
from engine.simulate import (
    build_named_historical_windows,
    build_rolling_oos_windows,
    calibrate_from_train,
    generate_simulated_paths,
)


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    """Load committed offline artifacts once per process."""
    rows: list[MarketRow] = load_market_series()
    policy: TrainedQPolicy = load_q_policy()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    calibration = calibrate_from_train(rows)
    sim_paths = generate_simulated_paths(calibration, n_paths=N_EVAL_PATHS, seed=EVAL_SEED)
    named_windows = build_named_historical_windows(rows)
    rolling_oos = build_rolling_oos_windows(rows, stride=5)
    return {
        "rows": rows,
        "policy": policy,
        "q_fn": policy.make_policy_fn(),
        "gk_fn": make_daily_gk_policy(),
        "manifest": manifest,
        "calibration": calibration,
        "sim_paths": sim_paths,
        "named_windows": named_windows,
        "rolling_oos": rolling_oos,
    }


def _finite(val: float, digits: int = 2) -> float:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite analytical result detected: {val}")
    return round(float(val), digits)


def _is_real_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _validate_and_normalize_params(params: dict[str, Any] | None) -> dict[str, Any]:
    if params is None:
        raw: dict[str, Any] = {}
    elif isinstance(params, dict):
        raw = dict(params)
    else:
        raise ValueError("params must be a dict or None")

    merged = {**DEFAULT_PARAMS, **raw}

    valid_scenarios = {"sim_oos", "hist_all_oos", *HISTORICAL_WINDOWS.keys()}
    scenario = merged["scenario"]
    if not isinstance(scenario, str) or scenario not in valid_scenarios:
        raise ValueError(
            f"Invalid scenario {scenario!r}; expected one of {sorted(valid_scenarios)}"
        )

    baseline = merged["baseline"]
    if not isinstance(baseline, str) or baseline not in {"gk_delta", "band"}:
        raise ValueError(f"Invalid baseline {baseline!r}; expected 'gk_delta' or 'band'")

    cost_bps = merged["cost_bps"]
    if not _is_real_number(cost_bps) or not math.isfinite(float(cost_bps)):
        raise ValueError(f"cost_bps must be a finite number; got {cost_bps!r}")
    cost_bps_f = float(cost_bps)
    if cost_bps_f < 0.0 or cost_bps_f > 15.0:
        raise ValueError(f"cost_bps must be between 0 and 15; got {cost_bps_f}")

    band_pct = merged["band_pct"]
    if not _is_real_number(band_pct) or not math.isfinite(float(band_pct)):
        raise ValueError(f"band_pct must be a finite number; got {band_pct!r}")
    band_pct_f = float(band_pct)
    if band_pct_f < 1.0 or band_pct_f > 25.0:
        raise ValueError(f"band_pct must be between 1 and 25; got {band_pct_f}")

    path_idx = merged["path_index"]
    if (
        isinstance(path_idx, bool)
        or not isinstance(path_idx, (int, float))
        or not math.isfinite(float(path_idx))
        or float(path_idx) != int(path_idx)
    ):
        raise ValueError(f"path_index must be an integer; got {path_idx!r}")
    path_idx_i = int(path_idx)
    if path_idx_i < 0 or path_idx_i >= N_EVAL_PATHS:
        raise ValueError(f"path_index must be between 0 and {N_EVAL_PATHS - 1}; got {path_idx_i}")

    return {
        "scenario": scenario,
        "cost_bps": cost_bps_f,
        "band_pct": band_pct_f,
        "baseline": baseline,
        "path_index": path_idx_i,
    }


def _unhedged_pnl(path: HedgePathData) -> float:
    """Short European call with zero FX hedge, holding premium in USD cash earning EFFR."""
    from engine.pricing import days_to_tau, gk_call_price_and_greeks

    n_steps = len(path.spots) - 1
    rem_days = sum(float(path.cal_days_step[t]) for t in range(1, n_steps + 1))
    c0, _, _ = gk_call_price_and_greeks(
        spot=path.spots[0],
        strike=path.strike,
        tau=days_to_tau(rem_days),
        r_usd_decimal=path.r_usd_avail_pct[0] / 100.0,
        r_eur_decimal=path.r_eur_avail_pct[0] / 100.0,
        sigma=path.sigma_0,
    )
    cash = c0 * path.notional_eur
    for t in range(1, n_steps + 1):
        cash *= 1.0 + (path.r_usd_accrual_pct[t - 1] / 100.0) * (
            float(path.cal_days_step[t]) / 360.0
        )
    payoff = path.notional_eur * max(path.spots[-1] - path.strike, 0.0)
    return cash - payoff


def _summarize_by_rate_regime(
    paths: list[HedgePathData],
    q_results: list[HedgeResult],
    b_results: list[HedgeResult],
) -> list[dict[str, Any]]:
    buckets: dict[str, list[tuple[HedgeResult, HedgeResult]]] = {"low": [], "mid": [], "high": []}
    labels = {
        "low": f"Low (< {RATE_GAP_EDGES[0]:.2f} pp)",
        "mid": f"Mid ({RATE_GAP_EDGES[0]:.2f}-{RATE_GAP_EDGES[1]:.2f} pp)",
        "high": f"High (>= {RATE_GAP_EDGES[1]:.2f} pp)",
    }
    for p, qr, br in zip(paths, q_results, b_results, strict=True):
        gap = p.r_usd_avail_pct[0] - p.r_eur_avail_pct[0]
        if gap < RATE_GAP_EDGES[0]:
            k = "low"
        elif gap < RATE_GAP_EDGES[1]:
            k = "mid"
        else:
            k = "high"
        buckets[k].append((qr, br))

    out: list[dict[str, Any]] = []
    for k in ("low", "mid", "high"):
        pairs = buckets[k]
        if not pairs:
            continue
        qs = [x[0] for x in pairs]
        bs = [x[1] for x in pairs]
        sq = summarize_results(qs)
        sb = summarize_results(bs)
        out.append(
            {
                "regime": k,
                "label": labels[k],
                "paths": len(pairs),
                "q_mean_pnl_usd": _finite(float(sq["mean_net_pnl_usd"])),
                "baseline_mean_pnl_usd": _finite(float(sb["mean_net_pnl_usd"])),
                "q_cvar_5_usd": _finite(float(sq["cvar_5_net_pnl_usd"])),
                "baseline_cvar_5_usd": _finite(float(sb["cvar_5_net_pnl_usd"])),
                "q_turnover_pct": _finite(float(sq["mean_turnover_pct"]), 1),
                "baseline_turnover_pct": _finite(float(sb["mean_turnover_pct"]), 1),
            }
        )
    return out


def _reconciliation_dict(res: HedgeResult) -> dict[str, float]:
    return {
        "premium_received_usd": _finite(res.premium_received_usd),
        "spot_trading_pnl_usd": _finite(res.spot_trading_pnl_usd),
        "usd_funding_total_usd": _finite(res.usd_funding_total_usd),
        "eur_funding_total_usd": _finite(res.eur_funding_total_usd),
        "tx_cost_total_usd": _finite(-res.tx_cost_total_usd),
        "payoff_settled_usd": _finite(-res.payoff_settled_usd),
        "net_pnl_usd": _finite(res.net_pnl_usd),
        "reconciled_pnl_usd": _finite(res.reconciled_pnl_usd),
        "recon_residual_usd": _finite(res.recon_residual_usd, 6),
    }


def _round_summary(summary: dict[str, float | int]) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for k, v in summary.items():
        if isinstance(v, int):
            out[k] = v
        elif "residual" in k:
            out[k] = _finite(float(v), 6)
        elif "turnover" in k or "rebalance" in k:
            out[k] = _finite(float(v), 2)
        else:
            out[k] = _finite(float(v), 2)
    return out


def catalog() -> dict[str, Any]:
    """Return service catalog metadata and typed controls."""
    bundle = _load_bundle()
    manifest = bundle["manifest"]
    span = manifest["snapshot_span"]
    first_date = span["first_date"]
    last_date = span["last_date"]
    aligned_rows = span["aligned_rows"]
    rolling_count = len(bundle["rolling_oos"])

    scenario_options = [
        {"value": "sim_oos", "label": f"Simulated OOS ({N_EVAL_PATHS} matched paths)"},
        {"value": "hist_all_oos", "label": f"Historical OOS ({rolling_count} rolling 30d windows)"},
        *[{"value": k, "label": str(spec["label"])} for k, spec in HISTORICAL_WINDOWS.items()],
    ]

    return {
        "title": "Hedge Clock",
        "description": (
            f"Cost-aware and funding-aware tabular Q-learning vs daily Garman-Kohlhagen delta and "
            f"band hedging on a simulated EUR 1M European call, grounded in real ECB EXR, €STR, and "
            f"NY Fed EFFR series ({first_date} to {last_date}, {aligned_rows} aligned ECB business days)."
        ),
        "source": (
            f"ECB Data Portal (EXR.D.USD.EUR.SP00.A, EST.B.EU000A2X2A25.WT) & NY Fed Markets API "
            f"(EFFR), {first_date} to {last_date}; simulated FX option prices and fills"
        ),
        "source_url": ECB_EXR_BASE_URL,
        "snapshot": (
            f"Real rates & FX {first_date} to {last_date} (train <= {span['train_end_date']}, "
            f"held-out >= {span['oos_start_date']}), built {manifest['built_utc']}"
        ),
        "methods": [
            "Publication-lag discipline: decision-time €STR and EFFR inputs strictly use the latest observation date before trade date t (T+1 availability).",
            "Option model: simulated EUR/USD ATM European call (EUR 1,000,000 notional, 30 trading days) priced with Garman-Kohlhagen using trailing 20-day realized vol set at t=0. Not live option quotes.",
            "Dual-leg funding: ACT/360 overnight interest accrues on USD cash (EFFR) and EUR spot hedge (EUR €STR swept to USD at spot), reconciling exact net P&L to < 0.0001 USD.",
            "RL policy: genuine tabular cost-aware Q-learning trained offline on 40,000 simulated episodes calibrated strictly to data <= 2023-12-29 with mean-variance step reward and fractional-gap actions.",
            "Matched comparison: Q-learning vs daily Garman-Kohlhagen delta and user-width delta band on identical held-out simulated paths and historical rolling/event windows.",
        ],
        "controls": [
            {
                "key": "scenario",
                "label": "Evaluation Scenario",
                "type": "select",
                "default": DEFAULT_PARAMS["scenario"],
                "options": scenario_options,
            },
            {
                "key": "cost_bps",
                "label": "Transaction Cost (one-way)",
                "type": "range",
                "default": DEFAULT_PARAMS["cost_bps"],
                "min": 0.0,
                "max": 15.0,
                "step": 0.5,
                "unit": "bps",
            },
            {
                "key": "band_pct",
                "label": "Delta Band Half-Width",
                "type": "range",
                "default": DEFAULT_PARAMS["band_pct"],
                "min": 1.0,
                "max": 25.0,
                "step": 1.0,
                "unit": "%",
            },
            {
                "key": "baseline",
                "label": "Comparison Baseline",
                "type": "select",
                "default": DEFAULT_PARAMS["baseline"],
                "options": [
                    {"value": "gk_delta", "label": "Daily GK Delta"},
                    {"value": "band", "label": "Delta Band Policy"},
                ],
            },
            {
                "key": "path_index",
                "label": "Matched Path / Window Index",
                "type": "range",
                "default": DEFAULT_PARAMS["path_index"],
                "min": 0,
                "max": N_EVAL_PATHS - 1,
                "step": 1,
                "unit": "idx",
            },
        ],
    }


def analyze(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run funding-aware hedge evaluation and return contract-compliant JSON-safe payload."""
    cfg = _validate_and_normalize_params(params)
    bundle = _load_bundle()

    scenario: str = cfg["scenario"]
    cost_bps: float = cfg["cost_bps"]
    band_pct: float = cfg["band_pct"]
    band_half = band_pct / 100.0
    baseline_key: str = cfg["baseline"]
    path_index: int = cfg["path_index"]

    q_fn = bundle["q_fn"]
    gk_fn = bundle["gk_fn"]
    band_fn = make_band_policy(band_half)
    band_label = f"Delta Band ({band_pct:.0f}%)"
    baseline_label = "Daily GK Delta" if baseline_key == "gk_delta" else band_label

    note_parts = [
        f"EUR {NOTIONAL_EUR:,.0f} simulated ATM European call (30 trading days, Garman-Kohlhagen; not live option quotes).",
        "Strict prior-date lag (< t) on €STR/EFFR policy inputs; ACT/360 funding on both legs.",
        f"Cost: {cost_bps:.1f} bps one-way; band: ±{band_pct:.0f}%.",
    ]

    if scenario == "sim_oos":
        paths: list[HedgePathData] = bundle["sim_paths"]
        selected_idx = path_index
        is_aggregate = True
        mode_desc = f"Aggregated over {len(paths)} matched held-out simulated paths"
    elif scenario == "hist_all_oos":
        paths = bundle["rolling_oos"]
        selected_idx = min(path_index, len(paths) - 1)
        if path_index >= len(paths):
            note_parts.append(
                f"path_index {path_index} clamped to {selected_idx} ({len(paths)} historical OOS windows available)."
            )
        is_aggregate = True
        mode_desc = f"Aggregated over {len(paths)} rolling held-out historical windows"
    else:
        paths = [bundle["named_windows"][scenario]]
        selected_idx = 0
        if path_index != 0:
            note_parts.append(
                f"Single event window selected; path_index {path_index} displays this window."
            )
        is_aggregate = False
        mode_desc = f"Single historical window ({paths[0].dates[0]} to {paths[0].dates[-1]})"

    selected_path = paths[selected_idx]

    # Run all three policies across the matched evaluation set (fast, deterministic)
    q_results = [
        simulate_hedge_path(p, "q_learning", q_fn, cost_bps, record_steps=(i == selected_idx))
        for i, p in enumerate(paths)
    ]
    gk_results = [
        simulate_hedge_path(
            p,
            "gk_delta",
            gk_fn,
            cost_bps,
            record_steps=(i == selected_idx and baseline_key == "gk_delta"),
        )
        for i, p in enumerate(paths)
    ]
    band_results = [
        simulate_hedge_path(
            p,
            "band",
            band_fn,
            cost_bps,
            record_steps=(i == selected_idx and baseline_key == "band"),
        )
        for i, p in enumerate(paths)
    ]
    unhedged_pnls = [_unhedged_pnl(p) for p in paths]

    q_summary = summarize_results(q_results)
    gk_summary = summarize_results(gk_results)
    band_summary = summarize_results(band_results)
    base_summary = gk_summary if baseline_key == "gk_delta" else band_summary
    base_results = gk_results if baseline_key == "gk_delta" else band_results

    q_sel = q_results[selected_idx]
    base_sel = base_results[selected_idx]

    # Build the 4 required KPI metrics
    if is_aggregate:
        pnl_diff = float(q_summary["mean_net_pnl_usd"]) - float(base_summary["mean_net_pnl_usd"])
        cvar_diff = float(q_summary["cvar_5_net_pnl_usd"]) - float(
            base_summary["cvar_5_net_pnl_usd"]
        )
        turn_diff = float(q_summary["mean_turnover_pct"]) - float(base_summary["mean_turnover_pct"])
        net_carry = float(q_summary["mean_usd_funding_usd"]) + float(
            q_summary["mean_eur_funding_usd"]
        )
        metrics = [
            {
                "label": "Mean Net P&L",
                "value": _finite(float(q_summary["mean_net_pnl_usd"])),
                "unit": "USD",
                "detail": (
                    f"{pnl_diff:+,.0f} USD vs {baseline_label} "
                    f"({float(base_summary['mean_net_pnl_usd']):+,.0f} USD); "
                    f"median {float(q_summary['median_net_pnl_usd']):+,.0f} USD"
                ),
            },
            {
                "label": "Worst 5% Tail (CVaR)",
                "value": _finite(float(q_summary["cvar_5_net_pnl_usd"])),
                "unit": "USD",
                "detail": (
                    f"{cvar_diff:+,.0f} USD vs {baseline_label} "
                    f"({float(base_summary['cvar_5_net_pnl_usd']):+,.0f} USD); "
                    f"MAE {float(q_summary['mae_error_usd']):,.0f} USD"
                ),
            },
            {
                "label": "Mean Turnover",
                "value": _finite(float(q_summary["mean_turnover_pct"]), 1),
                "unit": "%",
                "detail": (
                    f"{turn_diff:+.1f} pp vs {baseline_label} "
                    f"({float(base_summary['mean_turnover_pct']):.1f}%); "
                    f"{float(q_summary['mean_rebalance_count']):.1f} trades, "
                    f"avg fee {float(q_summary['mean_tx_cost_usd']):,.0f} USD"
                ),
            },
            {
                "label": "Net Funding Carry",
                "value": _finite(net_carry),
                "unit": "USD",
                "detail": (
                    f"USD leg {float(q_summary['mean_usd_funding_usd']):+,.0f} USD, "
                    f"EUR leg {float(q_summary['mean_eur_funding_usd']):+,.0f} USD; "
                    f"max recon err {float(q_summary['max_recon_residual_usd']):.6f} USD"
                ),
            },
        ]
    else:
        pnl_diff = q_sel.net_pnl_usd - base_sel.net_pnl_usd
        err_diff = abs(q_sel.net_pnl_usd) - abs(base_sel.net_pnl_usd)
        turn_diff = q_sel.turnover_pct - base_sel.turnover_pct
        net_carry = q_sel.usd_funding_total_usd + q_sel.eur_funding_total_usd
        metrics = [
            {
                "label": "Net Hedge P&L",
                "value": _finite(q_sel.net_pnl_usd),
                "unit": "USD",
                "detail": (
                    f"{pnl_diff:+,.0f} USD vs {baseline_label} ({base_sel.net_pnl_usd:+,.0f} USD); "
                    f"unhedged {unhedged_pnls[0]:+,.0f} USD"
                ),
            },
            {
                "label": "Abs Hedge Error",
                "value": _finite(abs(q_sel.net_pnl_usd)),
                "unit": "USD",
                "detail": (
                    f"{err_diff:+,.0f} USD vs {baseline_label} ({abs(base_sel.net_pnl_usd):,.0f} USD); "
                    f"spot vol at t=0 {selected_path.sigma_0 * 100:.1f}%"
                ),
            },
            {
                "label": "Total Turnover",
                "value": _finite(q_sel.turnover_pct, 1),
                "unit": "%",
                "detail": (
                    f"{turn_diff:+.1f} pp vs {baseline_label} ({base_sel.turnover_pct:.1f}%); "
                    f"{q_sel.rebalance_count} trades, fee {q_sel.tx_cost_total_usd:,.0f} USD"
                ),
            },
            {
                "label": "Net Funding Carry",
                "value": _finite(net_carry),
                "unit": "USD",
                "detail": (
                    f"USD leg {q_sel.usd_funding_total_usd:+,.0f} USD, "
                    f"EUR leg {q_sel.eur_funding_total_usd:+,.0f} USD; "
                    f"recon err {q_sel.recon_residual_usd:.6f} USD"
                ),
            },
        ]

    # Chart: cumulative MTM P&L (USD) on the selected matched path/window
    points = [
        {
            "x": qs.date,
            "a": _finite(qs.mtm_pnl_usd),
            "b": _finite(bs.mtm_pnl_usd),
        }
        for qs, bs in zip(q_sel.steps, base_sel.steps, strict=True)
    ]
    chart = {
        "title": f"Cumulative MTM P&L — {selected_path.label} ({cost_bps:.1f} bps cost)",
        "unit": "USD",
        "a": "Q-Learning",
        "b": baseline_label,
        "points": points,
    }

    # Trade-level cash reconciliation ledger rows (Q-learning vs baseline MTM)
    rows_out = [
        {
            "Date": qs.date,
            "Spot (USD/EUR)": _finite(qs.spot, 4),
            "GK Delta (%)": _finite(qs.gk_delta * 100.0, 1),
            "RL Hedge (%)": _finite(qs.target_hedge_ratio * 100.0, 1),
            "Action": qs.action_label,
            "Trade (EUR)": _finite(qs.trade_eur, 0),
            "Tx Cost (USD)": _finite(-qs.tx_cost_usd, 2),
            "USD Funding (USD)": _finite(qs.usd_funding_usd, 2),
            "EUR Funding (USD)": _finite(qs.eur_funding_usd, 2),
            "Option Mark (USD)": _finite(qs.option_mark_usd, 2),
            "RL MTM P&L (USD)": _finite(qs.mtm_pnl_usd, 2),
            "Baseline MTM P&L (USD)": _finite(bs.mtm_pnl_usd, 2),
            "Rate Gap (pp)": _finite(qs.rate_gap_pct, 2),
        }
        for qs, bs in zip(q_sel.steps, base_sel.steps, strict=True)
    ]

    # Compact cost sensitivity curve on current path set (for extra insights)
    cost_curve: list[dict[str, float]] = []
    if is_aggregate:
        sweep_paths = paths[:50] if len(paths) > 50 else paths
        for c_sweep in (0.0, 2.0, 4.0, 8.0, 12.0, 15.0):
            qs_c = [
                simulate_hedge_path(p, "q_learning", q_fn, c_sweep, record_steps=False)
                for p in sweep_paths
            ]
            gs_c = [
                simulate_hedge_path(p, "gk_delta", gk_fn, c_sweep, record_steps=False)
                for p in sweep_paths
            ]
            bs_c = [
                simulate_hedge_path(p, "band", band_fn, c_sweep, record_steps=False)
                for p in sweep_paths
            ]
            cost_curve.append(
                {
                    "cost_bps": c_sweep,
                    "q_mean_pnl_usd": _finite(float(summarize_results(qs_c)["mean_net_pnl_usd"])),
                    "gk_mean_pnl_usd": _finite(float(summarize_results(gs_c)["mean_net_pnl_usd"])),
                    "band_mean_pnl_usd": _finite(
                        float(summarize_results(bs_c)["mean_net_pnl_usd"])
                    ),
                }
            )
    else:
        for c_sweep in (0.0, 2.0, 4.0, 8.0, 12.0, 15.0):
            cost_curve.append(
                {
                    "cost_bps": c_sweep,
                    "q_mean_pnl_usd": _finite(
                        simulate_hedge_path(
                            selected_path, "q_learning", q_fn, c_sweep, record_steps=False
                        ).net_pnl_usd
                    ),
                    "gk_mean_pnl_usd": _finite(
                        simulate_hedge_path(
                            selected_path, "gk_delta", gk_fn, c_sweep, record_steps=False
                        ).net_pnl_usd
                    ),
                    "band_mean_pnl_usd": _finite(
                        simulate_hedge_path(
                            selected_path, "band", band_fn, c_sweep, record_steps=False
                        ).net_pnl_usd
                    ),
                }
            )

    u_arr = np.asarray(unhedged_pnls, dtype=np.float64)
    q05 = max(1, int(math.ceil(0.05 * len(u_arr))))
    unhedged_summary = {
        "n_paths": len(u_arr),
        "mean_net_pnl_usd": _finite(float(np.mean(u_arr))),
        "std_net_pnl_usd": _finite(float(np.std(u_arr, ddof=1))) if len(u_arr) > 1 else 0.0,
        "cvar_5_net_pnl_usd": _finite(float(np.mean(np.sort(u_arr)[:q05]))),
        "worst_net_pnl_usd": _finite(float(np.min(u_arr))),
    }

    extra: dict[str, Any] = {
        "params": cfg,
        "evaluation_mode": mode_desc,
        "window_info": {
            "path_id": selected_path.path_id,
            "label": selected_path.label,
            "source_type": selected_path.source_type,
            "split": selected_path.split,
            "start_date": selected_path.dates[0],
            "end_date": selected_path.dates[-1],
            "horizon_steps": OPTION_HORIZON_STEPS,
            "notional_eur": NOTIONAL_EUR,
            "strike_usd_per_eur": _finite(selected_path.strike, 4),
            "sigma_0_pct": _finite(selected_path.sigma_0 * 100.0, 2),
            "initial_estr_avail_pct": _finite(selected_path.r_eur_avail_pct[0], 3),
            "initial_effr_avail_pct": _finite(selected_path.r_usd_avail_pct[0], 3),
            "initial_rate_gap_pp": _finite(
                selected_path.r_usd_avail_pct[0] - selected_path.r_eur_avail_pct[0], 3
            ),
            "simulated_option_prices": True,
        },
        "policy_comparison": {
            "q_learning": _round_summary(q_summary),
            "gk_delta": _round_summary(gk_summary),
            "band": _round_summary(band_summary),
            "unhedged": unhedged_summary,
        },
        "cash_reconciliation": {
            "q_learning": _reconciliation_dict(q_sel),
            "baseline": _reconciliation_dict(base_sel),
            "baseline_name": baseline_label,
        },
        "rate_gap_regimes": _summarize_by_rate_regime(paths, q_results, base_results),
        "cost_sensitivity_curve": cost_curve,
        "rl_training": {
            "algorithm": bundle["policy"].metadata["algorithm"],
            "episodes": bundle["policy"].metadata["episodes"],
            "state_coverage_pct": bundle["policy"].metadata["state_coverage_pct"],
            "train_calibration_window": bundle["policy"].metadata["train_calibration_window"],
            "reward_curve": bundle["policy"].metadata["reward_curve"],
            "action_share_by_cost": bundle["policy"].metadata["action_share_by_cost"],
        },
    }

    return {
        "metrics": metrics,
        "chart": chart,
        "rows": rows_out,
        "note": " ".join(note_parts),
        "extra": extra,
    }
