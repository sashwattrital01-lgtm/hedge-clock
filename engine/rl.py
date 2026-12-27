"""Genuine tabular cost-aware Q-learning trainer and deterministic policy artifact."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from engine.config import (
    COST_LEVELS_BPS,
    DEVIATION_EDGES,
    NOTIONAL_EUR,
    OPTION_HORIZON_STEPS,
    Q_POLICY_PATH,
    RATE_GAP_EDGES,
    RL_ACTIONS,
    RL_EPISODES,
    RL_GAMMA,
    RL_RISK_AVERSION,
    SIM_CALENDAR_STEP_DAYS,
    TIME_EDGES,
    TRADING_DAYS_PER_YEAR,
    TRAIN_SEED,
)
from engine.ledger import PolicyFn
from engine.pricing import days_to_tau, gk_call_price_and_greeks


def _digitize_edges(value: float, edges: tuple[float, ...]) -> int:
    idx = 0
    for e in edges:
        if value > e:
            idx += 1
        else:
            break
    return idx


def nearest_cost_idx(cost_bps: float, cost_levels: tuple[float, ...] = COST_LEVELS_BPS) -> int:
    return int(min(range(len(cost_levels)), key=lambda i: abs(cost_levels[i] - cost_bps)))


def encode_state(
    deviation: float,
    tau_frac: float,
    rate_gap_pct: float,
    gk_delta: float,
    cost_bps: float,
    deviation_edges: tuple[float, ...] = DEVIATION_EDGES,
    time_edges: tuple[float, ...] = TIME_EDGES,
    rate_gap_edges: tuple[float, ...] = RATE_GAP_EDGES,
    cost_levels: tuple[float, ...] = COST_LEVELS_BPS,
) -> tuple[int, int, int, int, int]:
    """Encode continuous observable hedging state into a compact tabular index tuple."""
    dev_idx = _digitize_edges(deviation, deviation_edges)
    time_idx = _digitize_edges(tau_frac, time_edges)
    gap_idx = _digitize_edges(rate_gap_pct, rate_gap_edges)
    gamma_idx = 1 if 0.25 <= gk_delta <= 0.75 else 0  # near-ATM high gamma vs wing low gamma
    cost_idx = nearest_cost_idx(cost_bps, cost_levels)
    return (dev_idx, time_idx, gap_idx, gamma_idx, cost_idx)


@dataclass(frozen=True)
class TrainedQPolicy:
    q_table: np.ndarray  # shape (n_dev, n_time, n_gap, 2, n_cost, n_actions)
    visit_counts: np.ndarray
    deviation_edges: tuple[float, ...]
    time_edges: tuple[float, ...]
    rate_gap_edges: tuple[float, ...]
    cost_levels_bps: tuple[float, ...]
    actions: tuple[float, ...]
    metadata: dict[str, object]

    def make_policy_fn(self) -> PolicyFn:
        """Return deterministic greedy policy mapped to target hedge ratio in [0, 1]."""

        def _policy(
            deviation: float,
            tau_frac: float,
            rate_gap_pct: float,
            cost_bps: float,
            gk_delta: float,
            step: int,
            total_steps: int,
        ) -> float:
            # At inception (step == 0), open at full initial GK delta to establish the hedge book
            # (matches benchmark book opening); RL actively controls all subsequent rebalances t >= 1.
            if step == 0:
                return gk_delta
            s_idx = encode_state(
                deviation=deviation,
                tau_frac=tau_frac,
                rate_gap_pct=rate_gap_pct,
                gk_delta=gk_delta,
                cost_bps=cost_bps,
                deviation_edges=self.deviation_edges,
                time_edges=self.time_edges,
                rate_gap_edges=self.rate_gap_edges,
                cost_levels=self.cost_levels_bps,
            )
            q_vals = self.q_table[s_idx]
            visits = self.visit_counts[s_idx]
            # If a rare state was never visited during training, fall back to full GK delta
            if int(np.sum(visits)) == 0:
                return gk_delta
            action_idx = int(np.argmax(q_vals))
            frac = self.actions[action_idx]
            # Move fraction `frac` of the way from current h_prev to current gk_delta
            h_prev = gk_delta + deviation
            return h_prev + frac * (gk_delta - h_prev)

        return _policy


def train_q_policy(
    calibration: dict[str, object],
    n_episodes: int = RL_EPISODES,
    seed: int = TRAIN_SEED,
    risk_aversion: float = RL_RISK_AVERSION,
    gamma: float = RL_GAMMA,
    horizon_steps: int = OPTION_HORIZON_STEPS,
) -> TrainedQPolicy:
    """Train a cost-aware, funding-aware tabular Q-learning agent on simulated paths.

    Reward per step (in bps of EUR notional, USD scaled):
      R_{t+1} = dPi_bps - 0.5 * risk_aversion * (dPi_bps ** 2)
    where dPi includes spot hedge P&L, dual-leg funding carry (USD & EUR),
    proportional transaction cost, and option mark-to-market change.
    """
    rng = np.random.default_rng(seed)
    n_dev = len(DEVIATION_EDGES) + 1
    n_time = len(TIME_EDGES) + 1
    n_gap = len(RATE_GAP_EDGES) + 1
    n_gamma = 2
    n_cost = len(COST_LEVELS_BPS)
    n_actions = len(RL_ACTIONS)

    q_table = np.zeros((n_dev, n_time, n_gap, n_gamma, n_cost, n_actions), dtype=np.float64)
    visit_counts = np.zeros_like(q_table, dtype=np.int64)

    regime_pairs: dict[str, list[tuple[float, float]]] = calibration["regime_pairs"]  # type: ignore[assignment]
    regime_keys = [k for k, v in regime_pairs.items() if len(v) > 0]
    vol_lo = max(0.03, float(calibration["vol_p25"]) * 0.80)  # type: ignore[arg-type]
    vol_hi = min(0.45, float(calibration["vol_p90"]) * 1.15)  # type: ignore[arg-type]

    dt_yr = 1.0 / TRADING_DAYS_PER_YEAR
    dt_cal = SIM_CALENDAR_STEP_DAYS
    total_cal_days = horizon_steps * dt_cal
    notional = NOTIONAL_EUR
    # Scale USD incremental P&L to bps of initial spot notional (S * N / 10000)
    reward_curve: list[dict[str, float | int]] = []
    block_rewards: list[float] = []
    block_costs: list[float] = []
    block_size = max(1, n_episodes // 10)

    for ep in range(n_episodes):
        progress = ep / max(1, n_episodes - 1)
        epsilon = max(0.03, 0.90 * (1.0 - progress) ** 1.6)
        cost_idx = int(ep % n_cost)
        cost_bps = COST_LEVELS_BPS[cost_idx]
        cost_rate = cost_bps / 10_000.0

        # Sample initial spot, volatility, and paired rate regime strictly from train calibration
        spot = float(rng.uniform(1.00, 1.22))
        strike = spot
        rk = regime_keys[int(ep % len(regime_keys))]
        pair_list = regime_pairs[rk]
        estr_pct, effr_pct = pair_list[int(rng.integers(0, len(pair_list)))]
        sigma = float(rng.uniform(vol_lo, vol_hi))
        # Mild realized vol mismatch on 25% of training episodes so Q-agent learns gamma risk
        realized_vol = (
            float(np.clip(sigma * rng.uniform(1.1, 1.4), 0.03, 0.45)) if (ep % 4 == 3) else sigma
        )

        rem_days = total_cal_days
        c_prev, delta_prev, _ = gk_call_price_and_greeks(
            spot=spot,
            strike=strike,
            tau=days_to_tau(rem_days),
            r_usd_decimal=effr_pct / 100.0,
            r_eur_decimal=estr_pct / 100.0,
            sigma=sigma,
        )
        # Always establish the initial hedge at step 0; randomize starting offset on 25% of
        # episodes so tabular Q-learning explores wide deviation states smoothly.
        if rng.random() < 0.25:
            h_ratio = float(np.clip(delta_prev + rng.uniform(-0.35, 0.35), 0.0, 1.0))
        else:
            h_ratio = delta_prev
        init_trade = h_ratio * notional
        init_cost = abs(init_trade) * spot * cost_rate
        cash_usd = c_prev * notional - init_trade * spot - init_cost
        mtm_prev = cash_usd + h_ratio * notional * spot - c_prev * notional
        ep_reward = 0.0
        ep_cost_bps = init_cost / (strike * notional / 10_000.0)
        bps_denom = strike * notional / 10_000.0

        # Pre-draw standard normals for speed
        zs = rng.standard_normal(horizon_steps)

        for t in range(horizon_steps):
            tau_frac = rem_days / total_cal_days
            gap_pct = effr_pct - estr_pct
            deviation = h_ratio - delta_prev
            s_idx = encode_state(
                deviation=deviation,
                tau_frac=tau_frac,
                rate_gap_pct=gap_pct,
                gk_delta=delta_prev,
                cost_bps=cost_bps,
            )

            if t == 0:
                a_idx = len(RL_ACTIONS) - 1
            else:
                if rng.random() < epsilon:
                    a_idx = int(rng.integers(0, n_actions))
                else:
                    a_idx = int(np.argmax(q_table[s_idx]))
                frac = RL_ACTIONS[a_idx]
                target_ratio = float(np.clip(h_ratio + frac * (delta_prev - h_ratio), 0.0, 1.0))
                trade_eur = (target_ratio - h_ratio) * notional
                tx_cost = abs(trade_eur) * spot * cost_rate
                cash_usd -= trade_eur * spot + tx_cost
                h_ratio = target_ratio
                ep_cost_bps += tx_cost / bps_denom

            # Transition to t + 1
            drift_r = gap_pct / 100.0
            ret = (drift_r - 0.5 * realized_vol * realized_vol) * dt_yr + realized_vol * math.sqrt(
                dt_yr
            ) * float(zs[t])
            spot_next = spot * math.exp(ret)
            rem_next = max(0.0, rem_days - dt_cal)

            # Dual-leg overnight funding accrual
            usd_fund = cash_usd * (effr_pct / 100.0) * (dt_cal / 360.0)
            eur_fund_usd = h_ratio * notional * (estr_pct / 100.0) * (dt_cal / 360.0) * spot_next
            cash_usd += usd_fund + eur_fund_usd

            if t == horizon_steps - 1:
                # Terminal liquidation + payoff settlement
                unwind_cost = abs(h_ratio * notional) * spot_next * cost_rate
                payoff_usd = notional * max(spot_next - strike, 0.0)
                cash_usd += h_ratio * notional * spot_next - unwind_cost - payoff_usd
                mtm_next = cash_usd
                ep_cost_bps += unwind_cost / bps_denom
                d_pi_bps = (mtm_next - mtm_prev) / bps_denom
                reward = d_pi_bps - 0.5 * risk_aversion * (d_pi_bps * d_pi_bps)
                td_target = reward
            else:
                c_next, delta_next, _ = gk_call_price_and_greeks(
                    spot=spot_next,
                    strike=strike,
                    tau=days_to_tau(rem_next),
                    r_usd_decimal=effr_pct / 100.0,
                    r_eur_decimal=estr_pct / 100.0,
                    sigma=sigma,
                )
                mtm_next = cash_usd + h_ratio * notional * spot_next - c_next * notional
                d_pi_bps = (mtm_next - mtm_prev) / bps_denom
                reward = d_pi_bps - 0.5 * risk_aversion * (d_pi_bps * d_pi_bps)

                s_next_idx = encode_state(
                    deviation=h_ratio - delta_next,
                    tau_frac=rem_next / total_cal_days,
                    rate_gap_pct=gap_pct,
                    gk_delta=delta_next,
                    cost_bps=cost_bps,
                )
                td_target = reward + gamma * float(np.max(q_table[s_next_idx]))
                c_prev, delta_prev = c_next, delta_next

            if t >= 1:
                sa_idx = s_idx + (a_idx,)
                visit_counts[sa_idx] += 1
                # Decaying Robbins-Monro learning rate per state-action visit
                alpha = max(0.015, 0.60 / (1.0 + 0.02 * visit_counts[sa_idx]))
                q_table[sa_idx] += alpha * (td_target - q_table[sa_idx])

            spot = spot_next
            rem_days = rem_next
            mtm_prev = mtm_next
            ep_reward += reward

        block_rewards.append(ep_reward)
        block_costs.append(ep_cost_bps)
        if (ep + 1) % block_size == 0 or ep == n_episodes - 1:
            reward_curve.append(
                {
                    "episode": ep + 1,
                    "mean_reward": round(float(np.mean(block_rewards)), 4),
                    "mean_tx_cost_bps": round(float(np.mean(block_costs)), 4),
                    "epsilon": round(epsilon, 4),
                }
            )
            block_rewards.clear()
            block_costs.clear()

    n_states = int(np.prod(q_table.shape[:-1]))
    visited_states = int(np.sum(np.sum(visit_counts, axis=-1) > 0))
    # Summarize learned action distribution by cost level
    action_share_by_cost: dict[str, dict[str, float]] = {}
    for c_i, c_bps in enumerate(COST_LEVELS_BPS):
        sub_q = q_table[:, :, :, :, c_i, :]
        sub_v = np.sum(visit_counts[:, :, :, :, c_i, :], axis=-1)
        mask = sub_v > 0
        if np.any(mask):
            greedy = np.argmax(sub_q[mask], axis=-1)
            action_share_by_cost[f"{c_bps:.1f}_bps"] = {
                f"frac_{a:.2f}": round(float(np.mean(greedy == a_i)), 4)
                for a_i, a in enumerate(RL_ACTIONS)
            }

    metadata: dict[str, object] = {
        "algorithm": "Tabular cost-aware, funding-aware Q-learning (mean-variance step reward)",
        "trained_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "episodes": n_episodes,
        "horizon_steps": horizon_steps,
        "risk_aversion_kappa": risk_aversion,
        "discount_gamma": gamma,
        "state_shape": list(q_table.shape[:-1]),
        "n_states": n_states,
        "visited_states": visited_states,
        "state_coverage_pct": round(100.0 * visited_states / n_states, 2),
        "total_updates": int(np.sum(visit_counts)),
        "train_calibration_window": f"{calibration['train_start']} to {calibration['train_end']}",
        "action_share_by_cost": action_share_by_cost,
        "reward_curve": reward_curve,
    }
    return TrainedQPolicy(
        q_table=q_table,
        visit_counts=visit_counts,
        deviation_edges=DEVIATION_EDGES,
        time_edges=TIME_EDGES,
        rate_gap_edges=RATE_GAP_EDGES,
        cost_levels_bps=COST_LEVELS_BPS,
        actions=RL_ACTIONS,
        metadata=metadata,
    )


def save_q_policy(policy: TrainedQPolicy, path: Path = Q_POLICY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "deviation_edges": list(policy.deviation_edges),
        "time_edges": list(policy.time_edges),
        "rate_gap_edges": list(policy.rate_gap_edges),
        "cost_levels_bps": list(policy.cost_levels_bps),
        "actions": list(policy.actions),
        "q_table": np.round(policy.q_table, 6).tolist(),
        "visit_counts": policy.visit_counts.tolist(),
        "metadata": policy.metadata,
    }
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def load_q_policy(path: Path = Q_POLICY_PATH) -> TrainedQPolicy:
    if not path.exists():
        raise FileNotFoundError(
            f"Trained Q-policy artifact not found at {path}. Run `python -m engine.build`."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return TrainedQPolicy(
        q_table=np.asarray(payload["q_table"], dtype=np.float64),
        visit_counts=np.asarray(payload["visit_counts"], dtype=np.int64),
        deviation_edges=tuple(float(x) for x in payload["deviation_edges"]),
        time_edges=tuple(float(x) for x in payload["time_edges"]),
        rate_gap_edges=tuple(float(x) for x in payload["rate_gap_edges"]),
        cost_levels_bps=tuple(float(x) for x in payload["cost_levels_bps"]),
        actions=tuple(float(x) for x in payload["actions"]),
        metadata=dict(payload["metadata"]),
    )
