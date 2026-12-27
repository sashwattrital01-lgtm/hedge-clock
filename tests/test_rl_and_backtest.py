"""Tests for trained Q-learning artifact, determinism, and comparative policy behavior."""

from __future__ import annotations

import numpy as np

from engine.config import EVAL_SEED, N_EVAL_PATHS
from engine.data import load_market_series
from engine.ledger import (
    make_band_policy,
    make_daily_gk_policy,
    simulate_hedge_path,
    summarize_results,
)
from engine.rl import load_q_policy
from engine.simulate import (
    build_rolling_oos_windows,
    calibrate_from_train,
    generate_simulated_paths,
)


def test_q_policy_artifact_is_trained_and_valid() -> None:
    policy = load_q_policy()
    assert np.all(np.isfinite(policy.q_table))
    assert policy.metadata["episodes"] >= 10_000
    assert policy.metadata["total_updates"] > 100_000
    assert policy.metadata["state_coverage_pct"] > 50.0  # type: ignore[operator]
    # Policy must NOT be identically zero / stubbed
    assert float(np.std(policy.q_table)) > 0.01
    # Must contain genuine reward curve progression entries
    curve = policy.metadata["reward_curve"]
    assert isinstance(curve, list) and len(curve) >= 5


def test_q_learning_is_deterministic_and_cost_aware() -> None:
    rows = load_market_series()
    cal = calibrate_from_train(rows)
    paths = generate_simulated_paths(cal, n_paths=N_EVAL_PATHS, seed=EVAL_SEED)
    q_fn = load_q_policy().make_policy_fn()
    gk_fn = make_daily_gk_policy()

    # Determinism check
    run_a = [
        simulate_hedge_path(p, "q", q_fn, 8.0, record_steps=False).net_pnl_usd for p in paths[:25]
    ]
    run_b = [
        simulate_hedge_path(p, "q", q_fn, 8.0, record_steps=False).net_pnl_usd for p in paths[:25]
    ]
    assert run_a == run_b

    # Cost-awareness check: higher tx cost must reduce RL turnover relative to 0 bps
    q_low = summarize_results(
        [simulate_hedge_path(p, "q", q_fn, 0.0, record_steps=False) for p in paths]
    )
    q_high = summarize_results(
        [simulate_hedge_path(p, "q", q_fn, 15.0, record_steps=False) for p in paths]
    )
    gk_high = summarize_results(
        [simulate_hedge_path(p, "gk", gk_fn, 15.0, record_steps=False) for p in paths]
    )

    assert q_high["mean_turnover_pct"] < q_low["mean_turnover_pct"]
    assert q_high["mean_turnover_pct"] < gk_high["mean_turnover_pct"]
    assert q_high["mean_net_pnl_usd"] > gk_high["mean_net_pnl_usd"]
    assert q_high["max_recon_residual_usd"] < 1e-4


def test_band_width_controls_turnover_and_oos_matches() -> None:
    rows = load_market_series()
    windows = build_rolling_oos_windows(rows, stride=10)
    tight = summarize_results(
        [
            simulate_hedge_path(p, "b2", make_band_policy(0.02), 4.0, record_steps=False)
            for p in windows
        ]
    )
    wide = summarize_results(
        [
            simulate_hedge_path(p, "b20", make_band_policy(0.20), 4.0, record_steps=False)
            for p in windows
        ]
    )
    assert wide["mean_turnover_pct"] < tight["mean_turnover_pct"]
    assert wide["mean_rebalance_count"] < tight["mean_rebalance_count"]
    assert tight["max_recon_residual_usd"] < 1e-4
    assert wide["max_recon_residual_usd"] < 1e-4
