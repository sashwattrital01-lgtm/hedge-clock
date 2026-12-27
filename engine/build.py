"""Repeatable build pipeline: python -m engine.build [--refresh] [--skip-train]."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from engine.config import (
    ARTIFACTS_DIR,
    EVAL_SEED,
    EVAL_SUMMARY_PATH,
    MANIFEST_PATH,
    MARKET_SERIES_PATH,
    N_EVAL_PATHS,
    NOTIONAL_EUR,
    OOS_START_DATE,
    OPTION_HORIZON_STEPS,
    Q_POLICY_PATH,
    SOURCE_URLS,
    TRAIN_END_DATE,
)
from engine.data import build_aligned_market_series, save_market_series
from engine.eda import run_eda
from engine.ingest import fetch_or_load_raw, sha256_file
from engine.ledger import (
    make_band_policy,
    make_daily_gk_policy,
    simulate_hedge_path,
    summarize_results,
)
from engine.rl import load_q_policy, save_q_policy, train_q_policy
from engine.simulate import (
    build_named_historical_windows,
    build_rolling_oos_windows,
    calibrate_from_train,
    generate_simulated_paths,
)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_build(force_refresh: bool = False, skip_train: bool = False) -> dict[str, object]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Fetching / validating raw ECB EXR, ECB ESTR, and NY Fed EFFR...")
    raw_meta = fetch_or_load_raw(force_refresh=force_refresh)

    print("[2/5] Aligning series with strict T+1 publication lag & saving snapshot...")
    rows, quality = build_aligned_market_series()
    save_market_series(rows, MARKET_SERIES_PATH)

    print("[3/5] Running scripted EDA & data quality checks...")
    eda = run_eda(rows, quality)

    print("[4/5] Calibrating on <= 2023-12-29 & training cost-aware Q-learning policy...")
    calibration = calibrate_from_train(rows)
    if skip_train and Q_POLICY_PATH.exists():
        q_policy = load_q_policy(Q_POLICY_PATH)
        print("  Reused existing q_policy.json (--skip-train).")
    else:
        q_policy = train_q_policy(calibration)
        save_q_policy(q_policy, Q_POLICY_PATH)
        print(
            f"  Trained Q-table: {q_policy.metadata['visited_states']}/"
            f"{q_policy.metadata['n_states']} states visited "
            f"({q_policy.metadata['state_coverage_pct']}%)."
        )

    print("[5/5] Evaluating matched held-out simulated paths & historical windows...")
    q_fn = q_policy.make_policy_fn()
    gk_fn = make_daily_gk_policy()
    band_fn = make_band_policy(0.08)

    sim_paths = generate_simulated_paths(calibration, n_paths=N_EVAL_PATHS, seed=EVAL_SEED)
    rolling_oos = build_rolling_oos_windows(rows, stride=5)
    named_windows = build_named_historical_windows(rows)

    cost_grid = [0.0, 2.0, 4.0, 8.0, 12.0, 15.0]
    sim_by_cost: dict[str, dict[str, dict[str, float | int]]] = {}
    for c_bps in cost_grid:
        key = f"{c_bps:.1f}_bps"
        sim_by_cost[key] = {
            "q_learning": summarize_results(
                [
                    simulate_hedge_path(p, "q_learning", q_fn, c_bps, record_steps=False)
                    for p in sim_paths
                ]
            ),
            "gk_delta": summarize_results(
                [
                    simulate_hedge_path(p, "gk_delta", gk_fn, c_bps, record_steps=False)
                    for p in sim_paths
                ]
            ),
            "band_8pct": summarize_results(
                [
                    simulate_hedge_path(p, "band_8pct", band_fn, c_bps, record_steps=False)
                    for p in sim_paths
                ]
            ),
        }

    hist_oos_4bps = {
        "n_windows": len(rolling_oos),
        "cost_bps": 4.0,
        "q_learning": summarize_results(
            [
                simulate_hedge_path(p, "q_learning", q_fn, 4.0, record_steps=False)
                for p in rolling_oos
            ]
        ),
        "gk_delta": summarize_results(
            [
                simulate_hedge_path(p, "gk_delta", gk_fn, 4.0, record_steps=False)
                for p in rolling_oos
            ]
        ),
        "band_8pct": summarize_results(
            [
                simulate_hedge_path(p, "band_8pct", band_fn, 4.0, record_steps=False)
                for p in rolling_oos
            ]
        ),
    }

    named_summary: dict[str, dict[str, object]] = {}
    for w_key, path in named_windows.items():
        q_res = simulate_hedge_path(path, "q_learning", q_fn, 4.0, record_steps=False)
        gk_res = simulate_hedge_path(path, "gk_delta", gk_fn, 4.0, record_steps=False)
        b_res = simulate_hedge_path(path, "band_8pct", band_fn, 4.0, record_steps=False)
        named_summary[w_key] = {
            "label": path.label,
            "split": path.split,
            "start": path.dates[0],
            "end": path.dates[-1],
            "strike": round(path.strike, 4),
            "sigma_0_pct": round(path.sigma_0 * 100.0, 2),
            "q_learning_net_pnl_usd": round(q_res.net_pnl_usd, 2),
            "gk_delta_net_pnl_usd": round(gk_res.net_pnl_usd, 2),
            "band_8pct_net_pnl_usd": round(b_res.net_pnl_usd, 2),
            "q_learning_turnover_pct": round(q_res.turnover_pct, 1),
            "gk_delta_turnover_pct": round(gk_res.turnover_pct, 1),
            "band_8pct_turnover_pct": round(b_res.turnover_pct, 1),
            "max_recon_residual_usd": max(
                abs(q_res.recon_residual_usd),
                abs(gk_res.recon_residual_usd),
                abs(b_res.recon_residual_usd),
            ),
        }

    eval_summary: dict[str, object] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notional_eur": NOTIONAL_EUR,
        "horizon_steps": OPTION_HORIZON_STEPS,
        "eval_seed": EVAL_SEED,
        "n_sim_paths": N_EVAL_PATHS,
        "sim_oos_by_cost": sim_by_cost,
        "historical_rolling_oos_4bps": hist_oos_4bps,
        "named_historical_windows_4bps": named_summary,
    }
    _atomic_write_json(EVAL_SUMMARY_PATH, eval_summary)

    manifest: dict[str, object] = {
        "project": "hedge-clock",
        "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_urls": SOURCE_URLS,
        "raw_sources": raw_meta,
        "snapshot_span": {
            "first_date": rows[0].date,
            "last_date": rows[-1].date,
            "aligned_rows": len(rows),
            "train_end_date": TRAIN_END_DATE,
            "oos_start_date": OOS_START_DATE,
            "train_rows": quality["train_rows"],
            "held_out_rows": quality["held_out_rows"],
        },
        "option_model": {
            "type": "Simulated EUR/USD European call (Garman-Kohlhagen), NOT live market quotes",
            "notional_eur": NOTIONAL_EUR,
            "horizon_steps": OPTION_HORIZON_STEPS,
            "day_count": "ACT/360",
            "volatility_rule": "Trailing 20-day realized FX vol at t=0 (strictly backward-looking)",
            "publication_lag_rule": "Strict prior observation date (< trade date t) for €STR and EFFR policy inputs",
        },
        "artifacts": {
            "market_series_csv": {
                "path": MARKET_SERIES_PATH.relative_to(
                    MARKET_SERIES_PATH.parent.parent.parent
                ).as_posix(),
                "sha256": sha256_file(MARKET_SERIES_PATH),
                "bytes": MARKET_SERIES_PATH.stat().st_size,
            },
            "q_policy_json": {
                "path": Q_POLICY_PATH.relative_to(Q_POLICY_PATH.parent.parent.parent).as_posix(),
                "sha256": sha256_file(Q_POLICY_PATH),
                "bytes": Q_POLICY_PATH.stat().st_size,
            },
            "eda_summary_json": {
                "path": (ARTIFACTS_DIR / "eda_summary.json")
                .relative_to(ARTIFACTS_DIR.parent.parent)
                .as_posix(),
                "sha256": sha256_file(ARTIFACTS_DIR / "eda_summary.json"),
                "bytes": (ARTIFACTS_DIR / "eda_summary.json").stat().st_size,
            },
            "eval_summary_json": {
                "path": EVAL_SUMMARY_PATH.relative_to(
                    EVAL_SUMMARY_PATH.parent.parent.parent
                ).as_posix(),
                "sha256": sha256_file(EVAL_SUMMARY_PATH),
                "bytes": EVAL_SUMMARY_PATH.stat().st_size,
            },
        },
        "eda_highlights": {
            "annualized_vol_pct": eda["daily_log_returns"]["annualized_vol_pct"],  # type: ignore[index]
            "rate_gap_range_pct": [
                eda["rates_and_gap_pct"]["gap_min"],  # type: ignore[index]
                eda["rates_and_gap_pct"]["gap_max"],  # type: ignore[index]
            ],
        },
    }
    _atomic_write_json(MANIFEST_PATH, manifest)
    print(
        f"Done! Span {rows[0].date} -> {rows[-1].date} ({len(rows)} rows). "
        f"Artifacts written to {ARTIFACTS_DIR}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Hedge Clock data snapshot, EDA, and RL policy."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download raw ECB/NY Fed series instead of reusing data/raw/ cache.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse existing data/artifacts/q_policy.json if present.",
    )
    args = parser.parse_args()
    run_build(force_refresh=args.refresh, skip_train=args.skip_train)


if __name__ == "__main__":
    main()
