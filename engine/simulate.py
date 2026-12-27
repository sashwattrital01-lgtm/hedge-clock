"""Calibrated simulated FX & rate-regime path generator and historical window extractor."""

from __future__ import annotations

import math

import numpy as np

from engine.config import (
    EVAL_SEED,
    HISTORICAL_WINDOWS,
    MAX_VOL,
    MIN_VOL,
    N_EVAL_PATHS,
    NOTIONAL_EUR,
    OPTION_HORIZON_STEPS,
    SIM_CALENDAR_STEP_DAYS,
    TRADING_DAYS_PER_YEAR,
)
from engine.data import MarketRow
from engine.ledger import HedgePathData


def calibrate_from_train(rows: list[MarketRow]) -> dict[str, object]:
    """Estimate FX volatility and rate-regime distribution strictly from training rows."""
    train = [r for r in rows if r.split == "train"]
    if len(train) < 200:
        raise ValueError(f"Insufficient training rows for calibration: {len(train)}")

    log_rets = np.asarray(
        [r.log_return for r in train if r.log_return is not None], dtype=np.float64
    )
    vols = np.asarray([r.realized_vol_20d for r in train], dtype=np.float64)
    estrs = np.asarray([r.estr_avail_pct for r in train], dtype=np.float64)
    effrs = np.asarray([r.effr_avail_pct for r in train], dtype=np.float64)
    spots = np.asarray([r.spot for r in train], dtype=np.float64)

    # Pair historical rate snapshots by regime so simulated rate gaps mirror real joint rates
    regimes: dict[str, list[tuple[float, float]]] = {"low": [], "mid": [], "high": []}
    for r in train:
        regimes[r.rate_gap_regime].append((r.estr_avail_pct, r.effr_avail_pct))

    return {
        "train_start": train[0].date,
        "train_end": train[-1].date,
        "n_train": len(train),
        "spot_median": float(np.median(spots)),
        "annual_vol_overall": float(np.std(log_rets, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)),
        "vol_p25": float(np.percentile(vols, 25)),
        "vol_p50": float(np.percentile(vols, 50)),
        "vol_p75": float(np.percentile(vols, 75)),
        "vol_p90": float(np.percentile(vols, 90)),
        "estr_min": float(np.min(estrs)),
        "estr_max": float(np.max(estrs)),
        "effr_min": float(np.min(effrs)),
        "effr_max": float(np.max(effrs)),
        "regime_pairs": regimes,
    }


def generate_simulated_paths(
    calibration: dict[str, object],
    n_paths: int = N_EVAL_PATHS,
    seed: int = EVAL_SEED,
    horizon_steps: int = OPTION_HORIZON_STEPS,
    include_vol_shocks: bool = True,
) -> list[HedgePathData]:
    """Generate deterministic matched FX paths calibrated strictly on training data.

    Spot follows risk-neutral-ish covered-interest-rate drift + Gaussian daily innovations
    with occasional stochastic realized-vol deviation on 25% of paths (vol_mult in [0.85, 1.35])
    so tail risk reflects realistic implied-vs-realized FX gamma exposure without leakage.
    """
    rng = np.random.default_rng(seed)
    regime_pairs: dict[str, list[tuple[float, float]]] = calibration["regime_pairs"]  # type: ignore[assignment]
    all_pairs = [p for plist in regime_pairs.values() for p in plist]
    regime_keys = [k for k, v in regime_pairs.items() if len(v) > 0]

    vol_lo = max(MIN_VOL, float(calibration["vol_p25"]) * 0.85)  # type: ignore[arg-type]
    vol_hi = min(MAX_VOL, float(calibration["vol_p90"]) * 1.10)  # type: ignore[arg-type]
    dt_yr = 1.0 / TRADING_DAYS_PER_YEAR
    dt_cal = SIM_CALENDAR_STEP_DAYS
    dates = tuple(f"D+{t:02d}" for t in range(horizon_steps + 1))
    cal_steps = (0.0,) + tuple(dt_cal for _ in range(horizon_steps))

    paths: list[HedgePathData] = []
    for i in range(n_paths):
        s0 = float(rng.uniform(1.02, 1.18))
        # Balanced sampling across rate-gap regimes so every regime is well represented
        rk = regime_keys[i % len(regime_keys)] if regime_keys else "mid"
        pair_list = regime_pairs.get(rk) or all_pairs
        estr_pct, effr_pct = pair_list[int(rng.integers(0, len(pair_list)))]

        sigma_pricing = float(rng.uniform(vol_lo, vol_hi))
        # 25% of paths experience realized-vs-implied volatility mismatch
        if include_vol_shocks and (i % 4 == 3):
            realized_vol = float(np.clip(sigma_pricing * rng.uniform(1.15, 1.45), MIN_VOL, MAX_VOL))
        else:
            realized_vol = sigma_pricing

        # Realistic slight rate drift across the 30-day option life
        drift_r = (effr_pct - estr_pct) / 100.0
        z = rng.standard_normal(horizon_steps)
        spots = [s0]
        r_eur = [estr_pct]
        r_usd = [effr_pct]
        for t in range(horizon_steps):
            ret = (drift_r - 0.5 * realized_vol * realized_vol) * dt_yr + realized_vol * math.sqrt(
                dt_yr
            ) * float(z[t])
            spots.append(spots[-1] * math.exp(ret))
            # Mild random-walk shocks to overnight rates (bps scale)
            r_eur.append(max(-1.0, r_eur[-1] + float(rng.normal(0.0, 0.01))))
            r_usd.append(max(0.0, r_usd[-1] + float(rng.normal(0.0, 0.01))))

        # Strictly lagged observable rates: at t=0 equal to initial quote, at t>=1 prior day's rate
        r_eur_avail = tuple([r_eur[0]] + r_eur[:-1])
        r_usd_avail = tuple([r_usd[0]] + r_usd[:-1])

        paths.append(
            HedgePathData(
                path_id=f"sim_{i:03d}",
                source_type="simulated",
                dates=dates,
                spots=tuple(spots),
                cal_days_step=cal_steps,
                r_eur_avail_pct=r_eur_avail,
                r_usd_avail_pct=r_usd_avail,
                r_eur_accrual_pct=tuple(r_eur),
                r_usd_accrual_pct=tuple(r_usd),
                sigma_0=sigma_pricing,
                strike=s0,
                notional_eur=NOTIONAL_EUR,
                label=f"Sim path #{i:03d} (gap {effr_pct - estr_pct:+.2f}pp, vol {sigma_pricing * 100:.1f}%)",
                split="simulated_oos",
            )
        )
    return paths


def extract_historical_window(
    rows: list[MarketRow],
    start_idx: int,
    horizon_steps: int = OPTION_HORIZON_STEPS,
    path_id: str = "",
    label: str = "",
    split: str = "",
) -> HedgePathData:
    """Slice one historical 30-business-day option window preserving publication lag."""
    end_idx = start_idx + horizon_steps
    if start_idx < 0 or end_idx >= len(rows):
        raise IndexError(
            f"Historical window [{start_idx}, {end_idx}] out of bounds for {len(rows)} rows"
        )
    window = rows[start_idx : end_idx + 1]
    cal_steps = tuple(0 if i == 0 else r.cal_days_from_prev for i, r in enumerate(window))
    pid = path_id or f"hist_{window[0].date}"
    return HedgePathData(
        path_id=pid,
        source_type="historical",
        dates=tuple(r.date for r in window),
        spots=tuple(r.spot for r in window),
        cal_days_step=cal_steps,
        r_eur_avail_pct=tuple(r.estr_avail_pct for r in window),
        r_usd_avail_pct=tuple(r.effr_avail_pct for r in window),
        r_eur_accrual_pct=tuple(r.estr_accrual_pct for r in window),
        r_usd_accrual_pct=tuple(r.effr_accrual_pct for r in window),
        sigma_0=window[0].realized_vol_20d,
        strike=window[0].spot,
        notional_eur=NOTIONAL_EUR,
        estr_avail_dates=tuple(r.estr_avail_date for r in window),
        effr_avail_dates=tuple(r.effr_avail_date for r in window),
        label=label or f"{window[0].date} to {window[-1].date}",
        split=split or window[0].split,
    )


def build_named_historical_windows(
    rows: list[MarketRow], horizon_steps: int = OPTION_HORIZON_STEPS
) -> dict[str, HedgePathData]:
    """Build the named historical stress/regime windows anchored to actual trading dates."""
    out: dict[str, HedgePathData] = {}
    dates = [r.date for r in rows]
    max_start = len(rows) - 1 - horizon_steps
    for key, spec in HISTORICAL_WINDOWS.items():
        target = spec["target_start"]
        if target == "LATEST":
            idx = max_start
        else:
            idx = next((i for i, d in enumerate(dates) if d >= target), max_start)
            idx = min(idx, max_start)
        out[key] = extract_historical_window(
            rows=rows,
            start_idx=idx,
            horizon_steps=horizon_steps,
            path_id=key,
            label=spec["label"],
            split=spec["split"],
        )
    return out


def build_rolling_oos_windows(
    rows: list[MarketRow],
    stride: int = 5,
    horizon_steps: int = OPTION_HORIZON_STEPS,
) -> list[HedgePathData]:
    """Extract non-overlapping/weekly-strided held-out historical option windows (post-2023)."""
    max_start = len(rows) - 1 - horizon_steps
    windows: list[HedgePathData] = []
    for idx in range(0, max_start + 1, stride):
        if rows[idx].split != "held_out":
            continue
        windows.append(
            extract_historical_window(
                rows=rows,
                start_idx=idx,
                horizon_steps=horizon_steps,
                path_id=f"oos_{rows[idx].date}",
                label=f"OOS {rows[idx].date} to {rows[idx + horizon_steps].date}",
                split="held_out",
            )
        )
    return windows
