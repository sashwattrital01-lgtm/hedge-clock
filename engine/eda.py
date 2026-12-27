"""Reproducible exploratory data analysis (EDA) for the aligned FX & rates snapshot."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from engine.config import EDA_SUMMARY_PATH, TRADING_DAYS_PER_YEAR
from engine.data import MarketRow


def run_eda(
    rows: list[MarketRow], quality: dict[str, object], output_path: Path = EDA_SUMMARY_PATH
) -> dict[str, object]:
    spots = np.asarray([r.spot for r in rows], dtype=np.float64)
    rets = np.asarray([r.log_return for r in rows if r.log_return is not None], dtype=np.float64)
    estrs = np.asarray([r.estr_avail_pct for r in rows], dtype=np.float64)
    effrs = np.asarray([r.effr_avail_pct for r in rows], dtype=np.float64)
    gaps = np.asarray([r.rate_gap_avail_pct for r in rows], dtype=np.float64)
    vols = np.asarray([r.realized_vol_20d for r in rows], dtype=np.float64)

    mu = float(np.mean(rets))
    sd = float(np.std(rets, ddof=1))
    standardized = (rets - mu) / max(sd, 1e-12)
    skew = float(np.mean(standardized**3))
    excess_kurt = float(np.mean(standardized**4) - 3.0)

    regime_summary: dict[str, dict[str, float | int]] = {}
    for regime in ("low", "mid", "high"):
        subset = [r for r in rows if r.rate_gap_regime == regime]
        if subset:
            s_rets = np.asarray(
                [r.log_return for r in subset if r.log_return is not None], dtype=np.float64
            )
            s_gaps = np.asarray([r.rate_gap_avail_pct for r in subset], dtype=np.float64)
            s_vols = np.asarray([r.realized_vol_20d for r in subset], dtype=np.float64)
            regime_summary[regime] = {
                "days": len(subset),
                "share_pct": round(100.0 * len(subset) / len(rows), 2),
                "mean_rate_gap_pct": round(float(np.mean(s_gaps)), 3),
                "mean_realized_vol_pct": round(100.0 * float(np.mean(s_vols)), 2),
                "ann_return_vol_pct": round(
                    100.0 * float(np.std(s_rets, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)), 2
                )
                if len(s_rets) > 1
                else 0.0,
            }

    # Calendar year breakdown
    by_year: dict[str, dict[str, float | int]] = {}
    years = sorted({r.date[:4] for r in rows})
    for yr in years:
        sub = [r for r in rows if r.date.startswith(yr)]
        sub_spots = np.asarray([r.spot for r in sub], dtype=np.float64)
        sub_gaps = np.asarray([r.rate_gap_avail_pct for r in sub], dtype=np.float64)
        sub_rets = np.asarray(
            [r.log_return for r in sub if r.log_return is not None], dtype=np.float64
        )
        by_year[yr] = {
            "days": len(sub),
            "spot_min": round(float(np.min(sub_spots)), 4),
            "spot_max": round(float(np.max(sub_spots)), 4),
            "mean_estr_pct": round(float(np.mean([r.estr_avail_pct for r in sub])), 3),
            "mean_effr_pct": round(float(np.mean([r.effr_avail_pct for r in sub])), 3),
            "mean_rate_gap_pct": round(float(np.mean(sub_gaps)), 3),
            "ann_vol_pct": round(
                100.0 * float(np.std(sub_rets, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)), 2
            )
            if len(sub_rets) > 1
            else 0.0,
        }

    # Top 5 largest absolute daily FX moves (event weeks)
    move_rows = sorted(
        [r for r in rows if r.log_return is not None],
        key=lambda r: abs(r.log_return or 0.0),
        reverse=True,
    )[:5]
    largest_moves = [
        {
            "date": r.date,
            "spot": r.spot,
            "daily_return_pct": round(100.0 * (math.exp(r.log_return or 0.0) - 1.0), 3),
            "rate_gap_pct": round(r.rate_gap_avail_pct, 3),
            "split": r.split,
        }
        for r in move_rows
    ]

    eda: dict[str, object] = {
        "data_quality": quality,
        "spot_usd_per_eur": {
            "min": round(float(np.min(spots)), 4),
            "p05": round(float(np.percentile(spots, 5)), 4),
            "median": round(float(np.median(spots)), 4),
            "p95": round(float(np.percentile(spots, 95)), 4),
            "max": round(float(np.max(spots)), 4),
        },
        "daily_log_returns": {
            "count": int(len(rets)),
            "mean_bps": round(mu * 10_000.0, 3),
            "std_bps": round(sd * 10_000.0, 3),
            "annualized_vol_pct": round(sd * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0, 2),
            "skewness": round(skew, 3),
            "excess_kurtosis": round(excess_kurt, 3),
            "min_pct": round(100.0 * (math.exp(float(np.min(rets))) - 1.0), 3),
            "max_pct": round(100.0 * (math.exp(float(np.max(rets))) - 1.0), 3),
        },
        "rates_and_gap_pct": {
            "estr_min": round(float(np.min(estrs)), 3),
            "estr_max": round(float(np.max(estrs)), 3),
            "effr_min": round(float(np.min(effrs)), 3),
            "effr_max": round(float(np.max(effrs)), 3),
            "gap_min": round(float(np.min(gaps)), 3),
            "gap_median": round(float(np.median(gaps)), 3),
            "gap_max": round(float(np.max(gaps)), 3),
        },
        "realized_vol_20d_pct": {
            "p10": round(100.0 * float(np.percentile(vols, 10)), 2),
            "median": round(100.0 * float(np.median(vols)), 2),
            "p90": round(100.0 * float(np.percentile(vols, 90)), 2),
            "max": round(100.0 * float(np.max(vols)), 2),
        },
        "rate_gap_regimes": regime_summary,
        "by_year": by_year,
        "largest_daily_moves": largest_moves,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".part")
    tmp.write_text(json.dumps(eda, indent=2), encoding="utf-8")
    tmp.replace(output_path)
    return eda
