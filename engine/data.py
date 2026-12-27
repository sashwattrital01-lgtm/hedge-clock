"""Cleaning, business-day alignment, publication-lag enforcement, and snapshot I/O."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from engine.config import (
    MARKET_SERIES_PATH,
    MAX_VOL,
    MIN_VOL,
    OOS_START_DATE,
    RATE_GAP_EDGES,
    RAW_EFFR_PATH,
    RAW_ESTR_PATH,
    RAW_EXR_PATH,
    TRADING_DAYS_PER_YEAR,
    TRAIN_END_DATE,
    VOL_LOOKBACK_DAYS,
)


@dataclass(frozen=True)
class MarketRow:
    date: str
    spot: float
    log_return: float | None
    realized_vol_20d: float
    estr_avail_pct: float
    estr_avail_date: str
    effr_avail_pct: float
    effr_avail_date: str
    rate_gap_avail_pct: float
    rate_gap_regime: str
    estr_accrual_pct: float
    effr_accrual_pct: float
    cal_days_from_prev: int
    split: str


def _classify_rate_gap(gap_pct: float) -> str:
    if gap_pct < RATE_GAP_EDGES[0]:
        return "low"
    if gap_pct < RATE_GAP_EDGES[1]:
        return "mid"
    return "high"


def _parse_ecb_series(path: Path, expected_key: str) -> tuple[list[tuple[str, float]], int]:
    """Return sorted (ISO date, float value) pairs and count of blank/skipped rows."""
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    rows: dict[str, float] = {}
    skipped = 0
    for rec in reader:
        if rec["KEY"] != expected_key:
            raise ValueError(f"Unexpected ECB key {rec['KEY']!r} in {path}")
        raw_val = (rec.get("OBS_VALUE") or "").strip()
        if not raw_val:
            skipped += 1
            continue
        val = float(raw_val)
        if not math.isfinite(val):
            skipped += 1
            continue
        rows[rec["TIME_PERIOD"].strip()] = val
    return sorted(rows.items(), key=lambda x: x[0]), skipped


def _parse_effr_series(path: Path) -> tuple[list[tuple[str, float]], int]:
    """Return sorted (ISO date, percentRate) pairs and count of skipped rows."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: dict[str, float] = {}
    skipped = 0
    for rec in payload["refRates"]:
        raw_val = rec.get("percentRate")
        if raw_val is None:
            skipped += 1
            continue
        val = float(raw_val)
        if not math.isfinite(val):
            skipped += 1
            continue
        rows[rec["effectiveDate"].strip()] = val
    return sorted(rows.items(), key=lambda x: x[0]), skipped


def _asof_strict_prior(
    series: list[tuple[str, float]], target_date: str
) -> tuple[str, float] | None:
    """Return the latest (obs_date, value) with obs_date STRICTLY < target_date.

    Enforces publication lag: both ECB €STR (published T+1 at 08:00 CET) and
    NY Fed EFFR (published T+1 at ~09:00 ET / 15:00 CET) are unavailable at the
    ECB 14:15 CET FX reference fixing on trade date T.
    """
    best: tuple[str, float] | None = None
    lo, hi = 0, len(series) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if series[mid][0] < target_date:
            best = series[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _asof_on_or_before(
    series: list[tuple[str, float]], target_date: str
) -> tuple[str, float] | None:
    """Return the latest (obs_date, value) with obs_date <= target_date.

    Used strictly for ex-post overnight funding accrual over [t-1, t), NEVER as
    a decision-time feature.
    """
    best: tuple[str, float] | None = None
    lo, hi = 0, len(series) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if series[mid][0] <= target_date:
            best = series[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def build_aligned_market_series(
    exr_path: Path = RAW_EXR_PATH,
    estr_path: Path = RAW_ESTR_PATH,
    effr_path: Path = RAW_EFFR_PATH,
) -> tuple[list[MarketRow], dict[str, object]]:
    """Align ECB EXR, €STR, and NY Fed EFFR on the ECB FX business-day calendar."""
    exr_series, exr_skipped = _parse_ecb_series(exr_path, "EXR.D.USD.EUR.SP00.A")
    estr_series, estr_skipped = _parse_ecb_series(estr_path, "EST.B.EU000A2X2A25.WT")
    effr_series, effr_skipped = _parse_effr_series(effr_path)

    # First common strictly-lagged observation exists only after both €STR and EFFR
    # have at least one observation strictly before the ECB EXR date.
    first_possible = max(exr_series[0][0], estr_series[0][0], effr_series[0][0])

    # Pre-compute log returns across the full EXR series so 20d realized vol is valid
    # from the start of the common aligned window without peeking forward.
    exr_dates = [d for d, _ in exr_series]
    exr_spots = [s for _, s in exr_series]
    all_log_rets: list[float | None] = [None]
    for i in range(1, len(exr_spots)):
        all_log_rets.append(math.log(exr_spots[i] / exr_spots[i - 1]))

    aligned: list[MarketRow] = []
    dropped_no_prior = 0
    prev_date_obj: date | None = None
    prev_spot: float | None = None
    same_date_estr_available = 0
    same_date_effr_available = 0
    estr_date_set = {d for d, _ in estr_series}
    effr_date_set = {d for d, _ in effr_series}

    for idx, (dt_str, spot) in enumerate(zip(exr_dates, exr_spots, strict=True)):
        if dt_str <= first_possible:
            dropped_no_prior += 1
            continue
        estr_prior = _asof_strict_prior(estr_series, dt_str)
        effr_prior = _asof_strict_prior(effr_series, dt_str)
        estr_acc = _asof_on_or_before(estr_series, dt_str)
        effr_acc = _asof_on_or_before(effr_series, dt_str)
        if estr_prior is None or effr_prior is None or estr_acc is None or effr_acc is None:
            dropped_no_prior += 1
            continue

        if dt_str in estr_date_set:
            same_date_estr_available += 1
        if dt_str in effr_date_set:
            same_date_effr_available += 1

        # Strictly backward-looking trailing 20-day realized annualized volatility
        window_rets = [
            r for r in all_log_rets[max(1, idx - VOL_LOOKBACK_DAYS + 1) : idx + 1] if r is not None
        ]
        if len(window_rets) >= 5:
            arr = np.asarray(window_rets, dtype=np.float64)
            vol = float(np.std(arr, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        else:
            vol = 0.08
        vol = max(MIN_VOL, min(MAX_VOL, vol))

        dt_obj = date.fromisoformat(dt_str)
        cal_days = 1 if prev_date_obj is None else (dt_obj - prev_date_obj).days
        log_ret = None if prev_spot is None else math.log(spot / prev_spot)
        prev_date_obj = dt_obj
        prev_spot = spot

        gap_avail = effr_prior[1] - estr_prior[1]
        if dt_str <= TRAIN_END_DATE:
            split = "train"
        elif dt_str >= OOS_START_DATE:
            split = "held_out"
        else:
            split = "gap"

        aligned.append(
            MarketRow(
                date=dt_str,
                spot=round(spot, 6),
                log_return=None if log_ret is None else round(log_ret, 8),
                realized_vol_20d=round(vol, 6),
                estr_avail_pct=round(estr_prior[1], 4),
                estr_avail_date=estr_prior[0],
                effr_avail_pct=round(effr_prior[1], 4),
                effr_avail_date=effr_prior[0],
                rate_gap_avail_pct=round(gap_avail, 4),
                rate_gap_regime=_classify_rate_gap(gap_avail),
                estr_accrual_pct=round(estr_acc[1], 4),
                effr_accrual_pct=round(effr_acc[1], 4),
                cal_days_from_prev=cal_days,
                split=split,
            )
        )

    if len(aligned) < 500:
        raise ValueError(f"Aligned market series unexpectedly short: {len(aligned)} rows")

    quality = {
        "raw_counts": {
            "ecb_exr_valid": len(exr_series),
            "ecb_exr_skipped": exr_skipped,
            "ecb_estr_valid": len(estr_series),
            "ecb_estr_skipped": estr_skipped,
            "nyfed_effr_valid": len(effr_series),
            "nyfed_effr_skipped": effr_skipped,
        },
        "aligned_rows": len(aligned),
        "dropped_pre_common_or_missing_prior": dropped_no_prior,
        "first_date": aligned[0].date,
        "last_date": aligned[-1].date,
        "train_rows": sum(1 for r in aligned if r.split == "train"),
        "held_out_rows": sum(1 for r in aligned if r.split == "held_out"),
        "calendar_mismatch_days": {
            "exr_days_without_same_day_estr": len(aligned) - same_date_estr_available,
            "exr_days_without_same_day_effr": len(aligned) - same_date_effr_available,
        },
        "publication_lag_check": {
            "rule": "Strict prior observation date (< trade date t) for both €STR and EFFR policy inputs.",
            "max_estr_lag_violation_count": sum(1 for r in aligned if r.estr_avail_date >= r.date),
            "max_effr_lag_violation_count": sum(1 for r in aligned if r.effr_avail_date >= r.date),
            "median_estr_lag_cal_days": int(
                np.median(
                    [
                        (date.fromisoformat(r.date) - date.fromisoformat(r.estr_avail_date)).days
                        for r in aligned
                    ]
                )
            ),
            "median_effr_lag_cal_days": int(
                np.median(
                    [
                        (date.fromisoformat(r.date) - date.fromisoformat(r.effr_avail_date)).days
                        for r in aligned
                    ]
                )
            ),
        },
    }
    return aligned, quality


MARKET_CSV_FIELDS = [
    "date",
    "spot",
    "log_return",
    "realized_vol_20d",
    "estr_avail_pct",
    "estr_avail_date",
    "effr_avail_pct",
    "effr_avail_date",
    "rate_gap_avail_pct",
    "rate_gap_regime",
    "estr_accrual_pct",
    "effr_accrual_pct",
    "cal_days_from_prev",
    "split",
]


def save_market_series(rows: list[MarketRow], path: Path = MARKET_SERIES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MARKET_CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "date": r.date,
                    "spot": f"{r.spot:.6f}",
                    "log_return": "" if r.log_return is None else f"{r.log_return:.8f}",
                    "realized_vol_20d": f"{r.realized_vol_20d:.6f}",
                    "estr_avail_pct": f"{r.estr_avail_pct:.4f}",
                    "estr_avail_date": r.estr_avail_date,
                    "effr_avail_pct": f"{r.effr_avail_pct:.4f}",
                    "effr_avail_date": r.effr_avail_date,
                    "rate_gap_avail_pct": f"{r.rate_gap_avail_pct:.4f}",
                    "rate_gap_regime": r.rate_gap_regime,
                    "estr_accrual_pct": f"{r.estr_accrual_pct:.4f}",
                    "effr_accrual_pct": f"{r.effr_accrual_pct:.4f}",
                    "cal_days_from_prev": str(r.cal_days_from_prev),
                    "split": r.split,
                }
            )
    tmp.replace(path)


def load_market_series(path: Path = MARKET_SERIES_PATH) -> list[MarketRow]:
    if not path.exists():
        raise FileNotFoundError(
            f"Derived market snapshot not found at {path}. Run `python -m engine.build`."
        )
    rows: list[MarketRow] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            lr_raw = rec["log_return"].strip()
            rows.append(
                MarketRow(
                    date=rec["date"],
                    spot=float(rec["spot"]),
                    log_return=None if lr_raw == "" else float(lr_raw),
                    realized_vol_20d=float(rec["realized_vol_20d"]),
                    estr_avail_pct=float(rec["estr_avail_pct"]),
                    estr_avail_date=rec["estr_avail_date"],
                    effr_avail_pct=float(rec["effr_avail_pct"]),
                    effr_avail_date=rec["effr_avail_date"],
                    rate_gap_avail_pct=float(rec["rate_gap_avail_pct"]),
                    rate_gap_regime=rec["rate_gap_regime"],
                    estr_accrual_pct=float(rec["estr_accrual_pct"]),
                    effr_accrual_pct=float(rec["effr_accrual_pct"]),
                    cal_days_from_prev=int(rec["cal_days_from_prev"]),
                    split=rec["split"],
                )
            )
    return rows
