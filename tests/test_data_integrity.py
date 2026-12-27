"""Tests for real data snapshot integrity, provenance, and publication-lag discipline."""

from __future__ import annotations

import json
import math

from engine.config import (
    EDA_SUMMARY_PATH,
    EVAL_SUMMARY_PATH,
    MANIFEST_PATH,
    MARKET_SERIES_PATH,
    OOS_START_DATE,
    Q_POLICY_PATH,
    TRAIN_END_DATE,
)
from engine.data import load_market_series
from engine.ingest import sha256_file
from engine.simulate import build_rolling_oos_windows, calibrate_from_train


def test_committed_artifacts_exist_and_match_manifest() -> None:
    assert MANIFEST_PATH.exists()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["project"] == "hedge-clock"
    assert manifest["option_model"]["publication_lag_rule"]

    for key, info in manifest["artifacts"].items():
        path = MANIFEST_PATH.parent.parent.parent / info["path"]
        assert path.exists(), f"Missing artifact for {key}: {path}"
        assert sha256_file(path) == info["sha256"], f"Checksum mismatch for {key}"

    assert MARKET_SERIES_PATH.exists()
    assert Q_POLICY_PATH.exists()
    assert EDA_SUMMARY_PATH.exists()
    assert EVAL_SUMMARY_PATH.exists()


def test_market_series_schema_monotonic_and_finite() -> None:
    rows = load_market_series()
    assert len(rows) >= 1000
    assert rows[0].date >= "2019-10-02"

    for i, r in enumerate(rows):
        if i > 0:
            assert r.date > rows[i - 1].date, "Dates must be strictly ascending"
            assert r.cal_days_from_prev >= 1
            assert r.log_return is not None and math.isfinite(r.log_return)
        assert 0.7 < r.spot < 1.6, f"Unexpected EUR/USD spot {r.spot} on {r.date}"
        assert 0.03 <= r.realized_vol_20d <= 0.45
        assert -2.0 <= r.estr_avail_pct <= 10.0
        assert -1.0 <= r.effr_avail_pct <= 12.0
        assert math.isfinite(r.rate_gap_avail_pct)
        assert abs(r.rate_gap_avail_pct - (r.effr_avail_pct - r.estr_avail_pct)) < 1e-3
        assert r.rate_gap_regime in {"low", "mid", "high"}
        assert r.split in {"train", "held_out", "gap"}


def test_strict_publication_lag_no_lookahead() -> None:
    rows = load_market_series()
    for r in rows:
        # Both ECB €STR and NY Fed EFFR are published T+1, so policy inputs must come strictly before t.
        assert r.estr_avail_date < r.date, f"€STR lag violation on {r.date}: {r.estr_avail_date}"
        assert r.effr_avail_date < r.date, f"EFFR lag violation on {r.date}: {r.effr_avail_date}"


def test_train_and_held_out_split_disjoint() -> None:
    rows = load_market_series()
    train_dates = [r.date for r in rows if r.split == "train"]
    oos_dates = [r.date for r in rows if r.split == "held_out"]
    assert len(train_dates) >= 800
    assert len(oos_dates) >= 300
    assert max(train_dates) <= TRAIN_END_DATE
    assert min(oos_dates) >= OOS_START_DATE

    cal = calibrate_from_train(rows)
    assert cal["train_end"] <= TRAIN_END_DATE  # type: ignore[operator]

    windows = build_rolling_oos_windows(rows, stride=5)
    assert len(windows) >= 20
    for w in windows:
        assert w.dates[0] >= OOS_START_DATE
        # Verify publication lag preserved inside window slices
        for d, ed, fd in zip(w.dates, w.estr_avail_dates, w.effr_avail_dates, strict=True):
            assert ed < d
            assert fd < d


def test_eda_summary_records_zero_lag_violations() -> None:
    eda = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    lag_check = eda["data_quality"]["publication_lag_check"]
    assert lag_check["max_estr_lag_violation_count"] == 0
    assert lag_check["max_effr_lag_violation_count"] == 0
    assert eda["daily_log_returns"]["annualized_vol_pct"] > 0
    assert set(eda["rate_gap_regimes"].keys()) == {"low", "mid", "high"}
