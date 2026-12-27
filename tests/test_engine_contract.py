"""Tests for the public engine.catalog() and engine.analyze(params) service contract."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from engine import analyze, catalog


def _assert_json_safe_and_finite(obj: Any, path: str = "root") -> None:
    if obj is None or isinstance(obj, (str, bool, int)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_json_safe_and_finite(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-string dict key at {path}: {k!r}"
            _assert_json_safe_and_finite(v, f"{path}.{k}")
        return
    raise AssertionError(f"Non-JSON-safe value at {path}: {type(obj)} ({obj!r})")


def test_catalog_contract() -> None:
    cat = catalog()
    _assert_json_safe_and_finite(cat)
    json.dumps(cat, allow_nan=False)

    required_keys = {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    assert set(cat.keys()) == required_keys
    assert cat["source_url"].startswith("https://")
    assert isinstance(cat["methods"], list) and len(cat["methods"]) >= 3
    assert all(isinstance(m, str) for m in cat["methods"])

    controls = cat["controls"]
    assert 3 <= len(controls) <= 6
    keys_seen = set()
    for ctrl in controls:
        assert {"key", "label", "type", "default"}.issubset(ctrl.keys())
        keys_seen.add(ctrl["key"])
        if ctrl["type"] == "select":
            vals = [opt["value"] for opt in ctrl["options"]]
            assert ctrl["default"] in vals
            assert all(isinstance(v, str) for v in vals)
        elif ctrl["type"] == "range":
            assert ctrl["min"] <= ctrl["default"] <= ctrl["max"]
            assert ctrl["step"] > 0
    assert {"scenario", "cost_bps", "band_pct", "baseline", "path_index"} == keys_seen


def test_analyze_default_contract() -> None:
    res = analyze({})
    _assert_json_safe_and_finite(res)
    json.dumps(res, allow_nan=False)

    assert set(res.keys()) == {"metrics", "chart", "rows", "note", "extra"}
    metrics = res["metrics"]
    assert isinstance(metrics, list) and len(metrics) == 4
    for m in metrics:
        assert set(m.keys()) == {"label", "value", "unit", "detail"}
        assert isinstance(m["label"], str)
        assert m["value"] is None or isinstance(m["value"], (int, float))
        assert isinstance(m["unit"], str)
        assert isinstance(m["detail"], str)

    chart = res["chart"]
    assert set(chart.keys()) == {"title", "unit", "a", "b", "points"}
    assert 12 <= len(chart["points"]) <= 500
    for pt in chart["points"]:
        assert {"x", "a", "b"} == set(pt.keys())
        assert isinstance(pt["x"], str)

    rows = res["rows"]
    assert isinstance(rows, list) and len(rows) == 31
    header_keys = list(rows[0].keys())
    for row in rows:
        assert list(row.keys()) == header_keys
        for val in row.values():
            assert isinstance(val, (str, int, float, bool)) or val is None

    assert isinstance(res["note"], str) and "simulated" in res["note"].lower()
    assert isinstance(res["extra"], dict)
    assert res["extra"]["window_info"]["simulated_option_prices"] is True
    assert abs(res["extra"]["cash_reconciliation"]["q_learning"]["recon_residual_usd"]) < 1e-4


def test_analyze_controls_change_outcomes() -> None:
    base = analyze(
        {
            "scenario": "sim_oos",
            "cost_bps": 2.0,
            "band_pct": 8.0,
            "baseline": "gk_delta",
            "path_index": 0,
        }
    )
    high_cost = analyze(
        {
            "scenario": "sim_oos",
            "cost_bps": 12.0,
            "band_pct": 8.0,
            "baseline": "gk_delta",
            "path_index": 0,
        }
    )
    assert high_cost["metrics"][0]["value"] < base["metrics"][0]["value"]
    assert high_cost["metrics"][2]["value"] != base["metrics"][2]["value"]

    band_tight = analyze(
        {"scenario": "sim_oos", "cost_bps": 4.0, "band_pct": 2.0, "baseline": "band"}
    )
    band_wide = analyze(
        {"scenario": "sim_oos", "cost_bps": 4.0, "band_pct": 20.0, "baseline": "band"}
    )
    assert (
        band_wide["extra"]["policy_comparison"]["band"]["mean_turnover_pct"]
        < band_tight["extra"]["policy_comparison"]["band"]["mean_turnover_pct"]
    )

    hist = analyze(
        {
            "scenario": "hist_2022_parity",
            "cost_bps": 4.0,
            "band_pct": 8.0,
            "baseline": "gk_delta",
            "path_index": 5,
        }
    )
    assert hist["extra"]["window_info"]["source_type"] == "historical"
    assert "clamped" in hist["note"].lower() or "single event window" in hist["note"].lower()

    oos_hist = analyze({"scenario": "hist_all_oos", "cost_bps": 4.0, "path_index": 199})
    assert "clamped" in oos_hist["note"].lower()
    assert oos_hist["extra"]["window_info"]["source_type"] == "historical"


def test_analyze_invalid_params_raise_value_error() -> None:
    bad_inputs = [
        {"scenario": "nonexistent"},
        {"baseline": "magic"},
        {"cost_bps": -1.0},
        {"cost_bps": 25.0},
        {"cost_bps": float("nan")},
        {"cost_bps": True},
        {"band_pct": 0.0},
        {"band_pct": 50.0},
        {"path_index": -1},
        {"path_index": 999},
        {"path_index": 1.5},
        {"path_index": False},
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            analyze(bad)
