"""Tests for Garman-Kohlhagen pricing, Greeks, dual-leg funding, and cash reconciliation."""

from __future__ import annotations

import math

import pytest

from engine.ledger import (
    HedgePathData,
    make_band_policy,
    make_daily_gk_policy,
    simulate_hedge_path,
)
from engine.pricing import days_to_tau, gk_call_price_and_greeks, simple_mm_to_continuous


def test_gk_call_matches_finite_difference_delta_and_gamma() -> None:
    s = 1.085
    k = 1.08
    tau = days_to_tau(42.0)
    r_usd = 0.053
    r_eur = 0.039
    sigma = 0.08
    eps = 1e-4

    price, delta, gamma = gk_call_price_and_greeks(s, k, tau, r_usd, r_eur, sigma)
    p_up, d_up, _ = gk_call_price_and_greeks(s + eps, k, tau, r_usd, r_eur, sigma)
    p_dn, d_dn, _ = gk_call_price_and_greeks(s - eps, k, tau, r_usd, r_eur, sigma)

    fd_delta = (p_up - p_dn) / (2.0 * eps)
    fd_gamma = (d_up - d_dn) / (2.0 * eps)

    assert price > max(0.0, s - k) * 0.5
    assert 0.0 < delta < 1.0
    assert math.isclose(delta, fd_delta, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(gamma, fd_gamma, rel_tol=1e-4, abs_tol=1e-4)


def test_gk_call_handles_negative_eur_rate_and_expiry() -> None:
    # Negative €STR as observed in 2019-2022
    price, delta, gamma = gk_call_price_and_greeks(
        spot=1.10,
        strike=1.10,
        tau=days_to_tau(30.0),
        r_usd_decimal=0.015,
        r_eur_decimal=-0.0055,
        sigma=0.07,
    )
    assert price > 0.0
    assert 0.45 < delta < 0.70
    assert gamma > 0.0

    # At expiry
    p_itm, d_itm, g_itm = gk_call_price_and_greeks(1.12, 1.10, 0.0, 0.05, 0.03, 0.07)
    assert math.isclose(p_itm, 0.02, abs_tol=1e-12)
    assert d_itm == 1.0
    assert g_itm == 0.0

    p_otm, d_otm, _ = gk_call_price_and_greeks(1.08, 1.10, 0.0, 0.05, 0.03, 0.07)
    assert p_otm == 0.0
    assert d_otm == 0.0

    # Continuous conversion matches ACT/360 growth factor
    tau = 30.0 / 360.0
    rc = simple_mm_to_continuous(-0.0055, tau)
    assert math.isclose(math.exp(rc * tau), 1.0 + (-0.0055) * tau, rel_tol=1e-12)


def test_gk_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        gk_call_price_and_greeks(0.0, 1.0, 0.1, 0.05, 0.03, 0.07)
    with pytest.raises(ValueError):
        gk_call_price_and_greeks(1.0, 1.0, 0.1, 0.05, 0.03, 0.0)


def test_dual_leg_funding_and_exact_cash_reconciliation() -> None:
    # Constructed deterministic 3-step path to verify funding signs & exact identity
    path = HedgePathData(
        path_id="unit_test_path",
        source_type="simulated",
        dates=("D+00", "D+01", "D+02", "D+03"),
        spots=(1.1000, 1.1120, 1.0980, 1.1250),
        cal_days_step=(0, 1, 3, 1),  # includes a 3-day weekend accrual
        r_eur_avail_pct=(3.0, 3.0, 3.0, 3.0),
        r_usd_avail_pct=(5.0, 5.0, 5.0, 5.0),
        r_eur_accrual_pct=(3.0, 3.0, 3.0, 3.0),
        r_usd_accrual_pct=(5.0, 5.0, 5.0, 5.0),
        sigma_0=0.08,
        strike=1.1000,
        notional_eur=1_000_000.0,
    )

    for policy_name, fn in [
        ("gk_delta", make_daily_gk_policy()),
        ("band_10pct", make_band_policy(0.10)),
    ]:
        for cost_bps in (0.0, 4.0, 12.0):
            res = simulate_hedge_path(path, policy_name, fn, cost_bps=cost_bps, record_steps=True)
            # Holding long EUR funded by short USD cash -> negative USD funding, positive EUR funding
            assert res.usd_funding_total_usd < 0.0
            assert res.eur_funding_total_usd > 0.0
            assert abs(res.recon_residual_usd) < 1e-6
            assert math.isclose(
                res.net_pnl_usd,
                res.premium_received_usd
                + res.spot_trading_pnl_usd
                + res.usd_funding_total_usd
                + res.eur_funding_total_usd
                - res.tx_cost_total_usd
                - res.payoff_settled_usd,
                abs_tol=1e-6,
            )
            if cost_bps == 0.0:
                assert res.tx_cost_total_usd == 0.0
            else:
                assert res.tx_cost_total_usd > 0.0
            assert len(res.steps) == 4
            assert res.steps[-1].action_label == "unwind_settle"
            assert res.steps[-1].target_hedge_ratio == 0.0
