"""Garman-Kohlhagen European FX call pricing and Greeks (USD per 1 EUR).

All option marks and Greeks are explicitly SIMULATED model values based on
realized trailing volatility and lagged money-market benchmark rates (€STR, EFFR),
not live market quotes.
"""

from __future__ import annotations

import math

from engine.config import MONEY_MARKET_DAY_COUNT

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def norm_pdf(x: float) -> float:
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)


def simple_mm_to_continuous(rate_decimal: float, tau: float) -> float:
    """Convert an ACT/360 simple money-market rate to continuously compounded rate over tau.

    Handles negative €STR rates safely while guarding tau -> 0 and extreme negative products.
    """
    if tau <= 1e-8:
        return rate_decimal
    growth = 1.0 + rate_decimal * tau
    if growth <= 1e-6:
        raise ValueError(
            f"Invalid discount growth factor {growth} for rate={rate_decimal}, tau={tau}"
        )
    return math.log(growth) / tau


def days_to_tau(calendar_days: float) -> float:
    """Convert remaining calendar days to ACT/360 year fraction."""
    return max(0.0, calendar_days / MONEY_MARKET_DAY_COUNT)


def gk_call_price_and_greeks(
    spot: float,
    strike: float,
    tau: float,
    r_usd_decimal: float,
    r_eur_decimal: float,
    sigma: float,
) -> tuple[float, float, float]:
    """Return (price_usd_per_eur, spot_delta, gamma) for a European call on EUR/USD.

    - spot, strike: USD per 1 EUR
    - tau: ACT/360 time to maturity in years
    - r_usd_decimal: domestic (USD) simple annual rate (e.g., 0.0533 for 5.33%)
    - r_eur_decimal: foreign (EUR) simple annual rate (e.g., 0.0390 for 3.90%)
    - sigma: annualized volatility (e.g., 0.07 for 7%)
    """
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError(f"Spot and strike must be positive; got S={spot}, K={strike}")
    if sigma <= 0.0:
        raise ValueError(f"Volatility must be positive; got sigma={sigma}")

    if tau <= 1e-9:
        price = max(spot - strike, 0.0)
        delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        return price, delta, 0.0

    r_d = simple_mm_to_continuous(r_usd_decimal, tau)
    r_f = simple_mm_to_continuous(r_eur_decimal, tau)
    vol_sqrt_t = sigma * math.sqrt(tau)
    d1 = (math.log(spot / strike) + (r_d - r_f + 0.5 * sigma * sigma) * tau) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    df_f = math.exp(-r_f * tau)
    df_d = math.exp(-r_d * tau)
    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)

    price = spot * df_f * nd1 - strike * df_d * nd2
    # Spot-EUR delta (self-financing with EUR funding leg earning r_f)
    delta = df_f * nd1
    gamma = df_f * norm_pdf(d1) / (spot * vol_sqrt_t)
    return price, delta, gamma
