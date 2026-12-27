"""Configuration, verified public data sources, and analytical constants."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = DATA_DIR / "artifacts"

MARKET_SERIES_PATH = ARTIFACTS_DIR / "market_series.csv"
Q_POLICY_PATH = ARTIFACTS_DIR / "q_policy.json"
EDA_SUMMARY_PATH = ARTIFACTS_DIR / "eda_summary.json"
EVAL_SUMMARY_PATH = ARTIFACTS_DIR / "eval_summary.json"
MANIFEST_PATH = ARTIFACTS_DIR / "manifest.json"

# Raw cache filenames (gitignored)
RAW_EXR_PATH = RAW_DIR / "ecb_exr_usd_eur.csv"
RAW_ESTR_PATH = RAW_DIR / "ecb_estr.csv"
RAW_EFFR_PATH = RAW_DIR / "nyfed_effr.json"

# Verified public API endpoints (documented in portfolio root CONTEXT.md)
# €STR launched on 2019-10-02, which anchors the common start date.
FETCH_START_DATE = "2019-10-01"
FETCH_END_DATE = "2026-12-31"

ECB_EXR_BASE_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
ECB_ESTR_BASE_URL = "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT"
NYFED_EFFR_BASE_URL = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"

SOURCE_URLS = {
    "ecb_exr": f"{ECB_EXR_BASE_URL}?startPeriod={FETCH_START_DATE}&endPeriod={FETCH_END_DATE}&format=csvdata",
    "ecb_estr": f"{ECB_ESTR_BASE_URL}?startPeriod={FETCH_START_DATE}&endPeriod={FETCH_END_DATE}&format=csvdata",
    "nyfed_effr": f"{NYFED_EFFR_BASE_URL}?startDate={FETCH_START_DATE}&endDate={FETCH_END_DATE}",
}

# Contract and hedging conventions
NOTIONAL_EUR = 1_000_000.0
OPTION_HORIZON_STEPS = 30  # 30 ECB FX business days (~6 calendar weeks)
TRADING_DAYS_PER_YEAR = 252.0
MONEY_MARKET_DAY_COUNT = 360.0  # ACT/360 for EUR (€STR) and USD (EFFR)
MIN_VOL = 0.03
MAX_VOL = 0.45
VOL_LOOKBACK_DAYS = 20  # trailing realized volatility window (strictly backward-looking)

# Train / calibration vs strictly held-out historical split
# Training/calibration uses observations strictly through 2023-12-29.
# Out-of-sample historical windows begin on or after 2024-01-02.
TRAIN_END_DATE = "2023-12-29"
OOS_START_DATE = "2024-01-02"

# Simulation settings (separate seeds for RL training vs held-out evaluation)
TRAIN_SEED = 20240101
EVAL_SEED = 20261227
N_EVAL_PATHS = 200
SIM_CALENDAR_STEP_DAYS = 365.25 / TRADING_DAYS_PER_YEAR

# RL MDP discretization (tabular cost-aware Q-learning)
DEVIATION_EDGES = (-0.28, -0.18, -0.10, -0.04, 0.04, 0.10, 0.18, 0.28)
TIME_EDGES = (0.20, 0.45, 0.75)  # fraction of horizon remaining
# Data-grounded EFFR - €STR regimes (actual 2019-2026 range: 0.58 pp to 2.93 pp)
RATE_GAP_EDGES = (1.15, 1.90)  # USD - EUR annualized percentage points (EFFR - €STR)
# Training cost levels in bps (one-way proportional fee on USD notional traded)
COST_LEVELS_BPS = (0.0, 2.0, 5.0, 10.0, 15.0)
# Fractional gap closure actions: h_new = h_prev + a * (delta_gk - h_prev)
RL_ACTIONS = (0.0, 0.25, 0.50, 0.75, 1.0)
# Risk-aversion parameter kappa for incremental mean-variance reward
# Scaled to bps of notional so R = dPi_bps - 0.5 * kappa * dPi_bps^2
RL_RISK_AVERSION = 0.045
RL_EPISODES = 80_000
RL_GAMMA = 0.99

# Named historical regimes / event windows (target start dates; snapped forward to next ECB business day)
HISTORICAL_WINDOWS = {
    "hist_2020_covid": {
        "label": "Mar 2020 COVID shock (in-sample regime)",
        "target_start": "2020-02-24",
        "split": "in_sample_event",
    },
    "hist_2022_parity": {
        "label": "Sep 2022 EUR/USD parity & hike cycle (in-sample)",
        "target_start": "2022-08-22",
        "split": "in_sample_event",
    },
    "hist_2023_wide_gap": {
        "label": "Oct 2023 wide rate gap (in-sample)",
        "target_start": "2023-09-25",
        "split": "in_sample_event",
    },
    "hist_2024_easing": {
        "label": "Jun 2024 ECB/Fed easing divergence (held-out)",
        "target_start": "2024-06-03",
        "split": "held_out",
    },
    "hist_2025_vol": {
        "label": "Mar 2025 tariff & FX vol spike (held-out)",
        "target_start": "2025-03-03",
        "split": "held_out",
    },
    "hist_latest_oos": {
        "label": "Latest 30-day window (held-out)",
        "target_start": "LATEST",
        "split": "held_out",
    },
}

DEFAULT_PARAMS = {
    "scenario": "sim_oos",
    "cost_bps": 4.0,
    "band_pct": 8.0,
    "baseline": "gk_delta",
    "path_index": 0,
}

# Reconcile tolerances
RECON_TOL_USD = 1e-4
