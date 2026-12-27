# Hedge Clock

## Decision and scope

Reinforcement learning for derivative hedging. Historical USD per EUR from ECB EXR.D.USD.EUR.SP00.A, ECB EST.B.EU000A2X2A25.WT and NY Fed EFFR APIs (see ../CONTEXT.md working links). Respect publication lag. Model EUR/USD European call, transaction costs, funding on both legs. Implement genuine trained cost-aware Q learning policy, compare daily Garman-Kohlhagen delta and a band policy, test matched held-out simulated paths plus historical windows. Include net error, worst 5% tail, turnover and trade-level cash reconciliation. Rate-gap regimes and event weeks if possible. Controls for costs, band, historical window or path choice. See #3. Clearly mark simulated FX option prices.

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.

## Module log

### 2026-12-27 — Analytical core handoff (`feat/analytics`)

- **Modules (`engine/`):**
  - `engine/__init__.py`: exports `catalog()` and `analyze(params)`
  - `engine/config.py`: verified ECB/NY Fed URLs, ACT/360 and EUR 1M notional conventions, train/OOS split dates (`<= 2023-12-29` vs `>= 2024-01-02`), RL state/action discretization, named historical windows
  - `engine/ingest.py`: resilient `httpx` fetcher (timeouts, retries, schema/range validation, atomic writes) caching raw files in gitignored `data/raw/`
  - `engine/data.py`: calendar alignment on ECB FX business days, strict prior-date publication lag (`obs_date < trade_date t`) for both €STR and EFFR policy inputs, trailing 20d realized vol, rate-gap regimes (`< 1.15 pp`, `1.15–1.90 pp`, `>= 1.90 pp`)
  - `engine/pricing.py`: Garman-Kohlhagen European call price, spot delta, gamma, and ACT/360 simple-to-continuous rate conversion (negative €STR safe)
  - `engine/ledger.py`: funding-aware short call hedging simulator (separate USD EFFR cash leg and EUR €STR hedge leg swept to USD), proportional transaction costs, exact zero-residual cash reconciliation (`max_recon_residual < 1.4e-9 USD`), daily GK delta and band benchmarks
  - `engine/simulate.py`: train-only calibration, deterministic matched held-out simulated path generator (separate seeds: train `20240101`, eval `20261227`), named historical windows, and rolling OOS window extractor
  - `engine/rl.py`: genuine tabular cost-aware, funding-aware Q-learning trainer (mean-variance step reward, Robbins-Monro visit-decayed step size, 80,000 episodes, 1,080/1,080 states visited, 2,320,000 updates) and JSON policy serialization
  - `engine/eda.py`: reproducible scripted EDA producing `data/artifacts/eda_summary.json`
  - `engine/build.py`: repeatable CLI (`python -m engine.build [--refresh] [--skip-train]`)
  - `engine/analysis.py`: offline cached `catalog()` and `analyze(params)` contract (zero network/training per call)
- **Committed offline artifacts (`data/artifacts/`):**
  - `market_series.csv` (1,853 aligned ECB business days, `2019-10-02` to `2026-12-24`; 1,090 train, 763 held-out)
  - `q_policy.json` (trained Q-table, visit counts, reward curve, action shares by cost, provenance)
  - `eda_summary.json` (spot/return/vol/rate stats, 0 publication-lag violations, 3 rate-gap regimes, top 5 daily moves)
  - `eval_summary.json` (simulated OOS cost grid 0–15 bps, 147 rolling historical OOS windows at 4 bps, 6 named event windows)
  - `manifest.json` (source URLs, fetch timestamps, POSIX paths, SHA-256 checksums, option model disclosure)
- **Documentation & tests:** `docs/methods.md`, `tests/test_data_integrity.py`, `tests/test_pricing_ledger.py`, `tests/test_rl_and_backtest.py`, `tests/test_engine_contract.py`
- **Data provenance & dates:**
  - ECB EXR (`EXR.D.USD.EUR.SP00.A`): 1,854 valid rows retrieved `2026-12-27T04:46:09Z`
  - ECB €STR (`EST.B.EU000A2X2A25.WT`): 1,853 valid rows retrieved `2026-12-27T04:46:09Z`
  - NY Fed EFFR (`EFFR`): 1,814 valid rows retrieved `2026-12-27T04:46:09Z`
  - Aligned common snapshot: `2019-10-02` → `2026-12-24` (1,853 rows; 1 ex-post EXR day without same-day €STR, 63 without same-day EFFR; 0 lag violations)
- **Actual benchmark metrics (4.0 bps one-way cost, EUR 1,000,000 simulated ATM call, 30 trading days):**
  - Default `analyze({})` (`sim_oos`, 200 matched held-out paths, seed `20261227`, baseline `gk_delta`):
    - Q-Learning Mean Net P&L: `-1,824.20 USD` (`+171 USD` vs Daily GK Delta `-1,995.57 USD`; 8% Band `-1,709.57 USD`)
    - Q-Learning Worst 5% Tail (CVaR): `-10,237.00 USD` (`-569 USD` vs GK `-9,667.54 USD`; 8% Band `-9,560.09 USD`)
    - Q-Learning Mean Turnover: `238.4%` (`-50.4 pp` vs GK `288.8%`; 8% Band `243.9%`)
    - Q-Learning Net Funding Carry: `-981.32 USD` (USD leg `-1,728.34 USD`, EUR leg `+747.02 USD`, max recon residual `< 1.1e-9 USD`)
  - Higher-cost simulated OOS (`8 / 12 / 15 bps`): Q-Learning beats both GK Delta (`+503` / `+745` / `+893 USD`) and 8% Band (`+20` / `+64` / `+64 USD`) on mean net P&L.
  - Historical rolling held-out OOS (`147` real 30-day windows, `2024-01-02` to `2026-12-24`, `4.0 bps`):
    - Q-Learning: mean `-1,060.44 USD`, CVaR5 `-8,819.37 USD`, RMSE `4,062.21 USD`, turnover `212.8%`
    - Daily GK Delta: mean `-1,443.08 USD`, CVaR5 `-9,902.64 USD`, RMSE `4,227.01 USD`, turnover `259.2%`
    - 8% Delta Band: mean `-1,408.18 USD`, CVaR5 `-10,406.31 USD`, RMSE `4,373.34 USD`, turnover `218.6%`
  - Learned cost-awareness: HOLD action share rises monotonically `4.6%` (0 bps) → `12.5%` (15 bps); FULL snap falls `41.2%` → `24.1%`. Mean training reward rises `-38.64` → `-33.74`.
- **Service interface:**
  - `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}` with 5 controls: `scenario` (`select`), `cost_bps` (`range 0–15 step 0.5 default 4`), `band_pct` (`range 1–25 step 1 default 8`), `baseline` (`select: gk_delta|band`), `path_index` (`range 0–199 step 1 default 0`).
  - `analyze(params)` returns `{metrics[4], chart{title,unit,a,b,points[31]}, rows[31], note, extra{params, evaluation_mode, window_info, policy_comparison, cash_reconciliation, rate_gap_regimes, cost_sensitivity_curve, rl_training}}`.
  - No `custom_routes(app)` required; `service.py` and web UI untouched.
- **Refresh & verify commands:**
  - `uv sync --python 3.11`
  - `uv run --locked python -m engine.build` (add `--refresh` to re-fetch live ECB/NY Fed APIs)
  - `uv run --locked pytest -q` → `16 passed in 7.79s`
  - `uv run --locked ruff check .` → `All checks passed!`
  - `uv run --locked ruff format --check .` → `18 files already formatted`
- **Limitations:** Option prices, implied vols (constant-at-inception 20d realized vol), transaction costs, and fills are simulated (not live quotes); unsecured overnight benchmarks proxy dual-leg funding; intermediate `cost_bps` snap to nearest trained Q-table cost bucket (`0, 2, 5, 10, 15 bps`); three named stress windows (`2020, 2022, 2023`) are labeled `in_sample_event`. See `docs/methods.md`.

## Service integration

Verified e667369 with the FastAPI service on 27 December 2026. The 29 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. `Experience.tsx` implements the hedging under friction view. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 29 Python tests and 4 browser tests, including all 5 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
