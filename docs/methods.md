# Hedge Clock — Methods, Data Provenance, and Limitations

## 1. Objective and Scope

Hedge Clock evaluates **cost-aware and funding-aware reinforcement learning (tabular Q-learning)** against two transparent industry benchmarks — **daily Garman-Kohlhagen delta hedging** and a **delta no-trade band policy** — for hedging a short EUR/USD European call option (EUR 1,000,000 notional, 30 FX business days to expiry).

> **Important disclosure:** Historical spot FX and overnight benchmark rates are real public observations from the European Central Bank (ECB) and Federal Reserve Bank of New York. **Option prices, implied volatilities, transaction costs, and trade fills are explicitly modeled simulations, not live market quotes.**

## 2. Public Data Sources and Licensing

| Series | Provider & Key | URL | Units & Frequency | Terms / Attribution |
|---|---|---|---|---|
| EUR/USD Reference Rate | ECB `EXR.D.USD.EUR.SP00.A` | [ECB EXR API](https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?startPeriod=2019-10-01&endPeriod=2026-12-31&format=csvdata) | USD per 1 EUR, daily at 14:15 CET (4 decimals) | ECB Data Portal public statistics (reuse permitted with source attribution) |
| Euro Short-Term Rate (€STR) | ECB `EST.B.EU000A2X2A25.WT` | [ECB €STR API](https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?startPeriod=2019-10-01&endPeriod=2026-12-31&format=csvdata) | Percent p.a. (`PC`), ACT/360, TARGET2 business days (3 decimals) | ECB benchmark data (source attribution required; no warranty) |
| Effective Federal Funds Rate (EFFR) | NY Fed `EFFR` | [NY Fed EFFR API](https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json?startDate=2019-10-01&endDate=2026-12-31) | Percent p.a., ACT/360, US business days | Federal Reserve Bank of New York public API (attribution required) |

### Snapshot Coverage (latest committed build)

- **Aligned span:** `2019-10-02` to `2026-12-24` (`1,853` aligned ECB FX business days; anchored to the launch of €STR in October 2019).
- **Train / calibration split:** `<= 2023-12-29` (`1,090` rows).
- **Strictly held-out historical split:** `>= 2024-01-02` (`763` rows, `147` rolling 30-day windows at stride 5).
- **Calendar mismatches preserved without inventing observations:** 1 ECB EXR day without same-day €STR, 63 ECB EXR days without same-day EFFR (US holidays).
- **Rate-gap regimes (`EFFR - €STR`, actual range `+0.579 pp` to `+2.928 pp`):**
  - Low (`< 1.15 pp`): 549 days (29.63%, mean 0.659 pp)
  - Mid (`1.15–1.90 pp`): 747 days (40.31%, mean 1.538 pp)
  - High (`>= 1.90 pp`): 557 days (30.06%, mean 2.211 pp)
- Raw downloads are cached locally in gitignored `data/raw/`. Compact derived artifacts and SHA-256 provenance checksums live in `data/artifacts/` so a clean checkout runs completely offline.

## 3. Publication-Lag Discipline

To eliminate look-ahead leakage:

1. ECB €STR for trade date $t$ is published at **08:00 CET on $t+1$**.
2. NY Fed EFFR for effective date $t$ is published at **~09:00 ET (~15:00 CET) on $t+1$**, after the ECB 14:15 CET FX fixing.
3. **Policy decision inputs on date $t$** strictly use the most recent observation with `obs_date < t` for both €STR and EFFR (`max_estr_lag_violation_count = 0`, `max_effr_lag_violation_count = 0`; median lag 1 calendar day for both).
4. **Pricing volatility $\sigma_0$** is set once at option inception $t=0$ to the strictly backward-looking 20-day trailing realized annualized FX volatility (clamped to `[3%, 45%]`).
5. **Ex-post overnight funding accrual** over $[t-1, t)$ uses the realized overnight benchmark rate held across that interval (`<= t-1`), kept strictly separate from policy observations.

## 4. Garman-Kohlhagen Pricing and Dual-Leg Cash Reconciliation

### Continuous-Rate Conversion (ACT/360)

For remaining calendar days $d_{\text{rem}}$ to maturity, $\tau = d_{\text{rem}} / 360$. Simple annual money-market rates $r_{\text{USD}}, r_{\text{EUR}}$ (decimals) convert smoothly (including negative €STR in 2019–2022) to continuous rates:

$$r_d = \frac{\ln(1 + r_{\text{USD}}\tau)}{\tau}, \qquad r_f = \frac{\ln(1 + r_{\text{EUR}}\tau)}{\tau}$$

### European Call Price, Spot Delta, and Gamma (per 1 EUR, in USD)

$$d_1 = \frac{\ln(S/K) + (r_d - r_f + \tfrac{1}{2}\sigma_0^2)\tau}{\sigma_0\sqrt{\tau}}, \qquad d_2 = d_1 - \sigma_0\sqrt{\tau}$$

$$C = S e^{-r_f \tau}\Phi(d_1) - K e^{-r_d \tau}\Phi(d_2), \qquad \Delta_{\text{GK}} = e^{-r_f \tau}\Phi(d_1), \qquad \Gamma = \frac{e^{-r_f \tau}\phi(d_1)}{S\sigma_0\sqrt{\tau}}$$

### Funding-Aware Hedging Ledger (EUR $N = 1{,}000{,}000$ Notional)

At $t=0$, the desk sells an ATM call ($K = S_0$), receives simulated premium $C_0 = N \cdot C(S_0, K, \tau_0, r_{d,0}, r_{f,0}, \sigma_0)$ into USD cash ($B_0^{\text{pre}} = C_0$), and opens its initial spot EUR hedge $h_0$. At each subsequent step $t = 1, \dots, T-1$ over actual calendar days $\Delta d_t$:

- **USD cash funding leg:** $I_t^{\text{USD}} = B_{t-1} \cdot r_{t-1}^{\text{USD}} \cdot \frac{\Delta d_t}{360}$
- **EUR spot hedge carry leg (swept to USD at $S_t$):** $I_t^{\text{EUR,USD}} = h_{t-1} \cdot r_{t-1}^{\text{EUR}} \cdot \frac{\Delta d_t}{360} \cdot S_t$
- **Spot trade & proportional one-way fee:** $\Delta h_t = h_t - h_{t-1}$, $c_t = |\Delta h_t| S_t \cdot (\text{cost\_bps} / 10{,}000)$
- **Updated USD cash:** $B_t = B_{t-1} + I_t^{\text{USD}} + I_t^{\text{EUR,USD}} - \Delta h_t S_t - c_t$
- **Mark-to-market P&L:** $\Pi_t = B_t + h_t S_t - C_t$

At expiry $t=T$, final overnight funding accrues, $h_{T-1}$ is unwound at $S_T$ (paying liquidation fee $c_T$), and the European call payoff $P_T = N \max(S_T - K, 0)$ is settled in USD. Every simulation enforces the exact accounting identity:

$$B_T = C_0 + \sum_{t=0}^{T-1} h_t(S_{t+1} - S_t) + \sum_{t=1}^{T} I_t^{\text{USD}} + \sum_{t=1}^{T} I_t^{\text{EUR,USD}} - \sum_{t=0}^{T} c_t - P_T$$

Observed maximum reconciliation residual across all simulated and historical runs is `< 1.4e-9 USD`.

## 5. Cost-Aware Tabular Q-Learning Policy

- **Algorithm:** Model-free tabular Q-learning with Robbins-Monro visit-decayed step size $\alpha(s,a) = \max(0.015, 0.60 / (1 + 0.02 n(s,a)))$ and discount $\gamma = 0.99$.
- **Training set:** `80,000` simulated 30-step episodes calibrated strictly to training rows `<= 2023-12-29` (seed `20240101`). 25% of episodes include realized-vs-pricing vol mismatch (`1.1x–1.4x`) so the agent experiences short-gamma tail risk.
- **State space (`9 × 4 × 3 × 2 × 5 = 1,080` states, 100.0% visited, 2,320,000 updates):**
  - Hedge deviation $h_{t-1}/N - \Delta_t^{\text{GK}}$: 9 bins (`edges: -0.28, -0.18, -0.10, -0.04, 0.04, 0.10, 0.18, 0.28`)
  - Normalized time remaining $\tau_t / \tau_0$: 4 bins (`edges: 0.20, 0.45, 0.75`)
  - Rate-gap regime (`EFFR - €STR`): 3 bins (`edges: 1.15, 1.90 pp`)
  - Gamma regime: near-ATM (`0.25 <= delta <= 0.75`) vs wing
  - Transaction cost level: 5 discrete levels (`0, 2, 5, 10, 15 bps`)
- **Action space:** 5 fractional gap closures $a \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$, setting $h_t/N = h_{t-1}/N + a (\Delta_t^{\text{GK}} - h_{t-1}/N)$.
- **Step reward (mean-variance, scaled to bps of initial notional):** $R_{t+1} = \Delta \Pi_{t+1}^{\text{bps}} - \frac{\kappa}{2} (\Delta \Pi_{t+1}^{\text{bps}})^2$ with $\kappa = 0.045$.
- **Learned cost-awareness:** Mean block reward improves from `-38.64` (first 8k episodes) to `-33.74` (last 8k episodes). Share of states choosing HOLD (`a=0.00`) rises monotonically with transaction cost (`4.6%` at 0 bps → `12.5%` at 15 bps), while FULL SNAP (`a=1.00`) falls (`41.2%` → `24.1%`).

### Held-Out Benchmark Summary (4.0 bps One-Way Cost)

- **Historical rolling OOS (`147` real 30-day windows, `2024-01-02` to `2026-12-24`):**
  - Q-Learning: mean `-$1,060`, CVaR 5% `-$8,819`, RMSE `$4,062`, turnover `212.8%`, tx cost `$956`
  - Daily GK Delta: mean `-$1,443`, CVaR 5% `-$9,903`, RMSE `$4,227`, turnover `259.2%`, tx cost `$1,164`
  - 8% Delta Band: mean `-$1,408`, CVaR 5% `-$10,406`, RMSE `$4,373`, turnover `218.6%`, tx cost `$981`
- **Matched held-out simulated paths (`200` paths, seed `20261227`):**
  - At `0 bps`: Daily GK delta has lower RMSE (`$2,817` vs `$2,937`).
  - At `4 bps`: Q-Learning beats GK delta (`-$1,824` vs `-$1,996`, `-50.4 pp` turnover); 8% Band is slightly higher (`-$1,710`, CVaR 5% `-$9,560` vs `-$10,237`).
  - At `8–15 bps`: Q-Learning outperforms both GK delta (`+$503` to `+$893`/option) and 8% Band (`+$20` to `+$64`/option) on mean net P&L, reducing fee drag substantially.

## 6. Rebuild and Verification Commands

```powershell
# Install locked Python 3.11 environment
uv sync --python 3.11

# Rebuild from cached raw files (or add --refresh to re-download ECB/NY Fed APIs)
uv run --locked python -m engine.build

# Run tests, lint, and format checks
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

## 7. Limitations

1. **Simulated option prices & fills:** Public APIs do not supply historical EUR/USD OTC implied volatility smiles, bid/ask spreads, or intraday liquidity. Option premiums and MTM values use constant-at-inception realized vol ($\sigma_0$) in Garman-Kohlhagen.
2. **Proportional transaction costs only:** Market impact, quote skew, minimum ticket sizes, and intraday execution timing are not modeled.
3. **Unsecured overnight proxies:** €STR and EFFR approximate funding rates on both legs; real prime-brokerage/CSA collateral curves and cross-currency basis spreads can differ materially.
4. **Discretization & horizon:** The Q-table is trained specifically for a 30-business-day ATM call with 9 deviation bins and 5 discrete cost levels (intermediate cost controls snap to the nearest trained cost bucket). Results do not generalize verbatim to exotics, multi-option books, or live trading.
5. **Exploratory historical windows:** Three named windows (Mar 2020, Sep 2022, Oct 2023) fall inside the `<= 2023-12-29` calibration period and are explicitly labeled `in_sample_event`; post-2023 windows and the 147 rolling windows are strictly `held_out`.
