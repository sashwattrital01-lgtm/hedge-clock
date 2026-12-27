# Hedge Clock architecture

## Decision

Reinforcement learning for derivative hedging. Historical USD per EUR from ECB EXR.D.USD.EUR.SP00.A, ECB EST.B.EU000A2X2A25.WT and NY Fed EFFR APIs (see ../CONTEXT.md working links). Respect publication lag. Model EUR/USD European call, transaction costs, funding on both legs. Implement genuine trained cost-aware Q learning policy, compare daily Garman-Kohlhagen delta and a band policy, test matched held-out simulated paths plus historical windows. Include net error, worst 5% tail, turnover and trade-level cash reconciliation. Rate-gap regimes and event weeks if possible. Controls for costs, band, historical window or path choice. See #3. Clearly mark simulated FX option prices.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
