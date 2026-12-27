# Hedge Clock

**Reinforcement learning for FX option hedging**

Compare the cost of adjusting a hedge with the risk of waiting. Walk through one currency path, inspect daily trades, change the cost assumption and compare the learned policy with a daily or banded delta rule.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![Hedge Clock dashboard showing hedging under friction for the default scenario](docs/desktop.png)

## What the default run shows

The default policy improves mean P&L by about $171 relative to daily delta hedging, but its average loss in the worst 5% of paths is about $569 larger. Both depend on the simulated option and the assumed costs.

| Measure | Result |
| --- | ---: |
| Mean Net P&L | -1,824.2 USD |
| Worst 5% Tail (CVaR) | -10,237 USD |
| Mean Turnover | 238.4% |
| Net Funding Carry | -981.32 USD |

`scenario=sim_oos` · `cost_bps=4.0` · `band_pct=8.0` · `baseline=gk_delta` · `path_index=0`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/hedge-clock.git
cd hedge-clock
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t hedge-clock .
docker run --rm -p 127.0.0.1:8000:8000 hedge-clock
```

## Method and scope

The learned policy moves a fraction of the gap between the current hedge and the Garman–Kohlhagen delta. The cash ledger charges proportional trading costs and accrues funding in each currency. Tail P&L is the mean of the worst 5% of outcomes. Market inputs are historical. Option marks and training episodes are simulated.

**Data** · [European Central Bank exchange and overnight rates, plus New York Fed EFFR](https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

## How the pieces connect

```mermaid
flowchart LR
    A["EUR  and  USD · simulated option"] --> B["Validate and prepare"]
    B --> C["Hedging under friction"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **29 Python tests** and **4 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
