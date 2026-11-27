# MLOps Model Serving: Churn Prediction

A complete ML lifecycle for a customer-churn model: data validation, multi-model training with **MLflow experiment tracking**, a **model registry** with champion/challenger promotion, and a **FastAPI** inference service. The service always serves the current champion and can hot-reload when a new one is promoted. Prometheus metrics, Docker Compose and CI are included.

![CI](https://github.com/mlengr/mlops-model-serving/actions/workflows/ci.yml/badge.svg)

## Architecture

```mermaid
flowchart LR
    subgraph Training job
      G[Data source / generator] --> V{Schema + range<br/>validation}
      V -- fail --> STOP[Abort run]
      V -- pass --> T[Train candidates<br/>LogReg · RandomForest · HistGB]
      T --> E[Holdout metrics<br/>AUC · PR-AUC · F1 · Brier]
      E --> B[Pick best + tune threshold]
    end
    B --> R[(MLflow Registry<br/>churn-classifier vN)]
    T -. params / metrics / artifacts .-> TR[(MLflow Tracking)]
    R --> P{Beats champion<br/>by ≥ 0.002 AUC?}
    P -- yes --> A[Move @champion alias]
    P -- no --> K[Keep version, record reason]
    A --> S[FastAPI service<br/>loads models:/churn-classifier@champion]
    S --> M[/metrics → Prometheus/]
```

### What each stage does

| Stage | Detail |
|---|---|
| **Data validation** | Required columns, null-rate limits, numeric ranges, allowed categories, a binary target and a non-degenerate positive rate. Training aborts on failure, and the same checks run on every inference request |
| **Experiment tracking** | Each candidate is logged as its own MLflow run with parameters, six metrics, a data profile, the model signature and an input example |
| **Registry & promotion** | The best candidate is registered as a new version. It gets the `@champion` alias only if it beats the current champion **on the same holdout set** by a minimum margin and clears an absolute AUC floor. The reason for the decision is saved as a version tag |
| **Threshold tuning** | The F1-optimal decision threshold is computed at training time and stored as a version tag, so the threshold travels with the model |
| **Serving** | Pydantic request validation, single and batch scoring, risk bands, `/admin/reload` for zero-downtime model swaps, and a thread-safe model holder |
| **Observability** | Prometheus counters for predictions by version and label, a latency histogram and an error counter by kind |
| **Security** | Models are saved with skops, with only the two tree types these candidates produce whitelisted, instead of using unrestricted pickle |

## Results

20,000 synthetic customers, 80/20 stratified split, seed 42:

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| **Logistic regression** (champion) | **0.815** | **0.534** | **0.120** |
| HistGradientBoosting | 0.809 | 0.516 | 0.122 |
| Random forest | 0.804 | 0.510 | 0.125 |

Tuning the threshold raises F1 from **0.38 at 0.50** to **0.53 at 0.33**. Churners are about 20% of customers, so a 0.5 cut-off misses most of them.

Logistic regression wins because the synthetic data is generated from a logistic model. This is a good reminder that the promotion gate, not a preference for complex models, decides what ships. Retraining on identical data gives the same AUC, so that version is registered but **not** promoted, and the tests check this.

## Quickstart

### Local

```bash
git clone https://github.com/mlengr/mlops-model-serving.git
cd mlops-model-serving
python -m venv .venv && source .venv/bin/activate
make install

make train      # trains 3 models, registers the best, sets @champion
make ui         # MLflow UI on http://localhost:5000
make serve      # API on http://localhost:8000/docs
```

### Full stack with Docker

```bash
docker compose up --build
```

This starts an MLflow server (SQLite backend with served artifacts), runs the training job once, and then starts the API.

## API

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "tenure_months": 2, "monthly_charges": 199, "support_tickets_90d": 6, "logins_30d": 3,
  "seats": 4, "price_increase_pct": 15, "nps_score": -40,
  "contract_type": "month_to_month", "plan_tier": "pro", "region": "na", "payment_method": "card"}'
```

```json
{"churn_probability": 0.9769, "will_churn": true, "risk_band": "high", "model_version": "1"}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one customer |
| `POST /predict/batch` | Score up to 1,000 customers |
| `GET /model-info` | Version, model type, decision threshold, load time, feature list |
| `POST /admin/reload` | Load whichever version currently holds `@champion` |
| `GET /metrics` | Prometheus exposition |
| `GET /health` | Readiness (`not_ready` until a champion exists) |

## Promotion workflow

```bash
make train                                  # v1 -> champion (no existing champion)
python -m churn.train --seed 42             # v2 registered, NOT promoted (no improvement)
python -m churn.train --rows 80000          # more data may beat the champion -> promoted
curl -X POST localhost:8000/admin/reload    # API picks up the new champion, no restart
```

Each version's `promotion_decision` tag records the reason it was or wasn't promoted, which gives you an audit trail.

## Tests

```bash
pytest -q
```

The suite runs against an isolated SQLite-backed MLflow instance. It covers data validation, training and registration, tracking of every candidate, the "no improvement means no promotion" rule, refusal to train on invalid data, and the serving API end to end (prediction ordering, validation errors, reload, metrics).

## Project layout

```
src/churn/
  data.py    # synthetic data generator (with drift knob) + validation
  train.py   # candidates, tracking, registry, threshold tuning, promotion gate
  serve.py   # FastAPI service, model holder, Prometheus metrics
tests/       # isolated MLflow fixture, data + train/serve tests
docker-compose.yml  # mlflow + trainer + api
```

## License

MIT
