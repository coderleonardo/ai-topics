# Local Feature Store: Feast + Docker (step by step)

A runnable implementation of the [framework](../docs/10-framework-step-by-step.md) for the [fraud use case](../docs/12-use-case-fraud.md), built with tools the market uses. Each step names the framework phase it implements.

| Component | Tool here | Folder |
|---|---|---|
| Transformation (batch) | DuckDB SQL | `pipelines/` |
| Transformation (streaming) | Python stream processor → Feast push source | `streaming/` |
| Transformation (on-demand) | Feast on-demand feature view | `feature_repo/on_demand.py` |
| Offline store | Parquet files (Feast `file` offline store) | `data/features/` |
| Online store | Redis | `docker-compose.yml` |
| Registry | Feast file registry + Feast UI | `feature_repo/`, `data/registry.db` |
| Serving | Feast SDK + FastAPI | `serving/` |
| Model registry | MLflow | `training/` |
| Orchestration | Prefect | `orchestration/` |
| Monitoring | Evidently + freshness checks | `monitoring/` |

```mermaid
flowchart LR
    GEN[scripts/generate_data.py] --> RAW[(data/raw<br/>transactions, customers, merchants)]
    RAW --> PIPE[pipelines/build_features.py<br/>DuckDB]
    PIPE --> OFF[(data/features/*.parquet<br/>offline store)]
    REPO[feature_repo/*.py] -->|feast apply| REG[(registry.db)]
    OFF -->|get_historical_features<br/>PIT join + ODFV| TRAIN[training/train.py]
    TRAIN --> MLF[("MLflow<br/>fraud_model@champion")]
    OFF -->|feast materialize| REDIS[(Redis<br/>online store)]
    STREAM[streaming/push_events.py] -->|store.push| REDIS
    CLIENT([client]) -->|POST /predict| API[serving/app.py<br/>FastAPI]
    API -->|get_online_features| REDIS
    MLF --> API
    API --> LOG[(served_features.jsonl)]
    LOG --> MON[monitoring/drift_report.py<br/>Evidently]
    PREF[orchestration/flows.py<br/>Prefect] -.schedules.-> PIPE & REDIS & MON
```

---

## Step 0: Prerequisites

- Docker + Docker Compose v2
- [uv](https://docs.astral.sh/uv/) (or any Python 3.11 environment)
- `make`

```bash
cd local
make venv        # .venv with Python 3.11 + pinned requirements.txt
make up          # redis :6379 · mlflow :5000 · prefect :4200
```

> No Docker? Change `online_store` in `feature_repo/feature_store.yaml` to `type: sqlite` / `path: ../data/online.db`, and run training with `MLFLOW_TRACKING_URI=sqlite:///mlflow.db`.

## Step 1: Generate source data (Phase 2)

```bash
make data
# customers=2,000 merchants=300 transactions≈140,000 fraud_rate≈1.9%
```

`scripts/generate_data.py` writes 90 days of transactions that end now, so features are fresh when you materialize. Fraud is planted as bursts, foreign transactions, unusual amounts and risky merchants.

## Step 2: Compute offline features (Phase 5)

```bash
make features
```

`pipelines/build_features.py` plays the role of your existing pipelines. Feast is a *virtual* feature store and does not run batch jobs itself. Read the SQL: every window has explicit edges.

| Table | Grain | Window rule |
|---|---|---|
| `customer_txn_stats` | customer × day | snapshot at D uses `[D − w, D)` |
| `merchant_risk` | merchant × day | fraud rate uses labels in `[D − 37d, D − 7d)` (label latency) |
| `customer_profile` | customer × day | attributes as of D |
| `customer_realtime` | per transaction | `[t − 10 min, t]` (backfill of the streaming feature) |

The script runs blocking validations before writing (no negative counts, rates in [0, 1], no null timestamps) and never emits a snapshot with a future timestamp.

## Step 3: Define and register features (Phases 3, 6, 9)

```bash
make apply       # = cd feature_repo && feast apply
```

| File | Objects |
|---|---|
| `entities.py` | `customer`, `merchant` |
| `data_sources.py` | 4 `FileSource`s, the `PushSource` for streaming, the `RequestSource` (amount, txn_country) |
| `features.py` | 4 `FeatureView`s with TTL, owner, description and tags |
| `on_demand.py` | `txn_request_features` (ratio, z-score, is_foreign) |
| `feature_services.py` | `fraud_model_v1` |

Explore the registry:

```bash
.venv/bin/feast -c feature_repo feature-views list
.venv/bin/feast -c feature_repo feature-services describe fraud_model_v1
make ui          # http://localhost:8888, browse entities, views, services, lineage
```

All the ways to read the registry (UI, CLI, Python), side by side with Databricks, are in [docs/08 §6](../docs/08-registry-governance-lineage.md#6-how-to-access-the-registry).

## Step 4: Point-in-time training set + model (Phase 6)

```bash
make train
```

What `training/train.py` does:

1. Builds the entity spine from labeled transactions (`customer_id`, `merchant_id`, `event_timestamp`, `amount`, `txn_country`, `is_fraud`), skipping the first 37 days, when features are incomplete.
2. Calls `store.get_historical_features(entity_df, features=fraud_model_v1)`. Feast performs the as-of join per feature view (respecting TTLs) and runs the on-demand UDF on the joined rows.
3. Splits by time (last 20 % = validation).
4. Trains a `HistGradientBoostingClassifier` and compares it against a baseline that only sees `amount`.
5. Logs the run to MLflow, registers `fraud_model`, sets alias `@champion`, and saves the training set as the drift reference.

Example output (synthetic data is deliberately easy, so expect near-perfect scores):

```
baseline (amount only): roc_auc 0.959  pr_auc 0.727
feature store model:    roc_auc 0.9997 pr_auc 0.995
registered fraud_model v1 as @champion
```

Open MLflow at http://localhost:5000 to see params, metrics and the registered model.

## Step 5: Materialize to the online store (Phase 7)

```bash
make materialize-full   # first load: copies the latest value per key into Redis
make materialize        # afterwards: incremental since the last run (stored in the registry)
```

> Pitfall we hit: `materialize-incremental` only loads rows newer than the last recorded run. If Redis is recreated (empty), run `materialize-full` again, or the API will serve nulls.

Check a lookup:

```python
from feast import FeatureStore
s = FeatureStore(repo_path="feature_repo")
s.get_online_features(
    features=s.get_feature_service("fraud_model_v1"),
    entity_rows=[{"customer_id": 42, "merchant_id": 7, "amount": 900.0, "txn_country": "US"}],
).to_dict()
```

## Step 6: Serve predictions (Phase 8)

```bash
make serve-docker       # API in docker (uses feature_store.docker.yaml → redis:6379)
# or: make serve        # API on the host
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"transaction_id":"d1","customer_id":42,"merchant_id":7,"amount":1500.0,"txn_country":"US"}'
```

`serving/app.py`:
- retrieves features through the feature service (`fraud_model_v1`),
- applies the TTL of each feature view using the returned event timestamps (Feast's online read does not drop expired values, while the offline join does, so we enforce the TTL to avoid skew),
- applies the same null policy as training (`common/model_features.py`),
- returns `503` when the online store is down instead of scoring on garbage,
- logs every served vector to `data/logs/served_features.jsonl`.

Measured locally: ~5 ms feature lookup, ~15 ms per request end-to-end.

## Step 7: Streaming features (Phase 5)

The [process overview](../docs/12-use-case-fraud.md#2-how-the-use-case-runs-process-overview) explains which parts run per request, per event and per day. To watch the real-time path live, run the simulator (it needs Redis, materialized features and the API: `make up materialize-full serve-docker`):

```bash
make simulate                                        # live dashboard, 40 events
.venv/bin/python streaming/simulate.py --plain --events 14 --seed 1   # one line per sub-step
```

`streaming/simulate.py` reproduces the production topology in one process. A producer thread writes transactions to an in-memory queue, which plays the role of the topic. A stream processor consumes each event, updates the customer's 10-minute window, pushes it to the online store and calls `/predict`. The scenario has three phases: normal traffic (warm-up), a card-testing burst on one active customer (foreign country, 3 to 12 times the usual amount, rapid fire), and normal traffic again (cool-down).

The live screen has four panels: 1. incoming transactions with their status (in topic or processed); 2. the five sub-steps of the current event with their timings; 3. the results (features seen by the model, probability, decision); and a summary with decision totals, p50/p95 latencies and the window state of the most active customers. The plain mode prints the same sub-steps as log lines, for CI or notebooks:

```
[  9] attack    IN  sim-8806f11d customer=952 merchant=79 amount=672.86 country=FR
      ok   1 consume       0.3 ms  read sim-8806f11d from topic, lag 0 ms
      ok   2 window        0.1 ms  customer 952: txn_count_10m 4 -> 5, amount_sum_10m 1674.31 -> 2347.17
      ok   3 push         19.8 ms  customer_realtime_push -> online store
      ok   4 features      7.3 ms  online lookup + on-demand: txn_count_10m=5, amount_vs_avg_30d_ratio=9.54, is_foreign_txn=1, merchant_fraud_rate_30d=0.01
      ok   5 model         6.7 ms  p=0.997 -> block
      => BLOCK p=0.997

Done: 14 events
  warm-up   approve=4
  attack    block=6
  cool-down approve=4
```

Step 4 shows `txn_count_10m=5`, the value pushed in step 3, so the API scores with the window that already includes the current transaction. If a check fails at start-up, the script says which command to run. The smaller scripts below push events without the dashboard:

```bash
make stream             # random customers
make attack             # card-testing burst on customer 42
# [  1] customer=42 amount= 1114.08 country=US txn_count_10m=1 -> p=0.994 block
# [  4] customer=42 amount= 1318.56 country=US txn_count_10m=4 -> p=0.997 block
```

`streaming/push_events.py` keeps a 10-minute sliding window per customer and calls `store.push("customer_realtime_push", ...)` before scoring. Offline, the same feature was backfilled with identical semantics (`[t − 10 min, t]`, including the current transaction).

## Step 8: Orchestrate (Phase 11)

```bash
make flow                                    # run once
.venv/bin/python orchestration/flows.py --serve   # daily cron 00:15 UTC
```

Prefect flow `daily-feature-pipeline`: `build_features → feast apply → materialize_incremental → monitoring`, with retries on the compute and materialize tasks. UI: http://localhost:4200.

## Step 9: Monitor (Phase 10)

```bash
make monitor
```

- Freshness: age of the newest row per batch feature view vs. its TTL. Exits non-zero on `STALE`, so the orchestrator can alert.
- Drift: Evidently `DataDriftPreset` with reference = training set and current = served vectors (or, until 200 have been served, the most recent 7 days of the training set). Report: `reports/drift_report.html`.

## Step 10: Tests

```bash
make test       # 28 tests
```

| Test file | What it protects |
|---|---|
| `test_build_features.py` | window edges (`<` vs `≤`), label delay, no future snapshots, realtime window |
| `test_point_in_time.py` | Feast never returns a future value; TTL → null |
| `test_feature_definitions.py` | governance (owner, TTL, tags), service covers all model features, on-demand UDF values |
| `test_serving.py` | API decisions, null policy and order, logging, 503 on outage, TTL enforcement, stream window state |

## Run everything

```bash
make venv up all serve-docker attack monitor test
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| API returns all-null features | Online store empty → `make materialize-full` |
| `fraud_model@champion` not found | Run `make train` with the same `MLFLOW_TRACKING_URI` the API uses |
| Freshness `STALE` | Regenerate data (`make data features`) since it ends at generation time |
| MLflow `untrusted types` error | MLflow 3 serializes sklearn with skops; `train.py` passes `skops_trusted_types` |

## Map to Databricks

The same steps on Databricks: [`../databricks/README.md`](../databricks/README.md#concept-mapping).
