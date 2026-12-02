# 12. Running Example: Credit-Card Fraud Detection

The same use case is implemented in theory, [locally](../local/README.md) and [on Databricks](../databricks/README.md). This page is the filled-in output of Phases 1–3 of the [framework](10-framework-step-by-step.md).

## 1. Use-case card (Phase 1)

| Item | Value |
|---|---|
| Business goal | Block or review fraudulent card transactions before authorization |
| Prediction moment | When a transaction is authorized |
| Latency budget | p99 < 50 ms end-to-end, feature lookup < 10 ms |
| Label | `is_fraud` (1 = confirmed fraud) |
| Label latency | up to ~7 days (chargebacks) |
| Entities / join keys | `customer_id`, `merchant_id` |
| Request data | `amount`, `txn_country`, `channel`, `transaction_timestamp` |
| Model | Gradient-boosted trees, outputs `fraud_probability` |
| Decision | `> 0.8` block, `0.5–0.8` review, else approve |

## 2. How the use case runs (process overview)

Fraud detection is a real-time use case: each transaction is scored while the payment waits for authorization, so the decision must come back in milliseconds. Not every feature needs that freshness, though. The model combines three kinds of features, each computed at the cadence it actually needs. This hybrid design is the usual one for fraud systems.

| Part | Freshness | How it is computed | Local implementation | Databricks implementation |
|---|---|---|---|---|
| Scoring | per request, p99 < 50 ms | online lookup of stored features, on-demand features, model | FastAPI `/predict` (`local/serving/app.py`), about 15 ms per request | Model Serving with automatic feature lookup (notebook 08) |
| On-demand features: `amount_vs_avg_30d_ratio`, `amount_zscore_30d`, `is_foreign_txn` | at request time | computed from the request plus stored features | Feast `on_demand_feature_view` (`feature_repo/on_demand.py`) | UC Python functions used as `FeatureFunction` (notebook 04) |
| Streaming features: `customer_realtime` (`txn_count_10m`, `amount_sum_10m`) | seconds | a stream processor keeps a 10-minute window per customer, updated before the transaction is scored | in-memory processor in `streaming/simulate.py` and `push_events.py` | Structured Streaming job (notebook 09) |
| Batch features: `customer_profile`, `customer_txn_stats`, `merchant_risk` | daily | SQL over the source tables, one snapshot per day | DuckDB pipeline (`pipelines/build_features.py`), scheduled by Prefect | feature tables or Feature Views, run by a daily job (notebooks 02, 03) |
| Training | on demand (retraining) | point-in-time join of the label events with the offline features | `get_historical_features` (`training/train.py`) | `create_training_set` with `timestamp_lookup_key` (notebook 05) |
| Monitoring | daily | freshness of each feature view, and drift between training and served features | Evidently report (`monitoring/drift_report.py`) | Lakehouse Monitoring and lineage (notebook 10) |

The next table shows how the stored features reach the online store (on-demand features are never stored). Materialization is not only for batch features, and the two implementations differ for the streaming one:

| Feature view | Local (Feast) | Databricks |
|---|---|---|
| `customer_profile`, `customer_txn_stats`, `merchant_risk` | `feast materialize` / `materialize-incremental` (scheduled by Prefect) copies the latest value per key from the daily Parquet snapshots to Redis | `publish_table(publish_mode="TRIGGERED")`: an incremental sync after each daily job (notebook 07) |
| `customer_realtime` | `store.push(..., to=PushMode.ONLINE)` writes straight to Redis on every event. Materialization also includes this view, but only loads the offline backfill | the streaming job writes to the Delta feature table (notebook 09), and `publish_table(publish_mode="CONTINUOUS")` syncs it online from the change data feed |

The local backfill of `customer_realtime` exists for training: the point-in-time join needs the history of the 10-minute counters. Online it is useless, because its timestamps come from historical transactions and are older than the view's 10-minute TTL, so the API treats them as expired and the model sees 0. The useful online value always comes from the push. Going through a table on Databricks adds a short sync delay compared with Feast's direct push. On the Feature Views path (notebook 03) the equivalent is `materialize_features`, with a cron schedule for batch features or `StreamingMode()` for streaming features, which go online only (signatures not yet verified, see the note in notebook 03).

Some parts of the example are simulated so that it runs on a laptop. The table below lists what is real and what is not.

| Aspect | In this repository | In production |
|---|---|---|
| Event stream | a Python script produces the events (an in-process queue in `simulate.py`) | a Kafka, Kinesis or Event Hubs topic |
| Data | synthetic, from `scripts/generate_data.py`, with planted fraud patterns | card authorization events and chargeback labels |
| Stream processor | an in-memory sliding window in the same script | Flink, Spark Structured Streaming or Kafka Streams with checkpointed state |
| Databricks | the notebooks were checked against the docs but not run in a workspace | |

Known limitation: the streaming counter is only updated when an event arrives. After a burst ends, the online value stays at its last count until the 10-minute TTL expires. The local API enforces the TTL on read. The [Databricks guide](../databricks/README.md) discusses mitigations.

The life of one transaction, from the event to the decision:

```mermaid
sequenceDiagram
    autonumber
    participant SRC as Card network
    participant TOP as Transactions topic
    participant SP as Stream processor
    participant ON as Online store
    participant API as Scoring API
    participant MDL as Model
    Note over ON: Batch features were materialized by the daily job
    SRC->>TOP: authorization request (transaction event)
    TOP->>SP: consume event
    SP->>SP: update 10-minute window for the customer
    SP->>ON: push txn_count_10m and amount_sum_10m
    SRC->>API: POST /predict (customer, merchant, amount, country)
    API->>ON: lookup batch and streaming features for fraud_model_v1
    ON-->>API: feature values, TTL checked
    API->>API: compute on-demand features from request and stored values
    API->>MDL: feature vector
    MDL-->>API: fraud_probability
    API-->>SRC: decision (approve, review or block)
    API->>API: log served features for monitoring
```

To watch this process live in the terminal, run `make simulate` (see [local Step 7](../local/README.md#step-7-streaming-features-phase-5)).

## 3. Data sources (Phase 2)

```mermaid
erDiagram
    CUSTOMERS ||--o{ TRANSACTIONS : makes
    MERCHANTS ||--o{ TRANSACTIONS : receives
    CUSTOMERS {
        int customer_id PK
        string home_country
        double credit_limit
        timestamp signup_timestamp
    }
    MERCHANTS {
        int merchant_id PK
        string category
        string country
    }
    TRANSACTIONS {
        string transaction_id PK
        int customer_id FK
        int merchant_id FK
        double amount
        string txn_country
        string channel
        timestamp event_timestamp
        int is_fraud
    }
```

The synthetic generator (`local/scripts/generate_data.py`, `databricks/notebooks/01_setup_catalog_and_data.py`) plants learnable fraud patterns: bursts of transactions within minutes, foreign transactions, amounts far above the customer's usual spend, and risky merchants.

## 4. Feature catalog (Phase 3)

| Feature view | Feature | Entity | Mode | Window / edge | TTL | Hypothesis |
|---|---|---|---|---|---|---|
| `customer_profile` | `home_country` | customer | batch daily | latest | 365 d | needed for foreign check |
| | `credit_limit` | customer | batch daily | latest | 365 d | spend capacity |
| | `account_age_days` | customer | batch daily | as of snapshot | 365 d | new accounts riskier |
| `customer_txn_stats` | `txn_count_24h` | customer | batch daily | `[D-1d, D)` | 2 d | activity level |
| | `amount_sum_24h` | customer | batch daily | `[D-1d, D)` | 2 d | spend velocity |
| | `txn_count_7d` | customer | batch daily | `[D-7d, D)` | 2 d | activity baseline |
| | `amount_avg_30d` | customer | batch daily | `[D-30d, D)` | 2 d | habitual amount |
| | `amount_std_30d` | customer | batch daily | `[D-30d, D)` | 2 d | habitual variance |
| | `distinct_merchants_30d` | customer | batch daily | `[D-30d, D)` | 2 d | behavioral breadth |
| `merchant_risk` | `merchant_txn_count_7d` | merchant | batch daily | `[D-7d, D)` | 2 d | merchant volume |
| | `merchant_fraud_rate_30d` | merchant | batch daily | `[D-37d, D-7d)` label-delayed | 2 d | risky merchants |
| `customer_realtime` | `txn_count_10m` | customer | streaming (push) | `[t-10m, t]` incl. current txn | 10 min | card-testing bursts |
| | `amount_sum_10m` | customer | streaming (push) | `[t-10m, t]` incl. current txn | 10 min | burst spend |
| `txn_request_features` (on-demand) | `amount_vs_avg_30d_ratio` | n/a | on-demand | request vs. stored | n/a | unusual amount |
| | `amount_zscore_30d` | n/a | on-demand | request vs. stored | n/a | unusual amount |
| | `is_foreign_txn` | n/a | on-demand | request vs. stored | n/a | travel / stolen card |

Null policy: tree model handles NaN natively. Streaming features with no event in the window → `0` (applied identically in training and serving). On-demand features return `-1` when the denominator is missing.

Streaming semantics: the stream processor updates `customer_realtime` before the transaction is scored, so the feature *includes* the current transaction both online and in the offline log.

## 5. Feature service

`fraud_model_v1` is the feature service of the fraud model: all 16 features of the [catalog](#4-feature-catalog-phase-3), from its 5 feature views, defined in `local/feature_repo/feature_services.py`. The concept is explained in [docs/03 §6](03-data-model.md#6-feature-service--feature-spec).

Training and serving use the same name:

```python
# training: local/training/train.py (point-in-time join from the offline store)
store.get_historical_features(entity_df=labels, features=store.get_feature_service("fraud_model_v1"))

# serving: local/serving/app.py (latest values from Redis, plus on-demand computation)
store.get_online_features(features=store.get_feature_service("fraud_model_v1"), entity_rows=[row])
```

The training run stores the service name as an MLflow tag, and the API returns it in every response (`"feature_service": "fraud_model_v1"`). On Databricks the model carries the same list through `fe.log_model(training_set=...)` (notebook 05), and `fraud_features_spec` is the feature spec used by the Feature Serving endpoint (notebook 08).

How the five views feed the service:

```mermaid
flowchart LR
    T[(transactions)] --> CTS[customer_txn_stats<br/>daily]
    T --> MR[merchant_risk<br/>daily, label-delayed]
    T --> RT[customer_realtime<br/>streaming push]
    C[(customers)] --> CP[customer_profile<br/>daily]
    CTS --> ODFV[txn_request_features<br/>on-demand]
    CP --> ODFV
    REQ[/request/] --> ODFV
    CTS & MR & RT & CP & ODFV --> FS[[fraud_model_v1]]
```
