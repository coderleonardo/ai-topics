# Feature Store on Databricks: Step by Step

This guide implements the [framework](../docs/10-framework-step-by-step.md) for the [fraud use case](../docs/12-use-case-fraud.md) on Databricks. Each step explains what the concept is, how Databricks implements it, what you run, what you should see, and what can go wrong. The code lives in [`notebooks/`](notebooks/). Each `.py` notebook (the Databricks source, the one you run and edit) has a copy named `<notebook>_nb.ipynb` next to it (e.g. `02_feature_tables_nb.ipynb`), so you can read it with its cells on GitHub or in VS Code without Databricks. The `_nb` suffix avoids a name clash in Databricks, which drops the file extension: without it, `02_feature_tables.py` and `02_feature_tables.ipynb` would both become `02_feature_tables` in a Git folder. The copies aren't deployed by the bundle, and an edit to a `.py` file isn't reflected in its copy until the copy is regenerated. Requirements are in [`00-prerequisites.md`](00-prerequisites.md).

This guide is built on the official [Databricks Feature Store documentation](https://docs.databricks.com/aws/en/machine-learning/feature-store/); the specific pages used are listed in [references](../references.md).

> Status of this guide. APIs were checked against the Databricks docs on 2026-12-22 ([references](../references.md)). Path B (notebooks 01 → 03 → 06 → 08) was run end to end in a workspace on 2026-12-22, with the aggregation features only. The request-time and on-demand features added to notebook 03 afterwards (`amount`, `fv_amount_vs_avg_30d_ratio`, `fv_amount_zscore_30d`) and the `model_path` switch in notebooks 06/08 compile but have not been run yet. Path A (notebooks 02, 05, 07, 09) compiles but hasn't been run end to end: `fraud_model` was never registered in that run. Spots where the docs left a detail unconfirmed are marked Note: in the notebooks.

---

## Contents

1. [How Databricks implements the five components](#1-how-databricks-implements-the-five-components)
2. [Concept mapping (theory ↔ Feast ↔ Databricks)](#concept-mapping)
3. [Two authoring paths: feature tables vs Feature Views](#3-two-authoring-paths)
4. [The two workflows end to end](#4-the-two-workflows-end-to-end)
5. [How features are fetched: training, batch and real-time](#5-how-features-are-fetched)
6. [Streaming and event-based online inference](#6-streaming-and-event-based-online-inference)
7. [Step-by-step](#7-step-by-step)
8. [Operating it: jobs, CI/CD, environments](#8-operating-it)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. How Databricks implements the five components

```mermaid
flowchart LR
    subgraph SRC["Sources"]
        RAW[("raw_transactions<br/>raw_customers<br/>raw_merchants<br/>Delta, CDF on")]
        KAFKA[["Kafka / Kinesis<br/>production stream"]]
    end
    subgraph TRANS["Transformation"]
        SQL["Path A: Spark SQL jobs<br/>(notebook 02)"]
        SS["Path A: Structured Streaming<br/>(notebook 09)"]
        FV["Path B: Feature Views<br/>declarative aggregations<br/>(notebook 03)"]
        UDF["UC Python functions<br/>on-demand (notebook 04)"]
    end
    subgraph STORE["Storage"]
        OFF[("Offline store<br/>Path A: Delta feature tables in UC<br/>PK + TIMESERIES")]
        ON[("Online store<br/>Databricks Online Feature Store<br/>(Lakebase)")]
    end
    subgraph SERVE["Serving"]
        TS["create_training_set<br/>PIT join"]
        SB["score_batch"]
        MS["Model Serving<br/>automatic feature lookup"]
        FSE["Feature Serving endpoint<br/>FeatureSpec"]
    end
    RAW --> SQL --> OFF
    KAFKA --> SS
    RAW --> SS --> OFF
    OFF -- "publish_table" --> ON
    RAW --> FV
    FV -- "materialize_features<br/>StreamingMode" --> ON
    FV -- "computed from source<br/>point-in-time" --> TS
    OFF --> TS --> MODEL[["fraud_model / fraud_model_fv<br/>UC model registry"]]
    UDF --> TS
    OFF --> SB
    FV --> SB
    MODEL --> SB
    MODEL --> MS
    ON --> MS
    ON --> FSE
    UDF --> SB
    UDF --> MS
    UDF --> FSE
    UC{{"Unity Catalog = Registry<br/>governance · lineage · ACLs · discovery"}}
    MON{{"Data profiling + inference tables = Monitoring"}}
    UC -.- STORE
    UC -.- MODEL
    MON -.- OFF
    MON -.- MS
```

| Component | Databricks building block | Notebook |
|---|---|---|
| Transformation: batch | Spark SQL / Python jobs writing feature tables (A), or Feature Views (`AggregationFunction` + windows) (B) | 02, 03 |
| Transformation: streaming | Structured Streaming → feature table (A), or Feature Views `StreamingMode` (B) | 09, 03 |
| Transformation: on-demand | Unity Catalog Python UDFs, used through `FeatureFunction` (A) or `CustomUDF` (B) | 04 (+ 05, 03) |
| Offline store | Path A: Delta tables in UC with `PRIMARY KEY (…, ts TIMESERIES)`. Path B: the source table itself; Databricks computes the aggregations point-in-time when you build a training set | 02 / 03 |
| Online store | Databricks Online Feature Store (Lakebase): `publish_table` (A) or `materialize_features` (B) | 07 / 03 |
| Serving: training | `fe.create_training_set` (point-in-time) | 05 / 03 |
| Serving: batch | `fe.score_batch` | 06 |
| Serving: real-time | Model Serving with automatic feature lookup; Feature Serving endpoints | 08 |
| Registry | Unity Catalog: features, functions, models, lineage, grants, tags | all, 10 |
| Monitoring | Data profiling (Lakehouse Monitoring), inference tables, job alerts | 10 |

The key difference from the local template: on Databricks, the registry is not a separate system. Feature tables, functions, Feature Views and models are all Unity Catalog objects, so lineage and access control come built in.

## Concept mapping

For when each part of the fraud use case runs (per request, per event, daily), see the [process overview](../docs/12-use-case-fraud.md#2-how-the-use-case-runs-process-overview).

| Framework concept (docs) | Local template (Feast) | Databricks |
|---|---|---|
| Entity / join key | `Entity(join_keys=["customer_id"])` | primary key column(s) / `entity=["customer_id"]` |
| Event timestamp | `timestamp_field="event_timestamp"` | `timeseries_columns="event_timestamp"` / `TIMESERIES` key |
| Feature view | `FeatureView` over `FileSource` (a table the DuckDB job computed) | feature table (Path A, the closest match: you compute it) or Feature View (Path B: Databricks computes it) |
| Batch transformation | DuckDB SQL (`pipelines/build_features.py`) | Spark SQL (notebook 02) / `AggregationFunction` (notebook 03) |
| Streaming feature | `PushSource` + `store.push()` | Structured Streaming + `fe.write_table` / `StreamSource` or CDF + `StreamingMode` |
| On-demand feature | `@on_demand_feature_view` | UC Python function + `FeatureFunction` (A) / `CustomUDF` over `FeatureViewSource` (B) |
| Request data | `RequestSource` | columns in the scoring DataFrame / request payload (A); `RequestSource` + `ColumnSelection` (B) |
| TTL | `ttl=timedelta(days=2)` | `lookback_window=timedelta(days=2)` (A, offline only); the window itself (B) |
| Null policy | `common/model_features.py` | `default_values={...}` on `FeatureLookup` + UDF null handling |
| Feature service | `FeatureService("fraud_model_v1")` | training-set metadata packaged by `fe.log_model`; `FeatureSpec` for Feature Serving |
| PIT training set | `get_historical_features` | `create_training_set(...).load_df()` |
| Offline store | Parquet files | Delta tables in UC |
| Online store | Redis | Lakebase online store |
| Materialization | `feast materialize(-incremental)` | `publish_table(publish_mode=TRIGGERED / CONTINUOUS / SNAPSHOT)` (A) / `materialize_features` (B) |
| Online retrieval | `get_online_features` in FastAPI | automatic lookup in Model Serving / Feature Serving endpoint |
| Model registry | MLflow (`fraud_model@champion`) | MLflow in UC (`catalog.schema.fraud_model@champion`, `…fraud_model_fv@champion`) |
| Registry / discovery | Feast registry + `feast ui` | Unity Catalog + Catalog Explorer / Features UI ([how to access](../docs/08-registry-governance-lineage.md#7-how-to-access-the-registry)) |
| Orchestration | Prefect | Lakeflow Jobs (bundle) / Feature View triggers |
| Monitoring | Evidently + freshness script | data profiling + inference tables + freshness notebook |

## 3. Two authoring paths

Databricks has two objects for a group of features, and the difference is who computes the values. A feature table is data: a Delta table in Unity Catalog, with a primary key and a timestamp column, that your own job fills. A Feature View is a definition: you declare the source, entity, time column, aggregation and window, and Databricks generates and runs the pipelines that compute it.

Watch the name: the local template's Feast `FeatureView` corresponds to a Databricks feature table (Path A), not to a Databricks Feature View. Like a feature table, it registers and serves a table that your pipeline (the DuckDB job) already computed; Feast never computes it.

```mermaid
flowchart TD
    Q1{"Do you already have Spark/SQL pipelines<br/>that produce feature values?"} -->|Yes| A["Path A: feature tables<br/>you own the pipeline,<br/>Databricks governs and serves"]
    Q1 -->|No / new project| Q2{"Are your features mostly<br/>time-window aggregations?"}
    Q2 -->|Yes| B["Path B: Feature Views<br/>declare the aggregation,<br/>Databricks builds the pipelines"]
    Q2 -->|"No (complex joins, ML embeddings…)"| A
    A --> NEEDS{"Need Delta Sharing or a<br/>third-party online store?"}
    NEEDS -->|Yes| A2[Stay on feature tables]
```

| | Path A: feature tables | Path B: Feature Views |
|---|---|---|
| You write | Spark SQL / Python that fills a Delta table | `Feature(source, entity, timeseries_column, function)` |
| Pipelines run by | you (jobs) | Databricks (generated, incremental, streaming) |
| Offline store | the feature tables (`customer_txn_stats`, …) | none needed in this tutorial: training computes the aggregations point-in-time from `raw_transactions` |
| Online store | `publish_table` → `<table>_online` | `materialize_features(online_config=…, trigger=StreamingMode())` → `fv_online*` |
| Request fields | columns of the label DataFrame / request payload | `RequestSource` + `ColumnSelection` features |
| On-demand features | `FeatureFunction(udf_name, input_bindings, output_name)` | `CustomUDF(function_name, input_bindings)` over a `FeatureViewSource` |
| Training API | `FeatureLookup` + `FeatureFunction`, `create_training_set(feature_lookups=…)` | `create_training_set(features=…)` |
| Model | `fraud_model` (notebook 05) | `fraud_model_fv` (notebook 03) |
| Maturity | GA, widely documented | newer; recommended by Databricks for new projects |
| Analogy | Feast (virtual feature store) | Tecton (managed feature platform) |

Both paths are complete in this guide and use the same UC functions from notebook 04. Path A (notebooks 02, 04–07, 09) makes every step explicit and maps one-to-one to the local template. Path B (notebooks 04, 03) is shorter because Databricks runs the pipelines. Don't mix the two paths in one training set or feature spec. The widget `model_path` (`A`/`B`, notebook 00) chooses which model notebooks 06 and 08 serve.

### Feature View vs FeatureSpec

Both paths above produce features. A `FeatureSpec` consumes them: it is a named list, saved in Unity Catalog, of the features one consumer receives. It computes and stores nothing.

| | Feature View (or feature table) | `FeatureSpec` |
|---|---|---|
| Question it answers | how is this feature computed? | which features does this consumer get? |
| You declare | source, entity, time column, aggregation and window (or, for a feature table, you write the job) | `FeatureLookup`s + `FeatureFunction`s (Path A), or Feature Views (Path B); never both |
| Databricks does | runs the pipelines that compute and store the values | returns those features together, usually behind a Feature Serving endpoint |
| Feast equivalent | `FeatureView` (+ your own pipeline) | `FeatureService` |
| In this guide | notebooks 02 (feature tables) and 03 (Feature Views) | notebook 08: `fraud_features_spec` (A) or `fraud_features_spec_fv` (B) |

In notebook 08, `fraud_features_spec` reads four feature tables (customer profile, customer stats, merchant risk, customer real-time) and two functions (`amount_vs_avg_30d_ratio`, `is_foreign_txn`). `fraud_features_spec_fv` reads the Feature Views plus `amount` and the two `CustomUDF` features. `fraud-features-endpoint` serves whichever one `model_path` selects. For a model you don't create a `FeatureSpec` by hand: `fe.log_model(..., training_set=...)` packages the same kind of list inside the model, and Model Serving looks the features up automatically (Step 8). The general comparison is in [docs/03 §6](../docs/03-data-model.md#feature-view-vs-feature-service).

---

## 4. The two workflows end to end

Both paths start from the same source data (notebook 01) and the same on-demand functions (notebook 04). They diverge in who computes the stored features and how the stored features reach the online store.

| Order | Path A: feature tables | Path B: Feature Views |
|---|---|---|
| 1 | `01` land `raw_*` tables (CDF on) | `01` land `raw_*` tables (CDF on) |
| 2 | `02` compute the 4 feature tables (offline store) | `04` create the UC functions |
| 3 | `04` create the UC functions | `03` declare + register Feature Views, request and on-demand features; train + log `fraud_model_fv@champion`; create the online store; `materialize_features(StreamingMode)`; simulate live traffic |
| 4 | `05` PIT training set, train + log `fraud_model@champion` | — |
| 5 | `06` batch scoring (`model_path=A`) | `06` batch scoring (`model_path=B`) |
| 6 | `07` create the online store, `publish_table` (TRIGGERED / CONTINUOUS) | — (done in 03) |
| 7 | `09` streaming job for `customer_realtime` | — (the `StreamingMode` pipeline from 03 keeps running) |
| 8 | `08` Model Serving + Feature Serving (`model_path=A`) | `08` Model Serving + Feature Serving (`model_path=B`) |
| 9 | `10` monitoring, `99` cleanup | `10` monitoring, `99` cleanup |

### Path A: you compute, Databricks stores and serves

```mermaid
flowchart LR
    RAW[("raw_transactions<br/>raw_customers")] --> NB02["02 Spark SQL<br/>daily snapshots"]
    RAW --> NB09["09 Structured Streaming<br/>10-min counters"]
    NB02 --> OFF[("Offline store: Delta feature tables<br/>customer_profile · customer_txn_stats<br/>merchant_risk · customer_realtime")]
    NB09 --> OFF
    OFF -- "07 publish_table<br/>TRIGGERED (daily) / CONTINUOUS (realtime)" --> ON[("Online store (Lakebase)<br/>&lt;table&gt;_online<br/>latest row per key")]
    OFF -- "05 FeatureLookup as-of join" --> TRAIN["create_training_set<br/>+ FeatureFunction UDFs"]
    TRAIN --> M[["fraud_model@champion"]]
    OFF -- "06 as-of join" --> SB["score_batch"]
    M --> SB
    ON -- "08 lookup by key" --> EP["fraud-model-endpoint"]
    M --> EP
```

### Path B: you declare, Databricks computes, stores and serves

```mermaid
flowchart LR
    RAW[("raw_transactions<br/>CDF on")] --> DEF["03 Feature Views<br/>RollingWindow aggregations"]
    REQ[/"request fields<br/>amount"/] --> RQ["RequestSource +<br/>ColumnSelection('amount')"]
    DEF --> UDF["CustomUDF over FeatureViewSource<br/>ratio · z-score (UC functions, 04)"]
    RQ --> UDF
    DEF -- "computed point-in-time<br/>from the source" --> TRAIN["create_training_set(features=…)"]
    RQ --> TRAIN
    UDF --> TRAIN
    TRAIN --> M[["fraud_model_fv@champion"]]
    DEF -- "materialize_features<br/>StreamingMode, reads CDF" --> ON[("Online store (Lakebase)<br/>fv_online*<br/>latest aggregate per key")]
    ON -- "08 lookup by key" --> EP["fraud-model-endpoint"]
    M --> EP
    M --> SB["06 score_batch"]
```

In Path B there is no offline feature table to keep in sync. `create_training_set` and `score_batch` compute each aggregation as of each row's `event_timestamp` straight from `raw_transactions`. Only the online store holds materialized values.

---

## 5. How features are fetched

A model's input vector has three kinds of value, and each comes from a different place depending on the moment. This table answers "where does this number come from?":

| Feature kind | Example | Training (`create_training_set`) | Batch (`score_batch`) | Real-time (Model / Feature Serving) |
|---|---|---|---|---|
| Stored, Path A | `amount_avg_30d` | as-of join on the Delta feature table (`lookback_window` = TTL) | as-of join on the Delta feature table | latest row in `<table>_online` (Lakebase) |
| Stored, Path B | `fv_amount_avg_30d` | computed point-in-time from `raw_transactions` | computed point-in-time from `raw_transactions` | latest value in `fv_online*` (Lakebase), kept fresh by `StreamingMode` |
| Request field | `amount`, `txn_country` | column of the label DataFrame | column of the scoring DataFrame | field of the request payload |
| On-demand | `amount_vs_avg_30d_ratio` | UC function on the joined row | same UC function | same UC function, run by the endpoint per request |

The rule behind this table: the caller sends only keys, the event timestamp and request fields. The feature store fetches the stored values and runs the functions, using the metadata `fe.log_model` saved with the model. The same UC function computes an on-demand feature in all three columns, so the training and serving values can't drift apart.

Point-in-time behaviour exists offline only. Online, the store holds only the latest value per key, so the `event_timestamp` in a request does not go back in time.

> Why this matters (found in the first end-to-end run). The first version of `fraud_model_fv` excluded `amount` from the training set and had no request or on-demand features. The model was trained only on the customer's and merchant's history. It never saw the transaction being scored, so `amount` and `txn_country` in the request were ignored. Notebook 03 now declares `amount` as a `RequestSource` feature, keeps it out of `exclude_columns`, and adds `fv_amount_vs_avg_30d_ratio` and `fv_amount_zscore_30d` as `CustomUDF` features. It also asserts that `amount` is a model input before logging. Path A always had these features (`FeatureFunction`s in notebook 05), but `fraud_model` hadn't been trained in that run.

### What one real-time request does

```mermaid
sequenceDiagram
    autonumber
    participant APP as Payment app
    participant EP as fraud-model-endpoint
    participant ON as Online store (Lakebase)
    participant UDF as UC functions (notebook 04)
    participant M as model@champion
    APP->>EP: POST /invocations {customer_id, merchant_id, event_timestamp, amount, txn_country}
    EP->>ON: lookup by customer_id / merchant_id
    Note over EP,ON: Path A: customer_profile_online, customer_txn_stats_online,<br/>merchant_risk_online, customer_realtime_online<br/>Path B: fv_online*
    ON-->>EP: latest stored values (defaults / null where missing)
    EP->>UDF: request amount, txn_country + looked-up avg, std, home_country
    UDF-->>EP: ratio, z-score (+ is_foreign in Path A)
    EP->>M: predict(stored + request + on-demand features)
    M-->>EP: prediction
    EP-->>APP: {"predictions": [...]}
```

| Path | Request payload | Model inputs |
|---|---|---|
| A (`fraud_model`) | `customer_id`, `merchant_id`, `event_timestamp`, `amount`, `txn_country` | profile, txn stats, merchant risk, real-time counters, `amount`, `amount_vs_avg_30d_ratio`, `amount_zscore_30d`, `is_foreign_txn` |
| B (`fraud_model_fv`) | `customer_id`, `merchant_id`, `event_timestamp`, `amount` | `fv_*` aggregations, `amount`, `fv_amount_vs_avg_30d_ratio`, `fv_amount_zscore_30d` |

Path B has no `is_foreign_txn`. That feature needs `home_country`, a profile attribute that Path B would have to materialize from `raw_customers` as a `ColumnSelection` feature. That is a possible extension, not done here.

---

## 6. Streaming and event-based online inference

The 10-minute counter (`txn_count_10m`) has to be fresh within seconds, so it is computed from events as they arrive. The two paths do this differently.

| | Path A (notebook 09) | Path B (notebook 03) |
|---|---|---|
| Who runs the stream | you: Structured Streaming + `foreachBatch` | Databricks: `materialize_features(trigger=StreamingMode())` |
| Reads | new rows of `raw_transactions` (prod: Kafka/Kinesis) | the Change Data Feed of `raw_transactions` (or a `StreamSource`) |
| Writes | `customer_realtime` (offline Delta) → `CONTINUOUS` publish → `customer_realtime_online` | `fv_online*` directly (online only; streaming features can't use `offline_config`) |
| History | notebook 02 backfills `customer_realtime` | none: streaming starts at the source's latest version, so online rows appear only for keys with new events |
| Window expiry | not automatic: the value stays at the last count after a burst (see below) | managed by the platform: values age out of the window |
| Training values | `customer_realtime` + `lookback_window=10 min` | computed from the source, point-in-time |

```mermaid
sequenceDiagram
    autonumber
    participant SIM as Event (notebook 03 simulator / payment app)
    participant RAW as raw_transactions (Delta, CDF)
    participant ST as Streaming pipeline
    participant ON as Online store (Lakebase)
    participant EP as fraud-model-endpoint
    SIM->>RAW: INSERT transaction (customer, merchant, amount, now)
    RAW-->>ST: change feed: new row
    ST->>ON: upsert latest aggregates for that customer / merchant
    Note over ST,ON: Path A: 09 foreachBatch → customer_realtime → CONTINUOUS publish<br/>Path B: StreamingMode → fv_online*
    SIM->>EP: score the next transaction (keys + amount)
    EP->>ON: lookup: sees the counters updated by step 3
    EP-->>SIM: prediction
```

In the tutorial the event source is a table, not a message bus. Notebook 03's "Inject one new transaction" cell inserts a row into `raw_transactions`; about 30 seconds later the `fv_online*` tables show the new aggregate for that customer and merchant. In production you would point a `StreamSource` (Path B) or `readStream` (Path A) at Kafka/Kinesis. The payment app's call to the endpoint is the same.

What to expect after `StreamingMode` starts:
- An online table has one row per key with the latest aggregate, not history.
- Customers without a new event since materialization started have no online row. Their stored features come back null and the model sees missing values. Use a customer from the simulated traffic when you check consistency.
- `fv_merchant_fraud_rate_30d` stays empty for the first 7 days: its label-delayed window `[t − 37d, t − 7d)` only counts events once they are a week old.

Window expiry in Path A, the subtle part. Notebook 09 writes a row only when a transaction happens. After a burst, the online value stays at `5` indefinitely, while offline the 10-minute `lookback_window` turns it into `0`. That is training-serving skew. The fixes are an expiry job stamped with the *current* time, an age check at serving time (what the local API does), or Path B, where the platform manages expiry.

---

## 7. Step-by-step

### Step 0: Prerequisites and configuration
Framework phase: 4 (architecture & tools)

- Follow [`00-prerequisites.md`](00-prerequisites.md): a UC workspace, serverless (environment version 6, set in each notebook's header) or DBR 16.4 LTS ML+ (17.0 ML+ for Path B), privileges, and Lakebase available.
- Open `notebooks/00_config.py`. Every notebook starts with `%run ./00_config`, which defines widgets (`catalog`, `schema`, `online_store`, `model_path`) and every object name. Changing the catalog there changes it everywhere. `model_path` (`A` or `B`) sets `SERVING_MODEL`, the model notebooks 06 and 08 use.

What you should see: `catalog=fraud_fs schema=feature_store online_store=fraud-online-store model_path=A -> fraud_fs.feature_store.fraud_model`.

---

### Step 1: Land the source data · `01_setup_catalog_and_data.py`
Framework phases: 1–2 (use case, data sources) · both paths

Concept. The feature store reads sources but doesn't own them. Every source needs an event-time column: without it, nothing can be computed "as of" a moment, and point-in-time correctness is impossible.

What the notebook does
1. `CREATE CATALOG / SCHEMA`.
2. Generates the synthetic data with `fraud_data.py`, the same generator as the local template, so results are comparable.
3. Writes `raw_transactions`, `raw_customers` and `raw_merchants` as Delta tables.
4. Enables Change Data Feed on `raw_transactions`, which Feature Views read for incremental and streaming computation.

What you should see: ~140k transactions, fraud rate ≈ 1.9 %, last event within the last hour, and three tables in Catalog Explorer.

Gotcha. If you can't create catalogs, point the `catalog` widget to one where you have `CREATE SCHEMA`.

---

### Step 2: Compute features and create feature tables · `02_feature_tables.py`
Framework phases: 5 (transformations), 6 (offline store) · Path A

Concept. A feature table is a Delta table in UC with a primary key. Declaring the timestamp as a time-series key tells Databricks that the table holds *history*, one row per key per point in time. That is what enables point-in-time joins later. The Delta table is the offline store.

```mermaid
erDiagram
    customer_txn_stats {
        bigint customer_id PK "NOT NULL"
        timestamp event_timestamp PK "TIMESERIES"
        bigint txn_count_24h
        double amount_sum_24h
        bigint txn_count_7d
        double amount_avg_30d
        double amount_std_30d
        bigint distinct_merchants_30d
    }
```

What the notebook does
1. Builds a calendar of complete day boundaries. It never emits a snapshot stamped in the future, a bug we caught in the local template.
2. Computes the four feature DataFrames in Spark SQL, with the same window rules as the local DuckDB pipeline:
   - `customer_txn_stats`, `customer_profile`: snapshot at day *D* uses `[D − w, D)` (strictly before *D*, so no leakage).
   - `merchant_risk`: fraud rate over `[D − 37d, D − 7d)`, i.e. label-delayed by the 7-day chargeback latency.
   - `customer_realtime`: per-transaction rolling window `[t − 10 min, t]` (backfill of the streaming feature).
3. Runs blocking validations (no nulls in keys, no duplicate primary keys, rates in [0, 1]).
4. First run: `fe.create_table(name, primary_keys=[...], timeseries_columns="event_timestamp", df=..., description=..., tags=...)`.
   Later runs: `fe.write_table(name, df, mode="merge")`, an idempotent upsert by primary key.
5. Enables CDF on the feature tables (needed for publishing) and adds column comments describing window semantics.

Widget `mode`: `full` for the first run or a backfill, `incremental` (last 2 days) for the daily job.

What you should see: four tables with a PK/TIMESERIES constraint, tags (`mode`, `freshness`, `ttl`, `tier`, `owner`) and comments in Catalog Explorer.

Gotchas
- `DATE`/`TIMESTAMP` columns in a primary key must be declared as time-series keys, or `create_training_set` and `publish_table` fail.
- Time-series tables allow one timestamp key, no partition columns, and ideally ≤ 2 PK columns.

---

### Step 3: The same features as Feature Views · `03_feature_views_declarative.py`
Framework phases: 5–8 · Path B (run notebook 04 first)

Concept. Instead of writing SQL, you declare the feature: source + entity + time column + aggregation + window. Databricks generates and runs the pipelines, including backfills, incremental updates and streaming. Request fields and on-demand features are declared the same way.

```python
# Stored: an aggregation over the source table
Feature(
    source=DeltaTableSource(catalog_name=CATALOG, schema_name=SCHEMA, table_name="raw_transactions"),
    entity=["customer_id"],
    timeseries_column="event_timestamp",
    function=AggregationFunction(Avg(input="amount"), RollingWindow(window_duration=timedelta(days=30))),
    name="fv_amount_avg_30d",
)
# Request field: taken from the labeled row (training) or the payload (serving)
amount = Feature(source=RequestSource(schema=[FieldDefinition(name="amount", data_type=ScalarDataType.DOUBLE)]),
                 function=ColumnSelection("amount"), name="amount")
# On-demand: a UC function over other features, run per request
Feature(source=FeatureViewSource(features=[amount, avg_30d]),
        function=CustomUDF(function_name=FN_AMOUNT_RATIO,
                           input_bindings={"amount": "amount", "amount_avg_30d": "fv_amount_avg_30d"}),
        name="fv_amount_vs_avg_30d_ratio")
```

What the notebook does
1. Declares the customer and merchant aggregations. The merchant fraud rate uses `RollingWindow(..., delay=7 days)` for the label delay.
2. Registers them in UC, then registers the request feature `amount` and the on-demand features `fv_amount_vs_avg_30d_ratio` and `fv_amount_zscore_30d` (section 1b). Note: the docs don't show the `input_bindings` syntax for `FeatureViewSource`, so if the derived features fail to register, the notebook prints a warning and continues without them.
3. Builds a PIT training set with `create_training_set(df, features, label, exclude_columns=[keys, timestamp])`. `amount` stays in: it is a model input.
4. Trains `OrderSafeHGB`, logs `fraud_model_fv` with `fe.log_model` and sets `@champion`. `OrderSafeHGB` is a `HistGradientBoostingClassifier` that reorders input columns to the fit-time order, because Model Serving passes Feature View features in online-table order.
5. Creates the online store if it doesn't exist, waits until it is `AVAILABLE`, and calls `materialize_features(features=<aggregations only>, online_config=OnlineStoreConfig(..., table_name_prefix="fv_online"), trigger=StreamingMode())`.
6. Simulates live traffic: inserts one transaction into `raw_transactions` and, ~30 s later, prints the `fv_online*` tables. See [§6](#6-streaming-and-event-based-online-inference).

Why `StreamingMode` and no offline config: non-`Last` `RollingWindow` aggregations over a `DeltaTableSource` can't be materialized on a cron trigger, and streaming features are online-only. That is fine for training, because `create_training_set` computes the values from the source anyway.

Window types: `RollingWindow` (exact, last N before each lookup), `TumblingWindow`, `SlidingWindow` (batch), `SawtoothWindow` (streaming, `StreamSource` only). See [docs/04](../docs/04-transformations.md#2-aggregations-and-time-windows).

Gotchas
- DBR 17.0 ML+ / serverless; `databricks-feature-engineering>=0.18.0` (`FeatureViewSource`); `CREATE FEATURE` privilege; entity columns must be scalar (not `DATE`/`TIMESTAMP`); feature names must be globally unique per training set.
- `RequestSource`, `FeatureViewSource` and `CustomUDF` features can't be materialized. Pass only the aggregations to `materialize_features`.
- A request column used by a feature can't be listed in `exclude_columns`.
- `StreamingMode` doesn't backfill (see §6), and the pipeline bills until you stop it (Step 11).

---

### Step 4: On-demand features · `04_on_demand_features.py`
Framework phase: 5 (on-demand transformations) · both paths

Concept. Some features only exist at request time, because they depend on the transaction being scored (`amount / customer_avg`, "is this country different from home?"). They are written once as a Unity Catalog Python function and executed:
- offline by `create_training_set` / `score_batch` (`FeatureFunction` in Path A, `CustomUDF` in Path B), and
- online by Model Serving / Feature Serving.

The same function runs in both places, so there is no skew.

```mermaid
sequenceDiagram
    participant T as create_training_set / score_batch
    participant S as Model Serving endpoint
    participant F as UC function amount_vs_avg_ratio
    T->>F: amount (label df) + amount_avg_30d (as-of value)
    F-->>T: ratio → training column
    S->>F: amount (request) + amount_avg_30d (online lookup)
    F-->>S: ratio → model input
```

What the notebook does: creates `amount_vs_avg_ratio`, `amount_zscore` and `is_foreign_txn` with `CREATE OR REPLACE FUNCTION ... LANGUAGE PYTHON`, then unit-tests them in SQL with the same cases as the local tests.

Gotchas
- A missing upstream value arrives as `None` in `score_batch` and `NaN` online. Each UDF handles both.
- Never edit a function used by a live endpoint. Create `_v2` instead.
- Feature Serving does not support array/map/struct UDF outputs.

---

### Step 5: Point-in-time training set and model · `05_training_set_and_model.py`
Framework phase: 6 · Path A

Concept. For each labeled transaction, the feature store joins the feature values as they were at that transaction's timestamp (the as-of join from [docs/05](../docs/05-point-in-time-correctness.md)). Then `fe.log_model` stores the list of lookups and functions with the model, so serving can reproduce them.

```mermaid
flowchart LR
    L["label_df<br/>customer_id · merchant_id · event_timestamp<br/>amount · txn_country · is_fraud"] --> CTS
    subgraph CTS["fe.create_training_set"]
        direction TB
        L1["FeatureLookup customer_profile<br/>lookback 365d"]
        L2["FeatureLookup customer_txn_stats<br/>lookback 2d"]
        L3["FeatureLookup merchant_risk<br/>lookback 2d"]
        L4["FeatureLookup customer_realtime<br/>lookback 10m, default 0"]
        F1["FeatureFunction ratio · zscore · is_foreign"]
        L1 & L2 & L3 & L4 --> F1
    end
    CTS --> TD["training DataFrame<br/>(excluded: ids, timestamps, strings;<br/>kept: amount)"]
    TD --> M["HistGradientBoosting"]
    M --> LOG["fe.log_model(training_set=…)<br/>→ UC: catalog.schema.fraud_model@champion"]
```

What the notebook does
1. Builds the label DataFrame (keys + timestamp + request fields + label), skipping the 37-day warm-up.
2. Defines 4 `FeatureLookup`s (with `timestamp_lookup_key="event_timestamp"` and `lookback_window` = the framework's TTL) and 3 `FeatureFunction`s.
3. Runs a PIT sanity check: no row may pick a snapshot newer than its transaction.
4. Splits by time before the lookups (two training sets), trains, and compares against an amount-only baseline.
5. `fe.log_model(model, artifact_path="model", flavor=mlflow.sklearn, training_set=train_ts, registered_model_name=...)`, then sets alias `@champion`.

What you should see: model metrics similar to the local run, and the model in Catalog → Models whose Lineage tab lists 4 feature tables and 3 functions.

Gotchas
- `lookup_key` types and order must match the table's primary keys.
- Train on `training_set.load_df()`. If you build features any other way, the logged model's lookups won't match.
- `lookback_window` is not applied online, so a streaming value can go stale online. See §6.
- Limits: at most 50 tables and 100 functions per model.

---

### Step 6: Batch scoring · `06_batch_scoring.py`
Framework phase: 8 (offline serving path) · both paths (`model_path`)

Concept. `fe.score_batch(model_uri, df)` takes only keys, timestamps and request fields, looks up features point-in-time, runs the functions and applies the model, all from the metadata saved by `log_model`. Columns present in `df` override the lookup, which is useful for what-if analysis. Batch scoring reads the offline side (feature tables in A, the source in B), never the online store.

The notebook scores `models:/<SERVING_MODEL>@champion` on the last day of transactions. `df` contains `amount` and `txn_country`, the request fields the on-demand functions need.

What you should see: a `fraud_predictions` table with one prediction per transaction of the last day, and a `model_uri` column recording which model scored it.

---

### Step 7: Online store and publishing · `07_online_store_and_publish.py`
Framework phase: 7 (online store, materialization) · Path A

Concept. The online store holds only the latest value per key, for millisecond lookups. On Databricks it is the Online Feature Store powered by Lakebase (managed Postgres). Publishing is materialization: it creates an online copy of a feature table and keeps it in sync using the table's Change Data Feed. (Path B materializes in notebook 03 instead. Both paths can share the same store.)

```mermaid
sequenceDiagram
    participant NB as Notebook 07
    participant FE as FeatureEngineeringClient
    participant LB as Lakebase project "fraud-online-store"
    participant D as Delta feature table (CDF)
    NB->>FE: create_online_store(name, capacity="CU_2")
    FE->>LB: provision
    NB->>FE: publish_table(online_store, source_table_name, online_table_name, publish_mode)
    FE->>D: read snapshot (+ CDF afterwards)
    FE->>LB: upsert latest row per primary key
    Note over D,LB: TRIGGERED = sync on demand (daily job)<br/>CONTINUOUS = streaming sync (customer_realtime)<br/>SNAPSHOT = one-time copy
```

What the notebook does: creates the store (`CU_2`) unless it exists, publishes the three daily tables in `TRIGGERED` mode and `customer_realtime` in `CONTINUOUS` mode, and prints the latest offline row for customer 42 so you can compare it with the online value in Step 8.

Gotchas
- Prerequisites: PK constraint, non-null PK columns, CDF on. Notebook 02 sets all three.
- The online table's catalog name must match the Lakebase database name, or endpoints fail to deploy. Let `publish_table` create it and don't rename things.
- Only one publish at a time per online table.
- The store bills while it exists (no scale-to-zero). Clean up with notebook 99.
- To delete an online table use `WorkspaceClient().feature_store.delete_online_table(...)`. `DROP TABLE` leaves the storage behind.

---

### Step 8: Real-time serving · `08_serving_endpoints.py`
Framework phase: 8 (online serving path) · both paths (`model_path`)

Concept. Two options:
- Model Serving with automatic feature lookup: the endpoint serves the model logged with `fe.log_model`. On each request it fetches the stored features from the online store, runs the UDFs on the request fields and the looked-up values, and predicts. The caller sends only keys + request fields. See [§5](#what-one-real-time-request-does) for the request flow and the payload per path.
- Feature Serving endpoint: returns the feature vector defined by a `FeatureSpec` (the Databricks equivalent of a Feast `FeatureService`), including the on-demand features, for consumers outside Databricks.

What the notebook does
1. Serves `SERVING_MODEL@champion` on `fraud-model-endpoint` (scale-to-zero). If the endpoint exists, `update_config` re-points it, so switching `model_path` needs no delete.
2. Queries it twice for customer 42 with the same keys and two different transactions: a large amount from a foreign country, and a small amount from the home country. Any difference in the predictions comes from the request-time features.
3. Creates `fraud_features_spec` (A) or `fraud_features_spec_fv` (B) and serves it on `fraud-features-endpoint`, then queries the feature vector.

What you should see: two predictions and the feature vector. Consistency gate: in Path A, `amount_avg_30d` equals the latest offline value printed in Step 7. In Path B, `fv_amount_avg_30d` equals the value in the `fv_online*` table from Step 3. In both, the ratio equals `1500 / <avg>`, which shows the UDF ran at request time.

Gotchas
- Endpoint identity needs `SELECT` on the online tables and `EXECUTE` on the functions.
- Change a live endpoint with `update_config`, never delete-and-recreate.
- Path B: a customer with no event since `StreamingMode` started has no online row (no backfill). Their stored features come back null.
- Production auth: OAuth M2M with a service principal.

---

### Step 9: Streaming features and orchestration · `09_streaming_and_jobs.py`, `bundle/databricks.yml`
Framework phases: 5 (streaming), 11 (operations) · Path A

Concept. `txn_count_10m` must be fresh within seconds. A Structured Streaming job reads new transactions, recomputes the `[t − 10 min, t]` counters for affected customers in `foreachBatch`, and merges them into `customer_realtime`. The `CONTINUOUS` publish streams the changes to Lakebase. The comparison with Path B's `StreamingMode` and the window-expiry problem are in [§6](#6-streaming-and-event-based-online-inference).

Orchestration. The bundle deploys:
- `fraud-feature-pipeline` (daily 00:15 UTC, retries, failure email): `02 (incremental) → 07 (publish) → 10 (monitor)`
- `fraud-realtime-features` (continuous): notebook 09

Path B needs neither job: Databricks runs the `StreamingMode` pipeline started by notebook 03.

```bash
cd databricks/bundle
databricks bundle validate -t dev
databricks bundle deploy -t dev
databricks bundle run fraud_feature_pipeline -t dev
```

Both jobs are deployed paused. Unpause them in the Jobs UI when ready.

---

### Step 10: Monitoring, lineage and governance · `10_monitoring_and_lineage.py`
Framework phases: 9–10

What the notebook does
1. Freshness: age of the newest row per batch feature table vs. its TTL. Raises an error at the end when stale, which fails the job and sends an alert.
2. Data profiling: creates a time-series monitor on `customer_txn_stats` (per-day statistics + drift tables + dashboard).
3. Inference monitoring: explains how to enable an inference table on the endpoint. That table also serves training-serving skew analysis.
4. Simple PSI drift on `amount` (recent predictions vs. history).
5. Lineage: UI path and a `system.access.table_lineage` query.
6. Governance: example `GRANT`s and tags.

Notebook 10 checks the Path A feature tables. For Path B, check the `fv_online*` tables and the materialization pipeline in Jobs & Pipelines.

To browse what you registered (Features page, Catalog Explorer, `fe.get_table` / `fe.list_features`, SQL), see [How to access the registry](../docs/08-registry-governance-lineage.md#7-how-to-access-the-registry).

---

### Step 11: Cleanup · `99_cleanup.py`
If you ran Path B, first stop the `StreamingMode` materialization pipeline in Jobs & Pipelines. It runs continuously and bills until stopped. Then set the widget `confirm = yes`. The notebook deletes, in order: serving endpoints → online tables (`<table>_online` and `fv_online*`, via `delete_online_table`) → online store → monitor → `DROP SCHEMA … CASCADE` (tables, functions, features, models).

---

## 8. Operating it

```mermaid
flowchart LR
    PR["Pull request<br/>notebooks / bundle"] --> CI["CI: py_compile + local tests<br/>databricks bundle validate"]
    CI --> DEV["deploy -t dev<br/>catalog fraud_fs"]
    DEV --> RUN["run pipeline + training<br/>check metrics"]
    RUN --> APPROVE{approve}
    APPROVE --> PROD["deploy -t prod<br/>catalog fraud_fs_prod"]
```

- Environments = catalogs (`fraud_fs` for dev, `fraud_fs_prod` for prod). The bundle target sets the variable.
- Versioning: breaking feature changes create new names (`customer_txn_stats_v2`, `amount_vs_avg_ratio_v2`, `fraud_features_spec_v2`). Models move through aliases (`@champion`, `@challenger`). Pin `@champion`, not a version number, in scoring and serving code.
- Backfill: Path A, run notebook 02 with `mode=full`, then re-publish (notebook 07). Path B, training needs no backfill (it reads the source); the online store fills from new events.

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Model ignores `amount` / `txn_country`; predictions don't change with the transaction | request fields excluded from the training set, no on-demand features | keep request columns out of `exclude_columns`; Path A: `FeatureFunction`s (05); Path B: `RequestSource` + `CustomUDF` (03 §1b) |
| `create_training_set` fails on timestamp key | timestamp in PK not declared TIMESERIES | recreate with `timeseries_columns=` |
| `create_online_store` fails: already exists | store created by 03 or 07 earlier | both notebooks now reuse an existing store |
| `materialize_features` rejects some features | request / derived / `CustomUDF` features can't be materialized | pass only the aggregations (03 does) |
| Path B online tables empty, or only a few keys | `StreamingMode` starts at the latest version, no backfill | insert new events (03 simulator); `fv_merchant_fraud_rate_30d` needs 7 days |
| Model Serving predictions wrong or erroring with Feature Views | features arrive in online-table order, not training order | `OrderSafeHGB` reorders to fit-time columns (03) |
| `get_model_version_by_alias(... "champion")` fails in 06/08 | the path selected by `model_path` wasn't trained | run 05 (A) or 03 (B), or switch the widget |
| `publish_table` fails | CDF off, nullable PK, or another publish running | notebook 02 section 5; wait for the running publish |
| Endpoint deploy fails after publishing | online catalog name ≠ Lakebase database name | let `publish_table` create names; don't rename |
| Online and offline values differ (A) | publish not re-triggered after the daily merge | re-run notebook 07 (the job does it) |
| UDF returns errors online only | `NaN` vs `None` not handled | handle both (notebook 04) |
| Stale `txn_count_10m` online (A) | window expiry (§6) | expiry job / serving-time age check / Path B streaming |
| `untrusted types` when logging the model | MLflow ≥ 3 skops serialization | see local README troubleshooting |
| Costs keep running after cleanup | `StreamingMode` pipeline still running | stop it in Jobs & Pipelines, then run 99 |
