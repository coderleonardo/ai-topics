# Feature Store on Databricks: Step by Step

This guide implements the [framework](../docs/10-framework-step-by-step.md) for the [fraud use case](../docs/12-use-case-fraud.md) on Databricks. Each step explains what the concept is, how Databricks implements it, what you run, what you should see, and what can go wrong. The code lives in [`notebooks/`](notebooks/). Each `.py` notebook (the Databricks source, the one you run and edit) has a copy named `<notebook>_nb.ipynb` next to it (e.g. `02_feature_tables_nb.ipynb`), so you can read it with its cells on GitHub or in VS Code without Databricks. The `_nb` suffix avoids a name clash in Databricks, which drops the file extension: without it, `02_feature_tables.py` and `02_feature_tables.ipynb` would both become `02_feature_tables` in a Git folder. The copies aren't deployed by the bundle, and an edit to a `.py` file isn't reflected in its copy until the copy is regenerated. Requirements are in [`00-prerequisites.md`](00-prerequisites.md).

This guide is built on the official [Databricks Feature Store documentation](https://docs.databricks.com/aws/en/machine-learning/feature-store/); the specific pages used are listed in [references](../references.md).

> Status of this guide. APIs were checked against the Databricks docs on 2026-12-01 ([references](../references.md)). The notebooks compile, but they have not been run in a workspace. Spots where the docs left a detail unconfirmed are marked Note: in the notebooks.

---

## Contents

1. [How Databricks implements the five components](#1-how-databricks-implements-the-five-components)
2. [Concept mapping (theory ↔ Feast ↔ Databricks)](#concept-mapping)
3. [Two authoring paths: feature tables vs Feature Views](#3-two-authoring-paths)
4. [Step-by-step](#4-step-by-step)
5. [Operating it: jobs, CI/CD, environments](#5-operating-it)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. How Databricks implements the five components

```mermaid
flowchart LR
    subgraph SRC["Sources"]
        RAW[(raw_transactions<br/>raw_customers<br/>raw_merchants<br/>Delta, CDF on)]
        KAFKA[[Kafka / Kinesis<br/>production stream]]
    end
    subgraph TRANS["Transformation"]
        SQL["Spark SQL jobs<br/>(Path A, notebook 02)"]
        FV["Feature Views<br/>declarative aggregations<br/>(Path B, notebook 03)"]
        SS["Structured Streaming<br/>(notebook 09)"]
        UDF["UC Python functions<br/>on-demand (notebook 04)"]
    end
    subgraph STORE["Storage"]
        OFF[("Offline store<br/>Delta feature tables in UC<br/>PK + TIMESERIES")]
        ON[("Online store<br/>Databricks Online Feature Store<br/>(Lakebase)")]
    end
    subgraph SERVE["Serving"]
        TS["create_training_set<br/>PIT join"]
        SB["score_batch"]
        MS["Model Serving<br/>automatic feature lookup"]
        FSE["Feature Serving endpoint<br/>FeatureSpec"]
    end
    RAW --> SQL --> OFF
    RAW --> FV --> OFF
    FV --> ON
    KAFKA --> SS --> OFF
    OFF -- "publish_table"--> ON
    OFF --> TS --> MODEL[[fraud_model<br/>UC model registry]]
    UDF --> TS
    OFF --> SB
    MODEL --> SB
    MODEL --> MS
    ON --> MS
    ON --> FSE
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
| Transformation: batch | Spark SQL / Python jobs writing feature tables, or Feature Views (`AggregationFunction` + windows) | 02, 03 |
| Transformation: streaming | Structured Streaming → feature table, or Feature Views `StreamingMode` | 09, 03 |
| Transformation: on-demand | Unity Catalog Python UDFs used through `FeatureFunction` | 04 |
| Offline store | Delta tables in UC with `PRIMARY KEY (…, ts TIMESERIES)` | 02 |
| Online store | Databricks Online Feature Store (Lakebase) via `create_online_store` + `publish_table` | 07 |
| Serving: training | `fe.create_training_set` (point-in-time) | 05 |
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
| Streaming feature | `PushSource` + `store.push()` | Structured Streaming + `fe.write_table` / `StreamSource` + `StreamingMode` |
| On-demand feature | `@on_demand_feature_view` | UC Python function + `FeatureFunction` / `CustomUDF` |
| Request data | `RequestSource` | columns in the scoring DataFrame / request payload; `RequestSource` (Feature Views) |
| TTL | `ttl=timedelta(days=2)` | `lookback_window=timedelta(days=2)` (offline only) |
| Null policy | `common/model_features.py` | `default_values={...}` on `FeatureLookup` + UDF null handling |
| Feature service | `FeatureService("fraud_model_v1")` | training-set metadata packaged by `fe.log_model`; `FeatureSpec` for Feature Serving |
| PIT training set | `get_historical_features` | `create_training_set(...).load_df()` |
| Offline store | Parquet files | Delta tables in UC |
| Online store | Redis | Lakebase online store |
| Materialization | `feast materialize(-incremental)` | `publish_table(publish_mode=TRIGGERED / CONTINUOUS / SNAPSHOT)` / `materialize_features` |
| Online retrieval | `get_online_features` in FastAPI | automatic lookup in Model Serving / Feature Serving endpoint |
| Model registry | MLflow (`fraud_model@champion`) | MLflow in UC (`catalog.schema.fraud_model@champion`) |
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
| Training API | `FeatureLookup` + `FeatureFunction`, `create_training_set(feature_lookups=…)` | `create_training_set(features=…)` |
| Online | `publish_table` | `materialize_features(online_config=…)` |
| Maturity | GA, widely documented | newer; recommended by Databricks for new projects |
| Analogy | Feast (virtual feature store) | Tecton (managed feature platform) |

This guide's main path is A (notebooks 02 and 04–10), because every step is explicit and maps one-to-one to the local template. Notebook 03 shows Path B for the same features. Don't mix the two paths in one training set or feature spec.

### Feature View vs FeatureSpec

Both paths above produce features. A `FeatureSpec` consumes them: it is a named list, saved in Unity Catalog, of the features one consumer receives. It computes and stores nothing.

| | Feature View (or feature table) | `FeatureSpec` |
|---|---|---|
| Question it answers | how is this feature computed? | which features does this consumer get? |
| You declare | source, entity, time column, aggregation and window (or, for a feature table, you write the job) | `FeatureLookup`s on feature tables or Feature Views, plus `FeatureFunction`s for on-demand features |
| Databricks does | runs the pipelines that compute and store the values | returns those features together, usually behind a Feature Serving endpoint |
| Feast equivalent | `FeatureView` (+ your own pipeline) | `FeatureService` |
| In this guide | notebooks 02 (feature tables) and 03 (Feature Views) | notebook 08: `fraud_features_spec` |

In notebook 08, `fraud_features_spec` reads four feature tables (customer profile, customer stats, merchant risk, customer real-time) and two functions (`amount_vs_avg_30d_ratio`, `is_foreign_txn`), and `fraud-features-endpoint` serves that vector. For a model you don't create a `FeatureSpec` by hand: `fe.log_model(..., training_set=...)` packages the same kind of list inside the model, and Model Serving looks the features up automatically (Step 8). The general comparison is in [docs/03 §6](../docs/03-data-model.md#feature-view-vs-feature-service).

---

## 4. Step-by-step

### Step 0: Prerequisites and configuration
Framework phase: 4 (architecture & tools)

- Follow [`00-prerequisites.md`](00-prerequisites.md): a UC workspace, serverless or DBR 16.4 LTS ML+, privileges, and Lakebase available.
- Open `notebooks/00_config.py`. Every notebook starts with `%run ./00_config`, which defines widgets (`catalog`, `schema`, `online_store`) and every object name. Changing the catalog there changes it everywhere.

What you should see: `catalog=fraud_fs schema=feature_store online_store=fraud-online-store`.

---

### Step 1: Land the source data · `01_setup_catalog_and_data.py`
Framework phases: 1–2 (use case, data sources)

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
Framework phases: 5 (transformations), 6 (offline store)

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

### Step 3 (optional): The same features as Feature Views · `03_feature_views_declarative.py`
Framework phases: 5–7, managed variant

Concept. Instead of writing SQL, you declare the feature: source + entity + time column + aggregation + window. Databricks generates and runs the pipelines, including backfills, incremental updates and streaming.

```python
Feature(
    source=DeltaTableSource(catalog_name=CATALOG, schema_name=SCHEMA, table_name="raw_transactions"),
    entity=["customer_id"],
    timeseries_column="event_timestamp",
    function=AggregationFunction(Avg(input="amount"), RollingWindow(window_duration=timedelta(days=30))),
    name="fv_amount_avg_30d",
)
```

What the notebook does: declares the customer and merchant aggregations (the merchant fraud rate uses `RollingWindow(..., delay=7 days)` for the label delay), registers them in UC, builds a PIT training set with `create_training_set(df, features, label)`, logs a model, and shows `materialize_features` (Note: behind a flag until you confirm the signature).

Window types: `RollingWindow` (exact, last N before each lookup), `TumblingWindow`, `SlidingWindow` (batch), `SawtoothWindow` (streaming, windows over 2 days). See [docs/04](../docs/04-transformations.md#2-aggregations-and-time-windows).

Gotchas: DBR 17.0 ML+ / serverless; `CREATE FEATURE` privilege; entity columns must be scalar (not `DATE`/`TIMESTAMP`); feature names must be globally unique per training set.

---

### Step 4: On-demand features · `04_on_demand_features.py`
Framework phase: 5 (on-demand transformations)

Concept. Some features only exist at request time, because they depend on the transaction being scored (`amount / customer_avg`, "is this country different from home?"). They are written once as a Unity Catalog Python function and executed:
- offline by `create_training_set` / `score_batch` (through `FeatureFunction`), and
- online by Model Serving / Feature Serving.

The same function runs in both paths, so there is no skew.

```mermaid
sequenceDiagram
    participant T as create_training_set / score_batch
    participant S as Model Serving endpoint
    participant F as UC function amount_vs_avg_ratio
    T->>F: amount (label df) + amount_avg_30d (as-of lookup)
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
Framework phase: 6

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
    CTS --> TD["training DataFrame<br/>(excluded: ids, timestamps, strings)"]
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
- `lookback_window` is not applied online, so a streaming value can go stale online. See Step 9.
- Limits: at most 50 tables and 100 functions per model.

---

### Step 6: Batch scoring · `06_batch_scoring.py`
Framework phase: 8 (offline serving path)

Concept. `fe.score_batch(model_uri, df)` takes only keys, timestamps and request fields, looks up features point-in-time, runs the functions and applies the model, all from the metadata saved by `log_model`. Columns present in `df` override the lookup, which is useful for what-if analysis.

What you should see: a `fraud_predictions` table with one prediction per transaction of the last day.

---

### Step 7: Online store and publishing · `07_online_store_and_publish.py`
Framework phase: 7 (online store, materialization)

Concept. The online store holds only the latest value per key, for millisecond lookups. On Databricks it is the Online Feature Store powered by Lakebase (managed Postgres). Publishing is materialization: it creates an online copy of a feature table and keeps it in sync using the table's Change Data Feed.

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

What the notebook does: creates the store (`CU_2`), publishes the three daily tables in `TRIGGERED` mode and `customer_realtime` in `CONTINUOUS` mode, and prints the latest offline row for customer 42 so you can compare it with the online value in Step 8.

Gotchas
- Prerequisites: PK constraint, non-null PK columns, CDF on. Notebook 02 sets all three.
- The online table's catalog name must match the Lakebase database name, or endpoints fail to deploy. Let `publish_table` create it and don't rename things.
- Only one publish at a time per online table.
- The store bills while it exists (no scale-to-zero). Clean up with notebook 99.
- To delete an online table use `WorkspaceClient().feature_store.delete_online_table(...)`. `DROP TABLE` leaves the storage behind.

---

### Step 8: Real-time serving · `08_serving_endpoints.py`
Framework phase: 8 (online serving path)

Concept. Two options:
- Model Serving with automatic feature lookup: the endpoint serves the model logged with `fe.log_model`. On each request it fetches the features from the online store, runs the UDFs and predicts. The caller sends only keys + request fields.
- Feature Serving endpoint: returns the feature vector defined by a `FeatureSpec` (the Databricks equivalent of a Feast `FeatureService`), for consumers outside Databricks.

```mermaid
sequenceDiagram
    autonumber
    participant APP as Payment app
    participant EP as fraud-model-endpoint
    participant ON as Online store (Lakebase)
    participant UDF as UC functions
    participant M as fraud_model@champion
    APP->>EP: POST /invocations {"dataframe_records":[{customer_id, merchant_id, amount, txn_country, event_timestamp}]}
    EP->>ON: lookup customer_profile, customer_txn_stats, merchant_risk, customer_realtime
    ON-->>EP: latest values (defaults where missing)
    EP->>UDF: amount_vs_avg_ratio, amount_zscore, is_foreign_txn
    UDF-->>EP: on-demand values
    EP->>M: predict(feature vector)
    M-->>EP: prediction
    EP-->>APP: {"predictions": [...]}
```

What the notebook does: creates or updates `fraud-model-endpoint` (scale-to-zero) and queries it with the SDK and REST. It then creates the `fraud_features_spec` FeatureSpec plus `fraud-features-endpoint` and queries the feature vector.

What you should see: predictions for customer 42 (foreign, high amount) and the feature vector. Its `amount_avg_30d` must equal the latest offline value printed in Step 7, which is the framework's consistency exit gate.

Gotchas
- Endpoint identity needs `SELECT` on the published tables and `EXECUTE` on the functions.
- Change a live endpoint with `update_config`, never delete-and-recreate.
- Production auth: OAuth M2M with a service principal.

---

### Step 9: Streaming features and orchestration · `09_streaming_and_jobs.py`, `bundle/databricks.yml`
Framework phases: 5 (streaming), 11 (operations)

Concept. `txn_count_10m` must be fresh within seconds. A Structured Streaming job reads new transactions, recomputes the `[t − 10 min, t]` counters for affected customers in `foreachBatch`, and merges them into `customer_realtime`. The `CONTINUOUS` publish streams the changes to Lakebase.

Window expiry, the subtle part. A row is written only when a transaction happens, so after a burst the online value stays at `5` forever, while offline the 10-minute `lookback_window` turns it into `0`. That is training-serving skew. The notebook explains three safe fixes: an expiry job stamped with the *current* time, an age check at serving time (what the local API does), or Feature Views `StreamingMode`, where the platform manages expiry.

Orchestration. The bundle deploys:
- `fraud-feature-pipeline` (daily 00:15 UTC, retries, failure email): `02 (incremental) → 07 (publish) → 10 (monitor)`
- `fraud-realtime-features` (continuous): notebook 09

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

To browse what you registered (Features page, Catalog Explorer, `fe.get_table` / `fe.list_features`, SQL), see [How to access the registry](../docs/08-registry-governance-lineage.md#7-how-to-access-the-registry).

---

### Step 11: Cleanup · `99_cleanup.py`
Set the widget `confirm = yes`. It deletes, in order: serving endpoints → online tables (`delete_online_table`) → online store → monitor → `DROP SCHEMA … CASCADE`.

---

## 5. Operating it

```mermaid
flowchart LR
    PR[Pull request<br/>notebooks / bundle] --> CI["CI: py_compile + local tests<br/>databricks bundle validate"]
    CI --> DEV["deploy -t dev<br/>catalog fraud_fs"]
    DEV --> RUN["run pipeline + training<br/>check metrics"]
    RUN --> APPROVE{approve}
    APPROVE --> PROD["deploy -t prod<br/>catalog fraud_fs_prod"]
```

- Environments = catalogs (`fraud_fs` for dev, `fraud_fs_prod` for prod). The bundle target sets the variable.
- Versioning: breaking feature changes create new names (`customer_txn_stats_v2`, `amount_vs_avg_ratio_v2`, `fraud_features_spec_v2`). Models move through aliases (`@champion`, `@challenger`).
- Backfill: run notebook 02 with `mode=full`, then re-publish (notebook 07).

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `create_training_set` fails on timestamp key | timestamp in PK not declared TIMESERIES | recreate with `timeseries_columns=` |
| `publish_table` fails | CDF off, nullable PK, or another publish running | notebook 02 section 5; wait for the running publish |
| Endpoint deploy fails after publishing | online catalog name ≠ Lakebase database name | let `publish_table` create names; don't rename |
| Online and offline values differ | publish not re-triggered after the daily merge | re-run notebook 07 (the job does it) |
| UDF returns errors online only | `NaN` vs `None` not handled | handle both (notebook 04) |
| Stale `txn_count_10m` online | window expiry (Step 9) | expiry job / serving-time age check / Feature Views streaming |
| `untrusted types` when logging the model | MLflow ≥ 3 skops serialization | see local README troubleshooting |
