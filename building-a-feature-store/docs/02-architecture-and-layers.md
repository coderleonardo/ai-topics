# 02. Architecture and Layers

A modern feature store is a modular system with five components. Each one can be implemented with different technologies, so you can fit the feature store to the infrastructure you already have.

| # | Component | Responsibility | Typical technologies |
|---|---|---|---|
| 1 | Transformation | Turn raw data into feature values (batch, streaming, on-demand). Orchestrate and backfill. | Spark, SQL/dbt, DuckDB, Flink, Kafka Streams, Python UDFs |
| 2 | Storage | Keep feature data: offline (history) and online (latest values). | Offline: Delta/Parquet on S3, BigQuery, Snowflake · Online: Redis, DynamoDB, Cassandra, Postgres/Lakebase |
| 3 | Serving | Deliver features consistently: point-in-time training sets, batch scoring, millisecond online vectors. | SDKs, REST/gRPC feature servers |
| 4 | Registry | Single source of truth for definitions and metadata: schema, owner, version, lineage, access. | Feast registry, Unity Catalog, Hopsworks |
| 5 | Monitoring | Watch data quality, freshness, drift and operational health. | Evidently, Great Expectations, Lakehouse Monitoring, Prometheus |

---

## 1. Reference architecture

```mermaid
flowchart LR
    subgraph SRC["① Data sources"]
        STREAM[[Event stream<br/>Kafka / Kinesis]]
        LAKE[(Data lake / warehouse<br/>event history)]
        OLTP[(Operational DBs<br/>current entity state)]
        REQ[/Request payload<br/>at inference time/]
    end

    subgraph TRANS["② Transformation layer"]
        STRM[Streaming pipelines<br/>Flink / Spark SS]
        BATCH[Batch pipelines<br/>SQL / Spark / DuckDB]
        ODF[On-demand functions<br/>Python UDFs]
    end

    subgraph STORE["③ Storage layer"]
        ON[(Online store<br/>latest value per entity)]
        OFF[(Offline store<br/>all history, timestamped)]
    end

    subgraph SERVE["④ Serving layer"]
        ONL[Online retrieval<br/>feature vector, ms]
        HIST[Historical retrieval<br/>point-in-time join]
    end

    subgraph CONS["⑤ Consumers"]
        API[Real-time model service]
        TRAIN[Model training]
        BSCORE[Batch scoring]
    end

    STREAM --> STRM
    LAKE --> BATCH
    OLTP --> BATCH
    REQ --> ODF
    STRM --> ON
    STRM --> OFF
    BATCH --> OFF
    OFF -- materialization --> ON
    ON --> ONL
    OFF --> HIST
    ODF --> ONL
    ODF --> HIST
    ONL --> API
    HIST --> TRAIN
    HIST --> BSCORE

    subgraph PLANES["Cross-cutting planes: span layers ② ③ ④"]
        REG{{"Registry<br/>definitions · metadata · lineage · ACLs"}}
        MON{{"Monitoring<br/>quality · freshness · drift · latency"}}
    end
```

How to read it: data flows left to right. The registry and monitoring (top band) are planes that span the transformation, storage and serving layers: the registry says *what* should exist, and monitoring checks *whether it actually does*.

## 2. The layers in detail

### Layer 1: Data sources
Everything upstream: operational databases (via CDC), lake/warehouse tables, event streams, and the request itself (data that only exists at prediction time, such as the amount of the transaction being scored).
→ The feature store does not own these sources. It reads them.

### Layer 2: Transformation
Three computation modes ([04](04-transformations.md)):

| Mode | Freshness | Computed when | Example (fraud use case) |
|---|---|---|---|
| Batch | hours/days | scheduled job | `amount_avg_30d` |
| Streaming | seconds/minutes | on each event | `txn_count_10m` |
| On-demand | real-time | at request time | `amount_vs_avg_30d_ratio` |

### Layer 3: Storage
Dual store ([06](06-storage-offline-online.md)):

| | Offline | Online |
|---|---|---|
| Holds | Every value ever computed, with timestamps | Only the latest value per entity |
| Optimized for | Large scans and joins | Single-key lookups (< 10 ms) |
| Used by | Training, batch scoring, analysis | Real-time inference |
| Tech | Delta/Parquet, BigQuery, Snowflake | Redis, DynamoDB, Lakebase |

### Layer 4: Serving
Two interfaces backed by the same definitions ([07](07-serving.md)):

- Offline/historical API → `entity_df` (keys + timestamps) in, point-in-time-correct feature matrix out.
- Online API → entity keys (+ request data) in, a single feature vector out, in milliseconds.

### Layer 5: Consumers
Training jobs, batch scoring jobs, real-time model services, analysts exploring features.

### Cross-cutting plane: Registry
Stores feature definitions as code (version-controlled) plus metadata. Enables discovery, reuse, governance and lineage ([08](08-registry-governance-lineage.md)).

### Cross-cutting plane: Monitoring
Checks freshness (is the pipeline running?), quality (nulls, ranges), drift (distribution change), skew (online vs offline) and serving latency ([09](09-monitoring.md)).

## 3. System context (C4-style)

The diagram shows the roles and systems around any feature store that serves real-time predictions. The business application is whatever needs the prediction; in the fraud example it is the payment system, which needs a fraud score in under 50 ms.

```mermaid
flowchart TB
    DS(["Data scientist<br/>defines features, trains models"])
    DE(["Data/ML engineer<br/>operates pipelines & infra"])
    APP(["Business application<br/>needs a prediction within its latency budget"])
    FS["Feature store<br/>(transform · store · serve · registry · monitor)"]
    DATA[("Source systems<br/>DBs, lake, streams")]
    MR["Model registry<br/>(MLflow / UC)"]
    MS["Model service<br/>(FastAPI / Model Serving)"]

    DS -- "feature definitions (code), training sets"--> FS
    DE -- "deploys, schedules, monitors"--> FS
    DATA -- "raw data"--> FS
    DS -- "registers models"--> MR
    MR -- "model + feature lineage"--> MS
    APP -- "event or request"--> MS
    MS -- "entity keys + request data"--> FS
    FS -- "feature vector"--> MS
    MS -- "prediction"--> APP
```

## 4. Lifecycle of a single feature

```mermaid
stateDiagram-v2
    [*] --> Ideation: hypothesis ("bursts of txns signal fraud")
    Ideation --> Prototype: notebook exploration
    Prototype --> Defined: feature definition as code + review
    Defined --> Registered: apply to registry
    Registered --> Backfilled: compute history (offline)
    Backfilled --> Validated: tests, PIT checks, offline model gain
    Validated --> Materialized: published to online store
    Materialized --> Serving: used by production model
    Serving --> Monitored
    Monitored --> Serving: healthy
    Monitored --> Fixed: drift / bug / stale
    Fixed --> Backfilled
    Serving --> Deprecated: no consumers left
    Deprecated --> [*]
```

## 5. Architecture patterns

| Pattern | Description | When |
|---|---|---|
| Virtual feature store | The feature store manages definitions and serving, but transformations run in your existing stack (dbt, Spark jobs). *Feast is this kind.* | You already have mature pipelines |
| Managed / physical feature store | The feature store also runs and orchestrates the transformations. *Tecton, Databricks Feature Views.* | You want the platform to own pipelines |
| Batch-only | Offline store + batch scoring, no online store | Predictions computed daily (churn lists) |
| Lambda-style | Batch backfill + streaming for freshness, merged at serving | Fraud, ads, recommendations |

## Checklist

- [ ] I can draw the five components and the two cross-cutting planes.
- [ ] I know which layer each technology in my stack belongs to.
- [ ] I chose a pattern (virtual vs managed, batch-only vs lambda).

Next: [03. Data model](03-data-model.md)
