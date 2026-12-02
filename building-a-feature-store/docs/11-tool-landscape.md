# 11. Tool Landscape

How the main market options cover the five components. Capabilities change quickly, so check vendor docs before deciding (status as of late 2026).

## 1. Comparison matrix

| Tool | Type | Transformation | Offline store | Online store | Serving | Registry | Monitoring |
|---|---|---|---|---|---|---|---|
| Feast (OSS) | Virtual | On-demand only (+ push for streaming); batch runs in your pipelines | Plug-in: file/Parquet, BigQuery, Snowflake, Redshift, Spark, DuckDB, Postgres | Plug-in: Redis, SQLite, DynamoDB, Postgres, Cassandra, Bigtable… | Python SDK, feature server (HTTP/gRPC) | File/SQL registry, Web UI | External (Evidently, GE) |
| Databricks Feature Store | Managed (UC) | Spark, Feature Views (declarative aggregations), streaming, UC Python UDFs | Delta tables in Unity Catalog | Databricks Online Feature Store (Lakebase) | Model Serving with automatic lookup, Feature Serving endpoints | Unity Catalog (lineage, ACLs) | Lakehouse Monitoring / data profiling |
| Tecton (now part of Databricks) | Managed | Batch, streaming, real-time; declarative | Lake (S3/Delta) | DynamoDB / Redis | REST API | Yes | Built-in |
| Hopsworks | Platform (OSS + managed) | Spark/Flink/Python pipelines | Hudi/Delta lakehouse | RonDB | SDK, REST | Yes | Built-in stats/validation |
| AWS SageMaker Feature Store | Managed | External (Glue, EMR, Data Wrangler) | S3 (Iceberg/Glue) | Managed online store | SDK/API | Feature groups catalog | Via SageMaker Model Monitor |
| Google Vertex AI Feature Store | Managed | BigQuery SQL | BigQuery | Bigtable / optimized serving | SDK/API | Yes | Built-in |
| Azure ML managed feature store | Managed | Spark | ADLS | Redis | SDK | Yes | Built-in |

## 2. Supporting tools used by the market

| Concern | Tools |
|---|---|
| Batch transformation | SQL/dbt, Spark, DuckDB, Polars |
| Streaming | Kafka/Kinesis + Flink, Spark Structured Streaming, Bytewax |
| Orchestration | Airflow, Prefect, Dagster, Lakeflow Jobs |
| Data validation | Great Expectations, Pandera, Soda, Evidently tests |
| Drift monitoring | Evidently, WhyLabs, NannyML, Lakehouse Monitoring |
| Model registry/tracking | MLflow, Weights & Biases |
| Model serving | FastAPI, BentoML, KServe, Seldon, Databricks Model Serving |

## 3. How to choose

```mermaid
flowchart TD
    A{Already on a data platform?} -->|Databricks| DB[Databricks Feature Store]
    A -->|AWS-native, SageMaker| SM[SageMaker Feature Store]
    A -->|GCP, BigQuery| VX[Vertex AI Feature Store]
    A -->|Mixed / on-prem / want OSS| B{Who runs transformations?}
    B -->|Our existing pipelines| FEAST[Feast]
    B -->|The platform should| C{Budget for managed?}
    C -->|Yes| TEC[Tecton / Hopsworks managed]
    C -->|No| HOPS[Hopsworks OSS]
```

## 4. Why this template uses Feast locally and Databricks in the cloud

- Feast is the most widely used open-source feature store and runs fully local. It is a *virtual* feature store, so you see every component explicitly (you write the pipelines, it manages definitions, PIT joins, materialization and serving).
- Databricks is the *managed* counterpart: the same concepts with platform-managed pipelines, governance (Unity Catalog) and serving. The concept mapping table in [`../databricks/README.md`](../databricks/README.md#concept-mapping) links the two.
