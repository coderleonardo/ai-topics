# 01. What Is a Feature Store?

> One-line definition: a feature store is the data system that sits between raw data and ML models. It computes, stores, serves, governs and monitors features, so the same feature logic produces the same values for training and for production inference.

Source concepts: [*What is a Feature Store?*](https://www.databricks.com/blog/what-is-a-feature-store) (Mike Del Balso and Willem Pienaar, Tecton/Databricks). That article calls the feature store *"the interface between models and data"*.

---

## 1. What is a feature?

A feature is an input signal for a predictive model: a measurable property of an entity (a customer, a product, a device) at a point in time. Examples from different use cases:

| Use case | Feature (concept) | Example value | Why it helps |
|---|---|---|---|
| Fraud detection (the running example) | `txn_count_24h` | `14` | Bursts of activity suggest a stolen card |
| Fraud detection | `amount_vs_avg_30d_ratio` | `8.3` | Unusually large purchase compared with the customer's habits |
| Recommendations | `user_clicks_category_7d` | `23` | Recent interest in a category |
| Churn | `days_since_last_login` | `41` | Disengagement precedes cancellation |
| Demand forecasting | `store_sales_avg_28d` | `1,250` | Recent baseline for the same store |

When we say "feature" we mean the concept (`txn_count_24h`), not one value of it.

## 2. The problem without a feature store

Operational ML (fraud, recommendations, pricing, personalization) makes predictions inside live applications. That brings data problems that ordinary analytics pipelines don't have:

1. Accessing the right raw data: scattered across OLTP databases, event streams and the lake. Check more in [OLTP vs. OLAP: choosing between transactional and analytical databases](https://www.databricks.com/br/blog/oltp-vs-olap-choosing-between-transactional-and-analytical-databases) (Databricks blog, Portuguese) and [Data Lake vs. Cloud Data Warehouse: A Practical Guide for Data Scientists](https://www.databricks.com/blog/data-lake-vs-cloud-data-warehouse) (Databricks blog).
2. Building features from raw data: windows, aggregations and joins.
3. Combining features into training data: without leaking the future.
4. Calculating and serving features in production: at the latency the use case needs (milliseconds for real-time decisions, minutes or hours for batch scoring).
5. Monitoring features in production: freshness, quality, drift.

```mermaid
flowchart LR
    subgraph WITHOUT["Without a feature store"]
        direction TB
        R1[(Raw data)] --> NB1["Data scientist notebook<br/>(pandas logic)"]
        NB1 --> T1[Training set]
        T1 --> M1[Model]
        R1 --> J1["Engineer re-implements logic<br/>(Java/SQL in prod service)"]
        J1 --> S1[Production features]
        S1 --> M1
        R1 --> NB2["Team B rebuilds the<br/>same feature again"]
    end
```

Symptoms:

- Training-serving skew: the notebook and the production service compute "average amount" slightly differently (time zone, window edge, null handling). The model degrades quietly.
- Data leakage: a training set joins each entity's *current* values onto *past* events (for example, a customer's current stats onto last month's transactions). Offline metrics look great and production metrics collapse.
- Duplication: every team rebuilds the same features, and nobody knows which one is correct.
- Slow time to production: each new feature needs an engineering project.
- No observability: nobody notices when an upstream table stops updating.

## 3. The solution: define once, use everywhere

```mermaid
flowchart LR
    subgraph WITH["With a feature store"]
        direction TB
        R[(Raw data:<br/>batch + streams)] --> DEF["Feature definitions<br/>(code, versioned, in registry)"]
        DEF --> OFF[(Offline store<br/>full history)]
        DEF --> ON[(Online store<br/>latest values)]
        OFF -->|point-in-time join| TR[Training sets]
        ON -->|ms lookup| INF[Real-time inference]
        OFF --> BATCH[Batch scoring]
        TR --> MODEL[Model]
        MODEL --> INF
        DEF --> CAT[Catalog / discovery<br/>reuse by other teams]
    end
```

A feature store is an ML-specific data system that:

1. Runs data pipelines that turn raw data into feature values (or ingests values computed elsewhere).
2. Stores and manages the feature data: history offline, latest values online.
3. Serves feature data consistently for training (historical, point-in-time correct) and inference (fresh, low latency).

Plus two cross-cutting responsibilities:

4. Registers definitions and metadata (owners, versions, lineage), which enables discovery and reuse.
5. Monitors pipelines and data (freshness, quality, drift, serving health).

## 4. Benefits

| Benefit | How the feature store delivers it |
|---|---|
| Consistency between training and serving | One definition, two serving paths reading the same computed values |
| No leakage | Point-in-time ("time-travel") joins are built in |
| Reuse and collaboration | Registered features are discoverable, documented and shareable |
| Faster productionization | Data scientists ship features without bespoke engineering |
| Automation | Scheduled computation, backfills, materialization, logging |
| Governance | Versioning, lineage, ownership, access control |
| Observability | Freshness, quality and drift monitoring on every pipeline |

## 5. What a feature store is not

- Not a data warehouse replacement. The offline store usually *is* your lake or warehouse (S3/Delta, BigQuery, Snowflake). The feature store adds an ML-shaped abstraction on top of it.
- Not a model registry. It integrates with one (MLflow, UC) for lineage.
- Not mandatory for every ML project. See [§6](#6-when-do-you-need-one).
- Not only a database. The *store* is just one of five components.

## 6. When do you need one?

```mermaid
flowchart TD
    A{Models make predictions<br/>inside live applications?} -->|No, offline reports only| N1[Probably not needed:<br/>dbt + warehouse tables are enough]
    A -->|Yes| B{Need fresh features<br/>within seconds or minutes?}
    B -->|Yes| Y1[Strong case:<br/>online store + streaming]
    B -->|No| C{Several models or teams<br/>share features?}
    C -->|Yes| Y2[Strong case:<br/>registry + reuse]
    C -->|No| D{Training uses<br/>time-dependent features?}
    D -->|Yes| Y3[Good case:<br/>point-in-time correctness]
    D -->|No| N2[Start lightweight:<br/>feature tables + conventions]
```

## 7. Data uses inside a feature store

A feature store is the central hub for feature data across the ML lifecycle:

- Feature exploration and engineering
- Model iteration, training and debugging
- Feature discovery and sharing
- Production serving for inference
- Operational health monitoring

## 8. Pitfalls

- Treating the feature store as a "magic" fix for bad features. It enforces consistency, not quality.
- Moving everything at once. Adopt it gradually and integrate the pipelines you already have.
- Ignoring label timing (e.g. chargebacks arrive weeks later). See [05](05-point-in-time-correctness.md).

## Checklist

- [ ] I can explain the difference between a feature (concept) and a feature value.
- [ ] I can name the 5 components (Transformation, Storage, Serving, Registry, Monitoring).
- [ ] I understand training-serving skew and leakage and how a feature store prevents them.
- [ ] I decided whether my use case needs a feature store (decision tree above).

Next: [02. Architecture and layers](02-architecture-and-layers.md)
