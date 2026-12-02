# 03. The Feature Store Data Model

Feature stores use an entity-based, time-stamped data model. Every feature value is attached to:

1. an entity key (who/what: `customer_id = 42`), and
2. an event timestamp (when it became true: `2026-11-30T00:00:00Z`).

This small amount of structure is enough to standardize feature management, fits how feature engineering already works, and makes production retrieval a simple key lookup.

## 1. Core objects

```mermaid
erDiagram
    ENTITY ||--o{ FEATURE_VIEW : "is key of"
    DATA_SOURCE ||--o{ FEATURE_VIEW : "feeds"
    FEATURE_VIEW ||--|{ FEATURE : "contains"
    FEATURE_SERVICE }o--|{ FEATURE_VIEW : "selects features from"
    MODEL ||--|| FEATURE_SERVICE : "consumes"
    ON_DEMAND_VIEW }o--o{ FEATURE_VIEW : "reads"
    ON_DEMAND_VIEW }o--|| REQUEST_SOURCE : "reads"
    FEATURE_SERVICE }o--o{ ON_DEMAND_VIEW : "selects"

    ENTITY {
        string name "customer"
        string join_key "customer_id"
        string description
    }
    DATA_SOURCE {
        string type "file | table | stream | push"
        string path_or_table
        string timestamp_field
    }
    FEATURE_VIEW {
        string name "customer_txn_stats"
        duration ttl "2 days"
        bool online
        string owner
        map tags
    }
    FEATURE {
        string name "amount_avg_30d"
        string dtype "float"
        string description
    }
    FEATURE_SERVICE {
        string name "fraud_model_v1"
    }
    ON_DEMAND_VIEW {
        string name "txn_request_features"
        string udf
    }
    REQUEST_SOURCE {
        string fields "amount, txn_country"
    }
    MODEL {
        string name "fraud_model"
        int version
    }
```

## 2. Entity

The business object a feature describes. Choose entities by asking *"what do I look up at prediction time?"*

| Entity | Join key | Example features |
|---|---|---|
| customer | `customer_id` | `txn_count_24h`, `amount_avg_30d`, `home_country` |
| merchant | `merchant_id` | `merchant_fraud_rate_30d`, `merchant_txn_count_7d` |
| customer × merchant (composite) | `customer_id, merchant_id` | `n_prior_txns_with_merchant` |

Rules of thumb:
- Join keys must be available in the request at inference time.
- Use stable IDs (no emails or names). Use scalar types.
- Composite keys are allowed but grow the key space quickly.

## 3. Feature view / feature table

A group of features that share entity + source + schedule. It is the unit of definition, computation, materialization, ownership and reuse.

Physical shape (offline):

| customer_id | event_timestamp | txn_count_24h | amount_sum_24h | amount_avg_30d | created_timestamp |
|---|---|---|---|---|---|
| 42 | 2026-11-28 00:00 | 3 | 120.50 | 41.10 | 2026-11-28 00:05 |
| 42 | 2026-11-29 00:00 | 1 | 15.00 | 40.20 | 2026-11-29 00:04 |
| 42 | 2026-11-30 00:00 | 9 | 1890.00 | 98.70 | 2026-11-30 00:06 |

Physical shape (online): one row per key, the latest values only:

| key | values |
|---|---|
| `customer_txn_stats:42` | `{txn_count_24h: 9, amount_sum_24h: 1890.0, amount_avg_30d: 98.7, _ts: 2026-11-30 00:00}` |

## 4. Timestamps: the most important columns

```mermaid
timeline
    title One feature row, three notions of time
    Nov 29, 23h59 : Last transaction included in the window (data cutoff)
    Nov 30, 00h00 : event_timestamp, the value is TRUE as of this instant
    Nov 30, 00h06 : created_timestamp, the row was WRITTEN to the store
    Nov 30, 00h10 : materialized to online store, AVAILABLE for serving
```

- event_timestamp drives point-in-time joins. It must mean *"value valid as of"*. Never set it to the job run time if the data is older.
- created_timestamp breaks ties when the same `(key, event_timestamp)` is written twice (a corrected backfill wins).
- The gap between event time and availability is your feature freshness.

## 5. TTL (time-to-live)

How old a value may be before it is treated as missing.

- Offline: in a PIT join, ignore values older than `event_ts − ttl`.
- Online: values older than the TTL should be treated as missing too. Not every online store enforces this, so check your tool.

Pick TTL ≈ schedule interval × 2. A daily feature gets a TTL of 2 days, so one missed run does not blank out every feature, but a dead pipeline is noticed quickly.

## 6. Feature service / feature spec

A named list of features a model consumes. It:
- decouples models from physical tables,
- gives lineage (model → features → sources),
- is versioned (`fraud_model_v1`, `fraud_model_v2`).

## 7. Naming conventions (adopt them as part of the framework)

```
<entity>_<metric>_<aggregation>_<window>      → customer_amount_avg_30d
<entity>_<boolean_condition>                 → customer_is_new
<feature_view> = <entity>_<theme>[_<freq>]   → customer_txn_stats_daily
<feature_service> = <model>_v<major>         → fraud_model_v1
```

Required metadata per feature view: `owner`, `description`, `tags: {team, domain, pii, tier}`.

## Checklist

- [ ] Entities listed, with join keys available at request time.
- [ ] Each feature view has entity, source, timestamp, TTL, owner, description.
- [ ] Event timestamps mean "valid as of", not "job ran at".
- [ ] Naming convention adopted.

Next: [04. Transformations](04-transformations.md)
