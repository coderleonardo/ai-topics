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

The TTL is not stored in the feature table. The table only needs a correct timestamp on every row. The TTL is declared in the definition that reads the table: the feature view in Feast, the `FeatureLookup` on Databricks.

### Step by step: building a feature table with a TTL

The walkthrough builds `customer_txn_stats.amount_avg_30d` for customer 42 (the same data as the [point-in-time example](05-point-in-time-correctness.md#worked-example)). Two different times are involved, and in our code both columns happen to be called `event_timestamp`:

| | Event time | Snapshot time |
|---|---|---|
| Belongs to | a raw transaction | a feature row |
| Means | when the purchase happened | the moment the feature value becomes valid ("valid from") |
| Example | t2 happened on Nov 10 at 09:30 | the Nov 10 snapshot is valid from Nov 10 at 00:00 |
| Used for | deciding which transactions fall inside a window | the point-in-time join and the TTL check |

Step 1. Start from the raw events. Each transaction has its own event time:

| transaction_id | customer_id | event_timestamp (event time) | amount |
|---|---|---|---|
| (9 earlier purchases) | 42 | Oct 12 to Nov 8 | 350 in total |
| t1 | 42 | Nov 9, 15:00 | 50 |
| t2 | 42 | Nov 10, 09:30 | 900 |

Step 2. Choose the snapshot schedule and the window edges. Here: one snapshot per day at 00:00 UTC. The snapshot of day D summarizes the transactions whose event time is in `[D - 30 days, D)`, strictly before midnight. So the Nov 10 snapshot sees t1 but not t2, and the Nov 11 snapshot sees both.

```mermaid
gantt
    title Snapshot of Nov 10 for customer 42
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %b %d
    section Window
    transactions summarized, Oct 11 to Nov 10 00h00 :done, w, 2026-10-11 00:00, 2026-11-10 00:00
    section Snapshot time
    event_timestamp of the feature row, Nov 10 00h00 :milestone, m, 2026-11-10 00:00, 0d
    section TTL
    value usable until Nov 12 00h00 (TTL 2 days) :active, t, 2026-11-10 00:00, 2026-11-12 00:00
```

Step 3. Compute the feature rows. The pipeline (`local/pipelines/build_features.py`, simplified) groups the raw transactions by customer and snapshot, filters them by event time, and stamps each row with the snapshot time:

```sql
SELECT g.customer_id,
       g.snapshot_ts      AS event_timestamp,     -- snapshot time, NOT a transaction time
       avg(t.amount)      AS amount_avg_30d,
       now()              AS created_timestamp    -- when the job wrote the row
FROM grid g                                        -- one row per customer and snapshot day
LEFT JOIN transactions t
  ON  t.customer_id = g.customer_id
  AND t.event_timestamp >= g.snapshot_ts - INTERVAL 30 DAY
  AND t.event_timestamp <  g.snapshot_ts           -- event time strictly before the snapshot
GROUP BY g.customer_id, g.snapshot_ts
```

The resulting feature table. The job ran a few minutes after midnight each day, which is why `created_timestamp` differs from `event_timestamp`:

| customer_id | event_timestamp (snapshot time) | amount_avg_30d | created_timestamp |
|---|---|---|---|
| 42 | Nov 10, 00:00 | 40.00 | Nov 10, 00:06 |
| 42 | Nov 11, 00:00 | 118.18 | Nov 11, 00:05 |

If the job had run late, at 03:00, the rows would still be stamped 00:00: the value describes the data before midnight, regardless of when it was computed. Stamping the run time instead would make the value look fresher than it is.

Step 4. Declare the TTL where the table is read.

Feast (`local/feature_repo/data_sources.py` and `features.py`): the source says which column is the snapshot time, and the feature view carries the TTL.

```python
customer_txn_stats_source = FileSource(
    path="data/features/customer_txn_stats.parquet",
    timestamp_field="event_timestamp",            # snapshot time of each row
    created_timestamp_column="created_timestamp", # tie-break if a row is rewritten
)

customer_txn_stats_fv = FeatureView(
    name="customer_txn_stats",
    entities=[customer],
    ttl=timedelta(days=2),                        # a row is usable for 2 days after its snapshot time
    source=customer_txn_stats_source,
    ...
)
```

Databricks (notebooks 02 and 05): the table declares the key and the time column, and the TTL is given per lookup when building a training set.

```python
fe.create_table(
    name="fraud_fs.feature_store.customer_txn_stats",
    primary_keys=["customer_id", "event_timestamp"],
    timeseries_columns="event_timestamp",         # snapshot time; no TTL here
    df=features_df,
)

FeatureLookup(
    table_name="fraud_fs.feature_store.customer_txn_stats",
    lookup_key="customer_id",
    timestamp_lookup_key="event_timestamp",       # the transaction's event time in the training rows
    lookback_window=timedelta(days=2),            # the TTL, applied in training
)
```

Note that in the `FeatureLookup` the two times meet: `timestamp_lookup_key` is the event time of each training row (the transaction), and it is compared with the snapshot time of the feature rows, within the `lookback_window`. On Databricks the `lookback_window` is applied offline only (see notebook 05), so the online path needs its own staleness check.

Step 5. Read with the TTL. For a transaction at event time `t`, the value used is the latest snapshot with snapshot time `<= t`, if `t - snapshot time <= TTL`. For t2 (Nov 10, 09:30) that is the Nov 10 snapshot (9.5 hours old, within 2 days): 40.00. The next example shows what happens as the snapshot ages.

### Example: reading with two TTLs

The fraud model reads features with very different lifetimes. The rule is the same for both: compute the age of the latest value (`request time - event_timestamp`). If the age is within the TTL, use the value. Otherwise treat it as missing.

Daily feature `amount_avg_30d` (view `customer_txn_stats`, TTL = 2 days) for customer 42. Snapshots exist for Nov 10 and Nov 11 at 00:00. The pipeline failed on Nov 12 and Nov 13, so there are no snapshots for those days (the same data as the [point-in-time example](05-point-in-time-correctness.md#worked-example)).

| Request time | Latest snapshot | Age | Within 2 days? | Value used |
|---|---|---|---|---|
| Nov 11, 10:00 | Nov 11, 00:00 | 10 h | yes | 118.18 |
| Nov 12, 18:00 | Nov 11, 00:00 | 1 d 18 h | yes | 118.18 (one missed run is tolerated) |
| Nov 13, 12:00 | Nov 11, 00:00 | 2 d 12 h | no | missing (null) |

Streaming feature `txn_count_10m` (view `customer_realtime`, TTL = 10 minutes). The stream processor last pushed `txn_count_10m = 6` at 09:30:00, at the end of a card-testing burst. No events have arrived since.

| Request time | Latest push | Age | Within 10 min? | Value used |
|---|---|---|---|---|
| 09:35 | 09:30:00, value 6 | 5 min | yes | 6 |
| 09:45 | 09:30:00, value 6 | 15 min | no | missing, filled with 0 by the null policy |

Why missing is better than stale: at 09:45 the last six transactions are outside the 10-minute window, so the true count is 0. Without the TTL the model would still see 6 and treat a normal purchase as part of a burst. For the daily feature, the null on Nov 13 makes the broken pipeline visible (freshness alerts, a drop in coverage) instead of silently serving a 2.5-day-old average.

Where the TTL is applied:
- Training: the point-in-time join drops values older than the TTL (Feast `ttl` on the feature view; on Databricks, `lookback_window` on the `FeatureLookup`). See [docs/05](05-point-in-time-correctness.md).
- Serving: the same check must happen on online reads. Feast's online read does not apply it, so the template's API does (`FeatureFetcher` in `local/serving/app.py`). Training and serving then treat old values the same way, which avoids skew.

## 6. Feature service / feature spec

A feature service is a named, versioned list of the features one model consumes. It does not compute or store anything. It is a contract: "this model uses exactly these features, from these feature views". Training and serving both ask for features by that name.

The problem it solves: without it, the training script and the scoring API each keep their own list of feature names. When someone adds a feature to one list and forgets the other, the model receives columns it was not trained on, or misses some it expects. This is one of the most common causes of training-serving skew. With a feature service the list exists once, in the registry.

```mermaid
flowchart LR
    REG[(Registry)] -->|defines| FS[[feature service<br/>fraud_model_v1]]
    FS --> TR["Training<br/>get_historical_features<br/>point-in-time join, offline store"]
    FS --> SV["Serving<br/>get_online_features<br/>latest values, online store"]
    TR --> M[Model v1]
    SV -->|same features| M
```

What it does:
- Decouples the model from physical tables. The model asks for `fraud_model_v1`, not for files, tables or keys.
- Mixes feature kinds behind one name. Batch and streaming views are read from storage (offline for training, online for serving). On-demand views are computed from the request data and the stored features they depend on. The caller receives one flat set of features either way.
- Gives lineage: model → feature service → feature views → sources.

What it does not do:
- It does not guarantee column order or a null policy. The model expects a fixed column order and consistent handling of missing values, so keep that in one shared function used by both training and serving (`local/common/model_features.py` in the template).
- It does not, by itself, enforce TTL on online reads in every tool. Feast, for example, returns the last value even when it is older than the view's TTL, so the serving layer must check it (`FeatureFetcher` in `local/serving/app.py`).

Versioning: treat a feature service as immutable once a model is trained on it. To add, remove or change a feature, create a new service (`fraud_model_v2`), train a new model on it, and keep v1 until the old model is retired. Record the service name with the model (an MLflow tag in the template) and return it in every prediction, so any score can be traced to the exact feature set.

Databricks has no object called a feature service. The same idea is split in two:
- Model Serving: `fe.log_model(..., training_set=...)` saves the feature lookups and functions used in training inside the model. The endpoint then fetches exactly those features automatically, so the model carries its own feature list.
- Feature Serving (features without a model): `fe.create_feature_spec(name=..., features=[...])` creates a named, governed list in Unity Catalog. This is the closest equivalent to a Feast feature service.

The fraud example's service, with its 16 features, is described in [docs/12 §5](12-use-case-fraud.md#5-feature-service).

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
- [ ] Each model reads its features through one versioned feature service (or feature spec), used by both training and serving.

Next: [04. Transformations](04-transformations.md)
