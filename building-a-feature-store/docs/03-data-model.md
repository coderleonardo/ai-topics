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

The table uses the fraud example. Other use cases have their own entities: user and item (recommendations), store and product (demand forecasting), device (IoT), account (churn). The rules above apply to all of them.

## 3. Feature view / feature table

A group of features that share entity + source + schedule, and therefore the same TTL. It is the unit of definition, computation, materialization, ownership and reuse.

The two names come from different tools: Feast calls this object a feature view, and classic Databricks calls it a feature table. What really separates implementations is who computes the values:

| | Who computes the values | What the feature store holds | Kind |
|---|---|---|---|
| Feast `FeatureView` | you, with your own pipeline (in this template, the DuckDB job) | a definition pointing to a table that already exists | virtual |
| Databricks feature table | you, with your own Spark or SQL job | the table itself (Delta, with primary key and timestamp) | virtual |
| Databricks Feature View | Databricks, from a declared source, entity, time column, aggregation and window | the definition, plus the pipelines it generates and runs | managed |

Note the name trap: Feast's `FeatureView` is closer to a Databricks feature table than to a Databricks Feature View. In both, the feature store registers and serves values your pipeline produced; it never computes them. A Databricks Feature View knows the full logic, so it can backfill, update incrementally and expire windows by itself. See [02 §5](02-architecture-and-layers.md#5-architecture-patterns) for virtual vs managed and the [Databricks guide](../databricks/README.md#3-two-authoring-paths) for both paths in practice.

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

- Offline: in a PIT join, ignore values older than `event_ts − ttl`. The TTL is counted back from each training row's timestamp, not from the moment the query runs ([docs/05 §3](05-point-in-time-correctness.md#3-the-as-of-join-training)).
- Online: values older than the TTL should be treated as missing too. Not every online store enforces this, so check your tool.

Pick TTL ≈ schedule interval × 2. A daily feature gets a TTL of 2 days, so one missed run does not blank out every feature, but a dead pipeline is noticed quickly.

The TTL is not stored in the feature table, and it is set per feature view, not per feature. Features that need a different TTL usually belong in another view, because they are refreshed differently. Beware of a TTL of 0: in Feast it means no expiry at all, not "expires immediately". The table only needs a correct timestamp on every row. The TTL is declared in the definition that reads the table: the feature view in Feast, the `FeatureLookup` on Databricks.

Note: another way to look at TTL is as storage expiry instead of a rule applied when reading. In [Amazon SageMaker Feature Store](https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-time-to-live.html), the TTL is set on the feature group (or on each record) and expired records are hard-deleted from the online store, while the offline store keeps the history. The age is still measured from the record's event time (`ExpiresAt = EventTime + TtlDuration`), and deletion can take a while, so serving should still check the age itself.

### Step by step: building a feature table with a TTL

The steps apply to any feature table built from snapshots; only the numbers come from the fraud example. The walkthrough builds `customer_txn_stats.amount_avg_30d` for customer 42, from the raw transactions to the feature table (steps 1 to 4) and from the feature table to the training set (steps 5 and 6). It uses the same data as the [point-in-time example](05-point-in-time-correctness.md#worked-example). Two different times are involved, and in our code both columns happen to be called `event_timestamp`:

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
| t3 | 42 | Nov 13, 12:00 | 35 |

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

Step 3. Compute the feature rows. For each snapshot, the pipeline takes the transactions whose event time falls inside the window, aggregates them, and stamps the result with the snapshot time. On Nov 12 and Nov 13 the job failed, so those snapshots were never written:

| Snapshot (snapshot time) | Window | Transactions inside (by event time) | amount_avg_30d |
|---|---|---|---|
| Nov 9, 00:00 | Oct 10, 00:00 to Nov 9, 00:00 | the 9 earlier purchases | 350 / 9 = 38.89 |
| Nov 10, 00:00 | Oct 11, 00:00 to Nov 10, 00:00 | the 9 earlier purchases + t1 (Nov 9, 15:00) | 400 / 10 = 40.00 |
| Nov 11, 00:00 | Oct 12, 00:00 to Nov 11, 00:00 | the 9 earlier purchases + t1 + t2 (Nov 10, 09:30) | 1,300 / 11 = 118.18 |
| Nov 12, 00:00 | | job failed | not written |
| Nov 13, 00:00 | | job failed | not written |

The resulting feature table, as stored. The job ran a few minutes after midnight each day, which is why `created_timestamp` (when the row was written) differs from `event_timestamp` (the snapshot time):

| customer_id | event_timestamp (snapshot time) | amount_avg_30d | created_timestamp |
|---|---|---|---|
| 42 | Nov 9, 00:00 | 38.89 | Nov 9, 00:05 |
| 42 | Nov 10, 00:00 | 40.00 | Nov 10, 00:06 |
| 42 | Nov 11, 00:00 | 118.18 | Nov 11, 00:05 |

The transactions' own event times are gone from this table: they were only used to decide what goes into each window. If the job had run late, at 03:00, the rows would still be stamped 00:00, because the value describes the data before midnight regardless of when it was computed. Stamping the run time instead would make the value look fresher than it is.

Step 4. Declare the TTL where the table is read. The table says which column is the snapshot time; the reading definition adds the TTL:

| | Which column is the snapshot time | Where the TTL is set |
|---|---|---|
| Feast | the source's timestamp field (`event_timestamp`) | the feature view: `ttl` = 2 days (`local/feature_repo/features.py`) |
| Databricks | the table's timeseries column (`event_timestamp`), set when the table is created (notebook 02) | each `FeatureLookup` used for training: `lookback_window` = 2 days (notebook 05) |

In the Databricks lookup the two times meet: the training row's transaction event time is compared with the feature rows' snapshot time, and only snapshots within the lookback window qualify. The lookback window applies only when building training sets, so the online path needs its own staleness check.

Step 5. Apply the TTL to each transaction. For a transaction at event time `t`, the value used is the latest snapshot with snapshot time `<= t`, if `t - snapshot time <= TTL` (2 days). Otherwise the value is missing. For the three transactions of step 1:

| transaction_id | event time | latest snapshot <= event time | age | within 2 days? | amount_avg_30d |
|---|---|---|---|---|---|
| t1 | Nov 9, 15:00 | Nov 9, 00:00 | 15 h | yes | 38.89 |
| t2 | Nov 10, 09:30 | Nov 10, 00:00 | 9.5 h | yes | 40.00 |
| t3 | Nov 13, 12:00 | Nov 11, 00:00 | 2 d 12 h | no | missing (null) |

Each transaction gets the value that existed when it happened: t1 does not see itself, t2 does not see the fraud it is, and t3 gets null instead of a stale average because two runs were missed.

Step 6. Build the training set. Steps 3 and 5 involve two different tables, and only the second one is used to train:

| | Feature table (step 3) | Training set (this step) |
|---|---|---|
| One row per | customer and snapshot day | labeled transaction |
| TTL | not applied: rows are stored as computed | applied while the table is built |
| Lifetime | permanent, in the offline store, shared by every model | created for one training run (Feast `get_historical_features`, Databricks `create_training_set`) |
| Changes after the join? | no: the Nov 11 row stays, because later transactions need it | it is the output |

The training set starts from the labeled transactions (the "spine"), known once the chargebacks are in. The point-in-time join with TTL from step 5 adds the stored feature, and the on-demand features are then computed on each joined row. Here `amount_vs_avg_30d_ratio = amount / amount_avg_30d`, with the sentinel -1 when the average is missing (see `local/feature_repo/on_demand.py`):

| transaction_id | customer_id | event time (timestamp key) | amount | amount_avg_30d | amount_vs_avg_30d_ratio | is_fraud |
|---|---|---|---|---|---|---|
| t1 | 42 | Nov 9, 15:00 | 50 | 38.89 | 1.29 | 0 |
| t2 | 42 | Nov 10, 09:30 | 900 | 40.00 | 22.50 | 1 |
| t3 | 42 | Nov 13, 12:00 | 35 | null | -1.00 | 0 |

The keys of the join are `customer_id` and the transaction's event time. Each event time is compared with the snapshot times of the feature table (latest snapshot time <= event time, within the TTL), so the snapshot time is used only during the join and is not a column of the training set. Each row stays a transaction, stamped with the moment the prediction would have been made.

This is the table the model is trained on (in the real project it has all 16 features of `fraud_model_v1`, each joined with its own view's TTL). Every value in it is the value the model saw, or would have seen, at inference: t2's ratio of 22.50 is exactly what the scoring API computed on Nov 10 at 09:30 from the online store. See [docs/05](05-point-in-time-correctness.md#worked-example) for the same join from the training side.

### Example: a daily and a streaming TTL

The fraud model reads features with very different lifetimes, and the rule is the same for both: compute the age of the latest value (`request time - snapshot time`); if it is within the TTL, use the value, otherwise treat it as missing.

For the daily feature, steps 5 and 6 already show both outcomes. One more case explains the 2-day choice: a request on Nov 12 at 18:00 would still get 118.18, because the Nov 11 snapshot is 1 d 18 h old. One missed run (Nov 12) is tolerated; two (Nov 12 and 13) are not, as t3 shows.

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

### Feature view vs feature service

The two objects sit on opposite sides of the feature store. A feature view says how a group of features is produced; a feature service says which features a consumer receives.

| | Feature view ([§3](#3-feature-view--feature-table)) | Feature service / feature spec |
|---|---|---|
| Question it answers | how is this feature computed and stored? | which features does this consumer get? |
| Side | producer | consumer |
| Scope | one group of features for one entity, with one source, schedule and TTL | a mix of views and entities, plus on-demand features |
| Holds data? | yes: its values live in the offline and online stores | no: it is a list of names |
| Used by | every model or team that needs those features | one model, endpoint or rules engine |
| Feast | `FeatureView` | `FeatureService` |
| Databricks | feature table or Feature View | `FeatureSpec`, or the feature list `fe.log_model` packages in the model |

In the fraud example, the view `customer_txn_stats` produces `txn_count_24h` and `amount_avg_30d` for each customer. The service `fraud_model_v1` takes those two together with features from the merchant and streaming views and the on-demand ratio, and hands them to the model as one set. One view can feed many services, and one service reads many views. Deleting a service deletes no data, only a selection.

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
