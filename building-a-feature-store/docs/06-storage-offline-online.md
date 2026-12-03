# 06. The Storage Layer: Offline and Online

Feature stores persist feature data so the serving layer can retrieve it. Training and inference need opposite things. Training needs the full history, to rebuild what every feature looked like at many past moments. Real-time inference needs the current value of a few features for one entity, in milliseconds. No single database does both well, so there are almost always two stores.

```mermaid
flowchart LR
    BATCH[Batch transformations] -->|"append every value<br/>(history)"| OFF[("OFFLINE STORE<br/>system of record<br/>all values, with timestamps<br/>Delta / Parquet / BigQuery / Snowflake")]
    STREAM[Streaming transformations] -->|"append every value<br/>(history)"| OFF
    STREAM -->|"overwrite the latest value"| ON[("ONLINE STORE<br/>derived copy<br/>latest value per entity<br/>Redis / DynamoDB / Lakebase")]
    OFF -->|"materialization<br/>(copies the latest value per entity)"| ON
    OFF -->|"scans and point-in-time joins<br/>seconds to minutes"| TR[Training · batch scoring · analysis]
    ON -->|"lookup by entity key<br/>milliseconds"| RT[Real-time inference]
```

How to read it: every computed value lands in the offline store, which keeps all of them. The online store gets only the latest value per entity, either copied from the offline store (materialization) or written directly by the streaming pipeline. Training and batch scoring read history from the offline store; real-time inference reads current values from the online store.

## 1. Offline store

The offline store is the history of every feature. Each time a feature is computed, a new row is added and the old rows stay. It answers the question "what was the value of this feature for this entity at time t?", which is what training sets and batch scoring need ([05](05-point-in-time-correctness.md)).

Example (fraud use case), the card `c1` in the streaming view:

| `card_id` | `event_timestamp` | `created_timestamp` | `txn_count_10m` |
|---|---|---|---|
| c1 | 09:00 | 09:00:02 | 1 |
| c1 | 09:02 | 09:05:10 | 2 |
| c1 | 09:04 | 09:04:01 | 3 |

- Content: every feature value ever computed, one row per entity and event time, with the entity key, the event timestamp and the created timestamp ([03 §4](03-data-model.md#4-timestamps-the-most-important-columns)).
- How it is read: by large scans and point-in-time joins over millions of rows, in seconds to minutes. Nobody reads a single row at request time.
- Role: the system of record. If the online store is lost, it is rebuilt from here.
- Implementation: reuse the lake or warehouse you already have (Delta, Iceberg or Parquet on S3, BigQuery, Snowflake, Redshift). A separate copy just for features adds cost and a second version of the truth.
- Layout: partition by date and cluster by entity key, so a join reads only the dates and keys it needs. Keep history for at least the longest training period plus the longest feature window (a model trained on 12 months with a 30-day feature needs 13 months).

## 2. Online store

The online store holds the current state: the latest value of each feature for each entity. It answers the question "what is the value of this feature for this entity now?", fast enough to sit inside a request with a latency budget.

Example (fraud use case), the same card after the three writes above:

| key | `txn_count_10m` | `event_timestamp` |
|---|---|---|
| c1 | 3 | 09:04 |

- Content: one row per feature view and entity key, holding the latest feature values and their event timestamp. No history.
- How it is read: by key. The service sends `c1` and gets back the feature vector, in a few milliseconds even for the slowest 1% of requests, at many requests per second.
- Role: a derived copy for serving. Its values come from the offline store (materialization) or from the streaming pipeline.
- Freshness: it can be a few seconds behind the latest event, because writes are applied asynchronously. For most models this is fine.
- Implementation: key-value or low-latency databases (Redis, DynamoDB, Cassandra, Bigtable, Postgres or Lakebase).

### What it stores, and for how long

The online store is a real database, not a cache in front of the offline store. It keeps the data, and real-time reads never go to the offline store. What it does not keep is history: a new value overwrites the old one (an upsert), and a write with an older event timestamp than the stored one is skipped.

The three writes for `c1` from the examples above, in the order they arrived:

| Write | Event time | `txn_count_10m` | What the online store holds for `c1` afterwards |
|---|---|---|---|
| 1 | 09:00 | 1 | 1, event time 09:00 |
| 2 | 09:04 | 3 | 3, event time 09:04 (the 1 is gone) |
| 3 | 09:02 (late event) | 2 | 3, event time 09:04 (older write, skipped) |

The offline store has all three rows. The online store has one.

A value stays until one of three things happens:

| How a value leaves | When | Default? |
|---|---|---|
| Overwritten | a newer value for the same key arrives (materialization or stream) | yes, the normal path |
| Expired by the store | a storage expiry is configured, for example Feast's `key_ttl_seconds` for Redis, or the record TTL in SageMaker | no, opt-in |
| Deleted | the feature view is removed, the store is torn down, or an entity is deleted on request (e.g. privacy) | explicit action |

So by default a value has no time limit. If an entity stops producing events, the online store keeps its last value forever. In the fraud example, a card that made 5 transactions in a burst and then went quiet still shows `txn_count_10m = 5` a day later.

Two details matter here:

- The feature view TTL is not storage expiry. In Feast and Databricks the TTL (or `lookback_window`) is applied when the offline store is read. Feast's online read returns the stored value even when it is older than the TTL, and Databricks does not apply `lookback_window` online. The serving layer has to compare the value's event timestamp with the current time and treat an old value as missing ([03 §5](03-data-model.md#5-ttl-time-to-live), [§4](#4-consistency-between-the-stores)).
- Storage expiry, when you configure it, does not always count from the same moment. Feast's Redis `key_ttl_seconds` restarts at each write to the key, so it measures time since the last write. SageMaker counts from the record's event time. Neither replaces the age check in serving, because deletion can lag and the limit is not per feature.

Durability is a separate question from retention. Many online stores keep data in memory (Redis), and whether it survives a restart depends on how persistence is configured. This is acceptable because the online store is a derived copy: the offline store is the system of record, and a full materialization rebuilds the online store from it ([§3](#3-materialization)). Streaming-only values that were never written offline cannot be rebuilt this way, which is one more reason to write streams to both stores.

In this template: locally the online store is Redis, with no `key_ttl_seconds` and no persistence volume. Values stay until overwritten, they are lost when the container is recreated, and `make materialize-full` rebuilds them (streaming values come back with the next events). The TTL is applied in serving (`FeatureFetcher` in `local/serving/app.py`). On Databricks the online store is Lakebase, a managed Postgres database that keeps the published rows and updates them from the source table on each sync.

| Concern | Offline | Online |
|---|---|---|
| Size | TB–PB | GB (entities × features) |
| History | yes | no (latest only) |
| Latency | seconds–minutes | milliseconds |
| Cost driver | storage + compute scans | memory + QPS |
| Failure impact | training delayed | production predictions degrade |

## 3. Materialization

Materialization is the job that copies values from the offline store to the online store. It copies only the latest value of each entity, because the online store keeps no history ([§2](#2-online-store)). It usually runs on a schedule, right after the batch transformations that produce new offline rows. Streaming values that are written straight to the online store do not need it.

Each run copies only what is new since the previous run. The feature store remembers, per feature view, up to which time it has already copied (the "materialized until" mark, kept in the registry). A run looks at the offline rows whose event time falls between that mark and the end time of the run, keeps the newest row for each entity, writes those rows to the online store, and moves the mark forward.

```mermaid
sequenceDiagram
    participant SCH as Scheduler
    participant FS as Feature store
    participant REG as Registry
    participant OFS as Offline store
    participant ON as Online store
    SCH->>FS: 1. run materialization up to now
    FS->>REG: 2. until when was this view already copied?
    REG-->>FS: last mark (end of the previous run)
    FS->>OFS: 3. rows with event time after the last mark, up to now
    OFS-->>FS: the newest row per entity in that interval
    FS->>ON: 4. write those rows (one per entity)<br/>skip a row older than what is already stored
    FS->>REG: 5. move the mark to now
```

Example (fraud use case), a daily batch view with the feature `amount_avg_30d` and three cards. The previous run finished at Nov 9 02:00, and the scheduler starts a new run at Nov 10 02:00.

Offline store:

| `card_id` | `event_timestamp` | `amount_avg_30d` | In the interval (Nov 9 02:00, Nov 10 02:00]? |
|---|---|---|---|
| c7 | Nov 9 01:00 | 80.00 | no, copied by the previous run |
| c7 | Nov 9 12:00 | 85.00 | yes |
| c7 | Nov 10 01:00 | 90.00 | yes, the newest for c7 |
| c8 | Nov 9 18:00 | 40.00 | yes, the only one for c8 |
| c9 | Nov 8 01:00 | 15.00 | no, copied two runs ago |

Step by step:

1. The scheduler starts the run with end time Nov 10 02:00.
2. The registry says the view was copied until Nov 9 02:00.
3. The offline store is read for the interval after Nov 9 02:00, up to Nov 10 02:00. Three rows fall in it, two for c7 and one for c8, and only the newest per card comes back: 90.00 for c7 and 40.00 for c8. The 85.00 row for c7 is not copied, since it would be overwritten right away.
4. Those two rows are written to the online store.
5. The registry mark moves to Nov 10 02:00. The next run starts from there.

Online store, before and after the run:

| `card_id` | Before | After | Why |
|---|---|---|---|
| c7 | 80.00 (Nov 9 01:00) | 90.00 (Nov 10 01:00) | newer value copied |
| c8 | (missing) | 40.00 (Nov 9 18:00) | first value for this card |
| c9 | 15.00 (Nov 8 01:00) | 15.00 (Nov 8 01:00) | no new row, value kept |

The c9 row shows the point from [§2](#what-it-stores-and-for-how-long): materialization never removes a value. It only adds or overwrites.

Modes:

| Mode | What it copies | When to use |
|---|---|---|
| Incremental | rows after the last mark, up to now (the example above) | the regular scheduled run |
| Full (over a time range) | the newest row per entity over a range you choose, ignoring the mark | the first load, or rebuilding an online store that was wiped |
| Continuous | each change as it happens, read from the table's change feed (e.g. Delta change data feed) | when a schedule is too slow but there is no streaming pipeline |

One trap: the interval is based on the event time. A row that arrives late, with an event time before the last mark, is never picked up by an incremental run. If late data is common, rerun a full materialization over the affected range, or let the streaming path write those values.

In this template, `make materialize` runs the incremental mode, `make materialize-full` the full mode, and the daily Prefect flow runs the incremental mode after the batch features are rebuilt.

## 4. Consistency between the stores

Both stores must hold the same values for the same (key, ts). That is guaranteed when:
1. online values come only from materialization of offline rows, or
2. streaming writes go to both stores with the same values (push to online and offline).

Watch out for online TTL: when a stored online value is older than its offline TTL, the offline join returns null while the online store might still return the stale value. Enforce TTL in serving or expire keys in the online store.

## 5. Choosing storage technologies

```mermaid
flowchart TD
    Q1{Need real-time<br/>inference?} -->|No| OFFONLY[Offline store only<br/>+ batch scoring]
    Q1 -->|Yes| Q2{Latency target}
    Q2 -->|"< 5 ms, very high QPS"| REDIS[Redis / Dragonfly]
    Q2 -->|"< 20 ms, managed, AWS"| DDB[DynamoDB]
    Q2 -->|"< 20 ms, on Databricks"| LB[Lakebase online store]
    Q2 -->|dev / tests| SQLITE[SQLite]
```

## Checklist

- [ ] Offline store reuses the lake/warehouse; retention ≥ training horizon + max window.
- [ ] Online store chosen for latency/QPS target; capacity estimated (entities × features × bytes).
- [ ] Materialization schedule matches feature freshness; incremental where possible.
- [ ] I know how long the online store keeps a value (until overwritten, unless expiry is configured) and whether it survives a restart.
- [ ] TTL enforced consistently online and offline.

Next: [07. Serving](07-serving.md)
