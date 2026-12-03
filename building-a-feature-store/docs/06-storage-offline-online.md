# 06. The Storage Layer: Offline and Online

Feature stores persist feature data so the serving layer can retrieve it. Training and inference need opposite things, so there are almost always two stores.

```mermaid
flowchart LR
    T[Transformations] -->|append timestamped rows| OFF[("OFFLINE STORE<br/>Delta / Parquet / BigQuery / Snowflake<br/>months–years of history<br/>columnar, scan-optimized")]
    OFF -->|"materialization<br/>(latest value per key)"| ON[("ONLINE STORE<br/>Redis / DynamoDB / Cassandra / Lakebase<br/>latest value only<br/>key-value, lookup-optimized")]
    STREAM[Streaming pipeline] -->|upsert| ON
    STREAM -->|append log| OFF
    OFF --> TR[Training · batch scoring · analysis]
    ON --> RT[Real-time inference &lt; 10 ms]
```

## 1. Offline store

- Content: every feature value ever computed, with `entity_key`, `event_timestamp`, `created_timestamp`.
- Access pattern: big scans plus as-of joins over millions of rows.
- Implementation: reuse the existing lake/warehouse (S3 + Delta/Iceberg/Parquet, BigQuery, Snowflake, Redshift). Building a separate silo is an anti-pattern.
- Layout tips: partition or cluster by date, cluster by entity key, keep history for at least the longest training horizon plus the longest window.

## 2. Online store

- Content: only the latest value for each entity, a model of "the current state of the world".
- Access pattern: `GET key → feature vector`, p99 in single-digit milliseconds, high QPS.
- Consistency: usually eventually consistent. A few seconds of lag is fine for most ML.
- Implementation: key-value or low-latency DBs (Redis, DynamoDB, Cassandra, Bigtable, Postgres/Lakebase).
- Key design: `hash(feature_view, entity_key) → {feature: value, ..., _event_ts}`.

### What it stores, and for how long

The online store is a real database, not a cache in front of the offline store. It keeps the data, and real-time reads never go to the offline store. What it does not keep is history. For each feature view and entity key it holds one row: the latest feature values plus their event timestamp. A new value overwrites the old one (an upsert), and a write with an older event timestamp than the stored one is skipped.

Example (fraud use case), the card `c1` in the streaming view, after three events:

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

The process that copies the latest values from offline to online.

```mermaid
sequenceDiagram
    participant SCH as Scheduler
    participant FS as Feature store
    participant OFS as Offline store
    participant ON as Online store
    SCH->>FS: materialize_incremental(end=now)
    FS->>FS: read last materialized ts per feature view (registry)
    FS->>OFS: SELECT latest row per key WHERE ts in (last, now]
    OFS-->>FS: rows
    FS->>ON: upsert (key → values, event_ts)<br/>skip if older than stored value
    FS->>FS: update last materialized ts
```

Modes:
- Full (snapshot): rewrite everything. Simple, expensive. Use it for first loads and repairs.
- Incremental: only rows newer than the last run (needs change tracking, e.g. CDF on Delta).
- Continuous/streaming: sync on every change.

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
