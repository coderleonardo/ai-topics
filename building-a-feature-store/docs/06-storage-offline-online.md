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
- [ ] TTL enforced consistently online and offline.

Next: [07. Serving](07-serving.md)
