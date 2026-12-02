# 05. Point-in-Time Correctness (Time Travel)

The most important guarantee a feature store gives for training: each training example only sees feature values that were known at that example's timestamp.

## 1. The leakage trap

A training set is made of past events with their labels. For each event we attach the feature values, and the question is: which values? The correct answer is the values that existed at the moment of the event, because those are the only values the model will have in production.

The example follows customer 42 and the feature `amount_avg_30d` (average amount over the last 30 days). The pipeline computes it once a day, at midnight, and stores a snapshot.

1. Until Nov 9, customer 42 made 9 normal purchases totaling $350.
2. On Nov 9 at 15:00 they buy something for $50 (transaction t1, legit). That makes 10 purchases totaling $400, an average of $40.00.
3. On Nov 10 at 09:30 a fraudster uses the card for $900 (transaction t2, fraud). This is the example we want to train on.
4. At midnight on Nov 11 the pipeline recomputes the average, and it now includes the fraud: 11 purchases totaling $1,300, an average of $118.18.

When the $900 transaction was authorized, the latest average was $40.00. The fraud had not happened yet, so it could not be in the average. A naive join (`JOIN ON customer_id`) ignores time and attaches the current value, $118.18, which was computed after the fraud and includes it:

```mermaid
flowchart LR
    subgraph T["time →"]
        direction LR
        S1["Snapshot Nov 10 00:00<br/>amount_avg_30d = 40.00<br/>(10 purchases, $400)"]
        E(["Nov 10 09:30<br/>t2: $900, FRAUD<br/>training example"])
        S2["Snapshot Nov 11 00:00<br/>amount_avg_30d = 118.18<br/>(now includes the $900)"]
        S1 --- E --- S2
    end
    S1 ==>|"point-in-time join: 40.00<br/>what production would see"| E
    S2 -.->|"naive join: 118.18<br/>value from the future"| E
```

With the naive join the model learns "a high 30-day average means fraud". That pattern only exists because the fraud itself raised the average. In production the average at authorization time never includes the transaction being scored, so the pattern never shows up. Offline metrics look excellent and production performance collapses. This is leakage.

## 2. The as-of join

The point-in-time join (also called as-of join) fixes this with one rule. For each training row, take the most recent snapshot that already existed at the row's timestamp, and only if that snapshot is not older than the feature view's TTL. Formally: same key, the latest `feature_ts <= event_ts`, provided `feature_ts >= event_ts - ttl`. Otherwise the value is null.

### Worked example

The training rows (the "entity dataframe" or "spine"): the events we train on, with their timestamps and labels.

| transaction_id | customer_id | event_timestamp | amount | is_fraud |
|---|---|---|---|---|
| t1 | 42 | Nov 9, 15:00 | 50 | 0 |
| t2 | 42 | Nov 10, 09:30 | 900 | 1 |
| t3 | 42 | Nov 13, 12:00 | 35 | 0 |

The stored snapshots of `customer_txn_stats` (one per day at midnight, TTL = 2 days). The snapshots for Nov 12 and Nov 13 are missing because the pipeline failed on those days.

| customer_id | event_timestamp (valid from) | amount_avg_30d | what it summarizes |
|---|---|---|---|
| 42 | Nov 9, 00:00 | 38.89 | 9 purchases, $350 |
| 42 | Nov 10, 00:00 | 40.00 | 10 purchases, $400 (includes t1) |
| 42 | Nov 11, 00:00 | 118.18 | 11 purchases, $1,300 (includes the fraud t2) |
| 42 | Nov 12, 00:00 | (missing) | pipeline failed |
| 42 | Nov 13, 00:00 | (missing) | pipeline failed |

Result of the point-in-time join:

| transaction_id | event_timestamp | snapshot picked | amount_avg_30d | why |
|---|---|---|---|---|
| t1 | Nov 9, 15:00 | Nov 9, 00:00 | 38.89 | the latest snapshot before 15:00 on Nov 9; it does not include t1 itself |
| t2 | Nov 10, 09:30 | Nov 10, 00:00 | 40.00 | the Nov 11 snapshot is later than the event, so it is ignored; no leakage |
| t3 | Nov 13, 12:00 | none | null | the latest snapshot (Nov 11, 00:00) is 2.5 days old, more than the 2-day TTL |

Row t2 gets 40.00, exactly the value the online store would have returned when the transaction was authorized. Row t3 shows why the TTL exists: without it, t3 would silently use a 2.5-day-old average. With it, the gap becomes a visible null, which the model handles the same way in training and in serving.

What the feature store SDK does internally:

```mermaid
sequenceDiagram
    autonumber
    participant U as User code
    participant FS as Feature store SDK
    participant OFS as Offline store
    U->>FS: get_historical_features(entity_df, features)
    FS->>FS: validate entity_df has join keys + event_timestamp
    loop for each feature view
        FS->>OFS: scan rows for keys in [min_ts − ttl, max_ts]
        OFS-->>FS: candidate feature rows
        FS->>FS: as-of join: latest feature_ts ≤ event_ts<br/>and feature_ts ≥ event_ts − ttl<br/>tie-break by created_ts
    end
    FS->>FS: run on-demand UDFs on joined rows
    FS-->>U: training dataframe (one row per spine row)
```

## 3. Sources of leakage beyond the join

| Leak | Example | Fix |
|---|---|---|
| Window includes the current event | `txn_count_24h` counts the transaction being scored when it's computed offline, but not online | Define edges explicitly (`<` vs `≤`) and use the same semantics in both paths |
| Label latency | `merchant_fraud_rate_30d` uses chargebacks not yet known | Lag label-based windows by the label latency |
| Event ts = job run time | Backfill for October stamped with today's date | Stamp with the "valid as of" time |
| Late-arriving data | Events arriving hours late get counted in history but weren't visible in real time | Use `created_timestamp` / processing-time cutoffs for strict replay |
| Random train/test split | Future rows in train, past rows in test | Time-based split (train on earlier, validate on later) |

## 4. Freshness simulation (advanced)

A real-time model sees values with some serving delay (a daily batch feature can be up to 24h old at request time). PIT joins against daily snapshots naturally reproduce that delay, which is one more reason to store snapshots with honest timestamps instead of recomputing "perfect" rolling values offline.

## 5. Testing PIT correctness

The framework requires an automated test (see `../local/tests/test_point_in_time.py`):

1. Create a feature row at `T+1h` with an obviously wrong value (e.g. `999`).
2. Request features for an entity row at `T`.
3. Assert the value is not `999`.
4. Request with a row at `T + ttl + ε` and assert the value is null.

## Checklist

- [ ] Training sets are built only with PIT joins (never `JOIN ON key` alone).
- [ ] TTLs are set on every feature view.
- [ ] Window edges and label delays are documented and tested.
- [ ] Train/validation split is time-based.
- [ ] A PIT unit test exists and runs in CI.

Next: [06. Storage: offline and online](06-storage-offline-online.md)
