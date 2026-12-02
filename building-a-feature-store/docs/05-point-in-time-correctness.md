# 05. Point-in-Time Correctness (Time Travel)

The most important guarantee a feature store gives for training: each training example only sees feature values that were known at that example's timestamp.

## 1. The leakage trap

Training rows are past events (transactions with their fraud labels). If you join the *current* customer stats onto a transaction from three weeks ago, the model learns from the future:

```mermaid
timeline
    title Customer 42, why a naive join leaks
    Nov 01 : txn A ($20, legit)
    Nov 10 : txn B ($900, FRAUD), the example we train on
    Nov 11 : stats now include B → amount_avg_30d jumps to $310
    Nov 30 : naive join uses TODAY's stats ($310) for txn B 
```

The model learns "high average ⇒ fraud", a pattern that includes the fraud itself. Offline AUC looks excellent and production performance collapses.

## 2. The as-of join

For each row `(entity_key, event_ts)` in the entity dataframe (the "spine"), pick, for each feature view, the row with the same key and the latest `feature_ts ≤ event_ts`, provided `feature_ts ≥ event_ts − ttl`.

### Worked example

Entity dataframe (training spine):

| transaction_id | customer_id | event_timestamp | is_fraud |
|---|---|---|---|
| t1 | 42 | 2026-11-09 15:00 | 0 |
| t2 | 42 | 2026-11-10 09:30 | 1 |
| t3 | 42 | 2026-11-13 12:00 | 0 |

Feature view `customer_txn_stats` (daily snapshots, TTL = 2 days):

| customer_id | event_timestamp | amount_avg_30d |
|---|---|---|
| 42 | 2026-11-09 00:00 | 40.0 |
| 42 | 2026-11-10 00:00 | 41.5 |
| 42 | 2026-11-11 00:00 | 310.0 ← includes the fraud on Nov 10 |

Result:

| transaction_id | event_timestamp | picked snapshot | amount_avg_30d | why |
|---|---|---|---|---|
| t1 | 11-09 15:00 | 11-09 00:00 | 40.0 | latest ≤ 15:00 on Nov 9 |
| t2 | 11-10 09:30 | 11-10 00:00 | 41.5 | Nov 11 snapshot is in the future → ignored  |
| t3 | 11-13 12:00 | *(11-11 00:00 is 2.5 days old > TTL)* | null | stale → missing (pipeline gap!) |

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
