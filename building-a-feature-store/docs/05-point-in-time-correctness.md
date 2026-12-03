# 05. Point-in-Time Correctness (Time Travel)

The most important guarantee a feature store gives for training: each training example only sees feature values that were known at that example's timestamp.

## 1. Two moments: inference and training

The same transaction is involved in two different moments, and this page is about the second one.

| | Inference (serving) | Training |
|---|---|---|
| When | the moment of the prediction, e.g. a transaction on Nov 10 at 09:30 | later, when we build the training set, e.g. Dec 1 |
| Store read | online store: only the latest value per key | offline store: the full history of snapshots |
| What the store holds | only values computed before that moment, because the future has not happened yet | every snapshot, including those computed after the transaction |
| Label | unknown (that is what we predict) | known (`is_fraud`, after chargebacks) |
| Risk | none for time travel: there is no future to read | reading values computed after the transaction (leakage) |

At inference time leakage is impossible: the online store can only hold the past. At training time the offline store holds everything, so for each historical transaction we must pick the feature values exactly as they were at that transaction's timestamp. The goal of the point-in-time join is that every training row looks exactly like what the model saw, or would have seen, at inference.

The table describes real-time inference, as in the fraud example. In batch scoring, inference reads the offline store as of the scoring time instead of the online store. The principle is the same: inference can only see values that existed at that time, and training rows must be built the same way.

## 2. The leakage trap

The example follows customer 42 and the feature `amount_avg_30d` (average amount over the last 30 days). The pipeline computes it once a day, at midnight, and stores a snapshot.

What happens in real time (the inference side):

1. Until Nov 9, customer 42 made 9 normal purchases totaling $350.
2. On Nov 9 at 15:00 they buy something for $50 (transaction t1, legit). That makes 10 purchases totaling $400, an average of $40.00.
3. On Nov 10 at 09:30 a fraudster uses the card for $900 (transaction t2). The scoring API reads the online store and gets `amount_avg_30d = 40.00`, the latest value at that moment.
4. At midnight on Nov 11 the pipeline recomputes the average, and it now includes the fraud: 11 purchases totaling $1,300, an average of $118.18.

What happens later (the training side): on Dec 1 the chargeback has confirmed that t2 was fraud, and we build a training set that includes t2 with its label. The offline store now holds every snapshot: Nov 10 (40.00), Nov 11 (118.18) and later ones. A naive join (`JOIN ON customer_id`, taking the latest snapshot) ignores the transaction's timestamp and attaches a value computed after the fraud, such as 118.18, which includes the fraud itself:

```mermaid
flowchart LR
    subgraph T["time →"]
        direction LR
        S1["Snapshot Nov 10 00:00<br/>amount_avg_30d = 40.00<br/>(10 purchases, $400)"]
        E(["Nov 10 09:30<br/>t2: $900, FRAUD<br/>row in the training set"])
        S2["Snapshot Nov 11 00:00<br/>amount_avg_30d = 118.18<br/>(now includes the $900)"]
        S1 --- E --- S2
    end
    S1 ==>|"point-in-time join: 40.00<br/>same as inference saw"| E
    S2 -.->|"naive join: 118.18<br/>value from the future"| E
```

The diagram shows the training side: two snapshots in the offline store competing to fill the same training row.

With the naive join the model learns "a high 30-day average means fraud". That pattern only exists because the fraud itself raised the average. At inference, the average read from the online store never includes the transaction being scored, so the pattern never shows up. Offline metrics look excellent and production performance collapses. This is leakage, and it is created when the training set is built, not when the model serves.

## 3. The as-of join (training)

The point-in-time join (also called as-of join) fixes this when the training set is built, with one rule. For each training row, take the most recent snapshot that already existed at the row's timestamp, and only if that snapshot is not older than the feature view's TTL. Formally: same key, the latest `feature_ts <= event_ts`, provided `feature_ts >= event_ts - ttl`. Otherwise the value is null.

> Please note that the TTL time is relative to each timestamp within the entity dataframe. TTL is not relative to the current point in time (when you run the query).
>
> [Feast: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)

In other words, every training row gets its own TTL window, `[event_ts - ttl, event_ts]`. Running the same query today or next year returns the same training set.

Which timestamp goes into the training rows? The prediction time: the moment the model would have made this prediction in production, which is when the online store would have been read. Each training row stands in for one past prediction, so it must use only what was known at that moment. The prediction moment is defined with the use case (framework Phase 1, see the use-case card in [docs/12](12-use-case-fraud.md#1-use-case-card-phase-1)), and the timestamp key follows from it:

| Use case | Prediction moment | Timestamp key in the training rows | Not the key |
|---|---|---|---|
| Fraud (this example) | the transaction is authorized | the transaction's event time | the chargeback date |
| Churn, scored weekly | every Monday, for every customer | that Monday's date | the date the customer cancelled |
| Loan default | the application is decided | the application time | the default date, months later |

In fraud the prediction time happens to equal the transaction time, which is why the example uses it. The label always arrives later, so never key on the label time: everything between the prediction and the label would leak into the features.

Keying on the snapshot time is a special case of the same rule. It is correct when predictions are made on the snapshot schedule (batch scoring), and wrong when they are made between snapshots (real-time scoring):

- Batch scoring (the churn row above): the model scores every customer at each snapshot, so the prediction time is the snapshot time. Training rows are `(customer, snapshot date)`, with features as of that snapshot and the label taken from a window after it (for example, "cancels in the next 30 days"). The join is an exact match on the snapshot date, with no as-of search.
- Real-time scoring (this example): the prediction happens at the transaction, at any time of day. Keying the transaction on a snapshot time goes wrong in one of these ways:

| What is done | What goes wrong |
|---|---|
| Key the transaction on the snapshot after it (end of day or next midnight) | that snapshot already includes the transaction and later ones: t2 would get 118.18, the leakage of §2 |
| Key it on the snapshot before it (round the event time down to midnight) | correct for daily features (it is what the as-of join picks), but streaming features such as `txn_count_10m` change minute by minute and a daily key cannot show what the online store held at 09:30 |
| Build one training row per customer per day, then serve per transaction | the model learns the end-of-day state of a customer but is used at arbitrary moments, so training and inference describe different situations |

To choose, ask when the model scores in production: on a schedule, key on the snapshot time; when an event happens, key on the event time and let the as-of join pick the latest snapshot before it. In this example both times are present: the feature tables are keyed by snapshot time, the training rows by transaction time, and the as-of join connects them.

### Worked example

The training set is built on Dec 1. The training rows (the "entity dataframe" or "spine") are past transactions with their timestamps and their now-known labels.

| transaction_id | customer_id | event_timestamp | amount | is_fraud |
|---|---|---|---|---|
| t1 | 42 | Nov 9, 15:00 | 50 | 0 |
| t2 | 42 | Nov 10, 09:30 | 900 | 1 |
| t3 | 42 | Nov 13, 12:00 | 35 | 0 |

The offline store holds the snapshots of `customer_txn_stats` (one per day at midnight, TTL = 2 days; how this table is built and where the TTL is declared is shown step by step in [docs/03 §5](03-data-model.md#step-by-step-building-a-feature-table-with-a-ttl)). The snapshots for Nov 12 and Nov 13 are missing because the pipeline failed on those days.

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

Row t2 gets 40.00, the same value the scoring API read from the online store at inference, on Nov 10 at 09:30. Row t3 shows why the TTL exists: without it, the training row would silently use a 2.5-day-old average. With it, the gap becomes a visible null. At inference the API applies the same TTL to the online value, so both sides treat the missing days the same way.

What the feature store SDK does when the training set is built (`get_historical_features`, offline store only):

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

### A second example: hourly driver stats (from the Feast docs)

The [Feast documentation](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) uses a ride-hailing example with the same mechanics on a shorter time scale. The tables below are adapted from it.

The feature view is called `driver_hourly_stats`. Its entity is the driver (`driver_id`), its source writes one row per driver per hour (an hourly snapshot), it has two features, `trips_today` and `earnings_today`, and its TTL is 2 hours.

Stored feature rows for driver 101 (the timestamp is the snapshot time):

| timestamp | driver_id | trips_today | earnings_today |
|---|---|---|---|
| 2021-09-17 00:00:00 | 101 | 0 | 0.00 |
| 2021-09-17 01:00:00 | 101 | 1 | 50.00 |
| 2021-09-17 02:00:00 | 101 | 3 | 142.00 |
| 2021-09-17 03:00:00 | 101 | 4 | 184.00 |
| 2021-09-17 04:00:00 | 101 | 6 | 238.00 |
| 2021-09-17 05:00:00 | 101 | 8 | 301.00 |

The labels dataframe (the entity dataframe): one row per trip, with its timestamp and the label `trip_success`.

| timestamp | driver_id | trip_success |
|---|---|---|
| 2021-09-16 23:00:00 | 101 | 0 |
| 2021-09-17 01:15:30 | 101 | 1 |
| 2021-09-17 04:32:45 | 101 | 0 |
| 2021-09-17 05:43:10 | 101 | 1 |
| 2021-09-17 16:26:17 | 101 | 0 |

The join scans backward from each label's timestamp, at most 2 hours:

| Label timestamp | Latest feature row at or before it | Age | Within 2 h? | trips_today | earnings_today |
|---|---|---|---|---|---|
| 09-16 23:00:00 | none (the first feature row is at 09-17 00:00) | n/a | n/a | null | null |
| 09-17 01:15:30 | 01:00:00 | 15 min 30 s | yes | 1 | 50.00 |
| 09-17 04:32:45 | 04:00:00 | 32 min 45 s | yes | 6 | 238.00 |
| 09-17 05:43:10 | 05:00:00 | 43 min 10 s | yes | 8 | 301.00 |
| 09-17 16:26:17 | 05:00:00 | 11 h 26 min 17 s | no | null | null |

The resulting training set keeps one row per label, with the label's timestamp as the timestamp key:

| timestamp | driver_id | trips_today | earnings_today | trip_success |
|---|---|---|---|---|
| 2021-09-16 23:00:00 | 101 | null | null | 0 |
| 2021-09-17 01:15:30 | 101 | 1 | 50.00 | 1 |
| 2021-09-17 04:32:45 | 101 | 6 | 238.00 | 0 |
| 2021-09-17 05:43:10 | 101 | 8 | 301.00 | 1 |
| 2021-09-17 16:26:17 | 101 | null | null | 0 |

Two different reasons produce a null: the first label is older than every feature row (nothing existed yet), and the last one is more than 2 hours after the latest feature row (the value expired). The feature rows at 00:00, 02:00 and 03:00 are not used by any label, but they stay in the feature table. The fraud example above shows the same rule with daily snapshots and a 2-day TTL.

## 4. Sources of leakage beyond the join

Even with a correct join, training rows can differ from what inference sees if the features themselves are defined differently in the two paths:

| Leak | Example | Fix |
|---|---|---|
| Window includes the current event | the offline (training) computation of `txn_count_24h` counts the transaction itself, but at inference the online value is read before that transaction is counted | Define edges explicitly (`<` vs `≤`) and use the same semantics in both paths |
| Label latency | `merchant_fraud_rate_30d` uses chargebacks not yet known | Lag label-based windows by the label latency |
| Event ts = job run time | Backfill for October stamped with today's date | Stamp with the "valid as of" time |
| Late-arriving data | Events arriving hours late are in the training history, but were not visible at inference | Use `created_timestamp` / processing-time cutoffs for strict replay |
| Random train/test split | Future rows in train, past rows in test | Time-based split (train on earlier, validate on later) |

## 5. Freshness simulation (advanced)

At inference, a daily batch feature can be up to 24 hours old (the Nov 10 snapshot is still the one served at 23:59). Training rows built with PIT joins against daily snapshots reproduce that same delay: t2 gets the snapshot from 00:00, not a value recomputed at 09:30. This is one more reason to store snapshots with honest timestamps instead of recomputing "perfect" rolling values offline, which inference never sees.

## 6. Testing PIT correctness

The framework requires an automated test of the training-side join (see `../local/tests/test_point_in_time.py`):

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
