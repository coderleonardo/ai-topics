# 12. Running Example: Credit-Card Fraud Detection

The same use case is implemented in theory, [locally](../local/README.md) and [on Databricks](../databricks/README.md). This page is the filled-in output of Phases 1–3 of the [framework](10-framework-step-by-step.md).

## 1. Use-case card (Phase 1)

| Item | Value |
|---|---|
| Business goal | Block or review fraudulent card transactions before authorization |
| Prediction moment | When a transaction is authorized |
| Latency budget | p99 < 50 ms end-to-end, feature lookup < 10 ms |
| Label | `is_fraud` (1 = confirmed fraud) |
| Label latency | up to ~7 days (chargebacks) |
| Entities / join keys | `customer_id`, `merchant_id` |
| Request data | `amount`, `txn_country`, `channel`, `transaction_timestamp` |
| Model | Gradient-boosted trees, outputs `fraud_probability` |
| Decision | `> 0.8` block, `0.5–0.8` review, else approve |

## 2. Data sources (Phase 2)

```mermaid
erDiagram
    CUSTOMERS ||--o{ TRANSACTIONS : makes
    MERCHANTS ||--o{ TRANSACTIONS : receives
    CUSTOMERS {
        int customer_id PK
        string home_country
        double credit_limit
        timestamp signup_timestamp
    }
    MERCHANTS {
        int merchant_id PK
        string category
        string country
    }
    TRANSACTIONS {
        string transaction_id PK
        int customer_id FK
        int merchant_id FK
        double amount
        string txn_country
        string channel
        timestamp event_timestamp
        int is_fraud
    }
```

The synthetic generator (`local/scripts/generate_data.py`, `databricks/notebooks/01_setup_catalog_and_data.py`) plants learnable fraud patterns: bursts of transactions within minutes, foreign transactions, amounts far above the customer's usual spend, and risky merchants.

## 3. Feature catalog (Phase 3)

| Feature view | Feature | Entity | Mode | Window / edge | TTL | Hypothesis |
|---|---|---|---|---|---|---|
| `customer_profile` | `home_country` | customer | batch daily | latest | 365 d | needed for foreign check |
| | `credit_limit` | customer | batch daily | latest | 365 d | spend capacity |
| | `account_age_days` | customer | batch daily | as of snapshot | 365 d | new accounts riskier |
| `customer_txn_stats` | `txn_count_24h` | customer | batch daily | `[D-1d, D)` | 2 d | activity level |
| | `amount_sum_24h` | customer | batch daily | `[D-1d, D)` | 2 d | spend velocity |
| | `txn_count_7d` | customer | batch daily | `[D-7d, D)` | 2 d | activity baseline |
| | `amount_avg_30d` | customer | batch daily | `[D-30d, D)` | 2 d | habitual amount |
| | `amount_std_30d` | customer | batch daily | `[D-30d, D)` | 2 d | habitual variance |
| | `distinct_merchants_30d` | customer | batch daily | `[D-30d, D)` | 2 d | behavioral breadth |
| `merchant_risk` | `merchant_txn_count_7d` | merchant | batch daily | `[D-7d, D)` | 2 d | merchant volume |
| | `merchant_fraud_rate_30d` | merchant | batch daily | `[D-37d, D-7d)` label-delayed | 2 d | risky merchants |
| `customer_realtime` | `txn_count_10m` | customer | streaming (push) | `[t-10m, t]` incl. current txn | 10 min | card-testing bursts |
| | `amount_sum_10m` | customer | streaming (push) | `[t-10m, t]` incl. current txn | 10 min | burst spend |
| `txn_request_features` (on-demand) | `amount_vs_avg_30d_ratio` | n/a | on-demand | request vs. stored | n/a | unusual amount |
| | `amount_zscore_30d` | n/a | on-demand | request vs. stored | n/a | unusual amount |
| | `is_foreign_txn` | n/a | on-demand | request vs. stored | n/a | travel / stolen card |

Null policy: tree model handles NaN natively. Streaming features with no event in the window → `0` (applied identically in training and serving). On-demand features return `-1` when the denominator is missing.

Streaming semantics: the stream processor updates `customer_realtime` before the transaction is scored, so the feature *includes* the current transaction both online and in the offline log.

## 4. Feature service

`fraud_model_v1` = all of the above. It is used for training (historical retrieval) and serving (online retrieval).

```mermaid
flowchart LR
    T[(transactions)] --> CTS[customer_txn_stats<br/>daily]
    T --> MR[merchant_risk<br/>daily, label-delayed]
    T --> RT[customer_realtime<br/>streaming push]
    C[(customers)] --> CP[customer_profile<br/>daily]
    CTS --> ODFV[txn_request_features<br/>on-demand]
    CP --> ODFV
    REQ[/request/] --> ODFV
    CTS & MR & RT & CP & ODFV --> FS[[fraud_model_v1]]
```
