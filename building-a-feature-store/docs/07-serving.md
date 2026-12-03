# 07. The Serving Layer

Feature stores serve feature data to models. A model needs a consistent view of features across training and serving: the definitions used in training must match exactly what online serving delivers. When they don't, you get training-serving skew, which causes serious and hard-to-debug performance problems.

The serving layer hides the logic and processing behind a feature and gives every environment one canonical way to access it.

## 1. Four serving paths

```mermaid
flowchart LR
    subgraph OFFLINE["Offline (SDK, notebook-friendly)"]
        H["① Historical retrieval<br/>entity_df + ts → PIT feature matrix"] --> TRAIN[Training]
        BS["② Batch scoring<br/>latest or as-of features for many keys"] --> PRED[(Predictions table)]
    end
    subgraph ONLINE["Online (API, low latency)"]
        OL["③ Online lookup<br/>keys → latest vector"] --> MODEL[Model service]
        OD["④ On-demand compute<br/>request data + stored features"] --> MODEL
    end
```

| Path | Input | Output | Latency | Used for |
|---|---|---|---|---|
| ① Historical | entity df (keys, timestamps, labels) | one row per input row, PIT-correct | minutes | training, backtests |
| ② Batch | list of keys (+ "as of") | feature matrix | minutes | nightly scoring |
| ③ Online | entity keys | one feature vector | < 10 ms | real-time inference |
| ④ On-demand | keys + request payload | vector incl. computed features | +< 1 ms | real-time inference |

## 2. Real-time inference flow

The steps are the same for any real-time model: receive the request, look up stored features by key, compute on-demand features, apply the training null policy, predict, log. The diagram shows them for the fraud example.

```mermaid
sequenceDiagram
    autonumber
    participant APP as Payment app
    participant API as Fraud model service
    participant FS as Feature server / SDK
    participant ON as Online store
    participant M as Model
    APP->>API: POST /predict {customer_id, merchant_id, amount, txn_country}
    API->>FS: get_online_features(feature_service=fraud_model_v1,<br/>entity_rows=[{customer_id, merchant_id, amount, txn_country}])
    FS->>ON: multi-GET customer_txn_stats:42, customer_profile:42,<br/>merchant_risk:M7, customer_realtime:42
    ON-->>FS: latest values (+ event timestamps)
    FS->>FS: run on-demand UDFs (ratio, is_foreign)
    FS-->>API: feature vector (ordered as in training)
    API->>API: apply the SAME missing-value policy as training
    API->>M: predict_proba(vector)
    M-->>API: 0.93
    API-->>APP: {fraud_probability: 0.93, decision: "review"}
    API--)API: log features + prediction (for monitoring and future training)
```

Latency budget example (p99 50 ms total): network 10 ms · feature lookup 5 ms · on-demand 1 ms · model 10 ms · margin 24 ms.

## 3. Rules that prevent skew

1. Same feature list and order: always retrieve through a feature service tied to the model version.
2. Same transformations: on-demand UDFs run from the same code in both paths.
3. Same missing-value policy: if training filled nulls with 0, serving must too. Package the policy with the model.
4. Same window semantics: whether the current event is included must match.
5. Log what you served: store the served feature vectors. They are the best source for skew detection and for future training sets.

## 4. Model-embedded vs. service-side lookup

| Approach | How | Pros | Cons |
|---|---|---|---|
| Service-side (Feast local example) | Your API calls the feature store, then the model | Full control, any framework | You must keep lookup and model in sync |
| Model-embedded (Databricks `fe.log_model`) | Model artifact packages its feature lookups; the serving platform does the lookup automatically | Caller sends only keys, lineage guaranteed | Platform lock-in |
| Feature serving endpoint | Standalone REST endpoint that returns features for keys | Non-ML consumers, rules engines | Extra hop |

## 5. Fallbacks

What happens when the online store is down or a key is new (cold start)?
- Return defaults (population means) and flag the prediction as degraded.
- Never silently send zeros if the model wasn't trained that way.
- Set timeouts. In real-time decisions a late prediction is often worse than a slightly less accurate one (in fraud, the payment cannot wait).

## Checklist

- [ ] Every model reads features via a versioned feature service/spec.
- [ ] Missing-value policy shared between training and serving.
- [ ] Latency budget defined and measured.
- [ ] Served features + predictions are logged.
- [ ] Fallback behavior defined for missing keys and store outages.

Next: [08. Registry, governance and lineage](08-registry-governance-lineage.md)
