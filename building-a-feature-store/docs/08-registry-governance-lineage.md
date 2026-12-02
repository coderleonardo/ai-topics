# 08. Registry, Governance and Lineage

The feature registry is the central catalog of every feature definition and its metadata. It is the source of truth both for the system (what to compute, store and serve) and for people (what exists, who owns it, can I reuse it?).

## 1. What the registry stores

```mermaid
mindmap
  root((Feature registry))
    Definitions
      Entities and join keys
      Data sources
      Feature views and schemas
      On-demand transformations
      Feature services
    Operational state
      Last materialization time
      Online/offline enabled
      Schedules
    Metadata
      Owner / team
      Description
      Tags: domain, PII, tier
      Version
    Lineage
      Source tables
      Consuming models
      Serving endpoints
    Access control
      Who can read/write
      PII restrictions
```

## 2. Definitions as code

Feature definitions live in Git as code (Python/YAML). They are reviewed in pull requests and applied to the registry by CI/CD, the same way infrastructure-as-code works.

```mermaid
flowchart LR
    DEV[Data scientist edits<br/>features.py] --> PR[Pull request]
    PR --> CI{CI: lint, unit tests,<br/>PIT test, feast plan}
    CI -->|ok| REVIEW[Peer review<br/>naming, owner, PII]
    REVIEW --> MERGE[Merge to main]
    MERGE --> CD[CD: feast apply /<br/>databricks bundle deploy]
    CD --> REG[(Registry)]
    CD --> BACKFILL[Trigger backfill +<br/>materialization]
```

## 3. Versioning strategy

- Additive changes (new feature in a view): safe, apply directly.
- Breaking changes (semantics change, e.g. a 30d window becomes 28d): create a new feature or view name (`amount_avg_28d` or `customer_txn_stats_v2`). Never change the meaning of an existing name that models depend on.
- Feature services are versioned per model version (`fraud_model_v1` → `fraud_model_v2`).
- Deprecation: mark with a tag, wait until lineage shows no consumers, then delete.

## 4. Lineage

```mermaid
graph LR
    RAW1[(raw.transactions)] --> FV1[customer_txn_stats]
    RAW1 --> FV2[merchant_risk]
    RAW1 --> FV4[customer_realtime]
    RAW2[(raw.customers)] --> FV3[customer_profile]
    FV1 --> ODFV[txn_request_features]
    FV3 --> ODFV
    REQ[/request: amount, txn_country/] --> ODFV
    FV1 --> FSV[fraud_model_v1]
    FV2 --> FSV
    FV3 --> FSV
    FV4 --> FSV
    ODFV --> FSV
    FSV --> M1[[fraud_model v3]]
    M1 --> EP((fraud-endpoint))
```

Lineage answers:
- *"If `raw.transactions` breaks, which models are affected?"* (impact analysis)
- *"Which data produced this prediction?"* (auditability, regulation)
- *"Can I delete this feature?"* (deprecation safety)

## 5. Governance

| Area | Practice |
|---|---|
| Ownership | Every feature view has an `owner` (team), and on-call follows ownership |
| Documentation | `description` is mandatory: business meaning, window, edge semantics |
| PII | Tag PII features, restrict access, and avoid raw PII as features (hash/bucket instead) |
| Access control | Read vs. write permissions per domain (UC grants, IAM) |
| Quality tiers | `tier: gold` features are monitored and SLA-backed, `bronze` are experimental |
| Discovery | Searchable UI (Feast UI, Databricks Catalog Explorer) |

## Checklist

- [ ] Definitions live in Git and are applied by CI/CD.
- [ ] Every feature view has owner, description, tags.
- [ ] Breaking changes create new names; deprecation process documented.
- [ ] Lineage from source to model to endpoint is visible.
- [ ] Access control and PII tagging in place.

Next: [09. Monitoring](09-monitoring.md)
