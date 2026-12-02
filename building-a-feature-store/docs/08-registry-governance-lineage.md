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

## 6. How to access the registry

The registry can be read in three ways: a UI to browse, a CLI or SQL to list and describe, and the Python SDK to use it from code. The table maps the common questions to both implementations. The sections after it give the details.

| Question | Local (Feast) | Databricks (Unity Catalog) |
|---|---|---|
| Browse everything | `make ui`, http://localhost:8888 | Features page in the sidebar, then Catalog Explorer |
| List feature views / tables | `feast feature-views list` | `SHOW TABLES IN <catalog>.<schema>` or `fe.list_features(...)` |
| Describe one | `feast feature-views describe customer_txn_stats` | `DESCRIBE TABLE EXTENDED ...` or `fe.get_table(name=...)` |
| What a model consumes | `feast feature-services describe fraud_model_v1` | model page in Catalog Explorer, Lineage tab |
| Filter by tag | `store.list_feature_views(tags={"tier": "gold"})` | tag filter in the Features page |
| Lineage | lineage graph in the Feast UI | Lineage tab, `system.access.table_lineage` |
| Who can read it | not enforced locally | `SHOW GRANTS ON TABLE ...` |

### 6.1 Local: the Feast registry

`feast apply` writes every definition from `local/feature_repo/*.py` to `local/data/registry.db`. This is Feast's file registry: a single protobuf file, not a database. Never edit it by hand. Change the Python definitions and run `make apply` again. A file registry is enough for one developer. A team would switch to the SQL registry (`registry_type: sql`, backed by Postgres) so that several writers and the API share one registry.

Web UI (needs no other service, only the registry file):

```bash
cd local
make ui        # http://localhost:8888
```

The UI lists the project's data sources, entities, feature views, on-demand feature views and feature services. Each object page shows its schema, tags and owner, and the lineage graph goes from the data sources to the feature service.

CLI (run from `local/`):

```bash
.venv/bin/feast -c feature_repo entities list
.venv/bin/feast -c feature_repo data-sources list
.venv/bin/feast -c feature_repo feature-views list          # includes the on-demand view
.venv/bin/feast -c feature_repo feature-views describe customer_txn_stats
.venv/bin/feast -c feature_repo feature-services describe fraud_model_v1
.venv/bin/feast -c feature_repo registry-dump               # whole registry as JSON
```

Python SDK (from `local/`, for notebooks, CI checks or catalog reports):

```python
from feast import FeatureStore

store = FeatureStore(repo_path="feature_repo")

for fv in store.list_feature_views():
    print(fv.name, fv.ttl, fv.owner, fv.tags, [f.name for f in fv.features])

gold = store.list_feature_views(tags={"tier": "gold"})       # discovery by tag
svc = store.get_feature_service("fraud_model_v1")            # what the model consumes
print([(p.name, [f.name for f in p.features]) for p in svc.feature_view_projections])

fv = store.get_feature_view("customer_txn_stats")
print(fv.description, fv.materialization_intervals[-1])     # last materialization window
```

The governance tests in `local/tests/test_feature_definitions.py` use this same API to check that every feature view has an owner, a description and the required tags.

### 6.2 Databricks: Unity Catalog as the registry

On Databricks there is no separate registry. Feature tables, Feature Views, UC functions and models are Unity Catalog objects, so they are browsed, searched and secured like any other UC object.

Features UI:

1. Click Features in the workspace sidebar and pick the catalog (`fraud_fs` in the tutorial).
2. The page lists every feature table in the catalog: owner, online stores the table is published to, last write, tags and comments.
3. Search by part of a table name, feature name, comment or tag (case-insensitive), or use the tag selector to filter.
4. Click a table to open it in Catalog Explorer, which shows the columns, the primary key and timeseries constraints, tags, comments, permissions and the Lineage tab (See lineage graph).

Only Delta tables with a primary key show up as feature tables. Views do not appear. Feature Views (Path B, notebook 03) are explored from their own page, see [Explore Feature Views](https://docs.databricks.com/aws/en/machine-learning/feature-store/explore-feature-views).

Python (`databricks-feature-engineering`):

```python
from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient()

# Feature tables (Path A)
ft = fe.get_table(name="fraud_fs.feature_store.customer_txn_stats")
print(ft.features)
df = fe.read_table(name="fraud_fs.feature_store.customer_txn_stats")
fe.set_feature_table_tag(name="fraud_fs.feature_store.customer_txn_stats", key="tier", value="gold")

# Feature Views (Path B)
for f in fe.list_features(catalog_name="fraud_fs", schema_name="feature_store"):
    print(f)
f = fe.get_feature(full_name="fraud_fs.feature_store.fv_txn_count_24h")
fe.list_materialized_features(feature_name="fraud_fs.feature_store.fv_txn_count_24h")

# Online stores
fe.list_online_stores()
```

SQL (notebook or SQL editor):

```sql
SHOW TABLES IN fraud_fs.feature_store;
DESCRIBE TABLE EXTENDED fraud_fs.feature_store.customer_txn_stats;  -- columns, constraints, tags, owner
SHOW FUNCTIONS IN fraud_fs.feature_store;                           -- on-demand UDFs
SHOW GRANTS ON TABLE fraud_fs.feature_store.customer_txn_stats;

-- Feature tables = tables with a primary key (standard UC information_schema)
SELECT table_name, constraint_name
FROM fraud_fs.information_schema.table_constraints
WHERE table_schema = 'feature_store' AND constraint_type = 'PRIMARY KEY';

-- Discovery by tag
SELECT table_name, tag_name, tag_value
FROM fraud_fs.information_schema.table_tags
WHERE schema_name = 'feature_store';
```

Lineage: open the model, a feature table or a function in Catalog Explorer, then Lineage and See lineage graph. `fe.log_model` records which feature tables and functions the model uses. `system.access.table_lineage` gives the same information as a table (query in notebook 10).

Permissions needed to read the registry: `USE CATALOG` and `USE SCHEMA` always. `SELECT` reads a feature table's data. For Feature Views, `READ FEATURE` allows `get_feature`, `create_training_set` and `list_materialized_features`, but does not grant access to the data, which still needs `SELECT`. `MANAGE` is needed to delete or materialize a feature.

Verification status: the local commands were run against the tutorial's registry. The Databricks steps follow the docs read on 2026-12-02 and were not run in a workspace. The `information_schema` queries are standard Unity Catalog views, not taken from the feature store docs. The `FeatureTable` attributes other than `features` were not confirmed, so check the [Python API reference](https://api-docs.databricks.com/python/feature-engineering/latest/index.html) before relying on them.

## Checklist

- [ ] Definitions live in Git and are applied by CI/CD.
- [ ] Every feature view has owner, description, tags.
- [ ] Breaking changes create new names; deprecation process documented.
- [ ] Lineage from source to model to endpoint is visible.
- [ ] Access control and PII tagging in place.

Next: [09. Monitoring](09-monitoring.md)
