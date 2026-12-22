# Databricks: Prerequisites

Check these before you run notebook 01. Requirements come from the Databricks docs (read 2026-12-01). Versions change, so confirm them for your workspace.

## 1. Workspace

| Requirement | Why | How to check |
|---|---|---|
| Unity Catalog-enabled workspace | Feature Engineering in UC, lineage, online store | Catalog Explorer shows catalogs other than `hive_metastore` |
| Metastore privilege model 1.0 | required by Feature Engineering in UC | admin console / ask your admin |
| Serverless compute *or* clusters with the runtimes below | notebooks and jobs | Compute page |
| Model Serving enabled | notebook 08 | *Serving* appears in the sidebar |
| Lakebase available in the region | the Online Feature Store is powered by Lakebase | *Compute → Lakebase* / docs region list |

Without Unity Catalog you'd be on the Workspace Feature Store, which is deprecated. This tutorial does not cover it.

## 2. Runtime per notebook

| Notebook | Minimum |
|---|---|
| 02 feature tables | DBR 13.3 LTS ML (time-series keys); 16.4 LTS ML recommended |
| 03 Feature Views | DBR 17.0 ML or serverless (environment version 6+); `databricks-feature-engineering>=0.18.0` (`FeatureViewSource`; `CustomUDF` + `RequestSource` needs 0.17.0) |
| 04 on-demand functions | DBR 13.3 LTS ML |
| 07 online store | DBR 16.4 LTS ML or serverless; `databricks-feature-engineering>=0.13.0` |
| 08 Feature Serving | DBR 14.2 ML; `databricks-sdk` |

Simplest choice: serverless notebooks + serverless jobs. Each notebook runs `%pip install` as needed.

## 3. Privileges

The tutorial keeps everything (raw data, feature tables, functions, model, predictions) in one schema, `fraud_fs.feature_store`, so that `99_cleanup` can remove it with one `DROP SCHEMA`. In production, store features in shared domain schemas and models in use-case schemas instead, see [docs/08 §6](../docs/08-registry-governance-lineage.md#6-where-to-store-features-domain-not-model).

Ask an admin for the following on the tutorial catalog (or create your own catalog):

```sql
-- as an admin
CREATE CATALOG IF NOT EXISTS fraud_fs;
GRANT USE CATALOG, CREATE SCHEMA ON CATALOG fraud_fs TO `you@company.com`;
-- after the schema exists, the creator owns it; for others:
GRANT USE SCHEMA, CREATE TABLE, CREATE FUNCTION, CREATE MODEL, CREATE VOLUME, SELECT, EXECUTE
  ON SCHEMA fraud_fs.feature_store TO `you@company.com`;
GRANT CREATE FEATURE ON SCHEMA fraud_fs.feature_store TO `you@company.com`;   -- Feature Views (notebook 03)
```

Online store and serving endpoints need workspace permission to create Lakebase projects and serving endpoints.

## 4. Local tooling (optional, for the bundle)

```bash
# Databricks CLI (v0.2xx+), then authenticate
databricks auth login --host https://<your-workspace>
databricks bundle validate -t dev      # from databricks/bundle
```

## 5. Getting the notebooks into the workspace

Pick one:
1. Git folder (recommended): *Workspace → Create → Git folder* → this repository. Notebooks and `fraud_data.py` stay side by side, so `from fraud_data import generate` works.
2. Bundle: `databricks bundle deploy -t dev` syncs `databricks/notebooks` and creates the jobs.
3. Import: *Workspace → Import* each `.py` file. They are in Databricks *source* format, so they open as notebooks. Import `fraud_data.py` as a file into the same folder.

## 6. Cost and cleanup

| Resource | Bills while | Notes |
|---|---|---|
| Online store (Lakebase) | it exists | no scale-to-zero; `CU_2` is enough for this tutorial |
| Serving endpoints | running | `scale_to_zero_enabled=True` set in notebook 08 |
| CONTINUOUS publish / streaming job | running | stop the continuous job when done |
| Data profiling monitor | on refresh | small |

Run `notebooks/99_cleanup.py` when you finish. It deletes endpoints, online tables, the online store, monitors and the schema.
