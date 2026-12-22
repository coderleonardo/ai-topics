# References

The two main sources are the *What is a Feature Store?* article and the Databricks Feature Store documentation (see Acknowledgments in the [README](README.md)).

## Concepts
- *What is a Feature Store?*, Mike Del Balso and Willem Pienaar (originally Tecton; Databricks blog, updated 2025-05-15): https://www.databricks.com/blog/what-is-a-feature-store. A local copy, `what-is-a-feature-store.html`, is git-ignored. Source of the five-component model used in `docs/`.
- *Data Lake vs. Cloud Data Warehouse: A Practical Guide for Data Scientists*, Databricks Staff (Databricks blog): https://www.databricks.com/blog/data-lake-vs-cloud-data-warehouse. Data lake (schema-on-read), cloud data warehouse (schema-on-write) and lakehouse; cited in `docs/01`.
- *OLTP vs. OLAP: Escolhendo entre bancos de dados transacionais e analíticos*, Equipe da Databricks (Databricks blog, Portuguese): https://www.databricks.com/br/blog/oltp-vs-olap-choosing-between-transactional-and-analytical-databases. Transactional (OLTP) vs. analytical (OLAP) databases; cited in `docs/01`.

## Other feature stores (read 2026-12-02)
- Feast, point-in-time joins: https://docs.feast.dev/getting-started/concepts/point-in-time-joins. TTL relative to each entity dataframe timestamp; cited in `docs/05`.
- Amazon SageMaker Feature Store, time to live: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-time-to-live.html. TTL as online storage expiry (`ExpiresAt = EventTime + TtlDuration`); cited in `docs/03`.

## Databricks (read 2026-12-01; Feature Views pages re-read 2026-12-22)
- Databricks Feature Store (overview): https://docs.databricks.com/aws/en/machine-learning/feature-store/
- Feature Views (declarative features): https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-views
- Feature Views API reference: https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-views-api-reference
- Train with Feature Views: https://docs.databricks.com/aws/en/machine-learning/feature-store/train-with-declarative-features
- Serve Feature Views: https://docs.databricks.com/aws/en/machine-learning/feature-store/serve-declarative-features
- Materialize Feature Views (`materialize_features`, `StreamingMode`): https://docs.databricks.com/aws/en/machine-learning/feature-store/materialized-features
- Feature tables in Unity Catalog: https://docs.databricks.com/aws/en/machine-learning/feature-store/uc/feature-tables-uc
- Train models with feature tables: https://docs.databricks.com/aws/en/machine-learning/feature-store/train-models-with-feature-store
- Point-in-time / time-series feature tables: https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series
- On-demand features: https://docs.databricks.com/aws/en/machine-learning/feature-store/on-demand-features
- Online Feature Store (Lakebase): https://docs.databricks.com/aws/en/machine-learning/feature-store/online-feature-store
- Feature Serving endpoints: https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-function-serving
- Online workflows (automatic feature lookup): https://docs.databricks.com/aws/en/machine-learning/feature-store/online-workflows
- Lineage: https://docs.databricks.com/aws/en/machine-learning/feature-store/lineage
- Python API reference: https://api-docs.databricks.com/python/feature-engineering/latest/index.html

## Local stack
- Feast: https://docs.feast.dev/ (tested with 0.68.0)
- DuckDB: https://duckdb.org/docs/
- MLflow: https://mlflow.org/docs/latest/ (tested with 3.18.0)
- Prefect: https://docs.prefect.io/ (tested with 3.9.5)
- Evidently: https://docs.evidentlyai.com/ (tested with 0.7.23)
- FastAPI: https://fastapi.tiangolo.com/
