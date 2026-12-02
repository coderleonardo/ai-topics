"""Phase 5/7/10 orchestration with Prefect: the daily feature pipeline.

  build_features  ->  feast apply  ->  materialize_incremental  ->  monitoring
     (offline)        (registry)          (offline -> online)         (freshness + drift)

Usage:
  python orchestration/flows.py               # run once (ephemeral Prefect API, no server needed)
  python orchestration/flows.py --serve       # register a deployment with a daily cron (00:15 UTC)
  PREFECT_API_URL=http://localhost:4200/api python orchestration/flows.py --serve   # use the compose server
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from prefect import flow, get_run_logger, task

LOCAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOCAL_DIR))
REPO = LOCAL_DIR / "feature_repo"


@task(retries=2, retry_delay_seconds=30)
def build_features_task() -> dict[str, int]:
    from pipelines.build_features import build_features

    counts = build_features(LOCAL_DIR / "data" / "raw", LOCAL_DIR / "data" / "features")
    get_run_logger().info(f"offline feature tables written: {counts}")
    return counts


@task
def feast_apply_task() -> None:
    """Programmatic equivalent of `feast apply` for the objects in feature_repo/."""
    sys.path.insert(0, str(REPO))
    from feast import FeatureStore

    import data_sources, entities, feature_services, features, on_demand  # noqa: E401

    store = FeatureStore(repo_path=str(REPO))
    store.apply(
        [
            entities.customer,
            entities.merchant,
            data_sources.customer_realtime_push_source,
            features.customer_profile_fv,
            features.customer_txn_stats_fv,
            features.merchant_risk_fv,
            features.customer_realtime_fv,
            on_demand.txn_request_features,
            feature_services.fraud_model_v1,
        ]
    )


@task(retries=2, retry_delay_seconds=30)
def materialize_task() -> None:
    from feast import FeatureStore

    end = datetime.now(timezone.utc)
    FeatureStore(repo_path=str(REPO)).materialize_incremental(end_date=end)
    get_run_logger().info(f"materialized up to {end.isoformat()}")


@task
def monitoring_task() -> int:
    proc = subprocess.run([sys.executable, str(LOCAL_DIR / "monitoring" / "drift_report.py")], cwd=LOCAL_DIR)
    if proc.returncode != 0:
        get_run_logger().warning("monitoring raised an alert (stale feature views)")
    return proc.returncode


@flow(name="daily-feature-pipeline", log_prints=True)
def daily_feature_pipeline(run_monitoring: bool = True) -> None:
    build_features_task()
    feast_apply_task()
    materialize_task()
    if run_monitoring:
        monitoring_task()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="serve a deployment with a daily cron schedule")
    args = ap.parse_args()
    if args.serve:
        daily_feature_pipeline.serve(name="daily", cron="15 0 * * *")
    else:
        daily_feature_pipeline()
