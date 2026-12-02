"""Streaming simulation: a tiny stream processor that keeps 10-minute windows per customer
and PUSHES fresh feature values to Feast, then (optionally) asks the API for a score.

In production this would be Flink / Spark Structured Streaming / Kafka Streams reading
the transactions topic. The contract is the same: after each event, write
(customer_id, event_timestamp, txn_count_10m, amount_sum_10m) to the push source
BEFORE the transaction is scored (docs/12-use-case-fraud.md: "includes current txn").

Usage:
  python streaming/push_events.py --events 30                       # push only
  python streaming/push_events.py --events 30 --score http://localhost:8000
  python streaming/push_events.py --events 10 --attack 42           # burst on customer 42

For a live view of every sub-step, use streaming/simulate.py (make simulate).
"""

from __future__ import annotations

import argparse
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore
from feast.data_source import PushMode

LOCAL_DIR = Path(__file__).resolve().parents[1]
WINDOW = timedelta(minutes=10)


class SlidingWindowCounter:
    """In-memory per-key state: events within the last WINDOW (inclusive)."""

    def __init__(self, window: timedelta = WINDOW):
        self.window = window
        self.events: dict[int, deque] = defaultdict(deque)

    def add(self, key: int, ts: datetime, amount: float) -> tuple[int, float]:
        q = self.events[key]
        q.append((ts, amount))
        while q and q[0][0] < ts - self.window:
            q.popleft()
        return len(q), float(sum(a for _, a in q))

    def peek(self, key: int, now: datetime) -> tuple[int, float]:
        """Current window value for a key without adding an event."""
        q = [(t, a) for t, a in self.events.get(key, ()) if t >= now - self.window]
        return len(q), float(sum(a for _, a in q))


PUSH_SOURCE = "customer_realtime_push"


def realtime_row(customer_id: int, ts: datetime, count: int, total: float) -> pd.DataFrame:
    """One row for the customer_realtime push source (schema of feature_repo/features.py)."""
    return pd.DataFrame(
        {
            "customer_id": [customer_id],
            "event_timestamp": [ts],
            "txn_count_10m": [count],
            "amount_sum_10m": [total],
            "created_timestamp": [ts],
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=30)
    ap.add_argument("--delay", type=float, default=0.2, help="seconds between events")
    ap.add_argument("--attack", type=int, default=None, help="customer_id to simulate a card-testing burst")
    ap.add_argument("--score", default=None, help="API base URL, e.g. http://localhost:8000")
    ap.add_argument("--offline", action="store_true", help="also append pushed rows to the offline store")
    args = ap.parse_args()

    store = FeatureStore(repo_path=str(LOCAL_DIR / "feature_repo"))
    customers = pd.read_parquet(LOCAL_DIR / "data" / "raw" / "customers.parquet")
    rng = np.random.default_rng()
    state = SlidingWindowCounter()
    client = None
    if args.score:
        import httpx

        client = httpx.Client(base_url=args.score, timeout=5)

    for i in range(args.events):
        cust = customers.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        cid = int(args.attack) if args.attack else int(cust.customer_id)
        home = customers.loc[customers.customer_id == cid, "home_country"].iloc[0]
        attack = args.attack is not None
        amount = float(round(rng.uniform(300, 1500) if attack else rng.lognormal(3.6, 0.5), 2))
        country = "US" if attack and home != "US" else ("GB" if attack else home)
        now = datetime.now(timezone.utc)

        count, total = state.add(cid, now, amount)
        row = realtime_row(cid, now, count, total)
        store.push(
            PUSH_SOURCE,
            row,
            to=PushMode.ONLINE_AND_OFFLINE if args.offline else PushMode.ONLINE,
        )
        msg = f"[{i + 1:>3}] customer={cid:<5} amount={amount:>8.2f} country={country} txn_count_10m={count}"

        if client:
            r = client.post(
                "/predict",
                json={
                    "transaction_id": f"live-{uuid.uuid4().hex[:8]}",
                    "customer_id": cid,
                    "merchant_id": int(rng.integers(1, 301)),
                    "amount": amount,
                    "txn_country": country,
                },
            )
            r.raise_for_status()
            body = r.json()
            msg += f"  -> p={body['fraud_probability']:.3f} {body['decision']}"
        print(msg)
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
