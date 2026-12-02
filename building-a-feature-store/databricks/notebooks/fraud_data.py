"""Synthetic credit-card data generator (identical to local/scripts/generate_data.py).

Imported by 01_setup_catalog_and_data.py: `from fraud_data import generate`.

Outputs (Parquet) under data/raw/:
  customers.parquet     customer_id, home_country, credit_limit, signup_timestamp
  merchants.parquet     merchant_id, category, country, is_risky (hidden ground truth, not a feature)
  transactions.parquet  transaction_id, customer_id, merchant_id, amount, txn_country,
                        channel, event_timestamp, is_fraud

Fraud patterns planted (the model should rediscover them through features):
  * bursts: several transactions within a few minutes (card testing)
  * foreign country transactions
  * amounts far above the customer's usual spend
  * concentration at a small set of risky merchants

Usage:
  python scripts/generate_data.py --days 90 --customers 2000 --merchants 300
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COUNTRIES = ["BR", "US", "GB", "DE", "FR", "ES", "PT", "MX", "AR", "CA"]
HOME_WEIGHTS = [0.55, 0.15, 0.05, 0.04, 0.04, 0.04, 0.05, 0.03, 0.03, 0.02]
CATEGORIES = ["grocery", "restaurant", "electronics", "travel", "fashion", "gaming", "fuel", "pharmacy"]
CHANNELS = ["pos", "online", "contactless"]


def generate(
    days: int,
    n_customers: int,
    n_merchants: int,
    seed: int,
    end: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    end = (end or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days)

    # ---------- customers ----------
    customer_ids = np.arange(1, n_customers + 1)
    # 90% existing customers (signed up 30d–3y before start), 10% sign up during the period
    existing = rng.random(n_customers) < 0.9
    signup_offsets = np.where(
        existing,
        -rng.uniform(30, 3 * 365, n_customers),
        rng.uniform(0, days * 0.8, n_customers),
    )
    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "home_country": rng.choice(COUNTRIES, n_customers, p=HOME_WEIGHTS),
            "credit_limit": rng.choice([1000.0, 2500.0, 5000.0, 10000.0, 20000.0], n_customers),
            "signup_timestamp": [start + timedelta(days=float(o)) for o in signup_offsets],
        }
    )
    # per-customer behaviour (hidden)
    daily_rate = rng.gamma(2.0, 0.4, n_customers)  # avg txns/day
    amount_mu = rng.normal(3.6, 0.6, n_customers)  # log-mean amount (~ $36)

    # ---------- merchants ----------
    merchant_ids = np.arange(1, n_merchants + 1)
    merchants = pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "category": rng.choice(CATEGORIES, n_merchants),
            "country": rng.choice(COUNTRIES, n_merchants, p=HOME_WEIGHTS),
            "is_risky": rng.random(n_merchants) < 0.05,
        }
    )
    risky_merchants = merchants.loc[merchants.is_risky, "merchant_id"].to_numpy()

    # ---------- legit transactions ----------
    rows = []
    for i, cid in enumerate(customer_ids):
        c_start = max(start, customers.at[i, "signup_timestamp"])
        active_days = (end - c_start).total_seconds() / 86400
        if active_days <= 0:
            continue
        n = rng.poisson(daily_rate[i] * active_days)
        if n == 0:
            continue
        offsets = np.sort(rng.uniform(0, active_days * 86400, n))
        home = customers.at[i, "home_country"]
        foreign = rng.random(n) < 0.03  # legit travel
        rows.append(
            pd.DataFrame(
                {
                    "customer_id": cid,
                    "merchant_id": rng.choice(merchant_ids, n),
                    "amount": np.round(rng.lognormal(amount_mu[i], 0.5, n), 2),
                    "txn_country": np.where(foreign, rng.choice(COUNTRIES, n), home),
                    "channel": rng.choice(CHANNELS, n, p=[0.5, 0.3, 0.2]),
                    "event_timestamp": [c_start + timedelta(seconds=float(s)) for s in offsets],
                    "is_fraud": 0,
                }
            )
        )
    legit = pd.concat(rows, ignore_index=True)

    # ---------- fraud episodes ----------
    fraud_rows = []
    n_victims = int(n_customers * 0.20)
    victims = rng.choice(np.arange(n_customers), n_victims, replace=False)
    for i in victims:
        cid = customer_ids[i]
        c_start = max(start, customers.at[i, "signup_timestamp"])
        span = (end - c_start).total_seconds()
        if span < 3600:
            continue
        for _ in range(rng.integers(1, 4)):
            t0 = c_start + timedelta(seconds=float(rng.uniform(0, span - 600)))
            burst = rng.random() < 0.6
            k = int(rng.integers(3, 7)) if burst else 1
            secs = np.sort(rng.uniform(0, 480, k)) if burst else np.array([0.0])
            foreign = rng.random() < 0.7
            country = rng.choice([c for c in COUNTRIES if c != customers.at[i, "home_country"]])
            use_risky = rng.random() < 0.6 and len(risky_merchants) > 0
            fraud_rows.append(
                pd.DataFrame(
                    {
                        "customer_id": cid,
                        "merchant_id": rng.choice(risky_merchants if use_risky else merchant_ids, k),
                        "amount": np.round(np.exp(amount_mu[i]) * rng.uniform(3, 12, k), 2),
                        "txn_country": country if foreign else customers.at[i, "home_country"],
                        "channel": rng.choice(["online", "pos"], k, p=[0.85, 0.15]),
                        "event_timestamp": [t0 + timedelta(seconds=float(s)) for s in secs],
                        "is_fraud": 1,
                    }
                )
            )
    txns = pd.concat([legit, *fraud_rows], ignore_index=True)
    txns["event_timestamp"] = pd.to_datetime(txns["event_timestamp"], utc=True).astype("datetime64[us, UTC]")
    txns = txns[txns.event_timestamp < end].sort_values("event_timestamp").reset_index(drop=True)
    txns.insert(0, "transaction_id", [f"t{i:08d}" for i in range(len(txns))])

    customers["signup_timestamp"] = pd.to_datetime(customers["signup_timestamp"], utc=True).astype("datetime64[us, UTC]")
    return customers, merchants, txns


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--customers", type=int, default=2000)
    p.add_argument("--merchants", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    args = p.parse_args()

    customers, merchants, txns = generate(args.days, args.customers, args.merchants, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    customers.to_parquet(args.out / "customers.parquet", index=False)
    merchants.to_parquet(args.out / "merchants.parquet", index=False)
    txns.to_parquet(args.out / "transactions.parquet", index=False)
    print(
        f"customers={len(customers):,} merchants={len(merchants):,} "
        f"transactions={len(txns):,} fraud_rate={txns.is_fraud.mean():.2%} "
        f"range=[{txns.event_timestamp.min()} .. {txns.event_timestamp.max()}] -> {args.out}"
    )


if __name__ == "__main__":
    main()
