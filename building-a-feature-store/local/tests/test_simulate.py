"""Streaming simulator: scenario, sub-step order and rendering, with fakes (no Redis, no API)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from streaming.push_events import SlidingWindowCounter
from streaming.simulate import STEP_NAMES, Dashboard, active_customers, build_scenario, print_plain, process_event

ATTACKER = 7


@pytest.fixture
def customers():
    return pd.DataFrame({"customer_id": range(1, 41), "home_country": ["BR"] * 20 + ["US"] * 20})


@pytest.fixture
def scenario(customers):
    return build_scenario(customers, {ATTACKER: 40.0}, 20, ATTACKER, 6, 300, np.random.default_rng(0))


def fake_score(state):
    """Stands in for /predict: reads the window value the stream processor just pushed."""

    def score(payload):
        count = state.peek(payload["customer_id"], datetime.now(timezone.utc))[0]
        p = 0.99 if count >= 3 else 0.01
        return {
            "fraud_probability": p,
            "decision": "block" if p >= 0.8 else "approve",
            "features": {"txn_count_10m": float(count), "amount_vs_avg_30d_ratio": 1.0, "is_foreign_txn": 0.0},
            "latency_ms": {"features": 5.0, "model": 4.0},
        }

    return score


def run(events):
    state, pushed, calls = SlidingWindowCounter(), [], []

    def push(row):
        pushed.append(row)
        calls.append("push")

    score = fake_score(state)

    def scoring(payload):
        calls.append("score")
        return score(payload)

    traces = []
    for e in events:
        e.produced_at = datetime.now(timezone.utc)
        traces.append(process_event(e, state, push, scoring))
    return traces, pushed, calls


def test_scenario_phases(scenario):
    phases = [e.phase for e in scenario]
    assert phases == ["warm-up"] * 7 + ["attack"] * 6 + ["cool-down"] * 7
    attack = [e for e in scenario if e.phase == "attack"]
    assert {e.customer_id for e in attack} == {ATTACKER}
    assert all(e.txn_country != e.home_country for e in attack), "attack comes from a foreign country"
    assert all(40.0 * 3 <= e.amount <= 40.0 * 12 for e in attack), "3-12x the usual amount, as in the generator"
    assert ATTACKER not in {e.customer_id for e in scenario if e.phase != "attack"}


def test_five_steps_in_order_and_push_before_score(scenario):
    traces, pushed, calls = run(scenario[:3])
    for t in traces:
        assert [s.name for s in t.steps] == list(STEP_NAMES)
        assert all(s.ok for s in t.steps)
    assert calls == ["push", "score"] * 3
    assert list(pushed[0].columns) == [
        "customer_id",
        "event_timestamp",
        "txn_count_10m",
        "amount_sum_10m",
        "created_timestamp",
    ]


def test_attack_raises_counter_and_flips_decision(scenario):
    traces, _, _ = run(scenario)
    attack = [t for t in traces if t.event.phase == "attack"]
    assert [t.window_after[0] for t in attack] == [1, 2, 3, 4, 5, 6]
    assert [t.features["txn_count_10m"] for t in attack] == [1, 2, 3, 4, 5, 6], "API sees the pushed value"
    assert [t.decision for t in attack] == ["approve", "approve", "block", "block", "block", "block"]


def test_failed_push_stops_before_scoring(scenario):
    def broken_push(row):
        raise ConnectionError("redis down")

    def must_not_score(payload):
        raise AssertionError("scored without fresh features")

    e = scenario[0]
    e.produced_at = datetime.now(timezone.utc)
    t = process_event(e, SlidingWindowCounter(), broken_push, must_not_score)
    assert t.decision == "error" and not t.steps[-1].ok and len(t.steps) == 3


def test_rendering(scenario):
    traces, _, _ = run(scenario)
    console = Console(record=True, width=170, height=46)
    print_plain(console, traces[-1])
    assert "5 model" in console.export_text()

    dash = Dashboard(len(scenario), ATTACKER, "http://test")
    for t in traces:
        dash.on_produced(t.event, 0)
        dash.on_processed(t, 0)
    console.print(dash)
    text = console.export_text()
    for panel in ("1. Incoming transactions", "2. Pipeline sub-steps", "3. Results", "Window state"):
        assert panel in text
    assert dash.by_phase[("attack", "block")] == 4


def test_active_customers():
    now = pd.Timestamp("2026-12-01", tz="UTC")
    txns = pd.DataFrame(
        {
            "customer_id": [1] * 12 + [2] * 3 + [3] * 12,
            "event_timestamp": [now] * 15 + [now - timedelta(days=60)] * 12,
        }
    )
    assert active_customers(txns) == [1]
