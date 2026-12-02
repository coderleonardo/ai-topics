"""Live streaming simulator: watch the real-time path of the fraud use case in the terminal.

It reproduces the production topology in one process:

    producer thread -> queue ("transactions topic") -> stream processor -> Feast push (Redis)
                                                                         -> POST /predict -> decision

For every event the screen shows the incoming transaction, the five sub-steps of the
pipeline with their timings, and the result. The scenario has three phases: normal
traffic (warm-up), a card-testing attack on one customer, and normal traffic again
(cool-down).

Prerequisites: Redis up, batch features materialized, API running
(make up materialize-full serve-docker).

Usage:
  python streaming/simulate.py                              # live dashboard
  python streaming/simulate.py --plain --events 25          # one line per sub-step (CI, notebooks)
  python streaming/simulate.py --rate 1 --attack-customer 7
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

LOCAL_DIR = Path(__file__).resolve().parents[1]
if str(LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIR))

from streaming.push_events import PUSH_SOURCE, SlidingWindowCounter, realtime_row  # noqa: E402

PHASES = ("warm-up", "attack", "cool-down")
DECISION_STYLE = {"approve": "green", "review": "yellow", "block": "bold red", "error": "magenta"}
STEP_NAMES = (
    "1 consume",
    "2 window",
    "3 push",
    "4 features",
    "5 model",
)
SHOWN_FEATURES = ("txn_count_10m", "amount_vs_avg_30d_ratio", "is_foreign_txn", "merchant_fraud_rate_30d")


# ---------------------------------------------------------------- data model


@dataclass
class Event:
    seq: int
    transaction_id: str
    customer_id: int
    merchant_id: int
    amount: float
    txn_country: str
    home_country: str
    phase: str
    produced_at: datetime | None = None


@dataclass
class Step:
    name: str
    detail: str
    ms: float | None
    ok: bool = True


@dataclass
class Trace:
    event: Event
    steps: list[Step] = field(default_factory=list)
    window_before: tuple[int, float] = (0, 0.0)
    window_after: tuple[int, float] = (0, 0.0)
    probability: float | None = None
    decision: str = "error"
    features: dict[str, Any] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------- scenario


def build_scenario(
    customers: pd.DataFrame,
    avg_amount: dict[int, float],
    n_events: int,
    attack_customer: int,
    attack_size: int,
    n_merchants: int,
    rng: np.random.Generator,
) -> list[Event]:
    """Warm-up traffic, then a burst on `attack_customer`, then cool-down traffic.

    Attack transactions follow the fraud pattern planted by scripts/generate_data.py:
    several transactions within minutes, 3-12x the customer's usual amount, from a foreign country.
    """
    homes = customers.set_index("customer_id")["home_country"].to_dict()
    countries = sorted(set(homes.values()))
    others = [c for c in homes if c != attack_customer]
    n_attack = min(attack_size, n_events)
    n_warm = (n_events - n_attack) // 2
    phases = ["warm-up"] * n_warm + ["attack"] * n_attack + ["cool-down"] * (n_events - n_warm - n_attack)
    attack_home = homes[attack_customer]
    attack_country = str(rng.choice([c for c in countries if c != attack_home]))

    events = []
    for seq, phase in enumerate(phases, start=1):
        if phase == "attack":
            cid = attack_customer
            amount = avg_amount.get(cid, 36.0) * rng.uniform(3, 12)
            country = attack_country
        else:
            cid = int(rng.choice(others))
            amount = rng.lognormal(np.log(avg_amount.get(cid, 36.0)), 0.5)
            country = homes[cid] if rng.random() > 0.03 else str(rng.choice(countries))
        events.append(
            Event(
                seq=seq,
                transaction_id=f"sim-{uuid.uuid4().hex[:8]}",
                customer_id=int(cid),
                merchant_id=int(rng.integers(1, n_merchants + 1)),
                amount=float(round(amount, 2)),
                txn_country=country,
                home_country=homes[cid],
                phase=phase,
            )
        )
    return events


# ---------------------------------------------------------------- stream processor


def process_event(
    event: Event,
    state: SlidingWindowCounter,
    push: Callable[[pd.DataFrame], None],
    score: Callable[[dict[str, Any]], dict[str, Any]],
) -> Trace:
    """Run the five sub-steps for one event. The push always happens before scoring."""
    trace = Trace(event=event)
    consumed_at = datetime.now(timezone.utc)
    ts = event.produced_at or consumed_at

    # 1. consume from the topic
    lag_ms = (consumed_at - ts).total_seconds() * 1e3
    trace.steps.append(Step(STEP_NAMES[0], f"read {event.transaction_id} from topic, lag {lag_ms:.0f} ms", lag_ms))

    # 2. update the 10-minute window state of the customer
    t0 = time.perf_counter()
    trace.window_before = state.peek(event.customer_id, ts)
    trace.window_after = state.add(event.customer_id, ts, event.amount)
    (c0, s0), (c1, s1) = trace.window_before, trace.window_after
    trace.steps.append(
        Step(
            STEP_NAMES[1],
            f"customer {event.customer_id}: txn_count_10m {c0} -> {c1}, amount_sum_10m {s0:.2f} -> {s1:.2f}",
            (time.perf_counter() - t0) * 1e3,
        )
    )

    # 3. push the fresh values to the online store
    t0 = time.perf_counter()
    try:
        push(realtime_row(event.customer_id, ts, c1, s1))
        trace.steps.append(Step(STEP_NAMES[2], f"{PUSH_SOURCE} -> online store", (time.perf_counter() - t0) * 1e3))
    except Exception as exc:
        trace.steps.append(Step(STEP_NAMES[2], f"push failed: {exc}", None, ok=False))
        return trace

    # 4-5. score: online lookup + on-demand features, then the model
    payload = {
        "transaction_id": event.transaction_id,
        "customer_id": event.customer_id,
        "merchant_id": event.merchant_id,
        "amount": event.amount,
        "txn_country": event.txn_country,
    }
    t0 = time.perf_counter()
    try:
        body = score(payload)
    except Exception as exc:
        trace.steps.append(Step(STEP_NAMES[3], f"/predict failed: {exc}", None, ok=False))
        return trace
    http_ms = (time.perf_counter() - t0) * 1e3
    trace.features = body.get("features", {})
    trace.latency_ms = {**body.get("latency_ms", {}), "push": trace.steps[2].ms, "request": http_ms}
    trace.probability = float(body["fraud_probability"])
    trace.decision = body["decision"]
    shown = ", ".join(f"{k}={_fmt(trace.features.get(k))}" for k in SHOWN_FEATURES)
    trace.steps.append(Step(STEP_NAMES[3], f"online lookup + on-demand: {shown}", trace.latency_ms.get("features")))
    trace.steps.append(
        Step(STEP_NAMES[4], f"p={trace.probability:.3f} -> {trace.decision}", trace.latency_ms.get("model"))
    )
    return trace


def _fmt(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, float):
        return f"{v:.0f}" if v.is_integer() else f"{v:.2f}"
    return str(v)


# ---------------------------------------------------------------- rendering


class Dashboard:
    """Shared state between the producer thread and the consumer loop, rendered by rich."""

    def __init__(self, total: int, attack_customer: int, api: str):
        self.total, self.attack_customer, self.api = total, attack_customer, api
        self.start = time.monotonic()
        self.lock = threading.Lock()
        self.incoming: deque[Event] = deque(maxlen=10)
        self.results: deque[Trace] = deque(maxlen=10)
        self.processed: set[int] = set()
        self.last: Trace | None = None
        self.decisions: Counter[str] = Counter()
        self.by_phase: Counter[tuple[str, str]] = Counter()
        self.lat: dict[str, list[float]] = {"push": [], "features": [], "model": [], "request": []}
        self.windows: dict[int, tuple[int, float, str]] = {}
        self.backlog = 0
        self.produced = 0

    def on_produced(self, event: Event, backlog: int) -> None:
        with self.lock:
            self.incoming.append(event)
            self.produced += 1
            self.backlog = backlog

    def on_processed(self, trace: Trace, backlog: int) -> None:
        with self.lock:
            self.processed.add(trace.event.seq)
            self.results.append(trace)
            self.last = trace
            self.decisions[trace.decision] += 1
            self.by_phase[(trace.event.phase, trace.decision)] += 1
            for k in self.lat:
                if trace.latency_ms.get(k) is not None:
                    self.lat[k].append(trace.latency_ms[k])
            self.windows[trace.event.customer_id] = (*trace.window_after, trace.decision)
            self.backlog = backlog

    # ---- panels
    def _header(self) -> Panel:
        phase = self.last.event.phase if self.last else "starting"  # phase of the event being processed
        label = f"ATTACK on customer {self.attack_customer}" if phase == "attack" else phase
        elapsed = time.monotonic() - self.start
        done = len(self.processed)
        rate = done / elapsed if elapsed > 0 else 0.0
        t = Text.assemble(
            ("Fraud detection: real-time path   ", "bold"),
            ("phase ", "dim"),
            (f"{label:<26}", "bold red" if phase == "attack" else "bold cyan"),
            ("events ", "dim"),
            (f"{done}/{self.total}   ", "bold"),
            ("topic backlog ", "dim"),
            (f"{self.backlog}   ", "bold"),
            ("throughput ", "dim"),
            (f"{rate:.1f} ev/s   ", "bold"),
            ("elapsed ", "dim"),
            (f"{elapsed:5.1f} s", "bold"),
        )
        return Panel(t, border_style="cyan")

    def _incoming(self) -> Panel:
        tb = Table(expand=True, box=None, header_style="bold")
        for col in ("#", "time", "txn", "customer", "merchant", "amount", "country", "status"):
            tb.add_column(col, justify="right" if col in ("#", "amount", "customer", "merchant") else "left")
        for e in self.incoming:
            foreign = e.txn_country != e.home_country
            status = Text("processed", "dim") if e.seq in self.processed else Text("in topic", "yellow")
            tb.add_row(
                str(e.seq),
                e.produced_at.strftime("%H:%M:%S.%f")[:-3] if e.produced_at else "",
                e.transaction_id,
                Text(str(e.customer_id), "bold red" if e.phase == "attack" else ""),
                str(e.merchant_id),
                f"{e.amount:,.2f}",
                Text(e.txn_country + (" (foreign)" if foreign else ""), "red" if foreign else ""),
                status,
            )
        return Panel(tb, title="1. Incoming transactions (topic)", border_style="blue")

    def _trace(self) -> Panel:
        tb = Table(expand=True, box=None, header_style="bold")
        tb.add_column("step", no_wrap=True)
        tb.add_column("detail", ratio=1)
        tb.add_column("ms", justify="right", no_wrap=True)
        title = "2. Pipeline sub-steps"
        if self.last:
            title += f" for event #{self.last.event.seq}"
            for s in self.last.steps:
                mark = Text("ok  ", "green") if s.ok else Text("fail", "bold red")
                tb.add_row(Text.assemble(mark, s.name), s.detail, "" if s.ms is None else f"{s.ms:.1f}")
            if self.last.probability is not None:
                tb.add_row(
                    Text("=> decision", "bold"),
                    Text(self.last.decision.upper(), DECISION_STYLE[self.last.decision]),
                    f"{self.last.latency_ms.get('request', 0):.1f}",
                )
        return Panel(tb, title=title, border_style="magenta")

    def _results(self) -> Panel:
        tb = Table(expand=True, box=None, header_style="bold")
        for col in ("#", "customer", "phase", "txn_count_10m", "amount ratio", "foreign", "p(fraud)", "decision"):
            tb.add_column(col, justify="left" if col in ("phase", "decision") else "right")
        for tr in self.results:
            f = tr.features
            tb.add_row(
                str(tr.event.seq),
                str(tr.event.customer_id),
                tr.event.phase,
                _fmt(f.get("txn_count_10m")),
                _fmt(f.get("amount_vs_avg_30d_ratio")),
                _fmt(f.get("is_foreign_txn")),
                "" if tr.probability is None else f"{tr.probability:.3f}",
                Text(tr.decision, DECISION_STYLE[tr.decision]),
            )
        return Panel(tb, title="3. Results", border_style="green")

    def _stats(self) -> Panel:
        dec = Table(box=None, show_header=False)
        for d in ("approve", "review", "block", "error"):
            if d != "error" or self.decisions[d]:
                dec.add_row(Text(d, DECISION_STYLE[d]), str(self.decisions[d]))
        lat = Table(box=None, header_style="bold")
        lat.add_column("latency (ms)")
        lat.add_column("p50", justify="right")
        lat.add_column("p95", justify="right")
        for k, vals in self.lat.items():
            if vals:
                p50, p95 = np.percentile(vals, [50, 95])
                lat.add_row(k, f"{p50:.1f}", f"{p95:.1f}")
        win = Table(box=None, header_style="bold")
        win.add_column("customer", justify="right")
        win.add_column("count_10m", justify="right")
        win.add_column("sum_10m", justify="right")
        win.add_column("last")
        top = sorted(self.windows.items(), key=lambda kv: (-kv[1][0], kv[0]))[:4]
        for cid, (c, s, d) in top:
            win.add_row(str(cid), str(c), f"{s:,.0f}", Text(d, DECISION_STYLE[d]))
        return Panel(
            Group(Text("Decisions", "bold"), dec, Text(""), lat, Text(""), Text("Window state (top)", "bold"), win),
            title="Summary",
            border_style="white",
        )

    def __rich__(self) -> Layout:
        with self.lock:
            root = Layout()
            root.split_column(
                Layout(self._header(), size=3),
                Layout(name="body"),
                Layout(Text(f"API {self.api}   Ctrl+C to stop", "dim"), size=1),
            )
            root["body"].split_row(Layout(name="left", ratio=3), Layout(self._stats(), ratio=1, minimum_size=34))
            root["left"].split_column(
                Layout(self._incoming(), ratio=4),
                Layout(self._trace(), size=9),
                Layout(self._results(), ratio=4),
            )
            return root


def print_plain(console: Console, trace: Trace) -> None:
    """One line per sub-step: for non-interactive terminals, CI logs and notebooks."""
    e = trace.event
    console.print(
        f"[{e.seq:>3}] {e.phase:<9} IN  {e.transaction_id} customer={e.customer_id} merchant={e.merchant_id} "
        f"amount={e.amount:,.2f} country={e.txn_country}",
        highlight=False,
    )
    for s in trace.steps:
        ms = "" if s.ms is None else f"{s.ms:7.1f} ms"
        console.print(f"      {'ok  ' if s.ok else 'FAIL'} {s.name:<11} {ms:>10}  {s.detail}", highlight=False)
    if trace.probability is not None:
        style = DECISION_STYLE[trace.decision]
        console.print(f"      => [{style}]{trace.decision.upper()}[/] p={trace.probability:.3f}")


# ---------------------------------------------------------------- wiring


def active_customers(txns: pd.DataFrame, days: int = 30, min_txns: int = 10) -> list[int]:
    """Customers with enough recent history for the 30-day features to be meaningful."""
    recent = txns[txns.event_timestamp >= txns.event_timestamp.max() - pd.Timedelta(days=days)]
    counts = recent.groupby("customer_id").size()
    return sorted(int(c) for c in counts[counts >= min_txns].index)


def preflight(api: str, store, probe_customers: list[int], console: Console) -> bool:
    import httpx

    ok = True
    try:
        h = httpx.get(f"{api}/health", timeout=3).json()
        console.print(f"[green]ok[/]   API {api} serving {h.get('model_uri')}")
    except Exception as exc:
        console.print(f"[red]fail[/] API {api} not reachable ({exc.__class__.__name__}). Run: make serve-docker")
        ok = False
    try:
        data = store.get_online_features(
            features=["customer_txn_stats:amount_avg_30d"],
            entity_rows=[{"customer_id": c} for c in probe_customers],
        ).to_dict(include_event_timestamps=True)
        found = [
            ts for v, ts in zip(data["amount_avg_30d"], data.get("amount_avg_30d__ts", [])) if v is not None and ts
        ]
        age_h = (time.time() - max(found)) / 3600 if found else None
        if age_h is None or age_h > 48:
            console.print("[red]fail[/] batch features missing or older than their 2-day TTL. Run: make materialize-full")
            ok = False
        else:
            console.print(f"[green]ok[/]   online store reachable, batch snapshot {age_h:.0f} h old")
    except Exception as exc:
        console.print(f"[red]fail[/] online store (Redis) not reachable ({exc.__class__.__name__}). Run: make up")
        ok = False
    return ok


def producer(events: list[Event], topic: queue.Queue, dash: Dashboard, rate: float, attack_speedup: float) -> None:
    for e in events:
        e.produced_at = datetime.now(timezone.utc)
        topic.put(e)
        dash.on_produced(e, topic.qsize())
        time.sleep(1.0 / (rate * (attack_speedup if e.phase == "attack" else 1.0)))
    topic.put(None)  # end of stream


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--events", type=int, default=40)
    ap.add_argument("--rate", type=float, default=2.0, help="events per second (normal traffic)")
    ap.add_argument("--attack-customer", type=int, default=None, help="default: a random active customer")
    ap.add_argument("--attack-size", type=int, default=6, help="transactions in the burst")
    ap.add_argument("--attack-speedup", type=float, default=2.0, help="burst rate = rate x speedup")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--plain", action="store_true", help="print one line per sub-step instead of the live screen")
    args = ap.parse_args()

    import httpx
    from feast import FeatureStore
    from feast.data_source import PushMode

    console = Console()
    raw = LOCAL_DIR / "data" / "raw"
    customers = pd.read_parquet(raw / "customers.parquet")
    txns = pd.read_parquet(
        raw / "transactions.parquet", columns=["customer_id", "amount", "is_fraud", "event_timestamp"]
    )
    avg_amount = txns[txns.is_fraud == 0].groupby("customer_id")["amount"].mean().to_dict()
    n_merchants = len(pd.read_parquet(raw / "merchants.parquet", columns=["merchant_id"]))
    rng = np.random.default_rng(args.seed)
    active = active_customers(txns)
    attack_customer = args.attack_customer if args.attack_customer is not None else int(rng.choice(active))

    store = FeatureStore(repo_path=str(LOCAL_DIR / "feature_repo"))
    console.print("[bold]Pre-flight checks[/]")
    if not preflight(args.api, store, active[:20], console):
        sys.exit(1)
    console.print(f"Scenario: {args.events} events, card-testing burst of {args.attack_size} on customer {attack_customer}")
    events = build_scenario(customers, avg_amount, args.events, attack_customer, args.attack_size, n_merchants, rng)

    client = httpx.Client(base_url=args.api, timeout=5)

    def push(row: pd.DataFrame) -> None:
        store.push(PUSH_SOURCE, row, to=PushMode.ONLINE)

    def score(payload: dict[str, Any]) -> dict[str, Any]:
        r = client.post("/predict", json=payload)
        r.raise_for_status()
        return r.json()

    topic: queue.Queue = queue.Queue()
    dash = Dashboard(len(events), attack_customer, args.api)
    state = SlidingWindowCounter()
    threading.Thread(
        target=producer, args=(events, topic, dash, args.rate, args.attack_speedup), daemon=True
    ).start()

    def consume(on_trace: Callable[[Trace], None]) -> None:
        while (event := topic.get()) is not None:
            trace = process_event(event, state, push, score)
            dash.on_processed(trace, topic.qsize())
            on_trace(trace)

    try:
        if args.plain:
            consume(lambda tr: print_plain(console, tr))
        else:
            with Live(dash, console=console, refresh_per_second=8, screen=False, vertical_overflow="visible"):
                consume(lambda tr: None)
                time.sleep(0.5)  # let the last frame render
    except KeyboardInterrupt:
        console.print("[yellow]stopped[/]")

    console.print(f"\n[bold]Done:[/] {sum(dash.decisions.values())} events")
    for phase in PHASES:
        counts = {d: dash.by_phase[(phase, d)] for d in DECISION_STYLE if dash.by_phase[(phase, d)]}
        if counts:
            console.print(f"  {phase:<9} " + "  ".join(f"{d}={n}" for d, n in counts.items()), highlight=False)
    if dash.decisions["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
