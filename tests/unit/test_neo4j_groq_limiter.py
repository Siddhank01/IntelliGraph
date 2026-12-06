import threading
import time as real_time

import pytest

from db.neo4j import Neo4jGraph
from services.groq_rate_limiter import GroqAdmissionError


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.reservations = []
        self.next_ticket = 0
        self.queued_event = threading.Event()


class FakeResult(list):
    def single(self):
        return self[0] if self else None


class FakeTransaction:
    def __init__(self, state):
        self.state = state
        self.locked = False

    def run(self, query, parameters=None):
        parameters = parameters or {}
        if "MERGE (l:GroqRateLimiter" in query:
            self.state.lock.acquire()
            self.locked = True
            return FakeResult([{"lock_sequence": 1}])
        if "queue_deadline_ms <= $now" in query:
            now = parameters["now"]
            self.state.reservations = [
                row
                for row in self.state.reservations
                if not (
                    (row["state"] == "queued" and row["queue_deadline_ms"] <= now)
                    or (
                        row["state"] == "in_flight"
                        and row["lease_expires_ms"] <= now
                    )
                    or (
                        row["state"] == "completed"
                        and row["window_expires_ms"] <= now
                    )
                )
            ]
            return FakeResult()
        if "RETURN count(r) AS queued" in query:
            return FakeResult(
                [
                    {
                        "queued": sum(
                            row["state"] == "queued"
                            for row in self.state.reservations
                        )
                    }
                ]
            )
        if "SET l.next_ticket=coalesce(l.next_ticket, 0)+1" in query:
            self.state.next_ticket += 1
            return FakeResult([{"ticket": self.state.next_ticket}])
        if "CREATE (:GroqRequestReservation" in query:
            row = {
                "id": parameters["id"],
                "name": parameters["name"],
                "state": "queued",
                "ticket": parameters["ticket"],
                "tokens": parameters["tokens"],
                "created_ms": parameters["now"],
                "queue_deadline_ms": parameters["deadline"],
            }
            self.state.reservations.append(row)
            self.state.queued_event.set()
            return FakeResult()
        if "RETURN r.state AS state, r.ticket AS ticket" in query:
            row = next(
                (
                    row
                    for row in self.state.reservations
                    if row["id"] == parameters["id"]
                ),
                None,
            )
            return FakeResult(
                [
                    {
                        "state": row["state"],
                        "ticket": row["ticket"],
                        "deadline": row["queue_deadline_ms"],
                        "created_ms": row["created_ms"],
                    }
                ]
                if row
                else []
            )
        if "RETURN r.id AS id ORDER BY r.ticket LIMIT 1" in query:
            queued = sorted(
                (
                    row
                    for row in self.state.reservations
                    if row["state"] == "queued"
                ),
                key=lambda row: row["ticket"],
            )
            return FakeResult([{"id": queued[0]["id"]}] if queued else [])
        if "RETURN count(r) AS active" in query:
            active = [
                row
                for row in self.state.reservations
                if row["state"] == "in_flight"
                and row["lease_expires_ms"] > parameters["now"]
            ]
            return FakeResult(
                [
                    {
                        "active": len(active),
                        "next_lease": min(
                            (row["lease_expires_ms"] for row in active),
                            default=None,
                        ),
                    }
                ]
            )
        if "RETURN r.admitted_ms AS admitted_ms" in query:
            rows = [
                {
                    "admitted_ms": row["admitted_ms"],
                    "token_accounted_ms": row["token_accounted_ms"],
                    "state": row["state"],
                    "tokens": row["accounted_tokens"],
                }
                for row in self.state.reservations
                if row["state"] == "in_flight"
                or (
                    row["state"] == "completed"
                    and (
                        row["admitted_ms"] > parameters["cutoff"]
                        or row["token_accounted_ms"] > parameters["cutoff"]
                    )
                )
            ]
            rows.sort(key=lambda row: row["admitted_ms"])
            return FakeResult(rows)
        if "SET r.state='in_flight'" in query:
            row = next(row for row in self.state.reservations if row["id"] == parameters["id"])
            row.update(
                {
                    "state": "in_flight",
                    "admitted_ms": parameters["now"],
                    "token_accounted_ms": parameters["now"],
                    "reserved_tokens": parameters["tokens"],
                    "accounted_tokens": parameters["tokens"],
                    "lease_expires_ms": parameters["lease"],
                    "window_expires_ms": parameters["window"],
                }
            )
            return FakeResult()
        if "SET r.state='completed'" in query:
            row = next(
                (
                    row
                    for row in self.state.reservations
                    if row["id"] == parameters["id"]
                    and row["state"] == "in_flight"
                ),
                None,
            )
            if row is None:
                return FakeResult()
            if parameters["actual_tokens"] is not None:
                row["accounted_tokens"] = parameters["actual_tokens"]
            row["state"] = "completed"
            row["completed_ms"] = parameters["now"]
            row["token_accounted_ms"] = parameters["now"]
            row["window_expires_ms"] = parameters["window"]
            row["lease_expires_ms"] = parameters["now"]
            return FakeResult([{"id": row["id"], "tokens": row["accounted_tokens"]}])
        if "DETACH DELETE r" in query:
            self.state.reservations = [
                row
                for row in self.state.reservations
                if row["id"] != parameters["id"]
            ]
            return FakeResult()
        raise AssertionError(f"Unexpected Neo4j query: {query}")

    def commit(self):
        self._release()

    def rollback(self):
        self._release()

    def close(self):
        self._release()

    def _release(self):
        if self.locked:
            self.state.lock.release()
            self.locked = False


class FakeSession:
    def __init__(self, state):
        self.state = state

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def begin_transaction(self):
        return FakeTransaction(self.state)

class FakeDriver:
    def __init__(self, state):
        self.state = state

    def session(self, database):
        return FakeSession(self.state)


def _graph(state):
    graph = Neo4jGraph("uri", "user", "password")
    graph.driver = FakeDriver(state)
    return graph


def _configure(monkeypatch, **overrides):
    from core.config import get_settings

    config = get_settings()
    values = {
        "groq_provider_rpm": 24,
        "groq_provider_tpm": 6400,
        "groq_rpm_safety_margin_percent": 0,
        "groq_tpm_safety_margin_percent": 0,
        "groq_rate_window_seconds": 60,
        "groq_max_concurrent_requests": 2,
        "groq_max_queued_requests": 4,
        "groq_queue_wait_timeout_seconds": 1,
        "groq_reservation_lease_seconds": 120,
    }
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setattr(config, name, value)


def test_groq_reservation_reconciles_usage_and_expires(monkeypatch):
    import db.neo4j as neo4j_module

    _configure(monkeypatch)
    clock = {"now": 1000.0}
    monkeypatch.setattr(neo4j_module.time, "time", lambda: clock["now"])
    state = SharedState()
    graph = _graph(state)

    reservation = graph.reserve_groq_request(500)
    graph.finish_groq_request(reservation["reservation_id"], actual_tokens=120)

    assert state.reservations[0]["state"] == "completed"
    assert state.reservations[0]["reserved_tokens"] == 500
    assert state.reservations[0]["accounted_tokens"] == 120

    clock["now"] += 61
    next_reservation = graph.reserve_groq_request(500)
    assert len(state.reservations) == 1
    assert state.reservations[0]["id"] == next_reservation["reservation_id"]


def test_abandoned_in_flight_reservation_releases_after_lease(monkeypatch):
    import db.neo4j as neo4j_module

    _configure(monkeypatch)
    clock = {"now": 1000.0}
    monkeypatch.setattr(neo4j_module.time, "time", lambda: clock["now"])
    state = SharedState()
    graph = _graph(state)

    abandoned = graph.reserve_groq_request(500)
    clock["now"] += 121
    recovered = graph.reserve_groq_request(500)

    assert len(state.reservations) == 1
    assert state.reservations[0]["id"] == recovered["reservation_id"]
    assert state.reservations[0]["id"] != abandoned["reservation_id"]


def test_concurrent_requests_share_token_budget_without_overspending(monkeypatch):
    _configure(
        monkeypatch,
        groq_provider_tpm=1000,
        groq_max_concurrent_requests=2,
        groq_queue_wait_timeout_seconds=1,
    )
    state = SharedState()
    graphs = [_graph(state), _graph(state)]
    start = threading.Barrier(3)
    outcomes = []
    outcome_lock = threading.Lock()

    def reserve(graph):
        start.wait()
        try:
            result = graph.reserve_groq_request(600)
            outcome = ("admitted", result["reservation_id"])
        except GroqAdmissionError as exc:
            outcome = ("rejected", exc.category)
        with outcome_lock:
            outcomes.append(outcome)

    workers = [
        threading.Thread(target=reserve, args=(graph,)) for graph in graphs
    ]
    for worker in workers:
        worker.start()
    start.wait()
    for worker in workers:
        worker.join(timeout=3)

    assert all(not worker.is_alive() for worker in workers)
    assert sum(outcome[0] == "admitted" for outcome in outcomes) == 1
    assert sum(outcome[0] == "rejected" for outcome in outcomes) == 1
    assert sum(
        row.get("accounted_tokens", 0) for row in state.reservations
    ) == 600


def test_queue_capacity_rejects_excess_waiters(monkeypatch):
    _configure(
        monkeypatch,
        groq_max_concurrent_requests=1,
        groq_max_queued_requests=1,
        groq_queue_wait_timeout_seconds=2,
    )
    state = SharedState()
    graph = _graph(state)
    first = graph.reserve_groq_request(500)
    result = []
    state.queued_event.clear()

    def wait_for_capacity():
        try:
            result.append(graph.reserve_groq_request(500))
        except GroqAdmissionError as exc:
            result.append(exc.category)

    worker = threading.Thread(target=wait_for_capacity)
    worker.start()
    assert state.queued_event.wait(timeout=1)
    real_time.sleep(0.05)

    with pytest.raises(GroqAdmissionError, match="queue_full"):
        graph.reserve_groq_request(500)

    graph.finish_groq_request(first["reservation_id"], actual_tokens=100)
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert isinstance(result[0], dict)


def test_single_request_over_internal_tpm_is_rejected_before_database_access(
    monkeypatch,
):
    _configure(monkeypatch, groq_provider_tpm=1000)
    graph = Neo4jGraph("uri", "user", "password")

    with pytest.raises(GroqAdmissionError, match="token_budget"):
        graph.reserve_groq_request(1001)


def test_cancelled_request_is_not_added_to_shared_queue(monkeypatch):
    import threading

    _configure(monkeypatch)
    graph = Neo4jGraph("uri", "user", "password")
    cancellation_event = threading.Event()
    cancellation_event.set()

    with pytest.raises(GroqAdmissionError, match="cancelled"):
        graph.reserve_groq_request(500, cancellation_event)


def test_queued_request_can_be_cancelled_and_removed(monkeypatch):
    import threading

    _configure(
        monkeypatch,
        groq_max_concurrent_requests=1,
        groq_queue_wait_timeout_seconds=5,
    )
    state = SharedState()
    graph = _graph(state)
    graph.reserve_groq_request(500)
    cancellation_event = threading.Event()
    state.queued_event.clear()
    outcomes = []

    def wait_for_admission():
        try:
            graph.reserve_groq_request(500, cancellation_event)
        except GroqAdmissionError as exc:
            outcomes.append(exc.category)

    worker = threading.Thread(target=wait_for_admission)
    worker.start()
    assert state.queued_event.wait(timeout=1)
    cancellation_event.set()
    worker.join(timeout=1)

    assert not worker.is_alive()
    assert outcomes == ["cancelled"]
    assert not any(row["state"] == "queued" for row in state.reservations)


def test_internal_rpm_budget_rejects_another_request_in_the_same_window(
    monkeypatch,
):
    _configure(
        monkeypatch,
        groq_provider_rpm=1,
        groq_max_queued_requests=1,
        groq_queue_wait_timeout_seconds=1,
    )
    state = SharedState()
    graph = _graph(state)

    graph.reserve_groq_request(100)

    with pytest.raises(GroqAdmissionError, match="queue_timeout"):
        graph.reserve_groq_request(100)

    assert sum(row["state"] == "in_flight" for row in state.reservations) == 1
