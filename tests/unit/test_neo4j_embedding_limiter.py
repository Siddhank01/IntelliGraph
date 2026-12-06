import threading

from db.neo4j import Neo4jGraph


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.reservations = []


class FakeResult(list):
    def single(self):
        return self[0] if self else None


class FakeTransaction:
    def __init__(self, state):
        self.state = state
        self.locked = False

    def run(self, query, parameters=None):
        parameters = parameters or {}
        if "MERGE (l:EmbeddingRateLimiter" in query:
            self.state.lock.acquire()
            self.locked = True
            return FakeResult([{"lock_sequence": 1}])
        if "MATCH (r:EmbeddingRequestReservation" in query and "RETURN r.timestamp_ms" in query:
            cutoff = parameters["cutoff"]
            return FakeResult(
                [
                    dict(reservation)
                    for reservation in self.state.reservations
                    if reservation["timestamp_ms"] > cutoff
                ]
            )
        if "CREATE (:EmbeddingRequestReservation" in query:
            self.state.reservations.append(
                {
                    "id": parameters["reservation_id"],
                    "timestamp_ms": parameters["timestamp_ms"],
                    "tokens": parameters["tokens"],
                }
            )
            return FakeResult()
        if "SET l.last_reservation_ms" in query:
            return FakeResult()
        if "DETACH DELETE r" in query:
            cutoff = parameters["cutoff"]
            self.state.reservations = [
                reservation
                for reservation in self.state.reservations
                if reservation["timestamp_ms"] > cutoff
            ]
            return FakeResult()
        if "SET r.tokens" in query:
            return FakeResult()
        raise AssertionError(f"Unexpected Neo4j limiter query: {query}")

    def commit(self):
        if self.locked:
            self.state.lock.release()
            self.locked = False

    def rollback(self):
        self.commit()

    def close(self):
        self.commit()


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


def test_rate_reservations_are_shared_between_graph_instances(monkeypatch):
    import db.neo4j as neo4j_module
    from core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "embedding_max_rpm", 100)
    monkeypatch.setattr(settings, "embedding_max_tpm", 100_000)
    monkeypatch.setattr(settings, "embedding_token_budget_per_minute", 90_000)

    clock = {"now": 1000.0}
    monkeypatch.setattr(neo4j_module.time, "time", lambda: clock["now"])

    def advance(seconds):
        clock["now"] += seconds

    monkeypatch.setattr(neo4j_module.time, "sleep", advance)
    state = SharedState()
    first_worker = Neo4jGraph("uri", "user", "password")
    second_worker = Neo4jGraph("uri", "user", "password")
    first_worker.driver = FakeDriver(state)
    second_worker.driver = FakeDriver(state)

    first_worker.reserve_embedding_request(88_000)
    second_worker.reserve_embedding_request(5_000)

    assert clock["now"] >= 1060.0
    assert len(state.reservations) == 1
    assert state.reservations[0]["tokens"] == 5000


def test_rpm_limit_uses_shared_rolling_window_without_fixed_spacing(monkeypatch):
    import db.neo4j as neo4j_module
    from core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "embedding_max_rpm", 100)
    monkeypatch.setattr(settings, "embedding_max_tpm", 100_000)
    monkeypatch.setattr(settings, "embedding_token_budget_per_minute", 90_000)

    clock = {"now": 1000.0}
    monkeypatch.setattr(neo4j_module.time, "time", lambda: clock["now"])
    monkeypatch.setattr(
        neo4j_module.time, "sleep", lambda seconds: clock.update(now=clock["now"] + seconds)
    )
    state = SharedState()
    graph = Neo4jGraph("uri", "user", "password")
    graph.driver = FakeDriver(state)

    for _ in range(101):
        graph.reserve_embedding_request(100)

    assert clock["now"] >= 1060.0
    assert len(state.reservations) == 1
