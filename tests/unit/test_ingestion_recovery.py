import asyncio
from types import SimpleNamespace

import core.app as app_module
from db.neo4j import Neo4jGraph


class RecoveryGraph(Neo4jGraph):
    def __init__(self, recovered_count=2):
        super().__init__("uri", "user", "password")
        self.query = ""
        self.parameters = None
        self.recovered_count = recovered_count

    def run(self, query, parameters=None):
        self.query = query
        self.parameters = parameters
        return [{"recovered_count": self.recovered_count}]


class StartupGraph(Neo4jGraph):
    def __init__(self):
        super().__init__("uri", "user", "password")
        self.connected = False
        self.initialized = False
        self.closed = False
        self.recovery_called = False

    def connect(self):
        self.connected = True

    def initialize_schema(self, dimensions, model):
        self.initialized = True
        assert dimensions == 1024
        assert model == "jina-embeddings-v5-text-small"

    def recover_expired_ingestion_jobs(self):
        self.recovery_called = True
        return 0

    def close(self):
        self.closed = True


def test_expired_processing_jobs_are_paused_without_deleting_data():
    graph = RecoveryGraph(recovered_count=2)

    assert graph.recover_expired_ingestion_jobs() == 2
    assert "j.status='processing'" in graph.query
    assert "j.lease_until IS NULL OR j.lease_until < datetime()" in graph.query
    assert "j.status='paused'" in graph.query
    assert "d.status='paused'" in graph.query
    assert "DETACH DELETE" not in graph.query
    assert "JINA_API_KEY" not in graph.parameters["error_message"]


def test_app_startup_runs_expired_ingestion_recovery(monkeypatch):
    graph = StartupGraph()

    config = SimpleNamespace(
        neo4j_uri="neo4j+s://example.invalid",
        neo4j_user="test-user",
        neo4j_password="test-password",
        neo4j_database="neo4j",
        conversation_database_url="",
        embedding_dimensions=1024,
        jina_embedding_model="jina-embeddings-v5-text-small",
        app_name="test-app",
        cors_origins="http://localhost:5173",
        cors_allow_credentials=True,
        cors_allow_methods="GET,POST",
        cors_allow_headers="Authorization,Content-Type",
    )
    monkeypatch.setattr(app_module, "get_settings", lambda: config)
    monkeypatch.setattr(app_module, "Neo4jGraph", lambda **_: graph)
    application = app_module.create_app()

    async def run_lifespan():
        async with application.router.lifespan_context(application):
            assert application.state.neo4j is graph
            assert graph.connected
            assert graph.initialized
            assert graph.recovery_called
            assert application.state.conversations is None
            assert application.state.conversation_database_error is True
        assert graph.closed

    asyncio.run(run_lifespan())
