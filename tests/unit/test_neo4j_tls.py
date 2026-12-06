from unittest.mock import Mock

from db import neo4j


def test_aura_driver_uses_system_certificate_bundle(monkeypatch):
    driver = Mock()
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", Mock(return_value=driver))

    graph = neo4j.Neo4jGraph(
        "neo4j+s://example.databases.neo4j.io",
        "neo4j",
        "secret",
    )
    graph.connect()

    args, kwargs = neo4j.GraphDatabase.driver.call_args
    assert args[0] == "neo4j://example.databases.neo4j.io"
    assert kwargs["encrypted"] is True
    assert kwargs["ssl_context"].verify_mode == neo4j.ssl.CERT_REQUIRED
    assert kwargs["ssl_context"].check_hostname is True
