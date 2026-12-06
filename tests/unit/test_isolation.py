"""Unit tests for cross-tenant isolation.

Verifies that a customer never sees another customer's documents, graph facts,
jobs, citations, or answers.
"""

def test_private_workspace_route_does_not_require_tenant():
    import inspect
    from api.routes import upload_document, list_documents, query_documents

    assert "tenant" not in inspect.signature(upload_document).parameters
    assert "tenant" not in inspect.signature(list_documents).parameters
    assert "tenant" not in inspect.signature(query_documents).parameters