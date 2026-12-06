import pytest

from db.neo4j import Neo4jGraph


JINA_INDEX = "chunkEmbeddingIndex_jina_embeddings_v5_text_small_1024"
JINA_PROPERTY = "embedding_jina_embeddings_v5_text_small_1024"


class QueryCaptureGraph(Neo4jGraph):
    def __init__(self):
        super().__init__("uri", "user", "password")
        self.query = ""
        self.parameters = None

    def run(self, query, parameters=None):
        self.query = query
        self.parameters = parameters
        return []


class SearchGraph(Neo4jGraph):
    def __init__(self, indexes, results, backfill=None):
        super().__init__("uri", "user", "password")
        self.indexes = indexes
        self.results = results
        self.backfill = backfill or []
        self.search_parameters = []

    def run(self, query, parameters=None):
        if query.strip().startswith("SHOW INDEXES"):
            return self.indexes
        if "RETURN d.id AS document_id" in query:
            return self.backfill
        self.search_parameters.append(parameters)
        index_name = parameters["index_name"]
        return [self.results[index_name]]


def _index(name=JINA_INDEX, dimensions=1024, properties=None):
    return {
        "name": name,
        "type": "VECTOR",
        "state": "ONLINE",
        "properties": properties or [JINA_PROPERTY],
        "options": {
            "indexConfig": {
                "vector.dimensions": dimensions,
                "vector.similarity_function": "cosine",
            }
        },
    }


def test_search_uses_only_model_specific_jina_index_and_matching_dimension():
    indexes = [
        _index("chunkEmbeddingIndex_legacy", 1536, ["embedding"]),
        _index(),
    ]
    document = {"id": 8}
    jina_chunk = {"document_id": 8, "chunk_index": 0}
    graph = SearchGraph(
        indexes,
        {JINA_INDEX: {"c": jina_chunk, "d": document, "score": 0.91}},
    )

    results = graph.vector_search([0.1] * 1024, 5)

    assert len(results) == 1
    assert results[0]["score"] == 0.91
    assert len(graph.search_parameters) == 1
    assert graph.search_parameters[0]["index_name"] == JINA_INDEX
    assert len(graph.search_parameters[0]["query_vector"]) == 1024


def test_search_rejects_missing_or_incompatible_jina_index():
    missing = SearchGraph([], {})
    with pytest.raises(RuntimeError, match="Jina vector index"):
        missing.vector_search([0.1] * 1024, 5)

    mismatch = SearchGraph([_index(dimensions=768)], {})
    with pytest.raises(RuntimeError, match="must have 1024 dimensions"):
        mismatch.vector_search([0.1] * 1024, 5)


def test_search_rejects_query_vector_with_wrong_dimension():
    graph = SearchGraph([_index()], {})

    with pytest.raises(ValueError, match="must have 1024 dimensions"):
        graph.vector_search([0.1] * 768, 5)


def test_search_is_blocked_until_all_processed_documents_are_backfilled():
    graph = SearchGraph(
        [_index()],
        {},
        backfill=[{"document_id": 12}],
    )

    with pytest.raises(RuntimeError, match="document 12"):
        graph.vector_search([0.1] * 1024, 5)


def test_upsert_and_finalize_preserve_legacy_vectors():
    graph = QueryCaptureGraph()
    graph.upsert_pending_chunks(
        8,
        [
            {
                "chunk_index": 0,
                "text": "test chunk",
                "location_type": "page",
                "location_label": "Page 1",
                "page_number": 1,
            }
        ],
        "job-1",
        "lease-1",
    )
    assert f"c.{JINA_PROPERTY}" in graph.query

    graph.mark_document_processed(8, "job-1", "lease-1")

    assert f"staleChunk.{JINA_PROPERTY}=null" in graph.query
    assert "DETACH DELETE" not in graph.query
