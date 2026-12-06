import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import routes
from services.embedder import EmbeddingError


class FakeGraph:
    def __init__(self):
        self.chunks = {}
        self.stages = []
        self.failed_batches = []
        self.status = "processing"
        self.error_message = None

    def renew_ingestion_lease(self, job_id, lease_token):
        return True

    def get_job(self, job_id):
        return {
            "job_id": job_id,
            "status": self.status,
            "document_id": 7,
        }

    def set_ingestion_stage(
        self, document_id, job_id, stage, status="processing", lease_token=None
    ):
        self.stages.append(stage)
        self.status = status

    def update_document_metadata(
        self, document_id, file_type, num_pages, ocr_status, job_id, lease_token
    ):
        self.num_pages = num_pages

    def upsert_pending_chunks(self, document_id, chunks, job_id, lease_token):
        for chunk in chunks:
            self.chunks.setdefault(
                chunk["chunk_index"],
                {**chunk, "embedding": None},
            )

    def get_chunks_missing_embeddings(self, document_id):
        return [
            {key: value for key, value in chunk.items() if key != "embedding"}
            for _, chunk in sorted(self.chunks.items())
            if chunk["embedding"] is None
        ]

    def store_chunk_embeddings(
        self, document_id, records, token_count, job_id, lease_token
    ):
        for record in records:
            self.chunks[record["chunk_index"]]["embedding"] = record["embedding"]

    def record_failed_embedding_batch(
        self,
        document_id,
        chunk_indices,
        token_count,
        error_category,
        job_id,
        lease_token,
    ):
        self.failed_batches.append((chunk_indices, error_category))

    def mark_document_processed(self, document_id, job_id, lease_token):
        self.status = "processed"
        self.error_message = None

    def mark_document_paused(
        self, document_id, job_id, stage, error_message, lease_token
    ):
        self.status = "paused"
        self.stage = stage
        self.error_message = error_message

    def mark_document_failed(
        self, document_id, job_id, lease_token, error_message=None
    ):
        self.status = "failed"
        self.error_message = error_message


def test_resume_embeds_only_chunks_missing_after_a_rate_limit(monkeypatch, caplog):
    caplog.set_level("INFO")
    graph = FakeGraph()
    monkeypatch.setattr(routes.settings, "jina_api_key", "test-key")
    chunks = [
        {
            "chunk_index": index,
            "text": f"chunk-{index}",
            "location_type": "page",
            "location_label": f"Page {index + 1}",
            "page_number": index + 1,
        }
        for index in range(2)
    ]
    monkeypatch.setattr(
        routes,
        "validate_and_process",
        lambda *args: {
            "file_type": "pdf",
            "num_pages": 2,
            "ocr_status": "not_needed",
            "chunks": chunks,
        },
    )
    calls = 0

    async def embed_with_partial_success(
        texts,
        limiter,
        on_complete,
        on_failure,
        task="retrieval.passage",
    ):
        assert task == "retrieval.passage"
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.to_thread(on_complete, [0], [[0.1, 0.2]], 100)
            await asyncio.to_thread(on_failure, [1], "rate_limit", 100)
            raise EmbeddingError("limited", "rate_limit")
        assert texts == ["chunk-1"]
        await asyncio.to_thread(on_complete, [0], [[0.3, 0.4]], 100)
        return [[0.3, 0.4]]

    monkeypatch.setattr(routes, "embed_texts_async", embed_with_partial_success)

    async def run_twice():
        await routes._run_document_ingestion(
            graph, 7, "job-1", "lease-1", "doc.pdf", "doc.pdf", "application/pdf", b"%PDF"
        )
        assert graph.status == "paused"
        assert graph.chunks[0]["embedding"] == [0.1, 0.2]
        assert graph.chunks[1]["embedding"] is None
        await routes._run_document_ingestion(
            graph, 7, "job-1", "lease-2", "doc.pdf", "doc.pdf", "application/pdf", b"%PDF"
        )

    asyncio.run(run_twice())

    assert calls == 2
    assert graph.status == "processed"
    assert graph.chunks[0]["embedding"] == [0.1, 0.2]
    assert graph.chunks[1]["embedding"] == [0.3, 0.4]
    persistence_records = [
        record
        for record in caplog.records
        if record.msg == "Embedding batch persisted"
    ]
    assert len(persistence_records) == 2
    assert all(record.persistence_ms >= 0 for record in persistence_records)
    assert "chunk-0" not in caplog.text
    assert graph.failed_batches == [([1], "rate_limit")]


def test_missing_jina_key_pauses_before_document_extraction(monkeypatch):
    graph = FakeGraph()
    monkeypatch.setattr(routes.settings, "jina_api_key", "")
    monkeypatch.setattr(
        routes,
        "validate_and_process",
        lambda *_: pytest.fail("Extraction must not run without Jina credentials"),
    )

    asyncio.run(
        routes._run_document_ingestion(
            graph,
            7,
            "job-1",
            "lease-1",
            "doc.pdf",
            "doc.pdf",
            "application/pdf",
            b"%PDF",
        )
    )

    assert graph.status == "paused"
    assert graph.stage == "paused_configuration"
    assert graph.error_message == routes.MISSING_JINA_KEY_MESSAGE
    assert graph.stages == []


def test_page_limit_failure_reports_the_actionable_config():
    error = routes.DocumentProcessingError(
        "PDF has 110 pages, exceeding the limit of 50"
    )

    assert routes._document_processing_failure_message(error) == (
        "PDF has 110 pages, exceeding the limit of 50. "
        "Increase PDF_MAX_PAGES or split the PDF."
    )


def test_resume_requires_jina_key_before_claiming_paused_job(monkeypatch):
    graph = FakeGraph()
    graph.status = "paused"
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(neo4j=graph)))
    monkeypatch.setattr(routes.settings, "jina_api_key", "")

    async def resume():
        await routes.resume_ingestion(
            request, "job-1", routes.BackgroundTasks()
        )

    with pytest.raises(HTTPException) as raised:
        asyncio.run(resume())

    assert raised.value.status_code == 503
    assert raised.value.detail == routes.MISSING_JINA_KEY_MESSAGE
