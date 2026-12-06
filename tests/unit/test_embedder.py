import asyncio
import logging
import time

import httpx
import pytest

from services import embedder


class FakeLimiter:
    def __init__(self):
        self.reservations = []

    def reserve_embedding_request(self, token_count):
        reservation_id = str(len(self.reservations))
        self.reservations.append([reservation_id, token_count])
        return reservation_id

    def update_embedding_reservation(self, reservation_id, actual_tokens):
        for reservation in self.reservations:
            if reservation[0] == reservation_id:
                reservation[1] = actual_tokens
                return


def _response(
    status_code=200,
    *,
    payload=None,
    headers=None,
):
    return httpx.Response(
        status_code,
        json=payload or {},
        headers=headers,
        request=httpx.Request("POST", embedder.EMBEDDING_ENDPOINT),
    )


def _success(texts, *, model="test-model", dimensions=2, reverse=False):
    items = [
        {
            "index": index,
            "embedding": [float(index + 1), 0.0][:dimensions],
        }
        for index, _ in enumerate(texts)
    ]
    if reverse:
        items.reverse()
    return _response(
        payload={
            "model": model,
            "data": items,
            "usage": {"total_tokens": sum(len(text) for text in texts)},
        }
    )


class FakeClient:
    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler

    def post(self, url, json):
        self.calls.append((url, json))
        if self.handler:
            return self.handler(url, json)
        return _success(json["input"])


def set_embedding_settings(
    monkeypatch, *, dimension=2, preferred=64, maximum=128, budget=90_000
):
    monkeypatch.setattr(embedder, "EMBEDDING_DIMENSIONS", dimension)
    monkeypatch.setattr(embedder.settings, "embedding_dimensions", dimension)
    monkeypatch.setattr(
        embedder.settings, "jina_embedding_model", "test-model"
    )
    monkeypatch.setattr(embedder.settings, "embedding_batch_size", preferred)
    monkeypatch.setattr(embedder.settings, "embedding_max_batch_size", maximum)
    monkeypatch.setattr(
        embedder.settings, "embedding_token_budget_per_minute", budget
    )
    monkeypatch.setattr(embedder.settings, "embedding_max_tpm", 100_000)
    monkeypatch.setattr(embedder.settings, "embedding_max_rpm", 100)
    monkeypatch.setattr(embedder.settings, "embedding_max_retries", 5)
    monkeypatch.setattr(embedder.settings, "embedding_max_input_bytes", 6000)


def test_batches_are_bounded_by_actual_local_token_estimates(monkeypatch):
    set_embedding_settings(monkeypatch)

    ordinary = embedder._token_batches(["x" * 600] * 100)
    large = embedder._token_batches(["x" * 6000] * 20)

    assert [len(batch[0]) for batch in ordinary] == [100]
    assert [len(batch[0]) for batch in large] == [14, 6]
    assert all(batch[2] <= 90_000 for batch in ordinary + large)


def test_typical_document_chunks_fit_in_one_jina_request(monkeypatch):
    set_embedding_settings(monkeypatch, preferred=64, maximum=64, budget=90_000)
    client = FakeClient()
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    vectors = embedder.embed_texts(
        [f"Passage {index}: " + "A representative document passage. " * 20 for index in range(20)],
        FakeLimiter(),
    )

    assert len(vectors) == 20
    assert len(client.calls) == 1
    assert len(client.calls[0][1]["input"]) == 20


def test_embedding_logs_stage_timings_counts_and_no_input_text(monkeypatch, caplog):
    set_embedding_settings(monkeypatch, preferred=64, maximum=64, budget=90_000)
    caplog.set_level(logging.INFO)
    client = FakeClient()
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)
    private_text = "PRIVATE_DOCUMENT_SENTENCE"

    embedder.embed_texts(
        [private_text],
        FakeLimiter(),
        lambda *_: None,
    )

    assert private_text not in caplog.text
    stage_record = next(
        record
        for record in caplog.records
        if record.msg == "Jina embedding stage finished"
    )
    assert stage_record.input_count == 1
    assert stage_record.unique_input_count == 1
    assert stage_record.batch_count == 1
    assert stage_record.estimated_tokens > 0
    assert stage_record.actual_tokens > 0
    assert stage_record.local_prepare_ms >= 0
    assert stage_record.provider_wait_ms >= 0
    assert stage_record.api_request_ms >= 0
    assert stage_record.batch_callback_ms >= 0
    assert stage_record.embedding_stage_ms >= 0


def test_request_uses_configured_jina_model_task_and_no_truncation(monkeypatch):
    set_embedding_settings(monkeypatch)
    monkeypatch.setattr(
        embedder.settings, "jina_embedding_model", "jina-embeddings-v5-text-small"
    )
    client = FakeClient(
        lambda _, body: _success(
            body["input"], model=body["model"], reverse=True
        )
    )
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    vectors = embedder.embed_texts(
        ["first input"], FakeLimiter(), task="retrieval.query"
    )

    assert vectors == [[1.0, 0.0]]
    request = client.calls[0][1]
    assert request["model"] == "jina-embeddings-v5-text-small"
    assert request["task"] == "retrieval.query"
    assert request["dimensions"] == 2
    assert request["truncate"] is False
    assert request["input"] == ["first input"]


def test_document_and_question_embeddings_share_the_configured_model(monkeypatch):
    set_embedding_settings(monkeypatch)
    client = FakeClient()
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    embedder.embed_texts(["document chunk"], FakeLimiter(), task="retrieval.passage")
    embedder.embed_texts(["user question"], FakeLimiter(), task="retrieval.query")

    assert [call[1]["task"] for call in client.calls] == [
        "retrieval.passage",
        "retrieval.query",
    ]
    assert {call[1]["model"] for call in client.calls} == {"test-model"}


def test_duplicate_texts_are_requested_once_and_callbacks_keep_original_order(
    monkeypatch,
):
    set_embedding_settings(monkeypatch)
    client = FakeClient()
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)
    completed = []

    vectors = embedder.embed_texts(
        ["duplicate", "duplicate", "different"],
        FakeLimiter(),
        lambda indices, batch_vectors, tokens: completed.append(
            (indices, batch_vectors, tokens)
        ),
    )

    assert len(client.calls) == 1
    assert client.calls[0][1]["input"] == ["duplicate", "different"]
    assert vectors[0] == vectors[1]
    assert completed[0][0] == [0, 1, 2]
    assert completed[0][1] == [vectors[0], vectors[1], vectors[2]]


def test_response_order_is_reconstructed_from_indexes(monkeypatch):
    set_embedding_settings(monkeypatch)
    client = FakeClient(
        lambda _, body: _success(
            body["input"], model=body["model"], reverse=True
        )
    )
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    assert embedder.embed_texts(["a", "b"], FakeLimiter()) == [
        [1.0, 0.0],
        [2.0, 0.0],
    ]


def test_rate_limit_retry_honors_retry_after(monkeypatch):
    set_embedding_settings(monkeypatch)
    sleep_calls = []
    monkeypatch.setattr(embedder.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(embedder.random, "uniform", lambda *_: 1.0)
    responses = [
        _response(429, headers={"Retry-After": "3"}),
        None,
    ]

    def handler(_, body):
        response = responses.pop(0)
        return response or _success(body["input"], model=body["model"])

    client = FakeClient(handler)
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)
    limiter = FakeLimiter()

    assert embedder.embed_texts(["short input"], limiter) == [[1.0, 0.0]]
    assert len(client.calls) == 2
    assert len(limiter.reservations) == 2
    assert sleep_calls == [3.0]


@pytest.mark.parametrize(
    ("status_code", "category"),
    [
        (401, "authentication"),
        (402, "access"),
        (403, "access"),
        (400, "invalid_input"),
    ],
)
def test_permanent_http_errors_are_classified_without_retry(
    monkeypatch, status_code, category
):
    set_embedding_settings(monkeypatch)
    client = FakeClient(lambda *_: _response(status_code))
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    with pytest.raises(embedder.EmbeddingError) as raised:
        embedder.embed_texts(["text"], FakeLimiter())

    assert raised.value.category == category
    assert len(client.calls) == 1


def test_provider_error_body_is_not_written_to_logs_or_exception(
    monkeypatch, caplog
):
    set_embedding_settings(monkeypatch)
    monkeypatch.setattr(embedder.settings, "embedding_max_retries", 0)
    caplog.set_level(logging.WARNING)
    sensitive_marker = "PRIVATE_TEST_MARKER"
    client = FakeClient(
        lambda *_: _response(500, payload={"message": sensitive_marker})
    )
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    with pytest.raises(embedder.EmbeddingError) as raised:
        embedder.embed_texts(["private input text"], FakeLimiter())

    assert sensitive_marker not in caplog.text
    assert sensitive_marker not in str(raised.value)
    assert "private input text" not in caplog.text


def test_invalid_model_error_is_classified(monkeypatch):
    set_embedding_settings(monkeypatch)
    client = FakeClient(
        lambda *_: _response(
            404, payload={"code": "INPUT_MODEL_NOT_FOUND"}
        )
    )
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    with pytest.raises(embedder.EmbeddingError) as raised:
        embedder.embed_texts(["text"], FakeLimiter())

    assert raised.value.category == "invalid_model"
    assert len(client.calls) == 1


def test_temporary_network_errors_retry(monkeypatch):
    set_embedding_settings(monkeypatch)
    monkeypatch.setattr(embedder.time, "sleep", lambda _: None)
    calls = 0

    def handler(_, body):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("temporary network failure")
        return _success(body["input"], model=body["model"])

    client = FakeClient(handler)
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    assert embedder.embed_texts(["text"], FakeLimiter()) == [[1.0, 0.0]]
    assert calls == 2


def test_http_timeout_retries(monkeypatch):
    set_embedding_settings(monkeypatch)
    monkeypatch.setattr(embedder.time, "sleep", lambda _: None)
    calls = 0

    def handler(_, body):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("temporary timeout")
        return _success(body["input"], model=body["model"])

    client = FakeClient(handler)
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    assert embedder.embed_texts(["text"], FakeLimiter()) == [[1.0, 0.0]]
    assert calls == 2


def test_provider_outage_retries_but_timeout_is_classified(monkeypatch):
    set_embedding_settings(monkeypatch)
    monkeypatch.setattr(embedder.settings, "embedding_max_retries", 1)
    monkeypatch.setattr(embedder.time, "sleep", lambda _: None)
    responses = [_response(503), _response(504)]
    client = FakeClient(lambda *_: responses.pop(0))
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    with pytest.raises(embedder.EmbeddingError) as raised:
        embedder.embed_texts(["text"], FakeLimiter())

    assert raised.value.category == "timeout"
    assert len(client.calls) == 2


def test_dimension_mismatch_and_oversized_input_are_rejected(monkeypatch):
    set_embedding_settings(monkeypatch)
    client = FakeClient(
        lambda _, body: _success(
            body["input"], model=body["model"], dimensions=1
        )
    )
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)

    with pytest.raises(embedder.EmbeddingError) as mismatch:
        embedder.embed_texts(["text"], FakeLimiter())
    assert mismatch.value.category == "invalid_dimension"

    with pytest.raises(embedder.EmbeddingError) as oversized:
        embedder.embed_texts(["x" * 6001], FakeLimiter())
    assert oversized.value.category == "invalid_input"
    assert len(client.calls) == 1


def test_response_rejects_non_finite_embedding_values(monkeypatch):
    set_embedding_settings(monkeypatch)

    with pytest.raises(embedder.EmbeddingError) as raised:
        embedder._parse_response(
            {
                "model": "test-model",
                "data": [{"index": 0, "embedding": [float("nan"), 0.0]}],
            },
            expected_count=1,
            estimated_tokens=1,
        )

    assert raised.value.category == "invalid_response"


def test_partial_batch_success_is_persisted_before_failure(monkeypatch):
    set_embedding_settings(monkeypatch, budget=2500)
    monkeypatch.setattr(embedder.settings, "embedding_max_retries", 1)
    monkeypatch.setattr(embedder.time, "sleep", lambda _: None)
    calls = 0

    def handler(_, body):
        nonlocal calls
        calls += 1
        if calls > 1:
            return _response(429)
        return _success(body["input"], model=body["model"])

    client = FakeClient(handler)
    monkeypatch.setattr(embedder, "_get_http_client", lambda: client)
    completed = []
    failed = []

    with pytest.raises(embedder.EmbeddingError) as raised:
        embedder.embed_texts(
            [("x" * 590) + str(index) for index in range(5)],
            FakeLimiter(),
            lambda indices, _vectors, _tokens: completed.extend(indices),
            lambda indices, category, tokens: failed.append((indices, category)),
        )

    assert raised.value.category == "rate_limit"
    assert completed == [0, 1, 2, 3]
    assert failed == [([4], "rate_limit")]
    assert calls == 3


def test_async_embedding_runs_in_worker_thread(monkeypatch):
    def slow_embed(
        texts,
        _rate_limiter,
        _on_batch_complete=None,
        _on_batch_failure=None,
        _task="retrieval.passage",
    ):
        time.sleep(0.1)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embedder, "embed_texts", slow_embed)

    async def verify_responsiveness():
        task = asyncio.create_task(
            embedder.embed_texts_async(["text"], FakeLimiter())
        )
        await asyncio.sleep(0.01)
        assert not task.done()
        return await task

    assert asyncio.run(verify_responsiveness()) == [[1.0, 0.0]]
