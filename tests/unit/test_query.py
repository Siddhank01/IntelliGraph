import asyncio
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import routes


class QueryGraph:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else [
            {
                "chunk": {
                    "text": "A first passage.",
                    "chunk_index": 3,
                    "page_number": 2,
                    "location_type": "page",
                    "location_label": "Page 2",
                },
                "document": {
                    "id": 10,
                    "storage_key": "documents/one.pdf",
                    "original_filename": "one.pdf",
                },
            },
            {
                "chunk": {
                    "text": "A second passage without question keywords.",
                    "chunk_index": 7,
                    "page_number": 6,
                    "location_type": "page",
                    "location_label": "Page 6",
                },
                "document": {
                    "id": 11,
                    "storage_key": "documents/two.pdf",
                    "original_filename": "two.pdf",
                },
            },
        ]
        self.last_vector = None
        self.last_document_id = None

    def vector_search(self, vector, limit, document_id=None):
        self.last_vector = vector
        self.last_document_id = document_id
        rows = self.rows
        if document_id is not None:
            rows = [
                row for row in rows
                if row["document"]["id"] == document_id
            ]
        return rows[:limit]


class MemoryConversationStore:
    def __init__(self):
        self.records = {}
        self.fail_append = False

    async def create_conversation(self, document_id=None):
        conversation_id = uuid.uuid4()
        now = datetime.now(timezone.utc)
        record = {
            "id": conversation_id,
            "document_id": document_id,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        self.records[conversation_id] = record
        return {key: value for key, value in record.items() if key != "messages"}

    async def get_conversation(self, conversation_id, message_limit=200):
        record = self.records.get(conversation_id)
        if record is None:
            return None
        messages = (
            record["messages"][-message_limit:] if message_limit > 0 else []
        )
        return {**record, "messages": messages}

    async def get_recent_turns(self, conversation_id, max_turns):
        record = self.records.get(conversation_id)
        if record is None:
            raise routes.ConversationNotFoundError
        messages = record["messages"]
        turns = []
        for index in range(0, len(messages) - 1, 2):
            user_message, assistant_message = messages[index : index + 2]
            if (
                user_message["role"] == "user"
                and assistant_message["role"] == "assistant"
            ):
                turns.append(
                    {
                        "question": user_message["content"],
                        "answer": assistant_message["content"],
                    }
                )
        return turns[-max_turns:] if max_turns > 0 else []

    async def append_exchange(
        self, conversation_id, question, answer, citations, document_id
    ):
        if self.fail_append:
            raise RuntimeError("private database failure")
        record = self.records.get(conversation_id)
        if record is None:
            raise routes.ConversationNotFoundError
        now = datetime.now(timezone.utc)
        for role, content, message_citations in (
            ("user", question, []),
            ("assistant", answer, citations),
        ):
            record["messages"].append(
                {
                    "id": len(record["messages"]) + 1,
                    "role": role,
                    "content": content,
                    "document_id": document_id,
                    "citations": message_citations,
                    "created_at": now,
                }
            )
        if record["document_id"] is None:
            record["document_id"] = document_id
        record["updated_at"] = now


def _request(graph=None, store=None):
    graph = graph or QueryGraph()
    store = store or MemoryConversationStore()
    state = SimpleNamespace(
        neo4j=graph,
        conversations=store,
        conversation_database_error=False,
    )
    return SimpleNamespace(app=SimpleNamespace(state=state)), graph, store


def _capture_generation(monkeypatch, result=("Supported.", [1])):
    captured = {}

    async def fake_generate(
        question, sources, settings, rate_limiter, history=None, conversation_id=None
    ):
        captured.update(
            question=question,
            sources=sources,
            history=history or [],
            conversation_id=conversation_id,
        )
        return result

    monkeypatch.setattr(routes, "generate_answer", fake_generate)
    return captured


def test_query_returns_model_answer_and_current_selected_source(monkeypatch):
    request, graph, store = _request()
    captured_sources = []

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    async def fake_generate(question, sources, settings, rate_limiter, **kwargs):
        captured_sources.extend(sources)
        return "The synthesized answer.", [2]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    monkeypatch.setattr(routes, "generate_answer", fake_generate)

    response = asyncio.run(
        routes.query_documents(
            request, routes.QueryRequest(question="What is the result?")
        )
    )

    assert response.answer == "The synthesized answer."
    assert len(response.citations) == 1
    assert response.citations[0].original_filename == "two.pdf"
    assert response.citations[0].page_number == 6
    assert [source["id"] for source in captured_sources] == [1, 2]
    assert captured_sources[0]["text"] == "A first passage."
    assert captured_sources[1]["text"] == (
        "A second passage without question keywords."
    )
    assert response.conversation_id in store.records
    saved = store.records[response.conversation_id]["messages"]
    assert [message["role"] for message in saved] == ["user", "assistant"]
    assert saved[1]["citations"][0]["document_id"] == 11


def test_query_returns_exact_no_answer_when_model_selects_no_sources(monkeypatch):
    request, _, store = _request()

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    monkeypatch.setattr(
        routes, "generate_answer", lambda *args, **kwargs: _unsupported_answer()
    )

    response = asyncio.run(
        routes.query_documents(
            request, routes.QueryRequest(question="What is the result?")
        )
    )

    assert response.answer == "No answer found."
    assert response.citations == []
    assert store.records[response.conversation_id]["messages"][1]["content"] == (
        "No answer found."
    )


async def _unsupported_answer():
    return "Unsupported.", []


def test_query_preserves_a_model_clarification_without_citations(monkeypatch):
    request, _, _ = _request()
    _capture_generation(
        monkeypatch, result=("Which two topics do you mean?", [1])
    )

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)

    response = asyncio.run(
        routes.query_documents(
            request, routes.QueryRequest(question="What is the difference?")
        )
    )

    assert response.answer == "Which two topics do you mean?"
    assert response.citations == []


def test_contextual_follow_up_uses_two_prior_topics_and_one_embedding(monkeypatch):
    request, graph, store = _request()
    conversation = asyncio.run(store.create_conversation(document_id=10))
    conversation_id = conversation["id"]
    asyncio.run(
        store.append_exchange(
            conversation_id,
            "What does the document say about solar energy?",
            "Solar answer from before.",
            [{"document_id": 999, "original_filename": "old.pdf"}],
            10,
        )
    )
    asyncio.run(
        store.append_exchange(
            conversation_id,
            "What does it say about wind energy?",
            "Wind answer from before.",
            [{"document_id": 999, "original_filename": "old.pdf"}],
            10,
        )
    )
    embedded_inputs = []
    captured = _capture_generation(monkeypatch, result=("Current comparison.", [1]))

    async def fake_embed(texts, *args, **kwargs):
        embedded_inputs.extend(texts)
        return [[0.4, 0.5]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    graph.rows = [QueryGraph().rows[0]]

    response = asyncio.run(
        routes.query_documents(
            request,
            routes.QueryRequest(
                question="What is the difference between them?",
                conversation_id=conversation_id,
            ),
        )
    )

    assert len(embedded_inputs) == 1
    assert "solar energy" in embedded_inputs[0]
    assert "wind energy" in embedded_inputs[0]
    assert graph.last_vector == [0.4, 0.5]
    assert len(captured["history"]) == 2
    assert captured["history"][0]["answer"] == "Solar answer from before."
    assert captured["history"][1]["answer"] == "Wind answer from before."
    assert response.citations[0].document_id == 10
    assert all(c.document_id != 999 for c in response.citations)


def test_conversation_continues_across_api_requests(monkeypatch):
    request, graph, store = _request()
    graph.rows = [QueryGraph().rows[0]]
    embedded_inputs = []
    model_requests = []

    async def fake_embed(texts, *args, **kwargs):
        embedded_inputs.append(texts)
        return [[0.1, 0.2]]

    async def fake_generate(
        question, sources, settings, rate_limiter, history=None, **kwargs
    ):
        model_requests.append((question, history or []))
        return "Supported answer.", [1]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    monkeypatch.setattr(routes, "generate_answer", fake_generate)

    first = asyncio.run(
        routes.query_documents(
            request,
            routes.QueryRequest(question="What does it say about solar energy?", docId=10),
        )
    )
    second = asyncio.run(
        routes.query_documents(
            request,
            routes.QueryRequest(
                question="What does it say about wind energy?",
                docId=10,
                conversation_id=first.conversation_id,
            ),
        )
    )
    third = asyncio.run(
        routes.query_documents(
            request,
            routes.QueryRequest(
                question="What is the difference between them?",
                docId=10,
                conversation_id=second.conversation_id,
            ),
        )
    )

    assert first.conversation_id == second.conversation_id == third.conversation_id
    assert len(embedded_inputs) == 3
    assert len(embedded_inputs[2]) == 1
    assert "solar energy" in embedded_inputs[2][0]
    assert "wind energy" in embedded_inputs[2][0]
    assert len(model_requests) == 3
    assert [turn["question"] for turn in model_requests[2][1]] == [
        "What does it say about solar energy?",
        "What does it say about wind energy?",
    ]
    assert len(store.records[first.conversation_id]["messages"]) == 6


def test_history_is_isolated_between_conversations(monkeypatch):
    request, _, store = _request()
    first = asyncio.run(store.create_conversation(document_id=10))
    second = asyncio.run(store.create_conversation(document_id=10))
    asyncio.run(
        store.append_exchange(first["id"], "solar topic", "solar answer", [], 10)
    )
    asyncio.run(
        store.append_exchange(second["id"], "wind topic", "wind answer", [], 10)
    )
    captured = _capture_generation(monkeypatch, result=("About wind.", [1]))
    embedded_inputs = []

    async def fake_embed(texts, *args, **kwargs):
        embedded_inputs.extend(texts)
        return [[0.1, 0.2]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)

    response = asyncio.run(
        routes.query_documents(
            request,
            routes.QueryRequest(
                question="What is it?",
                conversation_id=second["id"],
            ),
        )
    )

    assert "wind topic" in embedded_inputs[0]
    assert "solar topic" not in embedded_inputs[0]
    assert [turn["question"] for turn in captured["history"]] == ["wind topic"]
    assert response.conversation_id == second["id"]


def test_query_includes_only_latest_configured_history_turns(monkeypatch):
    request, _, store = _request()
    conversation = asyncio.run(store.create_conversation(document_id=10))
    for topic in ("oldest", "middle", "latest"):
        asyncio.run(
            store.append_exchange(
                conversation["id"], topic, f"{topic} answer", [], 10
            )
        )
    captured = _capture_generation(monkeypatch)

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)

    asyncio.run(
        routes.query_documents(
            request,
            routes.QueryRequest(
                question="What is the difference?",
                conversation_id=conversation["id"],
            ),
        )
    )

    assert [turn["question"] for turn in captured["history"]] == [
        "middle",
        "latest",
    ]


def test_history_budget_omits_whole_turns_instead_of_truncating(monkeypatch):
    monkeypatch.setattr(routes.settings, "conversation_history_max_tokens", 100)
    history = [
        {"question": "older", "answer": "x" * 200},
        {"question": "latest", "answer": "short"},
    ]

    assert routes._bounded_history(history) == [history[-1]]


def test_contextual_retrieval_query_keeps_whole_questions_within_jina_limit(
    monkeypatch,
):
    question = "What is the difference between them?"
    history = [
        {"question": "older topic " * 20, "answer": "old"},
        {"question": "wind topic?", "answer": "recent"},
    ]
    monkeypatch.setattr(routes.settings, "embedding_max_input_bytes", 100)

    retrieval_query = routes._retrieval_query(question, history)

    assert "wind topic?" in retrieval_query
    assert "older topic" not in retrieval_query
    assert len(retrieval_query.encode("utf-8")) <= 100


def test_document_mismatch_does_not_reuse_conversation_history(monkeypatch):
    request, _, store = _request()
    conversation = asyncio.run(store.create_conversation(document_id=10))

    async def fail_if_embedded(*args, **kwargs):
        pytest.fail("query must be rejected before embedding")

    monkeypatch.setattr(routes, "embed_texts_async", fail_if_embedded)
    with pytest.raises(HTTPException) as raised:
        asyncio.run(
            routes.query_documents(
                request,
                routes.QueryRequest(
                    question="Question",
                    docId=11,
                    conversation_id=conversation["id"],
                ),
            )
        )

    assert raised.value.status_code == 409


def test_query_returns_generic_safe_answer_generation_error(monkeypatch):
    request, _, _ = _request()

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    async def fail_generation(*args, **kwargs):
        raise routes.AnswerGenerationError("private provider details")

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    monkeypatch.setattr(routes, "generate_answer", fail_generation)

    with pytest.raises(HTTPException) as raised:
        asyncio.run(
            routes.query_documents(
                request, routes.QueryRequest(question="What is the result?")
            )
        )

    assert raised.value.status_code == 503
    assert raised.value.detail == "Answer generation is temporarily unavailable."
    assert "private provider details" not in raised.value.detail


def test_query_returns_retryable_provider_429_with_retry_after(monkeypatch):
    request, _, _ = _request()

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    async def fail_generation(*args, **kwargs):
        raise routes.GroqProviderRateLimitError(8)

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    monkeypatch.setattr(routes, "generate_answer", fail_generation)

    with pytest.raises(HTTPException) as raised:
        asyncio.run(
            routes.query_documents(
                request, routes.QueryRequest(question="What is the result?")
            )
        )

    assert raised.value.status_code == 429
    assert raised.value.headers == {"Retry-After": "8"}


def test_duplicate_context_is_not_sent_to_answer_generation(monkeypatch):
    request, graph, _ = _request()
    duplicate = graph.rows[0]
    graph.rows = [duplicate, duplicate, graph.rows[1]]
    captured_sources = []

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    async def fake_generate(question, sources, settings, rate_limiter, **kwargs):
        captured_sources.extend(sources)
        return "Supported.", [1]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    monkeypatch.setattr(routes, "generate_answer", fake_generate)

    asyncio.run(
        routes.query_documents(
            request, routes.QueryRequest(question="What is relevant?")
        )
    )

    assert [source["id"] for source in captured_sources] == [1, 2]
    assert captured_sources[0]["text"] == "A first passage."
    assert captured_sources[1]["text"] == (
        "A second passage without question keywords."
    )


def test_query_rejects_context_that_cannot_fit_without_truncating(monkeypatch):
    request, _, _ = _request()

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    monkeypatch.setattr(routes.settings, "groq_max_prompt_tokens", 100)

    with pytest.raises(HTTPException) as raised:
        asyncio.run(
            routes.query_documents(
                request, routes.QueryRequest(question="What is the result?")
            )
        )

    assert raised.value.status_code == 413
    assert "Retrieved context exceeds" in raised.value.detail


def test_persistence_failure_is_not_reported_as_success(monkeypatch):
    request, _, store = _request()
    store.fail_append = True
    _capture_generation(monkeypatch)

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)

    with pytest.raises(HTTPException) as raised:
        asyncio.run(
            routes.query_documents(
                request, routes.QueryRequest(question="Private query")
            )
        )

    assert raised.value.status_code == 503
    assert raised.value.detail == "The answer could not be saved. Retry the request."
    assert "private database failure" not in raised.value.detail


def test_query_logs_do_not_include_prompts_or_document_text(monkeypatch, caplog):
    request, graph, _ = _request()
    secret_question = "PRIVATE_QUESTION_MARKER"
    secret_source = "PRIVATE_DOCUMENT_MARKER"
    secret_answer = "PRIVATE_ANSWER_MARKER"
    graph.rows[0]["chunk"]["text"] = secret_source
    _capture_generation(monkeypatch, result=(secret_answer, [1]))

    async def fake_embed(*args, **kwargs):
        return [[0.1, 0.2]]

    monkeypatch.setattr(routes, "embed_texts_async", fake_embed)
    with caplog.at_level("INFO"):
        asyncio.run(
            routes.query_documents(
                request, routes.QueryRequest(question=secret_question)
            )
        )

    for private_value in (secret_question, secret_source, secret_answer):
        assert private_value not in caplog.text


def test_conversation_create_and_history_endpoints():
    request, _, store = _request()
    created = asyncio.run(
        routes.create_conversation(
            request, routes.ConversationCreateRequest(docId=10)
        )
    )
    asyncio.run(
        store.append_exchange(
            created.id, "solar?", "Solar answer.", [], 10
        )
    )

    loaded = asyncio.run(routes.get_conversation(request, created.id))

    assert loaded.id == created.id
    assert loaded.document_id == 10
    assert [message.content for message in loaded.messages] == [
        "solar?",
        "Solar answer.",
    ]
