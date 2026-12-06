import asyncio
import json
import logging
from dataclasses import dataclass
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError, APITimeoutError

from services import answer_generator
from services.groq_rate_limiter import (
    GroqAdmissionError,
    GroqProviderRateLimitError,
)


class FakeCompletions:
    def __init__(self, content=None, usage_tokens=50, responses=None):
        self.content = content or '{"answer":"Supported answer.","source_ids":[1]}'
        self.usage_tokens = usage_tokens
        self.responses = list(responses or [])
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=self.content))
            ],
            usage=SimpleNamespace(total_tokens=self.usage_tokens),
        )


class FakeLimiter:
    def __init__(self):
        self.reservations = []
        self.finished = []

    def reserve_groq_request(self, token_count, cancellation_event=None):
        _ = cancellation_event
        reservation_id = "reservation-" + str(len(self.reservations) + 1)
        self.reservations.append(
            {"reservation_id": reservation_id, "tokens": token_count}
        )
        return {
            "reservation_id": reservation_id,
            "queue_wait_seconds": 0.0,
            "remaining_rpm": 23,
            "remaining_tpm": 5000,
        }

    def finish_groq_request(self, reservation_id, actual_tokens=None):
        self.finished.append((reservation_id, actual_tokens))


@dataclass
class FakeSettings:
    groq_api_key: str = "test-key-not-for-logs"
    groq_chat_model: str = "groq/test-model"
    query_timeout_seconds: int = 10
    groq_max_completion_tokens: int = 1024
    groq_max_prompt_tokens: int = 4500
    groq_internal_tpm: int = 6400
    groq_max_retries: int = 1
    groq_retry_base_seconds: float = 0.01
    groq_retry_max_wait_seconds: float = 5


def _settings(**overrides) -> FakeSettings:
    return FakeSettings(**overrides)


def _patch_client(monkeypatch, completions, client_options=None):
    client_options = client_options if client_options is not None else {}

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            client_options.update(kwargs)
            self.chat = SimpleNamespace(completions=completions)

        async def close(self):
            return None

    monkeypatch.setattr(answer_generator, "AsyncOpenAI", FakeAsyncOpenAI)
    return client_options


def _generate(*args):
    return asyncio.run(answer_generator.generate_answer(*args))


def _rate_limit_error(headers=None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return APIStatusError("provider throttled", response=response, body=None)


def test_generate_answer_reserves_prompt_and_max_completion_tokens(monkeypatch):
    completions = FakeCompletions()
    options = _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()
    sources = [{"id": 1, "text": "first passage"}]

    answer, source_ids = _generate(
        "What happened?", sources, _settings(), limiter
    )

    expected_prompt_tokens = answer_generator.estimate_prompt_tokens(
        "What happened?", sources
    )
    assert answer == "Supported answer."
    assert source_ids == [1]
    assert limiter.reservations == [
        {
            "reservation_id": "reservation-1",
            "tokens": expected_prompt_tokens + 1024,
        }
    ]
    assert limiter.finished == [("reservation-1", 50)]
    assert options["base_url"] == "https://api.groq.com/openai/v1"
    assert options["max_retries"] == 0
    assert completions.requests[0]["model"] == "test-model"
    assert completions.requests[0]["max_tokens"] == 1024
    assert completions.requests[0]["response_format"] == {"type": "json_object"}
    request_content = json.loads(completions.requests[0]["messages"][1]["content"])
    assert request_content["sources"] == sources


def test_history_is_in_the_same_prompt_and_limiter_reservation(monkeypatch):
    completions = FakeCompletions()
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()
    history = [
        {"question": "Solar?", "answer": "Earlier solar response."},
        {"question": "Wind?", "answer": "Earlier wind response."},
    ]

    answer, source_ids = _generate(
        "What is the difference between them?",
        [{"id": 1, "text": "Current evidence."}],
        _settings(),
        limiter,
        history,
        "conversation-test-id",
    )

    prompt_tokens = answer_generator.estimate_prompt_tokens(
        "What is the difference between them?",
        [{"id": 1, "text": "Current evidence."}],
        history,
    )
    request_content = json.loads(completions.requests[0]["messages"][1]["content"])
    assert answer == "Supported answer."
    assert source_ids == [1]
    assert request_content["history"] == history
    assert limiter.reservations[0]["tokens"] == prompt_tokens + 1024
    assert len(completions.requests) == 1


def test_history_that_exceeds_prompt_limit_is_rejected_before_groq(monkeypatch):
    completions = FakeCompletions()
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()
    history = [{"question": "prior", "answer": "x" * 1000}]

    with pytest.raises(answer_generator.AnswerGenerationError):
        _generate(
            "Question?",
            [{"id": 1, "text": "Current evidence."}],
            _settings(groq_max_prompt_tokens=500),
            limiter,
            history,
        )

    assert limiter.reservations == []
    assert completions.requests == []


def test_prompt_limit_rejects_before_reserving_or_calling_groq(monkeypatch):
    completions = FakeCompletions()
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()

    with pytest.raises(answer_generator.AnswerGenerationError):
        _generate(
            "Question?",
            [{"id": 1, "text": "x" * 1000}],
            _settings(groq_max_prompt_tokens=200),
            limiter,
        )

    assert limiter.reservations == []
    assert completions.requests == []


def test_admission_rejection_happens_before_calling_groq(monkeypatch):
    completions = FakeCompletions()
    _patch_client(monkeypatch, completions)

    class RejectingLimiter(FakeLimiter):
        def reserve_groq_request(self, token_count, cancellation_event=None):
            _ = token_count
            _ = cancellation_event
            raise GroqAdmissionError("token_budget", 1)

    with pytest.raises(GroqAdmissionError):
        _generate(
            "Question?",
            [{"id": 1, "text": "source"}],
            _settings(),
            RejectingLimiter(),
        )

    assert completions.requests == []


def test_provider_429_respects_retry_after_and_retries_once(monkeypatch):
    completions = FakeCompletions(
        responses=[_rate_limit_error({"Retry-After": "2"})]
    )
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()
    sleeps = []
    async def record_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(answer_generator, "_wait_before_retry", record_sleep)
    answer, source_ids = _generate(
        "Question?", [{"id": 1, "text": "source"}], _settings(), limiter
    )

    assert (answer, source_ids) == ("Supported answer.", [1])
    assert len(completions.requests) == 2
    assert sleeps == [2.0]
    assert len(limiter.reservations) == 2
    assert limiter.finished == [
        ("reservation-1", None),
        ("reservation-2", 50),
    ]


def test_provider_429_does_not_retry_beyond_bounded_retry_after(monkeypatch):
    completions = FakeCompletions(
        responses=[_rate_limit_error({"Retry-After": "60"})]
    )
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()

    with pytest.raises(GroqProviderRateLimitError) as raised:
        _generate(
            "Question?", [{"id": 1, "text": "source"}], _settings(), limiter
        )

    assert raised.value.retry_after_seconds == 60
    assert len(completions.requests) == 1
    assert limiter.finished == [("reservation-1", None)]


def test_provider_reset_header_parses_compound_duration():
    assert answer_generator._header_retry_after(
        {
            "X-RateLimit-Remaining-Requests": "0",
            "X-RateLimit-Reset-Requests": "1m2.5s",
        }
    ) == 62.5
    assert answer_generator._header_retry_after(
        {
            "X-RateLimit-Remaining-Requests": "900",
            "X-RateLimit-Remaining-Tokens": "0",
            "X-RateLimit-Reset-Requests": "1h",
            "X-RateLimit-Reset-Tokens": "7.66s",
        }
    ) == 7.66


def test_timeout_is_not_retried_and_reservation_is_released(monkeypatch):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    completions = FakeCompletions(responses=[APITimeoutError(request=request)])
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()

    with pytest.raises(answer_generator.AnswerGenerationError, match="timed out"):
        _generate(
            "Question?", [{"id": 1, "text": "source"}], _settings(), limiter
        )

    assert len(completions.requests) == 1
    assert limiter.finished == [("reservation-1", None)]


def test_cancelling_in_flight_async_request_releases_its_reservation(monkeypatch):
    completions = FakeCompletions()
    started = asyncio.Event()

    async def wait_until_cancelled(**kwargs):
        completions.requests.append(kwargs)
        started.set()
        await asyncio.Future()

    completions.create = wait_until_cancelled
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()

    async def cancel_request():
        task = asyncio.create_task(
            answer_generator.generate_answer(
                "Question?", [{"id": 1, "text": "source"}], _settings(), limiter
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_request())

    assert limiter.finished == [("reservation-1", None)]


def test_logs_do_not_include_credentials_prompts_or_source_text(monkeypatch, caplog):
    secret = "test-key-not-for-logs"
    question = "private query string"
    source_text = "private document passage"
    completions = FakeCompletions(responses=[_rate_limit_error()])
    _patch_client(monkeypatch, completions)
    limiter = FakeLimiter()
    async def no_wait(_delay):
        _ = _delay
        return None

    monkeypatch.setattr(answer_generator, "_wait_before_retry", no_wait)

    with caplog.at_level(logging.INFO), pytest.raises(GroqProviderRateLimitError):
        _generate(
            question,
            [{"id": 1, "text": source_text}],
            _settings(groq_max_retries=0),
            limiter,
        )
    logs = caplog.text
    assert secret not in logs
    assert question not in logs
    assert source_text not in logs
