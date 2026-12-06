"""Jina embeddings with bounded batches and a shared rate limiter."""

import atexit
import logging
import math
import random
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Protocol

import httpx
from starlette.concurrency import run_in_threadpool

from core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = settings.embedding_dimensions
EMBEDDING_ENDPOINT = "https://api.jina.ai/v1/embeddings"
TASKS = {"retrieval.query", "retrieval.passage"}
TASK_PREFIX_TOKEN_ESTIMATE = 16


class SharedRateLimiter(Protocol):
    def reserve_embedding_request(self, token_count: int) -> str: ...

    def update_embedding_reservation(
        self, reservation_id: str, actual_tokens: int
    ) -> None: ...


class EmbeddingError(RuntimeError):
    """A provider error with a safe classification for API/status handling."""

    def __init__(
        self,
        message: str,
        category: str = "provider",
        retry_after_seconds: float | None = None,
    ):
        super().__init__(message)
        self.category = category
        self.retry_after_seconds = retry_after_seconds


BatchComplete = Callable[[list[int], list[list[float]], int], None]
BatchFailed = Callable[[list[int], str, int], None]

_client: httpx.Client | None = None
_client_lock = threading.Lock()


def _get_http_client() -> httpx.Client:
    global _client
    api_key = settings.jina_api_key.strip()
    if not api_key:
        raise EmbeddingError("Jina credentials are not configured", "authentication")
    with _client_lock:
        if _client is None:
            _client = httpx.Client(
                timeout=httpx.Timeout(settings.embedding_timeout_seconds),
                headers={"Authorization": f"Bearer {api_key}"},
            )
        return _client


def _close_http_client() -> None:
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
            _client = None


atexit.register(_close_http_client)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.encode("utf-8")) + TASK_PREFIX_TOKEN_ESTIMATE)


def _token_batches(
    texts: list[str],
) -> list[tuple[list[int], list[str], int]]:
    token_budget = (
        settings.embedding_token_budget_per_minute or settings.embedding_max_tpm
    )
    if settings.embedding_max_rpm is None or settings.embedding_max_tpm is None:
        raise EmbeddingError(
            "Set JINA_EMBEDDING_MAX_RPM and JINA_EMBEDDING_MAX_TPM "
            "from the Jina account dashboard",
            "configuration",
        )
    if token_budget is None:
        raise EmbeddingError("Jina token budget is not configured", "configuration")
    if token_budget > settings.embedding_max_tpm:
        raise EmbeddingError(
            "Jina token budget exceeds the configured account limit", "configuration"
        )

    token_counts = [_estimate_tokens(text) for text in texts]
    preferred_batch_size = settings.embedding_batch_size
    max_items = settings.embedding_max_batch_size
    batches: list[tuple[list[int], list[str], int]] = []
    start = 0
    while start < len(texts):
        lookahead_end = min(start + max_items, len(texts))
        largest_input = max(token_counts[start:lookahead_end])
        token_limited_batch_size = token_budget // largest_input
        batch_limit = min(
            max_items,
            max(preferred_batch_size, token_limited_batch_size),
        )
        indices: list[int] = []
        batch_tokens = 0
        for index in range(start, min(start + batch_limit, len(texts))):
            token_count = token_counts[index]
            if token_count > token_budget:
                raise EmbeddingError(
                    "One input exceeds the configured Jina request token budget",
                    "invalid_input",
                )
            if indices and (
                len(indices) >= batch_limit
                or batch_tokens + token_count > token_budget
            ):
                break
            indices.append(index)
            batch_tokens += token_count
        if not indices:
            raise EmbeddingError("Unable to create a safe Jina batch", "invalid_input")
        batches.append(
            (indices, [texts[index] for index in indices], batch_tokens)
        )
        start = indices[-1] + 1
    return batches


def _retry_after_seconds(headers: Any) -> float | None:
    value = headers.get("Retry-After") or headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return None


def _classify_http_error(response: httpx.Response) -> EmbeddingError:
    status = response.status_code
    try:
        body = response.json()
    except ValueError:
        body = {}
    code = str(body.get("code", "")) if isinstance(body, dict) else ""

    if status == 401:
        return EmbeddingError("Jina authentication failed", "authentication")
    if status in (402, 403):
        return EmbeddingError("Jina account access is unavailable", "access")
    if status == 429:
        return EmbeddingError(
            "Jina rate limit reached",
            "rate_limit",
            _retry_after_seconds(response.headers),
        )
    if code == "INPUT_MODEL_NOT_FOUND" or status == 404:
        return EmbeddingError("Jina rejected the configured model", "invalid_model")
    if status in (400, 413, 422):
        return EmbeddingError("Jina rejected the embedding input", "invalid_input")
    if status in (408, 504):
        return EmbeddingError("Jina request timed out", "timeout")
    if status >= 500:
        return EmbeddingError("Jina service is temporarily unavailable", "provider_outage")
    return EmbeddingError("Jina embedding request failed", "provider")


def _parse_response(
    payload: Any, expected_count: int, estimated_tokens: int
) -> tuple[list[list[float]], int]:
    if not isinstance(payload, dict):
        raise EmbeddingError("Jina returned an invalid response", "invalid_response")
    if payload.get("model") != settings.jina_embedding_model:
        raise EmbeddingError("Jina returned an unexpected model", "invalid_response")
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise EmbeddingError("Jina returned an incomplete embedding batch", "invalid_response")

    ordered: dict[int, list[float]] = {}
    for item in data:
        if not isinstance(item, dict):
            raise EmbeddingError("Jina returned an invalid embedding item", "invalid_response")
        index = item.get("index")
        vector = item.get("embedding")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= expected_count
            or index in ordered
            or not isinstance(vector, list)
        ):
            raise EmbeddingError("Jina returned invalid embedding ordering", "invalid_response")
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise EmbeddingError(
                "Jina returned a vector with an unexpected dimension",
                "invalid_dimension",
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in vector
        ):
            raise EmbeddingError("Jina returned non-numeric vector values", "invalid_response")
        ordered[index] = [float(value) for value in vector]

    if set(ordered) != set(range(expected_count)):
        raise EmbeddingError("Jina returned invalid embedding ordering", "invalid_response")
    usage = payload.get("usage")
    actual_tokens = estimated_tokens
    if isinstance(usage, dict):
        usage_tokens = usage.get("total_tokens")
        if isinstance(usage_tokens, int) and not isinstance(usage_tokens, bool):
            actual_tokens = max(0, usage_tokens)
    return [ordered[index] for index in range(expected_count)], actual_tokens


def _request_payload(
    texts: list[str], task: str
) -> dict[str, Any]:
    return {
        "model": settings.jina_embedding_model,
        "task": task,
        "input": texts,
        "dimensions": EMBEDDING_DIMENSIONS,
        "normalized": True,
        "embedding_type": "float",
        "truncate": False,
    }


def _embed_batch(
    client: httpx.Client,
    texts: list[str],
    task: str,
    estimated_tokens: int,
    rate_limiter: SharedRateLimiter,
    timings: dict[str, float] | None = None,
) -> tuple[list[list[float]], int]:
    retries = settings.embedding_max_retries
    for attempt in range(retries + 1):
        wait_started = time.perf_counter()
        try:
            reservation_id = rate_limiter.reserve_embedding_request(estimated_tokens)
        except Exception as exc:
            raise EmbeddingError(
                "Shared Jina rate limiter is unavailable", "rate_limiter"
            ) from exc
        provider_wait_ms = (time.perf_counter() - wait_started) * 1000
        if timings is not None:
            timings["provider_wait_ms"] = (
                timings.get("provider_wait_ms", 0.0) + provider_wait_ms
            )
        request_started = time.perf_counter()
        try:
            response = client.post(
                EMBEDDING_ENDPOINT,
                json=_request_payload(texts, task),
            )
        except httpx.TimeoutException as exc:
            error = EmbeddingError("Jina request timed out", "timeout")
        except httpx.TransportError as exc:
            error = EmbeddingError(
                "Jina network connection failed", "network"
            )
        else:
            request_ms = (time.perf_counter() - request_started) * 1000
            if response.is_error:
                error = _classify_http_error(response)
            else:
                try:
                    payload = response.json()
                    vectors, actual_tokens = _parse_response(
                        payload, len(texts), estimated_tokens
                    )
                except EmbeddingError:
                    if timings is not None:
                        timings["api_request_ms"] = (
                            timings.get("api_request_ms", 0.0) + request_ms
                        )
                    raise
                except ValueError as exc:
                    if timings is not None:
                        timings["api_request_ms"] = (
                            timings.get("api_request_ms", 0.0) + request_ms
                        )
                    raise EmbeddingError(
                        "Jina returned an invalid response", "invalid_response"
                    ) from exc
                try:
                    rate_limiter.update_embedding_reservation(
                        reservation_id, actual_tokens
                    )
                except Exception as exc:
                    raise EmbeddingError(
                        "Could not update the shared Jina rate reservation",
                        "rate_limiter",
                    ) from exc
                logger.info(
                    "Jina embedding batch completed",
                    extra={
                        "provider": "jina",
                        "model": settings.jina_embedding_model,
                        "task": task,
                        "batch_items": len(texts),
                        "estimated_tokens": estimated_tokens,
                        "actual_tokens": actual_tokens,
                        "provider_wait_ms": round(provider_wait_ms, 2),
                        "api_request_ms": round(request_ms, 2),
                    },
                )
                if timings is not None:
                    timings["api_request_ms"] = (
                        timings.get("api_request_ms", 0.0) + request_ms
                    )
                return vectors, actual_tokens

        request_ms = (time.perf_counter() - request_started) * 1000
        if timings is not None:
            timings["api_request_ms"] = (
                timings.get("api_request_ms", 0.0) + request_ms
            )
        retryable = error.category in {
            "rate_limit",
            "timeout",
            "network",
            "provider_outage",
        }
        logger.warning(
            "Jina embedding request failed",
            extra={
                "provider": "jina",
                "category": error.category,
                "attempt": attempt + 1,
                "provider_wait_ms": round(provider_wait_ms, 2),
                "api_request_ms": round(request_ms, 2),
            },
        )
        if not retryable or attempt >= retries:
            raise error
        backoff = min(60.0, 2**attempt) * random.uniform(0.75, 1.25)
        time.sleep(max(error.retry_after_seconds or 0.0, backoff))

    raise EmbeddingError("Jina retries were exhausted", "provider_outage")


def embed_texts(
    texts: list[str],
    rate_limiter: SharedRateLimiter,
    on_batch_complete: BatchComplete | None = None,
    on_batch_failure: BatchFailed | None = None,
    task: str = "retrieval.passage",
) -> list[list[float]]:
    """Embed unique texts; persist completed batches through the supplied callback."""
    if not texts:
        return []
    if task not in TASKS:
        raise EmbeddingError("Unsupported Jina retrieval task", "configuration")
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Jina input must be non-empty text", "invalid_input")
        if len(text.encode("utf-8")) > settings.embedding_max_input_bytes:
            raise EmbeddingError(
                "Text exceeds JINA_EMBEDDING_MAX_INPUT_BYTES; input was not truncated",
                "invalid_input",
            )

    embedding_started = time.perf_counter()
    preparation_started = time.perf_counter()
    unique_texts: list[str] = []
    unique_positions: dict[str, int] = {}
    original_to_unique: list[int] = []
    for text in texts:
        unique_index = unique_positions.get(text)
        if unique_index is None:
            unique_index = len(unique_texts)
            unique_positions[text] = unique_index
            unique_texts.append(text)
        original_to_unique.append(unique_index)
    batches = _token_batches(unique_texts)
    local_prepare_ms = (time.perf_counter() - preparation_started) * 1000
    logger.info(
        "Jina embedding inputs prepared",
        extra={
            "provider": "jina",
            "model": settings.jina_embedding_model,
            "input_count": len(texts),
            "unique_input_count": len(unique_texts),
            "batch_count": len(batches),
            "local_prepare_ms": round(local_prepare_ms, 2),
        },
    )

    vectors_by_unique_index: dict[int, list[float]] = {}
    provider_timings = {"provider_wait_ms": 0.0, "api_request_ms": 0.0}
    batch_callback_ms = 0.0
    actual_tokens_total = 0
    completed_batch_count = 0
    outcome = "failed"
    try:
        client = _get_http_client()
        for indices, batch, estimated_tokens in batches:
            batch_timings: dict[str, float] = {}
            try:
                batch_vectors, actual_tokens = _embed_batch(
                    client,
                    batch,
                    task,
                    estimated_tokens,
                    rate_limiter,
                    batch_timings,
                )
            except EmbeddingError as exc:
                if on_batch_failure is not None:
                    original_indices = [
                        index
                        for index, unique_index in enumerate(original_to_unique)
                        if unique_index in indices
                    ]
                    on_batch_failure(original_indices, exc.category, estimated_tokens)
                raise
            finally:
                for name, duration in batch_timings.items():
                    provider_timings[name] += duration

            actual_tokens_total += actual_tokens
            for index, vector in zip(indices, batch_vectors):
                vectors_by_unique_index[index] = vector
            if on_batch_complete is not None:
                original_indices = [
                    index
                    for index, unique_index in enumerate(original_to_unique)
                    if unique_index in vectors_by_unique_index and unique_index in indices
                ]
                callback_vectors = [
                    vectors_by_unique_index[original_to_unique[index]]
                    for index in original_indices
                ]
                callback_started = time.perf_counter()
                try:
                    on_batch_complete(original_indices, callback_vectors, actual_tokens)
                finally:
                    batch_callback_ms += (
                        time.perf_counter() - callback_started
                    ) * 1000
            completed_batch_count += 1

        outcome = "completed"
        return [vectors_by_unique_index[index] for index in original_to_unique]
    finally:
        logger.info(
            "Jina embedding stage finished",
            extra={
                "provider": "jina",
                "model": settings.jina_embedding_model,
                "task": task,
                "outcome": outcome,
                "input_count": len(texts),
                "unique_input_count": len(unique_texts),
                "batch_count": len(batches),
                "completed_batch_count": completed_batch_count,
                "estimated_tokens": sum(batch[2] for batch in batches),
                "actual_tokens": actual_tokens_total,
                "local_prepare_ms": round(local_prepare_ms, 2),
                "provider_wait_ms": round(
                    provider_timings["provider_wait_ms"], 2
                ),
                "api_request_ms": round(provider_timings["api_request_ms"], 2),
                "batch_callback_ms": round(batch_callback_ms, 2),
                "embedding_stage_ms": round(
                    (time.perf_counter() - embedding_started) * 1000, 2
                ),
            },
        )


async def embed_texts_async(
    texts: list[str],
    rate_limiter: SharedRateLimiter,
    on_batch_complete: BatchComplete | None = None,
    on_batch_failure: BatchFailed | None = None,
    task: str = "retrieval.passage",
) -> list[list[float]]:
    """Run rate-limit waits and HTTP requests off the event loop."""
    return await run_in_threadpool(
        embed_texts, texts, rate_limiter, on_batch_complete, on_batch_failure, task
    )
