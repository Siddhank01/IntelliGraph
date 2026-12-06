import asyncio
import logging
import mimetypes
import re
import time
import uuid
from datetime import datetime
from typing import Any, List, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from core.config import get_settings
from db.conversations import ConversationNotFoundError, ConversationStore
from db.neo4j import Neo4jGraph
from services.answer_generator import (
    AnswerGenerationError,
    estimate_history_tokens,
    estimate_prompt_tokens,
    generate_answer,
)
from services.document_processor import DocumentProcessingError, validate_and_process
from services.embedder import EmbeddingError, embed_texts_async
from services.groq_rate_limiter import (
    GroqAdmissionError,
    GroqLimiterUnavailableError,
    GroqProviderRateLimitError,
)
from services.storage import (
    StorageError,
    delete_original,
    persist_original,
    read_original,
)

router = APIRouter()
settings = get_settings()
logger = logging.getLogger(__name__)

EMBEDDING_FAILURE_MESSAGES = {
    "authentication": "Jina credentials are missing or invalid. Configure JINA_API_KEY.",
    "access": "The Jina account does not have access to the configured model.",
    "invalid_model": "The configured Jina model is invalid or unavailable to this account.",
    "invalid_input": "Jina rejected an embedding input; review the configured input size and model limits.",
    "invalid_dimension": "Jina returned vectors with an unexpected dimension.",
    "configuration": "Jina embedding configuration is incomplete or invalid.",
    "rate_limiter": "The shared embedding rate limiter is unavailable; check Neo4j and quota configuration.",
}
MISSING_JINA_KEY_MESSAGE = (
    "Jina API credentials are not configured. Set JINA_API_KEY in the backend "
    "environment and restart the API before resuming."
)


class HealthLive(BaseModel):
    status: str = "alive"


class HealthReady(BaseModel):
    status: str = "ready"


class DocumentUploadResponse(BaseModel):
    document_id: int
    storage_key: str
    original_filename: str
    num_pages: int
    job_id: str
    status: str


class DocumentSummary(BaseModel):
    id: int
    original_filename: str
    storage_key: str
    file_type: str
    num_pages: int
    status: str
    processing_stage: Optional[str] = None
    job_id: Optional[str] = None
    ocr_status: Optional[str] = None
    error_message: Optional[str] = None
    created_at: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: Optional[int] = None
    stage: Optional[str] = None
    error_message: Optional[str] = None
    document_id: Optional[int] = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    docId: Optional[int] = None
    conversation_id: Optional[uuid.UUID] = None


class ConversationCreateRequest(BaseModel):
    docId: Optional[int] = None


class Citation(BaseModel):
    document_id: int
    original_filename: str
    page_number: Optional[int] = None
    chunk_index: int
    location_type: str
    location_label: Optional[str] = None


class ConversationMessage(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    document_id: Optional[int] = None
    citations: List["Citation"] = Field(default_factory=list)
    created_at: datetime


class ConversationResponse(BaseModel):
    id: uuid.UUID
    document_id: Optional[int] = None
    created_at: datetime
    updated_at: datetime
    messages: List[ConversationMessage] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    answer: str
    citations: List[Citation]
    conversation_id: Optional[uuid.UUID] = None


REFERENCE_PATTERN = re.compile(
    r"\b(it|its|they|them|their|both|difference|between|these|those|"
    r"former|latter|that|this)\b",
    re.IGNORECASE,
)
CLARIFICATION_PATTERN = re.compile(
    r"^(?:which|what|who|where|when|could you clarify|can you clarify|"
    r"please clarify|do you mean)\b",
    re.IGNORECASE,
)


def _embedding_failure_message(category: str) -> str:
    return EMBEDDING_FAILURE_MESSAGES.get(
        category, "The Jina embedding provider is temporarily unavailable."
    )


def _document_processing_failure_message(exc: DocumentProcessingError) -> str:
    message = str(exc)
    if re.fullmatch(r"PDF has \d+ pages, exceeding the limit of \d+", message):
        return f"{message}. Increase PDF_MAX_PAGES or split the PDF."
    if re.fullmatch(r"PDF exceeds the total chunk limit of \d+", message):
        return f"{message}. Increase PDF_MAX_CHUNKS or reduce the PDF content."
    return "Processing failed; the original file was retained."


@router.get("/health/live", response_model=HealthLive)
async def health_live():
    return {"status": "alive"}


@router.get("/health/ready", response_model=HealthReady)
async def health_ready(request: Request):
    errors: list[str] = []
    if not settings.jina_api_key.strip():
        errors.append("Jina credentials unavailable")
    conversation_store = getattr(request.app.state, "conversations", None)
    if (
        not conversation_store
        or getattr(request.app.state, "conversation_database_error", True)
    ):
        errors.append("Conversation history unavailable")
    else:
        try:
            await conversation_store.check_ready()
        except Exception:
            errors.append("Conversation history unavailable")
    try:
        graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
        if graph and graph.driver:
            with graph.driver.session(database=graph.database) as session:
                session.run("RETURN 1").single()
        else:
            errors.append("Neo4j unavailable")
    except Exception:
        errors.append("Neo4j unavailable")

    if errors:
        raise HTTPException(status_code=503, detail={"status": "not_ready", "errors": errors})
    return {"status": "ready"}


def _conversation_store(request: Request) -> ConversationStore:
    store = getattr(request.app.state, "conversations", None)
    if store is None:
        raise HTTPException(
            status_code=503, detail="Conversation history is temporarily unavailable."
        )
    return store


def _bounded_history(turns: list[dict[str, str]]) -> list[dict[str, str]]:
    if settings.conversation_history_turns <= 0:
        return []
    bounded: list[dict[str, str]] = []
    for turn in reversed(turns[-settings.conversation_history_turns :]):
        candidate = [turn, *bounded]
        if (
            estimate_history_tokens(candidate)
            > settings.conversation_history_max_tokens
        ):
            break
        bounded = candidate
    return bounded


def _retrieval_query(question: str, history: list[dict[str, str]]) -> str:
    if not REFERENCE_PATTERN.search(question):
        return question
    prior_questions = list(
        dict.fromkeys(turn["question"] for turn in history[-2:])
    )
    if not prior_questions:
        return question
    prefix = "\nEarlier questions for reference resolution: "
    selected_questions: list[str] = []
    for prior_question in reversed(prior_questions):
        candidate_questions = [prior_question, *selected_questions]
        candidate = question + prefix + " | ".join(candidate_questions)
        if len(candidate.encode("utf-8")) > settings.embedding_max_input_bytes:
            break
        selected_questions = candidate_questions
    if not selected_questions:
        return question
    return question + prefix + " | ".join(selected_questions)


def _is_clarification_answer(answer: str) -> bool:
    stripped = answer.strip()
    return (
        len(stripped) <= 300
        and stripped.endswith("?")
        and CLARIFICATION_PATTERN.match(stripped) is not None
    )


async def _persist_exchange(
    store: ConversationStore,
    conversation_id: uuid.UUID,
    question: str,
    answer: str,
    citations: list[Citation],
    document_id: int | None,
) -> None:
    try:
        await store.append_exchange(
            conversation_id,
            question,
            answer,
            [citation.model_dump() for citation in citations],
            document_id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail="Conversation not found."
        ) from exc
    except Exception as exc:
        logger.error(
            "Conversation persistence failed",
            extra={
                "conversation_id": str(conversation_id),
                "error_category": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=503,
            detail="The answer could not be saved. Retry the request.",
        ) from exc


@router.post(
    "/v1/conversations",
    response_model=ConversationResponse,
    status_code=201,
)
async def create_conversation(
    request: Request, payload: ConversationCreateRequest
):
    store = _conversation_store(request)
    try:
        conversation = await store.create_conversation(payload.docId)
    except Exception as exc:
        logger.error(
            "Conversation creation failed (%s)", type(exc).__name__
        )
        raise HTTPException(
            status_code=503, detail="Conversation history is temporarily unavailable."
        ) from exc
    return ConversationResponse(**conversation, messages=[])


@router.get(
    "/v1/conversations/{conversation_id}",
    response_model=ConversationResponse,
)
async def get_conversation(request: Request, conversation_id: uuid.UUID):
    store = _conversation_store(request)
    try:
        conversation = await store.get_conversation(conversation_id)
    except Exception as exc:
        logger.error(
            "Conversation retrieval failed",
            extra={
                "conversation_id": str(conversation_id),
                "error_category": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=503, detail="Conversation history is temporarily unavailable."
        ) from exc
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return ConversationResponse(**conversation)


def _file_type(filename: str, content_type: str) -> str:
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    known_types = {
        "pdf": "pdf",
        "docx": "docx",
        "png": "image",
        "jpg": "image",
        "jpeg": "image",
        "csv": "csv",
        "json": "json",
        "xlsx": "xlsx",
    }
    return known_types.get(suffix, content_type or "unknown")


async def _renew_job_lease(graph: Neo4jGraph, job_id: str, lease_token: str) -> None:
    while True:
        await asyncio.sleep(30)
        try:
            renewed = await run_in_threadpool(
                graph.renew_ingestion_lease, job_id, lease_token
            )
        except Exception:
            logger.warning("Ingestion lease renewal failed for job %s", job_id)
            return
        if not renewed:
            return


async def _run_document_ingestion(
    graph: Neo4jGraph,
    document_id: int,
    job_id: str,
    lease_token: str,
    storage_key: str,
    filename: str,
    content_type: str,
    data: bytes | None = None,
) -> None:
    heartbeat = asyncio.create_task(_renew_job_lease(graph, job_id, lease_token))
    missing_chunks: list[dict[str, Any]] = []
    failed_batches: set[tuple[int, ...]] = set()
    try:
        if not settings.jina_api_key.strip():
            await run_in_threadpool(
                graph.mark_document_paused,
                document_id,
                job_id,
                "paused_configuration",
                MISSING_JINA_KEY_MESSAGE,
                lease_token,
            )
            logger.info(
                "Ingestion paused for document %d (missing Jina credentials)",
                document_id,
            )
            return

        if data is None:
            data = await run_in_threadpool(read_original, storage_key)

        def update_stage(stage: str) -> None:
            graph.set_ingestion_stage(
                document_id, job_id, stage, lease_token=lease_token
            )

        await run_in_threadpool(update_stage, "extracting_text")
        result = await run_in_threadpool(
            validate_and_process, filename, content_type, data, update_stage
        )
        await run_in_threadpool(
            graph.update_document_metadata,
            document_id,
            result["file_type"],
            result["num_pages"],
            result["ocr_status"],
            job_id,
            lease_token,
        )
        await run_in_threadpool(update_stage, "saving_to_neo4j")
        await run_in_threadpool(
            graph.upsert_pending_chunks, document_id, result["chunks"], job_id, lease_token
        )
        missing_chunks = await run_in_threadpool(
            graph.get_chunks_missing_embeddings, document_id
        )
        if not missing_chunks:
            await run_in_threadpool(
                graph.mark_document_processed, document_id, job_id, lease_token
            )
            return

        await run_in_threadpool(update_stage, "generating_embeddings")

        def save_completed_batch(
            indices: list[int], vectors: list[list[float]], tokens: int
        ) -> None:
            records = [
                {
                    "chunk_index": missing_chunks[index]["chunk_index"],
                    "embedding": vector,
                }
                for index, vector in zip(indices, vectors)
            ]
            persistence_started = time.perf_counter()
            graph.set_ingestion_stage(
                document_id, job_id, "saving_to_neo4j", lease_token=lease_token
            )
            graph.store_chunk_embeddings(
                document_id, records, tokens, job_id, lease_token
            )
            logger.info(
                "Embedding batch persisted",
                extra={
                    "provider": "jina",
                    "document_id": document_id,
                    "batch_items": len(records),
                    "persistence_ms": round(
                        (time.perf_counter() - persistence_started) * 1000, 2
                    ),
                },
            )
            graph.set_ingestion_stage(
                document_id,
                job_id,
                "generating_embeddings",
                lease_token=lease_token,
            )

        def record_failed_batch(
            indices: list[int], category: str, tokens: int
        ) -> None:
            chunk_indices = [
                int(missing_chunks[index]["chunk_index"]) for index in indices
            ]
            failed_batches.add(tuple(chunk_indices))
            graph.record_failed_embedding_batch(
                document_id,
                chunk_indices,
                tokens,
                category,
                job_id,
                lease_token,
            )

        await embed_texts_async(
            [chunk["text"] for chunk in missing_chunks],
            graph,
            save_completed_batch,
            record_failed_batch,
            task="retrieval.passage",
        )
        await run_in_threadpool(
            graph.mark_document_processed, document_id, job_id, lease_token
        )
    except EmbeddingError as exc:
        if missing_chunks and not failed_batches:
            try:
                await run_in_threadpool(
                    graph.record_failed_embedding_batch,
                    document_id,
                    [int(chunk["chunk_index"]) for chunk in missing_chunks],
                    0,
                    exc.category,
                    job_id,
                    lease_token,
                )
            except Exception:
                logger.warning("Failed to record embedding failure for document %d", document_id)
        if exc.category in (
            "rate_limit",
            "network",
            "timeout",
            "provider_outage",
        ):
            stage = (
                "paused_rate_limit"
                if exc.category == "rate_limit"
                else "paused_provider"
            )
            message = (
                "Paused due to Jina rate limits. Resume when the next request window is available."
                if exc.category == "rate_limit"
                else "Paused because the embedding provider is temporarily unavailable. Resume to continue."
            )
            await run_in_threadpool(
                graph.mark_document_paused,
                document_id,
                job_id,
                stage,
                message,
                lease_token,
            )
            logger.info("Ingestion paused for document %d (%s)", document_id, exc.category)
        else:
            await run_in_threadpool(
                graph.mark_document_failed,
                document_id,
                job_id,
                lease_token,
                _embedding_failure_message(exc.category),
            )
            logger.warning("Embedding failed for document %d (%s)", document_id, exc.category)
    except DocumentProcessingError as exc:
        error_message = _document_processing_failure_message(exc)
        await run_in_threadpool(
            graph.mark_document_failed,
            document_id,
            job_id,
            lease_token,
            error_message,
        )
        logger.warning(
            "Document extraction failed for document %d: %s",
            document_id,
            error_message,
        )
    except Exception as exc:
        try:
            await run_in_threadpool(
                graph.mark_document_failed, document_id, job_id, lease_token
            )
        except Exception:
            logger.error("Failed to persist ingestion failure for document %d", document_id)
        logger.error(
            "Ingestion failed for document %d (%s)", document_id, type(exc).__name__
        )
    finally:
        heartbeat.cancel()
        try:
            await heartbeat
        except asyncio.CancelledError:
            pass


@router.post("/v1/documents", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    data = await file.read()
    filename = file.filename or "upload"
    if not data:
        raise HTTPException(status_code=400, detail="File is empty")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the upload limit of {settings.max_upload_bytes} bytes",
        )

    graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
    if not graph:
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    try:
        storage_key = await run_in_threadpool(persist_original, filename, data)
    except StorageError as exc:
        raise HTTPException(status_code=500, detail="Persistent storage unavailable") from exc

    job_id = str(uuid.uuid4())
    lease_token = str(uuid.uuid4())
    document_id: int | None = None
    try:
        document_id = await run_in_threadpool(
            graph.create_document,
            storage_key=storage_key,
            original_filename=filename,
            file_type=_file_type(filename, file.content_type or ""),
            file_size_bytes=len(data),
            num_pages=0,
            ocr_status=None,
            job_id=job_id,
        )
        claimed = await run_in_threadpool(
            graph.claim_ingestion_job, job_id, lease_token
        )
        if not claimed:
            raise RuntimeError("Unable to claim the new ingestion job")
    except Exception as exc:
        logger.error("Could not create ingestion job (%s)", type(exc).__name__)
        if document_id is not None:
            try:
                await run_in_threadpool(
                    graph.set_ingestion_stage,
                    document_id,
                    job_id,
                    "failed",
                    "failed",
                )
            except Exception:
                logger.warning("Could not persist job creation failure")
        else:
            try:
                await run_in_threadpool(delete_original, storage_key)
            except StorageError:
                logger.warning("Could not remove original after job creation failed")
        raise HTTPException(status_code=503, detail="Could not create ingestion job") from exc

    background_tasks.add_task(
        _run_document_ingestion,
        graph,
        document_id,
        job_id,
        lease_token,
        storage_key,
        filename,
        file.content_type or "",
        data,
    )

    return DocumentUploadResponse(
        document_id=document_id,
        storage_key=storage_key,
        original_filename=filename,
        num_pages=0,
        job_id=job_id,
        status="uploaded",
    )


@router.get("/v1/documents", response_model=List[DocumentSummary])
async def list_documents(request: Request):
    try:
        graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
        if not graph:
            raise RuntimeError("Neo4j unavailable")
        rows = graph.list_documents()
        return [DocumentSummary(**row) for row in rows]
    except Exception as exc:
        logger.warning("Document listing failed because Neo4j is unavailable")
        raise HTTPException(
            status_code=503,
            detail="Database unavailable. Document listing requires Neo4j.",
        ) from exc


@router.get("/v1/documents/{document_id}", response_model=DocumentSummary)
async def get_document(request: Request, document_id: int):
    graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
    if not graph:
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    document = graph.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentSummary(**document)


@router.delete("/v1/documents/{document_id}", status_code=204)
async def delete_document(request: Request, document_id: int):
    graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
    if not graph:
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    document = graph.delete_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    delete_original(document["storage_key"])


@router.post(
    "/v1/documents/{document_id}/reindex",
    response_model=JobStatusResponse,
    status_code=202,
)
async def reindex_document(
    request: Request,
    document_id: int,
    background_tasks: BackgroundTasks,
):
    graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
    if not graph:
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    document = await run_in_threadpool(graph.get_document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if document["status"] != "processed":
        raise HTTPException(
            status_code=409, detail="Only completed documents can be re-embedded"
        )
    job_id = await run_in_threadpool(graph.create_reindex_job, document_id)
    if job_id is None:
        raise HTTPException(status_code=409, detail="A reindex job is already active")
    lease_token = str(uuid.uuid4())
    claimed = await run_in_threadpool(
        graph.claim_ingestion_job, job_id, lease_token
    )
    if not claimed:
        raise HTTPException(status_code=409, detail="Could not claim reindex job")
    content_type = mimetypes.guess_type(document["original_filename"])[0] or ""
    background_tasks.add_task(
        _run_document_ingestion,
        graph,
        document_id,
        job_id,
        lease_token,
        document["storage_key"],
        document["original_filename"],
        content_type,
    )
    return JobStatusResponse(
        job_id=job_id,
        status="processing",
        progress=None,
        stage="resuming",
        document_id=document_id,
    )


@router.get("/v1/ingestions/{job_id}", response_model=JobStatusResponse)
async def ingestion_status(request: Request, job_id: str):
    graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
    if not graph:
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    row = graph.get_job(job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        job_id=row["job_id"],
        status=row["status"],
        progress=row["progress"],
        error_message=row["error_message"],
        document_id=row["document_id"],
    )


@router.post(
    "/v1/ingestions/{job_id}/resume",
    response_model=JobStatusResponse,
    status_code=202,
)
async def resume_ingestion(
    request: Request,
    job_id: str,
    background_tasks: BackgroundTasks,
):
    graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
    if not graph:
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    row = await run_in_threadpool(graph.get_job, job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if row["status"] == "completed":
        return JobStatusResponse(**row)
    if not settings.jina_api_key.strip():
        raise HTTPException(status_code=503, detail=MISSING_JINA_KEY_MESSAGE)
    document = await run_in_threadpool(graph.get_document, row["document_id"])
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    lease_token = str(uuid.uuid4())
    claimed = await run_in_threadpool(
        graph.claim_ingestion_job, job_id, lease_token
    )
    if not claimed:
        raise HTTPException(
            status_code=409,
            detail="This ingestion is still active. Retry after its current request window.",
        )
    content_type = mimetypes.guess_type(document["original_filename"])[0] or ""
    background_tasks.add_task(
        _run_document_ingestion,
        graph,
        int(document["id"]),
        job_id,
        lease_token,
        document["storage_key"],
        document["original_filename"],
        content_type,
    )
    return JobStatusResponse(
        job_id=job_id,
        status="processing",
        progress=None,
        stage="resuming",
        document_id=int(document["id"]),
    )


@router.post("/v1/query", response_model=AnswerResponse)
async def query_documents(request: Request, payload: QueryRequest):
    graph: Optional[Neo4jGraph] = getattr(request.app.state, "neo4j", None)
    if not graph:
        raise HTTPException(status_code=503, detail="Neo4j unavailable")
    store = _conversation_store(request)

    try:
        if payload.conversation_id is None:
            conversation = await store.create_conversation(payload.docId)
        else:
            conversation = await store.get_conversation(
                payload.conversation_id, message_limit=0
            )
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Conversation lookup failed",
            extra={
                "conversation_id": (
                    str(payload.conversation_id)
                    if payload.conversation_id
                    else None
                ),
                "error_category": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=503, detail="Conversation history is temporarily unavailable."
        ) from exc

    conversation_id = conversation["id"]
    stored_document_id = conversation.get("document_id")
    if (
        stored_document_id is not None
        and payload.docId is not None
        and payload.docId != stored_document_id
    ):
        raise HTTPException(
            status_code=409,
            detail="This conversation is associated with a different document.",
        )
    document_id = (
        payload.docId if payload.docId is not None else stored_document_id
    )
    try:
        history = _bounded_history(
            await store.get_recent_turns(
                conversation_id, settings.conversation_history_turns
            )
        )
    except Exception as exc:
        logger.error(
            "Conversation history load failed",
            extra={
                "conversation_id": str(conversation_id),
                "error_category": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=503, detail="Conversation history is temporarily unavailable."
        ) from exc

    retrieval_started = time.perf_counter()
    try:
        vector = (
            await embed_texts_async(
                [_retrieval_query(payload.question, history)],
                graph,
                task="retrieval.query",
            )
        )[0]
        rows = graph.vector_search(
            vector,
            limit=min(settings.query_top_k_chunks, 20),
            document_id=document_id,
        )
    except EmbeddingError as exc:
        logger.warning(
            "Conversation embedding failed",
            extra={
                "conversation_id": str(conversation_id),
                "history_turns": len(history),
                "retrieval_duration_ms": round(
                    (time.perf_counter() - retrieval_started) * 1000, 2
                ),
                "error_category": exc.category,
            },
        )
        status_code = 429 if exc.category == "rate_limit" else 503
        message = (
            "Jina rate limit reached. Retry the query after the next request window."
            if exc.category == "rate_limit"
            else _embedding_failure_message(exc.category)
        )
        raise HTTPException(status_code=status_code, detail=message) from exc
    except Exception as exc:
        logger.error(
            "Query retrieval failed",
            extra={
                "conversation_id": str(conversation_id),
                "history_turns": len(history),
                "retrieval_duration_ms": round(
                    (time.perf_counter() - retrieval_started) * 1000, 2
                ),
                "error_category": type(exc).__name__,
            },
        )
        raise HTTPException(status_code=503, detail="Query retrieval is unavailable") from exc
    retrieval_duration_ms = round(
        (time.perf_counter() - retrieval_started) * 1000, 2
    )

    sources: list[dict[str, Any]] = []
    citations_by_source_id: dict[int, Citation] = {}
    seen_passages: set[str] = set()
    context_exceeded = False
    for row in rows:
        if len(sources) >= settings.groq_max_context_sources:
            break
        chunk = row["chunk"]
        document = row["document"]
        text = str(chunk["text"])
        if not text.strip():
            continue
        normalized_text = " ".join(text.split()).casefold()
        if normalized_text in seen_passages:
            continue
        source_id = len(sources) + 1
        candidate = {"id": source_id, "text": text}
        if (
            estimate_prompt_tokens(
                payload.question, [*sources, candidate], history
            )
            > settings.groq_max_prompt_tokens
        ):
            context_exceeded = True
            continue
        sources.append(candidate)
        seen_passages.add(normalized_text)
        citations_by_source_id[source_id] = Citation(
            document_id=int(document["id"]),
            original_filename=document["original_filename"],
            page_number=chunk.get("page_number"),
            chunk_index=int(chunk["chunk_index"]),
            location_type=chunk["location_type"],
            location_label=chunk.get("location_label"),
        )
    if not sources:
        if context_exceeded:
            logger.warning(
                "Groq request rejected",
                extra={
                    "provider": "groq",
                    "event": "rejected",
                    "error_category": "context_limit",
                    "conversation_id": str(conversation_id),
                    "history_turns": len(history),
                    "estimated_input_tokens": estimate_prompt_tokens(
                        payload.question, sources, history
                    ),
                    "retrieval_duration_ms": retrieval_duration_ms,
                },
            )
            raise HTTPException(
                status_code=413,
                detail=(
                    "Retrieved context exceeds the configured answer limits. "
                    "Narrow the question or select fewer documents."
                ),
            )
        answer = "No answer found."
        citations: list[Citation] = []
        await _persist_exchange(
            store,
            conversation_id,
            payload.question,
            answer,
            citations,
            document_id,
        )
        logger.info(
            "Conversation query completed",
            extra={
                "conversation_id": str(conversation_id),
                "history_turns": len(history),
                "estimated_input_tokens": estimate_prompt_tokens(
                    payload.question, [], history
                ),
                "retrieval_duration_ms": retrieval_duration_ms,
                "model_request_duration_ms": 0,
                "error_category": None,
            },
        )
        return AnswerResponse(
            answer=answer,
            citations=citations,
            conversation_id=conversation_id,
        )

    model_started = time.perf_counter()
    try:
        answer, selected_source_ids = await generate_answer(
            payload.question,
            sources,
            settings,
            graph,
            history=history,
            conversation_id=str(conversation_id),
        )
    except GroqAdmissionError as exc:
        logger.warning(
            "Conversation model request rejected",
            extra={
                "conversation_id": str(conversation_id),
                "history_turns": len(history),
                "estimated_input_tokens": estimate_prompt_tokens(
                    payload.question, sources, history
                ),
                "retrieval_duration_ms": retrieval_duration_ms,
                "model_request_duration_ms": round(
                    (time.perf_counter() - model_started) * 1000, 2
                ),
                "error_category": exc.category,
            },
        )
        if exc.category == "token_budget":
            raise HTTPException(
                status_code=413,
                detail="The request exceeds the configured answer limits.",
            ) from exc
        raise HTTPException(
            status_code=429,
            detail="The answer service is busy. Retry the request shortly.",
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc
    except GroqProviderRateLimitError as exc:
        logger.warning(
            "Conversation model request rate-limited",
            extra={
                "conversation_id": str(conversation_id),
                "history_turns": len(history),
                "estimated_input_tokens": estimate_prompt_tokens(
                    payload.question, sources, history
                ),
                "retrieval_duration_ms": retrieval_duration_ms,
                "model_request_duration_ms": round(
                    (time.perf_counter() - model_started) * 1000, 2
                ),
                "error_category": "provider_429",
            },
        )
        raise HTTPException(
            status_code=429,
            detail=(
                "The answer service is temporarily rate-limited. "
                "Retry after the indicated interval."
            ),
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc
    except GroqLimiterUnavailableError as exc:
        logger.error(
            "Conversation model admission failed",
            extra={
                "conversation_id": str(conversation_id),
                "history_turns": len(history),
                "estimated_input_tokens": estimate_prompt_tokens(
                    payload.question, sources, history
                ),
                "retrieval_duration_ms": retrieval_duration_ms,
                "model_request_duration_ms": round(
                    (time.perf_counter() - model_started) * 1000, 2
                ),
                "error_category": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=503,
            detail="Answer generation is temporarily unavailable.",
        ) from exc
    except AnswerGenerationError as exc:
        logger.error(
            "Conversation model request failed",
            extra={
                "conversation_id": str(conversation_id),
                "history_turns": len(history),
                "estimated_input_tokens": estimate_prompt_tokens(
                    payload.question, sources, history
                ),
                "retrieval_duration_ms": retrieval_duration_ms,
                "model_request_duration_ms": round(
                    (time.perf_counter() - model_started) * 1000, 2
                ),
                "error_category": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=503,
            detail="Answer generation is temporarily unavailable.",
        ) from exc

    model_request_duration_ms = round(
        (time.perf_counter() - model_started) * 1000, 2
    )
    citations = [
        citations_by_source_id[source_id]
        for source_id in selected_source_ids
        if source_id in citations_by_source_id
    ]
    if _is_clarification_answer(answer):
        citations = []
    elif not citations:
        answer = "No answer found."

    await _persist_exchange(
        store,
        conversation_id,
        payload.question,
        answer,
        citations,
        document_id,
    )
    logger.info(
        "Conversation query completed",
        extra={
            "conversation_id": str(conversation_id),
            "history_turns": len(history),
            "estimated_input_tokens": estimate_prompt_tokens(
                payload.question, sources, history
            ),
            "retrieval_duration_ms": retrieval_duration_ms,
            "model_request_duration_ms": model_request_duration_ms,
            "error_category": None,
        },
    )
    return AnswerResponse(
        answer=answer,
        citations=citations,
        conversation_id=conversation_id,
    )
