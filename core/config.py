"""Application configuration with Pydantic-settings validation.

Loads settings from environment variables (refer to .env.example).
Fails fast if required secrets are missing; never prints secret values.
"""

from __future__ import annotations

from typing import Optional

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings

JINA_MODEL_CONTEXT_TOKENS = {
    "jina-embeddings-v5-text-small": 32_768,
    "jina-embeddings-v5-text-nano": 8_192,
    "jina-embeddings-v5-omni-small": 32_768,
    "jina-embeddings-v5-omni-nano": 8_192,
}


class Settings(BaseSettings):
    """Root settings object — all env vars referenced here must have entries."""

    # Application
    app_name: str = Field(default="production-graphrag", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_debug: bool = Field(default=True, alias="APP_DEBUG")
    app_port: int = Field(default=8000, alias="APP_PORT")
    api_v1_str: str = Field(default="/v1", alias="API_V1_STR")

    # Neo4j
    neo4j_uri: str = Field(alias="NEO4J_URI")
    neo4j_user: str = Field(
        validation_alias=AliasChoices("NEO4J_USER", "NEO4J_USERNAME")
    )
    neo4j_password: str = Field(alias="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", alias="NEO4J_DATABASE")
    conversation_database_url: str = Field(
        default="", alias="CONVERSATION_DATABASE_URL"
    )

    # Groq (LLM only - not for embeddings)
    groq_api_key: str = Field(alias="GROQ_API_KEY")
    groq_chat_model: str = Field(
        default="openai/gpt-oss-20b", alias="GROQ_CHAT_MODEL"
    )
    groq_provider_rpm: int = Field(default=30, gt=0, alias="GROQ_PROVIDER_RPM")
    groq_provider_tpm: int = Field(default=8000, gt=0, alias="GROQ_PROVIDER_TPM")
    groq_rpm_safety_margin_percent: int = Field(
        default=20, ge=0, lt=100, alias="GROQ_RPM_SAFETY_MARGIN_PERCENT"
    )
    groq_tpm_safety_margin_percent: int = Field(
        default=20, ge=0, lt=100, alias="GROQ_TPM_SAFETY_MARGIN_PERCENT"
    )
    groq_rate_window_seconds: int = Field(
        default=60, gt=0, alias="GROQ_RATE_WINDOW_SECONDS"
    )
    groq_max_concurrent_requests: int = Field(
        default=4, gt=0, alias="GROQ_MAX_CONCURRENT_REQUESTS"
    )
    groq_max_queued_requests: int = Field(
        default=16, gt=0, alias="GROQ_MAX_QUEUED_REQUESTS"
    )
    groq_queue_wait_timeout_seconds: int = Field(
        default=10, gt=0, alias="GROQ_QUEUE_WAIT_TIMEOUT_SECONDS"
    )
    groq_reservation_lease_seconds: int = Field(
        default=120, gt=0, alias="GROQ_RESERVATION_LEASE_SECONDS"
    )
    groq_max_retries: int = Field(default=1, ge=0, le=3, alias="GROQ_MAX_RETRIES")
    groq_retry_base_seconds: float = Field(
        default=0.5, gt=0, alias="GROQ_RETRY_BASE_SECONDS"
    )
    groq_retry_max_wait_seconds: float = Field(
        default=5, gt=0, alias="GROQ_RETRY_MAX_WAIT_SECONDS"
    )
    groq_max_prompt_tokens: int = Field(
        default=4500, gt=0, alias="GROQ_MAX_PROMPT_TOKENS"
    )
    groq_max_completion_tokens: int = Field(
        default=1024,
        gt=0,
        alias="GROQ_MAX_COMPLETION_TOKENS",
    )
    groq_max_context_sources: int = Field(
        default=5, gt=0, alias="GROQ_MAX_CONTEXT_SOURCES"
    )
    conversation_history_turns: int = Field(
        default=2, ge=0, le=8, alias="CONVERSATION_HISTORY_MAX_TURNS"
    )
    conversation_history_max_tokens: int = Field(
        default=1000, gt=0, alias="CONVERSATION_HISTORY_MAX_TOKENS"
    )

    # Jina embeddings
    jina_api_key: str = Field(default="", alias="JINA_API_KEY")
    jina_embedding_model: str = Field(
        default="jina-embeddings-v5-text-small", alias="JINA_EMBEDDING_MODEL"
    )

    # PDF processing limits
    storage_root: str = Field(default="./storage", alias="STORAGE_ROOT")
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, alias="MAX_UPLOAD_BYTES")
    max_image_pixels: int = Field(default=40_000_000, alias="MAX_IMAGE_PIXELS")
    max_dataset_rows: int = Field(default=100_000, alias="MAX_DATASET_ROWS")
    processing_timeout_seconds: int = Field(default=300, alias="PROCESSING_TIMEOUT_SECONDS")
    pdf_max_bytes: int = Field(default=10 * 1024 * 1024, alias="PDF_MAX_BYTES")
    pdf_max_pages: int = Field(default=150, alias="PDF_MAX_PAGES")
    pdf_max_chars: int = Field(default=500_000, alias="PDF_MAX_CHARS")
    pdf_max_chunks: int = Field(default=200, alias="PDF_MAX_CHUNKS")
    pdf_chunk_size: int = Field(default=1000, alias="PDF_CHUNK_SIZE")
    pdf_chunk_overlap: int = Field(default=200, alias="PDF_CHUNK_OVERLAP")
    pdf_chunk_size_bytes: int = Field(
        default=4000, gt=0, alias="PDF_CHUNK_SIZE_BYTES"
    )
    pdf_chunk_overlap_bytes: int = Field(
        default=600, ge=0, alias="PDF_CHUNK_OVERLAP_BYTES"
    )
    pdf_ocr_enabled: bool = Field(default=True, alias="PDF_OCR_ENABLED")
    pdf_ocr_dpi: int = Field(default=280, ge=250, le=300, alias="PDF_OCR_DPI")
    pdf_ocr_lang: str = Field(
        default="eng",
        validation_alias=AliasChoices("PDF_OCR_LANG", "PDF_OCR_LANGA"),
    )
    pdf_ocr_max_pages: int = Field(default=30, alias="PDF_OCR_MAX_PAGES")

    embedding_dimensions: int = Field(
        default=1024,
        gt=0,
        le=1024,
        alias="JINA_EMBEDDING_DIMENSION",
    )
    embedding_max_input_bytes: int = Field(
        default=6000, gt=0, alias="JINA_EMBEDDING_MAX_INPUT_BYTES"
    )
    embedding_batch_size: int = Field(default=64, gt=0, alias="EMBEDDING_BATCH_SIZE")
    embedding_max_batch_size: int = Field(
        default=128, gt=0, alias="EMBEDDING_MAX_BATCH_SIZE"
    )
    embedding_timeout_seconds: int = Field(default=30, alias="EMBEDDING_TIMEOUT_SECONDS")
    embedding_max_rpm: Optional[int] = Field(
        default=100, gt=0, alias="JINA_EMBEDDING_MAX_RPM"
    )
    embedding_max_tpm: Optional[int] = Field(
        default=100_000, gt=0, alias="JINA_EMBEDDING_MAX_TPM"
    )
    embedding_token_budget_per_minute: Optional[int] = Field(
        default=90_000, gt=0, alias="JINA_EMBEDDING_TOKEN_BUDGET_PER_MINUTE"
    )
    embedding_max_retries: int = Field(
        default=5, ge=0, le=5, alias="EMBEDDING_MAX_RETRIES"
    )

    @model_validator(mode="after")
    def validate_embedding_limits(self) -> "Settings":
        if self.jina_embedding_model not in JINA_MODEL_CONTEXT_TOKENS:
            raise ValueError("JINA_EMBEDDING_MODEL is not a supported Jina v5 model")
        context_tokens = JINA_MODEL_CONTEXT_TOKENS[self.jina_embedding_model]
        if self.embedding_max_input_bytes + 32 > context_tokens:
            raise ValueError(
                "JINA_EMBEDDING_MAX_INPUT_BYTES exceeds the configured model context"
            )
        if self.embedding_batch_size > self.embedding_max_batch_size:
            raise ValueError(
                "EMBEDDING_BATCH_SIZE cannot exceed EMBEDDING_MAX_BATCH_SIZE"
            )
        if self.embedding_token_budget_per_minute > self.embedding_max_tpm:
            raise ValueError(
                "JINA_EMBEDDING_TOKEN_BUDGET_PER_MINUTE cannot exceed "
                "JINA_EMBEDDING_MAX_TPM"
            )
        if self.pdf_chunk_overlap_bytes >= self.pdf_chunk_size_bytes:
            raise ValueError(
                "PDF_CHUNK_OVERLAP_BYTES must be smaller than PDF_CHUNK_SIZE_BYTES"
            )
        if self.pdf_chunk_size_bytes > self.embedding_max_input_bytes:
            raise ValueError(
                "PDF_CHUNK_SIZE_BYTES cannot exceed JINA_EMBEDDING_MAX_INPUT_BYTES"
            )
        if self.groq_internal_rpm < 1 or self.groq_internal_tpm < 1:
            raise ValueError("Groq safety margins must leave a positive internal budget")
        if (
            self.groq_max_prompt_tokens + self.groq_max_completion_tokens
            > self.groq_internal_tpm
        ):
            raise ValueError(
                "Groq prompt and completion token limits must fit within "
                "the internal TPM budget"
            )
        if self.conversation_history_max_tokens > self.groq_max_prompt_tokens:
            raise ValueError(
                "CONVERSATION_HISTORY_MAX_TOKENS cannot exceed "
                "GROQ_MAX_PROMPT_TOKENS"
            )
        if self.groq_reservation_lease_seconds <= self.query_timeout_seconds:
            raise ValueError(
                "GROQ_RESERVATION_LEASE_SECONDS must exceed QUERY_TIMEOUT_SECONDS"
            )
        return self

    @property
    def groq_internal_rpm(self) -> int:
        return (
            self.groq_provider_rpm
            * (100 - self.groq_rpm_safety_margin_percent)
            // 100
        )

    @property
    def groq_internal_tpm(self) -> int:
        return (
            self.groq_provider_tpm
            * (100 - self.groq_tpm_safety_margin_percent)
            // 100
        )

    # Scale considerations (based on Neo4j Aura free tier limits):
    # - Approximately 200k nodes and 400k relationships maximum
    # - Index performance degrades near these limits
    # - Batch operations should be kept under 1000 items per request
    # - Traversal depth should be limited to 3-4 for performance

    # Query settings
    query_top_k_chunks: int = Field(default=20, alias="QUERY_TOP_K_CHUNKS")
    query_traversal_depth: int = Field(default=2, alias="QUERY_TRAVERSAL_DEPTH")
    query_timeout_seconds: int = Field(default=60, alias="QUERY_TIMEOUT_SECONDS")

    # Rate limiting
    rate_limit_per_minute: int = Field(default=60, alias="RATE_LIMIT_PER_MINUTE")
    rate_limit_per_day: int = Field(default=1000, alias="RATE_LIMIT_PER_DAY")

    # Worker settings
    worker_concurrency: int = Field(default=4, alias="WORKER_CONCURRENCY")
    worker_timeout_seconds: int = Field(default=300, alias="WORKER_TIMEOUT_SECONDS")

    # CORS
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS"
    )
    cors_allow_credentials: bool = Field(
        default=True, alias="CORS_ALLOW_CREDENTIALS"
    )
    cors_allow_methods: str = Field(
        default="GET,POST,PUT,DELETE,OPTIONS", alias="CORS_ALLOW_METHODS"
    )
    cors_allow_headers: str = Field(
        default="Authorization,Content-Type", alias="CORS_ALLOW_HEADERS"
    )

    model_config = {
        "env_namespace": "",
        "case_insensitive": True,
        "extra": "ignore",
        "settings_generator": None,
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


settings: Settings | None = None


def get_settings() -> Settings:
    """Return the singleton settings, initializing if needed."""
    global settings
    if settings is None:
        settings = Settings()
    return settings


def init_settings() -> Settings:
    """Explicit initializer for testing or async contexts."""
    global settings
    if settings is None:
        settings = Settings()
    return settings