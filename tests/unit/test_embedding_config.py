import pytest
from pydantic import ValidationError

from core.config import Settings


def _settings(**overrides):
    values = {
        "NEO4J_URI": "neo4j+s://example.invalid",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "placeholder",
        "GROQ_API_KEY": "placeholder",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_jina_model_uses_configured_free_tier_quota_with_safety_buffer():
    settings = _settings()

    assert settings.jina_embedding_model == "jina-embeddings-v5-text-small"
    assert settings.embedding_dimensions == 1024
    assert settings.embedding_max_rpm == 100
    assert settings.embedding_max_tpm == 100_000
    assert settings.embedding_token_budget_per_minute == 90_000


def test_jina_quota_values_can_be_overridden_and_budget_cannot_exceed_tpm():
    settings = _settings(
        JINA_EMBEDDING_MAX_RPM=50,
        JINA_EMBEDDING_MAX_TPM=50_000,
        JINA_EMBEDDING_TOKEN_BUDGET_PER_MINUTE=45_000,
    )
    assert settings.embedding_max_rpm == 50
    assert settings.embedding_max_tpm == 50_000

    with pytest.raises(ValidationError, match="cannot exceed JINA_EMBEDDING_MAX_TPM"):
        _settings(
            JINA_EMBEDDING_MAX_TPM=50_000,
            JINA_EMBEDDING_TOKEN_BUDGET_PER_MINUTE=50_001,
        )


def test_jina_model_and_chunk_size_are_validated():
    with pytest.raises(ValidationError, match="not a supported Jina v5 model"):
        _settings(JINA_EMBEDDING_MODEL="unknown-model")

    with pytest.raises(ValidationError, match="cannot exceed JINA_EMBEDDING_MAX_INPUT_BYTES"):
        _settings(JINA_EMBEDDING_MAX_INPUT_BYTES=1000, PDF_CHUNK_SIZE_BYTES=1001)


def test_embedding_batch_defaults_use_larger_jina_batches():
    settings = _settings()

    assert settings.embedding_batch_size == 64
    assert settings.embedding_max_batch_size == 128


def test_document_processing_defaults_support_larger_pdfs():
    settings = _settings()

    assert settings.pdf_max_pages == 150
    assert settings.pdf_max_chunks == 200


def test_groq_chat_defaults_to_a_current_production_model():
    settings = _settings()

    assert settings.groq_chat_model == "openai/gpt-oss-20b"
    assert settings.groq_provider_rpm == 30
    assert settings.groq_provider_tpm == 8000
    assert settings.groq_internal_rpm == 24
    assert settings.groq_internal_tpm == 6400
    assert settings.groq_max_prompt_tokens == 4500
    assert settings.groq_max_completion_tokens == 1024


def test_groq_budgets_are_configurable_and_prompt_plus_output_must_fit():
    settings = _settings(
        GROQ_PROVIDER_RPM=40,
        GROQ_PROVIDER_TPM=10_000,
        GROQ_RPM_SAFETY_MARGIN_PERCENT=25,
        GROQ_TPM_SAFETY_MARGIN_PERCENT=20,
        GROQ_MAX_PROMPT_TOKENS=6000,
        GROQ_MAX_COMPLETION_TOKENS=2000,
    )

    assert settings.groq_internal_rpm == 30
    assert settings.groq_internal_tpm == 8000

    with pytest.raises(ValidationError, match="must fit within the internal TPM budget"):
        _settings(
            GROQ_MAX_PROMPT_TOKENS=6000,
            GROQ_MAX_COMPLETION_TOKENS=2000,
        )

