import pytest

from services.document_processor import (
    DocumentProcessingError,
    _process_csv,
)


def test_csv_chunks_receive_unique_document_wide_indexes(monkeypatch):
    from services.document_processor import settings

    monkeypatch.setattr(settings, "pdf_chunk_size_bytes", 12)
    monkeypatch.setattr(settings, "pdf_chunk_overlap_bytes", 2)

    result = _process_csv(b"id,value\n1,first record\n2,second record")

    indices = [chunk["chunk_index"] for chunk in result["chunks"]]
    assert indices == list(range(len(indices)))
    assert len(indices) > 2


def test_document_chunk_limit_applies_across_csv_rows(monkeypatch):
    from services.document_processor import settings

    monkeypatch.setattr(settings, "pdf_chunk_size_bytes", 12)
    monkeypatch.setattr(settings, "pdf_chunk_overlap_bytes", 2)
    monkeypatch.setattr(settings, "pdf_max_chunks", 2)

    with pytest.raises(DocumentProcessingError, match="chunk limit"):
        _process_csv(b"id,value\n1,first record\n2,second record")
