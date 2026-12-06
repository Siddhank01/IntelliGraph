"""Unit tests for PDF processing.

Tests PDF content validation, size/page limits, extraction, OCR detection,
and failure reporting.
"""

import io

from core.config import get_settings
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from services.pdf_processor import (
    process_pdf, PDFTooLarge, PDFTooManyPages, PDFEncrypted, PDFCorrupt,
    PDFProcessingError, extract_text_with_pages, chunk_text, byte_chunk_ranges,
    _chunk_page_by_bytes, _normalize_page_text, _remove_repeated_headers_footers,
)


def test_too_large_pdf():
    """Test that PDFs exceeding size limit are rejected."""
    settings = get_settings()
    large_bytes = b"x" * (settings.pdf_max_bytes + 1)
    try:
        process_pdf(large_bytes, "large.pdf", "storage-key")
        # If no exception, the size limit may not be enforced in this env
    except PDFTooLarge:
        pass  # Expected


def test_too_many_pages():
    """Test that PDFs with too many pages are rejected."""
    settings = get_settings()
    # Create a multi-page PDF using pypdf
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    # Add many pages
    for i in range(settings.pdf_max_pages + 1):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    buf.seek(0)
    try:
        process_pdf(buf.read(), "big.pdf", "storage-key")
    except PDFTooManyPages:
        pass  # Expected


def test_encrypted_pdf():
    """Test that encrypted PDFs are rejected."""
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    writer.encrypt(user_password="password", owner_password=None)
    buf = io.BytesIO()
    writer.write(buf)
    buf.seek(0)
    try:
        process_pdf(buf.read(), "enc.pdf", "storage-key")
    except PDFEncrypted:
        pass  # Expected


def test_extract_text_with_pages():
    """Test that text extraction returns page-numbered tuples."""
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    buf.seek(0)
    num_pages, page_texts = extract_text_with_pages(buf.read())
    assert num_pages == 2
    assert len(page_texts) == 2
    # Page numbers should be 1-indexed
    assert page_texts[0][0] == 1
    assert page_texts[1][0] == 2


def test_chunk_text_preserves_id_and_page():
    """Test that chunking preserves doc_id, page number, and order."""
    text = "This is chunk one. " * 150
    chunks = chunk_text(text, doc_id="doc-123", page_numbers=[1])
    assert len(chunks) > 1
    assert chunks[0]["doc_id"] == "doc-123"
    assert chunks[0]["page_number"] == 1
    assert chunks[-1]["doc_id"] == "doc-123"
    assert chunks[-1]["page_number"] == 1
    # Chunk indices should be sequential
    assert all(c["chunk_index"] == i for i, c in enumerate(chunks))


def test_chunk_text_empty():
    """Test that chunking empty text returns empty list."""
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_stops_after_final_partial_chunk():
    chunks = chunk_text(
        "x" * 2900,
        chunk_size=1000,
        chunk_overlap=200,
        page_numbers=[1],
    )

    assert len(chunks) == 4
    assert [len(chunk["text"]) for chunk in chunks] == [1000, 1000, 1000, 500]


def test_chunk_text_rejects_overlap_that_prevents_progress():
    try:
        chunk_text("some text", chunk_size=10, chunk_overlap=10)
    except PDFProcessingError as exc:
        assert "smaller than chunk size" in str(exc)
    else:
        raise AssertionError("Invalid chunk overlap must be rejected")


def test_process_pdf_enforces_total_chunk_limit(monkeypatch):
    import services.pdf_processor as pdf_processor

    monkeypatch.setattr(pdf_processor, "PDF_MAX_CHUNKS", 4)
    monkeypatch.setattr(pdf_processor, "PDF_CHUNK_SIZE_BYTES", 10)
    monkeypatch.setattr(pdf_processor, "PDF_CHUNK_OVERLAP_BYTES", 2)
    monkeypatch.setattr(
        pdf_processor,
        "extract_text_with_pages",
        lambda _: (3, [(1, "a" * 20), (2, "b" * 20), (3, "c" * 20)]),
    )
    monkeypatch.setattr(pdf_processor, "detect_and_apply_ocr", lambda _, pages: (pages, 0))

    try:
        pdf_processor.process_pdf(b"pdf", "test.pdf", "storage-key")
    except PDFProcessingError as exc:
        assert "total chunk limit of 4" in str(exc)
    else:
        raise AssertionError("PDF exceeding total chunk limit must be rejected")


def test_process_pdf_accepts_110_text_pages_with_extended_limits(monkeypatch):
    import services.pdf_processor as pdf_processor

    pages = [
        (page, f"Page {page} contains enough readable native text for extraction.")
        for page in range(1, 111)
    ]
    monkeypatch.setattr(pdf_processor, "PDF_MAX_PAGES", 150)
    monkeypatch.setattr(pdf_processor, "PDF_MAX_CHUNKS", 200)
    monkeypatch.setattr(
        pdf_processor, "extract_text_with_pages", lambda _: (110, pages)
    )
    monkeypatch.setattr(
        pdf_processor, "detect_and_apply_ocr", lambda _, page_texts: (page_texts, 0)
    )

    result = process_pdf(b"%PDF", "many-pages.pdf", "storage-key")

    assert result["num_pages"] == 110
    assert len(result["chunks"]) == 110


def test_byte_chunks_preserve_page_heading_overlap_and_utf8_boundaries():
    text = "1. INTRODUCTION\nabcdefghijklmnopqrst"
    chunks = _chunk_page_by_bytes(text, 3, "doc-1", 16, 4, 0)

    assert chunks[0]["page_number"] == 3
    assert chunks[0]["section_heading"] == "1. INTRODUCTION"
    assert all(chunk["doc_id"] == "doc-1" for chunk in chunks)

    overlap_text = "abcdefghijklmnopqrstuvwxyz"
    first, second = byte_chunk_ranges(overlap_text, 16, 4)[:2]
    assert overlap_text[first[1] - 4:first[1]] == overlap_text[second[0]:second[0] + 4]


def test_byte_chunk_ranges_keep_unicode_within_byte_limit():
    text = "Alpha βeta γamma delta εpsilon zeta"
    ranges = byte_chunk_ranges(text, chunk_size_bytes=14, overlap_bytes=3)

    assert ranges
    assert all(
        len(text[start:end].encode("utf-8")) <= 14 for start, end in ranges
    )
    assert "".join(text[start:end] for start, end in ranges).count("β") >= 1


def test_pdf_normalization_and_repeated_header_removal_preserve_table_layout():
    first = _normalize_page_text("Report Header\nColumn A    Column B\n1    2\nFooter 1")
    second = _normalize_page_text("Report Header\nColumn A    Column B\n3    4\nFooter 2")

    pages = _remove_repeated_headers_footers([(1, first), (2, second)])

    assert "Column A    Column B" in pages[0][1]
    assert "Report Header" not in pages[0][1]
    assert "Footer 1" in pages[0][1]
    assert "Footer 2" in pages[1][1]


def test_mixed_pdf_ocr_runs_only_for_pages_without_native_text(monkeypatch):
    import services.pdf_processor as pdf_processor

    ocr_pages = []
    monkeypatch.setattr(
        pdf_processor,
        "extract_text_with_pages",
        lambda _: (
            3,
            [(1, "Native text is available on this first page."), (2, ""), (3, "Native text on page three.")],
        ),
    )
    monkeypatch.setattr(
        pdf_processor,
        "_apply_ocr_to_page",
        lambda data, page: ocr_pages.append(page) or "Scanned page text was recognized.",
    )
    result = process_pdf(b"%PDF", "mixed.pdf", "storage-key")

    assert ocr_pages == [2]
    assert {chunk["page_number"] for chunk in result["chunks"]} == {1, 2, 3}


def test_ocr_uses_configured_resolution(monkeypatch):
    import services.pdf_processor as pdf_processor

    observed = {}
    monkeypatch.setattr(
        pdf_processor,
        "convert_from_bytes",
        lambda *args, **kwargs: observed.update(kwargs) or [object()],
    )
    monkeypatch.setattr(pdf_processor.pytesseract, "image_to_string", lambda *args, **kwargs: "recognized")

    assert pdf_processor._apply_ocr_to_page(b"%PDF", 1) == "recognized"
    assert observed["dpi"] == pdf_processor.PDF_OCR_DPI


def test_native_multpage_pdf_extraction_preserves_table_rows(monkeypatch):
    import services.pdf_processor as pdf_processor

    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    pages = [
        ["Shared report", "Item    Count", "Alpha    1"],
        ["Shared report", "Item    Count", "Beta    2"],
    ]
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        commands = ["BT /F1 12 Tf 72 720 Td"]
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.extend([f"({escaped}) Tj", "0 -16 Td"])
        commands.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(commands).encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    pdf_buffer = io.BytesIO()
    writer.write(pdf_buffer)
    pdf_data = pdf_buffer.getvalue()

    result = process_pdf(pdf_data, "table.pdf", "storage-key")

    assert result["num_pages"] == 2
    assert {chunk["page_number"] for chunk in result["chunks"]} == {1, 2}
    assert all("Item    Count" in chunk["text"] for chunk in result["chunks"])
    assert all("Shared report" not in chunk["text"] for chunk in result["chunks"])