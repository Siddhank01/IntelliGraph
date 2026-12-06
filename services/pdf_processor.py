"""PDF processing service."""

import io
import logging
import re
import time
import unicodedata
from bisect import bisect_left, bisect_right
from typing import Callable, List, Tuple

import pytesseract
from pdf2image import convert_from_bytes
from pypdf import PdfReader

from core.config import get_settings
settings = get_settings()
logger = logging.getLogger(__name__)

PDF_MAX_BYTES = settings.pdf_max_bytes
PDF_MAX_PAGES = settings.pdf_max_pages
PDF_MAX_CHARS = settings.pdf_max_chars
PDF_MAX_CHUNKS = settings.pdf_max_chunks
PDF_CHUNK_SIZE = settings.pdf_chunk_size
PDF_CHUNK_OVERLAP = settings.pdf_chunk_overlap
PDF_CHUNK_SIZE_BYTES = settings.pdf_chunk_size_bytes
PDF_CHUNK_OVERLAP_BYTES = settings.pdf_chunk_overlap_bytes
PDF_OCR_ENABLED = settings.pdf_ocr_enabled
PDF_OCR_DPI = settings.pdf_ocr_dpi
PDF_OCR_LANG = settings.pdf_ocr_lang
PDF_OCR_MAX_PAGES = settings.pdf_ocr_max_pages


class PDFProcessingError(RuntimeError):
    pass


class PDFTooLarge(PDFProcessingError):
    pass


class PDFTooManyPages(PDFProcessingError):
    pass


class PDFEncrypted(PDFProcessingError):
    pass


class PDFCorrupt(PDFProcessingError):
    pass


class PDFScanned(PDFProcessingError):
    pass


def _check_size(file_bytes: bytes) -> None:
    if len(file_bytes) > PDF_MAX_BYTES:
        raise PDFTooLarge(
            f"PDF file size ({len(file_bytes)} bytes) exceeds the limit of "
            f"{PDF_MAX_BYTES} bytes"
        )


def _check_encrypted(reader: PdfReader) -> None:
    if reader.is_encrypted:
        raise PDFEncrypted("PDF is encrypted and cannot be read")


def _check_pages(reader: PdfReader) -> None:
    num_pages = len(reader.pages)
    if num_pages > PDF_MAX_PAGES:
        raise PDFTooManyPages(
            f"PDF has {num_pages} pages, exceeding the limit of {PDF_MAX_PAGES}"
        )


def _extract_text_from_page(reader: PdfReader, page_num: int) -> str:
    try:
        return reader.pages[page_num - 1].extract_text(extraction_mode="layout") or ""
    except TypeError:
        try:
            return reader.pages[page_num - 1].extract_text() or ""
        except Exception:
            logger.warning("Native text extraction failed for PDF page %d", page_num)
            return ""
    except Exception:
        logger.warning("Native text extraction failed for PDF page %d", page_num)
        return ""


def extract_text_with_pages(file_bytes: bytes) -> Tuple[int, List[Tuple[int, str]]]:
    _check_size(file_bytes)
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise PDFCorrupt(f"Failed to parse PDF: {exc}") from exc
    _check_encrypted(reader)
    _check_pages(reader)
    page_texts = [
        (page_num, _extract_text_from_page(reader, page_num))
        for page_num in range(1, len(reader.pages) + 1)
    ]
    return len(reader.pages), page_texts


def _detect_scanned_pages(page_texts: List[Tuple[int, str]]) -> List[int]:
    """Detect blank/image pages without sending readable native text to OCR."""
    scanned = []
    for page_num, text in page_texts:
        stripped = text.strip()
        useful_chars = sum(character.isalnum() for character in stripped)
        if not stripped or useful_chars < 20:
            scanned.append(page_num)
    return scanned


def _apply_ocr_to_page(
    file_bytes: bytes, page_num: int, lang: str = PDF_OCR_LANG
) -> str:
    """Apply OCR to a single page of a PDF.

    Converts the page to an image and runs Tesseract OCR.
    Returns the extracted text.
    """
    try:
        images = convert_from_bytes(
            file_bytes,
            first_page=page_num,
            last_page=page_num,
            fmt="png",
            dpi=PDF_OCR_DPI,
        )
        if not images:
            return ""
        img = images[0]
        text = pytesseract.image_to_string(img, lang=lang)
        return text.strip()
    except Exception as e:
        logger.warning("OCR failed for page %s: %s", page_num, e)
        return ""


def detect_and_apply_ocr(
    file_bytes: bytes,
    page_texts: List[Tuple[int, str]],
    max_pages: int = PDF_OCR_MAX_PAGES,
) -> Tuple[List[Tuple[int, str]], int]:
    """Detect scanned pages and apply OCR where needed.

    Returns:
        (updated_page_texts, ocr_page_count) — updated page texts with OCR applied
        to scanned pages, and the count of pages OCR'd.

    Raises:
        PDFProcessingError: If OCR cannot be applied within documented limits.
    """
    if not PDF_OCR_ENABLED:
        return page_texts, 0
    scanned_pages = _detect_scanned_pages(page_texts)
    if not scanned_pages:
        return page_texts, 0

    logger.info("Detected %d scanned pages: %s", len(scanned_pages), scanned_pages)

    ocr_count = 0
    updated = list(page_texts)

    for page_num in scanned_pages:
        if ocr_count >= max_pages:
            logger.warning(
                "OCR limit of %d pages reached; page %d skipped",
                max_pages,
                page_num,
            )
            for i, (pn, _) in enumerate(updated):
                if pn == page_num:
                    updated[i] = (page_num, "")
                    break
            break

        try:
            ocr_text = _apply_ocr_to_page(file_bytes, page_num)
            if ocr_text:
                for i, (pn, _) in enumerate(updated):
                    if pn == page_num:
                        updated[i] = (page_num, ocr_text)
                        ocr_count += 1
                        break
            else:
                for i, (pn, _) in enumerate(updated):
                    if pn == page_num:
                        updated[i] = (page_num, "")
                        break
        except Exception as e:
            logger.error("OCR failed for page %s: %s", page_num, e)
            for i, (pn, _) in enumerate(updated):
                if pn == page_num:
                    updated[i] = (page_num, "")
                    break

    return updated, ocr_count


def _normalize_page_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", text)
    lines: list[str] = []
    blank_count = 0
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+$", "", raw_line)
        if line.strip():
            lines.append(line)
            blank_count = 0
        elif blank_count == 0:
            lines.append("")
            blank_count = 1
    return "\n".join(lines).strip()


def _line_key(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().casefold()


def _looks_like_table_line(line: str) -> bool:
    return (
        line.count("\t") > 0
        or len(re.findall(r" {2,}", line)) >= 1
        or line.count("|") >= 2
    )


def _remove_repeated_headers_footers(
    page_texts: List[Tuple[int, str]],
) -> List[Tuple[int, str]]:
    if len(page_texts) < 2:
        return page_texts

    candidates: dict[str, int] = {}
    for _, text in page_texts:
        lines = [line for line in text.splitlines() if line.strip()]
        boundary_lines = set(lines[:2] + lines[-2:])
        for line in boundary_lines:
            if _looks_like_table_line(line):
                continue
            key = _line_key(line)
            if key and len(key) <= 160:
                candidates[key] = candidates.get(key, 0) + 1
    repeated = {
        key
        for key, count in candidates.items()
        if count >= max(2, int(len(page_texts) * 0.6 + 0.999))
    }
    if not repeated:
        return page_texts

    cleaned: List[Tuple[int, str]] = []
    for page_num, text in page_texts:
        lines = text.splitlines()
        nonempty = [index for index, line in enumerate(lines) if line.strip()]
        boundary = set(nonempty[:2] + nonempty[-2:])
        cleaned.append(
            (
                page_num,
                "\n".join(
                    line
                    for index, line in enumerate(lines)
                    if index not in boundary
                    or _looks_like_table_line(line)
                    or _line_key(line) not in repeated
                ).strip(),
            )
        )
    return cleaned


def _section_headings(text: str) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        candidate = line.strip()
        numbered = re.match(r"^\d+(?:\.\d+)*\.?\s+\S", candidate)
        upper = candidate.isupper() and any(character.isalpha() for character in candidate)
        if candidate and len(candidate) <= 120 and (numbered or upper):
            headings.append((offset, candidate))
        offset += len(line)
    return headings


def byte_chunk_ranges(
    text: str, chunk_size_bytes: int, overlap_bytes: int
) -> list[tuple[int, int]]:
    if not text:
        return []
    if (
        chunk_size_bytes <= 0
        or overlap_bytes < 0
        or overlap_bytes >= chunk_size_bytes
    ):
        raise PDFProcessingError(
            "Text byte overlap must be non-negative and smaller than chunk size"
        )

    byte_offsets = [0]
    for character in text:
        byte_offsets.append(byte_offsets[-1] + len(character.encode("utf-8")))

    ranges: list[tuple[int, int]] = []
    char_start = 0
    while char_start < len(text):
        byte_limit = byte_offsets[char_start] + chunk_size_bytes
        char_end = max(char_start + 1, bisect_right(byte_offsets, byte_limit) - 1)
        char_end = min(char_end, len(text))
        if char_end < len(text):
            last_space = text.rfind(" ", char_start, char_end)
            last_newline = text.rfind("\n", char_start, char_end)
            boundary = max(last_space, last_newline)
            if (
                boundary > char_start
                and byte_offsets[boundary + 1] - byte_offsets[char_start]
                > overlap_bytes
            ):
                char_end = boundary + 1
        ranges.append((char_start, char_end))
        if char_end >= len(text):
            break
        next_byte = byte_offsets[char_end] - overlap_bytes
        next_start = bisect_left(byte_offsets, next_byte)
        if next_start <= char_start or next_start >= char_end:
            raise PDFProcessingError("Text byte chunking failed to make progress")
        char_start = next_start
    return ranges


def _chunk_page_by_bytes(
    text: str,
    page_num: int,
    doc_id: str,
    chunk_size_bytes: int,
    overlap_bytes: int,
    first_chunk_index: int,
) -> List[dict]:
    if not text.strip():
        return []
    headings = _section_headings(text)
    chunks: List[dict] = []
    ranges = byte_chunk_ranges(text, chunk_size_bytes, overlap_bytes)
    for char_start, char_end in ranges:
        chunk_value = text[char_start:char_end].strip()
        if chunk_value:
            heading = next(
                (value for offset, value in reversed(headings) if offset <= char_start),
                None,
            )
            chunks.append(
                {
                    "chunk_index": first_chunk_index + len(chunks),
                    "page_number": page_num,
                    "text": chunk_value,
                    "doc_id": doc_id,
                    "section_heading": heading,
                }
            )
        if len(chunks) > PDF_MAX_CHUNKS:
            raise PDFProcessingError(
                f"PDF page exceeds the chunk limit of {PDF_MAX_CHUNKS}"
            )
    return chunks


def chunk_text(
    text: str,
    chunk_size: int = PDF_CHUNK_SIZE,
    chunk_overlap: int = PDF_CHUNK_OVERLAP,
    doc_id: str = "",
    page_numbers: List[int] | None = None,
) -> List[dict]:
    """Chunk text with configurable size and overlap while preserving doc_id, page number, and chunk order.

    Chunks are generated by sliding window over the text. Each chunk preserves:
    - The document ID (doc_id)
    - The page number(s) the chunk spans
    - The chunk index (order)
    - The raw text

    Returns a list of dicts with keys: chunk_index, page_number, text, doc_id.
    """
    if not text or not text.strip():
        return []

    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise PDFProcessingError(
            "PDF chunk overlap must be non-negative and smaller than chunk size"
        )

    total_chars = len(text)
    if total_chars <= chunk_size:
        page_num = page_numbers[0] if page_numbers else 1
        return [
            {
                "chunk_index": 0,
                "page_number": page_num,
                "text": text.strip(),
                "doc_id": doc_id,
            }
        ]

    chunks: List[dict] = []
    start = 0
    chunk_idx = 0
    initial_page = page_numbers[0] if page_numbers else 1

    while start < total_chars:
        end = start + chunk_size
        if end > total_chars:
            end = total_chars

        chunk_text = text[start:end].strip()
        chunks.append(
            {
                "chunk_index": chunk_idx,
                "page_number": initial_page,
                "text": chunk_text,
                "doc_id": doc_id,
            }
        )

        if len(chunks) > PDF_MAX_CHUNKS:
            raise PDFProcessingError(
                f"PDF page exceeds the chunk limit of {PDF_MAX_CHUNKS}"
            )
        if end >= total_chars:
            break

        start = end - chunk_overlap
        if start < 0:
            start = 0
        chunk_idx += 1

        if chunk_idx > total_chars + 1:
            logger.warning(
                "Chunk loop safeguard triggered; stopping at %d chunks", chunk_idx
            )
            break

    return chunks


def process_pdf(
    file_bytes: bytes,
    original_filename: str,
    storage_key: str,
    stage_callback: Callable[[str], None] | None = None,
) -> dict:
    """Full PDF processing pipeline.

    Steps:
    1. Validate size, encryption, and page count.
    2. Extract text with page numbers.
    3. Detect scanned pages and apply OCR.
    4. Chunk all page text (including OCR results).
    5. Return a processing result dict.

    The caller is responsible for idempotency (checking if a document already
    exists before re-processing) and storing chunks in the DB/job queue.

    Returns:
        dict with keys: num_pages, ocr_page_count, chunks, errors (if any).

    Raises:
        PDFProcessingError: If any step fails with a documented reason.
    """
    start_time = time.time()

    _check_size(file_bytes)

    try:
        if stage_callback:
            stage_callback("extracting_text")
        num_pages, page_texts = extract_text_with_pages(file_bytes)
    except PDFProcessingError:
        raise
    except Exception as e:
        logger.error("Unexpected error extracting text: %s", e)
        raise PDFProcessingError(f"Failed to extract text from PDF: {e}")

    page_texts = [
        (page_num, _normalize_page_text(text)) for page_num, text in page_texts
    ]
    scanned_pages = _detect_scanned_pages(page_texts)
    if scanned_pages and PDF_OCR_ENABLED and stage_callback:
        stage_callback("ocr_processing")
    page_texts, ocr_page_count = detect_and_apply_ocr(file_bytes, page_texts)
    page_texts = [
        (page_num, _normalize_page_text(text)) for page_num, text in page_texts
    ]
    page_texts = _remove_repeated_headers_footers(page_texts)
    extracted_chars = sum(len(text) for _, text in page_texts)
    if extracted_chars > PDF_MAX_CHARS:
        raise PDFProcessingError(
            f"PDF contains {extracted_chars} extracted characters, exceeding "
            f"the limit of {PDF_MAX_CHARS}"
        )

    # Build a mapping of page_num -> accumulated text
    page_text_map: dict[int, str] = {}
    for page_num, text in page_texts:
        if page_num in page_text_map:
            page_text_map[page_num] += "\n\n" + text
        else:
            page_text_map[page_num] = text

    if stage_callback:
        stage_callback("chunking")
    all_chunks: List[dict] = []
    for page_num in sorted(page_text_map.keys()):
        page_text = page_text_map[page_num]
        chunks = _chunk_page_by_bytes(
            text=page_text,
            page_num=page_num,
            doc_id=storage_key,
            chunk_size_bytes=PDF_CHUNK_SIZE_BYTES,
            overlap_bytes=PDF_CHUNK_OVERLAP_BYTES,
            first_chunk_index=len(all_chunks),
        )
        all_chunks.extend(chunks)
        if len(all_chunks) > PDF_MAX_CHUNKS:
            raise PDFProcessingError(
                f"PDF exceeds the total chunk limit of {PDF_MAX_CHUNKS}"
            )
    if not all_chunks:
        raise PDFProcessingError("PDF contains no extractable text")

    elapsed = time.time() - start_time
    logger.info(
        "PDF processed: %s pages, %d chunks (OCR: %d), elapsed %.2fs",
        num_pages,
        len(all_chunks),
        ocr_page_count,
        elapsed,
    )

    return {
        "num_pages": num_pages,
        "ocr_page_count": ocr_page_count,
        "chunks": all_chunks,
        "storage_key": storage_key,
        "original_filename": original_filename,
        "processing_time_seconds": elapsed,
    }