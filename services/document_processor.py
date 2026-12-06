import csv
import io
import json
import logging
from typing import Callable

from PIL import Image
import pytesseract

from core.config import get_settings
from services.pdf_processor import PDFProcessingError, byte_chunk_ranges, process_pdf

logger = logging.getLogger(__name__)
settings = get_settings()


class DocumentProcessingError(RuntimeError):
    pass


def validate_and_process(
    filename: str,
    content_type: str,
    data: bytes,
    stage_callback: Callable[[str], None] | None = None,
) -> dict:
    if len(data) > settings.max_upload_bytes:
        raise DocumentProcessingError(
            f"File too large; limit is {settings.max_upload_bytes} bytes"
        )
    if not data:
        raise DocumentProcessingError("File is empty")

    name = (filename or "").lower()
    if stage_callback:
        stage_callback("extracting_text")
    if name.endswith(".pdf") or content_type == "application/pdf":
        return _process_pdf(data, filename, stage_callback)
    if name.endswith(".docx") or content_type in (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ):
        return _process_docx(data)
    if name.endswith((".png", ".jpg", ".jpeg")) or content_type in ("image/png", "image/jpeg"):
        return _process_image(data)
    if name.endswith(".csv") or content_type == "text/csv":
        return _process_csv(data)
    if name.endswith(".json") or content_type == "application/json":
        return _process_json(data)
    if name.endswith(".xlsx") or content_type in (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ):
        return _process_xlsx(data)
    raise DocumentProcessingError("Unsupported file type")


def _chunks(text: str, location_type: str, location_label: str, page: int | None = None) -> list[dict]:
    if not text.strip():
        return []
    chunks = []
    for index, (start, end) in enumerate(
        byte_chunk_ranges(
            text,
            settings.pdf_chunk_size_bytes,
            settings.pdf_chunk_overlap_bytes,
        )
    ):
        chunks.append({
            "chunk_index": index,
            "text": text[start:end].strip(),
            "location_type": location_type,
            "location_label": location_label,
            "page_number": page,
        })
        if len(chunks) > settings.pdf_max_chunks:
            raise DocumentProcessingError(
                f"Extracted content exceeds the chunk limit of {settings.pdf_max_chunks}"
            )
    return chunks


def _append_chunks(target: list[dict], additions: list[dict]) -> None:
    for chunk in additions:
        chunk["chunk_index"] = len(target)
        target.append(chunk)
        if len(target) > settings.pdf_max_chunks:
            raise DocumentProcessingError(
                f"Extracted content exceeds the chunk limit of {settings.pdf_max_chunks}"
            )


def _process_pdf(
    data: bytes,
    filename: str,
    stage_callback: Callable[[str], None] | None = None,
) -> dict:
    try:
        result = process_pdf(data, filename, "", stage_callback)
        chunks = [{
            "chunk_index": i,
            "text": c["text"],
            "location_type": "page",
            "location_label": f"Page {c.get('page_number', 1)}",
            "page_number": c.get("page_number", 1),
            "section_heading": c.get("section_heading"),
        } for i, c in enumerate(result["chunks"])]
        return {
            "file_type": "pdf",
            "num_pages": result["num_pages"],
            "ocr_status": "processed" if result["ocr_page_count"] else "not_needed",
            "chunks": chunks,
            "errors": [],
        }
    except PDFProcessingError as exc:
        raise DocumentProcessingError(str(exc)) from exc


def _process_docx(data: bytes) -> dict:
    try:
        from docx import Document
        document = Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentProcessingError("Corrupt or unsupported DOCX file") from exc

    sections = []
    for index, paragraph in enumerate(document.paragraphs, start=1):
        if paragraph.text.strip():
            sections.append((f"Paragraph {index}", paragraph.text.strip()))
    chunks = []
    for label, text in sections:
        _append_chunks(chunks, _chunks(text, "section", label))
    if not chunks:
        raise DocumentProcessingError("DOCX contains no extractable text")
    return {"file_type": "docx", "num_pages": 0, "ocr_status": None, "chunks": chunks, "errors": []}


def _process_image(data: bytes) -> dict:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        width, height = image.size
        if width * height > settings.max_image_pixels:
            raise DocumentProcessingError("Image dimensions exceed the configured pixel limit")
        text = pytesseract.image_to_string(image, lang=settings.pdf_ocr_lang).strip()
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError("Corrupt or unsupported image file") from exc
    if not text:
        raise DocumentProcessingError("OCR found no readable text in the image")
    return {
        "file_type": "image",
        "num_pages": 1,
        "ocr_status": "processed",
        "chunks": _chunks(text, "image", "Image"),
        "errors": [],
    }


def _process_csv(data: bytes) -> dict:
    try:
        text = data.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise DocumentProcessingError("CSV has no header row")
        rows = list(reader)
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError("Corrupt or unsupported CSV file") from exc
    if len(rows) > settings.max_dataset_rows:
        raise DocumentProcessingError(f"CSV exceeds the row limit of {settings.max_dataset_rows}")
    chunks = []
    for row_number, row in enumerate(rows, start=2):
        record_text = json.dumps(dict(row), ensure_ascii=False)
        _append_chunks(
            chunks, _chunks(record_text, "row", f"CSV row {row_number}", None)
        )
    if not chunks:
        raise DocumentProcessingError("CSV contains no data records")
    return {"file_type": "csv", "num_pages": 0, "ocr_status": None, "chunks": chunks, "errors": []}


def _process_json(data: bytes) -> dict:
    try:
        value = json.loads(data.decode("utf-8-sig"))
    except Exception as exc:
        raise DocumentProcessingError("Corrupt or invalid JSON file") from exc
    records = value if isinstance(value, list) else [value]
    if len(records) > settings.max_dataset_rows:
        raise DocumentProcessingError(f"JSON exceeds the row limit of {settings.max_dataset_rows}")
    chunks = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, (dict, list)):
            raise DocumentProcessingError(f"JSON record {index} must be an object or array")
        record_text = json.dumps(record, ensure_ascii=False)
        _append_chunks(
            chunks, _chunks(record_text, "record", f"JSON record {index}", None)
        )
    if not chunks:
        raise DocumentProcessingError("JSON contains no records")
    return {"file_type": "json", "num_pages": 0, "ocr_status": None, "chunks": chunks, "errors": []}


def _process_xlsx(data: bytes) -> dict:
    try:
        from openpyxl import load_workbook
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise DocumentProcessingError("Corrupt or unsupported XLSX file") from exc

    chunks = []
    row_count = 0
    for sheet in workbook.worksheets:
        rows = sheet.iter_rows(values_only=True)
        try:
            headers = [str(v) if v is not None else "" for v in next(rows)]
        except StopIteration:
            continue
        for row_number, values in enumerate(rows, start=2):
            row_count += 1
            if row_count > settings.max_dataset_rows:
                raise DocumentProcessingError(
                    f"XLSX exceeds the row limit of {settings.max_dataset_rows}"
                )
            record = {headers[i]: values[i] if i < len(values) else None for i in range(len(headers))}
            record_text = json.dumps(record, ensure_ascii=False, default=str)
            _append_chunks(
                chunks,
                _chunks(record_text, "sheet_row", f"{sheet.title} row {row_number}", None),
            )
    workbook.close()
    if not chunks:
        raise DocumentProcessingError("XLSX contains no data records")
    return {"file_type": "xlsx", "num_pages": 0, "ocr_status": None, "chunks": chunks, "errors": []}
