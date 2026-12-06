from pathlib import Path
import uuid

from core.config import get_settings


class StorageError(RuntimeError):
    pass


def _root() -> Path:
    settings = get_settings()
    root = Path(settings.storage_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def persist_original(filename: str, data: bytes) -> str:
    root = _root()
    safe_name = Path(filename or "upload").name
    suffix = Path(safe_name).suffix.lower()
    key = f"documents/{uuid.uuid4().hex}{suffix}"
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes(data)
    except Exception as exc:
        raise StorageError("Could not persist uploaded file") from exc
    if not path.is_file() or path.stat().st_size != len(data):
        raise StorageError("Persisted file verification failed")
    return key


def read_original(storage_key: str) -> bytes:
    path = _root() / storage_key
    if not path.is_file():
        raise StorageError("Original file is missing")
    return path.read_bytes()


def delete_original(storage_key: str) -> None:
    path = _root() / storage_key
    if path.is_file():
        path.unlink()
