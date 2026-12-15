"""
Upload validation, streaming multipart parsing, and chunked upload sessions.

Streams incoming bytes directly to disk under `MediaStorage` so large media
files never accumulate in memory.
"""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional

from ..config import UploadSettings, classify_extension, format_bytes, sanitize_extension
from ..store import MediaStorage

_READ_CHUNK_BYTES = 65536
_DISPOSITION_NAME_RE = re.compile(r'name="([^"]*)"')
_DISPOSITION_FILE_RE = re.compile(r'filename="([^"]*)"')


class UploadValidationError(ValueError):
    """Raised when an upload fails format, size, or session validation."""


class UploadNotFoundError(KeyError):
    """Raised when a referenced chunked upload session does not exist."""


@dataclass
class ChunkSession:
    """In-flight chunked upload tracked on disk."""
    upload_id: str
    original_filename: str
    stored_filename: str
    file_path: Path
    kind: str
    total_size: int
    received_bytes: int
    aggressiveness: Any


@dataclass(frozen=True)
class UploadedFile:
    """Metadata describing a completed file upload saved inside `uploads/`."""
    task_id: str
    original_filename: str
    stored_filename: str
    file_path: Path
    mime_type: str
    size: int
    kind: Optional[str] = None


class _BoundedStreamReader:
    """Buffered reader over a request stream capped at `content_length` bytes."""

    def __init__(self, stream: BinaryIO, content_length: int) -> None:
        self._stream = stream
        self._remaining = content_length
        self.buf = b""

    @property
    def remaining(self) -> int:
        return self._remaining

    def read_more(self, size: int = _READ_CHUNK_BYTES) -> bytes:
        if self._remaining <= 0:
            return b""
        data = self._stream.read(min(size, self._remaining))
        self._remaining -= len(data)
        return data

    def fill(self, min_bytes: int) -> None:
        while len(self.buf) < min_bytes and self._remaining > 0:
            chunk = self.read_more()
            if not chunk:
                break
            self.buf += chunk

    def read_headers(self) -> Optional[str]:
        header_end = self.buf.find(b"\r\n\r\n")
        while header_end < 0 and self._remaining > 0:
            chunk = self.read_more()
            if not chunk:
                break
            self.buf += chunk
            header_end = self.buf.find(b"\r\n\r\n")
        if header_end < 0:
            return None
        raw = self.buf[:header_end].decode("utf-8", errors="replace")
        self.buf = self.buf[header_end + 4 :]
        return raw


def _parse_part_headers(raw_headers: str) -> tuple[str, Optional[str], str]:
    disposition = ""
    part_ctype = "application/octet-stream"
    for line in raw_headers.split("\r\n"):
        lower = line.lower()
        if lower.startswith("content-disposition:"):
            disposition = line.split(":", 1)[1].strip()
        elif lower.startswith("content-type:"):
            part_ctype = line.split(":", 1)[1].strip()

    name_match = _DISPOSITION_NAME_RE.search(disposition)
    file_match = _DISPOSITION_FILE_RE.search(disposition)
    field_name = name_match.group(1) if name_match else ""
    filename = file_match.group(1) if file_match and file_match.group(1) else None
    return field_name, filename, part_ctype


def _consume_part_to_sink(
    reader: _BoundedStreamReader,
    delimiter: bytes,
    line_delim: bytes,
    write_fn: Any,
) -> None:
    keep = len(line_delim) + 4
    while True:
        idx = reader.buf.find(line_delim)
        if idx >= 0:
            write_fn(reader.buf[:idx])
            reader.buf = reader.buf[idx + 2 + len(delimiter) :]
            return
        if reader.remaining <= 0:
            write_fn(reader.buf)
            reader.buf = b""
            return
        if len(reader.buf) > keep:
            flush_len = len(reader.buf) - keep
            write_fn(reader.buf[:flush_len])
            reader.buf = reader.buf[flush_len:]
        chunk = reader.read_more()
        if not chunk:
            return
        reader.buf += chunk


def stream_multipart_form(
    stream: BinaryIO,
    content_length: int,
    boundary: bytes,
    media_storage: MediaStorage,
    max_file_bytes: int,
) -> tuple[dict[str, str], Optional[UploadedFile]]:
    """
    Stream a `multipart/form-data` request directly to disk.

    Handles boundaries split across read chunks and removes partial output if
    the uploaded file exceeds `max_file_bytes`.
    """
    delimiter = b"--" + boundary
    line_delim = b"\r\n" + delimiter
    reader = _BoundedStreamReader(stream, content_length)
    fields: dict[str, str] = {}
    uploaded: Optional[UploadedFile] = None

    reader.fill(len(delimiter) + 4)
    start = reader.buf.find(delimiter)
    if start < 0:
        return fields, None
    reader.buf = reader.buf[start + len(delimiter) :]

    while True:
        reader.fill(4)
        if reader.buf.startswith(b"--"):
            break
        if reader.buf.startswith(b"\r\n"):
            reader.buf = reader.buf[2:]

        raw_headers = reader.read_headers()
        if raw_headers is None:
            break
        field_name, filename, part_ctype = _parse_part_headers(raw_headers)

        if filename:
            orig_name = Path(filename).name
            task_id = str(uuid.uuid4())
            stored_name = f"{task_id}{sanitize_extension(orig_name)}"
            out_path = media_storage.create_upload_path(stored_name)
            written = 0
            limit_hit = False

            with out_path.open("wb") as out_f:
                def _write_file(data: bytes) -> None:
                    nonlocal written, limit_hit
                    written += len(data)
                    if written <= max_file_bytes:
                        out_f.write(data)
                    else:
                        limit_hit = True

                _consume_part_to_sink(reader, delimiter, line_delim, _write_file)

            if limit_hit:
                out_path.unlink(missing_ok=True)
                raise UploadValidationError(
                    f"File exceeds the {format_bytes(max_file_bytes)} server limit."
                )

            uploaded = UploadedFile(
                task_id=task_id,
                original_filename=orig_name,
                stored_filename=stored_name,
                file_path=out_path,
                mime_type=part_ctype,
                size=written,
            )
        else:
            value_buf = bytearray()
            _consume_part_to_sink(reader, delimiter, line_delim, value_buf.extend)
            if field_name:
                fields[field_name] = value_buf.decode("utf-8", errors="replace")

    return fields, uploaded


class UploadService:
    """Validates direct uploads and manages thread-safe chunked upload sessions."""

    def __init__(self, media_storage: MediaStorage, upload_settings: UploadSettings) -> None:
        self._media = media_storage
        self._settings = upload_settings
        self._lock = threading.Lock()
        self._sessions: dict[str, ChunkSession] = {}

    @property
    def max_upload_bytes(self) -> int:
        return self._settings.max_upload_bytes

    @property
    def max_chunk_bytes(self) -> int:
        return self._settings.max_chunk_bytes

    def validate_direct_upload(
        self,
        stream: BinaryIO,
        content_length: int,
        boundary: bytes,
    ) -> tuple[dict[str, str], UploadedFile]:
        """Parse and validate a direct multipart upload, cleaning up on error."""
        fields, uploaded = stream_multipart_form(
            stream,
            content_length,
            boundary,
            self._media,
            self._settings.max_upload_bytes,
        )
        if uploaded is None or uploaded.size <= 0:
            if uploaded is not None:
                uploaded.file_path.unlink(missing_ok=True)
            raise UploadValidationError("Please select a video or audio file to enhance.")

        kind = classify_extension(uploaded.original_filename, uploaded.mime_type)
        if kind is None:
            uploaded.file_path.unlink(missing_ok=True)
            ext = Path(uploaded.original_filename).suffix or "unknown"
            raise UploadValidationError(f"Unsupported file format ({ext}).")

        return fields, UploadedFile(
            task_id=uploaded.task_id,
            original_filename=uploaded.original_filename,
            stored_filename=uploaded.stored_filename,
            file_path=uploaded.file_path,
            mime_type=uploaded.mime_type,
            size=uploaded.size,
            kind=kind,
        )

    def init_chunk_session(
        self,
        *,
        filename: str,
        mime_type: str,
        total_size: int,
        aggressiveness: Any,
    ) -> ChunkSession:
        """Create a new chunked upload session and pre-create its backing file."""
        clean_name = filename.strip()
        if not clean_name:
            raise UploadValidationError("Missing filename.")
        if total_size <= 0 or total_size > self._settings.max_upload_bytes:
            raise UploadValidationError(
                f"File size exceeds the {format_bytes(self._settings.max_upload_bytes)} server limit."
            )
        kind = classify_extension(clean_name, mime_type)
        if kind is None:
            ext = Path(clean_name).suffix or "unknown"
            raise UploadValidationError(f"Unsupported file format ({ext}).")

        upload_id = str(uuid.uuid4())
        stored_name = f"{upload_id}{sanitize_extension(clean_name)}"
        file_path = self._media.create_upload_path(stored_name)
        file_path.write_bytes(b"")

        session = ChunkSession(
            upload_id=upload_id,
            original_filename=Path(clean_name).name,
            stored_filename=stored_name,
            file_path=file_path,
            kind=kind,
            total_size=total_size,
            received_bytes=0,
            aggressiveness=aggressiveness,
        )
        with self._lock:
            self._sessions[upload_id] = session
        return session

    def append_chunk(self, upload_id: str, chunk: bytes) -> int:
        """Append a binary chunk to an active upload session and return total bytes."""
        if not chunk:
            raise UploadValidationError("Empty upload chunk.")

        with self._lock:
            session = self._sessions.get(upload_id)
            if session is None:
                raise UploadNotFoundError("Upload session not found or expired.")
            if session.received_bytes + len(chunk) > self._settings.max_upload_bytes:
                self._sessions.pop(upload_id, None)
                session.file_path.unlink(missing_ok=True)
                raise UploadValidationError(
                    f"File exceeds the {format_bytes(self._settings.max_upload_bytes)} server limit."
                )
            with session.file_path.open("ab") as fh:
                fh.write(chunk)
            session.received_bytes += len(chunk)
            return session.received_bytes

    def complete_chunk_session(self, upload_id: str) -> tuple[ChunkSession, int]:
        """Finalize a chunked session and return `(session, actual_file_size)`."""
        with self._lock:
            session = self._sessions.pop(upload_id, None)
        if session is None:
            raise UploadNotFoundError("Upload session not found.")

        file_size = session.file_path.stat().st_size if session.file_path.is_file() else 0
        if file_size <= 0:
            session.file_path.unlink(missing_ok=True)
            raise UploadValidationError("Uploaded file is empty.")
        return session, file_size
