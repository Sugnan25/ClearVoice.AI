"""
Media asset resolution, safe download filenames, and HTTP byte-range parsing.

Keeps path confinement, `Content-Disposition` sanitization, and `Range` math
independent of the raw HTTP socket handler.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import get_mime_type
from ..store import MediaStorage, TaskRepository

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_UNSAFE_HEADER_CHARS_RE = re.compile(r'["\r\n/\\]')


@dataclass(frozen=True)
class ByteRange:
    """Validated inclusive byte range `[start, end]` for HTTP streaming."""
    start: int
    end: int
    total_size: int
    is_partial: bool

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def content_range_header(self) -> str:
        return f"bytes {self.start}-{self.end}/{self.total_size}"


@dataclass(frozen=True)
class MediaAsset:
    """Resolved task media artifact ready to stream."""
    path: Path
    mime_type: str
    file_size: int
    disposition: str


@dataclass(frozen=True)
class StaticAsset:
    """Resolved static asset strictly confined inside `public_dir`."""
    path: Path
    mime_type: str
    file_size: int


def sanitize_download_filename(filename: str) -> str:
    """Strip quotes, CR/LF, and path separators from `Content-Disposition` names."""
    cleaned = _UNSAFE_HEADER_CHARS_RE.sub("_", filename).strip()
    return cleaned or "download"


def parse_byte_range(range_header: Optional[str], file_size: int) -> Optional[ByteRange]:
    """
    Parse an HTTP `Range` header against `file_size`.

    Returns `None` when the requested range is invalid or unsatisfiable (`416`).
    """
    if not range_header:
        return ByteRange(start=0, end=max(0, file_size - 1), total_size=file_size, is_partial=False)

    match = _RANGE_RE.match(range_header.strip())
    if not match or file_size <= 0:
        return None

    start_raw, end_raw = match.group(1), match.group(2)
    if not start_raw and not end_raw:
        return None

    start = int(start_raw) if start_raw else 0
    end = min(int(end_raw), file_size - 1) if end_raw else file_size - 1
    if start > end or start >= file_size:
        return None
    return ByteRange(start=start, end=end, total_size=file_size, is_partial=True)


class MediaService:
    """Resolves task media artifacts and confined static files for streaming."""

    def __init__(
        self,
        repository: TaskRepository,
        media_storage: MediaStorage,
        public_dir: Path,
        stream_chunk_bytes: int = 1024 * 1024,
    ) -> None:
        self._repo = repository
        self._media = media_storage
        self._public_dir = public_dir.resolve()
        self._stream_chunk_bytes = stream_chunk_bytes

    @property
    def stream_chunk_bytes(self) -> int:
        return self._stream_chunk_bytes

    def resolve_task_media(self, task_id: str, kind: str, *, is_download: bool) -> Optional[MediaAsset]:
        """Look up and confine a task's media file (`input`, `video`, `wav`, `mp3`, `thumb`)."""
        task = self._repo.get(task_id)
        if task is None:
            return None

        rel_path: Optional[str] = None
        download_name = task.original_filename
        if kind == "input":
            rel_path = task.input_media_rel_path
        elif kind == "video":
            rel_path = task.output_video_rel_path
            ext = Path(rel_path).suffix if rel_path else ".mp4"
            download_name = f"{task.title}_clearvoice{ext}"
        elif kind == "wav":
            rel_path = task.output_audio_rel_path
            download_name = f"{task.title}_clearvoice.wav"
        elif kind == "mp3":
            rel_path = task.output_audio_mp3_rel_path
            download_name = f"{task.title}_clearvoice.mp3"
        elif kind == "thumb":
            rel_path = task.thumbnail_rel_path
            download_name = f"{task.title}_thumb.png"

        full_path = self._media.resolve_safe(rel_path)
        if full_path is None or not full_path.is_file():
            return None

        safe_name = sanitize_download_filename(download_name)
        mode = "attachment" if is_download else "inline"
        return MediaAsset(
            path=full_path,
            mime_type=get_mime_type(full_path),
            file_size=full_path.stat().st_size,
            disposition=f'{mode}; filename="{safe_name}"',
        )

    def resolve_static_asset(self, req_path: str) -> tuple[Optional[StaticAsset], bool]:
        """
        Resolve a static file strictly inside `public_dir`.

        Returns `(asset, is_forbidden)` so callers can distinguish `403` vs `404`.
        """
        rel = req_path.lstrip("/")
        if not rel:
            return None, False
        candidate = (self._public_dir / rel).resolve()
        try:
            candidate.relative_to(self._public_dir)
        except ValueError:
            return None, True
        if not candidate.is_file():
            return None, False
        return (
            StaticAsset(
                path=candidate,
                mime_type=get_mime_type(candidate),
                file_size=candidate.stat().st_size,
            ),
            False,
        )
