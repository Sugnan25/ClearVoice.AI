"""
Storage & persistence layer decoupled from HTTP handlers and business logic.

- `MediaStorage`: Confines all filesystem access strictly inside `media_root`
  (blocking directory traversal) and encapsulates directory creation & deletion.
- `TaskRepository`: Thread-safe repository backed by atomic JSON writes to
  `tasks.json` (write to temp file, then `os.replace()`).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

from .config import PathSettings
from .models import Task, utc_now_iso

logger = logging.getLogger(__name__)


class MediaStorage:
    """Confined filesystem storage wrapper for uploaded and generated media."""

    def __init__(self, paths: PathSettings) -> None:
        self._paths = paths

    @property
    def paths(self) -> PathSettings:
        return self._paths

    def ensure_dirs(self) -> None:
        """Create all required media subdirectories if they do not exist."""
        for directory in self._paths.all_media_dirs:
            directory.mkdir(parents=True, exist_ok=True)

    def resolve_safe(self, rel_path: Optional[str]) -> Optional[Path]:
        """
        Resolve a relative path inside `media_root` safely.

        Returns `None` when empty or when the resolved path escapes `media_root`.
        """
        if not rel_path:
            return None
        normalized = rel_path.replace("\\", "/").lstrip("/")
        resolved = (self._paths.media_root / normalized).resolve()
        try:
            resolved.relative_to(self._paths.media_root)
        except ValueError:
            logger.warning("Blocked path traversal attempt outside media root: %s", rel_path)
            return None
        return resolved

    def delete_safe(self, rel_path: Optional[str]) -> None:
        """Delete a file strictly inside `media_root` if it exists."""
        full_path = self.resolve_safe(rel_path)
        if full_path is None:
            return
        try:
            if full_path.is_file():
                full_path.unlink()
        except OSError as exc:
            logger.warning("Failed to delete media file %s: %s", full_path, exc)

    def delete_many(self, rel_paths: tuple[Optional[str], ...]) -> None:
        """Delete multiple media files safely."""
        for rel in rel_paths:
            self.delete_safe(rel)

    def create_upload_path(self, stored_filename: str) -> Path:
        """Return the absolute path for a newly uploaded file inside `uploads/`."""
        target = self.resolve_safe(f"uploads/{stored_filename}")
        if target is None:
            raise ValueError(f"Invalid upload filename: {stored_filename}")
        return target


class TaskRepository:
    """Thread-safe repository storing `Task` entities atomically in `tasks.json`."""

    def __init__(self, db_path: Path, media_storage: MediaStorage) -> None:
        self._db_path = db_path
        self._media = media_storage
        self._lock = threading.RLock()
        self._tasks: dict[str, Task] = {}

    def initialize(self) -> None:
        """Prepare media directories and load persisted tasks from disk."""
        self._media.ensure_dirs()
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        if not self._db_path.is_file():
            return
        try:
            raw = self._db_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
        except (OSError, ValueError) as exc:
            logger.error("Failed to load tasks database %s: %s", self._db_path, exc)
            return

        if not isinstance(parsed, list):
            logger.warning("Tasks database %s did not contain a JSON list; ignoring.", self._db_path)
            return

        changed = False
        for item in parsed:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            try:
                task = Task.from_storage_dict(item)
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping malformed task entry %s: %s", item.get("id"), exc)
                continue

            if task.is_active:
                task.status = "FAILED"
                task.worker_active = False
                task.error_message = "Server restarted while processing — click Retry to run again."
                task.status_message = "Interrupted by server restart."
                changed = True
            self._tasks[task.id] = task

        if changed:
            self._persist_locked()

    def _persist_locked(self) -> None:
        tmp_path = self._db_path.with_suffix(".json.tmp")
        try:
            payload = json.dumps(
                [t.to_storage_dict() for t in self._tasks.values()],
                ensure_ascii=False,
            )
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self._db_path)
        except OSError as exc:
            logger.error("Failed to persist tasks to %s: %s", self._db_path, exc)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def create(self, task: Task) -> Task:
        """Persist a new task record."""
        with self._lock:
            self._tasks[task.id] = copy.deepcopy(task)
            self._persist_locked()
            return copy.deepcopy(task)

    def get(self, task_id: str) -> Optional[Task]:
        """Return a defensive copy of a task by ID, or `None` if absent."""
        with self._lock:
            task = self._tasks.get(task_id)
            return copy.deepcopy(task) if task is not None else None

    def list_all(self) -> list[Task]:
        """Return defensive copies of all tasks ordered newest first."""
        with self._lock:
            items = [copy.deepcopy(t) for t in self._tasks.values()]
        items.sort(key=lambda t: t.created_at, reverse=True)
        return items

    def update(self, task_id: str, **changes: Any) -> Optional[Task]:
        """Apply typed attribute updates to an existing task and save atomically."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            for field_name, value in changes.items():
                if not hasattr(task, field_name):
                    raise AttributeError(f"Task has no field named {field_name!r}")
                setattr(task, field_name, value)
            task.updated_at = utc_now_iso()
            self._persist_locked()
            return copy.deepcopy(task)

    def clear_partial_outputs(self, task: Task) -> None:
        """Remove generated artifacts while keeping the original uploaded file."""
        self._media.delete_many(task.output_rel_paths())
        self.update(
            task.id,
            original_wav_rel_path=None,
            output_video_rel_path=None,
            output_audio_rel_path=None,
            output_audio_mp3_rel_path=None,
            metrics=None,
        )

    def delete(self, task_id: str) -> bool:
        """Delete an inactive task and all associated media files."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            if task.worker_active and task.is_active:
                return False
            self._media.delete_many(task.media_rel_paths())
            del self._tasks[task_id]
            self._persist_locked()
            return True
