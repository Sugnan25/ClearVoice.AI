"""
Task lifecycle and library querying service.

Coordinates `TaskRepository` and `TaskPipelineRunner` so HTTP handlers never
construct domain objects, clamp aggressiveness, or manipulate storage directly.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

from ..config import resolve_preset
from ..models import Task, TaskFilters, utc_now_iso
from ..pipeline.task_executor import TaskPipelineRunner
from ..store import TaskRepository

DEFAULT_AGGRESSIVENESS = 0.88
MIN_AGGRESSIVENESS = 0.55
MAX_AGGRESSIVENESS = 0.98


def normalize_aggressiveness(raw_value: Any) -> float:
    """Parse and clamp a user-supplied aggressiveness value to `[0.55, 0.98]`."""
    try:
        parsed = float(raw_value if raw_value not in (None, "") else DEFAULT_AGGRESSIVENESS)
        if not math.isfinite(parsed):
            return DEFAULT_AGGRESSIVENESS
    except (TypeError, ValueError):
        return DEFAULT_AGGRESSIVENESS
    return max(MIN_AGGRESSIVENESS, min(MAX_AGGRESSIVENESS, parsed))


class TaskService:
    """Orchestrates task creation, filtering, cooperative stop, retry, and deletion."""

    def __init__(self, repository: TaskRepository, pipeline_runner: TaskPipelineRunner) -> None:
        self._repo = repository
        self._runner = pipeline_runner

    def create_and_enqueue(
        self,
        *,
        task_id: str,
        original_filename: str,
        stored_filename: str,
        kind: str,
        file_size_bytes: int,
        raw_aggressiveness: Any,
    ) -> Task:
        """Create a persisted `Task` record and immediately schedule its worker thread."""
        aggressiveness = normalize_aggressiveness(raw_aggressiveness)
        preset = resolve_preset(aggressiveness)
        title = Path(original_filename).stem.strip() or "Untitled Recording"
        now = utc_now_iso()

        task = Task(
            id=task_id,
            title=title,
            original_filename=original_filename,
            kind=kind,
            status="PENDING",
            stage="QUEUED",
            progress=0,
            status_message="Queued for processing…",
            aggressiveness=aggressiveness,
            preset_name=preset.name,
            file_size_bytes=file_size_bytes,
            created_at=now,
            updated_at=now,
            stop_requested=False,
            worker_active=True,
            input_media_rel_path=f"uploads/{stored_filename}",
        )
        saved = self._repo.create(task)
        self._runner.enqueue(saved.id)
        return saved

    def get(self, task_id: str) -> Optional[Task]:
        """Look up a single task by ID."""
        return self._repo.get(task_id)

    def list_active(self) -> list[Task]:
        """Return currently queued or running tasks."""
        return [task for task in self._repo.list_all() if task.is_active]

    def list_recent(self, limit: int = 6) -> list[Task]:
        """Return the most recently created completed tasks."""
        completed = [task for task in self._repo.list_all() if task.status == "COMPLETED"]
        return completed[:limit]

    def list_active_status_payloads(self) -> list[dict[str, Any]]:
        """Serialize all active tasks for the polling JSON endpoint."""
        return [task.to_status_payload() for task in self.list_active()]

    def filter_library(self, filters: TaskFilters) -> list[Task]:
        """Return library tasks matching search text, kind, status, and sort mode."""
        query_lower = filters.query.lower()
        results: list[Task] = []

        for task in self._repo.list_all():
            if filters.status != "all" and task.status != filters.status:
                continue
            if filters.kind in ("video", "audio") and task.kind != filters.kind:
                continue
            if query_lower:
                haystack = f"{task.title} {task.original_filename} {task.preset_name}".lower()
                if query_lower not in haystack:
                    continue
            results.append(task)

        if filters.sort == "oldest":
            results.sort(key=lambda t: t.created_at)
        elif filters.sort == "noise":
            results.sort(
                key=lambda t: (
                    t.metrics.noise_reduction_db
                    if t.metrics and t.metrics.noise_reduction_db is not None
                    else -999.0
                ),
                reverse=True,
            )
        elif filters.sort == "size":
            results.sort(key=lambda t: t.file_size_bytes, reverse=True)

        return results

    def request_stop(self, task_id: str) -> Optional[Task]:
        """Flag an active task for cooperative shutdown."""
        task = self._repo.get(task_id)
        if task is None:
            return None
        if task.is_active:
            return self._repo.update(
                task_id,
                stop_requested=True,
                status_message="Stop requested — finishing current checkpoint…",
            )
        return task

    def retry(self, task_id: str) -> Optional[Task]:
        """Clear partial outputs and re-enqueue a stopped or failed task."""
        task = self._repo.get(task_id)
        if task is None:
            return None
        if task.is_active:
            return task

        self._repo.clear_partial_outputs(task)
        updated = self._repo.update(
            task_id,
            status="PENDING",
            stage="QUEUED",
            progress=0,
            stop_requested=False,
            worker_active=True,
            error_message=None,
            status_message="Re-queued for enhancement…",
        )
        self._runner.enqueue(task_id)
        return updated

    def delete(self, task_id: str) -> bool:
        """Delete an inactive task and its associated media files."""
        return self._repo.delete(task_id)

    def bulk_delete(self, task_ids: list[str]) -> int:
        """Delete all selected inactive tasks and return the count removed."""
        return sum(1 for task_id in task_ids if self._repo.delete(task_id))

    def delete_all_inactive(self) -> int:
        """Delete every non-active task and return the count removed."""
        removed = 0
        for task in self._repo.list_all():
            if not task.is_active and self._repo.delete(task.id):
                removed += 1
        return removed
