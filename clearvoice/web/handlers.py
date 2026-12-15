"""
HTTP route handlers wired to application services via `AppContainer`.

Each handler is intentionally thin: parse request input, delegate to a service,
and return HTML, JSON, a redirect, or a ranged media stream.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from http import HTTPStatus
from urllib.parse import quote

from ..config import AppSettings
from ..models import TaskFilters
from ..portable_app import PortableAppPackager
from ..services import (
    MediaService,
    TaskService,
    UploadNotFoundError,
    UploadService,
    UploadValidationError,
)
from ..services.media_service import parse_byte_range
from .router import RequestContext, Router
from .templates import PageViews

_BOUNDARY_RE = re.compile(r"boundary=([^;\s]+)", re.IGNORECASE)


@dataclass(frozen=True)
class AppContainer:
    """Explicit dependency container shared across route handlers."""
    settings: AppSettings
    tasks: TaskService
    uploads: UploadService
    media: MediaService
    packager: PortableAppPackager
    views: PageViews


def _is_safe_relative_redirect(target: str) -> bool:
    """Guard against open redirects (`//evil.com`, `https://...`, backslashes)."""
    return target.startswith("/") and not target.startswith("//") and "\\" not in target


def build_router(container: AppContainer) -> Router:
    """Register all HTML pages, JSON APIs, upload endpoints, and media routes."""
    router = Router()

    # -- HTML Pages --------------------------------------------------------

    def handle_home(ctx: RequestContext) -> None:
        html_out = container.views.upload_page(
            active_tasks=container.tasks.list_active(),
            recent_tasks=container.tasks.list_recent(limit=6),
            max_upload_bytes=container.uploads.max_upload_bytes,
            toast=ctx.query_param("toast") or None,
            error=ctx.query_param("error") or None,
        )
        ctx.html(html_out)

    def handle_processing(ctx: RequestContext) -> None:
        task = container.tasks.get(ctx.path_params[0])
        if task is None:
            return ctx.redirect("/library/?error=" + quote("Recording job not found."))
        if task.status == "COMPLETED":
            return ctx.redirect(f"/result/{task.id}/", HTTPStatus.FOUND)
        ctx.html(container.views.processing_page(task=task, toast=ctx.query_param("toast") or None))

    def handle_result(ctx: RequestContext) -> None:
        task = container.tasks.get(ctx.path_params[0])
        if task is None:
            return ctx.redirect("/library/?error=" + quote("Recording job not found."))
        if task.is_active:
            return ctx.redirect(f"/processing/{task.id}/", HTTPStatus.FOUND)
        ctx.html(container.views.result_page(task=task, toast=ctx.query_param("toast") or None))

    def handle_library(ctx: RequestContext) -> None:
        filters = TaskFilters(
            query=ctx.query_param("q").strip(),
            kind=ctx.query_param("kind", "all"),
            status=ctx.query_param("status", "COMPLETED"),
            sort=ctx.query_param("sort", "newest"),
        )
        html_out = container.views.library_page(
            tasks=container.tasks.filter_library(filters),
            active_tasks=container.tasks.list_active(),
            filters=filters,
            toast=ctx.query_param("toast") or None,
            error=ctx.query_param("error") or None,
        )
        ctx.html(html_out)

    def handle_offline_studio(ctx: RequestContext) -> None:
        ctx.html(container.views.offline_page())

    def handle_download_app(ctx: RequestContext) -> None:
        zip_bytes = container.packager.build_zip()
        ctx.send_bytes(
            zip_bytes,
            "application/zip",
            HTTPStatus.OK,
            {"Content-Disposition": 'attachment; filename="ClearVoice-AI-App.zip"'},
        )

    # -- Upload Endpoints --------------------------------------------------

    def handle_direct_upload(ctx: RequestContext) -> None:
        wants_json = ctx.wants_json()
        ctype = ctx.headers.get("Content-Type", "")
        content_len = ctx.content_length()
        boundary_match = _BOUNDARY_RE.search(ctype)

        if "multipart/form-data" not in ctype.lower() or not boundary_match or content_len <= 0:
            msg = "Please select a video or audio file to enhance."
            return ctx.json({"error": msg}, HTTPStatus.BAD_REQUEST) if wants_json else ctx.redirect("/?error=" + quote(msg))

        boundary = boundary_match.group(1).strip('"').encode("utf-8")
        try:
            fields, uploaded = container.uploads.validate_direct_upload(ctx.rfile, content_len, boundary)
        except UploadValidationError as exc:
            msg = str(exc)
            return ctx.json({"error": msg}, HTTPStatus.BAD_REQUEST) if wants_json else ctx.redirect("/?error=" + quote(msg))

        task = container.tasks.create_and_enqueue(
            task_id=uploaded.task_id,
            original_filename=uploaded.original_filename,
            stored_filename=uploaded.stored_filename,
            kind=uploaded.kind or "audio",
            file_size_bytes=uploaded.size,
            raw_aggressiveness=fields.get("aggressiveness"),
        )
        redirect_url = f"/processing/{task.id}/"
        if wants_json:
            return ctx.json({"id": task.id, "redirect_url": redirect_url}, HTTPStatus.CREATED)
        ctx.redirect(redirect_url)

    def handle_chunk_init(ctx: RequestContext) -> None:
        data = ctx.read_json()
        try:
            total_size = int(data.get("size") or 0)
        except (TypeError, ValueError):
            total_size = 0
        try:
            session = container.uploads.init_chunk_session(
                filename=str(data.get("filename") or ""),
                mime_type=str(data.get("mimeType") or ""),
                total_size=total_size,
                aggressiveness=data.get("aggressiveness"),
            )
        except UploadValidationError as exc:
            return ctx.json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        ctx.json({"upload_id": session.upload_id}, HTTPStatus.CREATED)

    def handle_chunk_append(ctx: RequestContext) -> None:
        upload_id = ctx.query_param("upload_id")
        try:
            chunk = ctx.read_body(max_bytes=container.uploads.max_chunk_bytes)
            received = container.uploads.append_chunk(upload_id, chunk)
        except UploadNotFoundError as exc:
            return ctx.json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except (UploadValidationError, ValueError) as exc:
            return ctx.json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        ctx.json({"received_bytes": received})

    def handle_chunk_complete(ctx: RequestContext) -> None:
        data = ctx.read_json()
        upload_id = str(data.get("upload_id") or "")
        try:
            session, file_size = container.uploads.complete_chunk_session(upload_id)
        except UploadNotFoundError as exc:
            return ctx.json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except UploadValidationError as exc:
            return ctx.json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        task = container.tasks.create_and_enqueue(
            task_id=session.upload_id,
            original_filename=session.original_filename,
            stored_filename=session.stored_filename,
            kind=session.kind,
            file_size_bytes=file_size,
            raw_aggressiveness=data.get("aggressiveness", session.aggressiveness),
        )
        ctx.json({"id": task.id, "redirect_url": f"/processing/{task.id}/"}, HTTPStatus.CREATED)

    # -- Task Status & Actions ---------------------------------------------

    def handle_active_tasks(ctx: RequestContext) -> None:
        ctx.json({"tasks": container.tasks.list_active_status_payloads()})

    def handle_task_status(ctx: RequestContext) -> None:
        task = container.tasks.get(ctx.path_params[0])
        if task is None:
            return ctx.json({"error": "Task not found"}, HTTPStatus.NOT_FOUND)
        ctx.json(task.to_status_payload())

    def handle_task_stop(ctx: RequestContext) -> None:
        task_id = ctx.path_params[0]
        form = ctx.read_form()
        updated = container.tasks.request_stop(task_id)
        if updated is None:
            if ctx.wants_json():
                return ctx.json({"error": "Task not found"}, HTTPStatus.NOT_FOUND)
            return ctx.redirect("/library/?error=" + quote("Recording not found."))
        if ctx.wants_json():
            return ctx.json({"ok": True, "status": updated.status})
        next_url = (form.get("next") or [""])[0]
        if not _is_safe_relative_redirect(next_url):
            next_url = f"/processing/{task_id}/?toast=" + quote("Stop signal sent to worker.")
        ctx.redirect(next_url)

    def handle_task_retry(ctx: RequestContext) -> None:
        task_id = ctx.path_params[0]
        existing = container.tasks.get(task_id)
        if existing is None:
            return ctx.redirect("/library/?error=" + quote("Recording not found."))
        if existing.is_active:
            return ctx.redirect(f"/processing/{task_id}/")
        container.tasks.retry(task_id)
        ctx.redirect(f"/processing/{task_id}/?toast=" + quote("Job restarted."))

    def handle_task_delete(ctx: RequestContext) -> None:
        task_id = ctx.path_params[0]
        task = container.tasks.get(task_id)
        if task is None:
            return ctx.redirect("/library/?error=" + quote("Recording not found."))
        if not container.tasks.delete(task_id):
            return ctx.redirect("/library/?error=" + quote("Stop the active job before deleting it."))
        ctx.redirect("/library/?toast=" + quote(f'Deleted "{task.title}".'))

    def handle_bulk_delete(ctx: RequestContext) -> None:
        form = ctx.read_form()
        removed = container.tasks.bulk_delete(form.get("task_ids", []))
        suffix = "" if removed == 1 else "s"
        ctx.redirect("/library/?toast=" + quote(f"Deleted {removed} recording{suffix}."))

    def handle_delete_all(ctx: RequestContext) -> None:
        removed = container.tasks.delete_all_inactive()
        suffix = "" if removed == 1 else "s"
        ctx.redirect("/library/?toast=" + quote(f"Cleared {removed} recording{suffix}."))

    # -- Range-Capable Media Streaming -------------------------------------

    def handle_task_media(ctx: RequestContext) -> None:
        task_id, kind = ctx.path_params
        asset = container.media.resolve_task_media(task_id, kind, is_download=(ctx.query_param("dl") == "1"))
        if asset is None:
            return ctx.text("Media not found", HTTPStatus.NOT_FOUND)

        byte_range = parse_byte_range(ctx.headers.get("Range"), asset.file_size)
        if byte_range is None:
            return ctx.send_bytes(
                b"",
                asset.mime_type,
                HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                {"Content-Range": f"bytes */{asset.file_size}"},
            )

        ctx.send_file_range(
            asset.path,
            asset.mime_type,
            asset.disposition,
            byte_range.start,
            byte_range.end,
            byte_range.total_size,
            byte_range.is_partial,
        )

    # -- Route Table -------------------------------------------------------

    router.get(r"^/$", handle_home)
    router.post(r"^/$", handle_direct_upload)

    router.post(r"^/api/upload/init$", handle_chunk_init)
    router.post(r"^/api/upload/chunk$", handle_chunk_append)
    router.post(r"^/api/upload/complete$", handle_chunk_complete)

    router.get(r"^/processing/([^/]+)/?$", handle_processing)
    router.get(r"^/result/([^/]+)/?$", handle_result)
    router.get(r"^/library/?$", handle_library)
    router.get(r"^/offline-studio$", handle_offline_studio)
    router.get(r"^/download-app-folder$", handle_download_app)

    router.get(r"^/api/tasks/active/?$", handle_active_tasks)
    router.get(r"^/api/tasks/([^/]+)/status/?$", handle_task_status)

    router.post(r"^/tasks/([^/]+)/stop/?$", handle_task_stop)
    router.post(r"^/tasks/([^/]+)/retry/?$", handle_task_retry)
    router.post(r"^/tasks/([^/]+)/delete/?$", handle_task_delete)
    router.post(r"^/library/bulk-delete/?$", handle_bulk_delete)
    router.post(r"^/library/delete-all/?$", handle_delete_all)

    router.get(r"^/media/task/([^/]+)/([^/]+)$", handle_task_media)

    return router
