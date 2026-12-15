"""
ClearVoice AI — Application entrypoint.

Intentionally thin: loads typed configuration, wires dependencies explicitly,
registers routes, and starts the multi-threaded standard-library HTTP server.
"""

from __future__ import annotations

import logging

from clearvoice.config import AppSettings, load_settings
from clearvoice.pipeline import TaskPipelineRunner
from clearvoice.portable_app import PortableAppPackager
from clearvoice.services import MediaService, TaskService, UploadService
from clearvoice.store import MediaStorage, TaskRepository
from clearvoice.web import AppContainer, ClearVoiceServer, build_router, make_http_handler
from clearvoice.web.templates import PageViews

logger = logging.getLogger(__name__)


def create_server(settings: AppSettings) -> ClearVoiceServer:
    """Assemble all layers with explicit dependency injection and bind the server."""
    media_storage = MediaStorage(settings.paths)
    repository = TaskRepository(settings.paths.tasks_db_path, media_storage)
    repository.initialize()

    pipeline_runner = TaskPipelineRunner(repository, media_storage, settings)
    task_service = TaskService(repository, pipeline_runner)
    upload_service = UploadService(media_storage, settings.upload)
    media_service = MediaService(
        repository=repository,
        media_storage=media_storage,
        public_dir=settings.paths.public_dir,
        stream_chunk_bytes=settings.upload.stream_chunk_bytes,
    )
    packager = PortableAppPackager(public_dir=settings.paths.public_dir)
    views = PageViews()

    container = AppContainer(
        settings=settings,
        tasks=task_service,
        uploads=upload_service,
        media=media_service,
        packager=packager,
        views=views,
    )
    router = build_router(container)
    handler_cls = make_http_handler(router, media_service)
    return ClearVoiceServer((settings.server.host, settings.server.port), handler_cls)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = load_settings()
    server = create_server(settings)
    logger.info(
        "ClearVoice AI listening on http://%s:%d",
        settings.server.host,
        settings.server.port,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down ClearVoice AI…")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
