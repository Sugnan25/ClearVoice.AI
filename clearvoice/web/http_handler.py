"""
Standard-library HTTP server adapter translating sockets to `Router` calls.

Contains only low-level HTTP protocol mechanics (headers, streaming chunks,
static fallback, and socket errors), keeping business rules out of I/O code.
"""

from __future__ import annotations

import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from ..services import MediaService
from .router import RequestContext, Router

logger = logging.getLogger(__name__)


def make_http_handler(router: Router, media_service: MediaService) -> type[BaseHTTPRequestHandler]:
    """Build a `BaseHTTPRequestHandler` subclass bound to `router` and `media_service`."""

    class ClearVoiceHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("%s %s -> %s", self.command, self.path, fmt % args)

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD" and body:
                self.wfile.write(body)

        def _send_redirect(self, location: str, status: int = HTTPStatus.SEE_OTHER) -> None:
            self.send_response(status)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _send_file_range(
            self,
            file_path: Path,
            mime_type: str,
            disposition: str,
            start: int,
            end: int,
            total_size: int,
            is_partial: bool,
        ) -> None:
            status = HTTPStatus.PARTIAL_CONTENT if is_partial else HTTPStatus.OK
            length = max(0, end - start + 1) if total_size > 0 else 0
            self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Disposition", disposition)
            self.send_header("Content-Length", str(length))
            if is_partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
            self.end_headers()
            if self.command == "HEAD" or length == 0:
                return
            self._stream_file(file_path, start, length, media_service.stream_chunk_bytes)

        def _stream_file(self, file_path: Path, start: int, length: int, chunk_bytes: int) -> None:
            with file_path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(chunk_bytes, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    remaining -= len(chunk)

        def _serve_static(self, path: str) -> None:
            asset, forbidden = media_service.resolve_static_asset(path)
            if forbidden:
                return self._send_bytes(b"Forbidden", "text/plain; charset=utf-8", HTTPStatus.FORBIDDEN)
            if asset is None:
                return self._send_bytes(b"Not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", asset.mime_type)
            self.send_header("Content-Length", str(asset.file_size))
            self.end_headers()
            if self.command != "HEAD":
                self._stream_file(asset.path, 0, asset.file_size, 65536)

        def _dispatch(self, allow_static: bool) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)
            matched = router.match(self.command, path)
            if matched is None:
                if allow_static:
                    return self._serve_static(path)
                return self._send_bytes(
                    b'{"error": "Not found"}',
                    "application/json; charset=utf-8",
                    HTTPStatus.NOT_FOUND,
                )

            handler, path_params = matched
            ctx = RequestContext(
                method=self.command,
                path=path,
                query=query,
                headers=self.headers,
                rfile=self.rfile,
                path_params=path_params,
                send_bytes=self._send_bytes,
                send_redirect=self._send_redirect,
                send_file_range=self._send_file_range,
            )
            handler(ctx)

        def do_HEAD(self) -> None:
            self._dispatch(allow_static=True)

        def do_GET(self) -> None:
            self._dispatch(allow_static=True)

        def do_POST(self) -> None:
            self._dispatch(allow_static=False)

    return ClearVoiceHTTPHandler


class ClearVoiceServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with fast port reuse for clean restarts."""
    allow_reuse_address = True
    daemon_threads = True
