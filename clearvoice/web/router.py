"""
Minimal declarative HTTP router over Python's standard library.

Separates URL matching and request context helpers from `BaseHTTPRequestHandler`
so route handlers stay small, readable, and easy to follow.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, BinaryIO, Callable, Mapping, Optional
from urllib.parse import parse_qs

from ..config import format_bytes


@dataclass
class RequestContext:
    """Typed wrapper around an incoming HTTP request and response callbacks."""
    method: str
    path: str
    query: dict[str, list[str]]
    headers: Mapping[str, str]
    rfile: BinaryIO
    path_params: tuple[str, ...]
    send_bytes: Callable[[bytes, str, int, Optional[dict[str, str]]], None]
    send_redirect: Callable[[str, int], None]
    send_file_range: Callable[[Path, str, str, int, int, int, bool], None]

    def query_param(self, key: str, default: str = "") -> str:
        """Return the first value for a query parameter, or `default`."""
        values = self.query.get(key)
        return values[0] if values else default

    def wants_json(self) -> bool:
        """True when the client prefers a JSON response over HTML redirects."""
        accept = self.headers.get("Accept", "")
        xhr = self.headers.get("X-Requested-With", "")
        return "application/json" in accept or xhr.lower() == "xmlhttprequest"

    def content_length(self) -> int:
        """Parse `Content-Length` safely, returning `0` if absent or malformed."""
        try:
            return max(0, int(self.headers.get("Content-Length", "0")))
        except ValueError:
            return 0

    def read_body(self, max_bytes: int = 16 * 1024 * 1024) -> bytes:
        """Read the request body up to `max_bytes`, raising `ValueError` if exceeded."""
        length = self.content_length()
        if length <= 0:
            return b""
        if length > max_bytes:
            raise ValueError(f"Request body exceeds {format_bytes(max_bytes)} limit.")
        return self.rfile.read(length)

    def read_json(self, max_bytes: int = 1024 * 1024) -> dict[str, Any]:
        """Decode a JSON object request body, returning `{}` if empty or invalid."""
        body = self.read_body(max_bytes=max_bytes)
        if not body:
            return {}
        try:
            parsed = json.loads(body.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}

    def read_form(self, max_bytes: int = 1024 * 1024) -> dict[str, list[str]]:
        """Decode an `application/x-www-form-urlencoded` body."""
        body = self.read_body(max_bytes=max_bytes)
        return parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)

    def html(self, markup: str, status: int = HTTPStatus.OK) -> None:
        self.send_bytes(markup.encode("utf-8"), "text/html; charset=utf-8", status, None)

    def json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_bytes(encoded, "application/json; charset=utf-8", status, None)

    def text(self, message: str, status: int = HTTPStatus.OK) -> None:
        self.send_bytes(message.encode("utf-8"), "text/plain; charset=utf-8", status, None)

    def redirect(self, location: str, status: int = HTTPStatus.SEE_OTHER) -> None:
        self.send_redirect(location, status)


RouteHandler = Callable[[RequestContext], None]


@dataclass(frozen=True)
class Route:
    """Single compiled `(method, regex) -> handler` mapping."""
    method: str
    pattern: re.Pattern[str]
    handler: RouteHandler


class Router:
    """Ordered regex router mapping HTTP method and path to handler callables."""

    def __init__(self) -> None:
        self._routes: list[Route] = []

    def add(self, method: str, pattern: str, handler: RouteHandler) -> None:
        self._routes.append(Route(method=method.upper(), pattern=re.compile(pattern), handler=handler))

    def get(self, pattern: str, handler: RouteHandler) -> None:
        self.add("GET", pattern, handler)

    def post(self, pattern: str, handler: RouteHandler) -> None:
        self.add("POST", pattern, handler)

    def match(self, method: str, path: str) -> Optional[tuple[RouteHandler, tuple[str, ...]]]:
        """Return `(handler, captured_groups)` for the first matching route."""
        normalized = "GET" if method == "HEAD" else method.upper()
        for route in self._routes:
            if route.method != normalized:
                continue
            hit = route.pattern.match(path)
            if hit:
                return route.handler, hit.groups()
        return None
