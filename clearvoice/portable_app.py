"""
Isolated packager that builds the standalone offline `ClearVoice-AI-App.zip`.

Kept separate from runtime services and pipeline logic so packaging changes
never impact request handling or signal processing.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

_FALLBACK_ICON = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    b'<rect width="64" height="64" rx="14" fill="#0f172a"/></svg>'
)

_README_TEXT = """ClearVoice AI — Portable Offline Mobile & Desktop App
======================================================

No server, no deployment, and no internet connection required!

How to use on Mobile or Desktop:
1. Extract (unzip) this "ClearVoice-AI-App" folder anywhere on your phone or computer.
2. Open "index.html" in Chrome, Safari, Edge, or Firefox (or any HTML viewer app).
3. Select any audio or video recording to remove background noise, hum, and room rumble
   directly on your device, then download the enhanced WAV audio.
"""


class PortableAppPackager:
    """Assembles the downloadable offline ClearVoice AI archive."""

    def __init__(self, public_dir: Path, assets_dir: Path | None = None) -> None:
        self._public_dir = public_dir
        self._assets_dir = assets_dir or (Path(__file__).resolve().parent / "portable_assets")

    def build_zip(self) -> bytes:
        """Return the complete `ClearVoice-AI-App.zip` archive bytes."""
        html_bytes = (self._assets_dir / "index.html").read_bytes()
        icon_path = self._public_dir / "icon.svg"
        icon_bytes = icon_path.read_bytes() if icon_path.is_file() else _FALLBACK_ICON

        manifest = json.dumps(
            {
                "name": "ClearVoice AI (Portable)",
                "short_name": "ClearVoice",
                "start_url": "./index.html",
                "display": "standalone",
                "theme_color": "#0f172a",
                "background_color": "#0f172a",
                "icons": [{"src": "./icon.svg", "sizes": "any", "type": "image/svg+xml"}],
            },
            indent=2,
        )

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("ClearVoice-AI-App/index.html", html_bytes)
            zf.writestr("ClearVoice-AI-App/manifest.webmanifest", manifest.encode("utf-8"))
            zf.writestr("ClearVoice-AI-App/icon.svg", icon_bytes)
            zf.writestr("ClearVoice-AI-App/HOW-TO-RUN.txt", _README_TEXT.encode("utf-8"))
        return buf.getvalue()
