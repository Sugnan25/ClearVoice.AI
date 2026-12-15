"""
Centralized, typed application configuration with `.env` support.

All environment variable reads live exclusively in this module (`load_settings()`),
so the rest of the codebase receives an explicit, immutable `AppSettings` object.
This eliminates scattered `os.getenv` calls and makes unit testing straightforward.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional


# ---------------------------------------------------------------------------
# Constants (Media Formats, MIME Types, Presets)
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".mpeg",
    ".mpg", ".3gp", ".ogv", ".m4v", ".flv", ".ts", ".mts", ".m2ts",
)

AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg",
    ".oga", ".opus", ".wma", ".aiff", ".aif", ".amr", ".mka",
)

MIME_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".wmv": "video/x-ms-wmv",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".3gp": "video/3gpp",
    ".ogv": "video/ogg",
    ".m4v": "video/x-m4v",
    ".flv": "video/x-flv",
    ".ts": "video/mp2t",
    ".mts": "video/mp2t",
    ".m2ts": "video/mp2t",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".wma": "audio/x-ms-wma",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".amr": "audio/amr",
    ".mka": "audio/x-matroska",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
}


# ---------------------------------------------------------------------------
# Typed Settings Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ServerSettings:
    """HTTP server binding settings."""
    host: str = "0.0.0.0"
    port: int = 3000


@dataclass(frozen=True)
class UploadSettings:
    """Upload limits and chunking parameters."""
    max_upload_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GiB
    max_chunk_bytes: int = 16 * 1024 * 1024         # 16 MiB
    stream_chunk_bytes: int = 1024 * 1024           # 1 MiB


@dataclass(frozen=True)
class PathSettings:
    """Resolved filesystem paths owned by the application."""
    base_dir: Path
    media_root: Path
    public_dir: Path
    models_dir: Path
    scripts_dir: Path

    @property
    def uploads_dir(self) -> Path:
        return self.media_root / "uploads"

    @property
    def work_dir(self) -> Path:
        return self.media_root / "work"

    @property
    def outputs_dir(self) -> Path:
        return self.media_root / "outputs"

    @property
    def thumbs_dir(self) -> Path:
        return self.media_root / "thumbs"

    @property
    def tasks_db_path(self) -> Path:
        return self.media_root / "tasks.json"

    @property
    def all_media_dirs(self) -> tuple[Path, ...]:
        return (self.media_root, self.uploads_dir, self.work_dir, self.outputs_dir, self.thumbs_dir)


@dataclass(frozen=True)
class PipelineSettings:
    """External binary and neural model overrides for the audio pipeline."""
    ffmpeg_path: Optional[str] = None
    ffprobe_path: Optional[str] = None
    gtcrn_model_path: Optional[Path] = None
    gtcrn_worker_script: Optional[Path] = None
    default_sample_rate: int = 16000


@dataclass(frozen=True)
class AppSettings:
    """Root immutable settings container passed into services and pipeline stages."""
    server: ServerSettings
    upload: UploadSettings
    paths: PathSettings
    pipeline: PipelineSettings


@dataclass(frozen=True)
class DenoisePreset:
    """User-selectable noise suppression preset."""
    value: float
    name: str
    short_name: str
    description: str

    def to_client_dict(self) -> dict[str, Any]:
        """Serialize using camelCase keys consumed by the browser slider script."""
        return {
            "value": self.value,
            "name": self.name,
            "shortName": self.short_name,
            "description": self.description,
        }


DENOISE_PRESETS: tuple[DenoisePreset, ...] = (
    DenoisePreset(
        value=0.96,
        name="Maximum Isolation",
        short_name="Max Isolation",
        description="Near-silent background. Best for very noisy rooms, traffic, or loud fans.",
    ),
    DenoisePreset(
        value=0.88,
        name="Balanced (Recommended)",
        short_name="Balanced",
        description="Removes hum, rumble, hiss and fan noise while keeping the speaker natural.",
    ),
    DenoisePreset(
        value=0.76,
        name="Gentle",
        short_name="Gentle",
        description="Reduces steady hiss and electrical hum while leaving room ambience intact.",
    ),
    DenoisePreset(
        value=0.60,
        name="Off (Transparent)",
        short_name="Transparent",
        description="Barely touches background noise; mostly applies rumble filter and loudness mastering.",
    ),
)


# ---------------------------------------------------------------------------
# `.env` Loader & Settings Factory
# ---------------------------------------------------------------------------

def _parse_dotenv(env_path: Path) -> dict[str, str]:
    """
    Parse simple `KEY=VALUE` entries from a `.env` file without external packages.

    Ignores blank lines, `#` comments, and strips matching surrounding quotes.
    """
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def _get_str(key: str, environ: Mapping[str, str], dotenv: Mapping[str, str], default: str) -> str:
    raw = environ.get(key)
    if raw is not None and raw.strip() != "":
        return raw.strip()
    file_val = dotenv.get(key)
    if file_val is not None and file_val.strip() != "":
        return file_val.strip()
    return default


def _get_optional_str(key: str, environ: Mapping[str, str], dotenv: Mapping[str, str]) -> Optional[str]:
    val = _get_str(key, environ, dotenv, "")
    return val or None


def _get_int(key: str, environ: Mapping[str, str], dotenv: Mapping[str, str], default: int) -> int:
    raw = _get_str(key, environ, dotenv, "")
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def load_settings(
    base_dir: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> AppSettings:
    """
    Build an immutable `AppSettings` instance.

    Precedence: real process environment > `.env` file > dataclass defaults.
    """
    resolved_base = (base_dir or Path.cwd()).resolve()
    env = os.environ if environ is None else environ
    dotenv = _parse_dotenv(resolved_base / ".env")

    media_raw = _get_optional_str("MEDIA_ROOT", env, dotenv)
    media_root = Path(media_raw).resolve() if media_raw else (resolved_base / "media").resolve()

    model_raw = _get_optional_str("GTCRN_MODEL_PATH", env, dotenv)
    model_path = Path(model_raw).resolve() if model_raw else (resolved_base / "models" / "gtcrn_simple.onnx").resolve()

    paths = PathSettings(
        base_dir=resolved_base,
        media_root=media_root,
        public_dir=(resolved_base / "public").resolve(),
        models_dir=(resolved_base / "models").resolve(),
        scripts_dir=(resolved_base / "scripts").resolve(),
    )
    server = ServerSettings(
        host=_get_str("HOST", env, dotenv, "0.0.0.0"),
        port=_get_int("PORT", env, dotenv, 3000),
    )
    upload = UploadSettings(
        max_upload_bytes=_get_int("MAX_UPLOAD_BYTES", env, dotenv, 2 * 1024 * 1024 * 1024),
    )
    pipeline = PipelineSettings(
        ffmpeg_path=_get_optional_str("FFMPEG_PATH", env, dotenv),
        ffprobe_path=_get_optional_str("FFPROBE_PATH", env, dotenv),
        gtcrn_model_path=model_path,
        gtcrn_worker_script=(paths.scripts_dir / "gtcrn_worker.mjs").resolve(),
    )
    return AppSettings(server=server, upload=upload, paths=paths, pipeline=pipeline)


# ---------------------------------------------------------------------------
# Pure Formatting & Classification Helpers
# ---------------------------------------------------------------------------

def resolve_preset(aggressiveness: float) -> DenoisePreset:
    """Return the preset whose value is closest to `aggressiveness`."""
    return min(DENOISE_PRESETS, key=lambda p: abs(p.value - aggressiveness))


def classify_extension(filename: str, mime_type: str = "") -> Optional[str]:
    """Classify an uploaded file as `'video'`, `'audio'`, or `None` if unsupported."""
    ext = Path(filename).suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if mime_type.startswith("video/"):
        return "video"
    if mime_type.startswith("audio/"):
        return "audio"
    return None


def get_mime_type(file_path: str | Path) -> str:
    """Return the HTTP Content-Type for a given filename or path."""
    return MIME_TYPES.get(Path(file_path).suffix.lower(), "application/octet-stream")


def sanitize_extension(filename: str) -> str:
    """Extract a safe lowercase file extension (letters, digits, dot only)."""
    cleaned = "".join(ch for ch in Path(filename).suffix.lower() if ch.isalnum() or ch == ".")
    if not cleaned.startswith(".") or len(cleaned) > 12:
        return ".bin"
    return cleaned


def format_bytes(num_bytes: Optional[int | float]) -> str:
    """Format a byte count into a human-readable string (e.g. `'12.4 MB'`)."""
    if num_bytes is None or not math.isfinite(num_bytes) or num_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB")
    idx = min(int(math.log(num_bytes, 1024)), len(units) - 1)
    value = num_bytes / (1024 ** idx)
    return f"{value:.0f} {units[idx]}" if (value >= 10 or idx == 0) else f"{value:.1f} {units[idx]}"


def format_duration(seconds: Optional[float]) -> str:
    """Format duration in seconds into `'M:SS'` or `'H:MM:SS'`."""
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        return "—"
    total = round(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours > 0 else f"{minutes}:{secs:02d}"
