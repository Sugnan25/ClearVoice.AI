"""
Presentation layer renderer backed by standalone `.html` template files.

Uses auto-escaping by default: every `{{key}}` placeholder is escaped with
`html.escape(..., quote=True)` unless explicitly wrapped in `SafeHtml`
(for pre-escaped HTML fragments or `json_for_script` payloads).
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from ...config import (
    AUDIO_EXTENSIONS,
    DENOISE_PRESETS,
    VIDEO_EXTENSIONS,
    format_bytes,
    format_duration,
)
from ...models import Task, TaskFilters

_TEMPLATE_DIR = Path(__file__).resolve().parent
_PLACEHOLDER_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")


@dataclass(frozen=True)
class SafeHtml:
    """Marks HTML that has already been escaped or built safely by the renderer."""
    markup: str


def esc(value: Any) -> str:
    """Escape untrusted values for HTML text and quoted attributes."""
    return "" if value is None else html.escape(str(value), quote=True)


def json_for_script(value: Any) -> SafeHtml:
    """Serialize JSON safely for inline `<script type='application/json'>` tags."""
    return SafeHtml(json.dumps(value).replace("</", "<\\/"))


class TemplateRenderer:
    """Loads `.html` templates from disk and renders them safely with auto-escaping."""

    def __init__(self, template_dir: Path = _TEMPLATE_DIR) -> None:
        self._dir = template_dir
        self._cache: dict[str, str] = {}

    def _load(self, name: str) -> str:
        cached = self._cache.get(name)
        if cached is None:
            cached = (self._dir / name).read_text(encoding="utf-8")
            self._cache[name] = cached
        return cached

    def render_partial(self, name: str, context: Mapping[str, Any]) -> str:
        raw = self._load(name)

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            val = context.get(key, "")
            if isinstance(val, SafeHtml):
                return val.markup
            return esc(val)

        return _PLACEHOLDER_RE.sub(_replace, raw)

    def render_page(
        self,
        *,
        template_name: str,
        page_title: str,
        current_path: str,
        context: Mapping[str, Any],
        toast: Optional[str] = None,
        error: Optional[str] = None,
    ) -> str:
        body = self.render_partial(template_name, context)
        return self.render_partial(
            "layout.html",
            {
                "page_title": page_title,
                "toast": toast or "",
                "error": error or "",
                "nav_home_cls": "active" if current_path == "/" else "",
                "nav_library_cls": "active" if current_path.startswith("/library") else "",
                "nav_offline_cls": "active" if current_path == "/offline-studio" else "",
                "body_html": SafeHtml(body),
            },
        )


# ---------------------------------------------------------------------------
# Small View-Model Fragment Builders
# ---------------------------------------------------------------------------

def _render_active_jobs(active_tasks: list[Task], next_path: str, show_kind: bool = True) -> SafeHtml:
    if not active_tasks:
        return SafeHtml("")
    rows: list[str] = []
    for job in active_tasks:
        kind_badge = f'<span class="badge">{"Audio" if job.kind == "audio" else "Video"}</span>' if show_kind else ""
        watch_label = "Watch Live" if show_kind else "Progress"
        rows.append(
            f'<div class="active-job-row">'
            f'<div style="flex:1; min-width:0;">'
            f'<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">'
            f'<strong>{esc(job.title)}</strong>{kind_badge}'
            f'<span class="badge badge-accent">{esc(job.progress)}%</span>'
            f'</div>'
            f'<div class="subtitle" style="font-size:0.85rem;">{esc(job.status_message)}</div>'
            f'</div>'
            f'<div style="display:flex; gap:8px; flex-wrap:wrap;">'
            f'<a href="/processing/{esc(job.id)}/" class="btn btn-secondary btn-sm">{watch_label}</a>'
            f'<form method="post" action="/tasks/{esc(job.id)}/stop/" data-stop-task-id="{esc(job.id)}">'
            f'<input type="hidden" name="next" value="{esc(next_path)}" />'
            f'<button type="submit" class="btn btn-danger btn-sm">Stop</button>'
            f'</form></div></div>'
        )
    header_badge = '<span class="badge badge-accent">Live Worker</span>' if show_kind else ""
    return SafeHtml(
        f'<section class="card" aria-label="In progress jobs">'
        f'<div style="display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:12px;">'
        f'<h2 style="margin:0;">In Progress ({len(active_tasks)})</h2>{header_badge}</div>'
        f'<div style="display:flex; flex-direction:column; gap:10px;">{"".join(rows)}</div></section>'
    )


def _render_recent_cards(recent_tasks: list[Task]) -> SafeHtml:
    if not recent_tasks:
        return SafeHtml("")
    cards: list[str] = []
    for item in recent_tasks:
        drop = item.metrics.noise_reduction_db if item.metrics else None
        badge_text = f"-{drop} dB noise" if drop is not None else "Enhanced"
        cards.append(
            f'<article class="video-card"><div class="video-card-body">'
            f'<div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">'
            f'<span class="badge">{"Audio" if item.kind == "audio" else "Video"}</span>'
            f'<span class="badge badge-ok">{esc(badge_text)}</span></div>'
            f'<h3 style="margin:4px 0 0; word-break:break-word;">{esc(item.title)}</h3>'
            f'<div class="subtitle" style="font-size:0.84rem;">'
            f'{esc(item.preset_name)} • {esc(format_duration(item.duration_sec))} • {esc(format_bytes(item.file_size_bytes))}</div>'
            f'<div class="video-card-actions">'
            f'<a href="/result/{esc(item.id)}/" class="btn btn-primary btn-sm" style="flex:1;">Open Comparison</a>'
            f'</div></div></article>'
        )
    return SafeHtml(
        f'<section class="card">'
        f'<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:14px;">'
        f'<h2 style="margin:0;">Recent Enhanced Recordings</h2>'
        f'<a href="/library/" class="btn btn-secondary btn-sm">View All</a></div>'
        f'<div class="library-grid">{"".join(cards)}</div></section>'
    )


class PageViews:
    """High-level view helpers pairing typed models with `.html` templates."""

    def __init__(self, renderer: Optional[TemplateRenderer] = None) -> None:
        self._renderer = renderer or TemplateRenderer()

    def upload_page(
        self,
        *,
        active_tasks: list[Task],
        recent_tasks: list[Task],
        max_upload_bytes: int,
        toast: Optional[str] = None,
        error: Optional[str] = None,
    ) -> str:
        preset_chips = "".join(
            f'<button type="button" class="preset-chip {"active" if abs(p.value - 0.88) < 0.01 else ""}" '
            f'data-preset-val="{p.value:.2f}">{esc(p.short_name)} ({round(p.value * 100)}%)</button>'
            for p in reversed(DENOISE_PRESETS)
        )
        accept = "video/*,audio/*," + ",".join((*VIDEO_EXTENSIONS, *AUDIO_EXTENSIONS))
        return self._renderer.render_page(
            template_name="upload.html",
            page_title="ClearVoice AI — Speech Enhancement & Disturbance Removal",
            current_path="/",
            toast=toast,
            error=error,
            context={
                "active_section_html": _render_active_jobs(active_tasks, "/", show_kind=True),
                "recent_section_html": _render_recent_cards(recent_tasks),
                "max_upload_bytes": max_upload_bytes,
                "max_upload_label": format_bytes(max_upload_bytes),
                "accept_attr": accept,
                "preset_chips_html": SafeHtml(preset_chips),
                "video_extensions_json": json_for_script(list(VIDEO_EXTENSIONS)),
                "audio_extensions_json": json_for_script(list(AUDIO_EXTENSIONS)),
                "presets_json": json_for_script([p.to_client_dict() for p in DENOISE_PRESETS]),
            },
        )

    def processing_page(self, *, task: Task, toast: Optional[str] = None) -> str:
        pill_cls = "badge-danger" if task.status == "FAILED" else ("badge-warn" if task.status == "STOPPED" else "badge-accent")
        stages = (
            ("DECODE", "1. Decode", "Decode audio stream" if task.kind == "audio" else "Extract 16 kHz audio"),
            ("PROFILING", "2. Profiling", "Rumble, hum & noise floor"),
            ("DENOISE", "3. Denoise", "GTCRN neural + DSP"),
            ("INTEGRITY", "4. Integrity", "Band & pitch check"),
            ("PACKAGING", "5. Package", "WAV master + MP3" if task.kind == "audio" else "Lossless video remux"),
        )
        stage_cards = "".join(
            f'<div class="stage-step" data-stage-key="{key}">'
            f'<div style="font-weight:700;">{title}</div>'
            f'<div class="subtitle" style="font-size:0.78rem; margin-top:2px;">{desc}</div></div>'
            for key, title, desc in stages
        )
        return self._renderer.render_page(
            template_name="processing.html",
            page_title=f"Processing {task.title} — ClearVoice AI",
            current_path=f"/processing/{task.id}/",
            toast=toast,
            context={
                "task_id": task.id,
                "title": task.title,
                "kind_label": "Audio-only recording" if task.kind == "audio" else "Video recording",
                "preset_name": task.preset_name,
                "file_size_label": format_bytes(task.file_size_bytes),
                "status": task.status,
                "pill_cls": pill_cls,
                "progress": task.progress,
                "status_message": task.status_message,
                "error_message": task.error_message or "",
                "error_hidden_cls": "" if task.error_message else "hidden",
                "stop_hidden_cls": "" if task.is_active else "hidden",
                "retry_hidden_cls": "" if task.status in ("STOPPED", "FAILED") else "hidden",
                "stage_cards_html": SafeHtml(stage_cards),
                "initial_stage_json": json_for_script({"stage": task.stage, "status": task.status}),
            },
        )

    def result_page(self, *, task: Task, toast: Optional[str] = None) -> str:
        tid = esc(task.id)
        integrity = task.metrics.integrity if task.metrics else None
        sr_khz = round(task.metrics.sample_rate / 1000) if task.metrics and task.metrics.sample_rate else 16

        orig_player = (
            f'<video id="orig-player" controls playsinline preload="metadata" src="/media/task/{tid}/input"></video>'
            if task.kind == "video"
            else f'<audio id="orig-player" controls preload="metadata" src="/media/task/{tid}/input"></audio>'
        )
        if task.kind == "video" and task.output_video_rel_path:
            clean_player = f'<video id="clean-player" controls playsinline preload="metadata" src="/media/task/{tid}/video"></video>'
        elif task.output_audio_mp3_rel_path:
            clean_player = f'<audio id="clean-player" controls preload="metadata" src="/media/task/{tid}/mp3"></audio>'
        else:
            clean_player = f'<audio id="clean-player" controls preload="metadata" src="/media/task/{tid}/wav"></audio>'

        dl_buttons: list[str] = []
        if task.kind == "video" and task.output_video_rel_path:
            dl_buttons.append(f'<a href="/media/task/{tid}/video?dl=1" class="btn btn-primary">Download Enhanced Video</a>')
        if task.output_audio_mp3_rel_path:
            dl_buttons.append(f'<a href="/media/task/{tid}/mp3?dl=1" class="btn btn-primary">Download Enhanced MP3</a>')
        if task.output_audio_rel_path:
            dl_buttons.append(f'<a href="/media/task/{tid}/wav?dl=1" class="btn btn-secondary">Download Lossless WAV Master ({sr_khz} kHz)</a>')

        refusal_html = SafeHtml("")
        if integrity and integrity.refusal_reason:
            refusal_html = SafeHtml(
                f'<div class="alert alert-info" style="margin-bottom:16px;">'
                f'<strong>Measurement note:</strong> {esc(integrity.refusal_reason)}</div>'
            )

        bands_html = SafeHtml("")
        if integrity and integrity.bands:
            rows = "".join(
                f'<tr><td><strong>{esc(b.label)}</strong></td><td>{esc(b.range_label)}</td>'
                f'<td>{esc(b.before_db)} dB</td><td>{esc(b.after_db)} dB</td>'
                f'<td><span class="badge {"badge-ok" if b.change_db < -1 else ""}">'
                f'{"+" if b.change_db > 0 else ""}{esc(b.change_db)} dB</span></td></tr>'
                for b in integrity.bands
            )
            bands_html = SafeHtml(
                f'<div class="band-table-wrap"><table class="band-table">'
                f'<thead><tr><th>Frequency Band</th><th>Range</th><th>Before</th><th>After</th><th>Change</th></tr></thead>'
                f'<tbody>{rows}</tbody></table></div>'
            )

        payload = {
            "title": task.title,
            "preset": task.preset_name,
            "duration": format_duration(task.duration_sec),
            "noiseBefore": integrity.noise_floor_before_db if integrity else None,
            "noiseAfter": integrity.noise_floor_after_db if integrity else None,
            "noiseDrop": integrity.noise_drop_db if integrity else None,
            "pitchPct": integrity.pitch_agreement_pct if integrity else None,
            "waveformBefore": integrity.waveform_before if integrity else [],
            "waveformAfter": integrity.waveform_after if integrity else [],
        }

        def _fmt(val: Any, suffix: str = "", prefix: str = "") -> str:
            return "N/A" if val is None else f"{prefix}{val}{suffix}"

        return self._renderer.render_page(
            template_name="result.html",
            page_title=f"{task.title} — Results | ClearVoice AI",
            current_path=f"/result/{task.id}/",
            toast=toast,
            context={
                "task_id": task.id,
                "title": task.title,
                "kind_label": "Audio Recording" if task.kind == "audio" else "Video Recording",
                "preset_name": task.preset_name,
                "duration_label": format_duration(task.duration_sec),
                "file_size_label": format_bytes(task.file_size_bytes),
                "orig_player_html": SafeHtml(orig_player),
                "clean_player_html": SafeHtml(clean_player),
                "download_buttons_html": SafeHtml("".join(dl_buttons)),
                "analyzed_seconds": integrity.analyzed_seconds if integrity else 60,
                "refusal_html": refusal_html,
                "stat_before": _fmt(integrity.noise_floor_before_db if integrity else None, " dB"),
                "stat_after": _fmt(integrity.noise_floor_after_db if integrity else None, " dB"),
                "stat_drop": _fmt(integrity.noise_drop_db if integrity else None, " dB", "-"),
                "stat_pitch": _fmt(integrity.pitch_agreement_pct if integrity else None, "%"),
                "bands_html": bands_html,
                "integrity_json": json_for_script(payload),
            },
        )

    def library_page(
        self,
        *,
        tasks: list[Task],
        active_tasks: list[Task],
        filters: TaskFilters,
        toast: Optional[str] = None,
        error: Optional[str] = None,
    ) -> str:
        delete_all = SafeHtml(
            '<form method="post" action="/library/delete-all/" '
            'data-confirm="Delete ALL finished recordings and remove their files from disk?" '
            'data-confirm-title="Clear All Recordings">'
            '<button type="submit" class="btn btn-danger btn-sm">Delete All</button></form>'
            if tasks
            else ""
        )

        if not tasks:
            list_html = SafeHtml(
                '<section class="card" style="text-align:center; padding:40px 20px;">'
                '<h2>No recordings match this view</h2>'
                '<p class="subtitle">Upload a video or audio recording to get started, or reset your filters.</p>'
                '<div style="margin-top:16px; display:flex; gap:10px; justify-content:center; flex-wrap:wrap;">'
                '<a href="/" class="btn btn-primary">Upload Recording</a>'
                '<a href="/library/" class="btn btn-secondary">Reset Filters</a></div></section>'
            )
        else:
            cards = [self._render_library_card(t) for t in tasks]
            list_html = SafeHtml(
                '<form id="bulk-delete-form" method="post" action="/library/bulk-delete/" '
                'data-confirm="Delete the selected recordings and their files?" '
                'data-confirm-title="Bulk Delete Recordings">'
                '<div id="bulk-bar" class="card hidden" style="display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; padding:14px 18px;">'
                '<span id="bulk-count" style="font-weight:600;">0 selected</span>'
                '<button type="submit" class="btn btn-danger btn-sm">Delete Selected</button></div>'
                f'<div class="library-grid">{"".join(cards)}</div></form>'
            )

        def _sel(actual: str, expected: str) -> str:
            return "selected" if actual == expected else ""

        return self._renderer.render_page(
            template_name="library.html",
            page_title="My Recordings — ClearVoice AI",
            current_path="/library/",
            toast=toast,
            error=error,
            context={
                "delete_all_html": delete_all,
                "active_section_html": _render_active_jobs(active_tasks, "/library/", show_kind=False),
                "filter_q": filters.query,
                "sel_kind_all": _sel(filters.kind, "all"),
                "sel_kind_video": _sel(filters.kind, "video"),
                "sel_kind_audio": _sel(filters.kind, "audio"),
                "sel_status_completed": _sel(filters.status, "COMPLETED"),
                "sel_status_all": _sel(filters.status, "all"),
                "sel_status_stopped": _sel(filters.status, "STOPPED"),
                "sel_status_failed": _sel(filters.status, "FAILED"),
                "sel_sort_newest": _sel(filters.sort, "newest"),
                "sel_sort_oldest": _sel(filters.sort, "oldest"),
                "sel_sort_noise": _sel(filters.sort, "noise"),
                "sel_sort_size": _sel(filters.sort, "size"),
                "list_html": list_html,
            },
        )

    def _render_library_card(self, item: Task) -> str:
        tid = esc(item.id)
        title = esc(item.title)
        if item.kind == "video":
            thumb = (
                f'<div class="video-thumb"><img src="/media/task/{tid}/thumb" alt="{title} thumbnail" loading="lazy" /></div>'
                if item.thumbnail_rel_path
                else '<div class="video-thumb"><span class="subtitle">Video Recording</span></div>'
            )
        else:
            preview = ""
            if item.status == "COMPLETED" and (item.output_audio_mp3_rel_path or item.output_audio_rel_path):
                ak = "mp3" if item.output_audio_mp3_rel_path else "wav"
                preview = f'<audio controls preload="none" style="width:100%;" src="/media/task/{tid}/{ak}"></audio>'
            thumb = f'<div class="video-thumb" style="padding:16px; flex-direction:column; gap:8px;"><span class="badge badge-accent">Audio Recording</span>{preview}</div>'

        checkbox = f'<input type="checkbox" name="task_ids" value="{tid}" class="bulk-checkbox" /><span>Select</span>' if not item.is_active else ""
        status_cls = "badge-ok" if item.status == "COMPLETED" else ("badge-danger" if item.status == "FAILED" else "badge-warn")

        chips: list[str] = []
        if item.metrics:
            if item.metrics.noise_reduction_db is not None:
                chips.append(f'<span class="badge badge-ok">-{esc(item.metrics.noise_reduction_db)} dB noise</span>')
            if item.metrics.pitch_agreement_pct is not None:
                chips.append(f'<span class="badge">{esc(item.metrics.pitch_agreement_pct)}% pitch match</span>')
        metrics_html = f'<div style="display:flex; flex-wrap:wrap; gap:6px;">{"".join(chips)}</div>' if chips else ""

        if item.status == "COMPLETED":
            primary = f'<a href="/result/{tid}/" class="btn btn-primary btn-sm" style="flex:1;">Open</a>'
        elif item.status in ("STOPPED", "FAILED"):
            primary = f'<form method="post" action="/tasks/{tid}/retry/" style="flex:1;"><button type="submit" class="btn btn-primary btn-sm btn-block">Retry</button></form>'
        else:
            primary = f'<a href="/processing/{tid}/" class="btn btn-secondary btn-sm" style="flex:1;">Progress</a>'

        delete_btn = (
            f'<form method="post" action="/tasks/{tid}/delete/" data-confirm="Delete &quot;{title}&quot;?" data-confirm-title="Delete Recording">'
            f'<button type="submit" class="btn btn-danger btn-sm">Delete</button></form>'
            if not item.is_active
            else ""
        )

        return (
            f'<article class="video-card">{thumb}<div class="video-card-body">'
            f'<div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">'
            f'<label style="display:inline-flex; align-items:center; gap:6px; font-size:0.84rem; cursor:pointer;">{checkbox}</label>'
            f'<span class="badge {status_cls}">{esc(item.status)}</span></div>'
            f'<h3 style="margin:0; word-break:break-word;">{title}</h3>'
            f'<div class="subtitle" style="font-size:0.84rem; margin:0;">'
            f'{esc(item.preset_name)} • {esc(format_duration(item.duration_sec))} • {esc(format_bytes(item.file_size_bytes))}</div>'
            f'{metrics_html}<div class="video-card-actions">{primary}{delete_btn}</div></div></article>'
        )

    def offline_page(self) -> str:
        return self._renderer.render_page(
            template_name="offline.html",
            page_title="Offline Mobile Studio — ClearVoice AI",
            current_path="/offline-studio",
            context={},
        )
