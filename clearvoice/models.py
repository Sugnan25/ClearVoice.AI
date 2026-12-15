"""
Typed domain models shared across storage, services, pipeline, and web layers.

Centralizing these dataclasses defines explicit input/output contracts so every
layer agrees on field names, optionality, and JSON serialization format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional

TaskStatus = Literal["PENDING", "PROCESSING", "COMPLETED", "FAILED", "STOPPED"]
TaskKind = Literal["video", "audio"]
PipelineStage = Literal["QUEUED", "DECODE", "PROFILING", "DENOISE", "INTEGRITY", "PACKAGING", "DONE"]


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as an ISO-8601 string ending in `Z`."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class BandReport:
    """Power delta summary for one frequency band."""
    id: str
    label: str
    range_label: str
    before_db: float
    after_db: float
    change_db: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "rangeLabel": self.range_label,
            "beforeDb": self.before_db,
            "afterDb": self.after_db,
            "changeDb": self.change_db,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BandReport:
        return cls(
            id=str(raw["id"]),
            label=str(raw["label"]),
            range_label=str(raw["rangeLabel"]),
            before_db=float(raw["beforeDb"]),
            after_db=float(raw["afterDb"]),
            change_db=float(raw["changeDb"]),
        )


@dataclass(frozen=True)
class IntegrityReport:
    """Before/after acoustic quality comparison computed on up to 60s of audio."""
    analyzed_seconds: float
    sufficient_length: bool
    is_silent: bool
    has_noise_gaps: bool
    refusal_reason: Optional[str]
    noise_floor_before_db: Optional[float]
    noise_floor_after_db: Optional[float]
    noise_drop_db: Optional[float]
    pitch_agreement_pct: Optional[float]
    voiced_frames_count: int
    speech_distortion_pct: Optional[float]
    bands: list[BandReport] = field(default_factory=list)
    waveform_before: list[float] = field(default_factory=list)
    waveform_after: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyzedSeconds": self.analyzed_seconds,
            "sufficientLength": self.sufficient_length,
            "isSilent": self.is_silent,
            "hasNoiseGaps": self.has_noise_gaps,
            "refusalReason": self.refusal_reason,
            "noiseFloorBeforeDb": self.noise_floor_before_db,
            "noiseFloorAfterDb": self.noise_floor_after_db,
            "noiseDropDb": self.noise_drop_db,
            "pitchAgreementPct": self.pitch_agreement_pct,
            "voicedFramesCount": self.voiced_frames_count,
            "speechDistortionPct": self.speech_distortion_pct,
            "bands": [b.to_dict() for b in self.bands],
            "waveformBefore": self.waveform_before,
            "waveformAfter": self.waveform_after,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> IntegrityReport:
        return cls(
            analyzed_seconds=float(raw.get("analyzedSeconds", 0.0)),
            sufficient_length=bool(raw.get("sufficientLength", False)),
            is_silent=bool(raw.get("isSilent", False)),
            has_noise_gaps=bool(raw.get("hasNoiseGaps", False)),
            refusal_reason=raw.get("refusalReason"),
            noise_floor_before_db=raw.get("noiseFloorBeforeDb"),
            noise_floor_after_db=raw.get("noiseFloorAfterDb"),
            noise_drop_db=raw.get("noiseDropDb"),
            pitch_agreement_pct=raw.get("pitchAgreementPct"),
            voiced_frames_count=int(raw.get("voicedFramesCount", 0)),
            speech_distortion_pct=raw.get("speechDistortionPct"),
            bands=[BandReport.from_dict(b) for b in (raw.get("bands") or [])],
            waveform_before=list(raw.get("waveformBefore") or []),
            waveform_after=list(raw.get("waveformAfter") or []),
        )


@dataclass(frozen=True)
class TaskMetrics:
    """Top-level acoustic metrics attached to a completed `Task`."""
    input_kind: str
    sample_rate: int
    duration_sec: float
    noise_floor_before_db: Optional[float]
    noise_floor_after_db: Optional[float]
    noise_reduction_db: Optional[float]
    speech_distortion_pct: Optional[float]
    pitch_agreement_pct: Optional[float]
    integrity: Optional[IntegrityReport] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputKind": self.input_kind,
            "sampleRate": self.sample_rate,
            "durationSec": self.duration_sec,
            "noiseFloorBeforeDb": self.noise_floor_before_db,
            "noiseFloorAfterDb": self.noise_floor_after_db,
            "noiseReductionDb": self.noise_reduction_db,
            "speechDistortionPct": self.speech_distortion_pct,
            "pitchAgreementPct": self.pitch_agreement_pct,
            "integrity": self.integrity.to_dict() if self.integrity else None,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TaskMetrics:
        raw_integrity = raw.get("integrity")
        return cls(
            input_kind=str(raw.get("inputKind", "audio")),
            sample_rate=int(raw.get("sampleRate", 16000)),
            duration_sec=float(raw.get("durationSec", 0.0)),
            noise_floor_before_db=raw.get("noiseFloorBeforeDb"),
            noise_floor_after_db=raw.get("noiseFloorAfterDb"),
            noise_reduction_db=raw.get("noiseReductionDb"),
            speech_distortion_pct=raw.get("speechDistortionPct"),
            pitch_agreement_pct=raw.get("pitchAgreementPct"),
            integrity=IntegrityReport.from_dict(raw_integrity) if isinstance(raw_integrity, dict) else None,
        )


@dataclass
class Task:
    """Persistent representation of a single media enhancement job."""
    id: str
    title: str
    original_filename: str
    kind: str
    status: str
    stage: str
    progress: int
    status_message: str
    aggressiveness: float
    preset_name: str
    file_size_bytes: int
    created_at: str
    updated_at: str
    duration_sec: Optional[float] = None
    completed_at: Optional[str] = None
    stop_requested: bool = False
    worker_active: bool = True
    error_message: Optional[str] = None
    input_media_rel_path: Optional[str] = None
    thumbnail_rel_path: Optional[str] = None
    original_wav_rel_path: Optional[str] = None
    output_video_rel_path: Optional[str] = None
    output_audio_rel_path: Optional[str] = None
    output_audio_mp3_rel_path: Optional[str] = None
    metrics: Optional[TaskMetrics] = None

    @property
    def is_active(self) -> bool:
        """True while the task is queued or actively running."""
        return self.status in ("PENDING", "PROCESSING")

    def media_rel_paths(self) -> tuple[Optional[str], ...]:
        """All relative media paths associated with this task."""
        return (
            self.input_media_rel_path,
            self.thumbnail_rel_path,
            self.original_wav_rel_path,
            self.output_video_rel_path,
            self.output_audio_rel_path,
            self.output_audio_mp3_rel_path,
        )

    def output_rel_paths(self) -> tuple[Optional[str], ...]:
        """Intermediate and output paths cleared before retrying a job."""
        return (
            self.original_wav_rel_path,
            self.output_video_rel_path,
            self.output_audio_rel_path,
            self.output_audio_mp3_rel_path,
        )

    def to_storage_dict(self) -> dict[str, Any]:
        """Serialize to the canonical `media/tasks.json` schema."""
        return {
            "id": self.id,
            "title": self.title,
            "originalFilename": self.original_filename,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "statusMessage": self.status_message,
            "aggressiveness": self.aggressiveness,
            "presetName": self.preset_name,
            "fileSizeBytes": self.file_size_bytes,
            "durationSec": self.duration_sec,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "completedAt": self.completed_at,
            "stopRequested": self.stop_requested,
            "workerActive": self.worker_active,
            "errorMessage": self.error_message,
            "inputMediaRelPath": self.input_media_rel_path,
            "thumbnailRelPath": self.thumbnail_rel_path,
            "originalWavRelPath": self.original_wav_rel_path,
            "outputVideoRelPath": self.output_video_rel_path,
            "outputAudioRelPath": self.output_audio_rel_path,
            "outputAudioMp3RelPath": self.output_audio_mp3_rel_path,
            "metrics": self.metrics.to_dict() if self.metrics else None,
        }

    def to_status_payload(self) -> dict[str, Any]:
        """Serialize to the snake_case JSON schema expected by polling APIs."""
        return {
            "id": self.id,
            "title": self.title,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "status_message": self.status_message,
            "error_message": self.error_message,
            "worker_active": self.worker_active,
            "stop_requested": self.stop_requested,
            "preset_name": self.preset_name,
            "aggressiveness": self.aggressiveness,
            "result_url": f"/result/{self.id}/",
            "processing_url": f"/processing/{self.id}/",
            "metrics": (
                {
                    "noise_reduction_db": self.metrics.noise_reduction_db,
                    "pitch_agreement_pct": self.metrics.pitch_agreement_pct,
                    "speech_distortion_pct": self.metrics.speech_distortion_pct,
                }
                if self.metrics
                else None
            ),
        }

    @classmethod
    def from_storage_dict(cls, raw: dict[str, Any]) -> Task:
        """Hydrate a `Task` from a `media/tasks.json` dictionary."""
        raw_metrics = raw.get("metrics")
        now = utc_now_iso()
        return cls(
            id=str(raw["id"]),
            title=str(raw.get("title", "Untitled Recording")),
            original_filename=str(raw.get("originalFilename", "recording.bin")),
            kind=str(raw.get("kind", "audio")),
            status=str(raw.get("status", "FAILED")),
            stage=str(raw.get("stage", "QUEUED")),
            progress=int(raw.get("progress", 0)),
            status_message=str(raw.get("statusMessage", "")),
            aggressiveness=float(raw.get("aggressiveness", 0.88)),
            preset_name=str(raw.get("presetName", "Balanced (Recommended)")),
            file_size_bytes=int(raw.get("fileSizeBytes", 0)),
            duration_sec=raw.get("durationSec"),
            created_at=str(raw.get("createdAt", now)),
            updated_at=str(raw.get("updatedAt", now)),
            completed_at=raw.get("completedAt"),
            stop_requested=bool(raw.get("stopRequested", False)),
            worker_active=bool(raw.get("workerActive", False)),
            error_message=raw.get("errorMessage"),
            input_media_rel_path=raw.get("inputMediaRelPath"),
            thumbnail_rel_path=raw.get("thumbnailRelPath"),
            original_wav_rel_path=raw.get("originalWavRelPath"),
            output_video_rel_path=raw.get("outputVideoRelPath"),
            output_audio_rel_path=raw.get("outputAudioRelPath"),
            output_audio_mp3_rel_path=raw.get("outputAudioMp3RelPath"),
            metrics=TaskMetrics.from_dict(raw_metrics) if isinstance(raw_metrics, dict) else None,
        )


@dataclass(frozen=True)
class TaskFilters:
    """Search, filter, and sort criteria for the recordings library."""
    query: str = ""
    kind: str = "all"
    status: str = "COMPLETED"
    sort: str = "newest"

    def to_template_dict(self) -> dict[str, str]:
        return {
            "q": self.query,
            "kind": self.kind,
            "status": self.status,
            "sort": self.sort,
        }
