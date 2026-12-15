"""
Background task pipeline runner with dependency injection and cooperative stop.

Orchestrates the five explicit stages:
  DECODE -> PROFILING -> DENOISE -> INTEGRITY -> PACKAGING -> DONE
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

from ..config import AppSettings, resolve_preset
from ..models import IntegrityReport, Task, TaskMetrics, utc_now_iso
from ..store import MediaStorage, TaskRepository
from .denoise_engine import SpeechEnhancementEngine
from .ffmpeg_utils import (
    AudioBuffer,
    FfmpegMediaClient,
    JobStoppedError,
    PipelineError,
    read_wav_pcm16,
    write_wav_pcm16,
)
from .integrity import measure_quality
from .neural_denoiser import NeuralDenoiser

logger = logging.getLogger(__name__)


class TaskPipelineRunner:
    """Executes enhancement jobs asynchronously in background daemon threads."""

    def __init__(
        self,
        repository: TaskRepository,
        media_storage: MediaStorage,
        settings: AppSettings,
    ) -> None:
        self._repo = repository
        self._media = media_storage
        self._settings = settings
        self._ffmpeg = FfmpegMediaClient(settings.pipeline, settings.paths.base_dir)
        self._neural = NeuralDenoiser(
            model_path=settings.pipeline.gtcrn_model_path,
            worker_script=settings.pipeline.gtcrn_worker_script,
        )

    def enqueue(self, task_id: str) -> None:
        """Spawn a daemon thread to process `task_id` without blocking HTTP replies."""
        worker = threading.Thread(
            target=self._run,
            args=(task_id,),
            daemon=True,
            name=f"cv-{task_id[:8]}",
        )
        worker.start()

    def _is_stop_requested(self, task_id: str) -> bool:
        current = self._repo.get(task_id)
        return current is None or current.stop_requested

    def _check_stop(self, task_id: str) -> None:
        if self._is_stop_requested(task_id):
            raise JobStoppedError()

    def _run(self, task_id: str) -> None:
        task = self._repo.get(task_id)
        if task is None:
            return
        if self._is_stop_requested(task_id):
            self._mark_stopped(task, "Stopped before processing began.")
            return

        preset = resolve_preset(task.aggressiveness)
        self._repo.update(
            task_id,
            status="PROCESSING",
            stage="DECODE",
            progress=5,
            worker_active=True,
            error_message=None,
            preset_name=preset.name,
            status_message=(
                "Extracting 16 kHz mono audio track…"
                if task.kind == "video"
                else "Decoding audio to 16 kHz mono PCM…"
            ),
        )

        input_path = self._media.resolve_safe(task.input_media_rel_path)
        if input_path is None or not input_path.is_file():
            self._repo.update(
                task_id,
                status="FAILED",
                worker_active=False,
                error_message="Source media file is missing or invalid.",
                status_message="Source media file is missing.",
            )
            return

        try:
            effective_kind, orig_audio, orig_wav_rel = self._stage_decode(task, input_path)
            self._check_stop(task_id)

            enhanced_audio, clean_wav_rel = self._stage_enhance(task, orig_audio)
            self._check_stop(task_id)

            integrity = self._stage_integrity(task_id, orig_audio, enhanced_audio)
            self._check_stop(task_id)

            out_video_rel, out_mp3_rel = self._stage_package(task, effective_kind, input_path, clean_wav_rel)
            self._check_stop(task_id)

            metrics = TaskMetrics(
                input_kind=effective_kind,
                sample_rate=enhanced_audio.sample_rate,
                duration_sec=orig_audio.duration_sec,
                noise_floor_before_db=integrity.noise_floor_before_db if integrity else None,
                noise_floor_after_db=integrity.noise_floor_after_db if integrity else None,
                noise_reduction_db=integrity.noise_drop_db if integrity else None,
                speech_distortion_pct=integrity.speech_distortion_pct if integrity else None,
                pitch_agreement_pct=integrity.pitch_agreement_pct if integrity else None,
                integrity=integrity,
            )
            self._repo.update(
                task_id,
                status="COMPLETED",
                stage="DONE",
                progress=100,
                worker_active=False,
                completed_at=utc_now_iso(),
                output_video_rel_path=out_video_rel,
                output_audio_mp3_rel_path=out_mp3_rel,
                status_message="Enhancement complete.",
                metrics=metrics,
            )
        except Exception as exc:
            current = self._repo.get(task_id)
            if isinstance(exc, JobStoppedError) or (current and current.stop_requested):
                if current:
                    self._mark_stopped(current, "Stopped by user. Partial outputs removed.")
                return
            logger.exception("Pipeline failed for task %s", task_id)
            if current:
                self._repo.clear_partial_outputs(current)
            self._repo.update(
                task_id,
                status="FAILED",
                worker_active=False,
                error_message=str(exc) or "Unexpected processing error.",
                status_message="Processing failed.",
            )

    def _mark_stopped(self, task: Task, message: str) -> None:
        self._repo.clear_partial_outputs(task)
        self._repo.update(
            task.id,
            status="STOPPED",
            worker_active=False,
            stop_requested=False,
            status_message=message,
        )

    def _stage_decode(self, task: Task, input_path: Path) -> tuple[str, AudioBuffer, str]:
        probe = self._ffmpeg.probe(input_path)
        if not probe.has_audio:
            raise PipelineError("The uploaded file does not contain an audio stream to enhance.")

        effective_kind = "video" if probe.has_video else "audio"
        self._repo.update(task.id, kind=effective_kind, duration_sec=probe.duration_sec or None)

        if effective_kind == "video" and not task.thumbnail_rel_path:
            thumb_path = self._settings.paths.thumbs_dir / f"{task.id}.png"
            if self._ffmpeg.extract_thumbnail(input_path, thumb_path):
                self._repo.update(task.id, thumbnail_rel_path=f"thumbs/{task.id}.png")

        self._check_stop(task.id)
        orig_wav_rel = f"work/{task.id}_orig.wav"
        orig_wav_path = self._media.resolve_safe(orig_wav_rel)
        assert orig_wav_path is not None

        self._ffmpeg.extract_audio_wav(
            input_path,
            orig_wav_path,
            check_stop=lambda: self._is_stop_requested(task.id),
        )
        self._repo.update(
            task.id,
            original_wav_rel_path=orig_wav_rel,
            stage="PROFILING",
            progress=18,
            status_message="Profiling noise floor and speaker frequencies…",
        )
        return effective_kind, read_wav_pcm16(orig_wav_path), orig_wav_rel

    def _stage_enhance(self, task: Task, orig_audio: AudioBuffer) -> tuple[AudioBuffer, str]:
        engine = SpeechEnhancementEngine(
            sample_rate=orig_audio.sample_rate,
            neural_denoiser=self._neural,
        )

        def on_progress(stage: str, pct: int, message: str) -> None:
            overall = (18 + round((pct / 100.0) * 12)) if stage == "PROFILING" else (30 + round((pct / 100.0) * 48))
            self._repo.update(task.id, stage=stage, progress=overall, status_message=message)

        enhanced_samples = engine.enhance(
            orig_audio.samples,
            task.aggressiveness,
            on_progress=on_progress,
            check_stop=lambda: self._is_stop_requested(task.id),
        )
        enhanced_audio = AudioBuffer(samples=enhanced_samples, sample_rate=orig_audio.sample_rate)

        clean_wav_rel = f"outputs/{task.id}_clean.wav"
        clean_wav_path = self._media.resolve_safe(clean_wav_rel)
        assert clean_wav_path is not None
        write_wav_pcm16(clean_wav_path, enhanced_audio)

        self._repo.update(
            task.id,
            output_audio_rel_path=clean_wav_rel,
            stage="INTEGRITY",
            progress=82,
            status_message="Computing before/after spectral integrity evidence…",
        )
        return enhanced_audio, clean_wav_rel

    def _stage_integrity(
        self,
        task_id: str,
        orig_audio: AudioBuffer,
        enhanced_audio: AudioBuffer,
    ) -> Optional[IntegrityReport]:
        try:
            return measure_quality(orig_audio.samples, enhanced_audio.samples, orig_audio.sample_rate)
        except Exception as exc:
            logger.warning("Integrity analysis skipped for %s: %s", task_id, exc)
            return None

    def _stage_package(
        self,
        task: Task,
        effective_kind: str,
        input_path: Path,
        clean_wav_rel: str,
    ) -> tuple[Optional[str], Optional[str]]:
        self._repo.update(
            task.id,
            stage="PACKAGING",
            progress=88,
            status_message=(
                "Remuxing enhanced audio into video stream…"
                if effective_kind == "video"
                else "Encoding MP3 distribution copy from lossless WAV master…"
            ),
        )
        clean_wav_path = self._media.resolve_safe(clean_wav_rel)
        assert clean_wav_path is not None

        if effective_kind == "video":
            orig_ext = Path(task.original_filename).suffix.lower()
            target_ext = orig_ext if orig_ext in (".webm", ".ogv", ".mkv") else ".mp4"
            out_video_path = self._settings.paths.outputs_dir / f"{task.id}_clean{target_ext}"
            actual = self._ffmpeg.remux_video_with_audio(
                input_path,
                clean_wav_path,
                out_video_path,
                check_stop=lambda: self._is_stop_requested(task.id),
            )
            return f"outputs/{actual.name}", None

        out_mp3_path = self._settings.paths.outputs_dir / f"{task.id}_clean.mp3"
        self._ffmpeg.encode_mp3(
            clean_wav_path,
            out_mp3_path,
            check_stop=lambda: self._is_stop_requested(task.id),
        )
        return None, f"outputs/{task.id}_clean.mp3"
