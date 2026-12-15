"""
Neural GTCRN speech denoiser adapter (`models/gtcrn_simple.onnx`).

Accepts explicit model and worker paths from `PipelineSettings` (no global
environment reads). Supports:
1. Native Python `sherpa_onnx` package when installed locally.
2. The bundled `scripts/gtcrn_worker.mjs` bridge when `node` + `sherpa-onnx-node` exist.

Raises `NeuralBackendUnavailableError` when neither backend is usable so the
calling engine can intentionally fall back to pure-Python MMSE-LSA DSP.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Optional

from .ffmpeg_utils import AudioBuffer, JobStoppedError, PipelineError, StopCheck, read_wav_pcm16, write_wav_pcm16

logger = logging.getLogger(__name__)


class NeuralBackendUnavailableError(PipelineError):
    """Raised when the GTCRN model or its ONNX execution runtime is unavailable."""


class NeuralDenoiser:
    """Runs the 16 kHz GTCRN neural speech isolation model."""

    def __init__(
        self,
        model_path: Optional[Path],
        worker_script: Optional[Path] = None,
    ) -> None:
        self._model_path = model_path
        self._worker_script = worker_script

    def _require_model_path(self) -> Path:
        if self._model_path and self._model_path.is_file():
            return self._model_path
        raise NeuralBackendUnavailableError(f"GTCRN model file not found: {self._model_path}")

    def denoise_16k(
        self,
        audio: AudioBuffer,
        *,
        passes: int = 1,
        on_progress: Optional[Callable[[int], None]] = None,
        check_stop: Optional[StopCheck] = None,
    ) -> AudioBuffer:
        """
        Execute 1–2 streaming GTCRN passes on mono 16 kHz audio.

        Returns an `AudioBuffer` aligned to the input length.
        """
        if audio.sample_rate != 16000:
            raise NeuralBackendUnavailableError(
                f"GTCRN requires 16 kHz audio (got {audio.sample_rate} Hz)."
            )
        if not audio.samples:
            return AudioBuffer(samples=[], sample_rate=16000)

        model_path = self._require_model_path()
        clamped_passes = max(1, min(2, passes))

        try:
            import sherpa_onnx  # noqa: F401  # type: ignore[import-not-found]
            return self._run_python_sherpa(audio, model_path, clamped_passes, on_progress, check_stop)
        except ImportError:
            logger.debug("Python sherpa_onnx not installed; trying bundled ONNX worker.")
            return self._run_node_worker(audio, model_path, clamped_passes, on_progress, check_stop)

    def _run_python_sherpa(
        self,
        audio: AudioBuffer,
        model_path: Path,
        passes: int,
        on_progress: Optional[Callable[[int], None]],
        check_stop: Optional[StopCheck],
    ) -> AudioBuffer:
        import sherpa_onnx  # type: ignore[import-not-found]

        cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(
            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(model_path)),
                num_threads=2,
                debug=0,
                provider="cpu",
            )
        )
        denoiser = sherpa_onnx.OnlineSpeechDenoiser(cfg)
        chunk_size = 16000
        current = audio.samples

        for p in range(passes):
            denoiser.reset()
            out: list[float] = []
            pass_start = (p / passes) * 100.0
            pass_span = 100.0 / passes
            for pos in range(0, len(current), chunk_size):
                if check_stop and check_stop():
                    raise JobStoppedError()
                res = denoiser.run(current[pos : pos + chunk_size], 16000)
                out.extend(res.samples)
                if on_progress:
                    frac = min(pos + chunk_size, len(current)) / max(1, len(current))
                    on_progress(min(99, round(pass_start + frac * pass_span)))
            out.extend(denoiser.flush().samples)
            if len(out) < len(current):
                out.extend([0.0] * (len(current) - len(out)))
            current = out[: len(current)]

        return AudioBuffer(samples=current, sample_rate=16000)

    def _run_node_worker(
        self,
        audio: AudioBuffer,
        model_path: Path,
        passes: int,
        on_progress: Optional[Callable[[int], None]],
        check_stop: Optional[StopCheck],
    ) -> AudioBuffer:
        node_bin = shutil.which("node")
        if not node_bin or not self._worker_script or not self._worker_script.is_file():
            raise NeuralBackendUnavailableError("No GTCRN ONNX runtime available.")

        with tempfile.TemporaryDirectory(prefix="clearvoice_gtcrn_") as tmpdir:
            in_wav = Path(tmpdir) / "in.wav"
            out_wav = Path(tmpdir) / "out.wav"
            write_wav_pcm16(in_wav, audio)

            proc = subprocess.Popen(
                [node_bin, str(self._worker_script), str(model_path), str(in_wav), str(out_wav), str(passes)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            )

            stop_event = threading.Event()
            stopped = False

            def _watch_cancellation() -> None:
                nonlocal stopped
                while proc.poll() is None and not stop_event.is_set():
                    if check_stop and check_stop():
                        stopped = True
                        proc.terminate()
                        return
                    stop_event.wait(0.25)

            watcher = threading.Thread(target=_watch_cancellation, daemon=True)
            watcher.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    text = line.strip()
                    if text.startswith("PROGRESS:") and on_progress:
                        try:
                            on_progress(min(99, max(0, int(text.split(":", 1)[1]))))
                        except ValueError:
                            continue
                stderr = proc.stderr.read() if proc.stderr else ""
                proc.wait()
            finally:
                stop_event.set()
                watcher.join(timeout=1.0)

            if stopped:
                raise JobStoppedError()
            if proc.returncode != 0 or not out_wav.is_file():
                raise NeuralBackendUnavailableError(
                    f"GTCRN worker exited with code {proc.returncode}: {stderr[-400:]}"
                )

            result = read_wav_pcm16(out_wav)
            samples = result.samples
            if len(samples) < len(audio.samples):
                samples = samples + [0.0] * (len(audio.samples) - len(samples))
            return AudioBuffer(samples=samples[: len(audio.samples)], sample_rate=16000)
