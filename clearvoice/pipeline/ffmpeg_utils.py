"""
FFmpeg / FFprobe media adapter and PCM-16 WAV I/O helpers.

Single responsibility: interact with external FFmpeg/FFprobe binaries and
serialize/deserialize mono 16-bit PCM WAV waveforms using typed contracts
(`AudioBuffer`, `MediaProbeResult`) and explicit exceptions (`PipelineError`,
`JobStoppedError`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import struct
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ..config import PipelineSettings

logger = logging.getLogger(__name__)

StopCheck = Callable[[], bool]


class PipelineError(Exception):
    """Base error raised by any stage in the media processing pipeline."""


class JobStoppedError(PipelineError):
    """Raised when the user requests cancellation of an active job."""

    def __init__(self, message: str = "Job stopped by user") -> None:
        super().__init__(message)


@dataclass(frozen=True)
class MediaProbeResult:
    """Typed summary of media streams discovered in an uploaded file."""
    duration_sec: float
    has_audio: bool
    has_video: bool
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None


@dataclass(frozen=True)
class AudioBuffer:
    """Normalized mono floating-point audio samples in `[-1.0, 1.0]`."""
    samples: list[float]
    sample_rate: int

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate > 0 else 0.0


def _pick_executable(candidates: list[Optional[str]]) -> Optional[str]:
    """Return the first existing executable path from candidate overrides/locations."""
    for candidate in candidates:
        if not candidate:
            continue
        if os.path.isfile(candidate):
            try:
                os.chmod(candidate, 0o755)
            except OSError:
                pass
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _audio_encode_args(ext: str) -> list[str]:
    if ext == ".webm":
        return ["-c:a", "libopus", "-ar", "48000", "-ac", "1", "-b:a", "128k"]
    if ext == ".ogv":
        return ["-c:a", "libvorbis", "-ar", "48000", "-ac", "1", "-q:a", "5"]
    return ["-c:a", "aac", "-ar", "48000", "-ac", "1", "-b:a", "160k"]


def _video_reencode_args(ext: str) -> list[str]:
    if ext == ".webm":
        return ["-c:v", "libvpx", "-crf", "24", "-b:v", "1M", "-pix_fmt", "yuv420p"]
    if ext == ".ogv":
        return ["-c:v", "libtheora", "-q:v", "6"]
    return [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
    ]


class FfmpegMediaClient:
    """Encapsulates FFmpeg/FFprobe binary discovery and command execution."""

    def __init__(self, settings: PipelineSettings, base_dir: Path) -> None:
        self._settings = settings
        self._base_dir = base_dir

    def ffmpeg_bin(self) -> str:
        """Resolve the FFmpeg executable path."""
        return (
            _pick_executable([
                self._settings.ffmpeg_path,
                str(self._base_dir / "node_modules" / "ffmpeg-static" / "ffmpeg"),
                str(self._base_dir / "node_modules" / "@ffmpeg-installer" / "linux-x64" / "ffmpeg"),
                "/usr/bin/ffmpeg",
                "/usr/local/bin/ffmpeg",
                "ffmpeg",
            ])
            or "ffmpeg"
        )

    def ffprobe_bin(self) -> Optional[str]:
        """Resolve the FFprobe executable path, or `None` if unavailable."""
        return _pick_executable([
            self._settings.ffprobe_path,
            str(self._base_dir / "node_modules" / "ffprobe-static" / "bin" / "linux" / "x64" / "ffprobe"),
            "/usr/bin/ffprobe",
            "/usr/local/bin/ffprobe",
            "ffprobe",
        ])

    def run_command(
        self,
        binary: str,
        args: list[str],
        check_stop: Optional[StopCheck] = None,
    ) -> tuple[str, str]:
        """Run a subprocess safely (`shell=False`) with cooperative cancellation."""
        proc = subprocess.Popen(
            [binary, *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )

        stopped = False
        while proc.poll() is None:
            if check_stop and check_stop():
                stopped = True
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(0.25)

        stdout, stderr = proc.communicate()
        if stopped:
            raise JobStoppedError()
        if proc.returncode != 0:
            raise PipelineError(f"{binary} exited with code {proc.returncode}: {stderr[-600:]}")
        return stdout, stderr

    def probe(self, input_path: Path) -> MediaProbeResult:
        """Inspect streams using FFprobe JSON output, falling back to FFmpeg stderr."""
        ffprobe = self.ffprobe_bin()
        if ffprobe:
            try:
                stdout, _ = self.run_command(
                    ffprobe,
                    [
                        "-v", "quiet",
                        "-print_format", "json",
                        "-show_format",
                        "-show_streams",
                        str(input_path),
                    ],
                )
                return self._parse_ffprobe_json(stdout)
            except (PipelineError, ValueError, TypeError) as exc:
                logger.warning("ffprobe failed for %s (%s); falling back to ffmpeg -i.", input_path.name, exc)
        return self._probe_via_ffmpeg_stderr(input_path)

    def _parse_ffprobe_json(self, stdout: str) -> MediaProbeResult:
        data = json.loads(stdout or "{}")
        streams = data.get("streams") or []
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        video_stream = next(
            (
                s for s in streams
                if s.get("codec_type") == "video"
                and (s.get("disposition") or {}).get("attached_pic") != 1
            ),
            None,
        )
        raw_duration = (
            (data.get("format") or {}).get("duration")
            or (audio_stream or {}).get("duration")
            or (video_stream or {}).get("duration")
            or 0
        )
        duration_val = float(raw_duration)
        return MediaProbeResult(
            duration_sec=duration_val if duration_val > 0 else 0.0,
            has_audio=audio_stream is not None,
            has_video=video_stream is not None,
            video_codec=video_stream.get("codec_name") if video_stream else None,
            audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        )

    def _probe_via_ffmpeg_stderr(self, input_path: Path) -> MediaProbeResult:
        proc = subprocess.run(
            [self.ffmpeg_bin(), "-hide_banner", "-i", str(input_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            check=False,
        )
        stderr = proc.stderr
        if not re.search(r"Input #0", stderr, re.IGNORECASE):
            raise PipelineError("Could not inspect the uploaded media file (unrecognized or corrupt media).")

        duration_sec = 0.0
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if dur_match:
            h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
            duration_sec = h * 3600 + m * 60 + s

        video_match = re.search(r"Stream #\d+:\d+[^:]*:\s*Video:\s*([^\s(,]+)", stderr, re.IGNORECASE)
        is_attached_pic = bool(re.search(r"Video:[^\n]*\(attached pic\)", stderr, re.IGNORECASE))
        audio_match = re.search(r"Stream #\d+:\d+[^:]*:\s*Audio:\s*([^\s(,]+)", stderr, re.IGNORECASE)
        has_video = bool(video_match) and not is_attached_pic

        return MediaProbeResult(
            duration_sec=duration_sec,
            has_audio=bool(audio_match),
            has_video=has_video,
            video_codec=video_match.group(1) if has_video and video_match else None,
            audio_codec=audio_match.group(1) if audio_match else None,
        )

    def extract_audio_wav(
        self,
        input_path: Path,
        output_wav_path: Path,
        check_stop: Optional[StopCheck] = None,
        sample_rate: Optional[int] = None,
    ) -> None:
        """Decode the primary audio stream into mono 16-bit PCM WAV."""
        sr = str(sample_rate or self._settings.default_sample_rate)
        ffmpeg = self.ffmpeg_bin()
        try:
            self.run_command(
                ffmpeg,
                [
                    "-y", "-err_detect", "ignore_err",
                    "-i", str(input_path),
                    "-map", "0:a:0",
                    "-vn", "-sn", "-dn",
                    "-ac", "1", "-ar", sr,
                    "-c:a", "pcm_s16le",
                    str(output_wav_path),
                ],
                check_stop,
            )
        except JobStoppedError:
            raise
        except PipelineError as exc:
            logger.warning("Explicit stream map decode failed (%s); retrying auto-select.", exc)
            self.run_command(
                ffmpeg,
                [
                    "-y", "-err_detect", "ignore_err",
                    "-i", str(input_path),
                    "-vn", "-sn", "-dn",
                    "-ac", "1", "-ar", sr,
                    "-c:a", "pcm_s16le",
                    str(output_wav_path),
                ],
                check_stop,
            )

    def extract_thumbnail(self, input_video_path: Path, output_png_path: Path) -> bool:
        """Capture a 640px-wide PNG thumbnail frame; returns `False` if unavailable."""
        ffmpeg = self.ffmpeg_bin()
        attempts = (
            ["-y", "-ss", "00:00:01", "-i", str(input_video_path), "-map", "0:V:0", "-vframes", "1", "-vf", "scale=640:-2", str(output_png_path)],
            ["-y", "-i", str(input_video_path), "-vframes", "1", "-vf", "scale=640:-2", str(output_png_path)],
        )
        for args in attempts:
            try:
                self.run_command(ffmpeg, args)
                if output_png_path.is_file():
                    return True
            except PipelineError as exc:
                logger.debug("Thumbnail attempt failed for %s: %s", input_video_path.name, exc)
        logger.warning("Could not extract thumbnail for %s.", input_video_path.name)
        return False

    def remux_video_with_audio(
        self,
        input_video_path: Path,
        clean_wav_path: Path,
        output_video_path: Path,
        check_stop: Optional[StopCheck] = None,
    ) -> Path:
        """
        Mux enhanced audio back into video with three progressive fallbacks:
        1. Lossless stream copy (`-c:v copy`) — zero video generation loss.
        2. Container re-encode (handles exotic codecs/broken timestamps).
        3. Universal H.264 + AAC `.mp4` fallback.
        """
        ffmpeg = self.ffmpeg_bin()
        ext = output_video_path.suffix.lower()
        audio_args = _audio_encode_args(ext)
        faststart = ["-movflags", "+faststart"] if ext in (".mp4", ".mov", ".m4v") else []

        # Attempt 1: lossless video stream copy
        try:
            self.run_command(
                ffmpeg,
                [
                    "-y", "-fflags", "+genpts",
                    "-i", str(input_video_path), "-i", str(clean_wav_path),
                    "-map", "0:V:0", "-map", "1:a:0",
                    "-c:v", "copy", *audio_args, *faststart, "-shortest",
                    str(output_video_path),
                ],
                check_stop,
            )
            return output_video_path
        except JobStoppedError:
            raise
        except PipelineError as exc:
            if check_stop and check_stop():
                raise JobStoppedError() from exc
            logger.warning("Stream-copy remux failed (%s), falling back to re-encode: %s", ext, exc)

        # Attempt 2: re-encode into target container
        try:
            self.run_command(
                ffmpeg,
                [
                    "-y", "-err_detect", "ignore_err", "-fflags", "+genpts",
                    "-i", str(input_video_path), "-i", str(clean_wav_path),
                    "-map", "0:v:0", "-map", "1:a:0",
                    *_video_reencode_args(ext), *audio_args, *faststart, "-shortest",
                    str(output_video_path),
                ],
                check_stop,
            )
            return output_video_path
        except JobStoppedError:
            raise
        except PipelineError as exc:
            if check_stop and check_stop():
                raise JobStoppedError() from exc
            if ext == ".mp4":
                raise
            logger.warning("Container re-encode failed (%s), falling back to MP4: %s", ext, exc)

        # Attempt 3: universal H.264 + AAC .mp4 fallback
        mp4_path = output_video_path.with_suffix(".mp4")
        self.run_command(
            ffmpeg,
            [
                "-y", "-err_detect", "ignore_err", "-fflags", "+genpts",
                "-i", str(input_video_path), "-i", str(clean_wav_path),
                "-map", "0:v:0", "-map", "1:a:0",
                *_video_reencode_args(".mp4"), *_audio_encode_args(".mp4"),
                "-movflags", "+faststart", "-shortest",
                str(mp4_path),
            ],
            check_stop,
        )
        return mp4_path

    def encode_mp3(
        self,
        clean_wav_path: Path,
        output_mp3_path: Path,
        check_stop: Optional[StopCheck] = None,
    ) -> None:
        """Encode a 128 kbps MP3 distribution copy from the lossless WAV master."""
        self.run_command(
            self.ffmpeg_bin(),
            ["-y", "-i", str(clean_wav_path), "-c:a", "libmp3lame", "-b:a", "128k", str(output_mp3_path)],
            check_stop,
        )


def read_wav_pcm16(wav_path: Path) -> AudioBuffer:
    """Read a mono 16-bit PCM WAV file into a typed `AudioBuffer`."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())

    if sample_rate <= 0:
        raise PipelineError("WAV header has an invalid sample rate.")
    if sample_width != 2:
        raise PipelineError(f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit.")
    if len(frames) < 2:
        raise PipelineError("No decodable audio samples found in extracted audio track.")

    total_ints = len(frames) // 2
    int_samples = struct.unpack(f"<{total_ints}h", frames[: total_ints * 2])
    if channels > 1:
        samples = [int_samples[i] / 32768.0 for i in range(0, total_ints, channels)]
    else:
        samples = [val / 32768.0 for val in int_samples]
    return AudioBuffer(samples=samples, sample_rate=sample_rate)


def write_wav_pcm16(wav_path: Path, buffer: AudioBuffer) -> None:
    """Write normalized samples in an `AudioBuffer` to a mono 16-bit PCM WAV file."""
    int_vals: list[int] = []
    for sample in buffer.samples:
        if sample >= 1.0:
            int_vals.append(32767)
        elif sample <= -1.0:
            int_vals.append(-32768)
        elif sample < 0.0:
            int_vals.append(max(-32768, round(sample * 32768.0)))
        else:
            int_vals.append(min(32767, round(sample * 32767.0)))

    pcm_bytes = struct.pack(f"<{len(int_vals)}h", *int_vals)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(buffer.sample_rate)
        wf.writeframes(pcm_bytes)
