"""
Read-only audio integrity analyzer returning a typed `IntegrityReport`.

Compares the original and enhanced waveforms (capped at 60 seconds) across:
- Quiet-pause noise floor drop (dB)
- Five perceptual frequency bands (Rumble, Mains Hum, Speech, Presence, Hiss)
- Voiced-frame pitch agreement (%) via normalized autocorrelation
- Normalized waveform preview strips for the browser report card
"""

from __future__ import annotations

import math
from typing import Optional

from ..models import BandReport, IntegrityReport
from .denoise_engine import fft

ANALYSIS_SECONDS = 60
FFT_SIZE = 1024
HOP_SIZE = 512

_BAND_DEFS: tuple[tuple[str, str, str, float, float], ...] = (
    ("rumble", "Rumble", "< 80 Hz", 0.0, 80.0),
    ("hum", "Mains Hum", "80–300 Hz", 80.0, 300.0),
    ("speech", "Speech Fundamentals", "300 Hz–3 kHz", 300.0, 3000.0),
    ("presence", "Presence", "3–5.5 kHz", 3000.0, 5500.0),
    ("hiss", "High-Freq Hiss", "5.5–8 kHz", 5500.0, 8000.0),
)


def _to_db(power: float) -> float:
    return 10.0 * math.log10(max(power, 1e-12))


def _build_waveform_strip(samples: list[float], points: int = 80) -> list[float]:
    if not samples:
        return [0.0] * points
    step = max(1, len(samples) // points)
    peaks: list[float] = []
    max_peak = 1e-6
    for i in range(points):
        start = i * step
        end = min(len(samples), start + step)
        if end <= start:
            peaks.append(0.0)
            continue
        rms = math.sqrt(sum(s * s for s in samples[start:end]) / (end - start))
        peaks.append(rms)
        if rms > max_peak:
            max_peak = rms
    return [round(p / max_peak, 3) for p in peaks]


def _estimate_frame_pitch(frame: list[float], sample_rate: int) -> Optional[float]:
    """Estimate fundamental pitch (65–400 Hz) via normalized autocorrelation."""
    n = len(frame)
    if math.sqrt(sum(s * s for s in frame) / n) < 0.012:
        return None

    best_lag, best_corr = -1, 0.0
    for lag in range(sample_rate // 400, min(n - 1, sample_rate // 65) + 1):
        length = n - lag
        num = den_a = den_b = 0.0
        for i in range(length):
            a, b = frame[i], frame[i + lag]
            num += a * b
            den_a += a * a
            den_b += b * b
        denom = math.sqrt(den_a * den_b)
        corr = (num / denom) if denom > 1e-9 else 0.0
        if corr > best_corr:
            best_corr, best_lag = corr, lag

    return (sample_rate / best_lag) if (best_corr >= 0.45 and best_lag > 0) else None


def _measure_noise_floor(
    before: list[float],
    after: list[float],
    sample_rate: int,
) -> tuple[bool, Optional[float], Optional[float], Optional[float]]:
    frame_len = int(0.03 * sample_rate)
    max_samples = len(before)
    before_dbs: list[float] = []
    after_dbs: list[float] = []
    for i in range(0, max_samples - frame_len + 1, frame_len):
        before_dbs.append(_to_db(sum(s * s for s in before[i : i + frame_len]) / frame_len))
        after_dbs.append(_to_db(sum(s * s for s in after[i : i + frame_len]) / frame_len))
    if not before_dbs:
        return False, None, None, None

    sorted_b = sorted(before_dbs)
    p10 = sorted_b[int(len(sorted_b) * 0.08)]
    p85 = sorted_b[int(len(sorted_b) * 0.85)]
    has_gaps = (p85 - p10 >= 3.0) or (len(sorted_b) >= 20)
    if not has_gaps:
        return False, None, None, None

    quiet = sorted(enumerate(before_dbs), key=lambda pair: pair[1])
    n_quiet = max(1, int(len(quiet) * 0.10))
    noise_before = round(sum(before_dbs[idx] for idx, _ in quiet[:n_quiet]) / n_quiet, 1)
    noise_after = round(sum(after_dbs[idx] for idx, _ in quiet[:n_quiet]) / n_quiet, 1)
    return True, noise_before, noise_after, round(noise_before - noise_after, 1)


def _measure_bands(before: list[float], after: list[float], sample_rate: int) -> list[BandReport]:
    max_samples = len(before)
    pow_b = [0.0] * len(_BAND_DEFS)
    pow_a = [0.0] * len(_BAND_DEFS)
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / FFT_SIZE)) for i in range(FFT_SIZE)]
    freq_per_bin = sample_rate / FFT_SIZE
    spec_frames = 0

    for start in range(0, max_samples - FFT_SIZE + 1, HOP_SIZE * 2):
        re_b = [before[start + i] * hann[i] for i in range(FFT_SIZE)]
        im_b = [0.0] * FFT_SIZE
        re_a = [after[start + i] * hann[i] for i in range(FFT_SIZE)]
        im_a = [0.0] * FFT_SIZE
        fft(re_b, im_b)
        fft(re_a, im_a)
        for k in range(1, FFT_SIZE // 2 + 1):
            freq = k * freq_per_bin
            pb = re_b[k] * re_b[k] + im_b[k] * im_b[k]
            pa = re_a[k] * re_a[k] + im_a[k] * im_a[k]
            for idx, (_, _, _, lo, hi) in enumerate(_BAND_DEFS):
                if lo <= freq < hi:
                    pow_b[idx] += pb
                    pow_a[idx] += pa
                    break
        spec_frames += 1

    denom = max(1, spec_frames) * FFT_SIZE
    reports: list[BandReport] = []
    for idx, (bid, label, range_label, _, _) in enumerate(_BAND_DEFS):
        b_db = round(_to_db(pow_b[idx] / denom), 1)
        a_db = round(_to_db(pow_a[idx] / denom), 1)
        reports.append(BandReport(bid, label, range_label, b_db, a_db, round(a_db - b_db, 1)))
    return reports


def _measure_pitch_and_distortion(
    before: list[float],
    after: list[float],
    sample_rate: int,
) -> tuple[int, Optional[float], Optional[float]]:
    pitch_win = int(0.04 * sample_rate)
    voiced = matched = 0
    cos_num = cos_a = cos_b = 0.0

    for start in range(0, len(before) - pitch_win + 1, pitch_win):
        fb = before[start : start + pitch_win]
        fa = after[start : start + pitch_win]
        pb = _estimate_frame_pitch(fb, sample_rate)
        pa = _estimate_frame_pitch(fa, sample_rate)
        if pb is not None and pa is not None:
            voiced += 1
            if abs(1200.0 * math.log2(pa / pb)) <= 50.0:
                matched += 1
            for x, y in zip(fb, fa):
                cos_num += x * y
                cos_a += x * x
                cos_b += y * y

    pitch_pct = round((matched / voiced) * 100.0, 1) if voiced >= 3 else None
    distortion_pct: Optional[float] = None
    if cos_a > 1e-8 and cos_b > 1e-8:
        corr = max(0.0, min(1.0, cos_num / math.sqrt(cos_a * cos_b)))
        distortion_pct = round((1.0 - corr) * 100.0, 1)
    return voiced, pitch_pct, distortion_pct


def measure_quality(
    before_samples: list[float],
    after_samples: list[float],
    sample_rate: int = 16000,
) -> IntegrityReport:
    """Compute a typed `IntegrityReport` comparing original and enhanced audio."""
    max_samples = min(len(before_samples), len(after_samples), ANALYSIS_SECONDS * sample_rate)
    before = before_samples[:max_samples]
    after = after_samples[:max_samples]
    duration_sec = max_samples / sample_rate
    wf_before = _build_waveform_strip(before)
    wf_after = _build_waveform_strip(after)

    if duration_sec < 1.0:
        return IntegrityReport(
            analyzed_seconds=round(duration_sec, 2),
            sufficient_length=False,
            is_silent=False,
            has_noise_gaps=False,
            refusal_reason="Recording is shorter than 1 second — insufficient audio for reliable spectral statistics.",
            noise_floor_before_db=None,
            noise_floor_after_db=None,
            noise_drop_db=None,
            pitch_agreement_pct=None,
            voiced_frames_count=0,
            speech_distortion_pct=None,
            waveform_before=wf_before,
            waveform_after=wf_after,
        )

    if max((abs(s) for s in before), default=0.0) < 1e-4:
        return IntegrityReport(
            analyzed_seconds=round(duration_sec, 2),
            sufficient_length=True,
            is_silent=True,
            has_noise_gaps=False,
            refusal_reason="Audio track is digitally silent — no signal or background noise present to measure.",
            noise_floor_before_db=None,
            noise_floor_after_db=None,
            noise_drop_db=None,
            pitch_agreement_pct=None,
            voiced_frames_count=0,
            speech_distortion_pct=None,
            waveform_before=wf_before,
            waveform_after=wf_after,
        )

    has_gaps, nb_db, na_db, drop_db = _measure_noise_floor(before, after, sample_rate)
    bands = _measure_bands(before, after, sample_rate)
    voiced_count, pitch_pct, distortion_pct = _measure_pitch_and_distortion(before, after, sample_rate)

    reason: Optional[str] = None
    if not has_gaps:
        reason = "No quiet pauses detected in the recording — noise floor change cannot be isolated reliably."
    elif voiced_count < 3:
        reason = "Too few voiced speech frames detected to compute reliable pitch preservation."

    return IntegrityReport(
        analyzed_seconds=round(duration_sec, 1),
        sufficient_length=True,
        is_silent=False,
        has_noise_gaps=has_gaps,
        refusal_reason=reason,
        noise_floor_before_db=nb_db,
        noise_floor_after_db=na_db,
        noise_drop_db=drop_db,
        pitch_agreement_pct=pitch_pct,
        voiced_frames_count=voiced_count,
        speech_distortion_pct=distortion_pct,
        bands=bands,
        waveform_before=wf_before,
        waveform_after=wf_after,
    )
