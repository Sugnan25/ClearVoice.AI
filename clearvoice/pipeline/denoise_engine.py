"""
Pure-Python Speech Enhancement DSP Engine.

Pipeline stages executed in order:
1. DC removal + zero-phase 4th-order Butterworth high-pass (75 Hz) + Goertzel-gated
   narrowband notch filters for 50/60 Hz electrical mains hum.
2. Neural GTCRN speech isolation at 16 kHz (when an injected `NeuralDenoiser` succeeds),
   falling back gracefully to an adaptive Minimum-Statistics noise tracker + MMSE-LSA
   spectral gain estimator.
3. Speech-band (250–3800 Hz) VAD pause expander so syllables stay intact.
4. Zero-phase vocal warmth (+0.8 dB @ 220 Hz), clarity (+1.6 dB @ 2.8 kHz), and HF hiss cut.
5. Active-speech RMS leveling, fast vocal peak compressor, and soft-knee limiter (-0.5 dBFS).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable, Optional

from .ffmpeg_utils import JobStoppedError, StopCheck
from .neural_denoiser import NeuralBackendUnavailableError, NeuralDenoiser
from .ffmpeg_utils import AudioBuffer

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int, str], None]


# ---------------------------------------------------------------------------
# Iterative Radix-2 Cooley-Tukey FFT (cached twiddle tables)
# ---------------------------------------------------------------------------

_FFT_PLANS: dict[int, tuple[list[int], list[tuple[list[float], list[float]]]]] = {}


def _get_fft_plan(n: int) -> tuple[list[int], list[tuple[list[float], list[float]]]]:
    plan = _FFT_PLANS.get(n)
    if plan is not None:
        return plan

    bits = n.bit_length() - 1
    bit_rev = [0] * n
    for i in range(n):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        bit_rev[i] = rev

    stages: list[tuple[list[float], list[float]]] = []
    size = 2
    while size <= n:
        half = size // 2
        step = -2.0 * math.pi / size
        stages.append(([math.cos(step * k) for k in range(half)], [math.sin(step * k) for k in range(half)]))
        size <<= 1

    plan = (bit_rev, stages)
    _FFT_PLANS[n] = plan
    return plan


def fft(re: list[float], im: list[float]) -> None:
    """In-place Radix-2 Cooley-Tukey FFT (`len(re) == len(im)`, power of two)."""
    n = len(re)
    bit_rev, stages = _get_fft_plan(n)
    for i in range(n):
        j = bit_rev[i]
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]

    size = 2
    for cos_tbl, sin_tbl in stages:
        half = size // 2
        for start in range(0, n, size):
            for k in range(half):
                i1 = start + k
                i2 = i1 + half
                wr, wi = cos_tbl[k], sin_tbl[k]
                r2, m2 = re[i2], im[i2]
                tr = wr * r2 - wi * m2
                ti = wr * m2 + wi * r2
                re[i2] = re[i1] - tr
                im[i2] = im[i1] - ti
                re[i1] += tr
                im[i1] += ti
        size <<= 1


def ifft(re: list[float], im: list[float]) -> None:
    """In-place inverse FFT via complex conjugation."""
    n = len(re)
    for i in range(n):
        im[i] = -im[i]
    fft(re, im)
    inv_n = 1.0 / n
    for i in range(n):
        re[i] *= inv_n
        im[i] = -im[i] * inv_n


# ---------------------------------------------------------------------------
# Zero-Phase Biquad Filters & Helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BiquadCoeffs:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


def _make_high_pass(fc: float, fs: float, q: float) -> BiquadCoeffs:
    w0 = 2.0 * math.pi * fc / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    return BiquadCoeffs((1.0 + cw) * 0.5 / a0, -(1.0 + cw) / a0, (1.0 + cw) * 0.5 / a0, (-2.0 * cw) / a0, (1.0 - alpha) / a0)


def _make_low_pass(fc: float, fs: float, q: float) -> BiquadCoeffs:
    w0 = 2.0 * math.pi * fc / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    return BiquadCoeffs((1.0 - cw) * 0.5 / a0, (1.0 - cw) / a0, (1.0 - cw) * 0.5 / a0, (-2.0 * cw) / a0, (1.0 - alpha) / a0)


def _make_notch(fc: float, fs: float, q: float) -> BiquadCoeffs:
    w0 = 2.0 * math.pi * fc / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    return BiquadCoeffs(1.0 / a0, (-2.0 * cw) / a0, 1.0 / a0, (-2.0 * cw) / a0, (1.0 - alpha) / a0)


def _make_peak(fc: float, fs: float, q: float, gain_db: float) -> BiquadCoeffs:
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha / amp
    return BiquadCoeffs(
        (1.0 + alpha * amp) / a0,
        (-2.0 * cw) / a0,
        (1.0 - alpha * amp) / a0,
        (-2.0 * cw) / a0,
        (1.0 - alpha / amp) / a0,
    )


def _apply_biquad(x: list[float], c: BiquadCoeffs) -> list[float]:
    b0, b1, b2, a1, a2 = c.b0, c.b1, c.b2, c.a1, c.a2
    out = [0.0] * len(x)
    z1 = 0.0
    z2 = 0.0
    for i, xi in enumerate(x):
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        out[i] = yi
    return out


def _apply_zero_phase(x: list[float], c: BiquadCoeffs) -> list[float]:
    """Forward-backward filtering with reflected edge padding (zero phase distortion)."""
    n = len(x)
    if n < 16:
        return list(x)
    pad = min(256, n - 1)
    padded = [2.0 * x[0] - x[pad - i] for i in range(pad)] + x + [2.0 * x[-1] - x[-2 - i] for i in range(pad)]
    fwd = _apply_biquad(padded, c)
    fwd.reverse()
    bwd = _apply_biquad(fwd, c)
    bwd.reverse()
    return bwd[pad : pad + n]


def _measure_tone_power(x: list[float], fs: int, freq_hz: float) -> float:
    """Goertzel narrowband energy estimate at `freq_hz`."""
    n = min(len(x), fs * 12)
    if n < 256:
        return 0.0
    coeff = 2.0 * math.cos(2.0 * math.pi * freq_hz / fs)
    s1 = s2 = 0.0
    for i in range(n):
        s0 = x[i] + coeff * s1 - s2
        s2, s1 = s1, s0
    return max(0.0, (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (n * n))


def _exp_int_e1(v: float) -> float:
    """Fast approximation of exponential integral `E1(v)` for MMSE-LSA gain."""
    if v <= 1e-9:
        return 20.1
    if v < 1.0:
        return (
            -math.log(v) - 0.57721566 + 0.99999193 * v
            - 0.24991055 * (v ** 2) + 0.05519968 * (v ** 3)
            - 0.00976004 * (v ** 4) + 0.00107857 * (v ** 5)
        )
    return (math.exp(-v) / v) * ((v * v + 2.334733 * v + 0.250621) / (v * v + 3.330657 * v + 1.681534))


class AdaptiveNoiseTracker:
    """Tracks slowly varying background noise power spectral density per bin."""

    def __init__(self, initial_noise_psd: list[float], sample_rate: int, hop_size: int) -> None:
        self.num_bins = len(initial_noise_psd)
        self.smoothed_power = list(initial_noise_psd)
        self.spectral_buffer = [0.0] * self.num_bins
        self.running_min = list(initial_noise_psd)
        self.published_noise = list(initial_noise_psd)
        self.window_frames = max(20, round((1.5 * sample_rate) / hop_size))
        self.frame_count = 0
        self.bias_factor = 1.65

    def update(self, power_spec: list[float]) -> list[float]:
        n = self.num_bins
        sp = self.smoothed_power
        for k in range(n):
            sp[k] = 0.85 * sp[k] + 0.15 * power_spec[k]

        buf = self.spectral_buffer
        for k in range(n):
            lo = 0 if k < 4 else k - 4
            hi = n - 1 if k + 4 >= n else k + 4
            buf[k] = sum(sp[lo : hi + 1]) / (hi - lo + 1)

        self.frame_count += 1
        reset_window = (self.frame_count % self.window_frames) == 0
        rmin, pub, bias = self.running_min, self.published_noise, self.bias_factor

        for k in range(n):
            val = buf[k]
            rmin[k] = (0.4 * rmin[k] + 0.6 * val) if val < rmin[k] else min(val, rmin[k] * 1.02)
            candidate = rmin[k] * bias
            if reset_window:
                pub[k] = 0.55 * pub[k] + 0.45 * candidate
                rmin[k] = max(val * 0.9, pub[k])
            elif candidate < pub[k]:
                pub[k] = 0.94 * pub[k] + 0.06 * candidate
            else:
                pub[k] = 0.985 * pub[k] + 0.015 * candidate
        return pub


class SpeechEnhancementEngine:
    """Hybrid Neural (GTCRN) + Zero-Phase DSP speech enhancement engine."""

    def __init__(
        self,
        sample_rate: int = 16000,
        neural_denoiser: Optional[NeuralDenoiser] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.fft_size = 1024 if sample_rate >= 32000 else 512
        self.hop_size = self.fft_size // 2
        self.num_bins = self.fft_size // 2 + 1
        self._neural_denoiser = neural_denoiser
        self._sqrt_hann = [
            math.sqrt(0.5 * (1.0 - math.cos(2.0 * math.pi * i / self.fft_size)))
            for i in range(self.fft_size)
        ]

    def remove_rumble_and_hum(self, samples: list[float]) -> list[float]:
        """Remove DC offset, sub-75 Hz rumble, and narrowband 50/60 Hz mains hum."""
        if not samples:
            return []
        mean = sum(samples) / len(samples)
        sig = [s - mean for s in samples]
        sig = _apply_zero_phase(sig, _make_high_pass(75.0, self.sample_rate, 0.5411961))
        sig = _apply_zero_phase(sig, _make_high_pass(75.0, self.sample_rate, 1.306563))

        for freq in (50.0, 60.0, 100.0, 120.0):
            tone_p = _measure_tone_power(sig, self.sample_rate, freq)
            neighbor = 0.5 * (
                _measure_tone_power(sig, self.sample_rate, freq - 6.0)
                + _measure_tone_power(sig, self.sample_rate, freq + 6.0)
            ) + 1e-12
            threshold = 3.0 if freq <= 60.0 else 6.0
            if (tone_p / neighbor) > threshold:
                sig = _apply_zero_phase(sig, _make_notch(freq, self.sample_rate, 28.0))
        return sig

    def compute_speech_band_vad(self, sig: list[float]) -> tuple[list[float], int]:
        """Return per-10ms-frame speech activity in `[0.0, 1.0]` across 250–3800 Hz."""
        frame_size = max(160, round(0.01 * self.sample_rate))
        total_frames = math.ceil(len(sig) / frame_size)
        if total_frames == 0 or len(sig) < 32:
            return [1.0] * max(1, total_frames), frame_size

        speech_band = _apply_zero_phase(sig, _make_high_pass(250.0, self.sample_rate, 0.7071))
        speech_band = _apply_zero_phase(speech_band, _make_low_pass(min(3800.0, self.sample_rate * 0.45), self.sample_rate, 0.7071))

        n = len(speech_band)
        frame_rms = [
            math.sqrt(sum(v * v for v in speech_band[f * frame_size : min(n, (f + 1) * frame_size)]) / max(1, min(n, (f + 1) * frame_size) - f * frame_size))
            for f in range(total_frames)
        ]
        sorted_rms = sorted(frame_rms)
        noise_ref = sorted_rms[int(len(sorted_rms) * 0.12)]
        speech_ref = sorted_rms[int(len(sorted_rms) * 0.85)]
        if speech_ref <= max(1e-5, noise_ref * 1.5):
            return [1.0] * total_frames, frame_size

        low_t = max(noise_ref * 1.7, speech_ref * 0.08)
        high_t = max(low_t * 1.8, speech_ref * 0.24)
        span = high_t - low_t
        return [0.0 if r <= low_t else (1.0 if r >= high_t else (r - low_t) / span) for r in frame_rms], frame_size

    def estimate_initial_noise_psd(self, sig: list[float]) -> list[float]:
        """Seed initial noise PSD from the quietest 15% non-silent frames."""
        fft_size, hop_size, num_bins = self.fft_size, self.hop_size, self.num_bins
        num_frames = max(1, (len(sig) - fft_size) // hop_size + 1)
        step = max(1, num_frames // 400)
        energies = [
            (sum(v * v for v in sig[f * hop_size : f * hop_size + fft_size]), f)
            for f in range(0, num_frames, step)
            if f * hop_size + fft_size <= len(sig)
        ]
        energies = [item for item in energies if item[0] > 1e-11]
        if not energies:
            return [1e-10] * num_bins

        energies.sort(key=lambda item: item[0])
        take = max(1, min(len(energies), math.ceil(len(energies) * 0.15)))
        noise_psd = [0.0] * num_bins
        win = self._sqrt_hann

        for _, f_idx in energies[:take]:
            start = f_idx * hop_size
            re = [sig[start + i] * win[i] for i in range(fft_size)]
            im = [0.0] * fft_size
            fft(re, im)
            for k in range(num_bins):
                noise_psd[k] += re[k] * re[k] + im[k] * im[k]
        return [max(1e-11, val / take) for val in noise_psd]

    def enhance_spectrally(
        self,
        sig: list[float],
        initial_noise_psd: list[float],
        aggressiveness: float,
        on_progress: Optional[ProgressCallback] = None,
        check_stop: Optional[StopCheck] = None,
    ) -> list[float]:
        """Apply adaptive Minimum-Statistics + MMSE-LSA spectral gain suppression."""
        fft_size, hop_size, num_bins, n = self.fft_size, self.hop_size, self.num_bins, len(sig)
        if n < fft_size:
            return list(sig)

        clamped = max(0.55, min(0.98, aggressiveness))
        norm = max(0.0, (clamped - 0.60) / (0.96 - 0.60))
        over_sub = 1.25 + norm * 2.15
        g_min = max(0.02, 0.35 * (0.06 ** norm))
        wet_mix = 1.0 if clamped >= 0.84 else max(0.25, 0.25 + ((clamped - 0.60) / 0.24) * 0.75)

        out = [0.0] * n
        win_weight = [0.0] * n
        win = self._sqrt_hann
        tracker = AdaptiveNoiseTracker(initial_noise_psd, self.sample_rate, hop_size)
        prev_power = list(initial_noise_psd)
        speech_cutoff = int((4200.0 / (self.sample_rate / 2.0)) * (num_bins - 1))
        total_frames = (n - 1) // hop_size + 1

        for frame_idx in range(total_frames):
            if frame_idx % 120 == 0:
                if check_stop and check_stop():
                    raise JobStoppedError()
                if on_progress:
                    pct = min(99, round((frame_idx / total_frames) * 100))
                    on_progress("DENOISE", pct, f"Polishing residual noise ({pct}%)…")

            start = frame_idx * hop_size
            end = min(n, start + fft_size)
            re = [0.0] * fft_size
            im = [0.0] * fft_size
            for i in range(end - start):
                re[i] = sig[start + i] * win[i]

            fft(re, im)
            power_spec = [re[k] * re[k] + im[k] * im[k] for k in range(num_bins)]
            noise_psd = tracker.update(power_spec)

            avg_snr = sum(power_spec[k] / max(noise_psd[k], 1e-12) for k in range(2, speech_cutoff + 1)) / max(1, speech_cutoff - 1)
            presence = max(0.0, min(1.0, (avg_snr - 1.4) / 3.8))

            for k in range(num_bins):
                n_psd = max(1e-12, noise_psd[k] * over_sub)
                gamma = min(80.0, power_spec[k] / n_psd)
                xi = max(0.005, 0.96 * (prev_power[k] / n_psd) + 0.04 * max(0.0, gamma - 1.0))
                ratio = xi / (1.0 + xi)
                gain = ratio * math.exp(0.5 * _exp_int_e1(min(40.0, ratio * gamma)))
                gain = g_min if not math.isfinite(gain) else max(g_min, min(1.0, gain))

                if 2 <= k <= speech_cutoff and presence > 0.15:
                    preserve = 0.28 * max(0.0, min(1.0, (xi - 0.45) / 2.0)) * presence
                    gain = gain ** (1.0 - preserve)

                re[k] *= gain
                im[k] *= gain
                prev_power[k] = re[k] * re[k] + im[k] * im[k]
                if 0 < k < num_bins - 1:
                    re[fft_size - k] = re[k]
                    im[fft_size - k] = -im[k]

            ifft(re, im)
            for i in range(end - start):
                w = win[i]
                idx = start + i
                out[idx] += re[i] * w
                win_weight[idx] += w * w

        return [
            wet_mix * (out[i] / win_weight[i] if win_weight[i] > 1e-4 else sig[i]) + (1.0 - wet_mix) * sig[i]
            for i in range(n)
        ]

    def apply_voice_expander(
        self,
        sig: list[float],
        aggressiveness: float,
        vad_frames: list[float],
        vad_frame_size: int = 160,
    ) -> list[float]:
        """Smoothly attenuate non-speech pauses while keeping speech at 1.0x gain."""
        if aggressiveness < 0.70 or not sig or not vad_frames:
            return list(sig)

        floor_gain = 0.04 if aggressiveness >= 0.93 else (0.22 if aggressiveness >= 0.84 else 0.65)
        hang_frames = 14 if aggressiveness >= 0.93 else 18
        open_thresh = 0.32 if aggressiveness >= 0.93 else 0.25

        mask = [floor_gain] * len(vad_frames)
        hang = 0
        for f, vad in enumerate(vad_frames):
            if vad >= open_thresh:
                hang = hang_frames
                mask[f] = 1.0 if vad >= 0.45 else max(floor_gain, min(1.0, 0.35 + vad * 0.65))
            elif hang > 0:
                mask[f] = max(floor_gain, hang / hang_frames)
                hang -= 1

        attack = math.exp(-1.0 / (0.006 * self.sample_rate))
        release = math.exp(-1.0 / (0.11 * self.sample_rate))
        smoothed = 1.0
        last_idx = len(mask) - 1
        out = [0.0] * len(sig)
        for i, sample in enumerate(sig):
            target = mask[min(last_idx, (i // vad_frame_size) + 2)]
            smoothed = (attack * smoothed + (1.0 - attack) * target) if target > smoothed else (release * smoothed + (1.0 - release) * target)
            out[i] = sample * smoothed
        return out

    def apply_tone_shaping(self, sig: list[float], aggressiveness: float = 0.88) -> list[float]:
        """Apply subtle warmth, clarity EQ, and optional high-frequency hiss roll-off."""
        out = _apply_zero_phase(sig, _make_peak(220.0, self.sample_rate, 0.8, 0.8))
        out = _apply_zero_phase(out, _make_peak(2800.0, self.sample_rate, 0.9, 1.6))
        if aggressiveness >= 0.84 and self.sample_rate >= 16000:
            cutoff = 5800.0 if aggressiveness >= 0.93 else 6400.0
            out = _apply_zero_phase(out, _make_low_pass(cutoff, self.sample_rate, 0.7071))
        return out

    def apply_compressor_and_limiter(
        self,
        sig: list[float],
        aggressiveness: float,
        vad_frames: Optional[list[float]] = None,
        vad_frame_size: int = 160,
    ) -> list[float]:
        """Normalize active-speech loudness, then compress peaks and soft-limit at -0.5 dBFS."""
        out = list(sig)
        win = int(0.05 * self.sample_rate)
        active_rms: list[float] = []
        for i in range(0, len(out) - win + 1, win):
            if vad_frames:
                f_idx = min(len(vad_frames) - 1, int((i + win * 0.5) // vad_frame_size))
                if vad_frames[f_idx] < 0.52:
                    continue
            rms = math.sqrt(sum(s * s for s in out[i : i + win]) / win)
            if rms > 0.005:
                active_rms.append(rms)

        if active_rms:
            active_rms.sort()
            speech_rms = active_rms[int(len(active_rms) * 0.65)]
            target_rms = 0.15 if aggressiveness >= 0.92 else (0.142 if aggressiveness >= 0.84 else 0.11)
            max_boost_db = 0.0 if aggressiveness < 0.70 else (4.5 if aggressiveness < 0.84 else 11.0)
            gain = min(10.0 ** (max_boost_db / 20.0), max(0.85, target_rms / max(speech_rms, 1e-4)))
            out = [s * gain for s in out]

        threshold, ratio, ceiling = 0.40, 2.8, 0.944
        attack = math.exp(-1.0 / (0.003 * self.sample_rate))
        release = math.exp(-1.0 / (0.08 * self.sample_rate))
        env = 0.0
        for i, val in enumerate(out):
            abs_v = abs(val)
            env = (attack * env + (1.0 - attack) * abs_v) if abs_v > env else (release * env + (1.0 - release) * abs_v)
            if env > threshold:
                val *= (threshold + (env - threshold) / ratio) / env
            if abs(val) > ceiling:
                sign = -1.0 if val < 0.0 else 1.0
                val = sign * (ceiling + math.tanh((abs(val) - ceiling) * 4.0) * 0.045)
            out[i] = val
        return out

    def enhance(
        self,
        original_samples: list[float],
        aggressiveness: float,
        on_progress: Optional[ProgressCallback] = None,
        check_stop: Optional[StopCheck] = None,
    ) -> list[float]:
        """Run the full hybrid neural + DSP enhancement pipeline on raw samples."""
        if check_stop and check_stop():
            raise JobStoppedError()
        if not original_samples:
            return []

        if on_progress:
            on_progress("PROFILING", 15, "Removing sub-bass rumble and electrical hum…")
        derumbled = self.remove_rumble_and_hum(original_samples)

        if check_stop and check_stop():
            raise JobStoppedError()
        if on_progress:
            on_progress("PROFILING", 65, "Profiling noise floor and speaker voice…")

        working, neural_used = self._try_neural_stage(derumbled, aggressiveness, on_progress, check_stop)

        if check_stop and check_stop():
            raise JobStoppedError()
        vad_frames, vad_frame_size = self.compute_speech_band_vad(working)

        if not neural_used:
            initial_noise = self.estimate_initial_noise_psd(working)
            denoised = self.enhance_spectrally(working, initial_noise, aggressiveness, on_progress, check_stop)
        else:
            denoised = working
            if on_progress:
                on_progress("DENOISE", 96, "Mastering vocal clarity and loudness…")

        if check_stop and check_stop():
            raise JobStoppedError()
        expanded = self.apply_voice_expander(denoised, aggressiveness, vad_frames, vad_frame_size)
        shaped = self.apply_tone_shaping(expanded, aggressiveness)
        return self.apply_compressor_and_limiter(shaped, aggressiveness, vad_frames, vad_frame_size)

    def _try_neural_stage(
        self,
        derumbled: list[float],
        aggressiveness: float,
        on_progress: Optional[ProgressCallback],
        check_stop: Optional[StopCheck],
    ) -> tuple[list[float], bool]:
        if not self._neural_denoiser or self.sample_rate != 16000:
            return derumbled, False

        try:
            passes = 2 if aggressiveness >= 0.84 else 1

            def _progress(pct: int) -> None:
                if on_progress:
                    overall = round(pct * 0.88)
                    on_progress("DENOISE", overall, f"Neural GTCRN speech isolation ({overall}%)…")

            neural = self._neural_denoiser.denoise_16k(
                AudioBuffer(samples=derumbled, sample_rate=16000),
                passes=passes,
                on_progress=_progress,
                check_stop=check_stop,
            )
            mix = 1.0 if aggressiveness >= 0.84 else max(0.15, min(1.0, 0.15 + ((aggressiveness - 0.60) / 0.24) * 0.78))
            blended = neural.samples if mix >= 0.999 else [mix * a + (1.0 - mix) * b for a, b in zip(neural.samples, derumbled)]
            return blended, True
        except JobStoppedError:
            raise
        except NeuralBackendUnavailableError as exc:
            logger.warning("GTCRN neural stage unavailable (%s); falling back to spectral DSP.", exc)
            return derumbled, False
