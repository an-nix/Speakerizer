#!/usr/bin/env python3
"""Generate WAV test signals for EQ training/measurement.

Outputs mono 48 kHz 24-bit PCM WAVs (fmt=1) by default.

Signals:
- Pink noise (approx 1/f)
- Log sine sweep (chirp)

No external deps beyond NumPy + SciPy (already used in this repo).
"""

from __future__ import annotations

import argparse
import math
import wave
from pathlib import Path

import numpy as np
from scipy import signal

PCM24_MAX = 2**23 - 1
PCM24_MIN = -(2**23)


def db_to_amp(db: float) -> float:
    return 10 ** (db / 20.0)


def _int24_bytes(samples_i32: np.ndarray) -> bytes:
    clipped = np.clip(samples_i32, PCM24_MIN, PCM24_MAX).astype(np.int32)
    packed = np.empty((clipped.size, 3), dtype=np.uint8)
    packed[:, 0] = clipped & 0xFF
    packed[:, 1] = (clipped >> 8) & 0xFF
    packed[:, 2] = (clipped >> 16) & 0xFF
    return packed.tobytes()


def write_pcm24_mono(path: Path, sample_rate: int, mono_signal: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scaled = np.clip(mono_signal, -1.0, 1.0 - (1.0 / PCM24_MAX))
    int_samples = np.rint(scaled * PCM24_MAX).astype(np.int32)
    raw = _int24_bytes(int_samples)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)
        wav.setframerate(sample_rate)
        wav.writeframes(raw)


def apply_fade(signal_in: np.ndarray, sample_rate: int, fade_ms: float) -> np.ndarray:
    if fade_ms <= 0:
        return signal_in
    n = int(round(sample_rate * (fade_ms / 1000.0)))
    if n <= 0:
        return signal_in
    n = min(n, signal_in.size // 2)
    if n <= 0:
        return signal_in
    fade = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, n, dtype=np.float64))  # Hann half-window
    out = signal_in.copy()
    out[:n] *= fade
    out[-n:] *= fade[::-1]
    return out


def normalize_peak(signal_in: np.ndarray, target_peak_dbfs: float) -> np.ndarray:
    peak = float(np.max(np.abs(signal_in)))
    if peak <= 1e-12:
        return signal_in
    target_peak = db_to_amp(target_peak_dbfs)
    return signal_in * (target_peak / peak)


def generate_log_sweep(sample_rate: int, duration_s: float, f_start: float, f_end: float) -> np.ndarray:
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sweep = signal.chirp(t, f0=f_start, f1=f_end, t1=duration_s, method="logarithmic", phi=0)
    return sweep.astype(np.float64)


def generate_pink_noise_fft(sample_rate: int, duration_s: float, seed: int | None) -> np.ndarray:
    """Approximate pink noise by shaping white noise in the frequency domain.

    This is good enough for measurement/training signals and is deterministic with seed.
    """

    rng = np.random.default_rng(seed)
    n = int(round(sample_rate * duration_s))

    # White noise
    x = rng.standard_normal(n).astype(np.float64)

    # Shape spectrum by 1/sqrt(f)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    # Avoid DC and very low bins blowing up
    f_min = 1.0
    scale = np.ones_like(freqs)
    nonzero = freqs >= f_min
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])

    Y = X * scale
    y = np.fft.irfft(Y, n=n).astype(np.float64)

    # Remove any DC offset
    y -= float(np.mean(y))
    return y


def build_output_name(kind: str, sample_rate: int, peak_dbfs: float, duration_s: float, extra: str = "") -> str:
    dur = f"{duration_s:g}s".replace(".", "p")
    peak = f"{peak_dbfs:g}dBFS".replace("-", "m").replace(".", "p")
    extra = ("_" + extra) if extra else ""
    return f"{kind}_{dur}_{sample_rate}Hz_peak_{peak}{extra}.wav"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate sweep + pink noise WAVs for EQ measurement/training")
    p.add_argument("--out-dir", default="training_wavs", help="Output folder")
    p.add_argument("--sr", type=int, default=48000, help="Sample rate")
    p.add_argument("--peak-dbfs", type=float, default=-6.0, help="Target peak level in dBFS")
    p.add_argument("--fade-ms", type=float, default=50.0, help="Fade in/out in ms")

    p.add_argument("--sweep-duration", type=float, default=30.0, help="Sweep duration in seconds")
    p.add_argument("--sweep-fstart", type=float, default=20.0, help="Sweep start frequency")
    p.add_argument("--sweep-fend", type=float, default=20000.0, help="Sweep end frequency")

    p.add_argument("--pink-duration", type=float, default=60.0, help="Pink noise duration in seconds")
    p.add_argument("--seed", type=int, default=12345, help="Seed for pink noise (deterministic)")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)

    # Sweep
    sweep = generate_log_sweep(args.sr, args.sweep_duration, args.sweep_fstart, args.sweep_fend)
    sweep = apply_fade(sweep, args.sr, args.fade_ms)
    sweep = normalize_peak(sweep, args.peak_dbfs)
    sweep_name = build_output_name(
        "log_sweep",
        args.sr,
        args.peak_dbfs,
        args.sweep_duration,
        extra=f"{int(args.sweep_fstart)}Hz_to_{int(args.sweep_fend)}Hz",
    )
    sweep_path = out_dir / sweep_name
    write_pcm24_mono(sweep_path, args.sr, sweep)

    # Pink noise
    pink = generate_pink_noise_fft(args.sr, args.pink_duration, seed=args.seed)
    pink = apply_fade(pink, args.sr, args.fade_ms)
    pink = normalize_peak(pink, args.peak_dbfs)
    pink_name = build_output_name("pink_noise", args.sr, args.peak_dbfs, args.pink_duration, extra=f"seed_{args.seed}")
    pink_path = out_dir / pink_name
    write_pcm24_mono(pink_path, args.sr, pink)

    print(f"Wrote: {sweep_path}")
    print(f"Wrote: {pink_path}")
