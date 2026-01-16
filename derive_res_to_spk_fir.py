#!/usr/bin/env python3
"""Construit un FIR moyen pour transformer [Res] → [Spk]."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.io import wavfile
from scipy import signal


def build_filterbank(eq_config: dict) -> np.ndarray:
    fs = eq_config["sample_rate"]
    sos = []
    for band in eq_config["bands"]:
        eq_type = band["type"].lower()
        freq = float(band["freq"])
        gain_db = float(band["gain"])
        a = 10 ** (gain_db / 40.0)
        w0 = 2 * np.pi * (freq / fs)
        cos_w0 = np.cos(w0)
        sin_w0 = np.sin(w0)
        if eq_type == "peak":
            q = float(band["q"])
            alpha = sin_w0 / (2 * q)
            b0 = 1 + alpha * a
            b1 = -2 * cos_w0
            b2 = 1 - alpha * a
            a0 = 1 + alpha / a
            a1 = -2 * cos_w0
            a2 = 1 - alpha / a
        elif eq_type == "low shelf" or eq_type == "high shelf":
            s = 1.0
            alpha = sin_w0 / 2 * np.sqrt((a + 1 / a) * (1 / s - 1) + 2)
            beta = 2 * np.sqrt(a) * alpha
            if eq_type == "low shelf":
                b0 = a * ((a + 1) - (a - 1) * cos_w0 + beta)
                b1 = 2 * a * ((a - 1) - (a + 1) * cos_w0)
                b2 = a * ((a + 1) - (a - 1) * cos_w0 - beta)
                a0 = (a + 1) + (a - 1) * cos_w0 + beta
                a1 = -2 * ((a - 1) + (a + 1) * cos_w0)
                a2 = (a + 1) + (a - 1) * cos_w0 - beta
            else:
                b0 = a * ((a + 1) + (a - 1) * cos_w0 + beta)
                b1 = -2 * a * ((a - 1) + (a + 1) * cos_w0)
                b2 = a * ((a + 1) + (a - 1) * cos_w0 - beta)
                a0 = (a + 1) - (a - 1) * cos_w0 + beta
                a1 = 2 * ((a - 1) - (a + 1) * cos_w0)
                a2 = (a + 1) - (a - 1) * cos_w0 - beta
        else:
            raise ValueError(f"Filtre non supporté: {band['type']}")
        sos.append([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
    return np.asarray(sos, dtype=np.float64)

EPS = 1e-12


def detect_norm(path: Path, dtype: np.dtype) -> float:
    if not np.issubdtype(dtype, np.integer):
        return 1.0
    with wave.open(str(path), "rb") as wav:
        sampwidth = wav.getsampwidth()
    if sampwidth == 3:
        return float(2 ** 31 - 1)
    return float(2 ** (8 * sampwidth - 1) - 1)


def load_audio(path: Path) -> tuple[int, np.ndarray]:
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    norm = detect_norm(path, data.dtype)
    audio = data.astype(np.float64) / (norm + EPS)
    audio -= np.mean(audio)
    return sr, audio


def find_pairs(folder: Path) -> list[tuple[Path, Path]]:
    files = list(folder.glob("*.wav"))
    spk = [p for p in files if p.name.startswith("[Spk]")]
    pairs = []
    for spk_path in sorted(spk):
        suffix = spk_path.name.replace("[Spk]", "").strip()
        res_path = folder / f"[Res] {suffix}"
        if res_path.exists():
            pairs.append((spk_path, res_path))
    return pairs


def smooth_mag(mag: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return mag
    kernel = np.ones(width, dtype=np.float64) / width
    log_mag = np.log(np.maximum(mag, EPS))
    log_mag_s = np.convolve(log_mag, kernel, mode="same")
    return np.exp(log_mag_s)


def compute_mag_ratio(
    spk: np.ndarray,
    res: np.ndarray,
    n_fft: int,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    length = min(len(spk), len(res))
    window = np.hanning(length)
    spk_win = spk[:length] * window
    res_win = res[:length] * window
    S = np.fft.rfft(spk_win, n=n_fft)
    R = np.fft.rfft(res_win, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mag_ratio = np.abs(S) / (np.abs(R) + EPS)
    mag_ratio[0] = 1.0
    return freqs, mag_ratio


def fir_from_mag(avg_freqs: np.ndarray, avg_mag: np.ndarray, sample_rate: int, fir_length: int, smooth: int) -> np.ndarray:
    mag_s = smooth_mag(avg_mag, smooth)
    # Normalize frequency axis to Nyquist for firwin2
    nyquist = sample_rate / 2
    freq_norm = np.clip(avg_freqs / nyquist, 0.0, 1.0)
    # Ensure endpoints present
    if freq_norm[0] != 0.0:
        freq_norm = np.insert(freq_norm, 0, 0.0)
        mag_s = np.insert(mag_s, 0, mag_s[0])
    if freq_norm[-1] != 1.0:
        freq_norm = np.append(freq_norm, 1.0)
        mag_s = np.append(mag_s, mag_s[-1])
    taps = fir_length if fir_length % 2 == 1 else fir_length + 1
    if taps != fir_length:
        print(f"⚠️ firwin2 requiert un nombre impair de taps — utilisation de {taps} au lieu de {fir_length}.")
    fir_linear = signal.firwin2(taps, freq_norm, mag_s, window="hann")
    fir_min = signal.minimum_phase(fir_linear, method="homomorphic")
    fir_min /= np.sum(fir_min) + EPS
    return fir_min


def apply_focus_weight(
    freqs_hz: np.ndarray,
    mag: np.ndarray,
    focus_low_hz: float | None,
    focus_high_hz: float | None,
    focus_strength: float,
) -> np.ndarray:
    if focus_low_hz is None or focus_high_hz is None:
        return mag
    if focus_low_hz <= 0 or focus_high_hz <= 0 or focus_high_hz <= focus_low_hz:
        raise ValueError("focus band invalide")
    if focus_strength <= 0:
        raise ValueError("focus_strength doit être > 0")

    f0 = 0.5 * (focus_low_hz + focus_high_hz)
    bw = 0.5 * (focus_high_hz - focus_low_hz)
    # Gaussian emphasis centered on band mid; w=1 outside, w=focus_strength near center.
    w = 1.0 + (focus_strength - 1.0) * np.exp(-0.5 * ((freqs_hz - f0) / (bw + EPS)) ** 2)
    return np.exp(np.log(np.maximum(mag, EPS)) * w)


def save_kernel(kernel: np.ndarray, sample_rate: int, destination: Path) -> None:
    np.savez(destination, kernel=kernel.astype(np.float64), sample_rate=sample_rate)
    wavfile.write(destination.with_suffix(".wav"), sample_rate, kernel.astype(np.float32))
    metadata = {
        "sample_rate": sample_rate,
        "kernel_length": len(kernel),
        "npz": destination.name,
        "wav": destination.with_suffix(".wav").name,
    }
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Derive an averaged FIR correction from capture pairs")
    parser.add_argument("--captures", default="captures", help="Dossier contenant les WAV")
    parser.add_argument("--fir-length", type=int, default=4096, help="Nombre de taps FIR")
    parser.add_argument("--n-fft", type=int, default=262144, help="Taille FFT utilisée pour H(f)")
    parser.add_argument("--smooth", type=int, default=201, help="Largeur de lissage (échantillons sur la courbe magnitude)")
    parser.add_argument(
        "--pre-eq-config",
        default=None,
        help="Optionnel: applique cet EQ (eq_settings.json) au signal [Res] avant de dériver le FIR (FIR résiduel)",
    )
    parser.add_argument("--focus-low", type=float, default=None, help="Bande focus (Hz): borne basse")
    parser.add_argument("--focus-high", type=float, default=None, help="Bande focus (Hz): borne haute")
    parser.add_argument(
        "--focus-strength",
        type=float,
        default=1.0,
        help="Poids de focus (>=1). 1=neutre, >1 accentue la correction dans la bande.",
    )
    parser.add_argument("--output", default="res_to_spk_fir.npz", help="Nom du fichier NPZ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folder = Path(args.captures)
    pairs = find_pairs(folder)
    if not pairs:
        raise RuntimeError("Aucune paire [Spk]/[Res] trouvée")

    pre_sos = None
    if args.pre_eq_config:
        eq_path = Path(args.pre_eq_config)
        eq_config = json.loads(eq_path.read_text())
        pre_sos = build_filterbank(eq_config)

    accum_freqs: np.ndarray | None = None
    accum_log_mag: np.ndarray | None = None
    sample_rate: int | None = None
    for idx, (spk_path, res_path) in enumerate(pairs, 1):
        sr_spk, spk = load_audio(spk_path)
        sr_res, res = load_audio(res_path)
        if sr_spk != sr_res:
            raise ValueError(f"Sample rates différents pour {spk_path.name}")
        sample_rate = sample_rate or sr_spk
        if sample_rate != sr_spk:
            raise ValueError("Incohérence de sample rate entre paires")
        if pre_sos is not None:
            res = signal.sosfilt(pre_sos, res)
        freqs, mag_ratio = compute_mag_ratio(spk, res, args.n_fft, sr_spk)
        log_mag = np.log(mag_ratio + EPS)
        if accum_freqs is None:
            accum_freqs = freqs
            accum_log_mag = log_mag
        else:
            accum_log_mag += log_mag
        print(f"[{idx}/{len(pairs)}] {spk_path.name}")

    assert accum_log_mag is not None and accum_freqs is not None and sample_rate is not None
    avg_mag = np.exp(accum_log_mag / len(pairs))
    avg_mag = apply_focus_weight(accum_freqs, avg_mag, args.focus_low, args.focus_high, args.focus_strength)
    kernel = fir_from_mag(accum_freqs, avg_mag, sample_rate, args.fir_length, args.smooth)
    save_kernel(kernel, sample_rate, Path(args.output))
    print(f"FIR sauvegardé: {args.output} ({len(kernel)} taps @ {sample_rate} Hz)")


if __name__ == "__main__":
    main()
