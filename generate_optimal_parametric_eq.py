#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Génère un EQ paramétrique pour transformer [Res] → [Spk].

This version fits gains using the *actual* biquad (SOS) magnitude responses
implemented in apply_eq_with_python.py, instead of a synthetic Gaussian/shelf
approximation. This helps increase the number of bands while keeping the 94 Hz
resonance matching stable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

# Dense low-end anchors (resonances), then a sensible spread into the highs.
LOW_ANCHORS = [47, 60, 70, 80, 90, 94, 105, 117, 135, 160, 199, 250, 320, 398]
MID_ANCHORS = [500, 703, 900, 1195, 1600, 2004, 2800, 3996]
HIGH_ANCHORS = [5600, 8004, 10000, 12000, 14000, 16000]


def build_anchors(n_bands: int) -> list[float]:
    if n_bands < 4:
        raise ValueError("n_bands doit être >= 4")
    # Always include endpoints so shelves land where intended.
    anchors: list[float] = [LOW_ANCHORS[0]]
    remaining = n_bands - 2

    # Allocate density to keep low resonance detail while still correcting highs.
    # (Param-only needs a real band around ~8 kHz, otherwise HF deltas remain.)
    low_budget = int(round(remaining * 0.50))
    mid_budget = int(round(remaining * 0.25))
    high_budget = remaining - low_budget - mid_budget

    def take(pool: list[float], k: int) -> list[float]:
        if k <= 0:
            return []
        if k >= len(pool):
            return pool[:]
        idx = np.linspace(0, len(pool) - 1, num=k)
        return [pool[int(round(i))] for i in idx]

    anchors.extend(take(LOW_ANCHORS[1:], low_budget))
    anchors.extend(take(MID_ANCHORS, mid_budget))
    anchors.extend(take(HIGH_ANCHORS[:-1], high_budget))
    anchors.append(HIGH_ANCHORS[-1])

    # De-dup while preserving order
    out: list[float] = []
    seen: set[float] = set()
    for f in anchors:
        if f not in seen:
            out.append(float(f))
            seen.add(f)
    return out


def load_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError("correction_curve.json manquant. Lancez analyze_captures.py d'abord.")
    data = json.loads(path.read_text())
    return np.asarray(data["frequencies"], dtype=np.float64), np.asarray(data["correction_db"], dtype=np.float64)


def choose_indices(freqs: np.ndarray, n_bands: int) -> list[int]:
    anchors = build_anchors(n_bands)
    used: set[int] = set()
    indices: list[int] = []
    for f in anchors:
        if not (20 <= f <= 20000):
            continue
        base = int(np.argmin(np.abs(freqs - f)))
        if base not in used:
            idx = base
        else:
            # If two anchors land on the same FFT bin, nudge to nearest free bin.
            idx = None
            for delta in range(1, 200):
                left = base - delta
                right = base + delta
                if left >= 0 and left not in used:
                    idx = left
                    break
                if right < len(freqs) and right not in used:
                    idx = right
                    break
            if idx is None:
                raise RuntimeError("Impossible de sélectionner des indices uniques")
        used.add(idx)
        indices.append(int(idx))
    if len(indices) < 3:
        raise RuntimeError("Pas assez de bandes sélectionnées")
    return sorted(indices)


def db_to_a(gain_db: float) -> float:
    return 10 ** (gain_db / 40.0)


def peak_sos(freq: float, q: float, gain_db: float, fs: float) -> np.ndarray:
    a = db_to_a(gain_db)
    w0 = 2 * np.pi * (freq / fs)
    alpha = np.sin(w0) / (2 * q)
    cos_w0 = np.cos(w0)
    b0 = 1 + alpha * a
    b1 = -2 * cos_w0
    b2 = 1 - alpha * a
    a0 = 1 + alpha / a
    a1 = -2 * cos_w0
    a2 = 1 - alpha / a
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def shelf_sos(freq: float, gain_db: float, fs: float, mode: str) -> np.ndarray:
    a = db_to_a(gain_db)
    w0 = 2 * np.pi * (freq / fs)
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    s = 1.0
    alpha = sin_w0 / 2 * np.sqrt((a + 1 / a) * (1 / s - 1) + 2)
    beta = 2 * np.sqrt(a) * alpha
    if mode == "low":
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
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def band_q(freq: float) -> float:
    # Higher Q around the ~94 Hz resonance to preserve the "speaker feel".
    if 70 <= freq <= 140:
        return 3.0
    if freq < 250:
        return 1.6
    if freq < 1000:
        return 1.2
    if freq < 5000:
        return 1.5
    return 1.8


def band_response_db(band: dict, gain_db: float, freqs_hz: np.ndarray, sample_rate: float) -> np.ndarray:
    band_type = str(band["type"]).lower()
    f0 = float(band["freq"])
    if band_type == "peak":
        q = float(band["q"])
        sos = peak_sos(f0, q, gain_db, sample_rate)
    elif band_type == "low shelf":
        sos = shelf_sos(f0, gain_db, sample_rate, mode="low")
    elif band_type == "high shelf":
        sos = shelf_sos(f0, gain_db, sample_rate, mode="high")
    else:
        raise ValueError(f"Type inconnu: {band['type']}")

    w = 2 * np.pi * np.clip(freqs_hz / sample_rate, 0.0, 0.499999)
    _, h = signal.sosfreqz(sos.reshape(1, 6), worN=w)
    mag = np.abs(h)
    return 20 * np.log10(mag + 1e-12)


def total_response_db(bands: list[dict], gains_db: np.ndarray, freqs_hz: np.ndarray, sample_rate: float) -> np.ndarray:
    total = np.zeros_like(freqs_hz, dtype=np.float64)
    for band, gain in zip(bands, gains_db, strict=True):
        total += band_response_db(band, float(gain), freqs_hz, sample_rate)
    return total


def solve_gains_iterative(
    bands: list[dict],
    freqs_hz: np.ndarray,
    target_db: np.ndarray,
    sample_rate: float,
    weights: np.ndarray,
    l2: float,
    iters: int,
    eps_db: float,
    max_gain_db: float,
) -> np.ndarray:
    n = len(bands)
    gains = np.zeros(n, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != freqs_hz.shape:
        raise ValueError("weights doit avoir la même forme que freqs_hz")
    w = w / (np.max(w) + 1e-12)

    for _ in range(max(1, int(iters))):
        current = total_response_db(bands, gains, freqs_hz, sample_rate)
        resid = (target_db - current)

        # Jacobian: d(response_db)/d(gain_db)
        J = np.empty((freqs_hz.size, n), dtype=np.float64)
        for i, band in enumerate(bands):
            g = float(gains[i])
            rp = band_response_db(band, g + eps_db, freqs_hz, sample_rate)
            rm = band_response_db(band, g - eps_db, freqs_hz, sample_rate)
            J[:, i] = (rp - rm) / (2 * eps_db)

        A = J * w[:, None]
        y = resid * w

        if l2 > 0:
            ATA = A.T @ A
            ATy = A.T @ y
            delta = np.linalg.solve(ATA + (l2 * np.eye(n)), ATy)
        else:
            delta, *_ = np.linalg.lstsq(A, y, rcond=None)

        gains = np.clip(gains + delta, -max_gain_db, max_gain_db)
        if float(np.max(np.abs(delta))) < 1e-3:
            break

    return gains


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Génère un EQ paramétrique pour transformer [Res] → [Spk].")
    parser.add_argument("--curve", default="correction_curve.json", help="Courbe de correction source")
    parser.add_argument(
        "--band-counts",
        default="8,10,12,14,16,18,20",
        help="Liste de nombres de bandes à tester (séparés par des virgules)",
    )
    parser.add_argument(
        "--n-bands",
        type=int,
        default=None,
        help="Force un nombre de bandes (ignore --band-counts)",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=0.05,
        help="Regularisation L2 (ridge) pour stabiliser les gains.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=4,
        help="Nombre d'itérations d'optimisation (Gauss-Newton).",
    )
    parser.add_argument(
        "--max-gain",
        type=float,
        default=12.0,
        help="Clip des gains (dB) pour rester NAM-friendly.",
    )
    parser.add_argument("--focus-low", type=float, default=70.0, help="Borne basse de la zone à prioriser (Hz).")
    parser.add_argument("--focus-high", type=float, default=140.0, help="Borne haute de la zone à prioriser (Hz).")
    parser.add_argument(
        "--focus-strength",
        type=float,
        default=1.0,
        help="Multiplicateur de poids dans la zone [focus-low, focus-high].",
    )
    parser.add_argument("--output", default="eq_settings.json", help="Fichier de sortie")
    return parser.parse_args()


def format_band(idx: int, band: dict) -> str:
    freq = band["freq"]
    freq_str = f"{freq:.0f} Hz" if freq < 1000 else f"{freq/1000:.1f} kHz"
    gain = f"{band['gain']:+.2f} dB"
    q = band["q"] if band["q"] is not None else "-"
    return f"{idx:<2} | {freq_str:<10} | {gain:<10} | {band['type']:<10} | {q}"


def main() -> None:
    args = parse_args()
    freqs, correction = load_curve(Path(args.curve))
    best_bands: list[dict] | None = None
    best_error = float("inf")
    sample_rate = 48000.0

    if args.n_bands is not None:
        band_counts = [int(args.n_bands)]
    else:
        band_counts = [int(x.strip()) for x in args.band_counts.split(",") if x.strip()]
    for n_bands in band_counts:
        indices = choose_indices(freqs, n_bands)
        bands: list[dict] = []
        for i, idx in enumerate(indices):
            freq = freqs[idx]
            if i == 0:
                bands.append({"freq": float(freq), "gain": 0.0, "type": "Low Shelf", "q": None})
            elif i == len(indices) - 1:
                bands.append({"freq": float(freq), "gain": 0.0, "type": "High Shelf", "q": None})
            else:
                bands.append({"freq": float(freq), "gain": 0.0, "type": "Peak", "q": float(band_q(float(freq)))})

        weights = np.ones_like(freqs, dtype=np.float64)
        if args.focus_strength and float(args.focus_strength) != 1.0:
            lo = float(args.focus_low)
            hi = float(args.focus_high)
            if hi <= lo:
                raise ValueError("focus-high doit être > focus-low")
            focus = (freqs >= lo) & (freqs <= hi)
            weights[focus] *= float(args.focus_strength)

        gains = solve_gains_iterative(
            bands,
            freqs,
            correction,
            sample_rate,
            weights=weights,
            l2=float(args.l2),
            iters=int(args.iters),
            eps_db=0.25,
            max_gain_db=float(args.max_gain),
        )
        response = total_response_db(bands, gains, freqs, sample_rate)
        rms = float(np.sqrt(np.mean((correction - response) ** 2)))
        print(f"{len(bands):2d} bandes → erreur RMS {rms:.3f} dB")
        if rms < best_error:
            best_error = rms
            for b, g in zip(bands, gains, strict=True):
                b["gain"] = float(g)
            best_bands = bands

    if best_bands is None:
        raise RuntimeError("Impossible de générer les bandes")

    payload = {"bands": best_bands, "sample_rate": 48000, "description": "Parametric EQ to transform [Res] to [Spk]"}
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(f"\nEq sauvegardé → {args.output}\n")
    print("Bande | Fréquence | Gain       | Type       | Q")
    print("----- | ---------- | ---------- | ---------- | ----")
    for idx, band in enumerate(best_bands, 1):
        print(format_band(idx, band))


if __name__ == "__main__":
    main()
