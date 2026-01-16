#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Génère un EQ paramétrique pour transformer [Res] → [Spk]."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TARGET_FREQS = [47, 94, 120, 200, 400, 700, 1200, 2000, 4000, 8000, 12000, 16000]


def load_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError("correction_curve.json manquant. Lancez analyze_captures.py d'abord.")
    data = json.loads(path.read_text())
    return np.asarray(data["frequencies"]), np.asarray(data["correction_db"])


def choose_indices(freqs: np.ndarray, n_bands: int) -> list[int]:
    anchors = TARGET_FREQS[:n_bands]
    return sorted({int(np.argmin(np.abs(freqs - f))) for f in anchors if 20 <= f <= 20000})


def synthesize_response(bands: list[dict], freqs: np.ndarray) -> np.ndarray:
    response = np.zeros_like(freqs, dtype=np.float64)
    for band in bands:
        f0 = band["freq"]
        gain = band["gain"]
        ftype = band["type"]
        if ftype == "Low Shelf":
            response[freqs <= f0] += gain
            mask = (freqs > f0) & (freqs < f0 * 2)
            response[mask] += gain * (1 - (freqs[mask] - f0) / f0)
        elif ftype == "High Shelf":
            response[freqs >= f0] += gain
            mask = (freqs < f0) & (freqs > f0 / 2)
            response[mask] += gain * ((freqs[mask] - f0 / 2) / (f0 / 2))
        else:  # Peak
            q = band["q"]
            bw = f0 / max(q, 0.01)
            response += gain * np.exp(-((freqs - f0) / bw) ** 2)
    return response


def format_band(idx: int, band: dict) -> str:
    freq = band["freq"]
    freq_str = f"{freq:.0f} Hz" if freq < 1000 else f"{freq/1000:.1f} kHz"
    gain = f"{band['gain']:+.2f} dB"
    q = band["q"] if band["q"] is not None else "-"
    return f"{idx:<2} | {freq_str:<10} | {gain:<10} | {band['type']:<10} | {q}"


def main() -> None:
    freqs, correction = load_curve(Path("correction_curve.json"))
    best_bands: list[dict] | None = None
    best_error = float("inf")

    for n_bands in (8, 10, 12, 14):
        indices = choose_indices(freqs, n_bands)
        bands: list[dict] = []
        for i, idx in enumerate(indices):
            freq = freqs[idx]
            gain = correction[idx]
            if i == 0:
                bands.append({"freq": freq, "gain": gain, "type": "Low Shelf", "q": None})
            elif i == len(indices) - 1:
                bands.append({"freq": freq, "gain": gain, "type": "High Shelf", "q": None})
            else:
                if freq < 200:
                    q = 0.8
                elif freq < 1000:
                    q = 1.2
                elif freq < 5000:
                    q = 1.5
                else:
                    q = 1.8
                bands.append({"freq": freq, "gain": gain, "type": "Peak", "q": q})
        response = synthesize_response(bands, freqs)
        rms = np.sqrt(np.mean((correction - response) ** 2))
        print(f"{n_bands:2d} bandes → erreur RMS {rms:.3f} dB")
        if rms < best_error:
            best_error = rms
            best_bands = bands

    if best_bands is None:
        raise RuntimeError("Impossible de générer les bandes")

    payload = {"bands": best_bands, "sample_rate": 48000, "description": "Parametric EQ to transform [Res] to [Spk]"}
    Path("eq_settings.json").write_text(json.dumps(payload, indent=2))
    print("\nEq sauvegardé → eq_settings.json\n")
    print("Bande | Fréquence | Gain       | Type       | Q")
    print("----- | ---------- | ---------- | ---------- | ----")
    for idx, band in enumerate(best_bands, 1):
        print(format_band(idx, band))


if __name__ == "__main__":
    main()
