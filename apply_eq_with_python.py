#!/usr/bin/env python3
"""Applique la correction [Res] → [Spk] sans dépendre de SoX.

Parametric EQ only (FIR support removed).
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import sosfilt

PCM24_MAX = 2 ** 23 - 1
PCM24_MIN = -2 ** 23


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


def build_filterbank(eq_config: dict) -> np.ndarray:
    fs = eq_config["sample_rate"]
    sos = []
    for band in eq_config["bands"]:
        eq_type = band["type"].lower()
        freq = float(band["freq"])
        gain = float(band["gain"])
        if eq_type == "peak":
            sos.append(peak_sos(freq, float(band["q"]), gain, fs))
        elif eq_type == "low shelf":
            sos.append(shelf_sos(freq, gain, fs, mode="low"))
        elif eq_type == "high shelf":
            sos.append(shelf_sos(freq, gain, fs, mode="high"))
        else:
            raise ValueError(f"Filtre non supporté: {band['type']}")
    return np.vstack(sos)


def int24_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, PCM24_MIN, PCM24_MAX).astype(np.int32)
    packed = np.empty((clipped.size, 3), dtype=np.uint8)
    packed[:, 0] = clipped & 0xFF
    packed[:, 1] = (clipped >> 8) & 0xFF
    packed[:, 2] = (clipped >> 16) & 0xFF
    return packed.tobytes()


def write_pcm24(path: Path, sample_rate: int, mono_signal: np.ndarray) -> None:
    scaled = np.clip(mono_signal, -1.0, 1.0 - (1.0 / PCM24_MAX))
    int_samples = np.rint(scaled * PCM24_MAX).astype(np.int32)
    raw = int24_bytes(int_samples)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)
        wav.setframerate(sample_rate)
        wav.writeframes(raw)


def detect_norm_from_header(path: Path, dtype: np.dtype) -> float:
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
    norm = detect_norm_from_header(path, data.dtype)
    return sr, data.astype(np.float64) / (norm + 1e-12)


def apply_param_eq(audio: np.ndarray, sos: Optional[np.ndarray]) -> np.ndarray:
    if sos is None:
        return audio
    return sosfilt(sos, audio)


def process_file(
    path: Path,
    output_dir: Path,
    target_sr: int,
    sos: Optional[np.ndarray],
    rms_match: bool,
) -> Path:
    sr, audio = load_audio(path)
    if sr != target_sr:
        raise ValueError(f"Sample rate {sr} Hz inattendu pour {path.name} (attendu {target_sr} Hz)")

    baseline_rms = np.sqrt(np.mean(audio ** 2)) + 1e-12
    transformed = apply_param_eq(audio, sos)
    if rms_match:
        new_rms = np.sqrt(np.mean(transformed ** 2)) + 1e-12
        transformed *= baseline_rms / new_rms

    out_name = path.name.replace("[Res]", "[Res_PyEQ]")
    out_path = output_dir / out_name
    write_pcm24(out_path, target_sr, transformed)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Applique une correction paramétrique aux captures [Res]")
    parser.add_argument("--input-dir", default="captures", help="Dossier d'entrée")
    parser.add_argument("--pattern", default="[Res]*.wav", help="Motif de fichiers")
    parser.add_argument("--output-dir", default="nam_ready", help="Dossier de sortie")
    parser.add_argument("--eq-config", default="eq_settings.json", help="Paramètres EQ paramétrique")
    parser.add_argument("--no-rms-match", action="store_true", help="Désactive l'alignement RMS")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pattern = args.pattern.replace("[Res]", "[[]Res[]]")
    input_files: Iterable[Path] = sorted(Path(args.input_dir).glob(pattern))
    input_files = [p for p in input_files if p.is_file()]
    if not input_files:
        raise FileNotFoundError("Aucun fichier [Res] trouvé")

    config_path = Path(args.eq_config)
    if not config_path.exists():
        raise FileNotFoundError("eq_settings.json manquant. Lancez generate_optimal_parametric_eq.py")
    eq_config = json.loads(config_path.read_text())
    sos = build_filterbank(eq_config)
    target_sr = int(eq_config["sample_rate"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n════════════════════════════════════════════════════════════")
    print("  PYTHON EQ PIPELINE → NAM")
    print("════════════════════════════════════════════════════════════\n")

    for idx, wav_path in enumerate(input_files, 1):
        print(f"[{idx}/{len(input_files)}] {wav_path.name}")
        out_file = process_file(
            wav_path,
            output_dir,
            target_sr,
            sos,
            rms_match=not args.no_rms_match,
        )
        with wave.open(str(out_file), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            print(f"  ✓ {out_file.name} | {duration:.2f}s @ {wav.getframerate()} Hz | fmt=1")

    print(f"\nFichiers sauvegardés dans {output_dir}/")


if __name__ == "__main__":
    main()
