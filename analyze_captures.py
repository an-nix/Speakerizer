#!/usr/bin/env python3
"""Analyse les différences entre captures [Res] et [Spk] pour NAM."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import numpy as np
from scipy import signal
from scipy.io import wavfile

matplotlib.use("Agg")  # safe default when no display is available
import matplotlib.pyplot as plt  # noqa: E402


class CaptureAnalyzer:
    """Compare des paires [Spk]/[Res] et exporte une courbe de correction."""

    def __init__(self, sample_rate: int = 48000, nperseg: int = 4096, smooth_sigma: float = 5.0):
        self.sample_rate = sample_rate
        self.nperseg = int(nperseg)
        self.smooth_sigma = float(smooth_sigma)
        self.results: dict[str, dict[str, np.ndarray | float]] = {}

    @staticmethod
    def _load_capture(path: Path) -> tuple[int, np.ndarray]:
        sr, audio = wavfile.read(path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float64)
        peak = np.max(np.abs(audio)) or 1.0
        return sr, audio / peak

    @staticmethod
    def _frequency_response(audio: np.ndarray, sample_rate: int, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
        freqs, psd = signal.welch(audio, fs=sample_rate, nperseg=int(nperseg), scaling="spectrum", average="mean")
        return freqs, 10 * np.log10(psd + 1e-12)

    def compare_pair(self, spk_file: Path, res_file: Path, label: str) -> None:
        print(f"\n{'=' * 70}\nAnalyse: {label}\n{'=' * 70}")
        sr_spk, spk = self._load_capture(spk_file)
        sr_res, res = self._load_capture(res_file)
        if sr_spk != sr_res:
            raise ValueError(f"Sample rates différents ({sr_spk} vs {sr_res})")

        freqs, resp_spk = self._frequency_response(spk, sr_spk, nperseg=self.nperseg)
        _, resp_res = self._frequency_response(res, sr_res, nperseg=self.nperseg)
        diff = resp_spk - resp_res

        self.results[label] = {
            "freqs": freqs,
            "speaker_response": resp_spk,
            "load_response": resp_res,
            "difference": diff,
            "sample_rate": sr_spk,
        }

        print(
            f"Différence: moyenne {np.mean(diff):+.2f} dB | médiane {np.median(diff):+.2f} dB | "
            f"std {np.std(diff):+.2f} dB"
        )

    def plot(self, label: str, output: Path) -> None:
        if label not in self.results:
            raise KeyError(f"Pas de résultats pour {label}")
        data = self.results[label]
        freqs = data["freqs"]
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        fig.suptitle(f"Analyse: {label}", fontsize=14, fontweight="bold")

        axes[0].semilogx(freqs, data["speaker_response"], label="Haut-parleur", linewidth=2)
        axes[0].semilogx(freqs, data["load_response"], label="Charge résistive", linewidth=2)
        axes[0].set_ylabel("Amplitude (dB)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].semilogx(freqs, data["difference"], color="red")
        axes[1].axhline(0, color="k", linestyle="--", alpha=0.4)
        axes[1].set_ylabel("Δ (dB)")
        axes[1].grid(True, alpha=0.3)

        from scipy.ndimage import gaussian_filter1d

        if self.smooth_sigma > 0:
            smoothed = gaussian_filter1d(data["difference"], sigma=self.smooth_sigma)
        else:
            smoothed = data["difference"]
        axes[2].semilogx(freqs, data["difference"], alpha=0.3, label="Original", color="red")
        axes[2].semilogx(freqs, smoothed, label="Lissée", color="darkred", linewidth=2)
        axes[2].set_xlabel("Fréquence (Hz)")
        axes[2].set_ylabel("Δ (dB)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

        for ax in axes:
            ax.set_xlim([20, data["sample_rate"] / 2])

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(output, dpi=300)
        plt.close(fig)
        print(f"Graphique sauvegardé: {output}")

    def export_correction(self, destination: Path, mode: str = "mean", reference: str | None = None) -> None:
        if not self.results:
            raise RuntimeError("Aucun résultat à exporter")

        from scipy.ndimage import gaussian_filter1d

        labels = list(self.results.keys())
        ref = self.results[labels[0]]
        freqs = ref["freqs"]
        sample_rate = int(ref["sample_rate"])

        diffs = []
        for label in labels:
            data = self.results[label]
            if data["sample_rate"] != sample_rate:
                raise ValueError("Sample rate incohérent entre paires")
            if len(data["freqs"]) != len(freqs) or not np.allclose(data["freqs"], freqs):
                raise ValueError("Axes de fréquences incohérents entre paires")
            diffs.append(data["difference"])
        diff_stack = np.vstack(diffs)

        if mode == "reference":
            if not reference:
                raise ValueError("reference requis quand mode='reference'")
            matches = [lbl for lbl in labels if reference.lower() in lbl.lower()]
            if not matches:
                raise KeyError(f"Aucun label ne correspond à '{reference}'. Labels: {labels}")
            if len(matches) > 1:
                raise KeyError(f"Plusieurs labels correspondent à '{reference}': {matches}")
            aggregate = self.results[matches[0]]["difference"]
            desc = f"Courbe (reference={matches[0]}) [Res] → [Spk]"
        elif mode == "mean":
            aggregate = np.mean(diff_stack, axis=0)
            desc = "Courbe moyenne (mean) [Res] → [Spk]"
        elif mode == "median":
            aggregate = np.median(diff_stack, axis=0)
            desc = "Courbe moyenne (median) [Res] → [Spk]"
        else:
            raise ValueError("mode doit être 'mean', 'median' ou 'reference'")

        if self.smooth_sigma > 0:
            smoothed = gaussian_filter1d(aggregate, sigma=self.smooth_sigma)
        else:
            smoothed = aggregate
        payload = {
            "frequencies": freqs.tolist(),
            "correction_db": smoothed.tolist(),
            "sample_rate": sample_rate,
            "description": desc,
            "source_pairs": labels,
        }
        destination.write_text(json.dumps(payload, indent=2))
        print(f"Courbe exportée → {destination} ({mode}, {len(labels)} paires)")


def _escape_prefix(prefix: str) -> str:
    escaped = []
    for char in prefix:
        if char == "[":
            escaped.append("[[]")
        elif char == "]":
            escaped.append("[]]")
        else:
            escaped.append(char)
    return "".join(escaped)


def find_pairs(
    spk_dir: Path,
    res_dir: Path,
    spk_prefix: str,
    res_prefix: str,
) -> list[tuple[Path, Path, str]]:
    glob_pattern = f"{_escape_prefix(spk_prefix)}*.wav"
    spk_files = sorted(spk_dir.glob(glob_pattern))
    pairs: list[tuple[Path, Path, str]] = []
    for spk_path in spk_files:
        suffix = spk_path.name.replace(spk_prefix, "", 1).strip()
        candidate = f"{res_prefix} {suffix}".strip()
        res_path = res_dir / candidate
        if res_path.exists():
            label = suffix.replace("_", " ").strip() or "capture"
            pairs.append((spk_path, res_path, label))
    return pairs


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Analyse des paires [Spk]/[Res]")
    parser.add_argument("--spk-dir", default="captures", help="Dossier contenant les fichiers [Spk]")
    parser.add_argument("--res-dir", default="captures", help="Dossier contenant les fichiers [Res]")
    parser.add_argument("--spk-prefix", default="[Spk]", help="Préfixe des fichiers haut-parleur")
    parser.add_argument("--res-prefix", default="[Res]", help="Préfixe des fichiers charge")
    parser.add_argument("--output-dir", default="docs", help="Dossier de sortie pour les graphes")
    parser.add_argument("--tag", default="", help="Suffixe optionnel pour distinguer les sorties")
    parser.add_argument("--curve-out", default="correction_curve.json", help="Fichier de sortie pour la courbe moyenne")
    parser.add_argument("--curve-mode", choices=["mean", "median", "reference"], default="mean", help="Agrégation de la courbe")
    parser.add_argument(
        "--curve-reference",
        default=None,
        help="Substring du label à utiliser quand --curve-mode=reference (ex: 'M5 5')",
    )
    parser.add_argument("--no-export", action="store_true", help="N'écrit pas de courbe de correction")
    parser.add_argument(
        "--nperseg",
        type=int,
        default=4096,
        help="Taille de fenêtre Welch (plus grand = meilleure résolution fréquence).",
    )
    parser.add_argument(
        "--smooth-sigma",
        type=float,
        default=5.0,
        help="Sigma de lissage (gaussien) sur l'axe fréquence. 0 = pas de lissage.",
    )
    args = parser.parse_args()

    spk_dir = Path(args.spk_dir)
    res_dir = Path(args.res_dir)
    if not spk_dir.exists():
        raise FileNotFoundError(f"Dossier '{spk_dir}' introuvable")
    if not res_dir.exists():
        raise FileNotFoundError(f"Dossier '{res_dir}' introuvable")

    analyzer = CaptureAnalyzer(nperseg=args.nperseg, smooth_sigma=args.smooth_sigma)
    pairs = find_pairs(spk_dir, res_dir, args.spk_prefix, args.res_prefix)
    if not pairs:
        raise RuntimeError("Aucune paire [Spk]/[Res] trouvée")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for spk, res, label in pairs:
        analyzer.compare_pair(spk, res, label)
        safe_label = label.replace(" ", "_").lower()
        tag = f"{args.tag}_" if args.tag else ""
        analyzer.plot(label, output_dir / f"analysis_{tag}{safe_label}.png")

    if not args.no_export:
        analyzer.export_correction(Path(args.curve_out), mode=args.curve_mode, reference=args.curve_reference)
        print(f"Analyse terminée. Utilisez {args.curve_out} pour la suite.")


if __name__ == "__main__":
    main()
