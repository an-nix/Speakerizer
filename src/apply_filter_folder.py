#!/usr/bin/env python3
"""Apply the parametric EQ preset to all WAV files in a folder.

This is a thin wrapper around apply_eq_with_python.py utilities, but with a
simpler UX: point it at a folder and it processes every matching .wav file.

Outputs are NAM-friendly: mono, 48 kHz, 24-bit PCM (fmt=1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.apply_eq_with_python import build_filterbank, process_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply parametric EQ to all WAVs in a folder")
    parser.add_argument("input_dir", help="Input folder containing WAV files")
    parser.add_argument("output_dir", help="Output folder for processed WAV files")
    parser.add_argument(
        "--pattern",
        default="*.wav",
        help="Glob pattern inside input_dir (default: *.wav)",
    )
    parser.add_argument(
        "--eq-config",
        default="eq_settings.json",
        help="EQ preset JSON (default: eq_settings.json)",
    )
    parser.add_argument("--no-rms-match", action="store_true", help="Disable RMS matching")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    config_path = Path(args.eq_config)
    if not config_path.exists():
        raise FileNotFoundError(f"EQ config not found: {config_path}")

    eq_config = json.loads(config_path.read_text())
    sos = build_filterbank(eq_config)
    target_sr = int(eq_config["sample_rate"])

    files = sorted([p for p in input_dir.glob(args.pattern) if p.is_file()])
    if not files:
        raise FileNotFoundError(f"No files matched {args.pattern} in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n════════════════════════════════════════════════════════════")
    print("  APPLY EQ TO FOLDER → NAM")
    print("════════════════════════════════════════════════════════════\n")

    for idx, wav_path in enumerate(files, 1):
        print(f"[{idx}/{len(files)}] {wav_path.name}")
        process_file(
            wav_path,
            output_dir,
            target_sr,
            sos,
            rms_match=not args.no_rms_match,
        )

    print(f"\nDone. Files written to {output_dir}/")


if __name__ == "__main__":
    main()
