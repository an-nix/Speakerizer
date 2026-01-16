# Speakerizer Capture Set

This repository now holds both the raw capture set and the rebuilt tooling needed to transform resistive captures into NAM-ready speaker equivalents.

- `captures/` — Paired WAV files recorded with both the real speaker (`[Spk]`) and the resistive load (`[Res]`). All files are 24-bit PCM, 48 kHz mono.
- `docs/` — Additional background notes on the recommended correction workflow.
- Python utilities — See below for usage.

## Capture Naming

Each file uses the pattern `[Type] Gx Bx Mx Tx MVx.wav`, where:

- `[Type]` is either `[Spk]` (speaker capture) or `[Res]` (resistive load capture).
- `G`, `B`, `M`, `T`, `MV` encode Gain, Bass, Mid, Treble, and Master Volume positions.

Pairs share the same suffix, which makes it easy to build lookup tables or scripts that map `[Res]` to `[Spk]`.

## Tooling Overview

| Script | Purpose |
| ------ | ------- |
| `analyze_captures.py` | Scans `captures/`, matches `[Spk]/[Res]` pairs, plots their spectral deltas, and exports `correction_curve.json`. |
| `generate_optimal_parametric_eq.py` | Fits ~12-band param EQ settings (`eq_settings.json`) to the averaged correction curve. |
| `derive_res_to_spk_fir.py` | Builds an optional FIR kernel (`res_to_spk_fir.npz/.wav`) by averaging the complex transfer functions across all pairs. |
| `apply_eq_with_python.py` | Applies the parametric EQ, the FIR, or both to every `[Res]*.wav` file and exports NAM-compatible WAVs. |

## Suggested Workflow

### Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce the latest (resonance-focused) pipeline

This is the exact flow used for the latest “best fit” exports (prioritizes the `M5_5` capture resonance around ~94 Hz while still averaging the FIR across all pairs).

```bash
# 1) Analyze capture pairs and export a correction curve from the desired reference pair
#    (we match by substring inside the label; here it targets the file with “M5 5”)
python3 analyze_captures.py \
	--spk-dir captures --res-dir captures \
	--spk-prefix "[Spk]" --res-prefix "[Res]" \
	--output-dir docs \
	--curve-out correction_curve.json \
	--curve-mode reference --curve-reference "M5 5"

# 2) Fit the parametric EQ from that curve
python3 generate_optimal_parametric_eq.py

# 3) Derive a residual FIR *after* applying the EQ (prevents double-correction)
#    + focus more strongly on 70–140 Hz to better preserve the low-frequency resonance
python3 derive_res_to_spk_fir.py \
	--captures captures \
	--fir-length 4096 \
	--pre-eq-config eq_settings.json \
	--focus-low 70 --focus-high 140 --focus-strength 1.8 \
	--output res_to_spk_fir_residual.npz

# 4) Apply param EQ + residual FIR to every [Res] capture
python3 apply_eq_with_python.py \
	--input-dir captures \
	--output-dir nam_ready_best \
	--mode both \
	--fir-path res_to_spk_fir_residual.npz

# 5) (Optional) Re-analyze corrected vs speaker references
python3 analyze_captures.py \
	--spk-dir captures --res-dir nam_ready_best \
	--spk-prefix "[Spk]" --res-prefix "[Res_PyEQ]" \
	--output-dir docs \
	--tag best_resfocus_weighted \
	--no-export
```

Notes:

- You may see: `firwin2 requiert un nombre impair de taps — utilisation de 4097 au lieu de 4096.` This is expected: `firwin2` requires an odd tap count; the script auto-bumps the value.
- `apply_eq_with_python.py` writes 24-bit PCM WAV (format 1). It also RMS-matches by default; pass `--no-rms-match` to disable.

### Generic workflow (baseline)

```bash
# 1. Analyse les paires pour générer la courbe moyenne
python3 analyze_captures.py

# 2. Calculer le preset EQ paramétrique
python3 generate_optimal_parametric_eq.py

# 3. (Optionnel) Calculer un FIR moyen
python3 derive_res_to_spk_fir.py --fir-length 4096 --output res_to_spk_fir.npz

# 4. Appliquer la correction aux captures résistives
python3 apply_eq_with_python.py --mode param            # param EQ seul
python3 apply_eq_with_python.py --mode both --fir-path res_to_spk_fir.npz  # EQ + FIR
```

The output folder defaults to `nam_ready/` and contains `[Res_PyEQ] ... .wav` files encoded as 24-bit PCM (format 1), ready for training. Pass `--no-rms-match` if you need to preserve the raw gain change introduced by the filters.

## NAM Training Checklist

1. **Preprocess consistently** — Whatever EQ/convolution you apply to mimic the speaker response must be applied to every copy the NAM trainer touches (train and validation targets). Mismatched targets trigger the ESR validation guard.
2. **Stay in PCM (format 1)** — When exporting, keep the files as 24-bit / 48 kHz / mono PCM. Avoid formats tagged as PCM Extensible (`65534`) to prevent `nam` from rejecting them.
3. **Level matching** — Preserve the RMS of the original resistive capture to keep the power-amp dynamics consistent. If your toolchain changes level, normalize the corrective output back to the source RMS before exporting.
4. **Validation** — Before launching a long training run, spot-check at least one preset: load `[Spk]`, your corrected `[Res]`, and confirm they null reasonably (low RMSE or ESR).
5. **Archiving** — Keep intermediate renders (e.g., corrected `[Res]` files) outside this repo if you need them, so the dataset here stays clean.
6. **Metadata** — Keep `eq_settings.json`, `correction_curve.json`, and any FIR kernels under version control so you can regenerate identical training targets later.
