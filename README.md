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
| `generate_optimal_parametric_eq.py` | Fits an N-band parametric EQ preset (`eq_settings.json`) to a correction curve using the *actual biquad responses*. |
| `apply_eq_with_python.py` | Applies the parametric EQ to every `[Res]*.wav` file and exports NAM-compatible WAVs. |

## Suggested Workflow

### Setup

```bash
python3 -m venv venv
. venv/bin/activate
pip install -r requirements.txt
```

### Reproduce the latest (parametric-only, resonance-focused) pipeline

This is the exact flow used for the latest **parametric-only** exports (prioritizes the `M5_5` capture resonance around ~94 Hz).

```bash
# 1) Analyze capture pairs and export a correction curve from the desired reference pair
#    High-res + no smoothing keeps the 94 Hz resonance intact in the target curve.
python3 analyze_captures.py \
	--spk-dir captures --res-dir captures \
	--spk-prefix "[Spk]" --res-prefix "[Res]" \
	--output-dir docs \
	--curve-out correction_curve_ref_m5_5_hi_res.json \
	--curve-mode reference --curve-reference "M5 5" \
	--nperseg 16384 \
	--smooth-sigma 0

# 2) Fit the parametric EQ from that curve
#    - 18 bands gives enough flexibility to match both the low resonance and the highs.
#    - focus-strength > 1 prioritizes matching 70–140 Hz.
python3 generate_optimal_parametric_eq.py \
	--curve correction_curve_ref_m5_5_hi_res.json \
	--n-bands 18 \
	--focus-low 70 --focus-high 140 --focus-strength 4 \
	--output eq_settings_param_only_18_biquadfit_ref_m5_5_hires_focus_v2.json

# 3) Apply param EQ to every [Res] capture
python3 apply_eq_with_python.py \
	--input-dir captures \
	--output-dir nam_ready_param_only_18_biquadfit_ref_m5_5_hires_focus_v2 \
	--eq-config eq_settings_param_only_18_biquadfit_ref_m5_5_hires_focus_v2.json

# 4) (Optional) Re-analyze corrected vs speaker references
python3 analyze_captures.py \
	--spk-dir captures --res-dir nam_ready_param_only_18_biquadfit_ref_m5_5_hires_focus_v2 \
	--spk-prefix "[Spk]" --res-prefix "[Res_PyEQ]" \
	--output-dir docs \
	--tag param_only_18_biquadfit_ref_m5_5_hires_focus_v2 \
	--no-export
```

Notes:

- `apply_eq_with_python.py` writes 24-bit PCM WAV (format 1). It also RMS-matches by default; pass `--no-rms-match` to disable.

### Generic workflow (baseline)

```bash
# 1. Analyse les paires pour générer la courbe moyenne
python3 analyze_captures.py

# 2. Calculer le preset EQ paramétrique
python3 generate_optimal_parametric_eq.py

# 3. Appliquer la correction aux captures résistives
python3 apply_eq_with_python.py
```

The output folder defaults to `nam_ready/` and contains `[Res_PyEQ] ... .wav` files encoded as 24-bit PCM (format 1), ready for training. Pass `--no-rms-match` if you need to preserve the raw gain change introduced by the filters.

## NAM Training Checklist

1. **Preprocess consistently** — Whatever EQ/convolution you apply to mimic the speaker response must be applied to every copy the NAM trainer touches (train and validation targets). Mismatched targets trigger the ESR validation guard.
2. **Stay in PCM (format 1)** — When exporting, keep the files as 24-bit / 48 kHz / mono PCM. Avoid formats tagged as PCM Extensible (`65534`) to prevent `nam` from rejecting them.
3. **Level matching** — Preserve the RMS of the original resistive capture to keep the power-amp dynamics consistent. If your toolchain changes level, normalize the corrective output back to the source RMS before exporting.
4. **Validation** — Before launching a long training run, spot-check at least one preset: load `[Spk]`, your corrected `[Res]`, and confirm they null reasonably (low RMSE or ESR).
5. **Archiving** — Keep intermediate renders (e.g., corrected `[Res]` files) outside this repo if you need them, so the dataset here stays clean.
6. **Metadata** — Keep `eq_settings.json` + your chosen `correction_curve*.json` under version control so you can regenerate identical training targets later.
