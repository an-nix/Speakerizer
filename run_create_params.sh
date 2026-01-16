#!/usr/bin/env bash
set -euo pipefail

# Create median-based correction curves and param EQ JSONs.
# Writes curve JSONs and EQ JSONs into the repo `data/` folder.

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT_DIR/venv/bin/python"
ANALYZE="$ROOT_DIR/src/analyze_captures.py"
GENEQ="$ROOT_DIR/src/generate_optimal_parametric_eq.py"
CAPTURE_DIR="$ROOT_DIR/data/capture"

echo "Cleaning old analysis plots..."
rm -f "$ROOT_DIR"/docs/analysis_*.png || true

mkdir -p "$ROOT_DIR/data"
mkdir -p "$CAPTURE_DIR"

echo "Exporting median correction curves (high-res, no smoothing)..."
$PY $ANALYZE --spk-dir "$CAPTURE_DIR" --res-dir "$CAPTURE_DIR" --spk-prefix "[Spk]" --res-prefix "[Res]" \
  --curve-mode median --nperseg 16384 --smooth-sigma 0 --curve-out data/curve_res_median.json --tag curve_res_median

$PY $ANALYZE --spk-dir "$CAPTURE_DIR" --res-dir "$CAPTURE_DIR" --spk-prefix "[Spk]" --res-prefix "[-6Db]" \
  --curve-mode median --nperseg 16384 --smooth-sigma 0 --curve-out data/curve_-6db_median.json --tag curve_-6db_median

$PY $ANALYZE --spk-dir "$CAPTURE_DIR" --res-dir "$CAPTURE_DIR" --spk-prefix "[Spk]" --res-prefix "[-9Db]" \
  --curve-mode median --nperseg 16384 --smooth-sigma 0 --curve-out data/curve_-9db_median.json --tag curve_-9db_median

echo "Fitting parametric EQ presets (18 bands, resonance focus)..."
$PY $GENEQ --curve data/curve_res_median.json --output data/eq_settings_res_median.json --n-bands 18 --focus-low 70 --focus-high 140 --focus-strength 4 --iters 30 --l2 0.002 --max-gain 12

$PY $GENEQ --curve data/curve_-6db_median.json --output data/eq_settings_-6db_median.json --n-bands 18 --focus-low 70 --focus-high 140 --focus-strength 4 --iters 30 --l2 0.002 --max-gain 12

$PY $GENEQ --curve data/curve_-9db_median.json --output data/eq_settings_-9db_median.json --n-bands 18 --focus-low 70 --focus-high 140 --focus-strength 4 --iters 30 --l2 0.002 --max-gain 12

echo "Done. Curve and EQ JSON files are in data/"
ls -l data/curve_*.json data/eq_settings_*.json || true
