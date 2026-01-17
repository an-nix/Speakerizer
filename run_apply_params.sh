#!/usr/bin/env bash
set -euo pipefail

# Apply the EQ presets stored in data/ to the matching capture sets.
# Produces NAM-ready folders and re-runs analysis comparing corrected outputs to [Spk].

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT_DIR/venv/bin/python"
APPLY="$ROOT_DIR/src/apply_eq_with_python.py"
ANALYZE="$ROOT_DIR/src/analyze_captures.py"
CAPTURE_DIR="$ROOT_DIR/data/capture"
OUTPUT_DIR="$ROOT_DIR/output"
mkdir -p "$OUTPUT_DIR"

HEADROOM_DB="1.0"

mkdir -p nam_ready_res_median nam_ready_-6db_median nam_ready_-9db_median

echo "Applying eq_settings_res_median.json -> $OUTPUT_DIR/nam_ready_res_median/"
$PY $APPLY --input-dir "$CAPTURE_DIR" --output-dir "$OUTPUT_DIR/nam_ready_res_median" --pattern "[Res]*.wav" --eq-config data/eq_settings_res_median.json --peak-headroom-db "$HEADROOM_DB"

echo "Applying eq_settings_-6db_median.json -> $OUTPUT_DIR/nam_ready_-6db_median/"
$PY $APPLY --input-dir "$CAPTURE_DIR" --output-dir "$OUTPUT_DIR/nam_ready_-6db_median" --pattern "[-6Db]*.wav" --eq-config data/eq_settings_-6db_median.json --peak-headroom-db "$HEADROOM_DB"

echo "Applying eq_settings_-9db_median.json -> $OUTPUT_DIR/nam_ready_-9db_median/"
$PY $APPLY --input-dir "$CAPTURE_DIR" --output-dir "$OUTPUT_DIR/nam_ready_-9db_median" --pattern "[-9Db]*.wav" --eq-config data/eq_settings_-9db_median.json --peak-headroom-db "$HEADROOM_DB"

echo "Re-running analysis on corrected outputs (high-res, no smoothing)..."
 $PY $ANALYZE --spk-dir "$CAPTURE_DIR" --res-dir "$OUTPUT_DIR/nam_ready_res_median" --spk-prefix "[Spk]" --res-prefix "[Res_PyEQ]" --nperseg 16384 --smooth-sigma 0 --tag analysis_res_median

 $PY $ANALYZE --spk-dir "$CAPTURE_DIR" --res-dir "$OUTPUT_DIR/nam_ready_-6db_median" --spk-prefix "[Spk]" --res-prefix "[-6Db_PyEQ]" --nperseg 16384 --smooth-sigma 0 --tag analysis_-6db_median

 $PY $ANALYZE --spk-dir "$CAPTURE_DIR" --res-dir "$OUTPUT_DIR/nam_ready_-9db_median" --spk-prefix "[Spk]" --res-prefix "[-9Db_PyEQ]" --nperseg 16384 --smooth-sigma 0 --tag analysis_-9db_median

echo "Done. NAM-ready outputs in nam_ready_*/ and analysis plots in docs/."
ls -l nam_ready_* | sed -n '1,120p' || true
