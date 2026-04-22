#!/bin/bash
set -euo pipefail

ROOT="/Users/pith/Documents/New project/memory-benchmarks"
FOCUS_FILE="$ROOT/benchmarks/beam/focus/beam_pith_lane_a_cross_turn_ids.json"
PROJECT_NAME="${PROJECT_NAME:-beam-pith-lane-a-cross-turn-focus-20260421a}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
export PITH_BENCHMARK_MODE="${PITH_BENCHMARK_MODE:-true}"
export PITH_BENCHMARK_DEDUP_BYPASS="${PITH_BENCHMARK_DEDUP_BYPASS:-true}"
export PITH_MAX_INSIGHTS_PER_CALL="${PITH_MAX_INSIGHTS_PER_CALL:-30}"
export PITH_BEAM_SOURCE_MATERIALIZE="${PITH_BEAM_SOURCE_MATERIALIZE:-true}"

cd "$ROOT"

"$PYTHON_BIN" -m benchmarks.beam.run \
  --backend pith \
  --pith-host "${PITH_HOST:-http://127.0.0.1:8013}" \
  --pith-api-key "${PITH_API_KEY:?PITH_API_KEY must be set}" \
  --pith-db-path "${PITH_DB_PATH:?PITH_DB_PATH must point to benchmark pith.db}" \
  --project-name "$PROJECT_NAME" \
  --chat-sizes 100K \
  --conversations 0-2 \
  --question-ids-file "$FOCUS_FILE" \
  --top-k 200 \
  --top-k-cutoffs 10 \
  --max-workers 2
