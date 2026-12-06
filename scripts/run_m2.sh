#!/usr/bin/env bash
# Phase 2 automated pipeline (Linux/macOS):  bash scripts/run_m2.sh [LIMIT_IMAGES] [--no-qualitative]
# Assumes the virtual environment is activated and dependencies are installed (README section 2).
# The human timing sessions are interactive and run separately (README section 5).
set -euo pipefail
cd "$(dirname "$0")/.."

LIMIT=()
QUAL=()
for arg in "$@"; do
  case "$arg" in
    --no-qualitative) QUAL=(--no-qualitative) ;;
    *[0-9]*) LIMIT=(--limit-images "$arg") ;;
  esac
done

step() { echo; echo "==> $1"; shift; "$@"; }

step "Check environment"           python scripts/check_env.py
step "Unit tests"                  python -m pytest -q
step "Download COCO annotations"   python scripts/download_coco_annotations.py
[ -f data/subset/subset_ids.json ] || step "Build COCO subset (seed 42)" python -m annotool.data.make_subset
step "Fetch 400 subset images"     python scripts/fetch_images.py
step "Download SAM 2.1 Hiera-Tiny" python scripts/download_checkpoint.py
[ -f data/subset/timing_tasks.json ] || step "Timing task file" python -m annotool.data.make_timing_tasks
step "Automated evaluation (test)" python -m annotool.eval.run_auto_eval --split test "${LIMIT[@]+"${LIMIT[@]}"}"
step "Tables"                      python -m annotool.eval.make_tables --split test
if ls outputs/sessions/*.jsonl >/dev/null 2>&1; then
  step "Timing analysis"           python -m annotool.eval.timing_analysis
fi
step "Figures"                     python -m annotool.eval.make_figures --split test "${QUAL[@]+"${QUAL[@]}"}"
step "Report numbers (LaTeX macros)" python -m annotool.eval.report_numbers --split test

echo; echo "Phase 2 automated pipeline finished. Tables: outputs/tables, figures: outputs/figures (copied to report/), numbers: report/generated/m2_numbers.tex."
