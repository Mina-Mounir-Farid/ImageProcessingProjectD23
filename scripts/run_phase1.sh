#!/usr/bin/env bash
# Phase 1 end-to-end run (Linux/macOS):  bash scripts/run_phase1.sh
# Assumes the virtual environment is activated and dependencies are installed (README section 2).
set -euo pipefail
cd "$(dirname "$0")/.."

step() { echo; echo "==> $1"; shift; "$@"; }

step "Check environment"           python scripts/check_env.py
step "Unit tests"                  python -m pytest -q
step "Download COCO annotations"   python scripts/download_coco_annotations.py
step "Build COCO subset (seed 42)" python -m annotool.data.make_subset
step "Fetch 400 subset images"     python scripts/fetch_images.py
step "Download SAM 2.1 Hiera-Tiny" python scripts/download_checkpoint.py
step "SAM 2 CPU inference demo"    python -m annotool.sam.demo_inference --split dev --n-images 20

echo; echo "Phase 1 pipeline finished. Interactive prototype: python -m annotool.tool.click_demo"
