#!/usr/bin/env bash
# Phase 3 pipeline (Linux/macOS).
#
#   bash scripts/run_all.sh --verify-only   # quick check: env check, env report, full pytest, M3 artifacts present
#   bash scripts/run_all.sh                # full pipeline (re-runs CPU inference; ~30-60 min):
#                                          #   env check -> env report -> pytest
#                                          #   -> M3 automated benchmark + tables + figures
#                                          #   -> ablations A1-A4 + tables + figures
#                                          #   -> study tasks (+ user-study stats if real M3 sessions exist)
#
# Assumes the virtual environment is activated (./setup.sh). Uses "python" if available, else "python3".
# Phase 2 raw results (outputs/auto_eval/test, outputs/tables/m2_*) are never written by this script.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  # prefer the project virtual environment created by ./setup.sh, then an activated/system python
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python
  elif [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
  elif [ -n "${VIRTUAL_ENV:-}" ]; then PY=python
  elif command -v python >/dev/null 2>&1 && python -c "import torch" >/dev/null 2>&1; then PY=python
  elif command -v python3 >/dev/null 2>&1 && python3 -c "import torch" >/dev/null 2>&1; then PY=python3
  elif command -v python >/dev/null 2>&1; then PY=python
  else PY=python3; fi
fi
echo "Using Python: $PY"
if [ -n "${PYTHONPATH:-}" ]; then export PYTHONPATH="$PWD/src:$PYTHONPATH"; else export PYTHONPATH="$PWD/src"; fi
export MPLBACKEND="${MPLBACKEND:-Agg}"

VERIFY_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --verify-only) VERIFY_ONLY=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $arg (use --verify-only or --help)"; exit 2 ;;
  esac
done

step() { echo; echo "==> $1"; shift; "$@"; }
fail=0
check_file() {
  if [ -s "$1" ]; then echo "  [ok]   $1"; else echo "  [FAIL] missing or empty: $1"; fail=1; fi
}

verify_artifacts() {
  echo; echo "==> Verify Phase 3 artifacts"
  for f in \
    outputs/env.txt requirements.lock.txt \
    outputs/auto_eval_m3/test/per_instance.csv \
    outputs/ablations/a1_prompts.csv outputs/ablations/a2_multimask.csv \
    outputs/ablations/a3_tiny.csv outputs/ablations/a3_small.csv outputs/ablations/a4_morphology.csv \
    outputs/tables/m3_main.csv outputs/tables/m3_main.tex outputs/tables/m3_noc.csv outputs/tables/m3_noc.tex \
    outputs/tables/m3_latency.tex outputs/tables/m3_by_size.tex \
    outputs/tables/m3_ablation_a1.tex outputs/tables/m3_ablation_a2.tex \
    outputs/tables/m3_ablation_a3.tex outputs/tables/m3_ablation_a4.tex \
    outputs/figures/m3_miou_biou_vs_clicks.png outputs/figures/m3_iou_biou_distribution.png \
    outputs/figures/m3_by_size_and_category.png outputs/figures/m3_qualitative_examples.png \
    outputs/figures/m3_ablation_a1.png outputs/figures/m3_ablation_a2.png \
    outputs/figures/m3_ablation_a3.png outputs/figures/m3_ablation_a4.png \
    outputs/figures/m3_study_tasks_overview.png outputs/figures/m3_study_tasks_samples.png \
    data/subset/study_tasks.json \
    README.md docs/DATASET.md docs/stock_demo_comparison.md \
    report/generated/m3_numbers.tex report/m3_final.tex report/m3_final.pdf \
    presentation/slides.tex presentation/slides.pdf presentation/demo_video_link.txt ; do
    check_file "$f"
  done

  # the consent form must carry a real contact before anyone is recruited
  if grep -q "\[Organizer Name" docs/consent_form.md; then
    echo "  [FAIL] docs/consent_form.md still has the organizer-contact placeholder"; fail=1
  else
    echo "  [ok]   docs/consent_form.md has a real organizer contact"
  fi

  # the backup demo link is a human step; warn, do not fail the build
  if grep -q "<paste the share URL" presentation/demo_video_link.txt; then
    echo "  [WARN] presentation/demo_video_link.txt: backup demo not recorded yet"
  else
    echo "  [ok]   presentation/demo_video_link.txt has a link"
  fi

  # M3 human study: report progress toward the 3-5 annotator target without ever faking it
  n_part=$(ls outputs/study_sessions/*.jsonl 2>/dev/null | grep -v practice |
           xargs -r -n1 basename | cut -d_ -f1 | sort -u | wc -l | tr -d ' ')
  if [ "${n_part:-0}" -ge 3 ]; then
    echo "  [ok]   M3 study: $n_part participants"
  else
    echo "  [WARN] M3 study: ${n_part:-0} of 3-5 participants - study incomplete"
  fi
  if [ -s outputs/study_sessions/sus.csv ] && [ "$(tail -n +2 outputs/study_sessions/sus.csv | wc -l)" -ge 1 ]; then
    echo "  [ok]   outputs/study_sessions/sus.csv has responses"
  else
    echo "  [WARN] outputs/study_sessions/sus.csv has no responses yet"
  fi
  for t in outputs/tables/m3_*.tex; do
    r="report/tables/$(basename "$t")"
    if cmp -s "$t" "$r"; then echo "  [ok]   $t == $r"; else echo "  [FAIL] $t differs from $r (or copy missing)"; fail=1; fi
  done
  for f in outputs/figures/m3_*.png; do
    r="report/figures/$(basename "$f")"
    if [ -s "$r" ]; then echo "  [ok]   $r"; else echo "  [WARN] no report copy: $r"; fi
  done
  if ls outputs/sessions/*demo* >/dev/null 2>&1; then
    echo "  [FAIL] scratch *demo* files in outputs/sessions/:"; ls outputs/sessions/*demo*; fail=1
  else
    echo "  [ok]   no scratch *demo* files in outputs/sessions/"
  fi
  if [ "$fail" -ne 0 ]; then echo; echo "Artifact verification FAILED."; exit 1; fi
  echo; echo "All Phase 3 artifacts verified."
}

step "Check environment"  "$PY" scripts/check_env.py --allow-missing-data
step "Environment report" "$PY" scripts/env_report.py
step "Unit tests"         "$PY" -m pytest -q

if [ "$VERIFY_ONLY" -eq 1 ]; then
  verify_artifacts
  echo; echo "Verify-only run finished successfully."
  exit 0
fi

step "M3 automated benchmark (test)" "$PY" -m annotool.eval.run_auto_eval --split test --out outputs/auto_eval_m3/test
step "M3 tables"                     "$PY" -m annotool.eval.make_m3_tables --split test --input outputs/auto_eval_m3/test --prefix m3
step "M3 benchmark figures"          "$PY" -m annotool.eval.plot_m3_benchmark --split test --input outputs/auto_eval_m3/test

step "Ablations A1, A2, A3-tiny, A4" "$PY" -m annotool.eval.ablations --ablation tiny_all --split test
if [ -f checkpoints/sam2.1_hiera_small.pt ]; then
  step "Ablation A3 (Hiera-Small)"   "$PY" -m annotool.eval.ablations --ablation a3 --model sam2.1_hiera_small --split test
else
  echo; echo "==> Ablation A3 (Hiera-Small) skipped: checkpoints/sam2.1_hiera_small.pt missing (python scripts/download_checkpoint.py --name sam2.1_hiera_small)"
fi
step "Ablation tables"               "$PY" -m annotool.eval.ablations --ablation tables
step "Ablation figures"              "$PY" -m annotool.eval.plot_ablations

step "Study task sets"               "$PY" -m annotool.data.make_study_tasks
if ls outputs/study_sessions/*.jsonl >/dev/null 2>&1; then
  step "User-study statistics"       "$PY" -m annotool.eval.user_study_stats
else
  echo; echo "==> User-study statistics skipped: no real M3 session logs (*.jsonl) in outputs/study_sessions/ yet."
fi

verify_artifacts
echo; echo "Phase 3 pipeline finished."
