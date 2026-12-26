#!/usr/bin/env bash
# Run the project inside the .venv created by ./setup.sh (Linux / macOS).
#
#   ./run.sh menu                      graphical launcher: guided study sessions + free annotation
#   ./run.sh tool                      same as `menu` (add arguments to open the annotator directly)
#   ./run.sh sam                       SAM 2 interactive tool directly
#   ./run.sh polygon                   manual polygon tool on the dev split
#   ./run.sh tool --split test ...     any extra arguments are passed to annotool.tool.annotate
#   ./run.sh tests                     full pytest suite
#   ./run.sh verify                    scripts/run_all.sh --verify-only (env check, env report, tests, artifact checks)
#   ./run.sh study <P#> <sam|polygon> <practice|S3|S4>    one user-study session (data/subset/study_tasks.json)
#   ./run.sh bench                     M3 automated benchmark (test split) + tables + figures
#   ./run.sh ablations                 ablations A1-A4 + tables + figures
#   ./run.sh pipeline                  full Phase 3 pipeline (scripts/run_all.sh)
#   ./run.sh python <args...>          run python inside the environment
set -euo pipefail
cd "$(dirname "$0")"

# The project needs Python 3.11 specifically (the pinned torch 2.5.1 / sam2 build). Without the
# venv, falling back to whatever python3 is on PATH produces a confusing "No module named 'torch'"
# several steps later, so say what is actually wrong instead.
if [ -x .venv/bin/python ]; then PY=.venv/bin/python
elif [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -n "${VIRTUAL_ENV:-}" ]; then PY=python
else
  echo "No .venv found in $PWD."
  echo "Run ./setup.sh first: it creates .venv with Python 3.11 and installs the pinned"
  echo "dependencies, the SAM 2.1 Hiera-Tiny checkpoint and the COCO subset."
  if command -v python3 >/dev/null 2>&1; then
    v=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "?")
    if [ "$v" != "3.11" ]; then
      echo
      echo "Note: the python3 on your PATH is $v, not 3.11. setup.sh looks for python3.11 or uv,"
      echo "so installing 3.11 alongside does not disturb this one."
    fi
  else
    echo
    echo "No python3 on PATH at all. Install Python 3.11 (https://www.python.org/downloads/)."
  fi
  exit 1
fi
if [ -n "${PYTHONPATH:-}" ]; then export PYTHONPATH="$PWD/src:$PYTHONPATH"; else export PYTHONPATH="$PWD/src"; fi

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; }

ensure_ckpt() {
  if [ ! -f checkpoints/sam2.1_hiera_tiny.pt ]; then
    echo "==> SAM 2.1 Hiera-Tiny checkpoint missing; downloading it now"
    "$PY" scripts/download_checkpoint.py
  fi
}
ensure_images() {
  if [ ! -d data/coco/val2017_subset ] || [ -z "$(ls -A data/coco/val2017_subset 2>/dev/null)" ]; then
    echo "==> COCO subset images missing; downloading them now"
    "$PY" scripts/fetch_images.py
  fi
}

CMD="${1:-help}"; shift || true
case "$CMD" in
  menu|gui|launcher)
    ensure_ckpt; ensure_images
    exec "$PY" -m annotool.tool.launcher "$@" ;;
  tool)
    ensure_images
    # No arguments -> the graphical launcher. Arguments mean the caller wants the annotator itself.
    if [ "$#" -eq 0 ]; then
      ensure_ckpt
      exec "$PY" -m annotool.tool.launcher
    fi
    exec "$PY" -m annotool.tool.annotate "$@" ;;
  sam)
    ensure_ckpt; ensure_images
    if [ "$#" -eq 0 ]; then set -- --mode sam --split dev --annotator user; fi
    exec "$PY" -m annotool.tool.annotate "$@" ;;
  polygon)
    ensure_images
    if [ "$#" -eq 0 ]; then set -- --mode polygon --split dev --annotator user; fi
    exec "$PY" -m annotool.tool.annotate "$@" ;;
  tests|test)
    exec "$PY" -m pytest "$@" ;;
  verify)
    exec bash scripts/run_all.sh --verify-only ;;
  study)
    if [ "$#" -lt 3 ]; then echo "Usage: ./run.sh study <P1..P5> <sam|polygon> <practice|S3|S4>"; exit 2; fi
    P="$1"; MODE="$2"; SET="$3"; shift 3
    [ "$MODE" = "sam" ] && ensure_ckpt
    ensure_images
    mkdir -p outputs/study_sessions
    exec "$PY" -m annotool.tool.annotate --tasks data/subset/study_tasks.json --annotator "$P" --set "$SET" --mode "$MODE" --out outputs/study_sessions "$@" ;;
  bench)
    ensure_ckpt; ensure_images
    "$PY" -m annotool.eval.run_auto_eval --split test --out outputs/auto_eval_m3/test "$@"
    "$PY" -m annotool.eval.make_m3_tables --split test --input outputs/auto_eval_m3/test --prefix m3
    exec "$PY" -m annotool.eval.plot_m3_benchmark --split test --input outputs/auto_eval_m3/test ;;
  ablations)
    ensure_ckpt; ensure_images
    "$PY" -m annotool.eval.ablations --ablation tiny_all --split test
    if [ -f checkpoints/sam2.1_hiera_small.pt ]; then
      "$PY" -m annotool.eval.ablations --ablation a3 --model sam2.1_hiera_small --split test
    else
      echo "==> A3 Hiera-Small skipped (run ./setup.sh --with-small)"
    fi
    "$PY" -m annotool.eval.ablations --ablation tables
    exec "$PY" -m annotool.eval.plot_ablations ;;
  pipeline)
    exec bash scripts/run_all.sh "$@" ;;
  python)
    exec "$PY" "$@" ;;
  help|-h|--help)
    usage ;;
  *)
    echo "Unknown command: $CMD"; usage; exit 2 ;;
esac
