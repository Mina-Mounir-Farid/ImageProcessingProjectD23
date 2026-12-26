#!/usr/bin/env bash
# One-command local setup (Linux / macOS).
#
#   ./setup.sh                 # create .venv (Python 3.11), install CPU PyTorch 2.5.1 + pinned deps + SAM 2,
#                              # install annotool, download SAM 2.1 Hiera-Tiny (149 MB) and the 400 COCO subset images
#   ./setup.sh --with-small    # also download SAM 2.1 Hiera-Small (needed only for ablation A3)
#   ./setup.sh --no-coco       # skip downloading the COCO subset images
#   ./setup.sh --recreate      # delete an existing .venv first
#
# Python 3.11 is used when available (python3.11); otherwise python3 / python, and "uv" if it is installed
# and no Python 3.11 is found. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

WITH_SMALL=0; WITH_COCO=1; RECREATE=0
for arg in "$@"; do
  case "$arg" in
    --with-small) WITH_SMALL=1 ;;
    --with-coco) WITH_COCO=1 ;;
    --no-coco) WITH_COCO=0 ;;
    --recreate) RECREATE=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done

[ "$RECREATE" -eq 1 ] && rm -rf .venv

if [ ! -x .venv/bin/python ]; then
  echo "==> Creating virtual environment .venv"
  if command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv .venv
  elif command -v uv >/dev/null 2>&1; then
    uv venv --seed --python 3.11 .venv
  else
    PYBASE=""
    for c in python3 python; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)'; then PYBASE="$c"; break; fi
    done
    if [ -z "$PYBASE" ]; then
      echo "Python 3.11 not found. Install Python 3.11 (https://www.python.org/downloads/) or uv (https://docs.astral.sh/uv/) and re-run."
      exit 1
    fi
    "$PYBASE" -m venv .venv
  fi
fi
VPY=.venv/bin/python
"$VPY" -c 'import sys; print("Using", sys.executable, sys.version.split()[0])'

echo "==> Upgrading pip, setuptools and wheel"
# wheel/setuptools are required by --no-build-isolation below (SAM 2 is built from source)
"$VPY" -m pip install --upgrade pip setuptools wheel

echo "==> Installing CPU PyTorch 2.5.1 + torchvision 0.20.1"
"$VPY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

echo "==> Installing pinned dependencies (including SAM 2 at the pinned commit)"
SAM2_BUILD_CUDA=0 "$VPY" -m pip install --no-build-isolation -r requirements.txt

echo "==> Installing annotool (editable)"
"$VPY" -m pip install -e . --no-deps

echo "==> Downloading SAM 2.1 Hiera-Tiny checkpoint"
"$VPY" scripts/download_checkpoint.py
if [ "$WITH_SMALL" -eq 1 ]; then
  echo "==> Downloading SAM 2.1 Hiera-Small checkpoint"
  "$VPY" scripts/download_checkpoint.py --name sam2.1_hiera_small
fi
if [ "$WITH_COCO" -eq 1 ]; then
  echo "==> Downloading the 400 COCO val2017 subset images"
  "$VPY" scripts/fetch_images.py
fi

echo "==> Environment check"
"$VPY" scripts/check_env.py --allow-missing-data

echo
echo "Setup finished. Next:"
echo "  ./run.sh tool        # SAM 2 interactive tool (full-screen; press f for a smaller window)"
echo "  ./run.sh polygon     # manual polygon tool"
echo "  ./run.sh tests       # unit tests"
echo "  ./run.sh verify      # reproducibility checks"
