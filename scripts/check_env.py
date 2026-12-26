"""Check that the environment, data and checkpoint needed for Phase 1 are in place.

Usage:  python scripts/check_env.py [--allow-missing-data]
Exit code 1 if a required Python package is missing; data/checkpoint gaps are reported as warnings
(so the check also passes on a clean git checkout / CI runner without COCO images or checkpoints).
--allow-missing-data is accepted for explicitness (missing data is always only a warning).
"""
from __future__ import annotations

import importlib
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

try:
    import annotool  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REQUIRED = ["torch", "torchvision", "sam2", "hydra", "numpy", "scipy", "pandas", "cv2",
            "pycocotools", "PIL", "matplotlib", "yaml", "requests", "tqdm"]


DIST_NAMES = {"sam2": ("SAM-2", "SAM_2", "sam2"), "pycocotools": ("pycocotools",), "hydra": ("hydra-core",)}


def _version(name: str, mod) -> str:
    v = getattr(mod, "__version__", None)
    if v:
        return str(v)
    for dist in DIST_NAMES.get(name, ()):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return "?"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-missing-data", action="store_true",
                    help="accepted for CI compatibility; missing data/checkpoints are warnings either way")
    ap.parse_args()
    print(f"Python   {sys.version.split()[0]}  ({platform.platform()})")
    print(f"CPU      {os.cpu_count()} logical cores, {platform.processor() or platform.machine()}")
    missing = []
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
            print(f"  [ok]   {name:12s} {_version(name, mod)}")
        except Exception as e:  # ImportError or DLL errors
            missing.append(name)
            print(f"  [FAIL] {name:12s} {type(e).__name__}: {e}")

    if "cv2" not in missing:
        import cv2

        gui = [ln.strip() for ln in cv2.getBuildInformation().splitlines() if ln.strip().startswith("GUI:")]
        print(f"  OpenCV {gui[0] if gui else 'GUI: unknown'}")
        if gui and "NONE" in gui[0].upper():
            print("  [WARN] OpenCV has no GUI backend (headless build?). "
                  "Run: python -m pip uninstall -y opencv-python-headless && "
                  "python -m pip install --force-reinstall opencv-python==4.10.0.84")
    if "torch" not in missing:
        import torch

        print(f"  torch threads={torch.get_num_threads()}  cuda={torch.cuda.is_available()}")

    if "yaml" in missing or "numpy" in missing:
        sys.exit(f"\nMissing packages: {missing} -> see README section 2.")

    from annotool.config import load_config, path_of

    cfg = load_config()
    if "sam2" not in missing:
        from importlib.resources import files

        spec = cfg["checkpoints"][cfg["model"]["name"]]
        ok = (files("sam2") / spec["config"]).is_file()
        print(f"  sam2 model config {spec['config']}: {'found' if ok else 'NOT FOUND'}")

    checks = {
        "COCO annotations": path_of(cfg, "coco_ann"),
        "subset files": path_of(cfg, "subset_dir") / "instances_subset.json",
        "image folder": path_of(cfg, "image_dir"),
        "checkpoint": path_of(cfg, "checkpoints") / cfg["checkpoints"][cfg["model"]["name"]]["file"],
        "timing task file": path_of(cfg, "subset_dir") / "timing_tasks.json",
    }
    print("Data / model:")
    for label, p in checks.items():
        if p.is_dir():
            n = len(list(p.glob("*.jpg")))
            print(f"  [{'ok' if n else 'WARN'}] {label}: {p} ({n} jpg)")
        else:
            print(f"  [{'ok' if p.exists() else 'WARN'}] {label}: {p}")

    if missing:
        print(f"\nMissing packages: {missing} -> see README section 2.")
        sys.exit(1)
    print("\nEnvironment OK.")


if __name__ == "__main__":
    main()
