"""Download frozen SAM 2.1 checkpoint(s) from Meta's public bucket.

Usage:  python scripts/download_checkpoint.py                       # model.name from config (Hiera-Tiny)
        python scripts/download_checkpoint.py --name sam2.1_hiera_small
        python scripts/download_checkpoint.py --all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import annotool  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from annotool.config import load_config, path_of
from annotool.utils.download import download_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default=None, help="key in cfg['checkpoints']")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    names = list(cfg["checkpoints"]) if args.all else [args.name or cfg["model"]["name"]]
    for name in names:
        if name not in cfg["checkpoints"]:
            sys.exit(f"Unknown checkpoint '{name}'. Options: {list(cfg['checkpoints'])}")
        spec = cfg["checkpoints"][name]
        dest = path_of(cfg, "checkpoints") / spec["file"]
        print(f"{name}: {spec['url']} -> {dest}")
        download_file(spec["url"], dest)
        print(f"[ok] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
