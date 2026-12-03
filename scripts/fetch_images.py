"""Download only the images selected in data/subset/instances_subset.json (via their coco_url).

Usage:  python scripts/fetch_images.py [--config configs/default.yaml] [--workers 8]
Requires the committed subset files (or run `python -m annotool.data.make_subset` first).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import annotool  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image
from tqdm import tqdm

from annotool.config import load_config, path_of
from annotool.utils.download import download_file


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def _fetch(url: str, dest: Path) -> tuple[Path, bool]:
    for _ in range(2):
        download_file(url, dest, show_progress=False)
        if _is_valid_image(dest):
            return dest, True
        dest.unlink(missing_ok=True)
    return dest, False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.config)
    subset_file = path_of(cfg, "subset_dir") / "instances_subset.json"
    if not subset_file.exists():
        sys.exit(f"{subset_file} not found. Run `python -m annotool.data.make_subset` first.")
    with open(subset_file, "r", encoding="utf-8") as f:
        images = json.load(f)["images"]

    image_dir = path_of(cfg, "image_dir")
    image_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(im["coco_url"], image_dir / im["file_name"]) for im in images]

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_fetch, url, dest) for url, dest in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="images"):
            try:
                dest, ok = fut.result()
                if not ok:
                    failed.append(dest.name)
            except Exception as e:  # network errors after retries
                failed.append(str(e))

    present = sum(1 for _, d in jobs if d.exists())
    print(f"[ok] {present}/{len(jobs)} images in {image_dir}")
    if failed:
        print("Failed (re-run the script to resume):", *failed[:10], sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
