"""Download the COCO 2017 annotation archive and extract only instances_val2017.json.

Usage:  python scripts/download_coco_annotations.py [--config configs/default.yaml] [--keep-zip]
Source: http://images.cocodataset.org/annotations/annotations_trainval2017.zip  (~241 MB)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

try:
    import annotool  # noqa: F401
except ImportError:  # allow running without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from annotool.config import load_config, path_of
from annotool.utils.download import download_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--keep-zip", action="store_true", help="keep the 241 MB zip after extraction")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = path_of(cfg, "coco_ann")
    if out.exists():
        print(f"[skip] {out} already exists")
        return

    zip_path = out.parent.parent / "annotations_trainval2017.zip"  # data/coco/
    print(f"Downloading {cfg['coco']['annotations_url']} -> {zip_path}")
    download_file(cfg["coco"]["annotations_url"], zip_path)

    member = cfg["coco"]["annotations_member"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    try:
        with zipfile.ZipFile(zip_path) as zf, zf.open(member) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile:
        zip_path.unlink(missing_ok=True)
        sys.exit("Corrupt zip removed; please re-run the script.")
    tmp.replace(out)
    print(f"[ok] extracted {member} -> {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if not args.keep_zip:
        zip_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
