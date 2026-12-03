"""Deterministic selection of the COCO val2017 evaluation subset.

Rules (configs/default.yaml -> subset, seed):
  1. eligible instance: iscrowd == 0 and area >= min_area (1024 px = 32^2)
  2. eligible image: has >= 1 eligible instance; pool sorted by image id
  3. rng = numpy.default_rng(seed); permute the pool, take n_images (400)
  4. first n_dev (50) drawn images -> dev, rest (350) -> test
  5. per image (in draw order) keep up to max_instances_per_image (3) eligible instances,
     sampled with the same rng

Usage:  python -m annotool.data.make_subset [--config configs/default.yaml]
Writes data/subset/{subset_ids.json, instances_subset.json, manifest.csv,
                    subset_stats.csv, category_counts.csv}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from annotool.config import load_config, path_of
from annotool.eval.metrics import size_bucket


def select_subset(
    dataset: dict[str, Any],
    *,
    n_images: int,
    n_dev: int,
    min_area: float,
    max_instances_per_image: int,
    exclude_crowd: bool,
    seed: int,
) -> tuple[dict[str, list[int]], dict[int, list[int]]]:
    """Pure selection function. Returns ({'dev': [...], 'test': [...]}, {image_id: [ann_ids]})."""
    if not 0 < n_dev < n_images:
        raise ValueError("need 0 < n_dev < n_images")

    eligible: dict[int, list[int]] = {}
    for ann in dataset["annotations"]:
        if exclude_crowd and ann.get("iscrowd", 0):
            continue
        if ann["area"] < min_area:
            continue
        eligible.setdefault(int(ann["image_id"]), []).append(int(ann["id"]))

    pool = sorted(eligible)
    if len(pool) < n_images:
        raise ValueError(f"only {len(pool)} eligible images, need {n_images}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    chosen = [pool[i] for i in order[:n_images]]

    instances: dict[int, list[int]] = {}
    for image_id in chosen:
        anns = sorted(eligible[image_id])
        if len(anns) > max_instances_per_image:
            picked = rng.choice(anns, size=max_instances_per_image, replace=False)
            anns = sorted(int(a) for a in picked)
        instances[image_id] = anns

    return {"dev": chosen[:n_dev], "test": chosen[n_dev:]}, instances


def build_subset(cfg: dict[str, Any]) -> None:
    ann_file = path_of(cfg, "coco_ann")
    if not ann_file.exists():
        sys.exit(f"{ann_file} not found. Run `python scripts/download_coco_annotations.py` first.")
    print(f"Loading {ann_file} ...")
    with open(ann_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    s = cfg["subset"]
    seed = int(cfg["seed"])
    splits, instances = select_subset(
        dataset,
        n_images=s["n_images"],
        n_dev=s["n_dev"],
        min_area=s["min_area"],
        max_instances_per_image=s["max_instances_per_image"],
        exclude_crowd=s["exclude_crowd"],
        seed=seed,
    )

    out_dir = path_of(cfg, "subset_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    img_by_id = {im["id"]: im for im in dataset["images"]}
    ann_by_id = {a["id"]: a for a in dataset["annotations"]}
    cat_name = {c["id"]: c["name"] for c in dataset["categories"]}

    # 1) subset_ids.json -- the canonical record of the selection
    ids_doc = {
        "seed": seed,
        "source": ann_file.name,
        "rules": dict(s),
        "splits": splits,
        "instances": {str(k): v for k, v in instances.items()},
    }
    ids_path = out_dir / "subset_ids.json"
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids_doc, f, indent=1)

    # 2) instances_subset.json -- a valid COCO annotation file restricted to the subset
    sel_imgs = sorted(instances)
    sel_anns = sorted(a for v in instances.values() for a in v)
    subset_doc = {
        "info": dataset.get("info", {}),
        "licenses": dataset.get("licenses", []),
        "images": [img_by_id[i] for i in sel_imgs],
        "annotations": [ann_by_id[a] for a in sel_anns],
        "categories": dataset["categories"],
    }
    with open(out_dir / "instances_subset.json", "w", encoding="utf-8") as f:
        json.dump(subset_doc, f)

    # 3) manifest.csv -- one row per selected instance
    rows = []
    for split in ("dev", "test"):
        for image_id in splits[split]:
            im = img_by_id[image_id]
            for ann_id in instances[image_id]:
                a = ann_by_id[ann_id]
                x, y, w, h = a["bbox"]
                rows.append({
                    "split": split, "image_id": image_id, "file_name": im["file_name"],
                    "width": im["width"], "height": im["height"], "ann_id": ann_id,
                    "category_id": a["category_id"], "category": cat_name[a["category_id"]],
                    "area": round(float(a["area"]), 1), "size_bucket": size_bucket(a["area"]),
                    "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                    "license_id": im.get("license"), "coco_url": im["coco_url"],
                })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)

    # 4) statistics for the report
    stats = []
    for split, g in list(manifest.groupby("split", sort=False)) + [("total", manifest)]:
        stats.append({
            "split": split,
            "n_images": g["image_id"].nunique(),
            "n_instances": len(g),
            "n_medium": int((g["size_bucket"] == "medium").sum()),
            "n_large": int((g["size_bucket"] == "large").sum()),
            "n_categories": g["category"].nunique(),
            "mean_area": round(g["area"].mean(), 1),
            "median_area": round(g["area"].median(), 1),
        })
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(out_dir / "subset_stats.csv", index=False)

    cat_counts = (manifest.pivot_table(index="category", columns="split", values="ann_id",
                                       aggfunc="count", fill_value=0)
                  .reindex(columns=["dev", "test"], fill_value=0))
    cat_counts["total"] = cat_counts.sum(axis=1)
    cat_counts.sort_values("total", ascending=False).to_csv(out_dir / "category_counts.csv")

    digest = hashlib.sha256(ids_path.read_bytes()).hexdigest()[:16]
    print(stats_df.to_string(index=False))
    print(f"[ok] wrote subset to {out_dir}  (subset_ids.json sha256[:16] = {digest})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    build_subset(load_config(args.config))


if __name__ == "__main__":
    main()
