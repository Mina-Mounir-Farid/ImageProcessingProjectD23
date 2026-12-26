"""Milestone 1 SAM 2 CPU inference demo.

For every selected instance of the first N images of a split:
  * click prompt  = deepest interior point of the GT mask (positive), multimask, best score kept
  * box prompt    = GT bounding box, single mask
and record IoU vs ground truth plus embedding / decoder timings.

Usage:  python -m annotool.sam.demo_inference [--split dev] [--n-images 20] [--no-overlays] [--out DIR]
Writes <out>/{demo_results.csv, demo_summary.json, overlays/*.png}, default out = outputs/m1_demo.

Phase 3 uses the same entry point with `--split test --n-images 350 --no-overlays --out
outputs/stock_demo` to measure stock SAM 2 inference settings (no previous-logit feedback, no
prefetch) on the full test split; see docs/stock_demo_comparison.md.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from importlib import metadata
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from annotool.config import ROOT, load_config, path_of, set_seed
from annotool.data.coco_io import CocoSubset, bbox_xyxy
from annotool.eval.metrics import first_click_point, iou, size_bucket
from annotool.sam.predictor import SamSession
from annotool.viz import (BLUE, GREEN, ORANGE, add_caption, draw_box, draw_points, fit_width,
                          hstack_panels, overlay_mask, save_rgb)


def _sam2_version() -> str:
    for dist in ("SAM-2", "SAM_2", "sam2"):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return "unknown"


def make_panel(img, gt, click_xy, click_mask, iou_click, box, box_mask, iou_box, max_w):
    p_img = add_caption(fit_width(img, max_w), "image")
    p_gt = add_caption(fit_width(overlay_mask(img, gt, GREEN), max_w), "COCO ground truth")
    vis_c = overlay_mask(img, click_mask, BLUE)
    draw_points(vis_c, [click_xy], [1])
    p_click = add_caption(fit_width(vis_c, max_w), f"SAM 2, 1 click  IoU={iou_click:.3f}")
    vis_b = overlay_mask(img, box_mask, ORANGE)
    draw_box(vis_b, box)
    p_box = add_caption(fit_width(vis_b, max_w), f"SAM 2, box  IoU={iou_box:.3f}")
    return hstack_panels([p_img, p_gt, p_click, p_box])


def run(cfg: dict, split: str, n_images: int, model_name: str | None, overlays: bool,
        out: str | None = None) -> pd.DataFrame:
    set_seed(int(cfg["seed"]))
    out_dir = Path(out) if out else path_of(cfg, "outputs") / "m1_demo"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    max_w = int(cfg.get("demo", {}).get("panel_max_width", 480))

    subset = CocoSubset(cfg)
    image_ids = subset.image_ids(split)[:n_images]

    print("Loading SAM 2 ...")
    session = SamSession(cfg, model_name)
    print(f"  {session.name} loaded in {session.load_seconds:.1f}s on {session.device} "
          f"({torch.get_num_threads()} threads)")

    # warm-up: the first forward pass includes one-off allocation costs; not timed
    session.set_image(subset.load_image(image_ids[0]))

    rows = []
    for image_id in tqdm(image_ids, desc=f"{split} images"):
        img = subset.load_image(image_id)
        embed_s = session.set_image(img)
        for ann_id in subset.ann_ids(image_id):
            ann = subset.ann(ann_id)
            gt = subset.gt_mask(ann_id)

            click = first_click_point(gt)
            pc = session.predict(points=[click], labels=[1], multimask=True)
            k = pc.best
            click_mask = pc.masks[k]

            box = bbox_xyxy(ann)
            pb = session.predict(box=box, multimask=False)
            box_mask = pb.masks[0]

            iou_c, iou_b = iou(click_mask, gt), iou(box_mask, gt)
            rows.append({
                "split": split, "image_id": image_id, "ann_id": ann_id,
                "category": subset.category_name(ann["category_id"]),
                "area": float(ann["area"]), "size_bucket": size_bucket(ann["area"]),
                "height": img.shape[0], "width": img.shape[1],
                "embed_s": embed_s, "click_s": pc.seconds, "box_s": pb.seconds,
                "click_x": click[0], "click_y": click[1],
                "click_score": float(pc.scores[k]), "box_score": float(pb.scores[0]),
                "iou_click": iou_c, "iou_box": iou_b,
            })
            if overlays:
                panel = make_panel(img, gt, click, click_mask, iou_c, box, box_mask, iou_b, max_w)
                save_rgb(out_dir / "overlays" / f"{image_id}_{ann_id}.png", panel)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "demo_results.csv", index=False)

    per_image = df.drop_duplicates("image_id")
    summary = {
        "model": session.name,
        "split": split,
        "n_images": int(df["image_id"].nunique()),
        "n_instances": int(len(df)),
        "model_load_s": round(session.load_seconds, 2),
        "embed_s_mean": round(per_image["embed_s"].mean(), 3),
        "embed_s_median": round(per_image["embed_s"].median(), 3),
        "decoder_ms_mean_click": round(1000 * df["click_s"].mean(), 1),
        "decoder_ms_mean_box": round(1000 * df["box_s"].mean(), 1),
        "miou_click": round(df["iou_click"].mean(), 4),
        "miou_box": round(df["iou_box"].mean(), 4),
        "miou_click_by_size": df.groupby("size_bucket")["iou_click"].mean().round(4).to_dict(),
        "miou_box_by_size": df.groupby("size_bucket")["iou_box"].mean().round(4).to_dict(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "sam2": _sam2_version(),
        },
    }
    with open(out_dir / "demo_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "machine"}, indent=2))
    print(f"[ok] results in {out_dir}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default=None, choices=["dev", "test"])
    ap.add_argument("--n-images", type=int, default=None)
    ap.add_argument("--model", default=None, help="key in cfg['checkpoints']")
    ap.add_argument("--no-overlays", action="store_true")
    ap.add_argument("--out", default=None, help="output folder (default outputs/m1_demo)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    demo = cfg.get("demo", {})
    run(cfg,
        split=args.split or demo.get("split", "dev"),
        n_images=args.n_images or int(demo.get("n_images", 20)),
        model_name=args.model,
        overlays=not args.no_overlays,
        out=args.out)


if __name__ == "__main__":
    main()
