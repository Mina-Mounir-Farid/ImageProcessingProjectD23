"""Automated (no-human) evaluation on a subset split: GrabCut vs SAM 2 box vs SAM 2 simulated clicks.

Per image: one SAM 2 embedding (timed), then per selected instance
  grabcut     GT box (+pad) -> GrabCut mask                             (k = 0)
  sam_box     GT box -> SAM 2 single mask                               (k = 0)
  sam_clicks  simulated clicks k = 1..max_clicks (protocol in simulate_clicks.py)
Results are appended image by image, so the run can be interrupted and resumed.

Usage:  python -m annotool.eval.run_auto_eval --split test
        python -m annotool.eval.run_auto_eval --split test --limit-images 100      # MVP minimum
        python -m annotool.eval.run_auto_eval --split dev --methods grabcut sam_box --max-clicks 5
Writes outputs/auto_eval/<split>/{per_instance.csv, embed_times.csv, done_images.txt, run_meta.json}
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from annotool.baselines.grabcut import grabcut_from_box
from annotool.config import load_config, path_of, set_seed
from annotool.data.coco_io import CocoSubset, bbox_xyxy
from annotool.eval.metrics import boundary_iou, iou, size_bucket
from annotool.eval.simulate_clicks import run_clicks

ALL_METHODS = ("grabcut", "sam_box", "sam_clicks")
META_KEYS = ("split", "methods", "max_clicks", "feed_logits", "model", "grabcut", "seed")


def _append_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def evaluate_image(subset, session, image_id, methods, max_clicks, feed_logits, gc_cfg, seed,
                   dilation_ratio=0.02):
    img = subset.load_image(image_id)
    embed_s = session.set_image(img) if session is not None else None
    rows = []
    for ann_id in subset.ann_ids(image_id):
        ann = subset.ann(ann_id)
        gt = subset.gt_mask(ann_id)
        box = bbox_xyxy(ann)
        base = {"image_id": image_id, "ann_id": ann_id, "category": subset.category_name(ann["category_id"]),
                "area": float(ann["area"]), "size_bucket": size_bucket(ann["area"])}
        if "grabcut" in methods:
            mask, sec, ok = grabcut_from_box(img, box, iters=gc_cfg["iterations"], pad=gc_cfg["rect_pad_px"], seed=seed)
            rows.append({**base, "method": "grabcut", "k": 0, "iou": iou(mask, gt),
                         "boundary_iou": boundary_iou(mask, gt, dilation_ratio), "latency_s": sec, "ok": ok})
        if "sam_box" in methods:
            p = session.predict(box=box, multimask=False)
            rows.append({**base, "method": "sam_box", "k": 0, "iou": iou(p.masks[0], gt),
                         "boundary_iou": boundary_iou(p.masks[0], gt, dilation_ratio),
                         "latency_s": p.seconds, "ok": True})
        if "sam_clicks" in methods:
            run = run_clicks(session, gt, max_clicks=max_clicks, feed_logits=feed_logits,
                             keep_masks_at=tuple(range(1, max_clicks + 1)))
            for k, (v, lat) in enumerate(zip(run.ious, run.latencies), start=1):
                row = {**base, "method": "sam_clicks", "k": k, "iou": v,
                       "boundary_iou": boundary_iou(run.masks_at[k], gt, dilation_ratio),
                       "latency_s": lat, "ok": True}
                if k <= len(run.points):
                    row.update({"click_x": run.points[k - 1][0], "click_y": run.points[k - 1][1],
                                "click_label": run.labels[k - 1]})
                rows.append(row)
    return rows, embed_s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--methods", nargs="+", default=None, choices=ALL_METHODS)
    ap.add_argument("--max-clicks", type=int, default=None)
    ap.add_argument("--limit-images", type=int, default=None, help="evaluate only the first N images of the split")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-feed-logits", action="store_true", help="ablation: do not pass previous logits")
    ap.add_argument("--out", default=None, help="output folder (default outputs/auto_eval/<split>)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)
    dilation_ratio = float(cfg["eval"].get("boundary_dilation_ratio", 0.02))
    methods = args.methods or list(cfg["eval"]["methods"])
    max_clicks = args.max_clicks or int(cfg["eval"]["max_clicks"])
    model = args.model or cfg["model"]["name"]
    meta = {"split": args.split, "methods": sorted(methods), "max_clicks": max_clicks,
            "feed_logits": not args.no_feed_logits, "model": model, "grabcut": cfg["grabcut"], "seed": seed}

    out = Path(args.out) if args.out else path_of(cfg, "auto_eval") / args.split
    out.mkdir(parents=True, exist_ok=True)
    meta_path, done_path = out / "run_meta.json", out / "done_images.txt"
    per_inst, embed_csv = out / "per_instance.csv", out / "embed_times.csv"

    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), meta[k]) for k in META_KEYS if old.get(k) != meta[k]}
        if diff:
            sys.exit(f"{out} holds a run with different settings {diff}. Use --out <new folder>.")
    done = {int(x) for x in done_path.read_text().split()} if done_path.exists() else set()

    subset = CocoSubset(cfg)
    image_ids = subset.image_ids(args.split)
    if args.limit_images:
        image_ids = image_ids[:args.limit_images]
    todo = [i for i in image_ids if i not in done]
    print(f"{len(image_ids)} images in scope, {len(done & set(image_ids))} done, {len(todo)} to go; methods={methods}")

    session = None
    if any(m.startswith("sam") for m in methods) and todo:
        import torch

        from annotool.sam.predictor import SamSession

        session = SamSession(cfg, model)
        print(f"SAM 2 {model} loaded in {session.load_seconds:.1f}s ({torch.get_num_threads()} threads)")
        session.set_image(subset.load_image(todo[0]))  # warm-up, untimed

    meta.update({"machine": {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                             "logical_cpus": os.cpu_count()},
                 "updated": datetime.now().isoformat(timespec="seconds")})
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for image_id in tqdm(todo, desc=f"auto-eval {args.split}"):
        rows, embed_s = evaluate_image(subset, session, image_id, methods, max_clicks,
                                       meta["feed_logits"], cfg["grabcut"], seed, dilation_ratio)
        _append_csv(per_inst, rows)
        if embed_s is not None:
            _append_csv(embed_csv, [{"image_id": image_id, "embed_s": embed_s}])
        with open(done_path, "a", encoding="utf-8") as f:
            f.write(f"{image_id}\n")

    if per_inst.exists():
        df = pd.read_csv(per_inst)
        df = df[df["image_id"].isin(image_ids)]
        cols = [c for c in ("iou", "boundary_iou") if c in df.columns]
        quick = df[(df["k"].isin([0, 1, 3, 5]))].groupby(["method", "k"])[cols].agg(["count", "mean"])
        print(quick.round(4).to_string())
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
