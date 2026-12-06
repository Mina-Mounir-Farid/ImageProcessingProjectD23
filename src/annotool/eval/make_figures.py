"""Figures for the M2 report (matplotlib, non-interactive).

  <p>_miou_vs_clicks.png     SAM 2 mIoU after k simulated clicks (95 % CI band) + GrabCut / SAM-box lines
  <p>_iou_distribution.png   IoU distribution per method (box plots)
  <p>_timing_boxplot.png     per-object annotation time, manual vs tool (if timing tables exist)
  <p>_qual_{gain,typical,failure}.png  image | GT | GrabCut | SAM 2 box | SAM 2 3 clicks (needs SAM 2)

Usage:  python -m annotool.eval.make_figures [--split test] [--prefix m2] [--no-qualitative]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from annotool.config import load_config, path_of  # noqa: E402
from annotool.eval.metrics import bootstrap_ci  # noqa: E402
from annotool.eval.report_utils import copy_to_report  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9})


def fig_miou_vs_clicks(df, out, n_boot, seed):
    clicks = df[df["method"] == "sam_clicks"]
    if clicks.empty:
        return None
    rows = []
    for k, sub in clicks.groupby("k"):
        rows.append((k, *bootstrap_ci(sub["iou"].to_numpy(), sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)))
    ks, means, los, his = (list(c) for c in zip(*rows))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(ks, means, "o-", ms=3, color="tab:blue", label="SAM 2, simulated clicks")
    ax.fill_between(ks, los, his, color="tab:blue", alpha=0.2, label="95% CI")
    for method, label, color in (("sam_box", "SAM 2, box", "tab:orange"), ("grabcut", "GrabCut, box", "tab:gray")):
        s = df[df["method"] == method]
        if not s.empty:
            ax.axhline(s["iou"].mean(), ls="--", color=color, label=f"{label} ({s['iou'].mean():.3f})")
    ax.set_xlabel("number of clicks k")
    ax.set_ylabel("mIoU vs COCO GT")
    ax.set_xticks([k for k in ks if k == 1 or k % 2 == 0 or len(ks) <= 10])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_iou_distribution(df, out, report_k):
    data, labels = [], []
    series = [(df[df["method"] == m]["iou"], lab) for m, lab in (("grabcut", "GrabCut\nbox"), ("sam_box", "SAM 2\nbox"))]
    series += [(df[(df["method"] == "sam_clicks") & (df["k"] == k)]["iou"], f"SAM 2\n{k} click{'s' if k > 1 else ''}")
               for k in report_k]
    for s, label in series:
        if not s.empty:
            data.append(s.to_numpy())
            labels.append(label)
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.boxplot(data, showmeans=True, flierprops={"markersize": 2})
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylabel("IoU vs COCO GT")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_timing(obj_csv, out, coco_ref):
    if not obj_csv.exists():
        return None
    obj = pd.read_csv(obj_csv)
    obj = obj[~obj["skipped"].astype(bool)]
    groups = [(m, lab) for m, lab in (("polygon", "Manual polygon"), ("sam", "SAM 2 tool")) if (obj["mode"] == m).any()]
    if not groups:
        return None
    fig, ax = plt.subplots(figsize=(4, 3.2))
    data = [obj.loc[obj["mode"] == m, "t_interact_s"].to_numpy() for m, _ in groups]
    ax.boxplot(data, showmeans=True)
    for i, d in enumerate(data, start=1):
        ax.scatter(np.random.default_rng(0).normal(i, 0.04, len(d)), d, s=6, alpha=0.5, color="k")
    ax.axhline(coco_ref, ls="--", color="tab:red", label=f"COCO reference ~{coco_ref:.0f} s")
    ax.set_xticks(range(1, len(groups) + 1), [lab for _, lab in groups])
    ax.set_ylabel("time per object (s)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out)
    plt.close(fig)
    return out


def pick_qualitative(df: pd.DataFrame) -> dict[str, int]:
    """ann_ids: largest SAM-3-click gain over GrabCut, a typical SAM-box case, worst SAM-3-click case."""
    piv = {}
    gc = df[df["method"] == "grabcut"].set_index("ann_id")["iou"]
    sb = df[df["method"] == "sam_box"].set_index("ann_id")["iou"]
    c3 = df[(df["method"] == "sam_clicks") & (df["k"] == 3)].set_index("ann_id")["iou"]
    if not c3.empty and not gc.empty:
        piv["gain"] = int((c3 - gc).dropna().idxmax())
    if not sb.empty:
        piv["typical"] = int((sb - sb.median()).abs().idxmin())
    if not c3.empty:
        piv["failure"] = int(c3.idxmin())
    return piv


def fig_qualitative(cfg, df, out_dir, prefix, feed_logits, model):
    from annotool.baselines.grabcut import grabcut_from_box
    from annotool.data.coco_io import CocoSubset, bbox_xyxy
    from annotool.eval.metrics import iou
    from annotool.eval.simulate_clicks import run_clicks
    from annotool.sam.predictor import SamSession
    from annotool.viz import (BLUE, GREEN, ORANGE, add_caption, draw_box, draw_points, fit_width,
                              hstack_panels, overlay_mask, save_rgb)

    picks = pick_qualitative(df)
    if not picks:
        return []
    subset = CocoSubset(cfg)
    session = SamSession(cfg, model)
    ann_to_img = df.drop_duplicates("ann_id").set_index("ann_id")["image_id"]
    gc_cfg, seed, w = cfg["grabcut"], int(cfg["seed"]), 360
    outs = []
    for tag, ann_id in picks.items():
        image_id = int(ann_to_img[ann_id])
        img, gt, ann = subset.load_image(image_id), subset.gt_mask(ann_id), subset.ann(ann_id)
        box = bbox_xyxy(ann)
        session.set_image(img)
        gc, _, _ = grabcut_from_box(img, box, gc_cfg["iterations"], gc_cfg["rect_pad_px"], seed)
        sb = session.predict(box=box, multimask=False).masks[0]
        run = run_clicks(session, gt, max_clicks=3, feed_logits=feed_logits, keep_masks_at=(3,))
        c3 = run.masks_at[3]
        v_gc = draw_box(overlay_mask(img, gc, (128, 128, 128)), box)
        v_sb = draw_box(overlay_mask(img, sb, ORANGE), box)
        v_c3 = draw_points(overlay_mask(img, c3, BLUE), run.points, run.labels)
        panels = [
            add_caption(fit_width(img, w), f"{subset.category_name(ann['category_id'])} (img {image_id})"),
            add_caption(fit_width(overlay_mask(img, gt, GREEN), w), "COCO GT"),
            add_caption(fit_width(v_gc, w), f"GrabCut IoU={iou(gc, gt):.3f}"),
            add_caption(fit_width(v_sb, w), f"SAM 2 box IoU={iou(sb, gt):.3f}"),
            add_caption(fit_width(v_c3, w), f"SAM 2 3 clicks IoU={iou(c3, gt):.3f}"),
        ]
        out = out_dir / f"{prefix}_qual_{tag}.png"
        save_rgb(out, hstack_panels(panels))
        outs.append(out)
    return outs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--input", default=None)
    ap.add_argument("--prefix", default="m2")
    ap.add_argument("--no-qualitative", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = Path(args.input) if args.input else path_of(cfg, "auto_eval") / args.split
    if not (src / "per_instance.csv").exists():
        sys.exit(f"{src / 'per_instance.csv'} not found. Run `python -m annotool.eval.run_auto_eval` first.")
    df = pd.read_csv(src / "per_instance.csv")
    meta = json.loads((src / "run_meta.json").read_text(encoding="utf-8")) if (src / "run_meta.json").exists() else {}

    out_dir = path_of(cfg, "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    p, ev, seed = args.prefix, cfg["eval"], int(cfg["seed"])
    made = [
        fig_miou_vs_clicks(df, out_dir / f"{p}_miou_vs_clicks.png", int(ev["bootstrap"]), seed),
        fig_iou_distribution(df, out_dir / f"{p}_iou_distribution.png", list(ev["report_k"])),
        fig_timing(path_of(cfg, "tables") / f"{p}_timing_objects.csv", out_dir / f"{p}_timing_boxplot.png",
                   float(cfg["timing"]["coco_reference_s"])),
    ]
    if not args.no_qualitative:
        made += fig_qualitative(cfg, df, out_dir, p, meta.get("feed_logits", True), meta.get("model"))
    made = [m for m in made if m is not None]
    copy_to_report(made, path_of(cfg, "report"), "figures")
    print("[ok] figures:", *[str(m) for m in made], sep="\n  ")


if __name__ == "__main__":
    main()
