"""Phase 3 (M3) visual verification figures for the automated benchmark (Mask IoU + Boundary IoU).

  <p>_miou_biou_vs_clicks.png       SAM 2 clicks k = 1..20: mIoU and mBIoU with 95 % CI bands,
                                    dashed reference lines for SAM 2 box and GrabCut
  <p>_iou_biou_distribution.png     violin + box plots of Mask IoU (left) and Boundary IoU (right)
  <p>_by_size_and_category.png      Mask vs Boundary IoU by size bucket; easiest / hardest categories
  <p>_qualitative_examples.png      3 x 4 grid: typical / big gain over GrabCut / failure
                                    x Ground Truth / GrabCut / SAM 2 Box / SAM 2 (3 clicks)

Figures are written to outputs/figures/ and copied to report/figures/ and --samples-dir.

Usage:  python -m annotool.eval.plot_m3_benchmark [--split test] [--input outputs/auto_eval_m3/test]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from annotool.config import load_config, path_of  # noqa: E402
from annotool.eval.metrics import bootstrap_ci  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 10, "legend.fontsize": 8.5})

C_IOU, C_BIOU = "#1f5fbf", "#e07b00"
C_BOX, C_GC = "#2a9d3a", "#6c6c6c"
METHOD_COLORS = ["#9e9e9e", "#f2b134", "#5b8fd6", "#1f5fbf"]
METHOD_LABELS = ["GrabCut", "SAM 2 Box", "SAM 2\n(3 clicks)", "SAM 2\n(5 clicks)"]


def method_subsets(df: pd.DataFrame, ks=(3, 5)) -> list[tuple[str, pd.DataFrame]]:
    out = [("GrabCut", df[df["method"] == "grabcut"]), ("SAM 2 Box", df[df["method"] == "sam_box"])]
    for k in ks:
        out.append((f"SAM 2 ({k} clicks)", df[(df["method"] == "sam_clicks") & (df["k"] == k)]))
    return [(a, b) for a, b in out if not b.empty]


def _curve(clicks, col, n_boot, seed):
    rows = []
    for k, sub in clicks.groupby("k"):
        rows.append((int(k), *bootstrap_ci(sub[col].to_numpy(), sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)))
    return np.array(rows, dtype=float).T


def fig_curves(df, out, n_boot, seed, n_img, n_inst):
    clicks = df[df["method"] == "sam_clicks"]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ends = {}
    for col, color, name, marker in (("iou", C_IOU, "Mask IoU", "o"), ("boundary_iou", C_BIOU, "Boundary IoU", "s")):
        ks, m, lo, hi = _curve(clicks, col, n_boot, seed)
        ax.plot(ks, m, marker=marker, ms=4.5, lw=2, color=color, label=f"SAM 2 clicks: {name}")
        ax.fill_between(ks, lo, hi, color=color, alpha=0.18, lw=0)
        ends[col] = (ks, m)
    refs = []
    for method, mname, color in (("sam_box", "SAM 2 Box", C_BOX), ("grabcut", "GrabCut", C_GC)):
        s = df[df["method"] == method]
        if s.empty:
            continue
        for col, ls, cname in (("iou", "--", "mIoU"), ("boundary_iou", ":", "mBIoU")):
            v = float(s[col].mean())
            ax.axhline(v, ls=ls, color=color, lw=1.6)
            refs.append((v, f"{mname} {cname} = {v:.3f}", color))
    # reference labels placed in the right margin, spread apart so they never overlap
    refs.sort(key=lambda t: t[0])
    ymin = min(r[0] for r in refs) if refs else 0
    gap = 0.028
    ys = []
    for v, _, _ in refs:
        ys.append(v if not ys else max(v, ys[-1] + gap))
    kmax = float(ends["iou"][0].max())
    for (v, text, color), y in zip(refs, ys):
        ax.annotate(text, xy=(kmax, v), xytext=(kmax + 0.6, y), fontsize=8.5, color=color, va="center",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.7) if abs(y - v) > 1e-6 else None)
    ax.set_xlim(0.5, kmax + 0.5)
    ax.set_xticks(range(1, int(kmax) + 1))
    lo_all = min(ymin, float(ends["boundary_iou"][1].min())) - 0.06
    ax.set_ylim(max(0, lo_all), 1.0)
    ax.set_xlabel("number of simulated clicks k")
    ax.set_ylabel("mean score vs COCO ground truth")
    ax.set_title(f"SAM 2 (sam2.1_hiera_tiny) interactive clicks: Mask IoU vs Boundary IoU\n"
                 f"COCO test split, {n_img} images, {n_inst} instances; bands = 95% CI (cluster bootstrap over images)")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(color=C_IOU, alpha=0.18),
                Line2D([], [], color=C_BOX, ls="--"), Line2D([], [], color=C_BOX, ls=":"),
                Line2D([], [], color=C_GC, ls="--"), Line2D([], [], color=C_GC, ls=":")]
    labels += ["95% CI", "SAM 2 Box mIoU", "SAM 2 Box mBIoU", "GrabCut mIoU", "GrabCut mBIoU"]
    ax.legend(handles, labels, loc="lower right", ncol=2, framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_distribution(df, out, n_inst):
    subs = method_subsets(df)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, col, title in zip(axes, ("iou", "boundary_iou"), ("Mask IoU", "Boundary IoU")):
        data = [s[col].to_numpy() for _, s in subs]
        pos = np.arange(1, len(data) + 1)
        parts = ax.violinplot(data, positions=pos, widths=0.8, showextrema=False)
        for body, c in zip(parts["bodies"], METHOD_COLORS):
            body.set_facecolor(c)
            body.set_edgecolor("black")
            body.set_alpha(0.45)
        bp = ax.boxplot(data, positions=pos, widths=0.18, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.8), boxprops=dict(facecolor="white", lw=1))
        for i, d in enumerate(data):
            med, mean = float(np.median(d)), float(np.mean(d))
            ax.text(pos[i], 1.035, f"med {med:.3f}\nmean {mean:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(pos, METHOD_LABELS[:len(data)])
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.16)
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlabel("method")
    axes[0].set_ylabel("score vs COCO ground truth")
    fig.suptitle(f"Per-instance score distributions on the COCO test split ({n_inst} instances)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_size_category(df, out, min_cat_n=10):
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.35]})
    methods = method_subsets(df, ks=(3,))
    buckets = [b for b in ("small", "medium", "large") if (df["size_bucket"] == b).any()]
    width = 0.8 / (2 * len(methods))
    x = np.arange(len(buckets))
    for j, (label, sub) in enumerate(methods):
        for t, (col, hatch) in enumerate((("iou", None), ("boundary_iou", "///"))):
            vals, ns = [], []
            for b in buckets:
                s = sub[sub["size_bucket"] == b]
                vals.append(float(s[col].mean()) if len(s) else np.nan)
                ns.append(len(s))
            off = (j * 2 + t - (2 * len(methods) - 1) / 2) * width
            bars = axl.bar(x + off, vals, width * 0.92, color=METHOD_COLORS[j], hatch=hatch,
                           edgecolor="black", lw=0.6)
            for rect, v in zip(bars, vals):
                if np.isfinite(v):
                    axl.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center",
                             va="bottom", fontsize=7, rotation=90)
    gc = df[df["method"] == "grabcut"]
    axl.set_xticks(x, [f"{b}\n(n={int((gc['size_bucket'] == b).sum())})" for b in buckets])
    axl.set_ylim(0, 1.0)
    axl.set_ylabel("mean score vs COCO ground truth")
    axl.set_xlabel("COCO object size")
    axl.set_title("Mask IoU vs Boundary IoU by object size")
    handles = [Patch(facecolor=METHOD_COLORS[j], edgecolor="black", label=lab) for j, (lab, _) in enumerate(methods)]
    handles += [Patch(facecolor="white", edgecolor="black", label="Mask IoU"),
                Patch(facecolor="white", edgecolor="black", hatch="///", label="Boundary IoU")]
    axl.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.5,
               frameon=False)
    axl.grid(axis="y", alpha=0.3)

    c3 = df[(df["method"] == "sam_clicks") & (df["k"] == 3)]
    g = c3.groupby("category").agg(n=("iou", "size"), miou=("iou", "mean"), mbiou=("boundary_iou", "mean"))
    g = g[g["n"] >= min_cat_n].sort_values("miou")
    hard = g.head(6).sort_values("miou", ascending=False)          # hardest group, best of them first
    easy = g.tail(6).sort_values("miou", ascending=False)          # easiest group, best of them first
    sel = pd.concat([easy, hard])                                   # easiest on top, hardest at the bottom
    y = np.arange(len(sel))[::-1].astype(float)
    h = 0.38
    axr.barh(y + h / 2, sel["miou"], h, color=C_IOU, edgecolor="black", lw=0.5, label="Mask IoU")
    axr.barh(y - h / 2, sel["mbiou"], h, color=C_BIOU, edgecolor="black", lw=0.5, label="Boundary IoU")
    for yy, (_, r) in zip(y, sel.iterrows()):
        axr.text(r["miou"] + 0.006, yy + h / 2, f"{r['miou']:.3f}", va="center", fontsize=7.5)
        axr.text(r["mbiou"] + 0.006, yy - h / 2, f"{r['mbiou']:.3f}", va="center", fontsize=7.5)
    axr.set_yticks(y, [f"{c} (n={int(r['n'])})" for c, r in sel.iterrows()])
    axr.set_xlim(0, 1.08)
    axr.set_xlabel("mean score vs COCO ground truth, SAM 2 (3 clicks)")
    axr.set_title(f"6 hardest (bottom) vs 6 easiest (top) categories, categories with n ≥ {min_cat_n}")
    axr.axhline((y[5] + y[6]) / 2, color="black", lw=0.8, ls="--")
    axr.text(1.07, y[0] + 0.55, "easiest", ha="right", va="bottom", fontsize=9, style="italic")
    axr.text(1.07, y[-1] - 0.55, "hardest", ha="right", va="top", fontsize=9, style="italic")
    axr.legend(loc="lower right", fontsize=8.5)
    axr.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    info = {"hardest": hard.reset_index().to_dict(orient="records"), "easiest": easy.reset_index().to_dict(orient="records"),
            "n_categories_ge_min": int(len(g))}
    return out, info


# ------------------------------------------------------------------ qualitative
QUAL_PICKS = {"typical": 354898, "gain": 134797, "failure": 392713}


def pick_examples(df: pd.DataFrame, picks: dict[str, int] | None = None) -> dict[str, int]:
    """ann_ids for the typical / big-gain / failure rows.

    Defaults (QUAL_PICKS, chosen from the M3 test benchmark and checked visually):
      typical  car, image 50679:  SAM 2 box / 3-click IoU and BIoU all within 0.03 of their medians,
                                  GrabCut at a middling 0.465
      gain     car, image 269632: GrabCut 0.003, SAM 2 (3 clicks) 0.986
      failure  dining table, image 450202: SAM 2 (3 clicks) 0.096 and still 0.167 after 5 clicks
    Falls back to automatic rules if a default ann_id is not in the table.
    """
    picks = dict(QUAL_PICKS if picks is None else picks)
    gc = df[df["method"] == "grabcut"].set_index("ann_id")
    c3 = df[(df["method"] == "sam_clicks") & (df["k"] == 3)].set_index("ann_id")
    t = pd.DataFrame({"image_id": c3["image_id"], "area": c3["area"], "c3": c3["iou"], "c3b": c3["boundary_iou"],
                      "gc": gc["iou"]})
    t["gain"] = t["c3"] - t["gc"]
    have = set(int(a) for a in t.index)
    out, used = {}, set()
    for tag in ("typical", "gain", "failure"):
        if tag in picks and int(picks[tag]) in have:
            out[tag] = int(picks[tag])
            used.add(int(t.loc[out[tag], "image_id"]))
    free = t[~t["image_id"].isin(used)]
    if "typical" not in out:
        score = (free["c3"] - t["c3"].median()).abs() + (free["c3b"] - t["c3b"].median()).abs()
        score = score + (free["gc"] < 0.1) * 1.0 + (free["gc"] > 0.85) * 1.0
        out["typical"] = int(score.idxmin())
        used.add(int(t.loc[out["typical"], "image_id"]))
    free = t[~t["image_id"].isin(used)]
    if "gain" not in out:
        cand = free[free["c3"] >= 0.9].sort_values("gain", ascending=False)
        out["gain"] = int((cand if not cand.empty else free.sort_values("gain", ascending=False)).index[0])
        used.add(int(t.loc[out["gain"], "image_id"]))
    free = t[~t["image_id"].isin(used)]
    if "failure" not in out:
        out["failure"] = int(free["c3"].idxmin())
    return out


def _crop_box(box, shape, pad_frac=0.35, min_side=160):
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    side_w, side_h = max(bw * (1 + 2 * pad_frac), min_side), max(bh * (1 + 2 * pad_frac), min_side)
    # make the crop roughly square-ish but keep aspect moderate
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx0, cy0 = int(max(0, np.floor(cx - side_w / 2))), int(max(0, np.floor(cy - side_h / 2)))
    cx1, cy1 = int(min(w, np.ceil(cx + side_w / 2))), int(min(h, np.ceil(cy + side_h / 2)))
    return cx0, cy0, cx1, cy1


def fig_qualitative(cfg, df, out, feed_logits, model, dilation_ratio):
    import cv2

    from annotool.baselines.grabcut import grabcut_from_box
    from annotool.data.coco_io import CocoSubset, bbox_xyxy
    from annotool.eval.metrics import boundary_iou, iou
    from annotool.eval.simulate_clicks import run_clicks
    from annotool.sam.predictor import SamSession
    from annotool.viz import BLUE, GREEN, ORANGE, overlay_mask

    picks = pick_examples(df)
    subset = CocoSubset(cfg)
    session = SamSession(cfg, model)
    ann_to_img = df.drop_duplicates("ann_id").set_index("ann_id")["image_id"]
    gc_cfg, seed = cfg["grabcut"], int(cfg["seed"])
    row_titles = {"typical": "Typical case (near-median SAM 2 performance)",
                  "gain": "Big gain over GrabCut",
                  "failure": "Failure / hard case (SAM 2 still struggles after clicks)"}
    col_titles = ["Ground Truth", "GrabCut", "SAM 2 Box", "SAM 2 (3 Clicks)"]
    fig = plt.figure(figsize=(16, 13.2))
    details = []
    outer = fig.add_gridspec(3, 1, hspace=0.16, top=0.95, bottom=0.05, left=0.01, right=0.99)
    for r, tag in enumerate(["typical", "gain", "failure"]):
        inner = outer[r].subgridspec(2, 4, height_ratios=[0.30, 1.0], hspace=0.0, wspace=0.05)
        head = fig.add_subplot(inner[0, :])
        head.axis("off")
        axes = [fig.add_subplot(inner[1, c]) for c in range(4)]
        ann_id = picks[tag]
        image_id = int(ann_to_img[ann_id])
        img, gt, ann = subset.load_image(image_id), subset.gt_mask(ann_id), subset.ann(ann_id)
        box = bbox_xyxy(ann)
        session.set_image(img)
        gc, _, _ = grabcut_from_box(img, box, gc_cfg["iterations"], gc_cfg["rect_pad_px"], seed)
        sb = session.predict(box=box, multimask=False).masks[0]
        run = run_clicks(session, gt, max_clicks=3, feed_logits=feed_logits, keep_masks_at=(3,))
        c3 = run.masks_at[3]
        cx0, cy0, cx1, cy1 = _crop_box(box, img.shape)
        crop = lambda a: a[cy0:cy1, cx0:cx1]  # noqa: E731
        panels = [overlay_mask(img, gt, GREEN), overlay_mask(img, gc, (150, 150, 150)),
                  overlay_mask(img, sb, ORANGE), overlay_mask(img, c3, BLUE)]
        bimg = panels[2].copy()
        cv2.rectangle(bimg, (int(round(box[0])), int(round(box[1]))), (int(round(box[2])), int(round(box[3]))),
                      (255, 215, 0), 2)
        panels[2] = bimg
        cimg = panels[3].copy()
        for (x, y), lab in zip(run.points, run.labels):
            col = (0, 210, 0) if int(lab) == 1 else (230, 30, 30)
            cv2.circle(cimg, (int(x), int(y)), 9, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(cimg, (int(x), int(y)), 7, col, -1, cv2.LINE_AA)
            cv2.circle(cimg, (int(x), int(y)), 9, (0, 0, 0), 1, cv2.LINE_AA)
        panels[3] = cimg
        masks = [gt, gc, sb, c3]
        cat = subset.category_name(ann["category_id"])
        rec = {"row": tag, "image_id": image_id, "ann_id": int(ann_id), "category": cat,
               "size_bucket": str(ann_to_size(df, ann_id)),
               "clicks": [[int(x), int(y), int(l)] for (x, y), l in zip(run.points, run.labels)]}
        head.text(0.5, 0.97, f"{row_titles[tag]}   —   {cat} ({ann_to_size(df, ann_id)}), "
                  f"image {image_id}, ann {ann_id}", ha="center", va="top", fontsize=13,
                  fontweight="bold", transform=head.transAxes,
                  bbox=dict(facecolor="#eeeeee", edgecolor="none", pad=3))
        for c in range(4):
            ax = axes[c]
            ax.imshow(crop(panels[c]))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_title(col_titles[c], fontsize=12, fontweight="bold")
                continue
            v, b = iou(masks[c], gt), boundary_iou(masks[c], gt, dilation_ratio)
            ax.set_title(f"{col_titles[c]}\nIoU = {v:.3f}    BIoU = {b:.3f}", fontsize=11.5, fontweight="bold")
            key = ["", "grabcut", "sam_box", "sam_clicks_3"][c]
            if key == "sam_clicks_3":
                ref = df[(df["ann_id"] == ann_id) & (df["method"] == "sam_clicks") & (df["k"] == 3)]
            else:
                ref = df[(df["ann_id"] == ann_id) & (df["method"] == key)]
            rec[key] = {"iou": float(v), "boundary_iou": float(b), "csv_iou": float(ref["iou"].iloc[0]),
                        "csv_boundary_iou": float(ref["boundary_iou"].iloc[0])}
        details.append(rec)
    legend = [Patch(facecolor="#00c800", label="Ground truth mask"), Patch(facecolor="#969696", label="GrabCut mask"),
              Patch(facecolor="#ff8c00", label="SAM 2 Box mask"), Patch(facecolor="#1e90ff", label="SAM 2 clicks mask"),
              Line2D([], [], marker="o", ls="", mfc=(0, 0.82, 0), mec="black", ms=10, label="positive click"),
              Line2D([], [], marker="o", ls="", mfc=(0.9, 0.12, 0.12), mec="black", ms=10, label="negative click"),
              Patch(facecolor="none", edgecolor="#ffd700", lw=2, label="GT box prompt")]
    fig.legend(handles=legend, loc="lower center", ncol=7, fontsize=10, frameon=False)
    fig.suptitle("Qualitative examples from the COCO test split (crops around the target object)", fontsize=15,
                 y=0.985)
    fig.savefig(out)
    plt.close(fig)
    return out, details


def ann_to_size(df, ann_id):
    s = df[df["ann_id"] == ann_id]["size_bucket"]
    return s.iloc[0] if len(s) else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--input", default=None)
    ap.add_argument("--prefix", default="m3")
    ap.add_argument("--samples-dir", default="/workspace/sam2_run_samples")
    ap.add_argument("--no-qualitative", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = Path(args.input) if args.input else path_of(cfg, "outputs") / "auto_eval_m3" / args.split
    if not (src / "per_instance.csv").exists():
        sys.exit(f"{src / 'per_instance.csv'} not found.")
    df = pd.read_csv(src / "per_instance.csv")
    meta = json.loads((src / "run_meta.json").read_text(encoding="utf-8")) if (src / "run_meta.json").exists() else {}
    ev, seed, p = cfg["eval"], int(cfg["seed"]), args.prefix
    n_img, n_inst = int(df["image_id"].nunique()), int(df["ann_id"].nunique())
    out_dir = path_of(cfg, "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    made = [fig_curves(df, out_dir / f"{p}_miou_biou_vs_clicks.png", int(ev["bootstrap"]), seed, n_img, n_inst),
            fig_distribution(df, out_dir / f"{p}_iou_biou_distribution.png", n_inst)]
    f3, cat_info = fig_size_category(df, out_dir / f"{p}_by_size_and_category.png")
    made.append(f3)
    details = None
    if not args.no_qualitative:
        f4, details = fig_qualitative(cfg, df, out_dir / f"{p}_qualitative_examples.png",
                                      meta.get("feed_logits", True), meta.get("model"),
                                      float(ev.get("boundary_dilation_ratio", 0.02)))
        made.append(f4)
    dests = [path_of(cfg, "report") / "figures", Path(args.samples_dir)]
    for d in dests:
        d.mkdir(parents=True, exist_ok=True)
        for m in made:
            shutil.copy2(m, d / m.name)
    info = {"categories": cat_info, "qualitative": details}
    (src / "figure_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print("[ok] figures:", *[str(m) for m in made], sep="\n  ")


if __name__ == "__main__":
    main()
