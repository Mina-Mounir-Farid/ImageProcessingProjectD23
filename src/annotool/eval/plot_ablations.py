"""Generate the 4 Phase 3 Ablation verification figures (m3_ablation_a1..a4.png).

Reads outputs/ablations/*.csv (+ a3_*_meta.json) and writes high-DPI figures to outputs/figures/
(and copies them to report/figures/ and optional --copy-dir).

Usage:
  python -m annotool.eval.plot_ablations [--copy-dir /workspace/sam2_run_samples]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from annotool.config import load_config, path_of
from annotool.data.coco_io import CocoSubset, bbox_xyxy
from annotool.eval.ablations import (
    A1_VARIANTS,
    A2_VARIANTS,
    A3_VARIANTS,
    A4_VARIANTS,
    _run_box_plus_clicks,
)
from annotool.eval.metrics import bootstrap_ci, boundary_iou, first_click_point, iou
from annotool.eval.report_utils import copy_to_report
from annotool.sam.predictor import SamSession

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_IOU = "#2563EB"    # Royal blue
C_BIOU = "#EA580C"   # Warm orange
C_TINY = "#2563EB"
C_SMALL = "#059669"  # Emerald
C_POS = "#16A34A"
C_NEG = "#DC2626"


def _ci_stats(df: pd.DataFrame, col: str, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    m, lo, hi = bootstrap_ci(df[col].to_numpy(), groups=df["image_id"].to_numpy(), n_boot=n_boot, seed=seed)
    return m, m - lo, hi - m


def _overlay_mask(img_rgb: np.ndarray, mask: np.ndarray, color=(37, 99, 235), alpha=0.45) -> np.ndarray:
    out = img_rgb.copy().astype(np.float32)
    m = np.asarray(mask, dtype=bool)
    c = np.array(color, dtype=np.float32)
    out[m] = out[m] * (1.0 - alpha) + c * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def _crop_around_box(img: np.ndarray, box: np.ndarray, pad_frac: float = 0.25) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    px, py = int(bw * pad_frac) + 12, int(bh * pad_frac) + 12
    cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
    cx1, cy1 = min(w, x1 + px), min(h, y1 + py)
    return img[cy0:cy1, cx0:cx1], (cx0, cy0)


def plot_a1(abl_dir: Path, out_path: Path, cfg: dict, session: SamSession, subset: CocoSubset) -> None:
    df = pd.read_csv(abl_dir / "a1_prompts.csv")
    labels = ["1 click", "3 clicks", "5 clicks", "Box only", "Box + 1\nclick", "Box + 2\nclicks"]
    iou_m, iou_lo, iou_hi = [], [], []
    biou_m, biou_lo, biou_hi = [], [], []
    for v in A1_VARIANTS:
        sub = df[df["variant"] == v]
        m, lo, hi = _ci_stats(sub, "iou")
        iou_m.append(m); iou_lo.append(lo); iou_hi.append(hi)
        bm, blo, bhi = _ci_stats(sub, "boundary_iou")
        biou_m.append(bm); biou_lo.append(blo); biou_hi.append(bhi)

    fig = plt.figure(figsize=(12, 8.6), dpi=180)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.14)

    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(A1_VARIANTS))
    w = 0.36
    b1 = ax.bar(x - w / 2, iou_m, w, yerr=[iou_lo, iou_hi], capsize=4, color=C_IOU, label="Mask IoU (95% CI)", alpha=0.92)
    b2 = ax.bar(x + w / 2, biou_m, w, yerr=[biou_lo, biou_hi], capsize=4, color=C_BIOU, label="Boundary IoU (95% CI)", alpha=0.92)
    for bar, val in zip(b1, iou_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.022, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E3A8A")
    for bar, val in zip(b2, biou_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.022, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#9A3412")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.35, 1.02)
    ax.set_ylabel("Mean Score (350 test images, 828 instances)")
    ax.set_title("Ablation A1: Prompt Type Comparison (SAM 2.1 Hiera-Tiny)", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    # Bottom row: real test example (cup: image_id=463527, ann_id=671572)
    img_id, ann_id = 463527, 671572
    img = subset.load_image(img_id)
    ann = subset.ann(ann_id)
    gt = subset.gt_mask(ann_id)
    box = bbox_xyxy(ann)
    session.set_image(img)
    p_box = session.predict(box=box, multimask=False)
    res = _run_box_plus_clicks(session, box, gt, p_box=p_box, n_extra_clicks=1)
    m_box = res[0][1]
    m_b1 = res[1][1]

    # Get the corrective click coordinate for annotation
    from annotool.eval.simulate_clicks import next_click
    ck = next_click(m_box, gt)

    img_gt = _overlay_mask(img, gt, color=(22, 163, 74), alpha=0.40)
    img_box = _overlay_mask(img, m_box, color=(234, 88, 12), alpha=0.45)
    img_b1 = _overlay_mask(img, m_b1, color=(37, 99, 235), alpha=0.45)

    # Draw GT box on box panels
    bx0, by0, bx1, by1 = [int(round(v)) for v in box]
    cv2.rectangle(img_box, (bx0, by0), (bx1, by1), (250, 204, 21), 2)
    cv2.rectangle(img_b1, (bx0, by0), (bx1, by1), (250, 204, 21), 2)

    panels = [
        (img_gt, f"Ground Truth (cup, img {img_id})", None),
        (img_box, f"Box Only\nIoU={iou(m_box, gt):.3f} | BIoU={boundary_iou(m_box, gt):.3f}", None),
        (img_b1, f"Box + 1 Corrective Click\nIoU={iou(m_b1, gt):.3f} | BIoU={boundary_iou(m_b1, gt):.3f}", ck),
    ]
    for idx, (im, title, pt) in enumerate(panels):
        ax_i = fig.add_subplot(gs[1, idx])
        crop, (ox, oy) = _crop_around_box(im, box, pad_frac=0.22)
        ax_i.imshow(crop)
        if pt is not None:
            cx, cy, lbl = pt
            col = "#22C55E" if lbl == 1 else "#EF4444"
            ax_i.scatter([cx - ox], [cy - oy], s=140, c=col, edgecolors="white", linewidths=2.0, zorder=5)
            ax_i.text(cx - ox + 8, cy - oy - 8, "+ click" if lbl == 1 else "- click",
                      color="white", fontsize=8.5, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.2", fc=col, ec="white", lw=0.8))
        ax_i.set_title(title, fontsize=10, pad=6)
        ax_i.axis("off")

    fig.suptitle("Phase 3 — Ablation A1: Prompt Type & Box + Corrective Click Refinement", fontsize=13, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.91, bottom=0.03, left=0.07, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_a2(abl_dir: Path, out_path: Path, cfg: dict, session: SamSession, subset: CocoSubset) -> None:
    df = pd.read_csv(abl_dir / "a2_multimask.csv")
    labels = ["Single mask\n(multimask=False)", "Multimask\n(model best score)", "Multimask\n(oracle best / 'm' key)"]
    iou_m, iou_lo, iou_hi = [], [], []
    biou_m, biou_lo, biou_hi = [], [], []
    for v in A2_VARIANTS:
        sub = df[df["variant"] == v]
        m, lo, hi = _ci_stats(sub, "iou")
        iou_m.append(m); iou_lo.append(lo); iou_hi.append(hi)
        bm, blo, bhi = _ci_stats(sub, "boundary_iou")
        biou_m.append(bm); biou_lo.append(blo); biou_hi.append(bhi)

    fig = plt.figure(figsize=(12, 8.6), dpi=180)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.1, 1.05], hspace=0.35, wspace=0.14)

    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(A2_VARIANTS))
    w = 0.32
    b1 = ax.bar(x - w / 2, iou_m, w, yerr=[iou_lo, iou_hi], capsize=5, color=C_IOU, label="Mask IoU (95% CI)", alpha=0.92)
    b2 = ax.bar(x + w / 2, biou_m, w, yerr=[biou_lo, biou_hi], capsize=5, color=C_BIOU, label="Boundary IoU (95% CI)", alpha=0.92)
    for bar, val in zip(b1, iou_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1E3A8A")
    for bar, val in zip(b2, biou_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#9A3412")
    ax.annotate(
        f"+{iou_m[2] - iou_m[1]:.3f} mIoU via 'm' key",
        xy=(2 - w / 2, iou_m[2] + 0.05),
        xytext=(1.15, 0.87),
        arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.8),
        fontsize=10, fontweight="bold", color="#15803D",
        bbox=dict(boxstyle="round,pad=0.3", fc="#DCFCE7", ec="#16A34A", lw=1),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.30, 0.96)
    ax.set_ylabel("Mean Score (350 test images, 828 instances)")
    ax.set_title("Ablation A2: Click-1 Multimask Candidate Selection (SAM 2.1 Hiera-Tiny)", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Bottom row: real test example (giraffe: image_id=289586, ann_id=596942) showing all 3 candidates
    img_id, ann_id = 289586, 596942
    img = subset.load_image(img_id)
    ann = subset.ann(ann_id)
    gt = subset.gt_mask(ann_id)
    box = bbox_xyxy(ann)
    pt = first_click_point(gt)
    session.set_image(img)
    p_multi = session.predict(points=[pt], labels=[1], multimask=True)
    best_idx = p_multi.best
    ious = [iou(m, gt) for m in p_multi.masks]
    oracle_idx = int(np.argmax(ious))

    for idx in range(3):
        ax_i = fig.add_subplot(gs[1, idx])
        col = (22, 163, 74) if idx == oracle_idx else ((234, 88, 12) if idx == best_idx else (100, 116, 139))
        ov = _overlay_mask(img, p_multi.masks[idx], color=col, alpha=0.48)
        crop, (ox, oy) = _crop_around_box(ov, box, pad_frac=0.18)
        ax_i.imshow(crop)
        ax_i.scatter([pt[0] - ox], [pt[1] - oy], s=130, c="#22C55E", edgecolors="white", linewidths=2.0, zorder=5)
        tag = ""
        if idx == best_idx:
            tag = " [MODEL BEST]"
        if idx == oracle_idx:
            tag = " [ORACLE / 'm']"
        bi = boundary_iou(p_multi.masks[idx], gt)
        ax_i.set_title(
            f"Candidate {idx + 1}/3{tag}\nScore={p_multi.scores[idx]:.3f} | IoU={ious[idx]:.3f} | BIoU={bi:.3f}",
            fontsize=9.5,
            color="#15803D" if idx == oracle_idx else ("#C2410C" if idx == best_idx else "#334155"),
            pad=6,
        )
        ax_i.axis("off")

    fig.suptitle("Phase 3 — Ablation A2: Why Exposing All 3 Click-1 Candidates ('m' Key) Matters", fontsize=13, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.91, bottom=0.03, left=0.07, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_a3(abl_dir: Path, out_path: Path) -> None:
    df_t = pd.read_csv(abl_dir / "a3_tiny.csv")
    df_s = pd.read_csv(abl_dir / "a3_small.csv")
    meta_t = json.loads((abl_dir / "a3_tiny_meta.json").read_text(encoding="utf-8"))
    meta_s = json.loads((abl_dir / "a3_small_meta.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(13, 5.6), dpi=180)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.45, 0.9, 0.9], wspace=0.28)

    # Panel 1: Accuracy (mIoU & mBIoU) across prompts
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(A3_VARIANTS))
    labels = ["Box", "1 click", "3 clicks", "5 clicks"]
    w = 0.19
    t_iou = [df_t[df_t["variant"] == v]["iou"].mean() for v in A3_VARIANTS]
    s_iou = [df_s[df_s["variant"] == v]["iou"].mean() for v in A3_VARIANTS]
    t_biou = [df_t[df_t["variant"] == v]["boundary_iou"].mean() for v in A3_VARIANTS]
    s_biou = [df_s[df_s["variant"] == v]["boundary_iou"].mean() for v in A3_VARIANTS]

    ax1.bar(x - 1.5 * w, t_iou, w, color="#2563EB", label="Tiny — mIoU")
    ax1.bar(x - 0.5 * w, s_iou, w, color="#059669", label="Small — mIoU")
    ax1.bar(x + 0.5 * w, t_biou, w, color="#93C5FD", edgecolor="#2563EB", lw=0.8, label="Tiny — mBIoU")
    ax1.bar(x + 1.5 * w, s_biou, w, color="#6EE7B7", edgecolor="#059669", lw=0.8, label="Small — mBIoU")

    for i in range(len(A3_VARIANTS)):
        diff = s_iou[i] - t_iou[i]
        ax1.text(x[i] - w, max(t_iou[i], s_iou[i]) + 0.015, f"{diff:+.3f}", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color="#047857")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.40, 0.98)
    ax1.set_ylabel("Mean Score (n = 828 instances)")
    ax1.set_title("Accuracy: Hiera-Tiny vs. Hiera-Small")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel 2: Latency (Embed ms/img & Decoder ms)
    ax2 = fig.add_subplot(gs[0, 1])
    lat_t = [meta_t["embed_mean_s"] * 1000.0, meta_t["decoder_mean_ms"]]
    lat_s = [meta_s["embed_mean_s"] * 1000.0, meta_s["decoder_mean_ms"]]
    lx = np.arange(2)
    lw = 0.34
    b_t = ax2.bar(lx - lw / 2, lat_t, lw, color=C_TINY, label="Hiera-Tiny")
    b_s = ax2.bar(lx + lw / 2, lat_s, lw, color=C_SMALL, label="Hiera-Small")
    for b, val in zip(b_t, lat_t):
        ax2.text(b.get_x() + b.get_width() / 2, val + 14, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E3A8A")
    for b, val in zip(b_s, lat_s):
        ax2.text(b.get_x() + b.get_width() / 2, val + 14, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#065F46")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(["Image Embed\n(ms / img)", "Mask Decoder\n(ms / prompt)"])
    ax2.set_ylim(0, max(lat_s) * 1.18)
    ax2.set_ylabel("CPU Latency (ms)")
    ax2.set_title("CPU Latency (Separate Processes)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Peak RAM (MB)
    ax3 = fig.add_subplot(gs[0, 2])
    ram_vals = [meta_t["peak_rss_mb"], meta_s["peak_rss_mb"]]
    bars = ax3.bar(["Hiera-Tiny", "Hiera-Small"], ram_vals, width=0.48, color=[C_TINY, C_SMALL])
    for b, val in zip(bars, ram_vals):
        ax3.text(b.get_x() + b.get_width() / 2, val + 25, f"{val:.0f} MB", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax3.set_ylim(0, max(ram_vals) * 1.22)
    ax3.set_ylabel("Peak Process RSS (MiB)")
    ax3.set_title("Peak Memory Footprint")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Phase 3 — Ablation A3: Checkpoint Size Trade-off (Hiera-Tiny vs. Hiera-Small, 350 Test Images)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.06, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_a4(abl_dir: Path, out_path: Path) -> None:
    df = pd.read_csv(abl_dir / "a4_morphology.csv")
    short_labels = ["Raw\n(baseline)", "Open\n(3x3)", "Close\n(3x3)", "Fill\nholes", "Largest\nCC", "Full\npipeline"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=180, sharey=True)
    for ax, (prompt, title) in zip(axes, [("box", "SAM 2 (Box) — Raw vs. Morphology"), ("click_3", "SAM 2 (3 Clicks) — Raw vs. Morphology")]):
        sub_p = df[df["prompt"] == prompt]
        raw_iou = sub_p[sub_p["variant"] == "raw"]["iou"].mean()
        raw_biou = sub_p[sub_p["variant"] == "raw"]["boundary_iou"].mean()

        iou_m, iou_lo, iou_hi = [], [], []
        biou_m, biou_lo, biou_hi = [], [], []
        for v in A4_VARIANTS:
            sub = sub_p[sub_p["variant"] == v]
            m, lo, hi = _ci_stats(sub, "iou")
            iou_m.append(m); iou_lo.append(lo); iou_hi.append(hi)
            bm, blo, bhi = _ci_stats(sub, "boundary_iou")
            biou_m.append(bm); biou_lo.append(blo); biou_hi.append(bhi)

        x = np.arange(len(A4_VARIANTS))
        w = 0.36
        b1 = ax.bar(x - w / 2, iou_m, w, yerr=[iou_lo, iou_hi], capsize=3.5, color=C_IOU, label="Mask IoU (95% CI)", alpha=0.92)
        b2 = ax.bar(x + w / 2, biou_m, w, yerr=[biou_lo, biou_hi], capsize=3.5, color=C_BIOU, label="Boundary IoU (95% CI)", alpha=0.92)

        ax.axhline(raw_iou, color=C_IOU, linestyle=":", linewidth=1.2, alpha=0.65)
        ax.axhline(raw_biou, color=C_BIOU, linestyle=":", linewidth=1.2, alpha=0.65)

        for i, (bar, val) in enumerate(zip(b1, iou_m)):
            txt = f"{val:.3f}" if i == 0 else f"{val - raw_iou:+.4f}"
            col = "#1E3A8A" if i == 0 else (C_POS if val >= raw_iou else C_NEG)
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.017, txt, ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color=col, rotation=0)
        for i, (bar, val) in enumerate(zip(b2, biou_m)):
            txt = f"{val:.3f}" if i == 0 else f"{val - raw_biou:+.4f}"
            col = "#9A3412" if i == 0 else (C_POS if val >= raw_biou else C_NEG)
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.017, txt, ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color=col, rotation=0)

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_ylim(0.60, 0.90)
        ax.set_title(title, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    axes[0].set_ylabel("Mean Score (350 test images, 828 instances)")
    fig.suptitle("Phase 3 — Ablation A4: Morphological Post-Processing (Deltas Relative to Raw Baseline)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.06, right=0.98, wspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--abl-dir", default=None)
    ap.add_argument("--copy-dir", default=None, help="optional extra folder to copy figures into")
    args = ap.parse_args()

    cfg = load_config(args.config)
    abl_dir = Path(args.abl_dir) if args.abl_dir else path_of(cfg, "outputs") / "ablations"
    fig_dir = path_of(cfg, "figures")
    report_dir = path_of(cfg, "report")

    subset = CocoSubset(cfg)
    session = SamSession(cfg, "sam2.1_hiera_tiny")

    paths = [
        fig_dir / "m3_ablation_a1.png",
        fig_dir / "m3_ablation_a2.png",
        fig_dir / "m3_ablation_a3.png",
        fig_dir / "m3_ablation_a4.png",
    ]
    plot_a1(abl_dir, paths[0], cfg, session, subset)
    plot_a2(abl_dir, paths[1], cfg, session, subset)
    plot_a3(abl_dir, paths[2])
    plot_a4(abl_dir, paths[3])

    copy_to_report(paths, report_dir, sub="figures")
    if args.copy_dir:
        dst = Path(args.copy_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, dst / p.name)
    for p in paths:
        print(f"[ok] {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
