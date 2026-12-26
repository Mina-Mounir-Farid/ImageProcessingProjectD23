"""Verification figures for the Phase 3 user-study task file.

Usage:  python -m annotool.eval.plot_study_tasks
Writes outputs/figures/m3_study_tasks_overview.png and outputs/figures/m3_study_tasks_samples.png
(and copies both to report/figures/).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from annotool.config import ROOT, load_config, path_of  # noqa: E402
from annotool.data.coco_io import CocoSubset, bbox_xyxy  # noqa: E402

C_MED, C_LRG = "#5b8fd6", "#e07b00"
MODE_COLOR = {"polygon": "#f6c98a", "sam": "#9dbdec"}
MODE_NAME = {"polygon": "Manual polygon", "sam": "SAM 2 tool"}


def _ids(doc, names):
    return {int(x["image_id"]) for n in names for x in doc["sets"].get(n, [])}


def plot_overview(study: dict, pilot: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1.05, 1.2]})

    # ---- left: disjointness + size balance
    p2 = _ids(pilot, ["practice", "S1", "S2"])
    p3 = _ids(study, ["practice", "S3", "S4"])
    shared_all = len(p2 & p3)
    s3, s4 = _ids(study, ["S3"]), _ids(study, ["S4"])
    s12 = _ids(pilot, ["S1", "S2"])
    labels = ["Phase 2 pilot\n(practice + S1 + S2)", "Phase 3 study\n(practice + S3 + S4)",
              "Shared images\nPhase 2 vs Phase 3", "Shared images\nS3 vs S4"]
    vals = [len(p2), len(p3), shared_all, len(s3 & s4)]
    colors = ["#8c8c8c", "#4c72b0", "#2a9d3a", "#2a9d3a"]
    x = np.arange(4)
    bars = ax1.bar(x, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, str(v), ha="center", va="bottom", fontsize=13,
                 fontweight="bold", color="#1b6b1b" if v == 0 and b.get_x() > 1.5 else "black")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Number of distinct images")
    ax1.set_ylim(0, max(vals) * 2.05)
    ax1.set_title("Disjointness of Phase 2 pilot and Phase 3 study images", fontsize=12)
    ax1.grid(axis="y", alpha=0.3)

    # inset: medium / large objects in S3 and S4
    ins = ax1.inset_axes([0.10, 0.60, 0.84, 0.36])
    names = ["S3", "S4"]
    summ = study["set_summary"]
    med = [summ[n]["n_medium"] for n in names]
    lrg = [summ[n]["n_large"] for n in names]
    xi = np.arange(2)
    w = 0.34
    b1 = ins.bar(xi - w / 2, med, w, color=C_MED, label="medium (32² ≤ area < 96²)")
    b2 = ins.bar(xi + w / 2, lrg, w, color=C_LRG, label="large (area ≥ 96²)")
    for bb in list(b1) + list(b2):
        ins.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.2, str(int(bb.get_height())), ha="center",
                 fontsize=9, fontweight="bold")
    ins.set_xticks(xi)
    ins.set_xticklabels([f"{n}: {summ[n]['n_images']} images, {summ[n]['n_objects']} objects" for n in names], fontsize=9)
    ins.set_ylim(0, max(med + lrg) * 1.6)
    ins.set_ylabel("objects", fontsize=9)
    ins.set_title("Object-size balance of the timed sets", fontsize=10)
    ins.legend(fontsize=8, loc="upper right", ncol=2)
    ins.tick_params(labelsize=8.5)
    ax1.text(0.5, 0.505, f"Phase 2 timed images (S1 + S2): {len(s12)}   |   S3 ∩ S4 = {len(s3 & s4)}   |   "
             f"practice: {summ['practice']['n_images']} dev images, {summ['practice']['n_objects']} objects",
             transform=ax1.transAxes, ha="center", va="center", fontsize=9,
             bbox={"boxstyle": "round,pad=0.3", "fc": "#f4f4f4", "ec": "0.7"})

    # ---- right: schedule grid
    sched = study["schedule"]
    parts = list(sched)
    cols = ["Practice 1", "Practice 2", "Block 1", "Block 2"]
    ax2.set_xlim(0, 4)
    ax2.set_ylim(len(parts), 0)
    for r, p in enumerate(parts):
        for c, (st, mode) in enumerate(sched[p]):
            ax2.add_patch(Rectangle((c + 0.04, r + 0.08), 0.92, 0.84, facecolor=MODE_COLOR[mode], edgecolor="white",
                                    linewidth=2))
            ax2.text(c + 0.5, r + 0.40, st, ha="center", va="center", fontsize=13, fontweight="bold")
            ax2.text(c + 0.5, r + 0.68, MODE_NAME[mode], ha="center", va="center", fontsize=9.5)
    ax2.set_xticks(np.arange(4) + 0.5)
    ax2.set_xticklabels(cols, fontsize=11)
    ax2.xaxis.tick_top()
    ax2.set_yticks(np.arange(len(parts)) + 0.5)
    ax2.set_yticklabels(parts, fontsize=12, fontweight="bold")
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.tick_params(length=0)
    ax2.axvline(2, color="0.3", linewidth=1.5, linestyle="--")
    bal = study.get("schedule_balance", {})
    lines = []
    for key in ("n=3", "n=4", "n=5"):
        if key in bal:
            b = bal[key]
            cells = ", ".join(f"{k.replace('/polygon', ' manual').replace('/sam', ' SAM')}={v}" for k, v in b["cells"].items())
            tag = "perfectly balanced" if b["perfectly_balanced"] else "balanced up to one participant"
            lines.append(f"{key.replace('=', ' = ')} ({', '.join(b['participants'])}): {cells}  →  {tag}")
    ax2.text(0.0, -0.04, "Balance of (set / mode) cells:\n" + "\n".join(lines), transform=ax2.transAxes,
             ha="left", va="top", fontsize=9.5,
             bbox={"boxstyle": "round,pad=0.4", "fc": "#f7f7f7", "ec": "0.7"})
    ax2.legend(handles=[Patch(facecolor=MODE_COLOR["polygon"], label="Manual polygon"),
                        Patch(facecolor=MODE_COLOR["sam"], label="SAM 2 tool")],
               loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=10, frameon=False)
    ax2.set_title("Counterbalanced schedule", fontsize=12, pad=28)

    fig.suptitle("Phase 3 user study: task sets and counterbalanced schedule (seed "
                 f"{study['seed']})", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.0, 1, 0.95))
    fig.subplots_adjust(bottom=0.27)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_samples(study: dict, subset: CocoSubset, out: Path, n_cols: int = 5) -> None:
    fig, axes = plt.subplots(2, n_cols, figsize=(4.0 * n_cols, 9.2))
    for r, name in enumerate(["S3", "S4"]):
        items = study["sets"][name]
        by_img: dict[int, list[dict]] = {}
        for it in items:
            by_img.setdefault(int(it["image_id"]), []).append(it)
        imgs = list(by_img)[:n_cols]
        for c in range(n_cols):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c >= len(imgs):
                ax.axis("off")
                continue
            img_id = imgs[c]
            img = subset.load_image(img_id)
            ax.imshow(img)
            h, w = img.shape[:2]
            captions = []
            H = h
            for j, it in enumerate(by_img[img_id]):
                x1, y1, x2, y2 = bbox_xyxy(subset.ann(int(it["ann_id"])))
                col = ["#00e5ff", "#ffea00", "#ff4fd8"][j % 3]
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=col, linewidth=2.8))
                tx, ty = it["target_xy"]
                ax.plot([tx], [ty], marker="+", color="#ff00ff", markersize=13, markeredgewidth=2.5)
                # number badge at the top-left corner of the box (inside the image)
                bx, by = min(max(x1, 0), w - 1), min(max(y1, 0), H - 1)
                ax.text(bx + 3, by + 3, str(j + 1), color="black", fontsize=10, fontweight="bold", va="top", ha="left",
                        bbox={"boxstyle": "circle,pad=0.2", "facecolor": col, "edgecolor": "black", "linewidth": 0.6})
                captions.append(f"{j + 1} {it['category']} ({it['size']})")
            ax.set_xlabel("\n".join(captions), fontsize=9.5)
            ax.set_title(f"{name} · image {img_id} · {len(by_img[img_id])} target object(s)", fontsize=10.5)
            if c == 0:
                ax.set_ylabel(f"Set {name}", fontsize=14, fontweight="bold")
    n3, n4 = study["set_summary"]["S3"], study["set_summary"]["S4"]
    fig.suptitle("Phase 3 user study: sample COCO test images with target objects\n"
                 f"top: S3 ({n3['n_images']} images / {n3['n_objects']} objects)    "
                 f"bottom: S4 ({n4['n_images']} images / {n4['n_objects']} objects)    "
                 "boxes = target objects, magenta + = target crosshair", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", default="data/subset/study_tasks.json")
    ap.add_argument("--pilot", default="data/subset/timing_tasks.json")
    args = ap.parse_args()
    cfg = load_config()
    study = json.loads((ROOT / args.study).read_text())
    pilot = json.loads((ROOT / args.pilot).read_text())
    figs = path_of(cfg, "figures")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 170})
    a, b = figs / "m3_study_tasks_overview.png", figs / "m3_study_tasks_samples.png"
    plot_overview(study, pilot, a)
    plot_samples(study, CocoSubset(cfg), b)
    rep = path_of(cfg, "report") / "figures"
    rep.mkdir(parents=True, exist_ok=True)
    for p in (a, b):
        shutil.copy2(p, rep / p.name)
        print("[ok]", p)


if __name__ == "__main__":
    main()
