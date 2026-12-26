"""Turn outputs/auto_eval/<split>/per_instance.csv into report tables (CSV + booktabs LaTeX).

Tables (prefix default "m2"):
  <p>_main      mIoU [95 % cluster-bootstrap CI over images], median IoU, % >= 0.85 / 0.90
                for GrabCut (box), SAM 2 (box), SAM 2 after k simulated clicks (k in eval.report_k)
  <p>_noc       NoC@85 / NoC@90 and failures (NoF) of SAM 2 simulated clicks
  <p>_latency   CPU latency: SAM 2 embedding per image, decoder per prompt, GrabCut per object
  <p>_by_size   mIoU by COCO size bucket (medium / large)
  <p>_by_category.csv (CSV only) mIoU per category

Usage:  python -m annotool.eval.make_tables [--split test] [--prefix m2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from annotool.config import load_config, path_of
from annotool.eval.metrics import bootstrap_ci, noc
from annotool.eval.report_utils import fmt, fmt_ci, save_table, to_booktabs


def method_rows(df: pd.DataFrame, report_k: list[int]) -> list[tuple[str, pd.DataFrame]]:
    """(label, rows with one IoU per instance) for every compared configuration."""
    out = []
    if (df["method"] == "grabcut").any():
        out.append(("GrabCut (box)", df[df["method"] == "grabcut"]))
    if (df["method"] == "sam_box").any():
        out.append(("SAM 2 (box)", df[df["method"] == "sam_box"]))
    clicks = df[df["method"] == "sam_clicks"]
    for k in report_k:
        sub = clicks[clicks["k"] == k]
        if not sub.empty:
            out.append((f"SAM 2 ({k} click{'s' if k > 1 else ''})", sub))
    return out


def has_boundary_iou(df) -> bool:
    """True if the per-instance table has a usable Phase 3 boundary_iou column (M2 CSVs do not)."""
    return "boundary_iou" in df.columns and bool(df["boundary_iou"].notna().any())


def main_table(df, report_k, n_boot, seed):
    rows = []
    has_biou = has_boundary_iou(df)
    for label, sub in method_rows(df, report_k):
        m, lo, hi = bootstrap_ci(sub["iou"].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)
        row = {"Method": label, "n": int(len(sub)), "mIoU [95% CI]": fmt_ci(m, lo, hi),
               "Median IoU": fmt(float(sub["iou"].median())),
               "IoU>=0.85 (%)": fmt(100 * float((sub["iou"] >= 0.85).mean()), 1),
               "IoU>=0.90 (%)": fmt(100 * float((sub["iou"] >= 0.90).mean()), 1)}
        if has_biou:
            b = sub["boundary_iou"].dropna()
            bm, blo, bhi = bootstrap_ci(b.to_numpy(), groups=sub.loc[b.index, "image_id"].to_numpy(),
                                        n_boot=n_boot, seed=seed)
            row["mBIoU [95% CI]"] = fmt_ci(bm, blo, bhi)
        rows.append(row)
    return pd.DataFrame(rows)


def noc_table(df, thresholds):
    clicks = df[df["method"] == "sam_clicks"]
    if clicks.empty:
        return pd.DataFrame(), {}
    max_k = int(clicks["k"].max())
    curves = clicks.sort_values("k").groupby("ann_id")["iou"].apply(list)
    row, raw = {"Method": f"SAM 2 (simulated clicks, max {max_k})", "n": int(len(curves))}, {}
    for t in thresholds:
        res = [noc(c, t, max_k) for c in curves]
        mean_noc = float(np.mean([r[0] for r in res]))
        n_fail = int(sum(r[1] for r in res))
        tag = int(round(100 * t))
        row[f"NoC@{tag}"] = fmt(mean_noc, 2)
        row[f"NoF@{tag}"] = f"{n_fail} ({100 * n_fail / len(res):.1f}%)"
        raw[f"noc{tag}"], raw[f"nof{tag}"] = mean_noc, n_fail
    raw["max_clicks"] = max_k
    return pd.DataFrame([row]), raw


def latency_table(df, embed):
    rows = []
    if embed is not None and not embed.empty:
        rows.append({"Component": "SAM 2 image embedding (per image)", "n": len(embed),
                     "Mean": f"{embed['embed_s'].mean():.2f} s", "Median": f"{embed['embed_s'].median():.2f} s"})
    sam = df[df["method"].isin(["sam_box", "sam_clicks"]) & (df["latency_s"] > 0)]
    if not sam.empty:
        rows.append({"Component": "SAM 2 mask decoder (per prompt)", "n": len(sam),
                     "Mean": f"{1000 * sam['latency_s'].mean():.0f} ms",
                     "Median": f"{1000 * sam['latency_s'].median():.0f} ms"})
    gc = df[df["method"] == "grabcut"]
    if not gc.empty:
        rows.append({"Component": "GrabCut, 5 iterations (per object)", "n": len(gc),
                     "Mean": f"{gc['latency_s'].mean():.2f} s", "Median": f"{gc['latency_s'].median():.2f} s"})
    return pd.DataFrame(rows)


def by_size_table(df, report_k):
    rows = []
    for label, sub in method_rows(df, report_k):
        row = {"Method": label}
        for b in ("medium", "large"):
            s = sub[sub["size_bucket"] == b]
            row[f"{b} (n={len(s)})"] = fmt(float(s["iou"].mean())) if len(s) else "--"
        rows.append(row)
    return pd.DataFrame(rows)


def by_category(df, report_k):
    parts = []
    for label, sub in method_rows(df, report_k):
        g = sub.groupby("category")["iou"].agg(["count", "mean"]).rename(columns={"mean": label})
        parts.append(g[[label]] if parts else g)
    return pd.concat(parts, axis=1).sort_values("count", ascending=False).reset_index() if parts else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--input", default=None, help="auto-eval folder (default outputs/auto_eval/<split>)")
    ap.add_argument("--prefix", default="m2")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = Path(args.input) if args.input else path_of(cfg, "auto_eval") / args.split
    if not (src / "per_instance.csv").exists():
        sys.exit(f"{src / 'per_instance.csv'} not found. Run `python -m annotool.eval.run_auto_eval` first.")
    df = pd.read_csv(src / "per_instance.csv")
    embed = pd.read_csv(src / "embed_times.csv") if (src / "embed_times.csv").exists() else None
    ev, seed, p = cfg["eval"], int(cfg["seed"]), args.prefix
    n_img, n_inst = df["image_id"].nunique(), df["ann_id"].nunique()
    if n_img < 100:
        print(f"[warn] only {n_img} images evaluated; the MVP requires >= 100 test images.")

    out_dir, report = path_of(cfg, "tables"), path_of(cfg, "report")
    scope = f"COCO val2017 subset, {args.split} split: {n_img} images, {n_inst} instances, seed {seed}"

    t_main = main_table(df, list(ev["report_k"]), int(ev["bootstrap"]), seed)
    save_table(t_main, to_booktabs(t_main, f"Mask quality vs.\\ COCO ground truth ({scope}).", f"tab:{p}_main",
                                   notes="CI: cluster bootstrap over images, 1000 resamples. Box prompts use the "
                                         "GT bounding box; clicks follow the simulated-click protocol."),
               out_dir, f"{p}_main", report)

    t_noc, noc_raw = noc_table(df, list(ev["iou_thresholds"]))
    if not t_noc.empty:
        save_table(t_noc, to_booktabs(t_noc, f"Clicks needed to reach 85\\% / 90\\% IoU ({scope}).",
                                      f"tab:{p}_noc", notes="NoF: instances that never reach the threshold "
                                                            "(counted with the maximum number of clicks)."),
                   out_dir, f"{p}_noc", report)

    t_lat = latency_table(df, embed)
    save_table(t_lat, to_booktabs(t_lat, "CPU latency of each component.", f"tab:{p}_latency", col_format="lccc"),
               out_dir, f"{p}_latency", report)

    t_size = by_size_table(df, list(ev["report_k"]))
    save_table(t_size, to_booktabs(t_size, "mIoU by COCO object size.", f"tab:{p}_by_size"), out_dir, f"{p}_by_size", report)
    by_category(df, list(ev["report_k"])).to_csv(out_dir / f"{p}_by_category.csv", index=False)

    if has_boundary_iou(df):
        summary_biou = {label: float(sub["boundary_iou"].mean())
                        for label, sub in method_rows(df, list(ev["report_k"]))}
    else:
        summary_biou = None
    summary = {"split": args.split, "n_images": int(n_img), "n_instances": int(n_inst), **noc_raw,
               "miou": {label: float(sub["iou"].mean()) for label, sub in method_rows(df, list(ev["report_k"]))}}
    if summary_biou is not None:
        summary["mbiou"] = summary_biou
    (out_dir / f"{p}_auto_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for t in (t_main, t_noc, t_lat, t_size):
        if not t.empty:
            print(t.to_string(index=False), end="\n\n")
    print(f"[ok] tables in {out_dir} (LaTeX copies in {report / 'tables'})")


if __name__ == "__main__":
    main()
