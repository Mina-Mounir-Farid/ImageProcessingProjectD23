"""Phase 3 (M3) summary tables from an automated benchmark that stores Boundary IoU.

Reads <input>/per_instance.csv (default outputs/auto_eval_m3/<split>) and writes, with prefix <p>
(default "m3"), CSV + booktabs LaTeX tables to outputs/tables/ (LaTeX copies in report/tables/):

  <p>_main         GrabCut, SAM 2 box, SAM 2 after 1/3/5/10/20 clicks:
                   mIoU [95 % CI], mBIoU [95 % CI], median IoU, IoU >= 0.85 / 0.90 %, median latency
  <p>_noc          NoC@85 / NoC@90 and failures NoF@85 / NoF@90 of SAM 2 simulated clicks
  <p>_by_size      mIoU and mBIoU [95 % CI] by COCO size bucket (small / medium / large)
  <p>_by_category  per-category mIoU and mBIoU for every method (CSV only)
  <p>_latency      CPU latency (mean, median, p95): embedding per image, decoder per prompt, GrabCut
  <p>_auto_summary.json

CIs are cluster bootstraps over image_id (eval.bootstrap resamples, seed from the config).
The Phase 2 tables (m2_*) are not touched.

Usage:  python -m annotool.eval.make_m3_tables [--split test] [--input outputs/auto_eval_m3/test] [--prefix m3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from annotool.config import load_config, path_of
from annotool.eval.make_tables import has_boundary_iou, noc_table
from annotool.eval.metrics import bootstrap_ci
from annotool.eval.report_utils import fmt, fmt_ci, save_table, to_booktabs

MAIN_K = [1, 3, 5, 10, 20]
SIZE_BUCKETS = ("small", "medium", "large")


def method_rows(df: pd.DataFrame, ks=MAIN_K) -> list[tuple[str, pd.DataFrame]]:
    out = []
    if (df["method"] == "grabcut").any():
        out.append(("GrabCut (box)", df[df["method"] == "grabcut"]))
    if (df["method"] == "sam_box").any():
        out.append(("SAM 2 (box)", df[df["method"] == "sam_box"]))
    clicks = df[df["method"] == "sam_clicks"]
    for k in ks:
        sub = clicks[clicks["k"] == k]
        if not sub.empty:
            out.append((f"SAM 2 ({k} click{'s' if k > 1 else ''})", sub))
    return out


def _ci(sub: pd.DataFrame, col: str, n_boot: int, seed: int) -> str:
    m, lo, hi = bootstrap_ci(sub[col].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)
    return fmt_ci(m, lo, hi)


def cumulative_latency(df: pd.DataFrame) -> pd.Series:
    """Per row: latency of the prompt (box / GrabCut) or, for clicks, the summed decoder time of clicks 1..k."""
    out = df["latency_s"].astype(float).copy()
    c = df[df["method"] == "sam_clicks"].sort_values(["ann_id", "k"])
    out.loc[c.index] = c.groupby("ann_id")["latency_s"].cumsum()
    return out


def main_table(df, n_boot, seed, ks=MAIN_K):
    cum = cumulative_latency(df)
    rows = []
    for label, sub in method_rows(df, ks):
        rows.append({
            "Method": label, "n": int(len(sub)),
            "mIoU [95% CI]": _ci(sub, "iou", n_boot, seed),
            "mBIoU [95% CI]": _ci(sub, "boundary_iou", n_boot, seed),
            "Median IoU": fmt(float(sub["iou"].median())),
            "IoU>=0.85 (%)": fmt(100 * float((sub["iou"] >= 0.85).mean()), 1),
            "IoU>=0.90 (%)": fmt(100 * float((sub["iou"] >= 0.90).mean()), 1),
            "Median latency": f"{1000 * float(cum.loc[sub.index].median()):.0f} ms",
        })
    return pd.DataFrame(rows)


def by_size_table(df, n_boot, seed, ks=(1, 3, 5)):
    rows = []
    for label, sub in method_rows(df, ks):
        row = {"Method": label}
        for b in SIZE_BUCKETS:
            s = sub[sub["size_bucket"] == b]
            row[f"{b} n"] = int(len(s))
            row[f"{b} mIoU [95% CI]"] = _ci(s, "iou", n_boot, seed) if len(s) else "--"
            row[f"{b} mBIoU [95% CI]"] = _ci(s, "boundary_iou", n_boot, seed) if len(s) else "--"
        rows.append(row)
    return pd.DataFrame(rows)


def by_category(df, ks=(1, 3, 5)):
    methods = method_rows(df, ks)
    if not methods:
        return pd.DataFrame()
    base = methods[0][1].groupby("category").size().rename("count")
    parts = [base]
    for label, sub in methods:
        g = sub.groupby("category")
        parts.append(g["iou"].mean().rename(f"{label} mIoU"))
        parts.append(g["boundary_iou"].mean().rename(f"{label} mBIoU"))
    t = pd.concat(parts, axis=1).sort_values(["count", "category"], ascending=[False, True]).reset_index()
    num = t.select_dtypes("number").columns.difference(["count"])
    t[num] = t[num].round(4)
    return t


def _stats(s: pd.Series, scale: float, unit: str) -> dict:
    return {"Mean": f"{scale * s.mean():.1f} {unit}", "Median": f"{scale * s.median():.1f} {unit}",
            "p95": f"{scale * s.quantile(0.95):.1f} {unit}"}


def latency_table(df, embed):
    rows = []
    if embed is not None and not embed.empty:
        rows.append({"Component": "SAM 2 image embedding (per image)", "n": int(len(embed)),
                     **_stats(embed["embed_s"], 1000, "ms")})
    for method, name in (("sam_box", "SAM 2 mask decoder, box prompt (per prompt)"),):
        s = df[(df["method"] == method) & (df["latency_s"] > 0)]["latency_s"]
        if not s.empty:
            rows.append({"Component": name, "n": int(len(s)), **_stats(s, 1000, "ms")})
    s = df[(df["method"] == "sam_clicks") & (df["latency_s"] > 0)]["latency_s"]
    if not s.empty:
        rows.append({"Component": "SAM 2 mask decoder, click prompt (per prompt)", "n": int(len(s)),
                     **_stats(s, 1000, "ms")})
    s = df[df["method"].isin(["sam_box", "sam_clicks"]) & (df["latency_s"] > 0)]["latency_s"]
    if not s.empty:
        rows.append({"Component": "SAM 2 mask decoder, all prompts (per prompt)", "n": int(len(s)),
                     **_stats(s, 1000, "ms")})
    gc = df[df["method"] == "grabcut"]["latency_s"]
    if not gc.empty:
        rows.append({"Component": "GrabCut, 5 iterations (per object)", "n": int(len(gc)),
                     **_stats(gc, 1000, "ms")})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--input", default=None, help="benchmark folder (default outputs/auto_eval_m3/<split>)")
    ap.add_argument("--prefix", default="m3")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = Path(args.input) if args.input else path_of(cfg, "outputs") / "auto_eval_m3" / args.split
    if not (src / "per_instance.csv").exists():
        sys.exit(f"{src / 'per_instance.csv'} not found. Run run_auto_eval with --out {src} first.")
    df = pd.read_csv(src / "per_instance.csv")
    if not has_boundary_iou(df):
        sys.exit(f"{src / 'per_instance.csv'} has no boundary_iou column (Phase 2 output?).")
    embed = pd.read_csv(src / "embed_times.csv") if (src / "embed_times.csv").exists() else None
    meta = json.loads((src / "run_meta.json").read_text(encoding="utf-8")) if (src / "run_meta.json").exists() else {}
    ev, seed, p = cfg["eval"], int(cfg["seed"]), args.prefix
    n_boot = int(ev["bootstrap"])
    n_img, n_inst = int(df["image_id"].nunique()), int(df["ann_id"].nunique())
    out_dir, report = path_of(cfg, "tables"), path_of(cfg, "report")
    model = meta.get("model", cfg["model"]["name"])
    scope = (f"COCO val2017 subset, {args.split} split: {n_img} images, {n_inst} instances, "
             f"{model.replace('_', chr(92) + '_')}, seed {seed}")

    t_main = main_table(df, n_boot, seed)
    save_table(t_main, to_booktabs(t_main, f"Mask IoU and Boundary IoU vs.\\ COCO ground truth ({scope}).",
                                   f"tab:{p}_main",
                                   notes=f"CI: cluster bootstrap over images, {n_boot} resamples. Boundary IoU uses a "
                                         f"band width of {100 * float(ev.get('boundary_dilation_ratio', 0.02)):g}\\% of "
                                         "the image diagonal. Median latency: GrabCut / box = per object; k clicks = "
                                         "summed decoder time of clicks 1..k (excluding image embedding)."),
               out_dir, f"{p}_main", report)

    t_noc, noc_raw = noc_table(df, list(ev["iou_thresholds"]))
    save_table(t_noc, to_booktabs(t_noc, f"Clicks needed to reach 85\\% / 90\\% IoU ({scope}).", f"tab:{p}_noc",
                                  notes="NoF: instances that never reach the threshold (counted with the maximum "
                                        "number of clicks)."),
               out_dir, f"{p}_noc", report)

    t_lat = latency_table(df, embed)
    save_table(t_lat, to_booktabs(t_lat, "CPU latency of each component.", f"tab:{p}_latency", col_format="lcccc"),
               out_dir, f"{p}_latency", report)

    t_size = by_size_table(df, n_boot, seed)
    save_table(t_size, to_booktabs(t_size, "Mask IoU and Boundary IoU by COCO object size.", f"tab:{p}_by_size",
                                   notes="COCO size buckets: small area $< 32^2$, medium $32^2 \\le$ area $< 96^2$, "
                                         "large area $\\ge 96^2$ px. The subset keeps only objects with area "
                                         "$\\ge 32^2$, so there are no small objects."
                                   if not (df["size_bucket"] == "small").any() else None),
               out_dir, f"{p}_by_size", report)
    t_cat = by_category(df)
    t_cat.to_csv(out_dir / f"{p}_by_category.csv", index=False)

    def ci_dict(col):
        res = {}
        for label, sub in method_rows(df):
            m, lo, hi = bootstrap_ci(sub[col].to_numpy(), groups=sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)
            res[label] = {"mean": m, "lo": lo, "hi": hi}
        return res

    summary = {
        "split": args.split, "input": str(src), "n_images": n_img, "n_instances": n_inst,
        "model": model, "seed": seed, "n_boot": n_boot, "feed_logits": meta.get("feed_logits"),
        "boundary_dilation_ratio": float(ev.get("boundary_dilation_ratio", 0.02)),
        **noc_raw,
        "miou": {label: float(sub["iou"].mean()) for label, sub in method_rows(df)},
        "mbiou": {label: float(sub["boundary_iou"].mean()) for label, sub in method_rows(df)},
        "miou_ci": ci_dict("iou"), "mbiou_ci": ci_dict("boundary_iou"),
        "iou_ge_085_pct": {label: 100 * float((sub["iou"] >= 0.85).mean()) for label, sub in method_rows(df)},
        "size_buckets": {b: int(df[df["method"] == "grabcut"].query("size_bucket == @b").shape[0]) for b in SIZE_BUCKETS},
        "latency": t_lat.to_dict(orient="records"),
    }
    (out_dir / f"{p}_auto_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for t in (t_main, t_noc, t_lat, t_size):
        if not t.empty:
            print(t.to_string(index=False), end="\n\n")
    print(f"[ok] tables in {out_dir} (LaTeX copies in {report / 'tables'})")


if __name__ == "__main__":
    main()
