"""Analyse timed annotation sessions: manual polygon vs SAM 2 tool.

Reads every outputs/sessions/*.jsonl (practice and free-annotation sets are excluded), scores each
accepted mask against COCO ground truth, and reports per-mode time, interactions and IoU, the
speed-up (median manual / median tool, bootstrap CI), and a paired Wilcoxon signed-rank test over
objects annotated in both modes (by different annotators).

Usage:  python -m annotool.eval.timing_analysis [--sessions outputs/sessions] [--prefix m2]
Writes outputs/tables/<prefix>_timing{.csv,.tex,_objects.csv,_summary.json} (+ report/tables/*.tex)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from annotool.config import load_config, path_of
from annotool.data.coco_io import CocoSubset, rle_to_mask
from annotool.eval.metrics import bootstrap_ci, bootstrap_ratio_ci, boundary_iou, iou
from annotool.eval.report_utils import fmt, fmt_ci, save_table, to_booktabs
from annotool.tool.session_log import load_sessions

MODE_LABEL = {"polygon": "Manual polygon", "sam": "SAM 2 tool"}


def score_objects(df: pd.DataFrame, subset: CocoSubset, dilation_ratio: float = 0.02) -> pd.DataFrame:
    """Mask IoU and Boundary IoU (Phase 3) of every accepted mask against COCO ground truth."""
    ious, bious = [], []
    for _, r in df.iterrows():
        if r.get("skipped") or not isinstance(r.get("rle"), dict):
            ious.append(np.nan)
            bious.append(np.nan)
        else:
            mask, gt = rle_to_mask(r["rle"]), subset.gt_mask(int(r["ann_id"]))
            ious.append(iou(mask, gt))
            bious.append(boundary_iou(mask, gt, dilation_ratio))
    out = df.drop(columns=["rle"], errors="ignore").copy()
    out["iou"] = ious
    out["boundary_iou"] = bious
    out["t_total_s"] = out["t_interact_s"] + np.where(out["mode"] == "sam", out["t_embed_s"].fillna(0), 0.0)
    return out


def analyse(obj: pd.DataFrame, n_boot: int, seed: int, coco_ref: float) -> tuple[pd.DataFrame, dict]:
    ok = obj[~obj["skipped"].astype(bool)]
    rows, summary = [], {"n_objects_logged": int(len(obj)), "n_skipped": int(obj["skipped"].astype(bool).sum())}
    for mode in ("polygon", "sam"):
        g = ok[ok["mode"] == mode]
        if g.empty:
            continue
        m_iou, lo, hi = bootstrap_ci(g["iou"].dropna(), n_boot=n_boot, seed=seed)
        s = {
            "n": int(len(g)), "annotators": int(g["annotator"].nunique()),
            "time_mean_s": float(g["t_interact_s"].mean()), "time_std_s": float(g["t_interact_s"].std(ddof=1)),
            "time_median_s": float(g["t_interact_s"].median()),
            "interactions_mean": float(g["n_interactions"].mean()),
            "miou": m_iou, "miou_lo": lo, "miou_hi": hi, "median_iou": float(g["iou"].median()),
        }
        if "boundary_iou" in g.columns and g["boundary_iou"].notna().any():
            b, b_lo, b_hi = bootstrap_ci(g["boundary_iou"].dropna(), n_boot=n_boot, seed=seed)
            s.update({"mbiou": b, "mbiou_lo": b_lo, "mbiou_hi": b_hi,
                      "median_boundary_iou": float(g["boundary_iou"].median())})
        summary[mode] = s
        rows.append({
            "Mode": MODE_LABEL[mode], "n": s["n"],
            "Time mean (sd) [s]": f"{s['time_mean_s']:.1f} ({s['time_std_s']:.1f})" if s["n"] > 1 else fmt(s["time_mean_s"], 1),
            "Median time [s]": fmt(s["time_median_s"], 1),
            "Interactions": fmt(s["interactions_mean"], 1),
            "mIoU vs GT": fmt(s["miou"]),
        })
        if "mbiou" in s:
            rows[-1]["mBIoU [95% CI]"] = fmt_ci(s["mbiou"], s["mbiou_lo"], s["mbiou_hi"])
    rows.append({"Mode": "COCO polygon (Lin et al., 2014)", "n": "--", "Time mean (sd) [s]": f"approx. {coco_ref:.0f}",
                 "Median time [s]": "--", "Interactions": "--", "mIoU vs GT": "--"})
    if any("mBIoU [95% CI]" in r for r in rows):
        rows[-1]["mBIoU [95% CI]"] = "--"

    if "polygon" in summary and "sam" in summary:
        man = ok.loc[ok["mode"] == "polygon", "t_interact_s"].to_numpy()
        tool = ok.loc[ok["mode"] == "sam", "t_interact_s"].to_numpy()
        tool_total = ok.loc[ok["mode"] == "sam", "t_total_s"].to_numpy()
        sp, sp_lo, sp_hi = bootstrap_ratio_ci(man, tool, n_boot=n_boot, seed=seed)
        spt, spt_lo, spt_hi = bootstrap_ratio_ci(man, tool_total, n_boot=n_boot, seed=seed)
        summary["speedup_median"] = {"value": sp, "lo": sp_lo, "hi": sp_hi}
        summary["speedup_median_incl_embedding"] = {"value": spt, "lo": spt_lo, "hi": spt_hi}

        per_obj = ok.groupby(["ann_id", "mode"])["t_interact_s"].mean().unstack()
        pairs = per_obj.dropna(subset=["polygon", "sam"]) if {"polygon", "sam"} <= set(per_obj.columns) else per_obj.iloc[0:0]
        test = {"n_pairs": int(len(pairs))}
        if len(pairs) >= 2:
            diff = pairs["polygon"] - pairs["sam"]
            test["median_diff_s"] = float(diff.median())
            if (diff != 0).any():
                w = stats.wilcoxon(pairs["polygon"], pairs["sam"])
                test.update({"statistic": float(w.statistic), "p_value": float(w.pvalue)})
        summary["wilcoxon_paired_by_object"] = test
    summary["coco_reference_s"] = coco_ref
    return pd.DataFrame(rows), summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--prefix", default="m2")
    ap.add_argument("--include-sets", nargs="*", default=None, help="restrict to these sets (default: all timed sets)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sess_dir = Path(args.sessions) if args.sessions else path_of(cfg, "sessions")
    files = sorted(sess_dir.glob("*.jsonl"))
    if not files:
        sys.exit(f"No session logs in {sess_dir}. Run `python -m annotool.tool.annotate ...` first.")
    df = load_sessions(files)
    df = df[(df["set"] != "practice") & (~df["set"].astype(str).str.startswith("free"))]
    if args.include_sets:
        df = df[df["set"].isin(args.include_sets)]
    if df.empty:
        sys.exit("Only practice / free-annotation logs found; nothing to analyse.")

    obj = score_objects(df, CocoSubset(cfg), float(cfg["eval"].get("boundary_dilation_ratio", 0.02)))
    table, summary = analyse(obj, int(cfg["eval"]["bootstrap"]), int(cfg["seed"]),
                             float(cfg["timing"]["coco_reference_s"]))

    out_dir = path_of(cfg, "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    obj.to_csv(out_dir / f"{args.prefix}_timing_objects.csv", index=False)
    with open(out_dir / f"{args.prefix}_timing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    sp = summary.get("speedup_median")
    note = "Times exclude the SAM 2 image embedding (computed before each object is shown)."
    if sp:
        note += (f" Speed-up (median manual / median tool): {sp['value']:.2f}$\\times$ "
                 f"[95\\% CI {sp['lo']:.2f}, {sp['hi']:.2f}].")
    w = summary.get("wilcoxon_paired_by_object", {})
    if "p_value" in w:
        note += f" Paired Wilcoxon over {w['n_pairs']} objects: $p={w['p_value']:.3g}$."
    tex = to_booktabs(table, caption=f"Annotation time per object ({args.prefix.upper()} timing, "
                      f"{obj['annotator'].nunique()} annotators, practice excluded).",
                      label=f"tab:{args.prefix}_timing", notes=note)
    save_table(table, tex, out_dir, f"{args.prefix}_timing", path_of(cfg, "report"))
    print(table.to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("polygon", "sam")}, indent=2))
    print(f"[ok] tables in {out_dir}")


if __name__ == "__main__":
    main()
