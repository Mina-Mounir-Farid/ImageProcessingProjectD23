"""Phase 3 user-study analysis: manual polygon vs SAM 2 tool, SUS usability, simulated-vs-real effort.

Reads every <sessions>/*.jsonl (practice and free-annotation logs are excluded) together with the
matching <...>_results.json exports, scores each accepted mask (Mask IoU and Boundary IoU) against
COCO ground truth, and reports
  * per-object and per-participant time (interaction only, and total = interaction + SAM 2 embedding wait),
  * speed-up = median manual / median tool with 95 % bootstrap CIs,
  * paired Wilcoxon signed-rank tests (objects labelled in both modes; participants' medians),
  * skip counts / rates, SUS scores (optional sus.csv),
  * simulated-vs-real effort: every object labelled with the SAM 2 tool is matched by (image_id, ann_id)
    to the automated click simulation (per_instance.csv) and compared at the same prompt budget, plus the
    simulated clicks needed (NoC) to reach the human's IoU.

Usage:
  python -m annotool.eval.user_study_stats                                   # outputs/study_sessions (M3)
  python -m annotool.eval.user_study_stats --sessions outputs/sessions \
      --prefix m3_user_study_pipeline_demo --banner "Pipeline Dry-Run ..."     # dry run on pilot logs
If the sessions directory holds no analysable logs, nothing is written (no empty M3 tables).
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
from scipy import stats  # noqa: E402

from annotool.config import ROOT, load_config, path_of  # noqa: E402
from annotool.data.coco_io import CocoSubset  # noqa: E402
from annotool.eval.metrics import bootstrap_ci, bootstrap_ratio_ci  # noqa: E402
from annotool.eval.report_utils import (copy_to_report, fmt, fmt_ci, save_table,  # noqa: E402
                                        tex_escape, to_booktabs)
from annotool.eval.timing_analysis import score_objects  # noqa: E402
from annotool.tool.session_log import load_sessions  # noqa: E402

MODE_LABEL = {"polygon": "Manual polygon", "sam": "SAM 2 tool"}
DEFAULT_SESSIONS = "outputs/study_sessions"
DEFAULT_AUTO = "outputs/auto_eval_m3/test/per_instance.csv"
FALLBACK_AUTO = "outputs/auto_eval/test/per_instance.csv"
SUS_HEADER = ["participant_id", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "notes"]

SUS_ITEMS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]


def _root(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ----------------------------------------------------------------------------- SUS
def sus_score(answers) -> float:
    """Brooke (1996) SUS: 2.5 * (sum(odd items - 1) + sum(5 - even items)), range 0..100."""
    a = list(answers)
    if len(a) != 10:
        raise ValueError(f"SUS needs exactly 10 answers, got {len(a)}")
    vals = []
    for i, v in enumerate(a, start=1):
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"SUS item {i}: '{v}' is not a number") from None
        if not np.isfinite(f) or f != int(f) or not 1 <= f <= 5:
            raise ValueError(f"SUS item {i}: '{v}' is not an integer on the 1-5 Likert scale")
        vals.append(int(f))
    odd = sum(vals[i] - 1 for i in range(0, 10, 2))
    even = sum(5 - vals[i] for i in range(1, 10, 2))
    return 2.5 * (odd + even)


def load_sus(path: str | Path | None) -> pd.DataFrame | None:
    """Per-participant SUS scores, or None if the file is absent / has no response rows."""
    if path is None:
        return None
    p = _root(path)
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"participant_id": str})
    missing = [c for c in SUS_HEADER[:11] if c not in df.columns]
    if missing:
        raise ValueError(f"{p}: missing columns {missing}")
    df = df.dropna(subset=[f"q{i}" for i in range(1, 11)], how="all")
    if df.empty:
        return None
    df = df.copy()
    df["sus"] = [sus_score(r[[f"q{i}" for i in range(1, 11)]].tolist()) for _, r in df.iterrows()]
    return df[["participant_id", "sus"] + [f"q{i}" for i in range(1, 11)]]


def sus_summary(sus: pd.DataFrame | None) -> dict | None:
    if sus is None or sus.empty:
        return None
    v = sus["sus"].to_numpy(float)
    return {"n": int(v.size), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "min": float(v.min()), "max": float(v.max()), "median": float(np.median(v)),
            "per_participant": dict(zip(sus["participant_id"].astype(str), v.tolist()))}


# ----------------------------------------------------------------------------- loading
def load_study_sessions(sess_dir: Path) -> tuple[pd.DataFrame, dict]:
    files = sorted(Path(sess_dir).glob("*.jsonl"))
    meta = {"jsonl_files": [f.name for f in files], "results_files": [], "missing_results": []}
    if not files:
        return pd.DataFrame(), meta
    for f in files:
        res = f.with_name(f.stem + "_results.json")
        (meta["results_files"] if res.exists() else meta["missing_results"]).append(res.name)
    df = load_sessions(files)
    df = df[(df["set"] != "practice") & (~df["set"].astype(str).str.startswith("free"))]
    if "skipped" in df:
        df["skipped"] = df["skipped"].fillna(False).astype(bool)
    return df.reset_index(drop=True), meta


# ----------------------------------------------------------------------------- statistics
def _wilcoxon(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = {"n_pairs": int(len(a))}
    if len(a) == 0:
        return out
    d = a - b
    out["median_diff"] = float(np.median(d))
    if len(a) < 2 or not (d != 0).any():
        out["note"] = "not enough non-tied pairs"
        return out
    w = stats.wilcoxon(a, b)
    out.update({"statistic": float(w.statistic), "p_value": float(w.pvalue)})
    return out


def _ci_mean(g: pd.DataFrame, col: str, n_boot: int, seed: int):
    v = g.dropna(subset=[col])
    return bootstrap_ci(v[col], groups=v["image_id"], n_boot=n_boot, seed=seed)


def analyse_study(obj: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> dict:
    """Summary dict from scored objects (output of timing_analysis.score_objects)."""
    obj = obj.copy()
    if "t_total_s" not in obj:
        obj["t_total_s"] = obj["t_interact_s"] + np.where(obj["mode"] == "sam", obj["t_embed_s"].fillna(0), 0.0)
    s: dict = {"n_objects_logged": int(len(obj)), "participants": sorted(obj["annotator"].astype(str).unique()),
               "sets": sorted(obj["set"].astype(str).unique())}
    for mode in ("polygon", "sam"):
        g_all = obj[obj["mode"] == mode]
        g = g_all[~g_all["skipped"]]
        n_skip = int(g_all["skipped"].sum())
        m = {"n_logged": int(len(g_all)), "n_accepted": int(len(g)), "n_skipped": n_skip,
             "skip_rate": float(n_skip / len(g_all)) if len(g_all) else float("nan")}
        if len(g):
            t = g["t_interact_s"].to_numpy(float)
            tt = g["t_total_s"].to_numpy(float)
            m.update({"time_mean_s": float(t.mean()), "time_median_s": float(np.median(t)),
                      "time_sd_s": float(t.std(ddof=1)) if t.size > 1 else float("nan"),
                      "total_mean_s": float(tt.mean()), "total_median_s": float(np.median(tt)),
                      "embed_mean_s": float(g["t_embed_s"].fillna(0).mean()),
                      "interactions_mean": float(g["n_interactions"].mean())})
            mi, lo, hi = _ci_mean(g, "iou", n_boot, seed)
            bi, blo, bhi = _ci_mean(g, "boundary_iou", n_boot, seed)
            m.update({"miou": mi, "miou_lo": lo, "miou_hi": hi, "median_iou": float(g["iou"].median()),
                      "mbiou": bi, "mbiou_lo": blo, "mbiou_hi": bhi,
                      "median_boundary_iou": float(g["boundary_iou"].median()),
                      "iou_ge_085_rate": float((g["iou"] >= 0.85).mean())})
        s[mode] = m

    ok = obj[~obj["skipped"]]
    if (ok["mode"] == "polygon").any() and (ok["mode"] == "sam").any():
        man = ok[ok["mode"] == "polygon"]
        tool = ok[ok["mode"] == "sam"]
        for key, a, b in (("speedup_interaction", man["t_interact_s"], tool["t_interact_s"]),
                          ("speedup_total", man["t_total_s"], tool["t_total_s"]),
                          ("speedup_mean_interaction", man["t_interact_s"], tool["t_interact_s"])):
            stat = np.mean if key.startswith("speedup_mean") else np.median
            v, lo, hi = bootstrap_ratio_ci(a, b, stat=stat, n_boot=n_boot, seed=seed)
            s[key] = {"value": v, "lo": lo, "hi": hi}

        per_obj = ok.groupby(["image_id", "ann_id", "mode"])["t_interact_s"].mean().unstack()
        if {"polygon", "sam"} <= set(per_obj.columns):
            pairs = per_obj.dropna(subset=["polygon", "sam"])
            s["wilcoxon_paired_by_object"] = _wilcoxon(pairs["polygon"], pairs["sam"])
            per_obj_tot = ok.groupby(["image_id", "ann_id", "mode"])["t_total_s"].mean().unstack()
            pt = per_obj_tot.dropna(subset=["polygon", "sam"])
            s["wilcoxon_paired_by_object_total"] = _wilcoxon(pt["polygon"], pt["sam"])
        else:
            s["wilcoxon_paired_by_object"] = {"n_pairs": 0}

        per_p = ok.groupby(["annotator", "mode"])["t_interact_s"].median().unstack()
        if {"polygon", "sam"} <= set(per_p.columns):
            pp = per_p.dropna(subset=["polygon", "sam"])
            s["wilcoxon_paired_by_participant"] = _wilcoxon(pp["polygon"], pp["sam"])
        else:
            s["wilcoxon_paired_by_participant"] = {"n_pairs": 0}

    # per participant x mode
    rows = []
    for (p, mode), g_all in obj.groupby(["annotator", "mode"]):
        g = g_all[~g_all["skipped"]]
        rows.append({"participant": str(p), "mode": mode, "set": ",".join(sorted(g_all["set"].astype(str).unique())),
                     "n": int(len(g)), "skipped": int(g_all["skipped"].sum()),
                     "median_time_s": float(g["t_interact_s"].median()) if len(g) else np.nan,
                     "median_total_s": float(g["t_total_s"].median()) if len(g) else np.nan,
                     "miou": float(g["iou"].mean()) if len(g) else np.nan,
                     "mbiou": float(g["boundary_iou"].mean()) if len(g) else np.nan})
    s["per_participant"] = rows
    return s


# ----------------------------------------------------------------------------- simulated vs real
def sim_vs_real(obj: pd.DataFrame, auto: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    auto = auto.copy()
    auto["image_id"] = auto["image_id"].astype(int)
    auto["ann_id"] = auto["ann_id"].astype(int)
    clicks = auto[auto["method"] == "sam_clicks"]
    curves = {k: g.sort_values("k") for k, g in clicks.groupby(["image_id", "ann_id"])}
    box = {(int(r.image_id), int(r.ann_id)): r for r in auto[auto["method"] == "sam_box"].itertuples()}

    rows = []
    sam = obj[(obj["mode"] == "sam") & (~obj["skipped"])]
    for _, r in sam.iterrows():
        key = (int(r["image_id"]), int(r["ann_id"]))
        n_pos, n_neg, n_box = int(r.get("n_pos", 0)), int(r.get("n_neg", 0)), int(r.get("n_box", 0))
        n_prompts = n_pos + n_neg + n_box
        rec = {"participant": str(r["annotator"]), "set": r["set"], "image_id": key[0], "ann_id": key[1],
               "category": r.get("category"), "human_pos": n_pos, "human_neg": n_neg, "human_box": n_box,
               "human_prompts": n_prompts, "human_interactions": int(r.get("n_interactions", n_prompts)),
               "human_iou": float(r["iou"]), "human_biou": float(r["boundary_iou"]),
               "human_time_s": float(r["t_interact_s"]), "matched": key in curves}
        if key in curves:
            c = curves[key]
            ks, ious, bious = c["k"].to_numpy(int), c["iou"].to_numpy(float), c["boundary_iou"].to_numpy(float)
            kmax = int(ks.max())
            if n_box > 0 and key in box:
                ref_kind, ref_k = "sam_box", 0
                ref_iou, ref_biou = float(box[key].iou), float(box[key].boundary_iou)
            else:
                ref_kind, ref_k = "sam_clicks", int(min(max(n_pos + n_neg, 1), kmax))
                j = int(np.where(ks == ref_k)[0][0])
                ref_iou, ref_biou = float(ious[j]), float(bious[j])
            hit = np.where(ious >= r["iou"])[0]
            noc = int(ks[hit[0]]) if hit.size else kmax
            failed = not hit.size
            rec.update({"sim_ref": ref_kind, "sim_ref_k": ref_k, "sim_iou_at_budget": ref_iou,
                        "sim_biou_at_budget": ref_biou, "sim_noc_match_human_iou": noc,
                        "sim_noc_failed": bool(failed), "sim_iou_1click": float(ious[0]),
                        "sim_iou_max": float(ious.max()),
                        "iou_diff_human_minus_sim": float(r["iou"] - ref_iou),
                        "prompt_diff_human_minus_sim_noc": float(n_prompts - noc)})
        rows.append(rec)
    df = pd.DataFrame(rows)
    summ: dict = {"n_sam_objects": int(len(df)), "n_matched": int(df["matched"].sum()) if len(df) else 0}
    if len(df) and df["matched"].any():
        m = df[df["matched"]]
        summ.update({
            "human_prompts_mean": float(m["human_prompts"].mean()),
            "human_prompts_median": float(m["human_prompts"].median()),
            "human_box_share": float((m["human_box"] > 0).mean()),
            "human_iou_mean": float(m["human_iou"].mean()),
            "human_biou_mean": float(m["human_biou"].mean()),
            "sim_iou_at_budget_mean": float(m["sim_iou_at_budget"].mean()),
            "sim_biou_at_budget_mean": float(m["sim_biou_at_budget"].mean()),
            "sim_noc_match_mean": float(m["sim_noc_match_human_iou"].mean()),
            "sim_noc_match_median": float(m["sim_noc_match_human_iou"].median()),
            "sim_noc_failed": int(m["sim_noc_failed"].sum()),
            "human_iou_ge_sim_share": float((m["iou_diff_human_minus_sim"] >= 0).mean()),
        })
        if len(m) >= 2 and (m["iou_diff_human_minus_sim"] != 0).any():
            summ["wilcoxon_iou_human_vs_sim"] = _wilcoxon(m["human_iou"], m["sim_iou_at_budget"])
    return df, summ


# ----------------------------------------------------------------------------- tables
def _t(x, d=1):
    return fmt(x, d) if x is not None else "--"


def study_table(s: dict, sus: dict | None) -> pd.DataFrame:
    rows = []
    for label, key, d in [
        ("Objects logged", "n_logged", 0), ("Accepted", "n_accepted", 0), ("Skipped", "n_skipped", 0),
        ("Skip rate", "skip_rate", 3),
        ("Interaction time mean [s]", "time_mean_s", 1), ("Interaction time median [s]", "time_median_s", 1),
        ("Total time median (incl. embedding) [s]", "total_median_s", 1),
        ("Interactions mean", "interactions_mean", 1),
    ]:
        rows.append({"Metric": label, **{MODE_LABEL[m]: (str(s[m].get(key)) if d == 0 and key in s[m]
                                                          else _t(s[m].get(key), d)) for m in MODE_LABEL}})
    for label, key in (("Mask IoU [95% CI]", "miou"), ("Boundary IoU [95% CI]", "mbiou")):
        rows.append({"Metric": label, **{MODE_LABEL[m]: (fmt_ci(s[m][key], s[m][key + "_lo"], s[m][key + "_hi"])
                                                          if key in s[m] else "--") for m in MODE_LABEL}})
    rows.append({"Metric": "Share IoU >= 0.85", **{MODE_LABEL[m]: _t(s[m].get("iou_ge_085_rate"), 3) for m in MODE_LABEL}})

    def sp(key):
        v = s.get(key)
        return f"{v['value']:.2f}x [{v['lo']:.2f}, {v['hi']:.2f}]" if v else "--"

    def wp(key):
        w = s.get(key, {})
        if "p_value" in w:
            return f"p = {w['p_value']:.3g} (n = {w['n_pairs']})"
        return f"n/a (n = {w.get('n_pairs', 0)})"

    rows.append({"Metric": "Speed-up, median interaction time [95% CI]", "Manual polygon": sp("speedup_interaction"),
                 "SAM 2 tool": ""})
    rows.append({"Metric": "Speed-up, median total time [95% CI]", "Manual polygon": sp("speedup_total"), "SAM 2 tool": ""})
    rows.append({"Metric": "Wilcoxon paired by object (interaction)", "Manual polygon": wp("wilcoxon_paired_by_object"),
                 "SAM 2 tool": ""})
    rows.append({"Metric": "Wilcoxon paired by participant (median interaction)", "Manual polygon":
                 wp("wilcoxon_paired_by_participant"), "SAM 2 tool": ""})
    if sus:
        rows.append({"Metric": "SUS score mean (sd) [min, max]",
                     "Manual polygon": f"{sus['mean']:.1f} ({_t(sus['sd'])}) [{sus['min']:.1f}, {sus['max']:.1f}], n = {sus['n']}",
                     "SAM 2 tool": ""})
    else:
        rows.append({"Metric": "SUS score", "Manual polygon": "not collected", "SAM 2 tool": ""})
    return pd.DataFrame(rows)


def sim_table(svr: pd.DataFrame, summ: dict) -> pd.DataFrame:
    if svr.empty or not summ.get("n_matched"):
        return pd.DataFrame([{"Quantity": "matched SAM 2 objects", "Value": str(summ.get("n_matched", 0))}])
    m = svr[svr["matched"]]
    rows = [
        ("Matched SAM 2 objects", f"{summ['n_matched']} / {summ['n_sam_objects']}"),
        ("Human prompts per object, mean (median)", f"{summ['human_prompts_mean']:.2f} ({summ['human_prompts_median']:.1f})"),
        ("Share of objects where the human drew a box", f"{summ['human_box_share']:.2f}"),
        ("Human Mask IoU, mean", f"{summ['human_iou_mean']:.3f}"),
        ("Simulated Mask IoU at the same prompt budget, mean", f"{summ['sim_iou_at_budget_mean']:.3f}"),
        ("Human Boundary IoU, mean", f"{summ['human_biou_mean']:.3f}"),
        ("Simulated Boundary IoU at the same prompt budget, mean", f"{summ['sim_biou_at_budget_mean']:.3f}"),
        ("Simulated clicks to reach the human IoU (NoC), mean (median)",
         f"{summ['sim_noc_match_mean']:.2f} ({summ['sim_noc_match_median']:.1f})"),
        ("Objects the simulation never matches within 20 clicks", str(summ["sim_noc_failed"])),
        ("Share of objects where human IoU >= simulated IoU", f"{summ['human_iou_ge_sim_share']:.2f}"),
    ]
    w = summ.get("wilcoxon_iou_human_vs_sim")
    if w and "p_value" in w:
        rows.append(("Wilcoxon human vs simulated IoU (paired)", f"p = {w['p_value']:.3g} (n = {w['n_pairs']})"))
    _ = m
    return pd.DataFrame(rows, columns=["Quantity", "Value"])


# ----------------------------------------------------------------------------- figure
C_MAN, C_SAM, C_SIM = "#d98c2b", "#1f5fbf", "#2a9d3a"


def _strip_box(ax, groups, labels, colors, ylabel, title, rng):
    data = [np.asarray(g, float) for g in groups]
    nonempty = [d if d.size else np.array([np.nan]) for d in data]
    bp = ax.boxplot(nonempty, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "linewidth": 1.6})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    for i, (d, c) in enumerate(zip(data, colors), start=1):
        if d.size:
            ax.scatter(i + rng.uniform(-0.13, 0.13, d.size), d, s=22, color=c, edgecolor="white",
                       linewidth=0.5, zorder=3)
            ax.text(i, ax.get_ylim()[1], "", fontsize=8)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)


def plot_study_figure(obj: pd.DataFrame, s: dict, svr: pd.DataFrame, summ: dict, out_paths: list[Path],
                      title: str, banner: str | None = None) -> None:
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11})
    rng = np.random.default_rng(0)
    ok = obj[~obj["skipped"]]
    man, tool = ok[ok["mode"] == "polygon"], ok[ok["mode"] == "sam"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2))

    # panel 1: time
    ax = axes[0]
    _strip_box(ax, [man["t_interact_s"], tool["t_interact_s"]],
               [f"Manual\n(n={len(man)})", f"SAM 2 tool\n(n={len(tool)})"], [C_MAN, C_SAM],
               "Interaction time per object [s], log scale", "Time per object (interaction only)", rng)
    ax.set_yscale("log")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(ScalarFormatter() if ax.get_ylim()[1] / max(ax.get_ylim()[0], 1e-9) < 30 else NullFormatter())
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ * 2.2)
    ymax = ax.get_ylim()[1]
    for i, g in enumerate([man, tool], start=1):
        if len(g):
            ax.text(i, ymax / 1.06, f"median {g['t_interact_s'].median():.1f} s", ha="center", va="top", fontsize=9,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.6"})
    sp = s.get("speedup_interaction")
    if sp:
        spt = s.get("speedup_total", sp)
        ax.text(0.5, 0.76, f"Speed-up (median): {sp['value']:.2f}x\n95% CI [{sp['lo']:.2f}, {sp['hi']:.2f}]\n"
                f"incl. embedding: {spt['value']:.2f}x", transform=ax.transAxes, ha="center", va="top", fontsize=9.5,
                bbox={"boxstyle": "round,pad=0.35", "fc": "#fff6d8", "ec": "#b59b3a"})

    # panel 2: IoU / BIoU
    ax = axes[1]
    groups = [man["iou"].dropna(), man["boundary_iou"].dropna(), tool["iou"].dropna(), tool["boundary_iou"].dropna()]
    _strip_box(ax, groups, ["Manual\nMask IoU", "Manual\nBoundary IoU", "SAM 2\nMask IoU", "SAM 2\nBoundary IoU"],
               [C_MAN, C_MAN, C_SAM, C_SAM], "Score vs COCO ground truth", "Mask IoU and Boundary IoU", rng)
    ax.set_ylim(-0.02, 1.12)
    for i, g in enumerate(groups, start=1):
        if len(g):
            ax.text(i, 1.10, f"mean {g.mean():.3f}", ha="center", va="top", fontsize=8.5)

    # panel 3: simulated vs real
    ax = axes[2]
    m = svr[svr["matched"]] if len(svr) and "matched" in svr else svr.iloc[0:0]
    if len(m):
        x = m["sim_iou_at_budget"].to_numpy(float)
        y = m["human_iou"].to_numpy(float)
        is_box = (m["human_box"] > 0).to_numpy()
        ax.scatter(x[~is_box], y[~is_box], s=48, color=C_SAM, edgecolor="white", label="human used clicks", zorder=3)
        ax.scatter(x[is_box], y[is_box], s=60, marker="s", color=C_SIM, edgecolor="white",
                   label="human used a box (vs simulated box)", zorder=3)
        ax.plot([0, 1], [0, 1], "--", color="0.4", linewidth=1, label="equal IoU")
        ax.set_xlim(-0.02, 1.03)
        ax.set_ylim(-0.02, 1.03)
        ax.set_xlabel("Simulated SAM 2 Mask IoU at the same prompt budget")
        ax.set_ylabel("Human SAM 2 Mask IoU")
        txt = (f"matched {summ['n_matched']}/{summ['n_sam_objects']} objects\n"
               f"human prompts/obj: {summ['human_prompts_mean']:.2f}\n"
               f"human IoU {summ['human_iou_mean']:.3f} vs sim {summ['sim_iou_at_budget_mean']:.3f}\n"
               f"sim clicks to reach human IoU: {summ['sim_noc_match_mean']:.2f} (mean)")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=9,
                bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "0.6"})
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "no matched SAM 2 objects", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Simulated vs real SAM 2 effort")

    top = 0.90
    if banner:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
        fig.text(0.5, 0.935, banner, ha="center", va="center", fontsize=12.5, fontweight="bold", color="white",
                 bbox={"boxstyle": "round,pad=0.45", "fc": "#b22222", "ec": "#7a1414"})
        top = 0.87
    else:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, top))
    for p in out_paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def run(sessions: str | Path, prefix: str = "m3_user_study", sus_path: str | Path | None = None,
        auto_path: str | Path | None = None, out_dir: str | Path | None = None, fig_dir: str | Path | None = None,
        banner: str | None = None, write_report: bool = True, cfg: dict | None = None,
        title: str | None = None) -> dict | None:
    cfg = cfg or load_config()
    sess_dir = _root(sessions)
    df, meta = load_study_sessions(sess_dir)
    if df.empty:
        print(f"[info] no analysable session logs in {sess_dir}; nothing written.")
        return None
    obj = score_objects(df, CocoSubset(cfg), float(cfg["eval"].get("boundary_dilation_ratio", 0.02)))
    n_boot, seed = int(cfg["eval"]["bootstrap"]), int(cfg["seed"])
    s = analyse_study(obj, n_boot, seed)
    s["files"] = meta

    sus_df = load_sus(sus_path if sus_path is not None else sess_dir / "sus.csv")
    sus = sus_summary(sus_df)
    s["sus"] = sus

    auto = None
    for cand in ([auto_path] if auto_path else [DEFAULT_AUTO, FALLBACK_AUTO]):
        if cand and _root(cand).exists():
            auto = pd.read_csv(_root(cand))
            s["auto_eval_file"] = str(cand)
            break
    if auto is not None:
        svr, svr_summ = sim_vs_real(obj, auto)
    else:
        svr, svr_summ = pd.DataFrame(), {"n_sam_objects": 0, "n_matched": 0}
    s["sim_vs_real"] = svr_summ

    out_dir = _root(out_dir) if out_dir else path_of(cfg, "tables")
    fig_dir = _root(fig_dir) if fig_dir else path_of(cfg, "figures")
    report = path_of(cfg, "report") if write_report else None
    t1 = study_table(s, sus)
    note = ("Times are per object; total time adds the SAM 2 image-embedding wait. Speed-up = median manual / "
            "median tool. 95\\% CIs: bootstrap over images.")
    # the prefix reaches a LaTeX caption, so its underscores must be escaped or the report will not compile
    tag = tex_escape(prefix)
    save_table(t1, to_booktabs(t1, f"User study: manual polygon vs SAM 2 tool ({tag}).", f"tab:{prefix}",
                               notes=note, escape_cells=False), out_dir, prefix, report)
    obj.drop(columns=["rle"], errors="ignore").to_csv(out_dir / f"{prefix}_objects.csv", index=False)
    t2 = sim_table(svr, svr_summ)
    save_table(t2, to_booktabs(t2, f"Simulated vs real SAM 2 prompting effort ({tag}).",
                               f"tab:{prefix}_sim_vs_real", escape_cells=False),
               out_dir, prefix.replace("m3_user_study", "m3_sim_vs_real", 1)
               if prefix.startswith("m3_user_study") else f"{prefix}_sim_vs_real", report)
    if not svr.empty:
        svr.to_csv(out_dir / f"{prefix}_sim_vs_real_objects.csv", index=False)
    with open(out_dir / f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2, default=str)
    fig = fig_dir / f"{prefix}.png"
    plot_study_figure(obj, s, svr, svr_summ, [fig], title or f"User study analysis ({prefix})", banner)
    if report is not None:
        copy_to_report([fig], report)        # report/figures/, like every other generated figure
    s["figure"] = str(fig)
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sessions", default=DEFAULT_SESSIONS)
    ap.add_argument("--sus", default=None, help="SUS csv (default <sessions>/sus.csv if present)")
    ap.add_argument("--auto-eval", default=None, help=f"per_instance.csv (default {DEFAULT_AUTO})")
    ap.add_argument("--prefix", default="m3_user_study")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--banner", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--no-report", action="store_true", help="do not copy .tex into report/tables")
    args = ap.parse_args()
    s = run(args.sessions, args.prefix, args.sus, args.auto_eval, args.out_dir, args.fig_dir, args.banner,
            not args.no_report, load_config(args.config), args.title)
    if s is None:
        sys.exit(0)
    print(json.dumps({k: v for k, v in s.items() if k not in ("per_participant",)}, indent=2, default=str))
    print(pd.DataFrame(s["per_participant"]).to_string(index=False))


if __name__ == "__main__":
    main()
