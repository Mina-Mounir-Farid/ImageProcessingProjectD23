"""Generate the LaTeX macros that carry every number quoted in the text of the progress report.

Reads the committed evaluation outputs
  outputs/auto_eval/<split>/{per_instance.csv, embed_times.csv, run_meta.json}
  outputs/tables/<prefix>_timing_summary.json, <prefix>_timing_objects.csv
  outputs/sessions/*.jsonl, *_results.json
and writes report/generated/<prefix>_numbers.tex with one definition per value:
  \\expandafter\\def\\csname res@<key>\\endcsname{<value>}
The report prints a value with \\res{<key>}. A value whose inputs do not exist yet is not defined
and appears as a red [key] in the PDF, so no number in the report is typed by hand or guessed.
Short sentences (plausibility checks, figure descriptions, MVP status) are generated from the same
data, so captions describe what the figures actually show.

Usage:  python -m annotool.eval.report_numbers [--split test] [--prefix m2]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from annotool.config import load_config, path_of
from annotool.eval.make_figures import pick_qualitative
from annotool.eval.make_tables import method_rows
from annotool.eval.metrics import bootstrap_ci, noc
from annotool.eval.report_utils import tex_escape
from annotool.tool.session_log import read_jsonl

KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
FIXED_KEYS = {"GrabCut (box)": "Grabcut", "SAM 2 (box)": "SamBox"}
TEX_LABEL = {"Grabcut": "GrabCut", "SamBox": "SAM~2 (box)", "Click3": "SAM~2 (3 clicks)"}
QUAL_NAMES = {
    "gain": "largest gain of SAM~2 over GrabCut",
    "typical": "typical case (SAM~2 box IoU closest to the median)",
    "failure": "worst SAM~2 3-click case",
}
MVP_MIN_IMAGES = 100
MVP_MIN_TIMED = 30


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _times_phrase(ratio: float) -> str:
    """'2.10$\\times$ faster' / '1.25$\\times$ slower' (direction decided by the data)."""
    if ratio >= 1:
        return f"{ratio:.2f}$\\times$ faster"
    return f"{1 / ratio:.2f}$\\times$ slower"


def _method_key(label: str, sub: pd.DataFrame) -> str:
    return FIXED_KEYS.get(label, f"Click{int(sub['k'].iloc[0])}")


# --------------------------------------------------------------------------- automated evaluation
def auto_numbers(df: pd.DataFrame | None, embed: pd.DataFrame | None, meta: dict | None,
                 report_k: list[int], thresholds: list[float], n_boot: int, seed: int) -> dict[str, str]:
    v: dict[str, str] = {}
    if df is None or df.empty:
        return v
    v["nImages"] = str(df["image_id"].nunique())
    v["nInstances"] = str(df["ann_id"].nunique())

    means: dict[str, float] = {}
    rows = method_rows(df, report_k)
    for label, sub in rows:
        key = _method_key(label, sub)
        m, lo, hi = bootstrap_ci(sub["iou"].to_numpy(), sub["image_id"].to_numpy(), n_boot=n_boot, seed=seed)
        means[key] = m
        v[f"miou{key}"] = _f3(m)
        v[f"miou{key}CI"] = f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
        v[f"medianIou{key}"] = _f3(float(sub["iou"].median()))

    # plausibility check 1: box prompt vs single click
    if "SamBox" in means and "Click1" in means:
        b, c = means["SamBox"], means["Click1"]
        if b >= c:
            v["checkBoxVsClick"] = (f"SAM~2 prompted with the ground-truth box ({b:.3f}) scores higher than with a "
                                    f"single click ({c:.3f}), as expected: a box removes most of the part/whole "
                                    f"ambiguity of a single point.")
        else:
            v["checkBoxVsClick"] = (f"SAM~2 prompted with the ground-truth box ({b:.3f}) does not score higher than "
                                    f"with a single click ({c:.3f}), contrary to our expectation.")

    # plausibility check 2: SAM 2 vs GrabCut from the same box, paired by instance
    gc = df[df["method"] == "grabcut"].set_index("ann_id")["iou"].rename("gc")
    sb = df[df["method"] == "sam_box"].set_index("ann_id")["iou"].rename("sb")
    both = pd.concat([gc, sb], axis=1).dropna()
    if not both.empty:
        d = float((both["sb"] - both["gc"]).mean())
        win = 100 * float((both["sb"] > both["gc"]).mean())
        verb = "improves on" if d > 0 else "does not improve on"
        v["checkSamVsGrabcut"] = (f"With the same box prompt, SAM~2 {verb} GrabCut: mean IoU {both['sb'].mean():.3f} "
                                  f"vs.\\ {both['gc'].mean():.3f} (difference {d:+.3f}); SAM~2 is better on "
                                  f"{win:.1f}\\% of the {len(both)} instances.")

    # simulated clicks: curve, monotonicity, NoC, residual failures
    clicks = df[df["method"] == "sam_clicks"]
    if not clicks.empty:
        curve = clicks.groupby("k")["iou"].mean().sort_index()
        kmax = int(curve.index.max())
        v["maxClicks"] = str(kmax)
        v["miouClickMax"] = _f3(float(curve.iloc[-1]))
        steps = np.diff(curve.to_numpy())
        drops = steps[steps < -1e-3]
        if drops.size == 0:
            v["checkMonotone"] = f"The mean IoU never decreases as simulated clicks are added ($k = 1$ to {kmax})."
        else:
            v["checkMonotone"] = (f"The mean IoU decreases at {drops.size} of {kmax - 1} steps as clicks are added "
                                  f"(largest drop {-float(drops.min()):.3f}); this must be investigated before M3.")
        k_mid = min(5, kmax)
        c1, cm, cx = float(curve.iloc[0]), float(curve.loc[k_mid]), float(curve.iloc[-1])
        desc = f"Mean IoU rises from {c1:.3f} after one click to {cm:.3f} after {k_mid} and {cx:.3f} after {kmax} clicks"
        if cx > c1 and kmax > k_mid:
            desc += (f"; {100 * (cm - c1) / (cx - c1):.0f}\\% of the gain between click~1 and click~{kmax} "
                     f"is reached by click~{k_mid}")
        v["curveDesc"] = desc + "."

        curves = clicks.sort_values("k").groupby("ann_id")["iou"].apply(list)
        for t in thresholds:
            res = [noc(c, t, kmax) for c in curves]
            tag = int(round(100 * t))
            n_fail = int(sum(r[1] for r in res))
            v[f"noc{tag}"] = f"{np.mean([r[0] for r in res]):.2f}"
            v[f"nof{tag}"] = str(n_fail)
            v[f"nof{tag}Pct"] = f"{100 * n_fail / len(res):.1f}\\%"

        kq = 3 if 3 in curve.index else int(curve.index.min())
        c = clicks[clicks["k"] == kq]
        n_low = int((c["iou"] < 0.5).sum())
        v["lowIouDesc"] = (f"After {kq} simulated click{'s' if kq > 1 else ''}, {n_low} of {len(c)} instances "
                           f"({100 * n_low / len(c):.1f}\\%) still have an IoU below 0.5")

    # object size
    if "size_bucket" in df.columns:
        parts = []
        for label, sub in rows:
            key = _method_key(label, sub)
            if key not in TEX_LABEL:
                continue
            med = sub.loc[sub["size_bucket"] == "medium", "iou"]
            lar = sub.loc[sub["size_bucket"] == "large", "iou"]
            if len(med) and len(lar):
                parts.append(f"{med.mean():.3f} / {lar.mean():.3f} for {TEX_LABEL[key]}")
        if parts:
            inst = df.drop_duplicates("ann_id")
            v["sizeDesc"] = (f"Split by COCO object size (medium: {int((inst['size_bucket'] == 'medium').sum())} "
                             f"instances, large: {int((inst['size_bucket'] == 'large').sum())}), the mIoU "
                             f"(medium / large) is " + ", ".join(parts) + ".")

    # CPU latency
    if embed is not None and not embed.empty:
        v["embedMean"] = f"{embed['embed_s'].mean():.2f}"
        v["embedMedian"] = f"{embed['embed_s'].median():.2f}"
    sam = df[df["method"].isin(["sam_box", "sam_clicks"]) & (df["latency_s"] > 0)]
    if not sam.empty:
        v["decoderMeanMs"] = f"{1000 * sam['latency_s'].mean():.0f}"
    g = df[df["method"] == "grabcut"]
    if not g.empty:
        v["grabcutMeanS"] = f"{g['latency_s'].mean():.2f}"
        if "ok" in g.columns:
            v["grabcutFailures"] = str(int((~g["ok"].astype(bool)).sum()))
    mach = (meta or {}).get("machine")
    if mach:
        v["machineDesc"] = tex_escape(f"{mach.get('processor') or 'unknown CPU'}, "
                                      f"{mach.get('logical_cpus', '?')} logical cores, {mach.get('platform', '')}")

    # automatically selected qualitative examples (same rule as make_figures)
    inst = df.drop_duplicates("ann_id").set_index("ann_id")

    def _iou(ann_id: int, method: str, k: int) -> str:
        s = df[(df["ann_id"] == ann_id) & (df["method"] == method) & (df["k"] == k)]["iou"]
        return _f3(float(s.iloc[0])) if len(s) else "--"

    for tag, ann_id in pick_qualitative(df).items():
        name = QUAL_NAMES[tag]
        v[f"qual{tag.capitalize()}Desc"] = (
            f"{name[0].upper() + name[1:]}: \\emph{{{tex_escape(inst.loc[ann_id, 'category'])}}} "
            f"(image {int(inst.loc[ann_id, 'image_id'])}); IoU GrabCut {_iou(ann_id, 'grabcut', 0)}, "
            f"SAM~2 box {_iou(ann_id, 'sam_box', 0)}, SAM~2 3 clicks {_iou(ann_id, 'sam_clicks', 3)}.")
    return v


# --------------------------------------------------------------------------- timing pilot
def timing_numbers(summary: dict | None, objects: pd.DataFrame | None) -> dict[str, str]:
    v: dict[str, str] = {}
    if not summary:
        return v
    for mode, key in (("polygon", "Manual"), ("sam", "Tool")):
        s = summary.get(mode)
        if not s:
            continue
        v[f"n{key}"] = str(s["n"])
        v[f"time{key}Median"] = f"{s['time_median_s']:.1f}"
        v[f"time{key}Mean"] = f"{s['time_mean_s']:.1f}"
        v[f"inter{key}"] = f"{s['interactions_mean']:.1f}"
        if s.get("miou") is not None and not math.isnan(s["miou"]):
            v[f"miou{key}"] = _f3(s["miou"])
    v["nSkipped"] = str(summary.get("n_skipped", 0))
    for name, key in (("speedup_median", "speedup"), ("speedup_median_incl_embedding", "speedupInclEmbed")):
        sp = summary.get(name)
        if sp and sp.get("value") and not math.isnan(sp["value"]):
            v[key] = f"{sp['value']:.2f}"
            v[f"{key}CI"] = f"[{sp['lo']:.2f}, {sp['hi']:.2f}]"
            v[f"{key}Phrase"] = _times_phrase(sp["value"])
    w = summary.get("wilcoxon_paired_by_object")
    if w is not None:
        n = int(w.get("n_pairs", 0))
        if "p_value" in w:
            v["wilcoxonSentence"] = (f"A paired Wilcoxon signed-rank test over the {n} objects timed in both modes "
                                     f"gives $p = {w['p_value']:.3g}$ (median per-object difference, manual minus "
                                     f"tool: {w['median_diff_s']:.1f}\\,s).")
        elif n >= 2:
            v["wilcoxonSentence"] = f"All {n} paired per-object time differences are zero, so no test was run."
        else:
            v["wilcoxonSentence"] = f"Only {n} object(s) were timed in both modes, too few for a paired test."
    if objects is not None and not objects.empty:
        v["nAnnotators"] = str(objects["annotator"].nunique())
        ok = objects[~objects["skipped"].astype(bool)]
        ref = float(summary.get("coco_reference_s", 79.0))
        parts = []
        for mode, label in (("polygon", "manual"), ("sam", "tool-assisted")):
            t = ok.loc[ok["mode"] == mode, "t_interact_s"]
            if len(t):
                parts.append(f"{label} times range from {t.min():.1f} to {t.max():.1f}\\,s (median {t.median():.1f}\\,s), "
                             f"with {int((t > ref).sum())} of {len(t)} objects above the COCO reference of {ref:.0f}\\,s")
        if parts:
            text = "; ".join(parts) + "."
            v["timingDesc"] = text[0].upper() + text[1:]
    return v


# --------------------------------------------------------------------------- MVP status
def mvp_numbers(df: pd.DataFrame | None, sessions_dir: Path, summary: dict | None, split: str) -> dict[str, str]:
    tool_used = export_ok = False
    if sessions_dir.exists():
        for p in sessions_dir.glob("*.jsonl"):
            if any(r.get("mode") == "sam" and not r.get("skipped") for r in read_jsonl(p)):
                tool_used = True
        for p in sessions_dir.glob("*_results.json"):
            try:
                if json.loads(p.read_text(encoding="utf-8")):
                    export_ok = True
            except json.JSONDecodeError:
                pass

    n_eval = 0
    if df is not None and not df.empty and split == "test":
        per_method = [set(df.loc[df["method"] == "grabcut", "image_id"]),
                      set(df.loc[df["method"] == "sam_box", "image_id"]),
                      set(df.loc[(df["method"] == "sam_clicks") & (df["k"] == 1), "image_id"])]
        n_eval = len(set.intersection(*per_method))
    n_m = int(((summary or {}).get("polygon") or {}).get("n", 0))
    n_t = int(((summary or {}).get("sam") or {}).get("n", 0))
    ok_eval = n_eval >= MVP_MIN_IMAGES
    ok_timing = n_m > 0 and n_t > 0 and n_m + n_t >= MVP_MIN_TIMED
    reached = tool_used and export_ok and ok_eval and ok_timing

    return {
        "mvpTool": "yes, used in logged annotation sessions" if tool_used
        else "implemented, but not yet used in a logged session",
        "mvpExport": "yes, accepted masks are exported as COCO RLE results files" if export_ok
        else "implemented, but no masks exported yet",
        "mvpEval": f"yes ($n$ = {n_eval} test images)" if ok_eval
        else f"not yet ($n$ = {n_eval} of the required {MVP_MIN_IMAGES} test images)",
        "mvpTiming": f"yes ({n_m} manual and {n_t} tool-assisted timed objects)" if ok_timing
        else f"not yet ({n_m} manual and {n_t} tool-assisted timed objects; about {MVP_MIN_TIMED} required)",
        "mvpOverall": "reached" if reached else "not yet reached",
        "mvpPlan": ("All four MVP components are complete, so Weeks 7--9 are spent on the stretch goals." if reached
                    else "The incomplete components are scheduled first in Week~7, before any stretch-goal work; "
                         "the commands that complete them are listed in the Phase~2 README (Sections~3 and~5)."),
    }


# --------------------------------------------------------------------------- assembly / output
def build_values(df, embed, meta, timing_summary, timing_objects, sessions_dir: Path, *, report_k, thresholds,
                 n_boot: int, seed: int, coco_ref: float, split: str) -> dict[str, str]:
    values = {"cocoRef": f"{coco_ref:.0f}"}
    values.update(auto_numbers(df, embed, meta, report_k, thresholds, n_boot, seed))
    values.update(timing_numbers(timing_summary, timing_objects))
    values.update(mvp_numbers(df, sessions_dir, timing_summary, split))
    return values


def write_macros(values: dict[str, str], path: Path) -> Path:
    bad = [k for k in values if not KEY_RE.match(k)]
    if bad:
        raise ValueError(f"invalid macro keys: {bad}")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by `python -m annotool.eval.report_numbers` -- do not edit by hand.",
             "% Each value is printed in the report with \\res{<key>}."]
    lines += [f"\\expandafter\\def\\csname res@{k}\\endcsname{{{values[k]}}}" for k in sorted(values)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--prefix", default="m2")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg["eval"]
    src = path_of(cfg, "auto_eval") / args.split
    tables = path_of(cfg, "tables")
    values = build_values(
        _read_csv(src / "per_instance.csv"), _read_csv(src / "embed_times.csv"), _read_json(src / "run_meta.json"),
        _read_json(tables / f"{args.prefix}_timing_summary.json"),
        _read_csv(tables / f"{args.prefix}_timing_objects.csv"),
        path_of(cfg, "sessions"),
        report_k=list(ev["report_k"]), thresholds=list(ev["iou_thresholds"]), n_boot=int(ev["bootstrap"]),
        seed=int(cfg["seed"]), coco_ref=float(cfg["timing"]["coco_reference_s"]), split=args.split)

    out = write_macros(values, path_of(cfg, "report") / "generated" / f"{args.prefix}_numbers.tex")
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"{args.prefix}_numbers.json").write_text(json.dumps(values, indent=2), encoding="utf-8")
    print(f"[ok] {len(values)} values -> {out}")
    print(f"     MVP: {values['mvpOverall']} | eval: {values['mvpEval']} | timing: {values['mvpTiming']}")


if __name__ == "__main__":
    main()
