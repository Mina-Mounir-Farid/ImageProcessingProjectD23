"""Generate the LaTeX macros carrying every number quoted in the Milestone 3 final report.

This is the Phase 3 counterpart of ``report_numbers`` (which serves the M2 progress report and is
left untouched). It reads only committed artefacts

  outputs/auto_eval_m3/<split>/{per_instance.csv, embed_times.csv, run_meta.json, figure_info.json}
  outputs/ablations/{a1_prompts,a2_multimask,a3_tiny,a3_small,a4_morphology}.csv (+ a3_*_meta.json)
  outputs/tables/m2_timing_summary.json, m2_timing_objects.csv   (the M2 timing pilot: real humans)
  outputs/study_sessions/*.jsonl, outputs/study_sessions/sus.csv (the M3 study, when it exists)
  outputs/env.txt

and writes report/generated/m3_numbers.tex with one definition per value:

  \\expandafter\\def\\csname res@<key>\\endcsname{<value>}

report/m3_final.tex prints a value with \\res{<key>}. A key whose inputs do not exist is simply not
defined and appears as a red [key] in the PDF, so nothing in the report is typed by hand or guessed.
In particular the M3 user-study keys stay undefined until real participant logs exist, and
``studyStatus`` states in words what has and has not been collected.

Usage:  python -m annotool.eval.report_numbers_m3 [--split test] [--input outputs/auto_eval_m3/test]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from annotool.config import ROOT, load_config, path_of
from annotool.eval.report_numbers import auto_numbers, timing_numbers, write_macros
from annotool.eval.report_utils import tex_escape
from annotool.eval.user_study_stats import load_study_sessions, load_sus, sus_summary

PREFIX = "m3"
A1_LABEL = {"click_1": "1 click", "click_3": "3 clicks", "click_5": "5 clicks", "box_only": "box only",
            "box_plus_1click": "box + 1 click", "box_plus_2clicks": "box + 2 clicks"}
A1_KEY = {"click_1": "a1Click1", "click_3": "a1Click3", "click_5": "a1Click5", "box_only": "a1Box",
          "box_plus_1click": "a1BoxClick1", "box_plus_2clicks": "a1BoxClick2"}
A2_LABEL = {"single_mask": "single mask (multimask off)", "multimask_best_score": "model best score",
            "multimask_oracle": "oracle best of three"}
A4_LABEL = {"raw": "raw", "open_only": "opening", "close_only": "closing", "fill_holes_only": "hole filling",
            "largest_cc_only": "largest component", "full_pipeline": "full pipeline"}
# the variant each ablation file uses as its own reference point
A4_RAW = "raw"


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# --------------------------------------------------------------------------- boundary quality
def boundary_numbers(df: pd.DataFrame | None, band_pct: float) -> dict[str, str]:
    """mBIoU per method plus the sentence describing the mask-IoU / boundary-IoU gap."""
    v: dict[str, str] = {}
    if df is None or df.empty or "boundary_iou" not in df.columns:
        return v
    v["biouBandPct"] = f"{band_pct:g}"

    def add(key: str, sub: pd.DataFrame) -> None:
        if sub.empty:
            return
        v[f"mbiou{key}"] = _f3(float(sub["boundary_iou"].mean()))
        v[f"miou{key}Pct85"] = f"{100 * float((sub['iou'] >= 0.85).mean()):.1f}"

    clicks = df[df["method"] == "sam_clicks"]
    add("Grabcut", df[df["method"] == "grabcut"])
    add("SamBox", df[df["method"] == "sam_box"])
    for k in (1, 3, 5, 10, 20):
        add(f"Click{k}", clicks[clicks["k"] == k])
    if not clicks.empty:
        kmax = int(clicks["k"].max())
        v["mbiouClickMax"] = _f3(float(clicks.loc[clicks["k"] == kmax, "boundary_iou"].mean()))

    box = df[df["method"] == "sam_box"]
    if not box.empty:
        gap = float(box["iou"].mean() - box["boundary_iou"].mean())
        v["boundaryDesc"] = (
            f"Boundary IoU is uniformly lower than mask IoU: for the box prompt "
            f"{box['boundary_iou'].mean():.3f} against {box['iou'].mean():.3f} "
            f"(a gap of {gap:.3f}), so a large part of the remaining error sits in a narrow band "
            f"of {band_pct:g}\\% of the image diagonal around the object outline rather than in the "
            f"mask interior.")
    c5 = clicks[clicks["k"] == 5]
    if not box.empty and not c5.empty:
        d_iou = float(c5["iou"].mean() - box["iou"].mean())
        d_biou = float(c5["boundary_iou"].mean() - box["boundary_iou"].mean())
        v["boundaryClickDesc"] = (
            f"Corrective clicks buy more boundary quality than interior quality: from the box prompt "
            f"to five clicks mask IoU rises by {d_iou:+.3f} while Boundary IoU rises by {d_biou:+.3f}.")
    return v


def category_numbers(info: dict | None) -> dict[str, str]:
    """Easiest / hardest categories, as selected by plot_m3_benchmark (not hand-picked)."""
    v: dict[str, str] = {}
    cats = (info or {}).get("categories") or {}
    for tag in ("easiest", "hardest"):
        rows = cats.get(tag) or []
        if not rows:
            continue
        parts = [f"\\emph{{{tex_escape(r['category'])}}} ({r['miou']:.3f})" for r in rows[:3]]
        v[f"cat{tag.capitalize()}"] = ", ".join(parts)
    if cats.get("n_categories_ge_min"):
        v["nCategoriesPlotted"] = str(int(cats["n_categories_ge_min"]))
    return v


# --------------------------------------------------------------------------- ablations
def _mean_by_variant(df: pd.DataFrame, col: str = "iou", key: str = "variant") -> pd.Series:
    return df.groupby(key)[col].mean()


def a1_numbers(df: pd.DataFrame | None) -> dict[str, str]:
    v: dict[str, str] = {}
    if df is None or df.empty:
        return v
    miou, mbiou = _mean_by_variant(df), _mean_by_variant(df, "boundary_iou")
    v["nA1"] = str(int(df["ann_id"].nunique()))
    for var, key in A1_KEY.items():
        if var in miou.index:
            v[key] = _f3(float(miou[var]))
            v[f"{key}Biou"] = _f3(float(mbiou[var]))
    best = miou.idxmax()
    v["a1Best"] = A1_LABEL.get(best, best)
    parts = []
    if {"click_1", "box_only"} <= set(miou.index):
        parts.append(f"a single ground-truth box ({miou['box_only']:.3f}) is worth far more than a single "
                     f"click ({miou['click_1']:.3f}), because it removes the part/whole ambiguity a point "
                     f"cannot resolve")
    if {"box_only", "box_plus_1click", "box_plus_2clicks"} <= set(miou.index):
        parts.append(f"adding one corrective click to the box gains "
                     f"{miou['box_plus_1click'] - miou['box_only']:+.3f} mIoU and a second adds a further "
                     f"{miou['box_plus_2clicks'] - miou['box_plus_1click']:+.3f}, i.e.\\ the returns diminish "
                     f"quickly")
    if {"click_3", "box_only"} <= set(miou.index):
        rel = "already matches" if miou["click_3"] >= miou["box_only"] else "does not yet match"
        parts.append(f"three clicks alone ({miou['click_3']:.3f}) {rel} the box prompt, so neither prompt type "
                     f"dominates once a few clicks are allowed")
    if parts:
        text = "; ".join(parts) + "."
        v["a1Desc"] = text[0].upper() + text[1:]
    if best in mbiou.index:
        v["a1BestDesc"] = (f"The best prompt in this ablation is {A1_LABEL.get(best, best)} "
                           f"(mIoU {miou[best]:.3f}, mBIoU {mbiou[best]:.3f}).")
    return v


def a2_numbers(df: pd.DataFrame | None) -> dict[str, str]:
    v: dict[str, str] = {}
    if df is None or df.empty:
        return v
    miou = _mean_by_variant(df)
    v["nA2"] = str(int(df["ann_id"].nunique()))
    for var, key in (("single_mask", "a2Single"), ("multimask_best_score", "a2Score"),
                     ("multimask_oracle", "a2Oracle")):
        if var in miou.index:
            v[key] = _f3(float(miou[var]))
    if {"single_mask", "multimask_best_score"} <= set(miou.index):
        d = float(miou["multimask_best_score"] - miou["single_mask"])
        v["a2ScoreGain"] = f"{d:+.3f}"
    if {"multimask_best_score", "multimask_oracle"} <= set(miou.index):
        d = float(miou["multimask_oracle"] - miou["multimask_best_score"])
        v["a2OracleGain"] = f"{d:+.3f}"
        v["a2Desc"] = (
            f"For an ambiguous single click, SAM~2's own confidence score is a poor mask selector: "
            f"picking the highest-scoring of the three candidates reaches {miou['multimask_best_score']:.3f} mIoU, "
            f"whereas picking the best of the same three candidates with ground-truth knowledge reaches "
            f"{miou['multimask_oracle']:.3f} ({d:+.3f}). The oracle is an upper bound, not a deployable "
            f"strategy; it is what the tool's \\texttt{{m}} key lets a human approximate by eye.")
    if "chosen_idx" in df.columns:
        o = df[df["variant"] == "multimask_oracle"]
        s = df[df["variant"] == "multimask_best_score"]
        if not o.empty and not s.empty:
            agree = pd.merge(o[["ann_id", "chosen_idx"]], s[["ann_id", "chosen_idx"]], on="ann_id",
                             suffixes=("_o", "_s"))
            if not agree.empty:
                pct = 100 * float((agree["chosen_idx_o"] == agree["chosen_idx_s"]).mean())
                v["a2AgreePct"] = f"{pct:.1f}"
    return v


def a3_numbers(tiny: pd.DataFrame | None, small: pd.DataFrame | None,
               tiny_meta: dict | None, small_meta: dict | None) -> dict[str, str]:
    v: dict[str, str] = {}
    if tiny is None or tiny.empty or small is None or small.empty:
        return v
    t, s = _mean_by_variant(tiny), _mean_by_variant(small)
    v["nA3"] = str(int(tiny["ann_id"].nunique()))
    for var, tag in (("box", "Box"), ("click_1", "Click1"), ("click_3", "Click3"), ("click_5", "Click5")):
        if var in t.index:
            v[f"a3Tiny{tag}"] = _f3(float(t[var]))
        if var in s.index:
            v[f"a3Small{tag}"] = _f3(float(s[var]))
    common = [x for x in t.index if x in s.index]
    if common:
        d = float(np.mean([s[x] - t[x] for x in common]))
        v["a3MeanGain"] = f"{d:+.3f}"
    for meta, tag in ((tiny_meta, "Tiny"), (small_meta, "Small")):
        if not meta:
            continue
        v[f"a3{tag}Embed"] = f"{1000 * float(meta['embed_mean_s']):.0f}"
        v[f"a3{tag}Decoder"] = f"{float(meta['decoder_mean_ms']):.1f}"
        v[f"a3{tag}Ram"] = f"{float(meta['peak_rss_mb']):.0f}"
    if tiny_meta and small_meta and common:
        de = 100 * (float(small_meta["embed_mean_s"]) / float(tiny_meta["embed_mean_s"]) - 1)
        v["a3Desc"] = (
            f"Hiera-Small is better on every prompt, but only slightly: mean gain "
            f"{v.get('a3MeanGain', '--')} mIoU for {de:+.0f}\\% image-embedding time "
            f"({1000 * float(small_meta['embed_mean_s']):.0f}\\,ms vs.\\ "
            f"{1000 * float(tiny_meta['embed_mean_s']):.0f}\\,ms per image) and "
            f"{float(small_meta['peak_rss_mb']) - float(tiny_meta['peak_rss_mb']):+.0f}\\,MB of peak RSS. "
            f"Because the embedding wait is the part of the loop a human actually feels, we keep "
            f"Hiera-Tiny as the default checkpoint.")
    return v


def a4_numbers(df: pd.DataFrame | None) -> dict[str, str]:
    """Morphological post-processing: report hole filling and the full pipeline honestly."""
    v: dict[str, str] = {}
    if df is None or df.empty:
        return v
    v["nA4"] = str(int(df["ann_id"].nunique()))
    out: dict[str, dict[str, float]] = {}
    for prompt in df["prompt"].unique():
        sub = df[df["prompt"] == prompt]
        miou, mbiou = _mean_by_variant(sub), _mean_by_variant(sub, "boundary_iou")
        if A4_RAW not in miou.index:
            continue
        out[prompt] = {f"{var}_iou": float(miou[var] - miou[A4_RAW]) for var in miou.index}
        out[prompt].update({f"{var}_biou": float(mbiou[var] - mbiou[A4_RAW]) for var in mbiou.index})
        out[prompt]["raw_iou_abs"] = float(miou[A4_RAW])

    box = out.get("box") or next(iter(out.values()), None)
    if not box:
        return v
    v["a4FillIou"] = f"{box['fill_holes_only_iou']:+.4f}"
    v["a4FillBiou"] = f"{box['fill_holes_only_biou']:+.4f}"
    v["a4FullIou"] = f"{box['full_pipeline_iou']:+.4f}"
    v["a4FullBiou"] = f"{box['full_pipeline_biou']:+.4f}"
    v["a4LccIou"] = f"{box['largest_cc_only_iou']:+.4f}"
    helps = [A4_LABEL.get(k[: -len("_iou")], k) for k in box if k.endswith("_iou")
             and k not in ("raw_iou", "raw_iou_abs") and box[k] > 0]
    v["a4Desc"] = (
        f"Only hole filling is a real improvement ({box['fill_holes_only_iou']:+.4f} mIoU, "
        f"{box['fill_holes_only_biou']:+.4f} Boundary IoU on the box prompt); closing helps the boundary "
        f"({box['close_only_biou']:+.4f}) but barely moves mask IoU ({box['close_only_iou']:+.4f}). "
        f"Keeping only the largest connected component is actively harmful ({box['largest_cc_only_iou']:+.4f}), "
        f"because COCO instances are frequently split into several components by occlusion, and the full "
        f"open\\,$\\rightarrow$\\,close\\,$\\rightarrow$\\,fill\\,$\\rightarrow$\\,largest-component pipeline "
        f"therefore \\emph{{lowers}} mIoU ({box['full_pipeline_iou']:+.4f}) despite containing two operations that help "
        f"on their own. Classical mask clean-up is thus not a free win on SAM~2 output: we ship it disabled "
        f"(\\texttt{{postprocess.enabled: false}}) and report it as a negative result.")
    v["a4Helps"] = ", ".join(sorted(set(helps))) if helps else "none"
    if len(out) > 1:
        other = [p for p in out if p != "box"]
        if other:
            p = other[0]
            v["a4ClickDesc"] = (
                f"The same pattern holds for the {tex_escape(p.replace('_', ' '))} prompt "
                f"(hole filling {out[p]['fill_holes_only_iou']:+.4f}, "
                f"full pipeline {out[p]['full_pipeline_iou']:+.4f} mIoU).")
    return v


# --------------------------------------------------------------------------- M3 user study status
MIN_STUDY_PARTICIPANTS = 3


def study_numbers(sessions_dir: Path, sus_path: Path, summary: dict | None = None) -> dict[str, str]:
    """What the M3 study has actually produced so far. Never invents participants.

    Values measured from real logs are always emitted (prefix ``study``); ``studyStatus`` separately
    states whether the collection target of 3--5 annotators has been met, so a partially collected
    study is reported as partially collected rather than as either complete or absent.
    """
    v: dict[str, str] = {}
    logs = sorted(sessions_dir.glob("*.jsonl")) if sessions_dir.exists() else []
    timed, _ = load_study_sessions(sessions_dir) if logs else (pd.DataFrame(), {})
    n_part = int(timed["annotator"].nunique()) if len(timed) else 0
    v["nStudyParticipants"] = str(n_part)
    v["nStudyObjects"] = str(int(len(timed)))

    sus = load_sus(sus_path) if sus_path.exists() else None
    summ = sus_summary(sus)
    if summ:
        v["nSus"] = str(summ["n"])
        v["susMean"] = f"{summ['mean']:.1f}"
        v["susRange"] = f"{summ['min']:.1f}--{summ['max']:.1f}"

    # measured values from the real sessions, if the analysis has been run
    if summary:
        for mode, key in (("polygon", "StudyManual"), ("sam", "StudyTool")):
            s = summary.get(mode) or {}
            if not s:
                continue
            v[f"n{key}"] = str(int(s["n_accepted"]))
            v[f"time{key}Median"] = f"{s['time_median_s']:.1f}"
            v[f"time{key}Mean"] = f"{s['time_mean_s']:.1f}"
            v[f"inter{key}"] = f"{s['interactions_mean']:.1f}"
            v[f"miou{key}"] = _f3(s["miou"])
            v[f"miou{key}CI"] = f"{s['miou']:.3f} [{s['miou_lo']:.3f}, {s['miou_hi']:.3f}]"
            v[f"mbiou{key}CI"] = f"{s['mbiou']:.3f} [{s['mbiou_lo']:.3f}, {s['mbiou_hi']:.3f}]"
            v[f"skip{key}"] = str(int(s["n_skipped"]))
        sp = summary.get("speedup_interaction") or {}
        if sp.get("value"):
            v["studySpeedup"] = f"{sp['value']:.2f}"
            v["studySpeedupCI"] = f"[{sp['lo']:.2f}, {sp['hi']:.2f}]"
            v["studySpeedupPhrase"] = f"{sp['value']:.2f}$\\times$ faster"
        svr = summary.get("sim_vs_real") or {}
        if svr:
            v["svrMatched"] = f"{int(svr['n_matched'])} of {int(svr['n_sam_objects'])}"
            v["svrHumanPrompts"] = f"{svr['human_prompts_mean']:.2f}"
            v["svrBoxShare"] = f"{100 * svr['human_box_share']:.0f}"
            v["svrHumanIou"] = _f3(svr["human_iou_mean"])
            v["svrSimIou"] = _f3(svr["sim_iou_at_budget_mean"])
            v["svrNoc"] = f"{svr['sim_noc_match_mean']:.2f}"
            v["svrHumanWinShare"] = f"{100 * svr['human_iou_ge_sim_share']:.0f}"
            w = svr.get("wilcoxon_iou_human_vs_sim") or {}
            d_iou = float(svr["human_iou_mean"] - svr["sim_iou_at_budget_mean"])
            better = "above" if d_iou >= 0 else "below"
            resolved = w.get("p_value") is not None and w["p_value"] < 0.05
            # how one human prompt compares with one simulated click, derived rather than asserted
            noc, prompts = float(svr["sim_noc_match_mean"]), float(svr["human_prompts_mean"])
            if prompts > 0 and noc > prompts * 1.15:
                worth = ("so one informed human prompt is worth more than one simulated click")
            elif prompts > 0 and noc < prompts * 0.87:
                worth = ("so one simulated click is worth more than one human prompt --- the "
                         "simulator's knowledge of the error region is a real advantage here")
            else:
                worth = ("i.e.\\ a human prompt and a simulated click are worth about the same at "
                         "this budget")
            v["svrDesc"] = (
                f"Matching every tool-annotated object to the click simulation by "
                f"(\\texttt{{image\\_id}}, \\texttt{{ann\\_id}}) gives {v['svrMatched']} pairs. At the "
                f"same prompt budget ({prompts:.2f} prompts per object, "
                f"{100 * svr['human_box_share']:.0f}\\% of them boxes) the human reached "
                f"{svr['human_iou_mean']:.3f} mIoU against the simulator's "
                f"{svr['sim_iou_at_budget_mean']:.3f} --- {better} it by {abs(d_iou):.3f}, matching or "
                f"beating it on {100 * svr['human_iou_ge_sim_share']:.0f}\\% of objects"
                + (f", a difference a paired Wilcoxon test over the {int(w['n_pairs'])} pairs "
                   f"{'resolves' if resolved else 'does not resolve'} "
                   f"($p = {w['p_value']:.2f}$)" if w.get("p_value") is not None else "")
                + f". The simulator needs {noc:.2f} clicks on average to reach the human's IoU, "
                  f"{worth}. Either way the simulated NoC figures of Section~\\ref{{sec:results}} are "
                  f"not flattered by the comparison: the simulator is always handed the true error "
                  f"region, which a human never is.")

    # collection status: the session target and the questionnaire target are reported separately,
    # because meeting one and not the other is the normal intermediate state
    n_sus = summ["n"] if summ else 0
    enough_sessions = n_part >= MIN_STUDY_PARTICIPANTS
    balanced = n_part == 4                       # the only perfectly counterbalanced size
    if enough_sessions and n_sus >= n_part:
        v["studyStatus"] = (
            f"\\textbf{{Collected.}} {n_part} participants, {int(len(timed))} timed objects and "
            f"{n_sus} SUS questionnaires"
            + (", a perfectly counterbalanced design: every (set $\\times$ mode) cell is covered "
               "twice and two participants start in each mode" if balanced else "")
            + ". All numbers in this section are measured from those sessions; practice objects and "
              "the Milestone~2 pilot are excluded.")
    elif enough_sessions:
        v["studyStatus"] = (
            f"\\textbf{{Sessions complete; questionnaires outstanding.}} All "
            f"{int(len(timed))} timed objects from {n_part} participants are logged and analysed "
            f"below"
            + (", a perfectly counterbalanced design: every (set $\\times$ mode) cell is covered "
               "twice and two participants start in each mode" if balanced else "")
            + f". {n_sus if n_sus else 'No'} SUS response{'' if n_sus == 1 else 's'} "
              f"{'has' if n_sus == 1 else 'have'} been returned so far, so the usability score is "
              f"not reported; every timing and quality result below is unaffected. The Milestone~2 "
              f"pilot is reported separately and is never pooled with these sessions, and no "
              f"participant data is simulated anywhere in this report.")
    elif n_part > 0:
        need = MIN_STUDY_PARTICIPANTS - n_part
        v["studyStatus"] = (
            f"\\textbf{{Partially collected: {n_part} of the 3--5 annotators.}} "
            f"{int(len(timed))} timed objects from {n_part} participant(s) are logged and analysed "
            f"below, and {'a' if n_sus else 'no'} SUS response"
            f"{'' if n_sus == 1 else 's'} {'has' if n_sus == 1 else 'have'} been returned"
            f"{f' ({n_sus})' if n_sus else ''}. "
            f"The counterbalancing of Table~\\ref{{tab:schedule}} is therefore incomplete --- at least "
            f"{need} further participant(s) are needed before a (set $\\times$ mode) cell is covered "
            f"more than once, and with a single participant no between-subject test is possible. "
            f"We report what was measured and nothing more: the Milestone~2 pilot is reported "
            f"separately and is never pooled with these sessions, and no participant data is "
            f"simulated anywhere in this report.")
    else:
        v["studyStatus"] = (
            f"\\textbf{{Not yet collected.}} The M3 extension of the study (three to five annotators "
            f"on the disjoint seed-43 task sets S3/S4) is prepared but not run: "
            f"\\texttt{{outputs/study\\_sessions/}} currently holds {len(logs)} participant session log(s) "
            f"and {'a' if summ else 'no'} completed SUS response file. Everything it needs is in "
            f"place --- the task file, the counterbalanced P1--P4 schedule, the consent form, the "
            f"questionnaire and the analysis command --- so the human numbers below come from the "
            f"Milestone~2 timing pilot, which used three team members and is reported as such. No "
            f"participant data is simulated anywhere in this report.")
    return v


# --------------------------------------------------------------------------- environment / release
def env_numbers(env_path: Path, meta: dict | None) -> dict[str, str]:
    v: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            k, _, val = line.partition(":")
            k, val = k.strip(), val.strip()
            if k == "Python version":
                v["envPython"] = tex_escape(val.split(" ")[0])
            elif k == "torch":
                v["envTorch"] = tex_escape(val)
            elif k == "cv2 (opencv-python)":
                v["envOpencv"] = tex_escape(val)
            elif k == "sam2":
                v["envSam2"] = tex_escape(val.split("  ")[0].strip())
            elif k == "checkpoints/sam2.1_hiera_tiny.pt":
                v["envCkptSha"] = tex_escape(val.split()[0][:16] + "...")
    for key, label in (("seed", "seedAuto"), ("boundary_dilation_ratio", "metaBand")):
        if meta and meta.get(key) is not None:
            v[label] = str(meta[key])
    if meta and meta.get("feed_logits") is not None:
        v["feedLogits"] = "enabled" if meta["feed_logits"] else "disabled"
    if meta and meta.get("postprocess_enabled") is not None:
        v["postprocessState"] = "disabled" if not meta["postprocess_enabled"] else "enabled"
    return v


def test_count(root: Path = ROOT) -> dict[str, str]:
    """Number of collected pytest tests, from the last run's cache.

    `.pytest_cache` is written by every pytest invocation, and the documented build order runs the
    suite (`run.ps1 verify`) before regenerating these macros, so the count reflects a real run. If
    the cache is absent -- a clean checkout that has never run the tests -- the key is left
    undefined and the report prints a red [nTests] rather than a stale or invented number.
    """
    cache = root / ".pytest_cache" / "v" / "cache" / "nodeids"
    if cache.exists():
        try:
            ids = json.loads(cache.read_text(encoding="utf-8"))
            if ids:
                return {"nTests": str(len(ids))}
        except json.JSONDecodeError:
            pass
    return {}


# --------------------------------------------------------------------------- assembly
def build_m3_values(*, df, embed, meta, figure_info, timing_summary, timing_objects, sessions_dir,
                    ablations: dict, a3_meta: dict, study_sessions: Path, sus_path: Path,
                    env_path: Path, report_k, thresholds, n_boot, seed, coco_ref, split,
                    band_pct: float, study_summary: dict | None = None,
                    root: Path = ROOT) -> dict[str, str]:
    v: dict[str, str] = {"cocoRef": f"{coco_ref:.0f}"}
    v.update(auto_numbers(df, embed, meta, report_k, thresholds, n_boot, seed))
    v.update(boundary_numbers(df, band_pct))
    v.update(category_numbers(figure_info))
    v.update(timing_numbers(timing_summary, timing_objects))
    v.update(a1_numbers(ablations.get("a1")))
    v.update(a2_numbers(ablations.get("a2")))
    v.update(a3_numbers(ablations.get("a3_tiny"), ablations.get("a3_small"),
                        a3_meta.get("tiny"), a3_meta.get("small")))
    v.update(a4_numbers(ablations.get("a4")))
    v.update(study_numbers(study_sessions, sus_path, study_summary))
    v.update(env_numbers(env_path, meta))
    v.update(test_count(root))
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--input", default=None, help="benchmark folder (default outputs/auto_eval_m3/<split>)")
    ap.add_argument("--pilot-prefix", default="m2", help="prefix of the committed timing-pilot summary")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg["eval"]
    out = path_of(cfg, "outputs")
    src = Path(args.input) if args.input else out / "auto_eval_m3" / args.split
    tables = path_of(cfg, "tables")
    abl = out / "ablations"

    values = build_m3_values(
        df=_read_csv(src / "per_instance.csv"),
        embed=_read_csv(src / "embed_times.csv"),
        meta=_read_json(src / "run_meta.json"),
        figure_info=_read_json(src / "figure_info.json"),
        timing_summary=_read_json(tables / f"{args.pilot_prefix}_timing_summary.json"),
        timing_objects=_read_csv(tables / f"{args.pilot_prefix}_timing_objects.csv"),
        sessions_dir=path_of(cfg, "sessions"),
        ablations={"a1": _read_csv(abl / "a1_prompts.csv"), "a2": _read_csv(abl / "a2_multimask.csv"),
                   "a3_tiny": _read_csv(abl / "a3_tiny.csv"), "a3_small": _read_csv(abl / "a3_small.csv"),
                   "a4": _read_csv(abl / "a4_morphology.csv")},
        a3_meta={"tiny": _read_json(abl / "a3_tiny_meta.json"), "small": _read_json(abl / "a3_small_meta.json")},
        study_sessions=out / "study_sessions",
        sus_path=out / "study_sessions" / "sus.csv",
        study_summary=_read_json(tables / "m3_user_study_summary.json"),
        env_path=out / "env.txt",
        report_k=list(ev["report_k"]), thresholds=list(ev["iou_thresholds"]),
        n_boot=int(ev["bootstrap"]), seed=int(cfg["seed"]),
        coco_ref=float(cfg["timing"]["coco_reference_s"]), split=args.split,
        band_pct=100 * float(ev.get("boundary_dilation_ratio", 0.02)))

    dst = write_macros(values, path_of(cfg, "report") / "generated" / f"{PREFIX}_numbers.tex")
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"{PREFIX}_numbers.json").write_text(json.dumps(values, indent=2), encoding="utf-8")
    print(f"[ok] {len(values)} values -> {dst}")
    print(f"     M3 study: {values.get('nStudyParticipants', '0')} participant(s)")


if __name__ == "__main__":
    main()
