"""Phase 3 generated-numbers guard.

Mirrors tests/test_report_numbers.py for the M3 deliverables: every \\res{key} used in the final
report and in the slide deck must be produced by annotool.eval.report_numbers_m3, so neither
document can silently print a red [key]. Also checks that the ablation summaries follow the data
(including the two negative results) and that the study status never claims participants that do
not exist.
"""
import json
import re

import numpy as np
import pandas as pd
import pytest

from annotool.config import ROOT
from annotool.eval.report_numbers_m3 import (a1_numbers, a2_numbers, a3_numbers, a4_numbers,
                                             boundary_numbers, build_m3_values, category_numbers,
                                             study_numbers)

REPORT = ROOT / "report" / "m3_final.tex"
SLIDES = ROOT / "presentation" / "slides.tex"
RES_RE = re.compile(r"\\res\{([A-Za-z0-9]+)\}")

KW = dict(report_k=[1, 3, 5], thresholds=[0.85, 0.90], n_boot=100, seed=0, coco_ref=79.0,
          split="test", band_pct=2.0)


# --------------------------------------------------------------------------- synthetic inputs
def _per_instance(n_images=3):
    rows = []
    for img in range(n_images):
        for j in range(2):
            ann = img * 10 + j
            base = {"image_id": img, "ann_id": ann, "category": "dog" if j else "chair",
                    "area": 5000.0, "size_bucket": "large" if j else "medium"}
            rows.append({**base, "method": "grabcut", "k": 0, "iou": 0.5, "boundary_iou": 0.3,
                         "latency_s": 1.0, "ok": True})
            rows.append({**base, "method": "sam_box", "k": 0, "iou": 0.85, "boundary_iou": 0.70,
                         "latency_s": 0.05, "ok": True})
            curve = [0.70, 0.80, 0.88, 0.91, 0.92]
            for k, v in enumerate(curve, start=1):
                rows.append({**base, "method": "sam_clicks", "k": k, "iou": v,
                             "boundary_iou": v - 0.12, "latency_s": 0.05, "ok": True})
    return pd.DataFrame(rows)


def _ablation(variants, extra=None, n=4):
    rows = []
    for i in range(n):
        for var, (iou, biou) in variants.items():
            row = {"image_id": i, "ann_id": i, "category": "dog", "area": 5000.0,
                   "variant": var, "iou": iou, "boundary_iou": biou}
            if extra:
                row.update(extra)
            rows.append(row)
    return pd.DataFrame(rows)


A1 = {"click_1": (0.60, 0.48), "click_3": (0.84, 0.70), "click_5": (0.88, 0.75),
      "box_only": (0.83, 0.68), "box_plus_1click": (0.86, 0.72), "box_plus_2clicks": (0.88, 0.74)}
A2 = {"single_mask": (0.60, 0.48), "multimask_best_score": (0.60, 0.48),
      "multimask_oracle": (0.78, 0.62)}
A3T = {"box": (0.83, 0.68), "click_1": (0.60, 0.48), "click_3": (0.84, 0.70), "click_5": (0.88, 0.75)}
A3S = {"box": (0.84, 0.69), "click_1": (0.63, 0.51), "click_3": (0.85, 0.71), "click_5": (0.89, 0.76)}
A3_META_T = {"embed_mean_s": 0.573, "decoder_mean_ms": 20.5, "peak_rss_mb": 1196.0}
A3_META_S = {"embed_mean_s": 0.610, "decoder_mean_ms": 19.5, "peak_rss_mb": 1212.0}


A4_BOX = {"raw": (0.828, 0.681), "open_only": (0.828, 0.681), "close_only": (0.829, 0.688),
          "fill_holes_only": (0.834, 0.700), "largest_cc_only": (0.810, 0.665),
          "full_pipeline": (0.815, 0.682)}
A4_CLICK = {"raw": (0.838, 0.695), "open_only": (0.837, 0.694), "close_only": (0.839, 0.701),
            "fill_holes_only": (0.840, 0.707), "largest_cc_only": (0.818, 0.676),
            "full_pipeline": (0.821, 0.689)}


def _a4(both_prompts: bool = True):
    """Reproduces the real A4 shape: fill helps, largest-component hurts, full pipeline is net worse."""
    box = _ablation(A4_BOX, extra={"prompt": "box"})
    if not both_prompts:
        return box
    return pd.concat([box, _ablation(A4_CLICK, extra={"prompt": "click_3"})], ignore_index=True)


def _study_summary(n_participants=1):
    """Shape of outputs/tables/m3_user_study_summary.json, as user_study_stats writes it."""
    return {
        "n_objects_logged": 43, "participants": [f"P{i}" for i in range(1, n_participants + 1)],
        "sets": ["S3", "S4"],
        "polygon": {"n_logged": 21, "n_accepted": 21, "n_skipped": 0, "skip_rate": 0.0,
                    "time_mean_s": 20.7, "time_median_s": 17.7, "interactions_mean": 16.8,
                    "miou": 0.580, "miou_lo": 0.456, "miou_hi": 0.698,
                    "mbiou": 0.417, "mbiou_lo": 0.303, "mbiou_hi": 0.539},
        "sam": {"n_logged": 22, "n_accepted": 22, "n_skipped": 0, "skip_rate": 0.0,
                "time_mean_s": 3.3, "time_median_s": 3.3, "interactions_mean": 1.0,
                "miou": 0.702, "miou_lo": 0.612, "miou_hi": 0.795,
                "mbiou": 0.587, "mbiou_lo": 0.497, "mbiou_hi": 0.671},
        "speedup_interaction": {"value": 5.369, "lo": 3.856, "hi": 7.248},
        "sim_vs_real": {"n_sam_objects": 22, "n_matched": 22, "human_prompts_mean": 1.0,
                        "human_box_share": 0.0, "human_iou_mean": 0.702, "human_biou_mean": 0.587,
                        "sim_iou_at_budget_mean": 0.644, "sim_biou_at_budget_mean": 0.538,
                        "sim_noc_match_mean": 1.727, "sim_noc_failed": 0,
                        "human_iou_ge_sim_share": 0.591,
                        "wilcoxon_iou_human_vs_sim": {"n_pairs": 22, "p_value": 0.305}},
    }


ENV_TXT = """annotool environment report
[Python]
Python version   : 3.11.9 (C:\\venv\\Scripts\\python.exe)

[Packages]
torch               : 2.5.1+cpu
sam2                : 1.0  [commit deadbeef; https://github.com/facebookresearch/sam2.git]
cv2 (opencv-python) : 4.10.0.84

[SHA-256 of checkpoints]
checkpoints/sam2.1_hiera_tiny.pt    : 7402e0d864fa82708a20fbd15bc84245  (156.0 MB)
"""


# --------------------------------------------------------------------------- the main guard
def _values(tmp_path):
    env = tmp_path / "env.txt"
    env.write_text(ENV_TXT, encoding="utf-8")
    study = tmp_path / "study"
    study.mkdir(exist_ok=True)
    (study / "sus.csv").write_text(
        "participant_id,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,notes\n"
        "P1,5,1,5,2,4,1,4,2,5,2,\nP2,4,2,4,1,5,2,4,3,5,2,\n"
        "P3,5,2,3,2,5,2,5,1,3,2,\nP4,5,1,3,2,5,5,5,1,4,1,\n", encoding="utf-8")
    cache = tmp_path / ".pytest_cache" / "v" / "cache"
    cache.mkdir(parents=True)
    (cache / "nodeids").write_text(json.dumps([f"tests/test_x.py::t{i}" for i in range(161)]),
                                   encoding="utf-8")
    return build_m3_values(
        df=_per_instance(), embed=pd.DataFrame({"image_id": [0, 1, 2], "embed_s": [0.8, 0.7, 0.9]}),
        meta={"machine": {"processor": "Test_CPU", "logical_cpus": 8, "platform": "Windows-11"},
              "seed": 42, "boundary_dilation_ratio": 0.02, "feed_logits": True,
              "postprocess_enabled": False},
        figure_info={"categories": {"easiest": [{"category": "bus", "n": 15, "miou": 0.94}],
                                    "hardest": [{"category": "chair", "n": 26, "miou": 0.77}],
                                    "n_categories_ge_min": 22}},
        timing_summary={
            "n_objects_logged": 90, "n_skipped": 0,
            "polygon": {"n": 45, "time_mean_s": 40.9, "time_std_s": 61.3, "time_median_s": 19.8,
                        "interactions_mean": 19.3, "miou": 0.61},
            "sam": {"n": 45, "time_mean_s": 4.7, "time_std_s": 2.8, "time_median_s": 3.9,
                    "interactions_mean": 1.0, "miou": 0.67},
            "speedup_median": {"value": 5.05, "lo": 3.22, "hi": 9.01},
            "speedup_median_incl_embedding": {"value": 4.53, "lo": 2.91, "hi": 7.97},
            "wilcoxon_paired_by_object": {"n_pairs": 30, "median_diff_s": 11.7, "statistic": 6.0,
                                          "p_value": 2.6e-8},
            "coco_reference_s": 79.0},
        timing_objects=pd.DataFrame({
            "annotator": ["A1", "A1", "A2", "A2", "A3", "A3"],
            "mode": ["polygon", "sam"] * 3,
            "t_interact_s": [90.0, 12.0, 50.0, 17.0, 30.0, 4.0],
            "skipped": [False] * 6}),
        sessions_dir=tmp_path / "sessions",
        ablations={"a1": _ablation(A1), "a2": _ablation(A2, extra={"score": 0.8, "chosen_idx": 1}),
                   "a3_tiny": _ablation(A3T), "a3_small": _ablation(A3S), "a4": _a4()},
        a3_meta={"tiny": A3_META_T, "small": A3_META_S},
        study_sessions=tmp_path / "study", sus_path=tmp_path / "study" / "sus.csv",
        study_summary=_study_summary(), env_path=env, root=tmp_path, **KW)


@pytest.mark.parametrize("doc", [REPORT, SLIDES], ids=["m3_final", "slides"])
def test_every_res_key_used_in_the_document_is_generated(doc, tmp_path):
    """No \\res{key} in the report or the slides may print as a red [key]."""
    if not doc.exists():
        pytest.skip(f"{doc.name} is not included in this repository")
    values = _values(tmp_path)
    used = set(RES_RE.findall(doc.read_text(encoding="utf-8")))
    assert used, f"no \\res{{...}} keys found in {doc.name}"
    missing = sorted(used - set(values))
    assert not missing, f"{doc.name} uses keys that are never generated: {missing}"


def test_report_and_slides_quote_the_same_generated_values(tmp_path):
    """The talk must not drift from the paper: both read the same macro file."""
    if not SLIDES.exists():
        pytest.skip("slides.tex is not included in this repository")
    assert "report/generated/m3_numbers.tex" in SLIDES.read_text(encoding="utf-8").replace("../", "")
    assert "generated/m3_numbers.tex" in REPORT.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- per-ablation checks
def test_a1_describes_the_prompt_ordering_from_the_data():
    v = a1_numbers(_ablation(A1))
    assert v["a1Box"] == "0.830" and v["a1BoxClick1"] == "0.860"
    assert "worth far more than a single click" in v["a1Desc"]
    assert "diminish" in v["a1Desc"]


def test_a2_labels_the_oracle_as_an_upper_bound():
    v = a2_numbers(_ablation(A2, extra={"score": 0.8, "chosen_idx": 1}))
    assert v["a2OracleGain"] == "+0.180"
    assert "upper bound" in v["a2Desc"] and "not a deployable" in v["a2Desc"]


def test_a3_keeps_tiny_when_the_gain_is_inside_the_noise():
    v = a3_numbers(_ablation(A3T), _ablation(A3S), A3_META_T, A3_META_S)
    assert v["a3MeanGain"].startswith("+0.0")
    assert "keep" in v["a3Desc"] and "Hiera-Tiny" in v["a3Desc"]


def test_a4_reports_the_negative_result_honestly():
    """Hole filling helps; the full pipeline must never be described as an improvement."""
    v = a4_numbers(_a4(both_prompts=False))
    assert v["a4FillIou"].startswith("+"), "hole filling should improve mIoU"
    assert v["a4FullIou"].startswith("-"), "full pipeline should lower mIoU"
    assert v["a4LccIou"].startswith("-"), "largest-component should lower mIoU"
    assert "lowers" in v["a4Desc"] and "negative result" in v["a4Desc"]
    assert "hole filling" in v["a4Helps"]


def test_a4_flips_its_wording_if_the_pipeline_ever_helps():
    """The sentence is derived, not hard-coded: better data must change the reported sign."""
    good = {"raw": (0.80, 0.65), "open_only": (0.81, 0.66), "close_only": (0.81, 0.66),
            "fill_holes_only": (0.82, 0.67), "largest_cc_only": (0.81, 0.66),
            "full_pipeline": (0.83, 0.68)}
    v = a4_numbers(_ablation(good, extra={"prompt": "box"}))
    assert v["a4FullIou"].startswith("+")
    assert "largest component" in v["a4Helps"]


# --------------------------------------------------------------------------- boundary / category
def test_boundary_numbers_report_the_gap_to_mask_iou():
    v = boundary_numbers(_per_instance(), 2.0)
    assert v["mbiouSamBox"] == "0.700" and v["miouSamBoxPct85"] == "100.0"
    assert "lower than mask IoU" in v["boundaryDesc"]
    assert "band of 2\\%" in v["boundaryDesc"]


def test_boundary_numbers_tolerate_a_phase2_table_without_boundary_iou():
    assert boundary_numbers(_per_instance().drop(columns=["boundary_iou"]), 2.0) == {}
    assert boundary_numbers(None, 2.0) == {}


def test_category_numbers_use_the_generated_selection():
    v = category_numbers({"categories": {"easiest": [{"category": "bus", "n": 15, "miou": 0.94}],
                                         "hardest": [{"category": "dining table", "n": 21, "miou": 0.70}],
                                         "n_categories_ge_min": 22}})
    assert r"\emph{bus} (0.940)" == v["catEasiest"]
    assert r"\emph{dining table}" in v["catHardest"]      # escaped, space preserved
    assert v["nCategoriesPlotted"] == "22"
    assert category_numbers(None) == {}


# --------------------------------------------------------------------------- study status
def test_study_status_never_invents_participants(tmp_path):
    v = study_numbers(tmp_path / "nope", tmp_path / "nope" / "sus.csv")
    assert v["nStudyParticipants"] == "0" and v["nStudyObjects"] == "0"
    assert "Not yet collected" in v["studyStatus"]
    assert "no completed SUS" in v["studyStatus"]
    assert "simulated" in v["studyStatus"]


def test_study_status_counts_real_sessions(tmp_path):
    from annotool.data.coco_io import mask_to_rle
    from annotool.tool.session_log import SessionLogger
    sess = tmp_path / "study"
    sess.mkdir()
    m = np.zeros((4, 4), bool)
    m[1:3, 1:3] = True
    for p, mode, task_set in [("P1", "polygon", "S3"), ("P1", "sam", "S4"),
                              ("P2", "sam", "S3"), ("P3", "polygon", "S4")]:
        with SessionLogger(sess / f"{p}_{mode}_{task_set}.jsonl") as log:
            log.write({"mode": mode, "annotator": p, "set": task_set, "ann_id": 1, "image_id": 1,
                       "category_id": 1, "skipped": False, "rle": mask_to_rle(m)})
    v = study_numbers(sess, sess / "sus.csv")
    assert v["nStudyParticipants"] == "3"
    assert v["nStudyObjects"] == "4"
    # the session target is met but no questionnaires came back: say exactly that, and do not
    # let the missing SUS cast doubt on the timing results
    assert "Sessions complete; questionnaires outstanding" in v["studyStatus"]
    assert "No SUS responses" in v["studyStatus"]
    assert "unaffected" in v["studyStatus"]


def test_four_participants_are_reported_as_perfectly_counterbalanced(tmp_path):
    from annotool.data.coco_io import mask_to_rle
    from annotool.tool.session_log import SessionLogger
    sess = tmp_path / "study"
    sess.mkdir()
    m = np.zeros((4, 4), bool)
    m[1:3, 1:3] = True
    for p, mode, task_set in [("P1", "polygon", "S3"), ("P2", "sam", "S3"),
                              ("P3", "polygon", "S4"), ("P4", "sam", "S4")]:
        with SessionLogger(sess / f"{p}_{mode}_{task_set}.jsonl") as log:
            log.write({"mode": mode, "annotator": p, "set": task_set, "ann_id": 1, "image_id": 1,
                       "category_id": 1, "skipped": False, "rle": mask_to_rle(m)})
    v = study_numbers(sess, sess / "sus.csv")
    assert v["nStudyParticipants"] == "4"
    assert "perfectly counterbalanced" in v["studyStatus"]


def test_study_status_reports_measured_values_and_flags_the_shortfall(tmp_path):
    """A partially collected study is reported as such -- neither complete nor absent."""
    v = study_numbers(tmp_path / "none", tmp_path / "none" / "sus.csv", _study_summary())
    assert v["studySpeedup"] == "5.37" and v["studySpeedupCI"] == "[3.86, 7.25]"
    assert v["timeStudyManualMedian"] == "17.7" and v["timeStudyToolMedian"] == "3.3"
    assert v["miouStudyToolCI"] == "0.702 [0.612, 0.795]"
    # the sim-vs-real sentence must say which side came out ahead, from the data
    assert "above it" in v["svrDesc"]            # fixture: human 0.702 > simulator 0.644
    assert "not flattered by the comparison" in v["svrDesc"]
    # ... but with no session logs on disk the status must still not claim participants
    assert v["nStudyParticipants"] == "0" and "Not yet collected" in v["studyStatus"]


def test_sim_vs_real_sentence_follows_whichever_side_wins(tmp_path):
    """The comparison is derived, not asserted: flipping the data must flip the wording."""
    worse = _study_summary()
    worse["sim_vs_real"] = dict(worse["sim_vs_real"], human_iou_mean=0.788,
                                sim_iou_at_budget_mean=0.817, human_prompts_mean=2.50,
                                sim_noc_match_mean=2.55, human_iou_ge_sim_share=0.50)
    v = study_numbers(tmp_path / "none", tmp_path / "none" / "sus.csv", worse)
    assert "below it" in v["svrDesc"]
    # 2.55 simulated clicks vs 2.50 human prompts -> neither is worth more
    assert "about the same" in v["svrDesc"]

    ahead = _study_summary()
    ahead["sim_vs_real"] = dict(ahead["sim_vs_real"], human_iou_mean=0.80,
                                sim_iou_at_budget_mean=0.60, human_prompts_mean=1.0,
                                sim_noc_match_mean=4.0)
    v = study_numbers(tmp_path / "none", tmp_path / "none" / "sus.csv", ahead)
    assert "above it" in v["svrDesc"]
    assert "human prompt is worth more" in v["svrDesc"]


def test_study_status_is_complete_only_with_participants_and_sus(tmp_path):
    from annotool.data.coco_io import mask_to_rle
    from annotool.tool.session_log import SessionLogger
    sess = tmp_path / "study"
    sess.mkdir()
    m = np.zeros((4, 4), bool)
    m[1:3, 1:3] = True
    for p, mode, task_set in [("P1", "polygon", "S3"), ("P2", "sam", "S3"), ("P3", "polygon", "S4")]:
        with SessionLogger(sess / f"{p}_{mode}_{task_set}.jsonl") as log:
            log.write({"mode": mode, "annotator": p, "set": task_set, "ann_id": 1, "image_id": 1,
                       "category_id": 1, "skipped": False, "rle": mask_to_rle(m)})
    sus = sess / "sus.csv"
    sus.write_text("participant_id,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,notes\n"
                   "P1,5,2,4,1,4,2,5,2,4,2,\nP2,4,2,4,2,4,2,4,2,4,2,\nP3,5,1,5,1,5,1,5,1,5,1,\n",
                   encoding="utf-8")
    v = study_numbers(sess, sus, _study_summary(n_participants=3))
    assert v["nSus"] == "3"
    assert "Collected" in v["studyStatus"] and "Partially" not in v["studyStatus"]


def test_practice_rows_are_excluded_from_the_study_count(tmp_path):
    from annotool.data.coco_io import mask_to_rle
    from annotool.tool.session_log import SessionLogger
    sess = tmp_path / "study"
    sess.mkdir()
    m = np.zeros((4, 4), bool)
    m[1:3, 1:3] = True
    with SessionLogger(sess / "P1_polygon_practice.jsonl") as log:
        log.write({"mode": "polygon", "annotator": "P1", "set": "practice", "ann_id": 1,
                   "image_id": 1, "category_id": 1, "skipped": False, "rle": mask_to_rle(m)})
    v = study_numbers(sess, sess / "sus.csv")
    assert v["nStudyObjects"] == "0", "practice objects must never be pooled into the M3 study"
