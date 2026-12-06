import json
import re

import numpy as np
import pandas as pd

from annotool.config import ROOT
from annotool.data.coco_io import mask_to_rle
from annotool.eval.report_numbers import build_values, mvp_numbers, timing_numbers, write_macros
from annotool.tool.session_log import SessionLogger

REPORT = ROOT / "report" / "m2_progress.tex"
KW = dict(report_k=[1, 3, 5], thresholds=[0.85, 0.90], n_boot=100, seed=0, coco_ref=79.0, split="test")


def _per_instance(n_images=3):
    rows = []
    for img in range(n_images):
        for j in range(2):
            ann = img * 10 + j
            base = {"image_id": img, "ann_id": ann, "category": "traffic light" if j else "dog", "area": 5000.0,
                    "size_bucket": "large" if j else "medium"}
            rows.append({**base, "method": "grabcut", "k": 0, "iou": 0.5 + 0.01 * j, "latency_s": 1.0, "ok": True})
            rows.append({**base, "method": "sam_box", "k": 0, "iou": 0.85, "latency_s": 0.05, "ok": True})
            curve = [0.7, 0.8, 0.88, 0.91, 0.92] if j else [0.3, 0.4, 0.45, 0.5, 0.6]
            for k, v in enumerate(curve, start=1):
                rows.append({**base, "method": "sam_clicks", "k": k, "iou": v, "latency_s": 0.05, "ok": True})
    return pd.DataFrame(rows)


TIMING_SUMMARY = {
    "n_objects_logged": 32, "n_skipped": 2,
    "polygon": {"n": 15, "time_mean_s": 60.0, "time_std_s": 10.0, "time_median_s": 58.0,
                "interactions_mean": 25.0, "miou": 0.82},
    "sam": {"n": 15, "time_mean_s": 15.0, "time_std_s": 5.0, "time_median_s": 14.5,
            "interactions_mean": 2.5, "miou": 0.80},
    "speedup_median": {"value": 4.0, "lo": 3.1, "hi": 5.2},
    "speedup_median_incl_embedding": {"value": 3.2, "lo": 2.5, "hi": 4.1},
    "wilcoxon_paired_by_object": {"n_pairs": 30, "median_diff_s": 42.0, "statistic": 3.0, "p_value": 1.2e-5},
    "coco_reference_s": 79.0,
}
TIMING_OBJECTS = pd.DataFrame({
    "annotator": ["A1", "A1", "A2", "A2"], "mode": ["polygon", "sam", "polygon", "sam"],
    "t_interact_s": [90.0, 12.0, 50.0, 17.0], "skipped": [False, False, False, False],
})


def _sessions(tmp_path):
    m = np.zeros((4, 4), bool)
    m[1:3, 1:3] = True
    with SessionLogger(tmp_path / "A1_sam_S1.jsonl") as log:
        log.write({"mode": "sam", "ann_id": 1, "image_id": 1, "category_id": 1, "skipped": False, "rle": mask_to_rle(m)})
    (tmp_path / "A1_sam_S1_results.json").write_text(json.dumps([{"image_id": 1}]))
    return tmp_path


def test_every_res_key_used_in_the_report_is_generated(tmp_path):
    df = _per_instance()
    embed = pd.DataFrame({"image_id": [0, 1, 2], "embed_s": [3.0, 4.0, 5.0]})
    meta = {"machine": {"processor": "Test_CPU", "logical_cpus": 8, "platform": "Windows-11"}}
    values = build_values(df, embed, meta, TIMING_SUMMARY, TIMING_OBJECTS, _sessions(tmp_path), **KW)
    used = set(re.findall(r"\\res\{([A-Za-z0-9]+)\}", REPORT.read_text(encoding="utf-8")))
    assert used, "no \\res{...} keys found in the report"
    assert not used - set(values), f"keys used in the report but never generated: {sorted(used - set(values))}"
    assert values["machineDesc"].startswith(r"Test\_CPU")          # escaped for LaTeX


def test_generated_sentences_follow_the_data():
    v = build_values(_per_instance(), None, None, TIMING_SUMMARY, TIMING_OBJECTS, ROOT / "no_such_dir", **KW)
    assert "scores higher than" in v["checkBoxVsClick"]             # box 0.85 > 1 click 0.5
    assert "improves on GrabCut" in v["checkSamVsGrabcut"]
    assert "never decreases" in v["checkMonotone"]
    assert v["speedupPhrase"] == r"4.00$\times$ faster"
    assert v["nof90"] == "3" and v["miouClick3"] == "0.665"
    assert r"\emph{traffic light}" in v["qualGainDesc"] + v["qualTypicalDesc"] + v["qualFailureDesc"]


def test_slower_tool_and_contrary_checks_are_reported_honestly():
    df = _per_instance()
    df.loc[df["method"] == "sam_box", "iou"] = 0.2                   # worse than 1 click and GrabCut
    summary = dict(TIMING_SUMMARY, speedup_median={"value": 0.8, "lo": 0.6, "hi": 1.0})
    v = build_values(df, None, None, summary, None, ROOT / "no_such_dir", **KW)
    assert "does not score higher" in v["checkBoxVsClick"]
    assert "does not improve on GrabCut" in v["checkSamVsGrabcut"]
    assert v["speedupPhrase"] == r"1.25$\times$ slower"


def test_mvp_status(tmp_path):
    empty = mvp_numbers(None, tmp_path / "none", None, "test")
    assert empty["mvpOverall"] == "not yet reached" and empty["mvpEval"].startswith("not yet ($n$ = 0")
    full = mvp_numbers(_per_instance(n_images=100), _sessions(tmp_path), TIMING_SUMMARY, "test")
    assert full["mvpOverall"] == "reached"
    assert full["mvpEval"] == "yes ($n$ = 100 test images)"
    assert mvp_numbers(_per_instance(n_images=100), tmp_path, TIMING_SUMMARY, "dev")["mvpEval"].startswith("not yet")


def test_timing_numbers_without_summary_and_wilcoxon_fallback():
    assert timing_numbers(None, None) == {}
    v = timing_numbers(dict(TIMING_SUMMARY, wilcoxon_paired_by_object={"n_pairs": 1}), None)
    assert "too few" in v["wilcoxonSentence"]


def test_write_macros(tmp_path):
    out = write_macros({"nImages": "350", "miouSamBoxCI": "0.812 [0.80, 0.83]"}, tmp_path / "g" / "m2_numbers.tex")
    text = out.read_text(encoding="utf-8")
    assert r"\expandafter\def\csname res@nImages\endcsname{350}" in text
    try:
        write_macros({"bad_key": "1"}, tmp_path / "x.tex")
        raise AssertionError("invalid key accepted")
    except ValueError:
        pass
