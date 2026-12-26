"""Tests for the Phase 3 user-study infrastructure (task file, SUS scoring, analysis pipeline)."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from annotool.config import ROOT, load_config
from annotool.data.coco_io import CocoSubset, mask_to_rle
from annotool.data.make_study_tasks import build_study_doc, counterbalanced_schedule, schedule_balance
from annotool.eval.user_study_stats import SUS_HEADER, load_study_sessions, load_sus, run, sim_vs_real, sus_score
from annotool.tool.annotate import load_tasks

STUDY = ROOT / "data/subset/study_tasks.json"
PILOT = ROOT / "data/subset/timing_tasks.json"


def _load(p):
    if not p.exists():
        pytest.skip(f"{p} not generated")
    return json.loads(p.read_text())


def _imgs(doc, names):
    return {int(x["image_id"]) for n in names for x in doc["sets"].get(n, [])}


# ------------------------------------------------------------------ task file
def test_study_tasks_disjoint_from_pilot_and_internally():
    study, pilot = _load(STUDY), _load(PILOT)
    assert set(study["sets"]) == {"practice", "S3", "S4"}
    pilot_all = _imgs(pilot, ["practice", "S1", "S2"])
    for name in ("practice", "S3", "S4"):
        assert not _imgs(study, [name]) & pilot_all, name
    p, s3, s4 = (_imgs(study, [n]) for n in ("practice", "S3", "S4"))
    assert not s3 & s4 and not p & s3 and not p & s4
    assert set(study["excluded_images"]) == pilot_all  # practice of the pilot excluded too
    # unique objects, no duplicate ann_id inside a set
    for name, items in study["sets"].items():
        ids = [x["ann_id"] for x in items]
        assert len(ids) == len(set(ids)), name


def test_study_tasks_splits_sizes_and_balance():
    study = _load(STUDY)
    subset = CocoSubset(load_config())
    assert _imgs(study, ["practice"]) <= set(subset.splits["dev"])
    assert _imgs(study, ["S3", "S4"]) <= set(subset.splits["test"])
    summ = study["set_summary"]
    assert summ["practice"]["n_images"] == 3 and summ["practice"]["n_objects"] == 5
    assert summ["S3"]["n_images"] == summ["S4"]["n_images"]
    assert abs(summ["S3"]["n_objects"] - summ["S4"]["n_objects"]) <= 2
    assert abs(summ["S3"]["n_medium"] - summ["S4"]["n_medium"]) <= 2
    assert abs(summ["S3"]["n_large"] - summ["S4"]["n_large"]) <= 2
    for n in ("S3", "S4"):
        assert summ[n]["n_medium"] + summ[n]["n_large"] == summ[n]["n_objects"]
        assert 15 <= summ[n]["n_objects"] <= 24


def test_study_tasks_schema_matches_pilot_and_loads_in_annotate():
    study, pilot = _load(STUDY), _load(PILOT)
    required = set(pilot["sets"]["S1"][0])
    cfg = load_config()
    for name in ("practice", "S3", "S4"):
        tasks = load_tasks(cfg, str(STUDY), name)
        assert tasks == study["sets"][name] and len(tasks) > 0
        for t in tasks:
            assert required <= set(t)
            assert len(t["target_xy"]) == 2


def test_study_tasks_deterministic():
    """The object sets depend only on the seed, never on how many participants are scheduled."""
    b = _load(STUDY)
    participants = list(b["schedule"])
    a = build_study_doc(CocoSubset(load_config()), seed=43, participants=participants)
    assert a["sets"] == b["sets"] and a["schedule"] == b["schedule"]
    # dropping a participant must not reshuffle the objects anyone has already annotated
    fewer = build_study_doc(CocoSubset(load_config()), seed=43, participants=participants[:3])
    assert fewer["sets"] == b["sets"]


def test_schedule_counterbalanced():
    study = _load(STUDY)
    sched = study["schedule"]
    # the team runs four participants: the only perfectly balanced size (see docs/user_study_protocol.md)
    assert list(sched) == ["P1", "P2", "P3", "P4"]
    for steps in sched.values():
        assert steps[:2] == [["practice", "polygon"], ["practice", "sam"]]
        timed = steps[2:]
        assert {s for s, _ in timed} == {"S3", "S4"}
        assert {m for _, m in timed} == {"polygon", "sam"}
    assert sched == counterbalanced_schedule(list(sched), ("S3", "S4"))
    bal = schedule_balance(sched, ("S3", "S4"))
    assert bal["n=4"]["perfectly_balanced"]
    assert set(bal["n=4"]["cells"].values()) == {2}, "each (set x mode) cell covered exactly twice"
    assert bal["n=4"]["start_manual"] == bal["n=4"]["start_tool"] == 2, "order must be balanced too"
    # a smaller run is still usable, just not perfectly balanced
    assert max(bal["n=3"]["cells"].values()) - min(bal["n=3"]["cells"].values()) <= 1


def test_sus_template_stays_an_empty_template():
    """The template is the blank form; responses belong in sus.csv, never in the template."""
    tpl = ROOT / "outputs/study_sessions/sus_template.csv"
    if tpl.exists():
        df = pd.read_csv(tpl)
        assert list(df.columns) == SUS_HEADER and len(df) == 0


def test_committed_m3_sessions_look_like_real_tool_runs():
    """Guard against fabricated participant data.

    Real M3 session logs are written only by `annotool.tool.annotate`, so every committed log must
    carry the fingerprints of an actual run: a matching COCO results export, a pseudonymous
    participant id, a task set from the study file, and per-object wall-clock timings that are
    positive and all different. A hand-written or copied log fails at least one of these.
    """
    logs = sorted((ROOT / "outputs/study_sessions").glob("*.jsonl"))
    if not logs:
        pytest.skip("no M3 sessions collected yet")

    times = []
    for p in logs:
        participant, mode, task_set = p.stem.split("_", 2)
        assert re.fullmatch(r"P\d+", participant), f"{p.name}: participant id must be pseudonymous (P1, P2, ...)"
        assert mode in ("polygon", "sam"), f"{p.name}: unknown mode {mode!r}"
        assert task_set in ("practice", "S3", "S4"), f"{p.name}: unknown task set {task_set!r}"
        assert (p.with_name(f"{p.stem}_results.json")).exists(), f"{p.name}: missing COCO results export"

        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows, f"{p.name}: empty session log"
        for r in rows:
            assert r["annotator"] == participant and r["mode"] == mode and r["set"] == task_set
            assert r.get("skipped") or r.get("rle"), f"{p.name}: accepted object without a mask"
            assert float(r["t_interact_s"]) > 0, f"{p.name}: non-positive interaction time"
        if task_set != "practice":
            times += [float(r["t_interact_s"]) for r in rows]

    # genuine human timings are continuous; duplicated values across a whole study are a red flag
    assert len(set(times)) == len(times), "duplicate per-object timings across M3 sessions"


def test_no_m3_study_table_without_sessions():
    """The analysis must not leave stale study tables behind when no sessions exist."""
    if list((ROOT / "outputs/study_sessions").glob("*.jsonl")):
        pytest.skip("sessions exist; the tables are expected")
    assert not (ROOT / "outputs/tables/m3_user_study.csv").exists()


def test_pipeline_demo_artifacts_are_labelled_as_a_dry_run():
    """outputs/study_sessions/pipeline_demo/ must never be mistakable for participant data."""
    demo = ROOT / "outputs/study_sessions/pipeline_demo"
    if not demo.exists():
        pytest.skip("no pipeline dry-run artifacts")
    assert not list(demo.glob("*.jsonl")), "the dry run must not contain session logs"
    for f in demo.iterdir():
        assert "pipeline_demo" in f.name, f"{f.name} is not marked as a dry-run artifact"


# ------------------------------------------------------------------ SUS
@pytest.mark.parametrize("answers,expected", [
    ([5] * 10, 50.0),          # Brooke: agreeing with negative items lowers the score
    ([1] * 10, 50.0),
    ([3] * 10, 50.0),
    ([5, 1] * 5, 100.0),
    ([1, 5] * 5, 0.0),
    ([4, 2, 4, 2, 4, 2, 4, 2, 4, 2], 75.0),
])
def test_sus_score(answers, expected):
    assert sus_score(answers) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [[5] * 9, [0] + [3] * 9, [6] + [3] * 9, [2.5] + [3] * 9, ["x"] + [3] * 9,
                                 [None] + [3] * 9])
def test_sus_invalid_raises(bad):
    with pytest.raises(ValueError):
        sus_score(bad)


def test_load_sus_absent_empty_and_filled(tmp_path):
    assert load_sus(tmp_path / "missing.csv") is None
    empty = tmp_path / "empty.csv"
    empty.write_text(",".join(SUS_HEADER) + "\n")
    assert load_sus(empty) is None
    filled = tmp_path / "sus.csv"
    filled.write_text(",".join(SUS_HEADER) + "\nT1,5,1,5,1,5,1,5,1,5,1,\nT2,3,3,3,3,3,3,3,3,3,3,ok\n")
    df = load_sus(filled)
    assert df["sus"].tolist() == [100.0, 50.0]


# ------------------------------------------------------------------ analysis pipeline
def _write_session(d: Path, participant, mode, task_set, tasks, subset, times, skip_last=False):
    lines, results = [], []
    for i, (img, ann) in enumerate(tasks):
        skipped = skip_last and i == len(tasks) - 1
        gt = subset.gt_mask(ann)
        rec = {"annotator": participant, "mode": mode, "set": task_set, "task_index": i, "image_id": img,
               "ann_id": ann, "category_id": 1, "category": "x", "model": None,
               "image_h": gt.shape[0], "image_w": gt.shape[1],
               "t_embed_s": 0.5 if mode == "sam" else 0.0, "t_interact_s": times[i], "t_first_action_s": 0.5,
               "skipped": skipped, "n_pos": 2 if mode == "sam" else 0, "n_neg": 0, "n_box": 0,
               "n_vertices": 0 if mode == "sam" else 30, "n_undo": 0, "n_reset": 0, "n_cycle": 0,
               "n_predict": 0, "n_interactions": 2 if mode == "sam" else 30, "decoder_s": 0.0,
               "mask_area": int(gt.sum()), "rle": None if skipped else mask_to_rle(gt)}
        lines.append(json.dumps(rec))
        if not skipped:
            results.append({"image_id": img, "category_id": 1, "segmentation": rec["rle"], "score": 1.0,
                            "target_ann_id": ann})
    stem = f"{participant}_{mode}_{task_set}"
    (d / f"{stem}.jsonl").write_text("\n".join(lines) + "\n")
    (d / f"{stem}_results.json").write_text(json.dumps(results))


@pytest.fixture(scope="module")
def subset():
    return CocoSubset(load_config())


def test_pipeline_on_synthetic_sessions(tmp_path, subset):
    study = _load(STUDY)
    s3 = [(x["image_id"], x["ann_id"]) for x in study["sets"]["S3"]]
    s4 = [(x["image_id"], x["ann_id"]) for x in study["sets"]["S4"]]
    sess = tmp_path / "sessions"
    sess.mkdir()
    rng = np.random.default_rng(0)
    _write_session(sess, "T1", "polygon", "S3", s3, subset, rng.uniform(20, 40, len(s3)), skip_last=True)
    _write_session(sess, "T1", "sam", "S4", s4, subset, rng.uniform(3, 6, len(s4)))
    _write_session(sess, "T2", "sam", "S3", s3, subset, rng.uniform(3, 6, len(s3)))
    _write_session(sess, "T2", "polygon", "S4", s4, subset, rng.uniform(20, 40, len(s4)))
    _write_session(sess, "T1", "polygon", "practice", s3[:2], subset, [10, 10])
    (sess / "sus.csv").write_text(",".join(SUS_HEADER) + "\nT1,5,1,5,1,5,1,5,1,5,1,\nT2,4,2,4,2,4,2,4,2,4,2,\n")

    df, meta = load_study_sessions(sess)
    assert set(df["set"]) == {"S3", "S4"} and meta["missing_results"] == []
    out, figs = tmp_path / "tables", tmp_path / "figs"
    s = run(sess, prefix="m3_user_study", out_dir=out, fig_dir=figs, write_report=False)
    assert s is not None
    assert s["polygon"]["n_skipped"] == 1 and s["sam"]["n_skipped"] == 0
    assert s["polygon"]["miou"] == pytest.approx(1.0) and s["sam"]["mbiou"] == pytest.approx(1.0)
    assert s["speedup_interaction"]["value"] > 3
    assert s["wilcoxon_paired_by_object"]["n_pairs"] == len(s3) + len(s4) - 1
    assert "p_value" in s["wilcoxon_paired_by_object"]
    assert s["sus"]["n"] == 2 and s["sus"]["mean"] == pytest.approx(87.5)
    assert s["sim_vs_real"]["n_matched"] == s["sam"]["n_accepted"]
    for f in ("m3_user_study.csv", "m3_user_study.tex", "m3_sim_vs_real.csv", "m3_sim_vs_real.tex",
              "m3_user_study_summary.json"):
        assert (out / f).exists(), f
    assert (figs / "m3_user_study.png").exists()


def test_pipeline_without_sus_and_empty_dir(tmp_path, subset):
    empty = tmp_path / "none"
    empty.mkdir()
    assert run(empty, out_dir=tmp_path / "t", fig_dir=tmp_path / "f", write_report=False) is None
    assert not (tmp_path / "t").exists()
    study = _load(STUDY)
    s3 = [(x["image_id"], x["ann_id"]) for x in study["sets"]["S3"]]
    sess = tmp_path / "s"
    sess.mkdir()
    _write_session(sess, "T1", "polygon", "S3", s3, subset, [30.0] * len(s3))
    s = run(sess, prefix="only_manual", out_dir=tmp_path / "t2", fig_dir=tmp_path / "f2", write_report=False)
    assert s["sus"] is None and "speedup_interaction" not in s


def test_pipeline_on_real_phase2_pilot_logs(tmp_path):
    pilot_dir = ROOT / "outputs/sessions"
    if not (pilot_dir / "A1_polygon_S1.jsonl").exists():
        pytest.skip("pilot logs missing")
    s = run(pilot_dir, prefix="pilot_dry_run", out_dir=tmp_path / "t", fig_dir=tmp_path / "f", write_report=False)
    assert s["participants"] == ["A1", "A2", "A3"]
    assert s["polygon"]["n_accepted"] == 45 and s["sam"]["n_accepted"] == 45
    assert s["polygon"]["time_median_s"] == pytest.approx(19.774)
    assert s["sam"]["time_median_s"] == pytest.approx(3.914)
    assert 0 < s["sam"]["mbiou"] < s["sam"]["miou"] < 1
    assert s["sim_vs_real"]["n_matched"] == 45
    assert (tmp_path / "f" / "pilot_dry_run.png").exists()


def test_sim_vs_real_budget_and_noc():
    auto = pd.DataFrame([
        {"image_id": 1, "ann_id": 10, "method": "sam_clicks", "k": k, "iou": v, "boundary_iou": v - 0.1}
        for k, v in zip(range(1, 5), [0.5, 0.7, 0.9, 0.95])
    ] + [{"image_id": 1, "ann_id": 10, "method": "sam_box", "k": 0, "iou": 0.8, "boundary_iou": 0.6}])
    obj = pd.DataFrame([
        {"annotator": "T1", "mode": "sam", "set": "S3", "image_id": 1, "ann_id": 10, "category": "x",
         "skipped": False, "n_pos": 2, "n_neg": 0, "n_box": 0, "n_interactions": 2, "iou": 0.85,
         "boundary_iou": 0.7, "t_interact_s": 4.0},
        {"annotator": "T2", "mode": "sam", "set": "S4", "image_id": 1, "ann_id": 10, "category": "x",
         "skipped": False, "n_pos": 0, "n_neg": 0, "n_box": 1, "n_interactions": 1, "iou": 0.75,
         "boundary_iou": 0.6, "t_interact_s": 3.0},
    ])
    df, summ = sim_vs_real(obj, auto)
    assert df.loc[0, "sim_ref"] == "sam_clicks" and df.loc[0, "sim_iou_at_budget"] == pytest.approx(0.7)
    assert df.loc[0, "sim_noc_match_human_iou"] == 3
    assert df.loc[1, "sim_ref"] == "sam_box" and df.loc[1, "sim_iou_at_budget"] == pytest.approx(0.8)
    assert df.loc[1, "sim_noc_match_human_iou"] == 3
    assert summ["n_matched"] == 2
