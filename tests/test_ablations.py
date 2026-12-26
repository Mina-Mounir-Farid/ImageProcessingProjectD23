"""Unit tests for Phase 3 Ablation Studies (A1-A4) using fast synthetic masks & fake predictor."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from annotool.eval.ablations import (
    A1_VARIANTS,
    A2_VARIANTS,
    A3_VARIANTS,
    A4_VARIANTS,
    build_a1_table,
    build_a2_table,
    build_a3_table,
    build_a4_table,
    eval_a1_instance,
    eval_a2_instance,
    eval_a3_instance,
    eval_a4_instance,
    eval_tiny_all_image,
    generate_all_tables,
    model_short_name,
    peak_rss_mb,
)
from annotool.sam.predictor import Prediction


class _FakeSession:
    """Deterministic lightweight predictor for unit-testing A1-A4 without loading SAM 2."""

    def __init__(self, shape=(40, 40), embed_s=0.12):
        self.h, self.w = shape
        self.embed_s = embed_s
        self.calls: list[dict] = []

    def set_image(self, img: np.ndarray) -> float:
        self.h, self.w = img.shape[:2]
        return self.embed_s

    def _rect(self, y0, y1, x0, x1):
        m = np.zeros((self.h, self.w), dtype=bool)
        m[y0:y1, x0:x1] = True
        return m

    def predict(self, points=None, labels=None, box=None, mask_input=None, multimask=False) -> Prediction:
        self.calls.append({
            "points": list(points) if points is not None else None,
            "labels": list(labels) if labels is not None else None,
            "box": None if box is None else tuple(box),
            "has_mask_input": mask_input is not None,
            "multimask": multimask,
        })
        if multimask:
            m0 = self._rect(15, 25, 15, 25)
            m1 = self._rect(10, 30, 10, 30)
            m2 = self._rect(5, 35, 5, 35)
            masks = np.stack([m0, m1, m2], axis=0)
            scores = np.array([0.92, 0.85, 0.70], dtype=np.float32)
            logits = np.stack([np.full((4, 4), i + 1, dtype=np.float32) for i in range(3)], axis=0)
            return Prediction(masks=masks, scores=scores, logits=logits, seconds=0.02)

        n_pts = len(points) if points else 0
        if box is not None and n_pts == 0:
            m = self._rect(10, 28, 10, 30)
        elif box is not None and n_pts >= 1:
            m = self._rect(10, 30, 10, 30)
        elif n_pts >= 3:
            m = self._rect(10, 30, 10, 30)
        else:
            m = self._rect(12, 28, 12, 28)
        return Prediction(
            masks=m[None, :, :],
            scores=np.array([0.90], dtype=np.float32),
            logits=np.ones((1, 4, 4), dtype=np.float32),
            seconds=0.015,
        )


def _gt_mask(shape=(40, 40)) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[10:30, 10:30] = True
    return m


def _base(image_id=1, ann_id=101) -> dict:
    return {"image_id": image_id, "ann_id": ann_id, "category": "cup", "area": 400.0}


def test_a1_prompt_variants_and_box_logit_feeding():
    sess = _FakeSession()
    gt = _gt_mask()
    box = np.array([10, 10, 30, 30], dtype=np.float32)
    rows = eval_a1_instance(sess, gt, box, _base())

    assert [r["variant"] for r in rows] == list(A1_VARIANTS)
    by_v = {r["variant"]: r for r in rows}
    assert by_v["box_plus_1click"]["iou"] > by_v["box_only"]["iou"]
    assert by_v["box_plus_1click"]["iou"] == pytest.approx(1.0)
    assert by_v["box_plus_2clicks"]["decoder_s"] == 0.0
    box_click_calls = [c for c in sess.calls if c["box"] is not None and c["points"]]
    assert len(box_click_calls) == 1
    assert box_click_calls[0]["has_mask_input"] is True


def test_a2_multimask_oracle_beats_model_best():
    sess = _FakeSession()
    gt = _gt_mask()
    rows = eval_a2_instance(sess, gt, _base())

    assert [r["variant"] for r in rows] == list(A2_VARIANTS)
    by_v = {r["variant"]: r for r in rows}
    assert by_v["multimask_best_score"]["chosen_idx"] == 0
    assert by_v["multimask_oracle"]["chosen_idx"] == 1
    assert by_v["multimask_oracle"]["iou"] == pytest.approx(1.0)
    assert by_v["multimask_oracle"]["iou"] > by_v["multimask_best_score"]["iou"]


def test_a3_checkpoint_variants_and_latency_units():
    sess = _FakeSession()
    gt = _gt_mask()
    box = np.array([10, 10, 30, 30], dtype=np.float32)
    rows = eval_a3_instance(sess, gt, box, _base(), "sam2.1_hiera_tiny", embed_s=0.5)

    assert [r["variant"] for r in rows] == list(A3_VARIANTS)
    assert all(r["model"] == "sam2.1_hiera_tiny" for r in rows)
    assert all(r["embed_s"] == pytest.approx(0.5) for r in rows)
    assert rows[0]["decoder_ms"] == pytest.approx(15.0)
    assert model_short_name("sam2.1_hiera_tiny") == "tiny"
    assert model_short_name("sam2.1_hiera_small") == "small"
    assert peak_rss_mb() > 0


def test_a4_morphology_fixes_hole_and_speck():
    gt = _gt_mask()
    raw = gt.copy()
    raw[18:21, 18:21] = False
    # Several 1px specks outside GT so opening removes more FP than the 4 rounded square corners
    for r in range(1, 8):
        raw[r, 2] = True
    rows = eval_a4_instance(gt, {"box": raw, "click_3": raw}, _base(), kernel_size=3)

    assert len(rows) == 2 * len(A4_VARIANTS)
    box_by_v = {r["variant"]: r for r in rows if r["prompt"] == "box"}
    assert box_by_v["fill_holes_only"]["iou"] > box_by_v["raw"]["iou"]
    assert box_by_v["open_only"]["iou"] > box_by_v["raw"]["iou"]
    assert box_by_v["largest_cc_only"]["iou"] > box_by_v["raw"]["iou"]
    assert box_by_v["full_pipeline"]["iou"] > box_by_v["raw"]["iou"]
    assert box_by_v["full_pipeline"]["boundary_iou"] > box_by_v["raw"]["boundary_iou"]


def test_tiny_all_single_pass_and_tables(tmp_path: Path):
    class _FakeSubset:
        def load_image(self, image_id):
            return np.zeros((40, 40, 3), dtype=np.uint8)
        def ann_ids(self, image_id):
            return [image_id * 10 + 1]
        def ann(self, ann_id):
            return {"category_id": 1, "area": 400.0, "bbox": [10, 10, 20, 20]}
        def gt_mask(self, ann_id):
            return _gt_mask()
        def category_name(self, cat_id):
            return "cup"

    sess = _FakeSession()
    subset = _FakeSubset()
    a1, a2, a3_t, a4 = [], [], [], []
    for img_id in (1, 2):
        r1, r2, r3, r4, _ = eval_tiny_all_image(subset, sess, img_id, "sam2.1_hiera_tiny")
        a1.extend(r1)
        a2.extend(r2)
        a3_t.extend(r3)
        a4.extend(r4)

    abl_dir = tmp_path / "ablations"
    tables_dir = tmp_path / "tables"
    abl_dir.mkdir()
    pd.DataFrame(a1).to_csv(abl_dir / "a1_prompts.csv", index=False)
    pd.DataFrame(a2).to_csv(abl_dir / "a2_multimask.csv", index=False)
    pd.DataFrame(a3_t).to_csv(abl_dir / "a3_tiny.csv", index=False)
    a3_s = [{**r, "model": "sam2.1_hiera_small", "embed_s": 0.25} for r in a3_t]
    pd.DataFrame(a3_s).to_csv(abl_dir / "a3_small.csv", index=False)
    (abl_dir / "a3_tiny_meta.json").write_text(json.dumps({"embed_mean_s": 0.12, "peak_rss_mb": 420.0}))
    (abl_dir / "a3_small_meta.json").write_text(json.dumps({"embed_mean_s": 0.25, "peak_rss_mb": 560.0}))
    pd.DataFrame(a4).to_csv(abl_dir / "a4_morphology.csv", index=False)

    written = generate_all_tables(abl_dir, tables_dir, report_dir=None, n_boot=20, seed=42)
    assert len(written) == 8
    for name in ("m3_ablation_a1", "m3_ablation_a2", "m3_ablation_a3", "m3_ablation_a4"):
        assert (tables_dir / f"{name}.csv").exists()
        assert (tables_dir / f"{name}.tex").exists()
    assert len(build_a1_table(pd.DataFrame(a1), n_boot=20)) == len(A1_VARIANTS)
    assert len(build_a2_table(pd.DataFrame(a2), n_boot=20)) == len(A2_VARIANTS)
    assert len(build_a3_table(pd.DataFrame(a3_t), pd.DataFrame(a3_s), n_boot=20)) == 2 * len(A3_VARIANTS)
    assert len(build_a4_table(pd.DataFrame(a4), n_boot=20)) == 2 * len(A4_VARIANTS)
