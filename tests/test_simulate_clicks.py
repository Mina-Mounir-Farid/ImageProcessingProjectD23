from dataclasses import dataclass

import numpy as np
import pytest

from annotool.eval.metrics import first_click_point
from annotool.eval.simulate_clicks import next_click, run_clicks


def _square(h=40, w=40, y0=10, y1=30, x0=10, x1=30):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_first_click_matches_first_click_point():
    gt = _square()
    x, y, label = next_click(np.zeros_like(gt), gt)
    assert label == 1
    assert (x, y) == first_click_point(gt)


def test_perfect_prediction_returns_none():
    gt = _square()
    assert next_click(gt.copy(), gt) is None


def test_false_negative_gives_positive_click_inside_fn():
    gt = _square()
    pred = _square(x1=20)  # right half missing
    x, y, label = next_click(pred, gt)
    assert label == 1 and gt[y, x] and not pred[y, x]


def test_false_positive_gives_negative_click_inside_fp():
    gt = _square(x1=20)
    pred = _square()       # right half is false positive
    x, y, label = next_click(pred, gt)
    assert label == 0 and pred[y, x] and not gt[y, x]


@dataclass
class _FakePred:
    masks: np.ndarray
    scores: np.ndarray
    logits: np.ndarray
    seconds: float = 0.001

    @property
    def best(self):
        return int(np.argmax(self.scores))


class _FakeSession:
    """1 click -> left half of GT, >= 2 clicks -> full GT. Records the calls."""

    def __init__(self, gt):
        self.gt, self.calls = gt, []

    def predict(self, points=None, labels=None, box=None, mask_input=None, multimask=True):
        self.calls.append({"n": len(points), "mask_input": mask_input is not None, "multimask": multimask})
        if len(points) == 1:
            m = self.gt.copy()
            m[:, 20:] = False
        else:
            m = self.gt.copy()
        n = 3 if multimask else 1
        return _FakePred(np.stack([m] * n), np.linspace(0.5, 0.9, n), np.zeros((n, 256, 256), np.float32))


def test_run_clicks_curve_and_protocol():
    gt = _square()
    sess = _FakeSession(gt)
    run = run_clicks(sess, gt, max_clicks=5, keep_masks_at=(1, 3))
    assert len(run.ious) == 5 and len(run.latencies) == 5
    assert run.ious[0] == pytest.approx(0.5)
    assert run.ious[1:] == [1.0] * 4             # perfect after click 2, then carried forward
    assert len(run.points) == 2                  # no clicks once perfect
    assert sess.calls[0]["multimask"] and not sess.calls[0]["mask_input"]
    assert not sess.calls[1]["multimask"] and sess.calls[1]["mask_input"]
    assert set(run.masks_at) == {1, 3}


def test_run_clicks_without_logit_feedback():
    gt = _square()
    sess = _FakeSession(gt)
    run_clicks(sess, gt, max_clicks=2, feed_logits=False)
    assert not sess.calls[1]["mask_input"]
