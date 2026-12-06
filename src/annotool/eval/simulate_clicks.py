"""Simulated annotator ("robot clicker") following the RITM / SAM interactive protocol.

Click 1 : deepest interior point of the GT mask (positive) -- identical to metrics.first_click_point.
Click k : FN = G \\ P, FP = P \\ G; the error region whose (zero-padded) distance transform has the
          larger maximum wins; click at that argmax, positive for FN, negative for FP.
SAM 2   : click 1 uses multimask output and keeps the highest-scoring candidate; later clicks pass all
          clicks so far + the previous best low-res logits as `mask_input`, single-mask output.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from annotool.eval.metrics import iou


def _padded_dt(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def next_click(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int] | None:
    """(x, y, label) of the next simulated click, or None if the prediction is perfect."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    fn = gt & ~pred
    fp = pred & ~gt
    if not fn.any() and not fp.any():
        return None
    d_fn = _padded_dt(fn) if fn.any() else None
    d_fp = _padded_dt(fp) if fp.any() else None
    m_fn = float(d_fn.max()) if d_fn is not None else -1.0
    m_fp = float(d_fp.max()) if d_fp is not None else -1.0
    if m_fn >= m_fp:
        dist, label = d_fn, 1
    else:
        dist, label = d_fp, 0
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x), int(y), label


@dataclass
class ClickRun:
    ious: list[float] = field(default_factory=list)       # IoU after click k (index k-1)
    latencies: list[float] = field(default_factory=list)  # decoder seconds per click (0 if skipped)
    points: list[tuple[int, int]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    final_mask: np.ndarray | None = None
    masks_at: dict[int, np.ndarray] = field(default_factory=dict)  # optional snapshots


def run_clicks(
    session,
    gt: np.ndarray,
    max_clicks: int = 20,
    feed_logits: bool = True,
    keep_masks_at: tuple[int, ...] = (),
) -> ClickRun:
    """Simulate up to `max_clicks` clicks on the image currently set in `session` (SamSession).

    If the prediction becomes perfect, the remaining entries repeat the last IoU (no more clicks).
    """
    gt = np.asarray(gt, dtype=bool)
    run = ClickRun()
    pred = np.zeros_like(gt)
    prev_logits = None
    for k in range(1, max_clicks + 1):
        click = next_click(pred, gt)
        if click is None:
            run.ious.append(run.ious[-1] if run.ious else 1.0)
            run.latencies.append(0.0)
        else:
            x, y, label = click
            run.points.append((x, y))
            run.labels.append(label)
            if k == 1:
                p = session.predict(points=run.points, labels=run.labels, multimask=True)
                best = p.best
            else:
                p = session.predict(points=run.points, labels=run.labels,
                                    mask_input=prev_logits if feed_logits else None, multimask=False)
                best = 0
            pred = p.masks[best]
            prev_logits = p.logits[best]
            run.ious.append(iou(pred, gt))
            run.latencies.append(p.seconds)
        if k in keep_masks_at:
            run.masks_at[k] = pred.copy()
    run.final_mask = pred
    return run
