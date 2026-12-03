"""Evaluation metrics (Phase 1 scope). See docs/evaluation_protocol.md for definitions."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import pandas as pd

MEDIUM_MAX_AREA = 96 * 96  # COCO convention: small < 32^2 <= medium < 96^2 <= large


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-Union of two binary masks of identical shape (1.0 if both empty)."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {gt.shape}")
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


def interior_point(mask: np.ndarray) -> tuple[int, int]:
    """(x, y) of the pixel farthest from the region boundary (distance-transform maximum).

    The mask is zero-padded so that the image border also counts as boundary.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        raise ValueError("empty mask has no interior point")
    padded = np.pad(m.astype(np.uint8), 1)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x), int(y)


def first_click_point(gt: np.ndarray) -> tuple[int, int]:
    """Simulated first click: deepest interior point of the ground-truth mask (positive)."""
    return interior_point(gt)


def size_bucket(area: float) -> str:
    return "medium" if area < MEDIUM_MAX_AREA else "large"


def summarize(df: pd.DataFrame, value_cols: Sequence[str], by: Sequence[str] | None = None) -> pd.DataFrame:
    """count / mean / std / median of `value_cols`, optionally grouped by `by`."""
    stats = ["count", "mean", "std", "median"]
    cols = list(value_cols)
    if by:
        out = df.groupby(list(by))[cols].agg(stats)
        out.columns = [f"{c}_{s}" for c, s in out.columns]
        return out.reset_index()
    agg = df[cols].agg(stats)  # index = stats, columns = value columns
    return pd.DataFrame([{f"{c}_{s}": agg.loc[s, c] for c in cols for s in stats}])
