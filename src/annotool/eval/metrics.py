"""Evaluation metrics. See docs/evaluation_protocol.md for definitions.

Phase 1: iou, interior_point / first_click_point, size_bucket, summarize.
Phase 2: noc, iou_at_k, bootstrap_ci, bootstrap_ratio_ci.
Phase 3: mask_to_boundary, boundary_iou (Boundary IoU, Cheng et al., CVPR 2021).
"""
from __future__ import annotations

import math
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


# --------------------------------------------------------------------------- Phase 2
def noc(ious: Sequence[float], threshold: float, max_clicks: int | None = None) -> tuple[int, bool]:
    """Number of Clicks to reach `threshold`.

    `ious[k-1]` is the IoU after k clicks. Returns (noc, failed): if the threshold is never
    reached within `max_clicks` (default len(ious)), noc = max_clicks and failed = True.
    """
    cap = int(max_clicks if max_clicks is not None else len(ious))
    for k, v in enumerate(list(ious)[:cap], start=1):
        if v >= threshold:
            return k, False
    return cap, True


def iou_at_k(ious: Sequence[float], k: int) -> float:
    """IoU after k clicks; if the curve is shorter, the last value is carried forward."""
    if not len(ious):
        raise ValueError("empty IoU curve")
    return float(ious[min(k, len(ious)) - 1])


def bootstrap_ci(
    values: Sequence[float],
    groups: Sequence | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Mean of `values` with a percentile bootstrap CI.

    If `groups` is given (e.g. image ids), whole groups are resampled (cluster bootstrap),
    which respects the correlation between instances of the same image.
    Returns (mean, low, high).
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(v.mean())
    if v.size == 1 or n_boot <= 0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, v.size, size=(n_boot, v.size))
        boots = v[idx].mean(axis=1)
    else:
        g = pd.Series(v).groupby(np.asarray(groups))
        sums, counts = g.sum().to_numpy(), g.count().to_numpy()
        idx = rng.integers(0, sums.size, size=(n_boot, sums.size))
        boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return mean, float(lo), float(hi)


def bootstrap_ratio_ci(
    numerator: Sequence[float],
    denominator: Sequence[float],
    stat=np.median,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """stat(numerator) / stat(denominator) with an independent-resampling percentile CI.

    Used for the annotation speed-up: median(manual time) / median(tool time).
    """
    a = np.asarray(numerator, dtype=float)
    b = np.asarray(denominator, dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(stat(a) / stat(b))
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(n_boot, a.size))
    ib = rng.integers(0, b.size, size=(n_boot, b.size))
    boots = stat(a[ia], axis=1) / stat(b[ib], axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


# --------------------------------------------------------------------------- Phase 3
DEFAULT_DILATION_RATIO = 0.02  # Boundary IoU band width as a fraction of the image diagonal


def boundary_width(shape: tuple[int, int], dilation_ratio: float = DEFAULT_DILATION_RATIO) -> int:
    """Boundary band width d in pixels: max(1, round(dilation_ratio * image diagonal))."""
    h, w = int(shape[0]), int(shape[1])
    return max(1, int(round(dilation_ratio * math.hypot(h, w))))


def mask_to_boundary(mask: np.ndarray, dilation_ratio: float = DEFAULT_DILATION_RATIO) -> np.ndarray:
    """Thin interior boundary band of a binary mask (Cheng et al., CVPR 2021).

    A pixel belongs to the band if it is inside the mask and at most d pixels (Euclidean) away from
    the background, where d = boundary_width(mask.shape, dilation_ratio). The mask is padded with a
    1-pixel zero border first, so object pixels that touch the image border count as boundary
    pixels. Distances come from cv2.distanceTransform (DIST_L2, exact), which measures the band
    width with a true Euclidean disk of radius d.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {m.shape}")
    d = boundary_width(m.shape, dilation_ratio)
    padded = cv2.copyMakeBorder(m.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    band = (padded > 0) & (dist <= d)
    return band[1:-1, 1:-1].astype(bool)


def boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = DEFAULT_DILATION_RATIO) -> float:
    """Boundary IoU: IoU of the two boundary bands (1.0 if both bands are empty, like iou())."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {gt.shape}")
    return iou(mask_to_boundary(pred, dilation_ratio), mask_to_boundary(gt, dilation_ratio))
