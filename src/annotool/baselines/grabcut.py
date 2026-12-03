"""GrabCut baseline (Rother et al., 2004) initialised from a bounding box (OpenCV implementation).

Protocol (docs/evaluation_protocol.md): rectangle = GT box expanded by `pad` px and clipped to the
image (GrabCut treats everything outside the rectangle as definite background), GC_INIT_WITH_RECT,
`iters` iterations, cv2.setRNGSeed(seed); foreground = GC_FGD | GC_PR_FGD.
"""
from __future__ import annotations

import math
import time
from typing import Sequence

import cv2
import numpy as np


def grabcut_rect(box_xyxy: Sequence[float], height: int, width: int, pad: int = 5) -> tuple[int, int, int, int]:
    """Padded, clipped (x, y, w, h) rectangle that always leaves some background pixels."""
    x0 = max(int(math.floor(box_xyxy[0])) - pad, 0)
    y0 = max(int(math.floor(box_xyxy[1])) - pad, 0)
    x1 = min(int(math.ceil(box_xyxy[2])) + pad, width - 1)
    y1 = min(int(math.ceil(box_xyxy[3])) + pad, height - 1)
    if x0 == 0 and y0 == 0 and x1 >= width - 1 and y1 >= height - 1:
        # box covers the whole image: keep a 1-px frame as background so the GMMs can be initialised
        x0, y0, x1, y1 = 1, 1, width - 2, height - 2
    return x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)


def grabcut_from_box(
    image_rgb: np.ndarray,
    box_xyxy: Sequence[float],
    iters: int = 5,
    pad: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, float, bool]:
    """Run GrabCut from a box. Returns (mask bool HxW, seconds, ok).

    If OpenCV raises (degenerate colour models), the filled rectangle is returned with ok=False so
    that the failure is visible in the results instead of silently dropping the instance.
    """
    h, w = image_rgb.shape[:2]
    rect = grabcut_rect(box_xyxy, h, w, pad)
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2BGR)

    cv2.setRNGSeed(seed)
    t0 = time.perf_counter()
    try:
        cv2.grabCut(bgr, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
        out = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
        ok = True
    except cv2.error:
        x, y, rw, rh = rect
        out = np.zeros((h, w), bool)
        out[y:y + rh, x:x + rw] = True
        ok = False
    return out, time.perf_counter() - t0, ok
