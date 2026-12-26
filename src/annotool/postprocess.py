"""Morphological post-processing of binary segmentation masks (Phase 3, Ablation A4).

Classical binary-morphology cleanup steps, each taking a bool HxW mask and returning a bool HxW mask:
  morph_open              opening (erosion then dilation): removes tiny stray foreground specks
  morph_close             closing (dilation then erosion): seals small cracks / notches on the edge
  fill_holes              fills enclosed background holes inside the mask
  keep_largest_component  keeps only the largest connected foreground component
  postprocess_mask        applies the enabled steps in the canonical order
                          open -> close -> fill_holes -> largest_cc
Settings live in the `postprocess:` section of configs/default.yaml (PostprocessConfig.from_config).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np


def _as_bool(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {m.shape}")
    return m


def _kernel(kernel_size: int) -> np.ndarray:
    k = int(kernel_size)
    if k < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def morph_open(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Morphological opening: removes foreground specks smaller than the (k, k) elliptical kernel."""
    m = _as_bool(mask)
    if kernel_size <= 1 or not m.any():
        return m.copy()
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _kernel(kernel_size)).astype(bool)


def morph_close(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Morphological closing: seals cracks / notches narrower than the (k, k) elliptical kernel."""
    m = _as_bool(mask)
    if kernel_size <= 1 or not m.any():
        return m.copy()
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _kernel(kernel_size)).astype(bool)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes inside the mask; exterior background is untouched.

    The mask is padded with a 1-pixel background border and the background is flood-filled from
    (0, 0). Background pixels the flood cannot reach are holes. The padding keeps the flood
    connected around objects that touch the image border.
    """
    m = _as_bool(mask)
    if not m.any():
        return m.copy()
    padded = cv2.copyMakeBorder(m.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = ((padded == 0) * 255).astype(np.uint8)  # background = 255, foreground = 0
    flood_mask = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
    cv2.floodFill(inv, flood_mask, (0, 0), 128)  # exterior background -> 128
    holes = inv[1:-1, 1:-1] == 255  # background not reached by the flood
    return m | holes


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected foreground component (empty mask stays empty)."""
    m = _as_bool(mask)
    if not m.any():
        return m.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 2:  # background + at most one component
        return m.copy()
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def postprocess_mask(
    mask: np.ndarray,
    *,
    open_k: int = 0,
    close_k: int = 0,
    do_fill_holes: bool = False,
    largest_cc: bool = False,
) -> np.ndarray:
    """Apply the enabled steps in the order open -> close -> fill_holes -> largest_cc.

    open_k / close_k <= 1 disable opening / closing. With every flag disabled the result is an
    unchanged copy of the input.
    """
    out = _as_bool(mask).copy()
    if open_k and open_k > 1:
        out = morph_open(out, open_k)
    if close_k and close_k > 1:
        out = morph_close(out, close_k)
    if do_fill_holes:
        out = fill_holes(out)
    if largest_cc:
        out = keep_largest_component(out)
    return out


@dataclass(frozen=True)
class PostprocessConfig:
    """Settings from the `postprocess:` config section."""

    enabled: bool = False
    open_kernel: int = 3
    close_kernel: int = 3
    fill_holes: bool = True
    largest_cc: bool = True

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "PostprocessConfig":
        """Read cfg['postprocess'] (or a bare postprocess dict); missing keys use the defaults."""
        section: Mapping[str, Any] = {}
        if cfg:
            section = cfg.get("postprocess", cfg) if "postprocess" in cfg else (
                cfg if "enabled" in cfg or "open_kernel" in cfg else {})
        d = cls()
        return cls(
            enabled=bool(section.get("enabled", d.enabled)),
            open_kernel=int(section.get("open_kernel", d.open_kernel)),
            close_kernel=int(section.get("close_kernel", d.close_kernel)),
            fill_holes=bool(section.get("fill_holes", d.fill_holes)),
            largest_cc=bool(section.get("largest_cc", d.largest_cc)),
        )

    def __call__(self, mask: np.ndarray, force: bool = False) -> np.ndarray:
        """Apply the configured steps if `enabled` (or `force=True`, e.g. for Ablation A4)."""
        if not (self.enabled or force):
            return _as_bool(mask).copy()
        return postprocess_mask(mask, open_k=self.open_kernel, close_k=self.close_kernel,
                                do_fill_holes=self.fill_holes, largest_cc=self.largest_cc)
