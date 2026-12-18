"""Drawing helpers shared by the demo and the interactive tool. Images are RGB uint8."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

GREEN = (0, 200, 0)
RED = (230, 30, 30)
BLUE = (30, 144, 255)
ORANGE = (255, 140, 0)
YELLOW = (255, 215, 0)


def overlay_mask(
    img: np.ndarray,
    mask: np.ndarray | None,
    color: tuple[int, int, int] = BLUE,
    alpha: float = 0.45,
    contour: bool = True,
) -> np.ndarray:
    """Return a copy of `img` with `mask` alpha-blended in `color` and its outline drawn."""
    out = img.copy()
    if mask is None or not mask.any():
        return out
    col = np.asarray(color, dtype=np.float32)
    out[mask] = ((1.0 - alpha) * out[mask].astype(np.float32) + alpha * col).astype(np.uint8)
    if contour:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, color, 2)
    return out


def draw_points(img: np.ndarray, points: Sequence[Sequence[float]], labels: Sequence[int]) -> np.ndarray:
    """Draw positive (green) / negative (red) clicks in place."""
    for (x, y), lab in zip(points, labels):
        c = GREEN if int(lab) == 1 else RED
        p = (int(round(x)), int(round(y)))
        cv2.drawMarker(img, p, (255, 255, 255), cv2.MARKER_STAR, 22, 4)
        cv2.drawMarker(img, p, c, cv2.MARKER_STAR, 20, 2)
    return img


def draw_box(img: np.ndarray, box: Sequence[float], color: tuple[int, int, int] = YELLOW) -> np.ndarray:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
    return img


def draw_target(img: np.ndarray, xy: Sequence[float], color: tuple[int, int, int] = (255, 0, 255),
                size: int = 18) -> np.ndarray:
    """Crosshair + ring marking the object to annotate (identical in SAM and polygon modes)."""
    p = (int(round(xy[0])), int(round(xy[1])))
    cv2.circle(img, p, size, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(img, p, size, color, 1, cv2.LINE_AA)
    cv2.drawMarker(img, p, color, cv2.MARKER_CROSS, 2 * size, 1, cv2.LINE_AA)
    return img


def draw_polygon(img: np.ndarray, vertices: Sequence[Sequence[float]], closed: bool = False,
                 color: tuple[int, int, int] = ORANGE) -> np.ndarray:
    """Polygon under construction: vertices as dots, edges as lines."""
    if not len(vertices):
        return img
    pts = np.round(np.asarray(vertices, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
    if len(vertices) > 1:
        cv2.polylines(img, [pts], closed, color, 2, cv2.LINE_AA)
    for (x, y) in pts.reshape(-1, 2):
        cv2.circle(img, (int(x), int(y)), 3, (255, 255, 255), -1)
        cv2.circle(img, (int(x), int(y)), 3, color, 1)
    return img


def add_caption(img: np.ndarray, text: str, height: int = 26) -> np.ndarray:
    bar = np.full((height, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def fit_width(img: np.ndarray, max_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    s = max_w / w
    return cv2.resize(img, (max_w, int(round(h * s))), interpolation=cv2.INTER_AREA)


def hstack_panels(panels: Sequence[np.ndarray], gap: int = 6) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    padded = []
    for i, p in enumerate(panels):
        if p.shape[0] < h:
            p = np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)])
        padded.append(p)
        if i < len(panels) - 1:
            padded.append(np.full((h, gap, 3), 255, np.uint8))
    return np.hstack(padded)


def save_rgb(path: str | Path, rgb: np.ndarray) -> None:
    """Save an RGB image; works with non-ASCII Windows paths (imencode + tofile)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"could not encode image for {path}")
    buf.tofile(str(path))
