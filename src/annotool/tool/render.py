"""Frame composition for the annotation tool (pure function of the state -> BGR image)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from annotool.tool.state import POLYGON, ObjectState
from annotool.viz import draw_box, draw_points, draw_polygon, draw_target, overlay_mask

LINE_H = 22
HELP = {
    "sam": "L:+pt  R:-pt  drag:box  m:cycle  u:undo  r:reset  a/Enter:accept  s:skip  h:help  f:fullscreen  q:quit",
    "polygon": "L:add vertex  u:undo  r:clear  a/Enter:close+accept  s:skip  h:help  f:fullscreen  q:quit",
}

# Rows of the Phase 3 help overlay (h / ?): (section title or None, text)
HELP_OVERLAY = [
    ("SAM mode (mouse)", None),
    (None, "Left click: positive point (+)"),
    (None, "Right click: negative point (-)"),
    (None, "Left drag: bounding box"),
    (None, "m: cycle candidate masks"),
    ("Polygon mode (mouse)", None),
    (None, "Left click: add boundary vertex"),
    ("Both modes (keyboard)", None),
    (None, "u / Backspace: undo      r: reset / clear"),
    (None, "a / Enter: accept mask"),
    (None, "s: skip object"),
    (None, "p: switch SAM <-> polygon (free runs)"),
    (None, "h / ?: toggle help      f: fullscreen"),
    (None, "q / Esc: save & quit"),
]


def draw_help_overlay(frame: np.ndarray, disp_h: int) -> None:
    """Draw a centered, semi-transparent dark help panel over the displayed image (in place, BGR)."""
    H, W = frame.shape[:2]
    disp_h = max(1, min(disp_h, H))
    font = cv2.FONT_HERSHEY_SIMPLEX
    rows = [("title", "Help - controls")] + [
        ("section", a) if a is not None else ("item", b) for a, b in HELP_OVERLAY
    ] + [("footer", "press h / ? to close")]
    scale = 0.55 if W >= 600 else 0.42
    line_h = int(round(30 * scale / 0.55))
    pw = min(W - 10, max(int(W * 0.62), 320))
    ph = min(disp_h - 6, line_h * len(rows) + 16)
    if ph < line_h * len(rows) + 16:  # very small frame: shrink rows to fit
        line_h = max(8, (ph - 16) // len(rows))
        scale *= 0.8
    x0 = (W - pw) // 2
    y0 = max(2, (disp_h - ph) // 2)
    x1, y1 = x0 + pw, y0 + ph
    roi = frame[y0:y1, x0:x1]
    cv2.addWeighted(np.zeros_like(roi), 0.78, roi, 0.22, 0, dst=roi)
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (200, 200, 200), 1)
    y = y0 + 8
    for kind, text in rows:
        y += line_h
        if y > y1 - 2:
            break
        if kind == "title":
            col, th, x, sc = (0, 230, 255), 2, x0 + 16, scale + 0.1
        elif kind == "section":
            col, th, x, sc = (120, 220, 120), 1, x0 + 16, scale
        elif kind == "footer":
            col, th, x, sc = (180, 180, 180), 1, x0 + 16, scale
        else:
            col, th, x, sc = (255, 255, 255), 1, x0 + 36, scale
        cv2.putText(frame, text, (x, y - 7), font, sc, col, th, cv2.LINE_AA)


def draw_toast(frame: np.ndarray, text: str, disp_h: int, color=(80, 230, 255)) -> None:
    """Draw a short centered status message (e.g. skip confirmation) near the top of the image."""
    H, W = frame.shape[:2]
    disp_h = max(1, min(disp_h, H))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, th = 0.8, 2
    (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
    while tw > W - 50 and scale > 0.3:
        scale -= 0.05
        (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
    cx = W // 2
    yb = max(tht + 20, int(disp_h * 0.12))
    p0 = (max(0, cx - tw // 2 - 18), max(0, yb - tht - 16))
    p1 = (min(W - 1, cx + tw // 2 + 18), min(H - 1, yb + 16))
    roi = frame[p0[1]:p1[1], p0[0]:p1[0]]
    if roi.size:
        cv2.addWeighted(np.zeros_like(roi), 0.8, roi, 0.2, 0, dst=roi)
    cv2.rectangle(frame, p0, p1, color, 2)
    cv2.putText(frame, text, (cx - tw // 2, yb), font, scale, color, th, cv2.LINE_AA)



@dataclass
class View:
    scale: float
    disp_w: int
    disp_h: int

    @classmethod
    def fit(cls, height: int, width: int, max_w: int, max_h: int, n_lines: int = 3) -> "View":
        s = min(max_w / width, (max_h - n_lines * LINE_H) / height, 1.0)
        return cls(s, int(round(width * s)), int(round(height * s)))

    def to_image(self, x: int, y: int, height: int, width: int) -> tuple[float, float]:
        return (min(max(x / self.scale, 0.0), width - 1.0), min(max(y / self.scale, 0.0), height - 1.0))


def compose(
    img_rgb: np.ndarray,
    st: ObjectState,
    view: View,
    status: str,
    target_xy=None,
    alpha: float = 0.45,
    drag: tuple[tuple[int, int], tuple[int, int]] | None = None,
    show_help: bool = False,
    toast: str | None = None,
) -> np.ndarray:
    """Return the BGR frame to show: image + overlays (+ target) and a 3-line status bar.

    show_help: draw the Phase 3 help overlay; toast: optional short status message (e.g. skip confirmation).
    """
    vis = img_rgb.copy()
    if st.mode == POLYGON:
        draw_polygon(vis, st.vertices, closed=False)
    else:
        if st.pred is not None:
            vis = overlay_mask(vis, st.pred.masks[st.cand], alpha=alpha)
        if st.box is not None:
            draw_box(vis, st.box)
        draw_points(vis, st.points, st.labels)
    if target_xy is not None:
        draw_target(vis, target_xy)

    if view.scale != 1.0:
        interp = cv2.INTER_AREA if view.scale < 1.0 else cv2.INTER_LINEAR
        vis = cv2.resize(vis, (view.disp_w, view.disp_h), interpolation=interp)
    frame = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    if drag is not None:
        cv2.rectangle(frame, drag[0], drag[1], (0, 215, 255), 1)

    if st.mode == POLYGON:
        prompt = f"vertices {len(st.vertices)}"
    else:
        prompt = f"+{st.n_pos} -{st.n_neg} box={'y' if st.box is not None else 'n'}"
        if st.pred is not None:
            prompt += (f" | cand {st.cand + 1}/{len(st.pred.scores)} score {st.pred.scores[st.cand]:.2f}"
                       f" | dec {1000 * st.pred.seconds:.0f}ms")
    lines = [status, f"[{st.mode.upper()}] {prompt}" + (f" | {st.message}" if st.message else ""),
             HELP[st.mode]]
    bar = np.zeros((len(lines) * LINE_H, view.disp_w, 3), np.uint8)
    for i, text in enumerate(lines):
        sc = 0.42
        while sc > 0.25 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0] > view.disp_w - 10:
            sc -= 0.01  # shrink long lines (e.g. help bar on narrow portrait images) so nothing is cut off
        cv2.putText(bar, text, (5, (i + 1) * LINE_H - 7), cv2.FONT_HERSHEY_SIMPLEX, sc,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if toast:
        draw_toast(frame, toast, view.disp_h)
    if show_help:
        draw_help_overlay(frame, view.disp_h)
    return np.vstack([frame, bar])
