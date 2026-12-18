"""Frame composition for the annotation tool (pure function of the state -> BGR image)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from annotool.tool.state import POLYGON, ObjectState
from annotool.viz import draw_box, draw_points, draw_polygon, draw_target, overlay_mask

LINE_H = 22
HELP = {
    "sam": "L:+pt  R:-pt  drag:box  m:cycle  u:undo  r:reset  a/Enter:accept  s:skip  q:quit",
    "polygon": "L:add vertex  u:undo  r:clear  a/Enter:close+accept  s:skip  q:quit",
}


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
) -> np.ndarray:
    """Return the BGR frame to show: image + overlays (+ target) and a 3-line status bar."""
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
        cv2.putText(bar, text, (5, (i + 1) * LINE_H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([frame, bar])
