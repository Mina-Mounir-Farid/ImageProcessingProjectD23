"""Phase 1 UI prototype: minimal OpenCV click/box prompting around SAM 2 (no logging yet).

Mouse:  left click = positive point | right click = negative point | left drag = box
Keys:   m = cycle candidate masks | u / Backspace = undo | r = reset
        n = next image | b = previous image | q / Esc = quit

Usage:  python -m annotool.tool.click_demo [--split dev] [--image-id 139]
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from annotool.config import load_config
from annotool.data.coco_io import CocoSubset
from annotool.sam.predictor import Prediction, SamSession
from annotool.viz import draw_box, draw_points, overlay_mask

WINDOW = "annotool - SAM 2 click demo"
STATUS_LINE_H = 22
HELP = "L:+pt  R:-pt  drag:box  m:cycle  u:undo  r:reset  n/b:next/prev  q:quit"


class ClickDemo:
    def __init__(self, cfg: dict, subset: CocoSubset, session: SamSession, image_ids: list[int], start: int = 0):
        tool = cfg.get("tool", {})
        self.wmax, self.hmax = tool.get("window_max", [1600, 900])
        self.alpha = float(tool.get("overlay_alpha", 0.45))
        self.drag_thr = int(tool.get("drag_threshold_px", 5))
        self.subset, self.session, self.image_ids = subset, session, image_ids
        self.load(start)

    # ---------------------------------------------------------------- state
    def load(self, idx: int) -> None:
        self.idx = idx % len(self.image_ids)
        self.image_id = self.image_ids[self.idx]
        self.img = self.subset.load_image(self.image_id)
        h, w = self.img.shape[:2]
        self.scale = min(self.wmax / w, (self.hmax - 2 * STATUS_LINE_H) / h, 1.0)
        self.disp_w, self.disp_h = int(round(w * self.scale)), int(round(h * self.scale))
        self.embed_s = self.session.set_image(self.img)
        self.reset()

    def reset(self) -> None:
        self.points: list[tuple[float, float]] = []
        self.labels: list[int] = []
        self.box: np.ndarray | None = None
        self.history: list[tuple[str, np.ndarray | None]] = []
        self.pred: Prediction | None = None
        self.cand = 0
        self.drag_start: tuple[int, int] | None = None
        self.drag_cur: tuple[int, int] | None = None

    def _to_image(self, x: int, y: int) -> tuple[float, float]:
        h, w = self.img.shape[:2]
        return (min(max(x / self.scale, 0.0), w - 1.0), min(max(y / self.scale, 0.0), h - 1.0))

    def add_point(self, x: int, y: int, label: int) -> None:
        self.points.append(self._to_image(x, y))
        self.labels.append(label)
        self.history.append(("point", None))
        self.update()

    def set_box(self, x0: int, y0: int, x1: int, y1: int) -> None:
        (ax, ay), (bx, by) = self._to_image(x0, y0), self._to_image(x1, y1)
        self.history.append(("box", self.box))
        self.box = np.array([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], dtype=np.float32)
        self.update()

    def undo(self) -> None:
        if not self.history:
            return
        kind, prev_box = self.history.pop()
        if kind == "point":
            self.points.pop()
            self.labels.pop()
        else:
            self.box = prev_box
        self.update()

    def update(self) -> None:
        if not self.points and self.box is None:
            self.pred = None
            return
        multimask = len(self.points) == 1 and self.box is None  # ambiguous prompt -> 3 candidates
        self.pred = self.session.predict(points=self.points or None, labels=self.labels or None,
                                         box=self.box, multimask=multimask)
        self.cand = self.pred.best

    # ---------------------------------------------------------------- events
    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        inside = 0 <= x < self.disp_w and 0 <= y < self.disp_h
        x, y = min(max(x, 0), self.disp_w - 1), min(max(y, 0), self.disp_h - 1)
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            self.drag_start = self.drag_cur = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_cur = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            x0, y0 = self.drag_start
            self.drag_start = self.drag_cur = None
            if max(abs(x - x0), abs(y - y0)) > self.drag_thr:
                self.set_box(x0, y0, x, y)
            else:
                self.add_point(x0, y0, 1)
        elif event == cv2.EVENT_RBUTTONDOWN and inside:
            self.add_point(x, y, 0)

    # ---------------------------------------------------------------- drawing
    def render(self) -> np.ndarray:
        vis = self.img.copy()
        if self.pred is not None:
            vis = overlay_mask(vis, self.pred.masks[self.cand], alpha=self.alpha)
        if self.box is not None:
            draw_box(vis, self.box)
        draw_points(vis, self.points, self.labels)
        if self.scale != 1.0:
            interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
            vis = cv2.resize(vis, (self.disp_w, self.disp_h), interpolation=interp)
        disp = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        if self.drag_start is not None and self.drag_cur is not None:
            cv2.rectangle(disp, self.drag_start, self.drag_cur, (0, 215, 255), 1)

        n_pos = sum(1 for lab in self.labels if lab == 1)
        info = (f"img {self.idx + 1}/{len(self.image_ids)} id={self.image_id} | embed {self.embed_s:.2f}s"
                f" | +{n_pos} -{len(self.labels) - n_pos} box={'y' if self.box is not None else 'n'}")
        if self.pred is not None:
            info += (f" | cand {self.cand + 1}/{len(self.pred.scores)} score {self.pred.scores[self.cand]:.2f}"
                     f" | dec {1000 * self.pred.seconds:.0f}ms")
        bar = np.zeros((2 * STATUS_LINE_H, self.disp_w, 3), np.uint8)
        for i, text in enumerate((info, HELP)):
            cv2.putText(bar, text, (5, (i + 1) * STATUS_LINE_H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([disp, bar])

    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            cv2.imshow(WINDOW, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                self.reset()
            elif key in (ord("u"), 8):
                self.undo()
            elif key == ord("m") and self.pred is not None:
                self.cand = (self.cand + 1) % len(self.pred.scores)
            elif key == ord("n"):
                self.load(self.idx + 1)
            elif key == ord("b"):
                self.load(self.idx - 1)
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--image-id", type=int, default=None)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    subset = CocoSubset(cfg)
    image_ids = subset.image_ids(args.split)
    start = 0
    if args.image_id is not None:
        if args.image_id not in image_ids:
            sys.exit(f"image id {args.image_id} is not in split '{args.split}'")
        start = image_ids.index(args.image_id)

    print("Loading SAM 2 ...")
    session = SamSession(cfg, args.model)
    print(__doc__)
    ClickDemo(cfg, subset, session, image_ids, start).run()


if __name__ == "__main__":
    main()
