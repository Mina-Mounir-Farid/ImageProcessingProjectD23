"""Per-object annotation state for the interactive tool (independent of OpenCV and of SAM 2).

The SAM predictor is injected as a callable so the state machine can be unit-tested with a fake.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

SAM, POLYGON = "sam", "polygon"

# predict_fn(points, labels, box, mask_input, multimask) -> Prediction-like (masks, scores, logits, seconds, best)
PredictFn = Callable[..., object]


@dataclass
class ObjectState:
    mode: str = SAM
    points: list[tuple[float, float]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    box: Optional[np.ndarray] = None
    vertices: list[tuple[float, float]] = field(default_factory=list)
    pred: object = None
    cand: int = 0
    history: list[tuple[str, object]] = field(default_factory=list)
    # counters (logged)
    n_pos: int = 0
    n_neg: int = 0
    n_box: int = 0
    n_vertices: int = 0
    n_undo: int = 0
    n_reset: int = 0
    n_cycle: int = 0
    n_predict: int = 0
    decoder_s: float = 0.0
    message: str = ""

    # ------------------------------------------------------------------ SAM prompts
    def add_point(self, xy: tuple[float, float], label: int, predict: PredictFn) -> None:
        self.points.append((float(xy[0]), float(xy[1])))
        self.labels.append(int(label))
        self.history.append(("point", None))
        if label == 1:
            self.n_pos += 1
        else:
            self.n_neg += 1
        self._predict(predict)

    def set_box(self, box_xyxy, predict: PredictFn) -> None:
        self.history.append(("box", self.box))
        self.box = np.asarray(box_xyxy, dtype=np.float32).reshape(4)
        self.n_box += 1
        self._predict(predict)

    def cycle(self) -> None:
        if self.pred is not None and len(self.pred.scores) > 1:
            self.cand = (self.cand + 1) % len(self.pred.scores)
            self.n_cycle += 1

    def _predict(self, predict: PredictFn, mask_input=None) -> None:
        if not self.points and self.box is None:
            self.pred, self.cand = None, 0
            return
        multimask = len(self.points) == 1 and self.box is None  # ambiguous prompt -> 3 candidates
        self.pred = predict(points=self.points or None, labels=self.labels or None,
                            box=self.box, mask_input=mask_input, multimask=multimask)
        self.cand = int(self.pred.best)
        self.n_predict += 1
        self.decoder_s += float(self.pred.seconds)

    # ------------------------------------------------------------------ polygon
    def add_vertex(self, xy: tuple[float, float]) -> None:
        self.vertices.append((float(xy[0]), float(xy[1])))
        self.history.append(("vertex", None))
        self.n_vertices += 1

    def polygon_mask(self, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), np.uint8)
        if len(self.vertices) >= 3:
            pts = np.round(np.asarray(self.vertices, np.float32)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 1)
        return mask.astype(bool)

    # ------------------------------------------------------------------ common
    def undo(self, predict: PredictFn | None = None) -> None:
        if not self.history:
            return
        kind, prev = self.history.pop()
        self.n_undo += 1
        if kind == "vertex":
            self.vertices.pop()
            return
        if kind == "point":
            self.points.pop()
            self.labels.pop()
        elif kind == "box":
            self.box = prev
        if predict is not None:
            self._predict(predict)

    def reset(self) -> None:
        self.points, self.labels, self.vertices, self.history = [], [], [], []
        self.box, self.pred, self.cand = None, None, 0
        self.n_reset += 1

    def current_mask(self, height: int, width: int) -> np.ndarray | None:
        """Mask that would be exported on accept (None if nothing to accept)."""
        if self.mode == POLYGON:
            return self.polygon_mask(height, width) if len(self.vertices) >= 3 else None
        if self.pred is None:
            return None
        return np.asarray(self.pred.masks[self.cand], dtype=bool)

    @property
    def n_interactions(self) -> int:
        """Mouse prompts + correction actions (undo / reset / cycle)."""
        if self.mode == POLYGON:
            return self.n_vertices + self.n_undo + self.n_reset
        return self.n_pos + self.n_neg + self.n_box + self.n_undo + self.n_reset + self.n_cycle

    def counters(self) -> dict:
        return {
            "n_pos": self.n_pos, "n_neg": self.n_neg, "n_box": self.n_box,
            "n_vertices": self.n_vertices, "n_undo": self.n_undo, "n_reset": self.n_reset,
            "n_cycle": self.n_cycle, "n_predict": self.n_predict,
            "n_interactions": self.n_interactions, "decoder_s": round(self.decoder_s, 4),
        }
