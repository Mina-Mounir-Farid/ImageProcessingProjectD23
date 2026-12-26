"""Per-object annotation state for the interactive tool (independent of OpenCV and of SAM 2).

The SAM predictor is injected as a callable so the state machine can be unit-tested with a fake.

Iterative mask-logit refinement (Phase 3, ``feed_previous_logits=True``): every new SAM prompt
(corrective + / - click or box) after a mask is already displayed passes the low-resolution logits
of the *currently displayed* candidate (``pred.logits[cand]``, i.e. after any ``m`` cycling) back to
SAM 2 as ``mask_input``. SAM 2 then refines that mask instead of predicting from scratch, so a
candidate chosen with ``m`` is kept. With ``feed_previous_logits=False`` (Phase 2 behaviour)
``mask_input`` is always ``None``.

Exact undo (Phase 3): before every mutating action (``add_point``, ``set_box``, ``add_vertex``) the full
state (points, labels, box, prediction object, displayed candidate index, polygon vertices, ...) is
saved on a snapshot stack. ``undo()`` restores the snapshot taken right before the last action, so the
exact previous mask and the exact candidate chosen with ``m`` come back instantly, without any new
SAM 2 decoder call. Cycling candidates with ``m`` is not an undo step of its own. ``reset()`` clears
the undo history.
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
class _Snapshot:
    """Exact copy of the undoable part of an :class:`ObjectState` (taken before a mutating action)."""
    points: list
    labels: list
    box: Optional[np.ndarray]
    pred: object
    cand: int
    vertices: list
    history: list
    last_used_mask_input: bool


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
    # Phase 3: feed the displayed candidate's low-res logits as mask_input on follow-up prompts
    feed_previous_logits: bool = True
    # whether the most recent SAM call used a previous mask as mask_input (for display / debugging)
    last_used_mask_input: bool = False
    # Phase 3 exact undo: snapshot stack (one entry per point / box / vertex action)
    undo_stack: list = field(default_factory=list)

    # ------------------------------------------------------------------ exact undo snapshots
    def _push_snapshot(self) -> None:
        self.undo_stack.append(_Snapshot(
            points=list(self.points), labels=list(self.labels),
            box=None if self.box is None else np.array(self.box, copy=True),
            pred=self.pred, cand=self.cand, vertices=list(self.vertices),
            history=list(self.history), last_used_mask_input=self.last_used_mask_input))

    def _restore(self, snap: _Snapshot) -> None:
        self.points, self.labels = list(snap.points), list(snap.labels)
        self.box = None if snap.box is None else np.array(snap.box, copy=True)
        self.pred, self.cand = snap.pred, snap.cand          # exact previous prediction + candidate
        self.vertices = list(snap.vertices)
        self.history = list(snap.history)
        self.last_used_mask_input = snap.last_used_mask_input

    # ------------------------------------------------------------------ SAM prompts
    def _displayed_logits(self):
        """Low-res logits (256, 256) of the candidate currently on screen, or None."""
        if not self.feed_previous_logits or self.pred is None:
            return None
        logits = getattr(self.pred, "logits", None)
        if logits is None:
            return None
        return np.asarray(logits[self.cand], dtype=np.float32)

    def add_point(self, xy: tuple[float, float], label: int, predict: PredictFn) -> None:
        self._push_snapshot()
        self.points.append((float(xy[0]), float(xy[1])))
        self.labels.append(int(label))
        self.history.append(("point", None))
        if label == 1:
            self.n_pos += 1
        else:
            self.n_neg += 1
        self._predict(predict, mask_input=self._displayed_logits())

    def set_box(self, box_xyxy, predict: PredictFn) -> None:
        self._push_snapshot()
        self.history.append(("box", self.box))
        self.box = np.asarray(box_xyxy, dtype=np.float32).reshape(4)
        self.n_box += 1
        self._predict(predict, mask_input=self._displayed_logits())

    def cycle(self) -> None:
        if self.pred is not None and len(self.pred.scores) > 1:
            self.cand = (self.cand + 1) % len(self.pred.scores)
            self.n_cycle += 1

    def _predict(self, predict: PredictFn, mask_input=None) -> None:
        if not self.points and self.box is None:
            self.pred, self.cand = None, 0
            self.last_used_mask_input = False
            return
        # only a single ambiguous click uses the 3-candidate output; with a previous mask as
        # mask_input SAM 2 returns one refined mask
        multimask = len(self.points) == 1 and self.box is None  # ambiguous prompt -> 3 candidates
        self.pred = predict(points=self.points or None, labels=self.labels or None,
                            box=self.box, mask_input=mask_input, multimask=multimask)
        self.last_used_mask_input = mask_input is not None
        self.cand = int(self.pred.best)
        self.n_predict += 1
        self.decoder_s += float(self.pred.seconds)

    # ------------------------------------------------------------------ polygon
    def add_vertex(self, xy: tuple[float, float]) -> None:
        self._push_snapshot()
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
        """Exact undo: restore the state saved right before the last point / box / vertex action.

        No SAM 2 call is made; ``predict`` is accepted only for backward compatibility with callers
        such as ``annotate.py`` (``st.undo(self.predict)``) and is ignored. Does nothing when there is
        nothing to undo.
        """
        if not self.undo_stack:
            return
        self._restore(self.undo_stack.pop())
        self.n_undo += 1

    def reset(self) -> None:
        self.points, self.labels, self.vertices, self.history = [], [], [], []
        self.undo_stack = []
        self.box, self.pred, self.cand = None, None, 0
        self.last_used_mask_input = False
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
