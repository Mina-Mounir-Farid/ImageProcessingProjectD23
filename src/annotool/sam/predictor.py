"""Thin, timed wrapper around the frozen SAM 2 image predictor (CPU by default)."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from annotool.config import path_of


@dataclass
class Prediction:
    masks: np.ndarray   # (N, H, W) bool, full image resolution
    scores: np.ndarray  # (N,) predicted IoU per candidate
    logits: np.ndarray  # (N, 256, 256) low-resolution logits (usable as mask_input)
    seconds: float      # decoder wall-clock time

    @property
    def best(self) -> int:
        return int(np.argmax(self.scores))


class SamSession:
    """Loads one SAM 2 checkpoint, caches the current image embedding, and times every call."""

    def __init__(self, cfg: dict[str, Any], model_name: str | None = None):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.name = model_name or cfg["model"]["name"]
        spec = cfg["checkpoints"][self.name]
        ckpt = path_of(cfg, "checkpoints") / spec["file"]
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} missing - run `python scripts/download_checkpoint.py --name {self.name}`.")

        self.device = cfg["model"].get("device", "cpu")
        n_threads = int(cfg["model"].get("num_threads", 0)) or (os.cpu_count() or 1)
        torch.set_num_threads(n_threads)

        t0 = time.perf_counter()
        self.model = build_sam2(spec["config"], str(ckpt), device=self.device)
        self.predictor = SAM2ImagePredictor(self.model)
        self.load_seconds = time.perf_counter() - t0
        self._has_image = False

    def set_image(self, image_rgb: np.ndarray) -> float:
        """Compute and cache the image embedding. Returns the encoder time in seconds."""
        t0 = time.perf_counter()
        with torch.inference_mode():
            self.predictor.set_image(image_rgb)
        self._has_image = True
        return time.perf_counter() - t0

    def predict(
        self,
        points: Sequence[Sequence[float]] | None = None,
        labels: Sequence[int] | None = None,
        box: Sequence[float] | None = None,
        mask_input: np.ndarray | None = None,
        multimask: bool = True,
    ) -> Prediction:
        """Prompt the cached image.

        points: (x, y) in original image pixels; labels: 1 = foreground, 0 = background;
        box: [x0, y0, x1, y1]; mask_input: (256, 256) or (1, 256, 256) low-res logits.
        """
        if not self._has_image:
            raise RuntimeError("call set_image() first")
        pc = pl = bx = mi = None
        if points is not None and len(points) > 0:
            pc = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            pl = np.asarray(labels, dtype=np.int32).reshape(-1)
        if box is not None:
            bx = np.asarray(box, dtype=np.float32).reshape(4)
        if mask_input is not None:
            mi = np.asarray(mask_input, dtype=np.float32).reshape(1, 256, 256)
        if pc is None and bx is None and mi is None:
            raise ValueError("at least one prompt (points, box or mask_input) is required")

        t0 = time.perf_counter()
        with torch.inference_mode():
            masks, scores, logits = self.predictor.predict(
                point_coords=pc,
                point_labels=pl,
                box=bx,
                mask_input=mi,
                multimask_output=multimask,
            )
        dt = time.perf_counter() - t0
        return Prediction(masks=np.asarray(masks) > 0, scores=np.asarray(scores),
                          logits=np.asarray(logits), seconds=dt)
