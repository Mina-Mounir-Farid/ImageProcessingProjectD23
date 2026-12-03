"""Access to the committed COCO subset: images, ground-truth masks, boxes, RLE helpers."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from annotool.config import path_of


def bbox_xyxy(ann: dict[str, Any]) -> np.ndarray:
    """COCO [x, y, w, h] -> [x0, y0, x1, y1] (float32, original pixel coordinates)."""
    x, y, w, h = ann["bbox"]
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def mask_to_rle(mask: np.ndarray) -> dict[str, Any]:
    """Binary mask -> JSON-serialisable COCO RLE."""
    rle = mask_utils.encode(np.asfortranarray(np.asarray(mask, dtype=np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def rle_to_mask(rle: dict[str, Any]) -> np.ndarray:
    r = dict(rle)
    if isinstance(r["counts"], str):
        r["counts"] = r["counts"].encode("ascii")
    return mask_utils.decode(r).astype(bool)


class CocoSubset:
    """Reads data/subset/{instances_subset.json, subset_ids.json} and the downloaded images."""

    def __init__(self, cfg: dict[str, Any]):
        subset_dir = path_of(cfg, "subset_dir")
        ann_file = subset_dir / "instances_subset.json"
        ids_file = subset_dir / "subset_ids.json"
        for p in (ann_file, ids_file):
            if not p.exists():
                raise FileNotFoundError(f"{p} missing - run `python -m annotool.data.make_subset`.")
        with contextlib.redirect_stdout(io.StringIO()):  # silence pycocotools prints
            self.coco = COCO(str(ann_file))
        with open(ids_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.seed = meta["seed"]
        self.splits = {k: [int(i) for i in v] for k, v in meta["splits"].items()}
        self.instances = {int(k): [int(a) for a in v] for k, v in meta["instances"].items()}
        self.image_dir = path_of(cfg, "image_dir")

    def image_ids(self, split: str = "test") -> list[int]:
        if split == "all":
            return self.splits["dev"] + self.splits["test"]
        return list(self.splits[split])

    def split_of(self, image_id: int) -> str:
        return next(s for s, ids in self.splits.items() if image_id in ids)

    def ann_ids(self, image_id: int) -> list[int]:
        return list(self.instances[image_id])

    def ann(self, ann_id: int) -> dict[str, Any]:
        return self.coco.anns[ann_id]

    def image_info(self, image_id: int) -> dict[str, Any]:
        return self.coco.imgs[image_id]

    def category_name(self, category_id: int) -> str:
        return self.coco.cats[category_id]["name"]

    def image_path(self, image_id: int) -> Path:
        return self.image_dir / self.coco.imgs[image_id]["file_name"]

    def load_image(self, image_id: int) -> np.ndarray:
        """RGB uint8 HxWx3."""
        p = self.image_path(image_id)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run `python scripts/fetch_images.py`.")
        with Image.open(p) as im:
            return np.array(im.convert("RGB"))

    def gt_mask(self, ann_id: int) -> np.ndarray:
        return self.coco.annToMask(self.coco.anns[ann_id]).astype(bool)
