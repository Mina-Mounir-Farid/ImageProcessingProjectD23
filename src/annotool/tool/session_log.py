"""Append-only JSONL session logs and COCO-results export for the annotation tool."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def session_stem(annotator: str, mode: str, task_set: str) -> str:
    return f"{annotator}_{mode}_{task_set}"


class SessionLogger:
    """One JSON object per accepted/skipped object, flushed immediately (crash-safe, resumable)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        rec = {"logged_at": datetime.now().isoformat(timespec="seconds"), **record}
        self._f.write(json.dumps(rec) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def done_ann_ids(path: str | Path) -> set[int]:
    """ann_ids already logged (accepted or skipped) -- used by --resume."""
    p = Path(path)
    if not p.exists():
        return set()
    return {int(r["ann_id"]) for r in read_jsonl(p) if r.get("ann_id") is not None}


def export_coco_results(jsonl_path: str | Path, out_path: str | Path | None = None) -> Path:
    """COCO results file (list of {image_id, category_id, segmentation, score}) from a session log."""
    jsonl_path = Path(jsonl_path)
    out_path = Path(out_path) if out_path else jsonl_path.with_name(jsonl_path.stem + "_results.json")
    results = [
        {"image_id": r["image_id"], "category_id": r["category_id"], "segmentation": r["rle"],
         "score": 1.0, "target_ann_id": r["ann_id"]}
        for r in read_jsonl(jsonl_path) if not r.get("skipped") and r.get("rle")
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f)
    return out_path


def load_sessions(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate session logs into a DataFrame (one row per object, source file recorded)."""
    rows = []
    for p in paths:
        for r in read_jsonl(p):
            r["source"] = Path(p).name
            rows.append(r)
    return pd.DataFrame(rows)
