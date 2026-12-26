"""Phase 3 help overlay + skip confirmation rendering (annotool.tool.render)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from annotool.tool import render
from annotool.tool.render import HELP, View, compose
from annotool.tool.session_log import SessionLogger, export_coco_results, read_jsonl
from annotool.tool.state import POLYGON, SAM, ObjectState

SIZES = [(427, 640), (500, 333), (60, 80), (900, 1400)]


def _state(mode):
    st = ObjectState(mode=mode)
    if mode == POLYGON:
        for v in [(10, 10), (50, 12), (30, 40)]:
            st.add_vertex(v)
    else:
        st.points = [(30.0, 30.0)]
        st.labels = [1]
    return st


@pytest.mark.parametrize("mode", [SAM, POLYGON])
@pytest.mark.parametrize("size", SIZES)
def test_help_overlay_preserves_shape_and_changes_pixels(mode, size):
    h, w = size
    img = np.full((h, w, 3), 120, np.uint8)
    st = _state(mode)
    view = View.fit(h, w, 1600, 900)
    status = "demo | object 1/3"
    base = compose(img, st, view, status, (w // 2, h // 2), 0.45, None)
    same = compose(img, st, view, status, (w // 2, h // 2), 0.45, None, show_help=False)
    helped = compose(img, st, view, status, (w // 2, h // 2), 0.45, None, show_help=True)
    assert helped.shape == base.shape == same.shape
    assert helped.dtype == base.dtype
    assert np.array_equal(base, same)          # default keeps old behaviour
    assert not np.array_equal(base, helped)    # overlay is drawn
    # status bar (bottom 3 lines) is not covered by the overlay
    bar_h = 3 * render.LINE_H
    assert np.array_equal(base[-bar_h:], helped[-bar_h:])


def test_help_overlay_is_semi_transparent():
    img = np.full((427, 640, 3), 200, np.uint8)
    st = _state(SAM)
    view = View.fit(427, 640, 1600, 900)
    helped = compose(img, st, view, "s", None, 0.45, None, show_help=True)
    region = helped[:view.disp_h]
    # darkened but not black where the panel is: image still faintly visible
    vals = region.reshape(-1, 3).min(axis=1)
    panel = vals[(vals > 5) & (vals < 150)]
    assert panel.size > 0


def test_toast_message_is_drawn():
    img = np.full((427, 640, 3), 120, np.uint8)
    st = _state(SAM)
    view = View.fit(427, 640, 1600, 900)
    base = compose(img, st, view, "s", None)
    toasted = compose(img, st, view, "s", None, toast="Skipped object (logged) -> advancing to next")
    assert toasted.shape == base.shape
    assert not np.array_equal(toasted, base)


def test_help_bar_lists_help_and_fullscreen_keys():
    for mode in ("sam", "polygon"):
        assert "h:help" in HELP[mode]
        assert "f:fullscreen" in HELP[mode]
        assert "s:skip" in HELP[mode]


def test_skip_logging_marks_skipped(tmp_path):
    log = tmp_path / "T_sam_dev.jsonl"
    with SessionLogger(log) as lg:
        lg.write({"annotator": "T", "mode": "sam", "set": "dev", "task_index": 0, "image_id": 1,
                  "ann_id": 10, "category_id": 1, "skipped": True, "rle": None, "mask_area": 0})
        lg.write({"annotator": "T", "mode": "sam", "set": "dev", "task_index": 1, "image_id": 1,
                  "ann_id": 11, "category_id": 1, "skipped": False,
                  "rle": {"size": [2, 2], "counts": "04"}, "mask_area": 2})
    rows = read_jsonl(log)
    assert rows[0]["skipped"] is True and rows[0]["rle"] is None
    assert rows[1]["skipped"] is False
    res = json.loads(export_coco_results(log).read_text())
    assert [r["target_ann_id"] for r in res] == [11]   # skipped object is not exported
