"""Full-screen default and the 'f' toggle (full-screen <-> smaller windowed mode)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from annotool.tool import annotate
from annotool.tool.annotate import AnnotationApp

ROOT = Path(__file__).resolve().parents[1]


class _FakeRoot:
    def __init__(self):
        self.calls = []

    def attributes(self, *args):
        self.calls.append(("attributes", *args))

    def geometry(self, value):
        self.calls.append(("geometry", value))


class _FakeTk:
    TclError = RuntimeError


def _app(fullscreen=True):
    app = AnnotationApp.__new__(AnnotationApp)   # no dataset / model needed for window logic
    app.fullscreen = fullscreen
    app.windowed_size = (960, 600)
    app.windowed_pos = (160, 100)
    app._root = _FakeRoot()
    app._tk = _FakeTk
    app._canvas_map = None
    return app


def test_config_default_is_fullscreen():
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    assert cfg["tool"]["fullscreen"] is True


def test_f_toggles_to_small_window_and_back():
    app = _app(fullscreen=True)

    app._toggle_fullscreen()   # f -> windowed
    assert app.fullscreen is False
    assert ("attributes", "-fullscreen", False) in app._root.calls
    assert ("geometry", "960x600+160+100") in app._root.calls

    app._root.calls.clear()
    app._toggle_fullscreen()   # f -> full-screen again
    assert app.fullscreen is True
    assert ("attributes", "-fullscreen", True) in app._root.calls
    assert not any(c[0] == "geometry" for c in app._root.calls)


def test_frame_fits_canvas_without_changing_aspect_ratio():
    frame = np.zeros((300, 200, 3), np.uint8)
    fitted, ox, oy, s = AnnotationApp._fit_frame(frame, 1280, 800)
    assert fitted.shape == (800, 533, 3)
    assert s == 800 / 300
    assert oy == 0 and ox > 0

    fitted, ox, oy, s = AnnotationApp._fit_frame(frame, 960, 600)
    assert fitted.shape == (600, 400, 3)
    assert s == 2 and ox == 280 and oy == 0


def test_annotate_module_uses_tkinter_controls_and_fullscreen_flag():
    src = Path(annotate.__file__).read_text(encoding="utf-8")
    assert "tk.Canvas" in src
    assert "Accept mask / finish polygon" in src
    assert "choose_mode()" in src
    assert 'key == ord("f")' in src
