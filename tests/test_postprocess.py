import numpy as np
import pytest

from annotool.config import load_config
from annotool.postprocess import (PostprocessConfig, fill_holes, keep_largest_component, morph_close, morph_open,
                                  postprocess_mask)


def _rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def _speck_hole_island():
    m = _rect(60, 80, 15, 45, 20, 60)   # main object
    m[25:35, 35:45] = False            # enclosed hole
    m[5, 5] = True                     # 1-px speck
    m[52:54, 70:72] = True             # 2x2 speck / island
    m[3:8, 70:75] = True               # 5x5 disconnected island
    return m


def test_morph_open_removes_small_specks_keeps_object():
    m = _rect(40, 40, 10, 30, 10, 30)
    m[2, 2] = True
    m[36:38, 3:5] = True
    out = morph_open(m, 3)
    assert out.dtype == bool
    assert not out[2, 2] and not out[36:38, 3:5].any()
    assert out[15:25, 15:25].all()
    assert out.sum() == pytest.approx(400, abs=20)   # main 20x20 block essentially kept


def test_morph_close_seals_small_notch():
    m = _rect(40, 40, 10, 30, 10, 30)
    m[10:15, 19:21] = False              # 2-px wide notch cut into the top edge
    assert not m[12, 20]
    out = morph_close(m, 5)
    assert out[12, 19] and out[12, 20] and out[14, 20]   # notch interior sealed
    # a small enclosed crack is sealed by a 3x3 closing as well
    c = _rect(40, 40, 10, 30, 10, 30)
    c[18:20, 19:21] = False
    assert morph_close(c, 3)[18:20, 19:21].all()
    assert not out[5, 5]                 # exterior background stays background


def test_fill_holes_fills_enclosed_hole_only():
    m = _rect(40, 40, 8, 32, 8, 32)
    m[18:22, 18:22] = False
    out = fill_holes(m)
    assert out[18:22, 18:22].all()
    assert out.sum() == 24 * 24
    assert not out[0, 0] and not out[39, 39]


def test_fill_holes_object_touching_image_border():
    m = np.zeros((30, 30), bool)
    m[0:20, 0:20] = True                 # touches the top and left image borders
    m[5:8, 5:8] = False                  # enclosed hole
    m[0:3, 10:12] = False                # notch open to the top border -> connected to exterior background
    out = fill_holes(m)
    assert out[5:8, 5:8].all()
    assert not out[0:3, 10:12].any()
    assert not out[25, 25]


def test_fill_holes_ring_touching_all_borders():
    m = np.ones((20, 20), bool)
    m[8:12, 8:12] = False
    assert fill_holes(m).all()


def test_keep_largest_component_drops_islands_and_handles_empty():
    m = _rect(40, 40, 10, 30, 10, 30)
    m[2:5, 34:38] = True
    m[36, 2] = True
    out = keep_largest_component(m)
    assert out[10:30, 10:30].all() and out.sum() == 400
    z = np.zeros((5, 5), bool)
    e = keep_largest_component(z)
    assert e.dtype == bool and not e.any() and e.shape == z.shape


def test_postprocess_all_disabled_is_noop():
    m = _speck_hole_island()
    out = postprocess_mask(m)
    assert np.array_equal(out, m) and out is not m


def test_postprocess_all_enabled_cleans_specks_holes_islands():
    m = _speck_hole_island()
    out = postprocess_mask(m, open_k=3, close_k=3, do_fill_holes=True, largest_cc=True)
    assert not out[5, 5] and not out[52:54, 70:72].any() and not out[3:8, 70:75].any()
    assert out[25:35, 35:45].all()
    assert out[17:43, 22:58].all()   # main object kept (elliptical kernels only round its corners)


def test_postprocess_config_from_default_yaml():
    cfg = PostprocessConfig.from_config(load_config())
    assert cfg.enabled is False
    assert (cfg.open_kernel, cfg.close_kernel, cfg.fill_holes, cfg.largest_cc) == (3, 3, True, True)
    m = _speck_hole_island()
    assert np.array_equal(cfg(m), m)                     # disabled -> unchanged
    cleaned = cfg(m, force=True)                         # Ablation A4 uses the same settings
    assert not cleaned[5, 5] and cleaned[25:35, 35:45].all() and not cleaned[3:8, 70:75].any()
    on = PostprocessConfig.from_config({"postprocess": {"enabled": True, "open_kernel": 0, "largest_cc": False}})
    assert on.enabled and on.open_kernel == 0 and on.largest_cc is False
    assert on(m)[3:8, 70:75].all()                       # largest_cc off -> island kept
