import numpy as np
import pandas as pd
import pytest

from annotool.eval.metrics import (bootstrap_ci, bootstrap_ratio_ci, boundary_iou, boundary_width, first_click_point,
                                   interior_point, iou, iou_at_k, mask_to_boundary, noc, size_bucket, summarize)


def test_iou_identical_disjoint_partial():
    a = np.zeros((10, 10), bool)
    a[:, :6] = True
    b = np.zeros((10, 10), bool)
    b[:, 3:9] = True
    assert iou(a, a) == 1.0
    assert iou(a, ~a) == 0.0
    assert iou(a, b) == pytest.approx(1 / 3)  # 3 shared columns / 9 covered columns


def test_iou_empty_and_shape_mismatch():
    z = np.zeros((4, 4), bool)
    assert iou(z, z) == 1.0
    with pytest.raises(ValueError):
        iou(z, np.zeros((4, 5), bool))


def test_first_click_is_deepest_interior_point():
    m = np.zeros((21, 31), bool)
    m[5:16, 5:16] = True  # 11 x 11 square centred at (10, 10) -> unique maximum
    x, y = first_click_point(m)
    assert m[y, x]
    assert (x, y) == (10, 10)


def test_interior_point_mask_touching_border():
    m = np.ones((5, 5), bool)  # padding makes the image border count as boundary
    assert interior_point(m) == (2, 2)


def test_interior_point_l_shape_stays_inside():
    m = np.zeros((40, 40), bool)
    m[0:40, 0:8] = True
    m[32:40, 0:40] = True
    x, y = interior_point(m)
    assert m[y, x]


def test_interior_point_empty_raises():
    with pytest.raises(ValueError):
        interior_point(np.zeros((3, 3), bool))


def test_size_bucket():
    assert size_bucket(1024) == "medium"
    assert size_bucket(96 * 96 - 1) == "medium"
    assert size_bucket(96 * 96) == "large"


def test_summarize_grouped_and_global():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1.0, 3.0, 5.0]})
    grouped = summarize(df, ["v"], by=["g"])
    assert grouped.loc[grouped.g == "a", "v_mean"].item() == 2.0
    overall = summarize(df, ["v"])
    assert overall["v_count"].item() == 3
    assert overall["v_median"].item() == 3.0


def test_noc_and_iou_at_k():
    curve = [0.5, 0.8, 0.86, 0.95]
    assert noc(curve, 0.85) == (3, False)
    assert noc(curve, 0.90) == (4, False)
    assert noc(curve, 0.99) == (4, True)
    assert noc(curve, 0.99, max_clicks=20) == (20, True)
    assert noc(curve, 0.90, max_clicks=3) == (3, True)
    assert iou_at_k(curve, 1) == 0.5 and iou_at_k(curve, 10) == 0.95


def test_bootstrap_ci_properties():
    vals = np.array([0.2, 0.4, 0.6, 0.8] * 10)
    m, lo, hi = bootstrap_ci(vals, n_boot=500, seed=0)
    assert m == pytest.approx(0.5) and lo < m < hi
    groups = np.repeat(np.arange(20), 2)
    m2, lo2, hi2 = bootstrap_ci(vals, groups=groups, n_boot=500, seed=0)
    assert m2 == pytest.approx(0.5) and lo2 <= m2 <= hi2
    assert bootstrap_ci([0.7], n_boot=100) == (0.7, 0.7, 0.7)
    assert np.isnan(bootstrap_ci([])[0])


def test_bootstrap_ratio_ci():
    manual = np.full(20, 60.0)
    tool = np.full(20, 15.0)
    r, lo, hi = bootstrap_ratio_ci(manual, tool, n_boot=200, seed=0)
    assert r == pytest.approx(4.0) and lo == pytest.approx(4.0) and hi == pytest.approx(4.0)


# --------------------------------------------------------------------------- Phase 3: Boundary IoU
def _square(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_boundary_iou_identical_is_one():
    a = _square(200, 300, 40, 160, 60, 240)
    assert boundary_iou(a, a) == 1.0
    assert boundary_iou(a, a, dilation_ratio=0.05) == 1.0


def test_boundary_iou_disjoint_is_zero():
    a = _square(200, 300, 20, 80, 20, 80)
    b = _square(200, 300, 120, 180, 200, 280)
    assert boundary_iou(a, b) == 0.0


def test_boundary_iou_empty_matches_iou_convention():
    z = np.zeros((50, 60), bool)
    a = _square(50, 60, 10, 40, 10, 50)
    assert boundary_iou(z, z) == iou(z, z) == 1.0
    assert boundary_iou(z, a) == iou(z, a) == 0.0
    assert boundary_iou(a, z) == iou(a, z) == 0.0
    with pytest.raises(ValueError):
        boundary_iou(z, np.zeros((50, 61), bool))


def test_boundary_width_is_two_percent_of_diagonal():
    assert boundary_width((300, 400)) == 10       # diag 500 -> 10
    assert boundary_width((10, 10)) == 1          # at least 1 px
    assert boundary_width((480, 640), 0.01) == 8  # diag 800 -> 8


def test_mask_to_boundary_band_thickness():
    a = _square(300, 400, 50, 250, 50, 350)       # d = 10
    band = mask_to_boundary(a)
    assert band.dtype == bool
    assert band[150, 50] and band[150, 59] and not band[150, 60]   # 10 px band from the left edge
    assert not band[150, 200]                                      # interior is not boundary
    assert not band[10, 10]                                        # background is not boundary
    assert np.array_equal(band, band & a)


def test_boundary_iou_shift_sensitivity():
    # large square shifted by 6 px: most of the area still overlaps, but the edges do not
    a = _square(400, 400, 50, 350, 50, 350)
    b = _square(400, 400, 50, 350, 56, 356)
    m, bm = iou(a, b), boundary_iou(a, b)
    assert m > 0.85
    assert bm < m
    assert m - bm > 0.2


def test_boundary_iou_jagged_edge_sensitivity():
    a = _square(400, 400, 50, 350, 50, 350)
    b = a.copy()
    for y in range(50, 350, 8):          # small teeth cut out of the left edge
        b[y:y + 4, 50:56] = False
    m, bm = iou(a, b), boundary_iou(a, b)
    assert m > 0.9
    assert bm < m


def test_boundary_includes_pixels_touching_image_border():
    full = np.ones((100, 100), bool)      # d = round(0.02 * sqrt(2) * 100) = 3
    band = mask_to_boundary(full)
    assert boundary_width(full.shape) == 3
    assert band[0, :].all() and band[-1, :].all() and band[:, 0].all() and band[:, -1].all()
    assert band[2, 50] and not band[3, 50]
    assert not band[50, 50]
    # a mask filling the left half: the image-border side of the object is part of its boundary band
    half = _square(100, 100, 0, 100, 0, 50)
    hb = mask_to_boundary(half)
    assert hb[50, 0] and hb[0, 25] and hb[99, 25]
    assert hb[50, 49] and not hb[50, 25]
