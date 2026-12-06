import numpy as np
import pandas as pd
import pytest

from annotool.eval.metrics import (bootstrap_ci, bootstrap_ratio_ci, first_click_point, interior_point, iou,
                                   iou_at_k, noc, size_bucket, summarize)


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
