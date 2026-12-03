import numpy as np
import pandas as pd
import pytest

from annotool.eval.metrics import first_click_point, interior_point, iou, size_bucket, summarize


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
