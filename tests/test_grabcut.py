import numpy as np

from annotool.baselines.grabcut import grabcut_from_box, grabcut_rect
from annotool.eval.metrics import iou


def test_rect_padding_and_clipping():
    assert grabcut_rect([10, 20, 30, 40], 100, 100, pad=5) == (5, 15, 30, 30)
    x, y, w, h = grabcut_rect([0, 0, 100, 100], 100, 100, pad=5)
    assert (x, y) == (1, 1) and x + w <= 98 and y + h <= 98  # background frame kept


def test_grabcut_segments_bright_disc():
    rng = np.random.default_rng(0)
    h, w = 120, 160
    img = rng.integers(0, 60, size=(h, w, 3)).astype(np.uint8)          # dark textured background
    yy, xx = np.mgrid[:h, :w]
    disc = (yy - 60) ** 2 + (xx - 80) ** 2 <= 35 ** 2
    img[disc] = rng.integers(180, 255, size=(int(disc.sum()), 3)).astype(np.uint8)
    mask, seconds, ok = grabcut_from_box(img, [45, 25, 115, 95], iters=5, pad=5, seed=42)
    assert ok and seconds >= 0
    assert mask.shape == (h, w) and mask.dtype == bool
    assert iou(mask, disc) > 0.9


def test_grabcut_is_deterministic():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, size=(64, 64, 3)).astype(np.uint8)
    a, _, _ = grabcut_from_box(img, [10, 10, 50, 50], seed=42)
    b, _, _ = grabcut_from_box(img, [10, 10, 50, 50], seed=42)
    assert np.array_equal(a, b)
