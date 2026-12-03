import numpy as np

from annotool.data.coco_io import bbox_xyxy, mask_to_rle, rle_to_mask


def test_rle_roundtrip_is_lossless_and_json_safe():
    rng = np.random.default_rng(0)
    m = rng.random((37, 53)) > 0.6
    rle = mask_to_rle(m)
    assert isinstance(rle["counts"], str)
    assert list(rle["size"]) == [37, 53]
    assert np.array_equal(rle_to_mask(rle), m)


def test_bbox_xywh_to_xyxy():
    out = bbox_xyxy({"bbox": [10, 20, 30, 40]})
    assert out.tolist() == [10, 20, 40, 60]
