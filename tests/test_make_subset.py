import pytest

from annotool.data.make_subset import select_subset

PARAMS = dict(n_images=10, n_dev=3, min_area=1024, max_instances_per_image=3, exclude_crowd=True, seed=42)


def _dataset():
    """30 images, each with 4 eligible instances + 1 too-small + 1 crowd; image 31 has none eligible."""
    images, anns, aid = [], [], 1
    for img_id in range(1, 32):
        images.append({"id": img_id, "file_name": f"{img_id:012d}.jpg", "width": 100, "height": 100})
        kinds = [("ok", 2000, 0)] * 4 + [("small", 500, 0), ("crowd", 5000, 1)] if img_id <= 30 \
            else [("small", 500, 0), ("crowd", 5000, 1)]
        for kind, area, crowd in kinds:
            anns.append({"id": aid, "image_id": img_id, "category_id": 1, "area": area,
                         "iscrowd": crowd, "bbox": [0, 0, 10, 10], "kind": kind})
            aid += 1
    return {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "thing"}]}


def test_deterministic_for_same_seed():
    ds = _dataset()
    assert select_subset(ds, **PARAMS) == select_subset(ds, **PARAMS)


def test_seed_changes_selection():
    ds = _dataset()
    other = dict(PARAMS, seed=7)
    assert select_subset(ds, **PARAMS) != select_subset(ds, **other)


def test_split_sizes_and_disjointness():
    splits, instances = select_subset(_dataset(), **PARAMS)
    assert len(splits["dev"]) == 3 and len(splits["test"]) == 7
    assert not set(splits["dev"]) & set(splits["test"])
    assert set(instances) == set(splits["dev"]) | set(splits["test"])


def test_filters_and_instance_cap():
    ds = _dataset()
    kind = {a["id"]: a["kind"] for a in ds["annotations"]}
    splits, instances = select_subset(ds, **PARAMS)
    assert 31 not in instances  # image with no eligible instance is never drawn
    for anns in instances.values():
        assert 1 <= len(anns) <= 3
        assert anns == sorted(anns)
        assert all(kind[a] == "ok" for a in anns)


def test_rejects_bad_parameters():
    ds = _dataset()
    with pytest.raises(ValueError):
        select_subset(ds, **dict(PARAMS, n_dev=10))
    with pytest.raises(ValueError):
        select_subset(ds, **dict(PARAMS, n_images=100))
