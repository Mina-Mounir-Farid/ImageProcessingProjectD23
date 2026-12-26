import pandas as pd

from annotool.eval.make_m3_tables import by_category, by_size_table, cumulative_latency, latency_table, main_table


def _per_instance(with_small=False):
    rows = []
    for ann_id, image_id in [(1, 10), (2, 10), (3, 11), (4, 12)]:
        base = {"image_id": image_id, "ann_id": ann_id, "category": "cat_a" if ann_id < 3 else "cat_b",
                "size_bucket": "large" if ann_id % 2 else "medium"}
        rows.append({**base, "method": "grabcut", "k": 0, "iou": 0.6, "boundary_iou": 0.4, "latency_s": 1.0})
        rows.append({**base, "method": "sam_box", "k": 0, "iou": 0.85, "boundary_iou": 0.7, "latency_s": 0.05})
        curve = [0.7, 0.8, 0.88, 0.91, 0.91] if ann_id != 4 else [0.5, 0.6, 0.6, 0.7, 0.8]
        for k, v in enumerate(curve, start=1):
            rows.append({**base, "method": "sam_clicks", "k": k, "iou": v, "boundary_iou": v - 0.1,
                         "latency_s": 0.02 * k})
    return pd.DataFrame(rows)


def test_m3_main_table_has_boundary_iou_and_latency():
    t = main_table(_per_instance(), n_boot=100, seed=0, ks=[1, 3, 5])
    assert list(t["Method"]) == ["GrabCut (box)", "SAM 2 (box)", "SAM 2 (1 click)", "SAM 2 (3 clicks)", "SAM 2 (5 clicks)"]
    assert t.loc[0, "mBIoU [95% CI]"].startswith("0.400")
    assert t.loc[0, "Median latency"] == "1000 ms"


def test_m3_cumulative_click_latency():
    df = _per_instance()
    cum = cumulative_latency(df)
    c = df[(df["method"] == "sam_clicks") & (df["ann_id"] == 1)].sort_values("k")
    assert abs(cum.loc[c.index[-1]] - (0.02 + 0.04 + 0.06 + 0.08 + 0.10)) < 1e-12


def test_m3_by_size_and_category_include_boundary():
    df = _per_instance()
    s = by_size_table(df, n_boot=50, seed=0)
    assert "small n" in s.columns and int(s.loc[0, "small n"]) == 0 and s.loc[0, "small mIoU [95% CI]"] == "--"
    assert "medium mBIoU [95% CI]" in s.columns
    c = by_category(df)
    assert "GrabCut (box) mBIoU" in c.columns and "SAM 2 (3 clicks) mIoU" in c.columns


def test_m3_latency_percentiles():
    lat = latency_table(_per_instance(), pd.DataFrame({"image_id": [10, 11], "embed_s": [0.5, 0.7]}))
    assert "p95" in lat.columns and lat.iloc[0]["Median"] == "600.0 ms"
