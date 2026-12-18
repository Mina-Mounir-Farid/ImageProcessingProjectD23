import json

import numpy as np

from annotool.data.coco_io import mask_to_rle
from annotool.tool.session_log import SessionLogger, done_ann_ids, export_coco_results, load_sessions, read_jsonl


def test_log_resume_and_export(tmp_path):
    p = tmp_path / "A1_sam_S1.jsonl"
    m = np.zeros((5, 6), bool)
    m[1:3, 2:5] = True
    with SessionLogger(p) as log:
        log.write({"ann_id": 11, "image_id": 1, "category_id": 3, "skipped": False, "rle": mask_to_rle(m)})
        log.write({"ann_id": 12, "image_id": 1, "category_id": 3, "skipped": True, "rle": None})
    with SessionLogger(p) as log:                     # append on resume
        log.write({"ann_id": 13, "image_id": 2, "category_id": 4, "skipped": False, "rle": mask_to_rle(m)})

    assert [r["ann_id"] for r in read_jsonl(p)] == [11, 12, 13]
    assert done_ann_ids(p) == {11, 12, 13}
    assert done_ann_ids(tmp_path / "missing.jsonl") == set()

    out = export_coco_results(p)
    res = json.loads(out.read_text())
    assert [r["target_ann_id"] for r in res] == [11, 13]
    assert res[0]["segmentation"]["size"] == [5, 6] and res[0]["score"] == 1.0

    df = load_sessions([p])
    assert len(df) == 3 and set(df["source"]) == {p.name}
