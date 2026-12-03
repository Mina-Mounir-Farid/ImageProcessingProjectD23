import pytest

from annotool.data.make_timing_tasks import counterbalanced_schedule, select_timing_tasks

SPLITS = {"dev": list(range(1, 11)), "test": list(range(100, 160))}
INSTANCES = {i: [i * 10, i * 10 + 1, i * 10 + 2] for i in SPLITS["dev"] + SPLITS["test"]}


def test_sets_sizes_disjoint_and_deterministic():
    a = select_timing_tasks(SPLITS, INSTANCES, n_timed=30, n_practice=5, seed=42)
    b = select_timing_tasks(SPLITS, INSTANCES, n_timed=30, n_practice=5, seed=42)
    assert a == b
    assert len(a["practice"]) == 5 and len(a["S1"]) == 15 and len(a["S2"]) == 15
    s1 = {img for img, _ in a["S1"]}
    s2 = {img for img, _ in a["S2"]}
    assert not s1 & s2 and s1 | s2 <= set(SPLITS["test"])
    assert {img for img, _ in a["practice"]} <= set(SPLITS["dev"])
    assert all(ann in INSTANCES[img] for img, ann in a["S1"] + a["S2"])


def test_exclusion_and_names():
    first = select_timing_tasks(SPLITS, INSTANCES, n_timed=30, n_practice=5, seed=42)
    used = {img for img, _ in first["S1"] + first["S2"]}
    second = select_timing_tasks(SPLITS, INSTANCES, n_timed=30, n_practice=5, seed=43,
                                 names=("S3", "S4"), exclude_images=used)
    assert not {img for img, _ in second["S3"] + second["S4"]} & used


def test_invalid_requests():
    with pytest.raises(ValueError):
        select_timing_tasks(SPLITS, INSTANCES, n_timed=31, n_practice=5, seed=42)
    with pytest.raises(ValueError):
        select_timing_tasks(SPLITS, INSTANCES, n_timed=100, n_practice=5, seed=42)


def test_schedule_is_counterbalanced():
    sched = counterbalanced_schedule(["A1", "A2", "A3", "A4"], ("S1", "S2"))
    for steps in sched.values():
        assert steps[:2] == [["practice", "polygon"], ["practice", "sam"]]
        timed = steps[2:]
        assert {s for s, _ in timed} == {"S1", "S2"} and {m for _, m in timed} == {"polygon", "sam"}
    # every set is done manually by half of the annotators
    manual_s1 = sum(["S1", "polygon"] in s for s in sched.values())
    assert manual_s1 == 2
