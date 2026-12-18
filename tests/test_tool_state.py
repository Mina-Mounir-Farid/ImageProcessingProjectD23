from dataclasses import dataclass

import numpy as np

from annotool.tool.state import POLYGON, SAM, ObjectState


@dataclass
class _Pred:
    masks: np.ndarray
    scores: np.ndarray
    seconds: float = 0.01

    @property
    def best(self):
        return int(np.argmax(self.scores))


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, points=None, labels=None, box=None, mask_input=None, multimask=True):
        self.calls.append({"points": list(points or []), "labels": list(labels or []),
                           "box": None if box is None else list(box), "multimask": multimask})
        n = 3 if multimask else 1
        masks = np.zeros((n, 10, 10), bool)
        masks[:, 2:8, 2:8] = True
        return _Pred(masks, np.array([0.2, 0.9, 0.5][:n]))


def test_single_click_is_multimask_then_single():
    st, f = ObjectState(SAM), _Recorder()
    st.add_point((3, 4), 1, f)
    assert f.calls[-1]["multimask"] and st.cand == 1
    st.add_point((8, 8), 0, f)
    assert not f.calls[-1]["multimask"]
    assert f.calls[-1]["labels"] == [1, 0]
    assert (st.n_pos, st.n_neg) == (1, 1)


def test_box_and_undo_restore_previous_prompts():
    st, f = ObjectState(SAM), _Recorder()
    st.set_box([1, 1, 9, 9], f)
    assert not f.calls[-1]["multimask"]
    st.add_point((5, 5), 1, f)
    st.undo(f)
    assert st.points == [] and st.box is not None
    st.undo(f)
    assert st.box is None and st.pred is None
    assert st.n_undo == 2 and st.n_box == 1


def test_cycle_and_interaction_count():
    st, f = ObjectState(SAM), _Recorder()
    st.add_point((3, 3), 1, f)
    st.cycle()
    assert st.cand == 2 and st.n_cycle == 1
    st.reset()
    assert st.pred is None and st.n_reset == 1
    assert st.n_interactions == 1 + 1 + 1   # click + cycle + reset
    assert st.current_mask(10, 10) is None


def test_polygon_mask_and_counters():
    st = ObjectState(POLYGON)
    for xy in [(2, 2), (7, 2), (7, 7)]:
        st.add_vertex(xy)
    assert st.current_mask(10, 10) is not None
    st.add_vertex((2, 7))
    m = st.current_mask(10, 10)
    assert m.dtype == bool and m[4, 4] and not m[0, 0]
    assert 25 <= m.sum() <= 36
    st.undo()
    assert len(st.vertices) == 3 and st.n_interactions == 5
    c = st.counters()
    assert c["n_vertices"] == 4 and c["n_undo"] == 1
