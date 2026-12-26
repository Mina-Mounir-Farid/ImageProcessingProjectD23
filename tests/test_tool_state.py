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


# ---------------------------------------------------------------- Phase 3: iterative mask-logit refinement
@dataclass
class _PredL:
    masks: np.ndarray
    scores: np.ndarray
    logits: np.ndarray
    seconds: float = 0.01

    @property
    def best(self):
        return int(np.argmax(self.scores))


class _LogitRecorder:
    """Fake SAM predictor that records mask_input and returns distinct logits per candidate."""

    def __init__(self):
        self.calls = []
        self.n_calls = 0

    def __call__(self, points=None, labels=None, box=None, mask_input=None, multimask=True):
        self.calls.append({"points": list(points or []), "labels": list(labels or []),
                           "box": None if box is None else list(box), "multimask": multimask,
                           "mask_input": None if mask_input is None else np.array(mask_input, copy=True)})
        n = 3 if multimask else 1
        masks = np.zeros((n, 10, 10), bool)
        masks[:, 2:8, 2:8] = True
        # logits encode (call index, candidate index) so tests can tell which candidate was fed back
        logits = np.stack([np.full((4, 4), 10.0 * self.n_calls + i, np.float32) for i in range(n)])
        self.n_calls += 1
        scores = np.array([0.2, 0.9, 0.5][:n]) if n == 3 else np.array([0.8])
        return _PredL(masks, scores, logits)


def test_first_click_has_no_mask_input_and_is_multimask():
    st, f = ObjectState(SAM), _LogitRecorder()
    assert st.feed_previous_logits is True          # Phase 3 default
    st.add_point((3, 4), 1, f)
    assert f.calls[-1]["mask_input"] is None and f.calls[-1]["multimask"]
    assert st.cand == 1 and not st.last_used_mask_input


def test_second_click_feeds_displayed_candidate_logits_after_cycle():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    pred1 = st.pred
    st.cycle()                                     # cand 1 -> 2 (user picks cand 3/3)
    assert st.cand == 2
    st.add_point((8, 8), 0, f)                     # corrective negative click
    call = f.calls[-1]
    assert call["mask_input"] is not None
    assert call["mask_input"].shape == (4, 4)
    np.testing.assert_array_equal(call["mask_input"], pred1.logits[2])
    assert not np.array_equal(call["mask_input"], pred1.logits[1])   # not the model's best, the displayed one
    assert not call["multimask"] and st.last_used_mask_input
    # a third click feeds the logits of the refined mask
    pred2 = st.pred
    st.add_point((5, 5), 1, f)
    np.testing.assert_array_equal(f.calls[-1]["mask_input"], pred2.logits[st.cand])


def test_second_click_without_cycle_feeds_best_candidate_logits():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    pred1, best = st.pred, st.cand
    st.add_point((6, 6), 1, f)
    np.testing.assert_array_equal(f.calls[-1]["mask_input"], pred1.logits[best])


def test_feed_previous_logits_false_keeps_phase2_behaviour():
    st, f = ObjectState(SAM, feed_previous_logits=False), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    st.cycle()
    st.add_point((8, 8), 0, f)
    assert f.calls[0]["mask_input"] is None
    assert f.calls[-1]["mask_input"] is None and not st.last_used_mask_input


def test_reset_clears_previous_logits():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    st.add_point((8, 8), 0, f)
    assert f.calls[-1]["mask_input"] is not None
    st.reset()
    assert st.pred is None and not st.last_used_mask_input
    st.add_point((2, 2), 1, f)
    assert f.calls[-1]["mask_input"] is None and f.calls[-1]["multimask"]


def test_box_and_point_refinement():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.set_box([1, 1, 9, 9], f)                     # first prompt is a box: nothing to refine
    assert f.calls[-1]["mask_input"] is None and not f.calls[-1]["multimask"]
    pred_box = st.pred
    st.add_point((5, 5), 0, f)                     # corrective click after the box
    np.testing.assert_array_equal(f.calls[-1]["mask_input"], pred_box.logits[0])
    # click first, then a box: the box refines the clicked mask
    st2, g = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st2.add_point((3, 4), 1, g)
    st2.cycle()
    pred1 = st2.pred
    st2.set_box([1, 1, 9, 9], g)
    np.testing.assert_array_equal(g.calls[-1]["mask_input"], pred1.logits[2])
    assert not g.calls[-1]["multimask"]


def test_undo_restores_previous_prediction_without_repredicting():
    # Phase 3 exact undo: undo restores the saved previous state instead of re-running SAM 2
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    pred1 = st.pred
    st.add_point((8, 8), 0, f)
    n = len(f.calls)
    st.undo(f)                                     # back to the single click -> exact first prediction
    assert len(f.calls) == n and st.pred is pred1
    assert len(st.pred.scores) == 3 and st.n_predict == 2
    st.undo(f)
    assert len(f.calls) == n
    assert st.pred is None and not st.last_used_mask_input


def test_missing_logits_attribute_is_safe():
    st, f = ObjectState(SAM), _Recorder()          # _Pred has no logits (older fakes)
    st.add_point((3, 4), 1, f)
    st.add_point((8, 8), 0, f)
    assert not f.calls[-1]["multimask"]


# ---------------------------------------------------------------- Phase 3: exact undo
def test_exact_undo_after_cycle_restores_chosen_candidate_and_pred():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)                     # Click 1 -> 3 candidates
    pred1 = st.pred
    while st.cand != 0:                            # press m until cand 1/3 is displayed
        st.cycle()
    assert st.cand == 0 and len(pred1.scores) == 3
    st.add_point((8, 8), 1, f)                     # Click 2 -> refined single mask
    assert len(st.pred.scores) == 1 and st.last_used_mask_input
    n_calls, n_predict, dec = len(f.calls), st.n_predict, st.decoder_s
    st.undo(f)
    assert st.pred is pred1                        # exact same prediction object (same masks + logits)
    assert st.cand == 0                            # exact candidate chosen with m (cand 1/3)
    assert st.points == [(3.0, 4.0)] and st.labels == [1]
    assert not st.last_used_mask_input
    assert len(f.calls) == n_calls and st.n_predict == n_predict and st.decoder_s == dec   # 0 decoder calls
    assert st.n_undo == 1
    # the next corrective click refines the restored, chosen candidate again
    st.add_point((6, 6), 1, f)
    np.testing.assert_array_equal(f.calls[-1]["mask_input"], pred1.logits[0])


def test_exact_undo_multi_step_refinement():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    s1 = (st.pred, st.cand, list(st.points), list(st.labels), st.last_used_mask_input)
    st.cycle()
    s1 = (st.pred, st.cand, list(st.points), list(st.labels), st.last_used_mask_input)
    st.add_point((8, 8), 1, f)
    s2 = (st.pred, st.cand, list(st.points), list(st.labels), st.last_used_mask_input)
    st.add_point((5, 2), 0, f)
    s3 = (st.pred, st.cand, list(st.points), list(st.labels), st.last_used_mask_input)
    assert s3[0] is not s2[0] and s2[0] is not s1[0]
    n_calls = len(f.calls)

    def now():
        return (st.pred, st.cand, list(st.points), list(st.labels), st.last_used_mask_input)

    def same(a, b):
        return a[0] is b[0] and a[1:] == b[1:]

    st.undo(f)
    assert same(now(), s2)
    np.testing.assert_array_equal(st.pred.logits, s2[0].logits)
    st.undo(f)
    assert same(now(), s1) and st.cand == s1[1]
    np.testing.assert_array_equal(st.pred.logits, s1[0].logits)
    st.undo(f)
    assert st.pred is None and st.points == [] and st.labels == [] and st.cand == 0
    assert st.undo(f) is None                      # empty history -> safe no-op
    assert st.pred is None and st.n_undo == 3
    assert len(f.calls) == n_calls                  # no predict() during any undo


def test_exact_undo_after_box_and_point():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.set_box([1, 1, 9, 9], f)
    pred_box, box = st.pred, st.box.copy()
    st.add_point((5, 5), 0, f)
    n_calls = len(f.calls)
    st.undo(f)
    assert st.pred is pred_box and st.cand == 0
    assert st.points == [] and st.labels == []
    np.testing.assert_array_equal(st.box, box)
    assert len(f.calls) == n_calls
    st.undo()                                      # predict argument is optional
    assert st.box is None and st.pred is None
    assert len(f.calls) == n_calls and st.n_undo == 2


def test_exact_undo_point_then_box():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    st.cycle()
    pred1, cand1 = st.pred, st.cand
    st.set_box([1, 1, 9, 9], f)
    n_calls = len(f.calls)
    st.undo(f)
    assert st.pred is pred1 and st.cand == cand1 and st.box is None
    assert st.points == [(3.0, 4.0)]
    assert len(f.calls) == n_calls


def test_reset_clears_undo_history():
    st, f = ObjectState(SAM, feed_previous_logits=True), _LogitRecorder()
    st.add_point((3, 4), 1, f)
    st.add_point((8, 8), 0, f)
    st.reset()
    assert st.undo_stack == []
    n_calls = len(f.calls)
    st.undo(f)
    assert st.pred is None and st.points == [] and st.n_undo == 0
    assert len(f.calls) == n_calls
    # new prompts after reset start a fresh undo history
    st.add_point((2, 2), 1, f)
    pred = st.pred
    st.add_point((7, 7), 1, f)
    st.undo(f)
    assert st.pred is pred and st.points == [(2.0, 2.0)]


def test_polygon_exact_undo_removes_last_vertex():
    st = ObjectState(POLYGON)
    for xy in [(2, 2), (7, 2), (7, 7), (2, 7)]:
        st.add_vertex(xy)
    st.undo()
    assert st.vertices == [(2.0, 2.0), (7.0, 2.0), (7.0, 7.0)]
    st.undo()
    st.undo()
    assert st.vertices == [(2.0, 2.0)] and st.current_mask(10, 10) is None
    st.undo()
    assert st.vertices == []
    st.undo()                                      # no-op on empty history
    assert st.vertices == [] and st.n_undo == 4
    st.add_vertex((1, 1))
    st.reset()
    st.undo()
    assert st.vertices == [] and st.n_undo == 4
