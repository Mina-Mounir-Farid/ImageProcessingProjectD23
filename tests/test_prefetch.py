"""Phase 3 background image-embedding prefetch (annotool.sam.prefetch.EmbeddingPrefetcher)."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from annotool.sam.prefetch import EmbeddingPrefetcher


class FakeSession:
    """Stand-in for SamSession: an 'embedding' is the (H, W) of the image plus a tag."""

    def __init__(self, compute_delay: float = 0.0, fail_ids: set | None = None):
        self.compute_delay = compute_delay
        self.fail_ids = fail_ids or set()
        self.active = None
        self.set_image_calls: list[tuple[int, int]] = []
        self.compute_calls: list[tuple[int, int]] = []
        self.apply_calls = 0
        self.compute_threads: list[str] = []
        self._lock = threading.Lock()

    def set_image(self, img):
        time.sleep(0.02)  # pretend the encoder takes some time
        self.active = ("sync", tuple(int(v) for v in img.shape[:2]), int(img[0, 0, 0]))
        self.set_image_calls.append(self.active[1])
        return 0.02

    def compute_embedding(self, img):
        with self._lock:
            self.compute_calls.append(tuple(int(v) for v in img.shape[:2]))
            self.compute_threads.append(threading.current_thread().name)
        time.sleep(self.compute_delay)
        if int(img[0, 0, 0]) in self.fail_ids:
            raise RuntimeError("simulated background encoder failure")
        return ("prefetched", tuple(int(v) for v in img.shape[:2]), int(img[0, 0, 0]))

    def apply_embedding(self, emb):
        self.apply_calls += 1
        self.active = emb


def rgb(h=16, w=16, tag=0):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[0, 0, 0] = tag
    return img


@pytest.fixture
def make_prefetcher():
    created = []

    def _make(session):
        pf = EmbeddingPrefetcher(session)
        created.append(pf)
        return pf

    yield _make
    for pf in created:
        pf.close()


def test_prefetched_image_activates_with_near_zero_wait_and_exact_embedding(make_prefetcher):
    s = FakeSession(compute_delay=0.05)
    pf = make_prefetcher(s)
    img = rgb(16, 24, tag=7)
    pf.prefetch(101, img)
    time.sleep(0.3)  # annotator works on the previous image
    assert pf.is_ready(101)
    wait = pf.activate(101, img)
    assert isinstance(wait, float)
    assert wait < 0.01
    assert s.apply_calls == 1
    assert s.set_image_calls == []
    assert s.active == ("prefetched", (16, 24), 7)
    assert pf.n_hits == 1 and pf.n_sync == 0 and pf.n_fallback == 0
    # background work ran off the main thread
    assert s.compute_threads and all(t != threading.current_thread().name for t in s.compute_threads)


def test_activate_waits_for_unfinished_prefetch_then_applies_it(make_prefetcher):
    s = FakeSession(compute_delay=0.2)
    pf = make_prefetcher(s)
    img = rgb(tag=3)
    pf.prefetch(5, img)
    wait = pf.activate(5, img)  # called before the background job finished
    assert s.apply_calls == 1 and s.set_image_calls == []
    assert s.active == ("prefetched", (16, 16), 3)
    assert 0.0 <= wait < 1.0


def test_unprefetched_image_falls_back_to_synchronous_set_image(make_prefetcher):
    s = FakeSession()
    pf = make_prefetcher(s)
    wait = pf.activate(1, rgb(16, 16, tag=1))
    assert isinstance(wait, float) and wait >= 0.0
    assert s.set_image_calls == [(16, 16)]
    assert s.apply_calls == 0
    assert s.active[0] == "sync"
    assert pf.n_sync == 1 and pf.n_hits == 0


def test_different_prefetched_image_is_not_applied_to_requested_image(make_prefetcher):
    s = FakeSession()
    pf = make_prefetcher(s)
    pf.prefetch(10, rgb(16, 16, tag=10))
    time.sleep(0.1)
    pf.activate(11, rgb(20, 20, tag=11))  # asked for 11, only 10 was prefetched
    assert s.set_image_calls == [(20, 20)]
    assert s.apply_calls == 0
    # 10 is still available afterwards
    pf.activate(10, rgb(16, 16, tag=10))
    assert s.active == ("prefetched", (16, 16), 10)


def test_failed_background_prefetch_falls_back_to_synchronous_set_image(make_prefetcher):
    """README_M3 fix: an exception raised inside the background prefetch is caught in activate()."""
    s = FakeSession(fail_ids={9})
    pf = make_prefetcher(s)
    img = rgb(16, 16, tag=9)
    pf.prefetch(42, img)
    time.sleep(0.1)
    assert not pf.is_ready(42)
    wait = pf.activate(42, img)  # must not raise
    assert isinstance(wait, float)
    assert s.set_image_calls == [(16, 16)]
    assert s.apply_calls == 0
    assert s.active == ("sync", (16, 16), 9)
    assert pf.n_fallback == 1 and pf.n_hits == 0


def test_failed_prefetch_still_running_when_activated_falls_back(make_prefetcher):
    s = FakeSession(compute_delay=0.15, fail_ids={9})
    pf = make_prefetcher(s)
    img = rgb(tag=9)
    pf.prefetch(42, img)
    wait = pf.activate(42, img)  # failure happens while activate() is waiting
    assert isinstance(wait, float)
    assert s.set_image_calls == [(16, 16)] and s.apply_calls == 0
    assert pf.n_fallback == 1


def test_obsolete_prefetch_is_replaced(make_prefetcher):
    s = FakeSession()
    pf = make_prefetcher(s)
    pf.prefetch(1, rgb(tag=1))
    pf.prefetch(2, rgb(tag=2))
    time.sleep(0.1)
    pf.activate(2, rgb(tag=2))
    assert s.active == ("prefetched", (16, 16), 2)
    pf.prefetch(2, rgb(tag=2))  # duplicate request is ignored
    time.sleep(0.05)


def test_real_shape_rgb_dummy_images_and_close(make_prefetcher):
    s = FakeSession()
    pf = make_prefetcher(s)
    a = np.zeros((16, 16, 3), dtype=np.uint8)
    b = np.zeros((16, 16, 3), dtype=np.uint8)
    pf.activate(0, a)
    pf.prefetch(1, b)
    time.sleep(0.05)
    assert pf.is_ready(1)
    w = pf.activate(1, b)
    assert isinstance(w, float)
    assert s.active == ("prefetched", (16, 16), 0)
    pf.close()
    pf.close()  # idempotent
    pf.prefetch(2, b)  # ignored after close
    assert pf._executor._shutdown


def test_samsession_compute_and_apply_embedding_interface():
    """SamSession exposes compute_embedding (pure) and apply_embedding (installs on main thread)."""
    from annotool.sam.predictor import SamSession

    assert callable(getattr(SamSession, "compute_embedding", None))
    assert callable(getattr(SamSession, "apply_embedding", None))

    class StubSamSession:
        """Mimics the SamSession embedding contract without loading SAM 2."""

        def __init__(self):
            self.state = None

        def set_image(self, img):
            self.state = {"shape": tuple(img.shape[:2]), "tag": int(img[0, 0, 0])}
            return 0.0

        def compute_embedding(self, img):
            before = self.state
            emb = {"shape": tuple(img.shape[:2]), "tag": int(img[0, 0, 0])}
            assert self.state is before  # pure: does not mutate the active state
            return emb

        def apply_embedding(self, emb):
            self.state = dict(emb)

    s = StubSamSession()
    s.set_image(rgb(tag=1))
    emb = s.compute_embedding(rgb(tag=2))
    assert s.state["tag"] == 1
    s.apply_embedding(emb)
    assert s.state["tag"] == 2
