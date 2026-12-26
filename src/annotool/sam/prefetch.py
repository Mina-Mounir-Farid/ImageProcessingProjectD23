"""Phase 3: background image-embedding prefetch for the interactive annotation tool.

While the annotator works on the current image, the SAM 2 embedding of the next image is computed in a
background thread (EmbeddingPrefetcher). The background thread never writes the active predictor's
state: it calls SamSession.compute_embedding(), which returns the features. When the tool moves to that
image, activate() waits for the result and installs it on the main thread with
SamSession.apply_embedding() (< 1 ms), so the ~0.5 s encoder wait disappears from the annotator's view.
If nothing was prefetched, or the background computation failed, activate() falls back to the normal
synchronous SamSession.set_image().
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class EmbeddingPrefetcher:
    """Prefetches the SAM 2 embedding of one upcoming image on a single background worker."""

    def __init__(self, session: Any):
        self.session = session
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam2-prefetch")
        self._lock = threading.Lock()
        self._image_id: int | None = None
        self._future: Future | None = None
        self._closed = False
        # bookkeeping (for logs / tests)
        self.n_hits = 0        # activations served from a prefetched embedding
        self.n_sync = 0        # activations computed synchronously (not prefetched)
        self.n_fallback = 0    # activations where the background prefetch failed

    # ------------------------------------------------------------------ background
    def prefetch(self, image_id: int, img_rgb: np.ndarray) -> None:
        """Start computing the embedding of image_id in the background (drops obsolete queued work)."""
        image_id = int(image_id)
        img = np.ascontiguousarray(img_rgb)
        with self._lock:
            if self._closed:
                return
            if self._image_id == image_id and self._future is not None:
                return  # already prefetched / being prefetched
            if self._future is not None:
                self._future.cancel()  # only cancels if it has not started yet
            self._image_id = image_id
            self._future = self._executor.submit(self.session.compute_embedding, img)

    def is_ready(self, image_id: int) -> bool:
        """True if the embedding of image_id was prefetched and has finished (without error)."""
        with self._lock:
            fut = self._future if self._image_id == int(image_id) else None
        return bool(fut is not None and fut.done() and not fut.cancelled() and fut.exception() is None)

    def is_pending(self, image_id: int) -> bool:
        """True if image_id is the prefetched image and its embedding is queued or running."""
        with self._lock:
            fut = self._future if self._image_id == int(image_id) else None
        return bool(fut is not None and not fut.done())

    # ------------------------------------------------------------------ main thread
    def activate(self, image_id: int, img_rgb: np.ndarray) -> float:
        """Make image_id the current image of the session. Returns the main-thread wait in seconds."""
        image_id = int(image_id)
        t0 = time.perf_counter()
        with self._lock:
            fut = None
            if self._image_id == image_id and self._future is not None:
                fut = self._future
                self._future, self._image_id = None, None
        if fut is not None:
            try:
                emb = fut.result()
                self.session.apply_embedding(emb)
                self.n_hits += 1
                return time.perf_counter() - t0
            except Exception as exc:  # includes CancelledError: fall back to synchronous embedding
                self.n_fallback += 1
                log.warning("prefetch of image %s failed (%r); falling back to synchronous set_image",
                            image_id, exc)
        self.session.set_image(img_rgb)
        self.n_sync += 1
        return time.perf_counter() - t0

    def close(self) -> None:
        """Shut the background worker down cleanly (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._future is not None:
                self._future.cancel()
            self._future, self._image_id = None, None
        self._executor.shutdown(wait=True)
