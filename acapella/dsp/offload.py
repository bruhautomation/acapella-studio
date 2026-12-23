"""Heavy analysis in worker processes, so playback and the window stay smooth.

Python lets only one thread run Python code at a time. The audio callback is Python too and needs that
turn every few milliseconds; pitch analysis (librosa's pYIN, compiled with numba *without* releasing the
lock) holds it for tens of seconds on a four-minute take. So the first time a part was tuned, playback
crackled and stuttered and the window froze -- worse the more parts were tuned at once.

Run in a separate process instead, the work holds a lock of its own: this process only *waits* for the
result, and waiting does not hold the lock. Several takes are analysed at once, one per worker.

Off by default (tests, scripts): the app turns it on at start-up with :func:`enable`. Any failure to use
the workers -- a broken pool, something that cannot be pickled -- falls back to running in this process,
so the only thing at stake is smoothness, never the result.
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
import threading
from typing import Any, Callable

_POOL: cf.ProcessPoolExecutor | None = None
_LOCK = threading.Lock()
_ENABLED = False


def enable(on: bool = True) -> None:
    global _ENABLED
    _ENABLED = bool(on) and os.environ.get("ACAPELLA_INPROCESS") != "1"


def enabled() -> bool:
    return _ENABLED


def workers() -> int:
    # Enough to analyse a five-part song at once on a multi-core machine; two cores left for the
    # audio, the window and the render thread.
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def _pool() -> cf.ProcessPoolExecutor:
    global _POOL
    with _LOCK:
        if _POOL is None:
            _POOL = cf.ProcessPoolExecutor(max_workers=workers(), mp_context=mp.get_context("spawn"),
                                           initializer=_watch_parent)
        return _POOL


def _watch_parent() -> None:
    """In each worker: leave when the app is gone. A worker otherwise outlives an app that crashed or was
    killed -- forever, idle, holding memory (found 34 such orphans after interrupted runs)."""
    parent = mp.parent_process()
    if parent is None:
        return

    def watch() -> None:
        parent.join()              # returns when the parent process ends, however it ends
        os._exit(0)

    threading.Thread(target=watch, daemon=True, name="watch-parent").start()


def _reset() -> None:
    global _POOL
    with _LOCK:
        pool, _POOL = _POOL, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def submit(fn: Callable, *args: Any, **kwargs: Any) -> cf.Future:
    """Start ``fn(*args, **kwargs)`` in a worker (or run it now, if offloading is off or unavailable)."""
    if _ENABLED:
        try:
            return _pool().submit(fn, *args, **kwargs)
        except Exception:  # noqa: BLE001 - shut down / broken: run it here instead
            _reset()
    done: cf.Future = cf.Future()
    try:
        done.set_result(fn(*args, **kwargs))
    except BaseException as exc:  # noqa: BLE001
        done.set_exception(exc)
    return done


def call(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)`` in a worker process, waiting for it without holding the lock."""
    fut = submit(fn, *args, **kwargs)
    try:
        return fut.result()
    except (cf.process.BrokenProcessPool, cf.CancelledError, EOFError, OSError):
        _reset()
        return fn(*args, **kwargs)


def warm_up() -> None:
    """Start the workers and load the analysis code in them now, while nothing is waiting on them."""
    if _ENABLED:
        try:
            for _ in range(workers()):
                _pool().submit(_import_analysis)
            _pool().submit(_compile_kernels)
        except Exception:  # noqa: BLE001
            _reset()


def _import_analysis() -> bool:
    from . import analysis  # noqa: F401  (librosa, numba: the slow imports)

    return True


def _compile_kernels() -> bool:
    """Compile what the window's own process runs, into numba's cache on disk. After an install or an
    update the first tuned note or beatbox conversion otherwise compiled it on the spot, with the
    window frozen for up to ten seconds. Once cached, this takes no time."""
    import numpy as np

    from . import beatbox_transcribe, psola

    sr = 22050
    tone = np.sin(2 * np.pi * 220.0 * np.arange(sr // 2) / sr).astype(np.float32)
    psola.process(tone, sr, np.array([0.0, 0.5]), np.array([220.0, 220.0]), np.array([True, True]))
    beatbox_transcribe.track_beats(np.arange(16) * 0.5, np.ones(16), 8.0, 120.0, 0.0)
    return True


def shutdown() -> None:
    _reset()
