"""One BLAS thread for the engine's small matrices.

The arranging engine multiplies matrices of a few dozen rows; OpenBLAS would start a thread per core for each,
and those threads spin. In the app that competes with the audio thread for nothing; with several processes
(a test run on every core) it made a 0.3 s arrangement take 4 s of CPU. :func:`one_thread` limits BLAS to one
thread while the engine runs (threadpoolctl when it is installed; otherwise it does nothing).
"""
from __future__ import annotations

import contextlib

_CONTROLLER = None
_TRIED = False


def one_thread():
    global _CONTROLLER, _TRIED
    if not _TRIED:
        _TRIED = True
        try:
            from threadpoolctl import ThreadpoolController

            _CONTROLLER = ThreadpoolController()
        except Exception:  # noqa: BLE001 - optional
            _CONTROLLER = None
    if _CONTROLLER is None:
        return contextlib.nullcontext()
    return _CONTROLLER.limit(limits=1, user_api="blas")
