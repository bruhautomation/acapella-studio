"""Acapella Studio.

ASIO has to be switched on before `sounddevice` is imported anywhere, so it
happens here -- importing any part of this package is enough.
"""
import os as _os

from .version import __version__  # noqa: F401  (re-exported)

if _os.environ.get("ACAPELLA_NO_ASIO") != "1":
    from .audio.asio import enable as _enable_asio

    _enable_asio()
