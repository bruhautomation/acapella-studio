"""A real VST3 editor opened through the real audio server, the way the app does it.

The app asks for a plug-in window from its GUI thread, passing its own window as the
owner, and (before) waited there for the reply. The server made the plug-in window
owned by Acapella Studio's window across processes, which needs Acapella Studio's GUI thread -- the
one waiting -- so every open hung for the call's full 30 s and failed with "the
real-time engine did not answer 'plugin_window'". This opens one from a thread that
owns a real native window and is blocked in the call, exactly like the app's.

Skipped where there is no server build, no Windows or no VST3 installed. Opens no
audio device and touches no network.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "windows" if sys.platform == "win32" else "offscreen")

from acapella.audio import realtime as rt  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "win32" or not rt.server_available(),
                                reason="needs the Windows audio server build")

#: Small, quick effects first: any one installed will do.
CANDIDATES = ("ZL Equalizer 2", "DragonflyRoomReverb", "Dexed", "OB-Xf", "Surge XT Effects", "Surge XT")
LIMIT_S = 8.0


def _a_plugin():
    from acapella.fx import plugins as vst

    found = {p.name: p for p in vst.scan([], deep=False, files=[])}
    for name in CANDIDATES:
        if name in found:
            return found[name]
    return next(iter(found.values()), None)


def test_a_plugin_window_opens_promptly_with_strata_as_owner():
    plugin = _a_plugin()
    if plugin is None:
        pytest.skip("no VST3 plug-ins installed")
    if os.environ.get("QT_QPA_PLATFORM") != "windows":
        pytest.skip("needs a real native owner window")
    from PySide6.QtWidgets import QApplication, QWidget

    app = QApplication.instance() or QApplication([])
    owner = QWidget()
    owner.setWindowTitle("Acapella Studio (owner)")
    owner.resize(300, 200)
    owner.show()
    app.processEvents()
    conn = rt.Connection()
    conn.start()
    try:
        conn.call("scene_reset")
        t0 = time.monotonic()
        # Called on the owner window's own thread, which blocks here -- as the app's did.
        reply = conn.call("plugin_window", timeout=30.0, instance="test-inst", track="",
                          title=f"{plugin.name}: test", plugin_path=plugin.path, plugin_state="",
                          owner=str(int(owner.winId())))
        took = time.monotonic() - t0
        assert reply.get("opened"), reply
        assert took < LIMIT_S, f"{plugin.name}'s window took {took:.1f} s"
        assert int(reply.get("hwnd", 0)) != 0, "the app needs the handle to keep it above"
        # The server still answers at once while the window is up.
        t1 = time.monotonic()
        conn.call("ping")
        assert time.monotonic() - t1 < 2.0
        conn.call("plugin_window", instance="test-inst", close=True)
    finally:
        conn.close()
        owner.close()
