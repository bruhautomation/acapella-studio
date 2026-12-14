"""Plug-in states saved with a song are plain base64 -- and the older JUCE text form
("<size>.<chars>") that the audio server wrote until December 2026 still loads.

The server used to hand back JUCE's MemoryBlock text but read states as plain base64,
so every state it was sent was silently dropped: a patch picked in a plug-in's own
window was saved, yet the song kept playing the sound the plug-in loaded with."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.fx.plugins import plain_state, plain_states, state_bytes  # noqa: E402

_JUCE = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"


def juce_text(data: bytes) -> str:
    """juce::MemoryBlock::toBase64Encoding, for the test."""
    bits = int.from_bytes(data, "little")
    chars = (len(data) * 8 + 5) // 6
    return f"{len(data)}." + "".join(_JUCE[(bits >> (6 * i)) & 63] for i in range(chars))


@pytest.mark.parametrize("data", [b"", b"x", b"VC2!", bytes(range(256)) * 3, b"\0\0\xff"])
def test_the_old_juce_text_decodes_to_the_same_bytes(data):
    import base64

    if data:
        assert state_bytes(juce_text(data)) == data
        assert base64.b64decode(plain_state(juce_text(data))) == data
    assert state_bytes(base64.b64encode(data).decode()) == data


def test_plain_base64_is_left_as_it_is():
    assert plain_state("VkMyIQ==") == "VkMyIQ=="
    assert plain_state("") == ""


def test_a_song_saved_with_juce_text_opens_with_plain_base64(tmp_path):
    import base64

    from acapella.core.model import FxSlot
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    studio = Studio(Session.new("States"))
    track = studio.add_instrument_track("Synth", plugin_path="C:/nowhere/Synth.vst3", plugin_name="Synth")
    track = studio.project.track_by_id(track.id)
    track.instrument.plugin_state = juce_text(b"patch two")
    track.fx.slots = [FxSlot(kind="vst3", name="Fx", plugin_path="C:/nowhere/Fx.vst3",
                             plugin_state=juce_text(b"room"))]
    studio.save_project(tmp_path / "States")
    folder = studio.session.folder
    studio.shutdown()

    opened = Session.open(folder)
    t = opened.project.track_by_id(track.id)
    assert base64.b64decode(t.instrument.plugin_state) == b"patch two"
    assert base64.b64decode(t.fx.slots[0].plugin_state) == b"room"
    assert not plain_states(opened.project)          # nothing left to change


def test_the_server_hands_back_plain_base64_and_applies_it():
    """A plug-in's state from the real server reads as plain base64, and a state sent to
    it is applied (it comes back the same)."""
    import base64

    from acapella.audio import realtime as rt
    from acapella.fx import plugins as vst

    if sys.platform != "win32" or not rt.server_available():
        pytest.skip("needs the Windows audio server build")
    found = {p.name: p.path for p in vst.scan([], deep=False, files=[])}
    path = next((found[n] for n in ("Odin2", "Surge XT", "Dexed", "OB-Xf") if n in found), None)
    if path is None:
        pytest.skip("no VST3 instrument installed")
    conn = rt.Connection()
    conn.start()
    try:
        conn.call("scene_reset")
        params = conn.call("plugin_params", instance="fmt", plugin_path=path, plugin_state="")["params"]
        conn.call("plugin_window", timeout=30.0, instance="fmt", title="state format",
                  plugin_path=path, plugin_state="")
        knob = next(p for p in params if p["value"] > 0.2)
        conn.call("plugin_param", instance="fmt", index=knob["index"], value=0.0)
        state = conn.call("plugin_state", instance="fmt")["state"]
        assert base64.b64decode(state, validate=True)     # plain base64, not "<size>.<chars>"
        conn.call("plugin_window", instance="fmt", close=True)
        # A fresh copy loaded with that state has the knob where it was left.
        conn.call("plugin_window", timeout=30.0, instance="fmt2", title="state format",
                  plugin_path=path, plugin_state=state)
        again = conn.call("plugin_params", instance="fmt2")["params"]
        conn.call("plugin_window", instance="fmt2", close=True)
        moved = next(p for p in again if p["index"] == knob["index"])
        assert moved["value"] < 0.01, (knob, moved)
    finally:
        conn.close()
