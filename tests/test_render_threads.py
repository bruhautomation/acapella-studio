"""Render threads end with their song, and every VST3 lives on one plug-in thread.

A render thread loading LABS after its song (or test) had closed crashed the next
window with an access violation; so did a mapping panel's timer left running."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from tests.test_clip_edit import make  # noqa: E402


def test_shutdown_waits_for_the_render_and_nothing_renders_after(tmp_path):
    studio = make(tmp_path)
    started = threading.Event()
    real = studio.renderer.render

    def slow(*a, **k):
        started.set()
        time.sleep(0.3)
        return real(*a, **k)
    studio.renderer.render = slow
    studio._render_deadline = 0.0
    studio.request_render("test")
    assert started.wait(5)
    studio.shutdown()
    thread = studio._render_thread
    assert thread is None or not thread.is_alive()
    studio.request_render("after close")                     # ignored
    assert studio._render_thread is None or not studio._render_thread.is_alive()


def test_plugins_load_on_one_long_lived_thread():
    from acapella.fx import plugins

    names = []
    for _ in range(3):
        t = threading.Thread(target=lambda: names.append(plugins.on_plugin_thread(
            lambda: threading.current_thread().name)))
        t.start()
        t.join()
    assert names == ["acapella-plugins"] * 3
    assert plugins.on_plugin_thread(lambda: 7) == 7
    with pytest.raises(ValueError):
        plugins.on_plugin_thread(lambda: (_ for _ in ()).throw(ValueError("x")))


@pytest.mark.skipif(not os.environ.get("ACAPELLA_STRESS"), reason="stress run: set ACAPELLA_STRESS=1 (~3.5 min)")
def test_the_crashing_combination_five_times():
    """test_playback + test_plugin_learn + test_ui together crashed 3 runs in 4."""
    combo = ["tests/test_playback.py", "tests/test_plugin_learn.py", "tests/test_ui.py"]
    for run in range(5):
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *combo],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=240)
        assert proc.returncode == 0, f"run {run + 1}: {proc.stdout[-1500:]}"


def test_instrument_notes_reach_the_realtime_engine_at_once(tmp_path):
    """On the real-time engine an instrument track plays its own notes live: an edit
    is a new note list sent straight away (no render, no stem)."""
    from acapella.audio import realtime as rt
    from tests.test_realtime_engine import Dev, factory, sent

    studio = make(tmp_path)
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256, exclusive=False, in_channels=0)
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    try:
        engine.open(attempts=1)
        keys = studio.add_instrument_track("Keys", preset="organ")
        part = studio.project.part_for_track(keys)
        studio.replace_score_span(part.id, 0, 4, [(0, 1, 60, 100)])
        live = lambda: [m for m in sent(log) if m["cmd"] == "live_notes" and m["id"] == keys.id]  # noqa: E731
        assert live() and live()[-1]["notes"][0][0] == 60       # sent with the edit, before any render
        studio.replace_score_span(part.id, 0, 4, [(0, 1, 67, 100)])
        assert live()[-1]["notes"][0][0] == 67
        assert live()[-1]["instrument"]["preset"] == "organ"
        # A note with its own expression stays live: its exact timed MIDI goes along
        # (MPE when the track's switch is on), with no render.
        studio.set_track_mpe(keys.id, True)
        studio.set_note_expression(part.id, studio.project.score.part_by_id(part.id).notes[0].id,
                                   "bend", [(0, 0.0), (0.5, 2.0)])
        last = live()[-1]
        assert last.get("mpe") is True and last.get("events") and not last.get("clear")
        assert any(e[1] & 0xF0 == 0xE0 and e[1] & 0x0F != 0 for e in last["events"])   # a member channel's bend
        # Written vocal notes: the guide's notes go to the engine with the edit too.
        voice = studio.project.tracks[0]
        guides = lambda: [m for m in sent(log) if m["cmd"] == "guide_notes"]  # noqa: E731
        studio.project.settings.guide_tones_enabled = True
        first = studio.project.score.part_by_id(voice.part_id).notes[0]
        studio.transpose_part(voice.part_id, 12, [first.id])
        assert guides() and any(n[0] == first.pitch for n in guides()[-1]["notes"])
    finally:
        studio.shutdown()


def test_a_frozen_track_plays_its_file_on_the_realtime_engine(tmp_path):
    """Frozen: its file is the stem, no instrument loaded, no effects run."""
    from acapella.audio import realtime as rt
    from acapella.core.model import FxSlot
    from tests.test_realtime_engine import Dev, factory, sent

    studio = make(tmp_path)
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256, exclusive=False, in_channels=0)
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    try:
        engine.open(attempts=1)
        keys = studio.add_instrument_track("Keys", preset="organ")
        part = studio.project.part_for_track(keys)
        studio.replace_score_span(part.id, 0, 4, [(0, 1, 60, 100)])
        studio.project.track_by_id(keys.id).fx.slots = [FxSlot(kind="builtin", name="gain", params={"gain_db": -3.0})]
        studio.request_render("x"); studio.wait_for_render(30)
        assert studio.freeze_track(keys.id)
        frozen = studio.project.track_by_id(keys.id).frozen_file
        studio.request_render("frozen"); studio.wait_for_render(30)
        mine = [m for m in sent(log) if m.get("id") == keys.id]
        live = [m for m in mine if m["cmd"] == "live_notes"]
        assert live[-1].get("clear") is True                       # its instrument is unloaded
        stems = [m for m in mine if m["cmd"] == "stem"]
        assert stems[-1]["file"].endswith(frozen)                   # its frozen file plays
        chains = [m for m in mine if m["cmd"] == "chain"]
        assert chains[-1]["chain"]["slots"] == []                   # no effects run
        assert studio.unfreeze_track(keys.id)
        studio.request_render("thawed"); studio.wait_for_render(30)
        mine = [m for m in sent(log) if m.get("id") == keys.id]
        assert [m for m in mine if m["cmd"] == "live_notes"][-1].get("notes")      # live again
        assert [m for m in mine if m["cmd"] == "chain"][-1]["chain"]["slots"]      # its effects back
    finally:
        studio.shutdown()
