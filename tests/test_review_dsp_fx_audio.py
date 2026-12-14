"""Regression tests for the reviewed defects in dsp/, fx/, midi/, util/ and audio/realtime.py."""
from __future__ import annotations

import base64
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.audio import realtime as rt  # noqa: E402
from acapella.audio.engine import EngineError, TransportState  # noqa: E402
from acapella.core.model import Note  # noqa: E402
from acapella.dsp import render as render_mod  # noqa: E402
from acapella.dsp.live_pitch import LivePitch  # noqa: E402
from acapella.dsp.render import RenderRequest  # noqa: E402
from acapella.fx import builtins as bi  # noqa: E402
from acapella.fx.chain import BuiltSlot, ChainRuntime  # noqa: E402
from acapella.midi import mpe  # noqa: E402
from acapella.midi.importer import _signatures_to_bars, load_midi  # noqa: E402
from acapella.midi.parts import build_parts, plan_for  # noqa: E402
from acapella.util.cache import DiskCache  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_midi_split import write  # noqa: E402
from tests.test_render import SR  # noqa: E402


# ----------------------------------------------------------------------------
# dsp/render.py
# ----------------------------------------------------------------------------
def _studio_with_a_part(tmp_path):
    studio = make(tmp_path)
    for t in studio.project.tracks:
        t.mute = True
    track = studio.add_instrument_track("Keys", preset="organ")
    studio.project.part_for_track(track).notes = [Note(start_beat=0.0, end_beat=2.0, pitch=60, velocity=100)]
    studio.renderer.invalidate()
    return studio, track


def test_held_master_with_a_missing_send_bus_still_renders(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    bus = studio.add_return("Empty")
    studio.set_send(track.id, bus.id, level_db=0.0)
    first = studio.renderer.render(RenderRequest()).audio
    stages = studio.renderer._stages
    for key in list(stages):
        if ":sum:" in key and not key.startswith("master"):
            stages.forget(key)                      # the bus was evicted, the master was not
    again = studio.renderer.render(RenderRequest()).audio   # raised TypeError on None += array
    np.testing.assert_allclose(again, first, atol=1e-6)


def test_vst3_instrument_state_is_decoded(tmp_path, monkeypatch):
    studio = make(tmp_path)
    renderer = studio.renderer
    got = []
    import acapella.fx.plugins as plugins

    monkeypatch.setattr(plugins, "set_raw_state", lambda plugin, data: got.append(data))

    class Plugin:
        def __call__(self, events, duration, sample_rate, num_channels, reset):
            return np.zeros((2, int(duration * sample_rate)), np.float32)

    inst = SimpleNamespace(plugin_path="x.vst3", plugin_name="",
                           plugin_state=base64.b64encode(b"saved").decode())
    renderer.warnings = []
    renderer._vst3_instrument_locked(inst, [], 100, lambda path, name=None: (Plugin(), ""))
    assert got == [b"saved"]
    assert not any("rejected" in w for w in renderer.warnings)


def test_a_sidechained_track_keeps_its_automation(tmp_path, monkeypatch):
    studio = make(tmp_path)
    renderer = studio.renderer
    track = studio.project.tracks[0]
    seen = {}

    class Runtime:
        def process(self, audio, sr, **kw):
            seen.update(kw)
            return audio

    monkeypatch.setattr(renderer, "_frozen", lambda *a: None)
    monkeypatch.setattr(renderer, "_track_dry", lambda *a: np.zeros(64, np.float32))
    monkeypatch.setattr(renderer, "_chain_for", lambda *a: Runtime())
    monkeypatch.setattr(renderer, "key_source", lambda *a: "other")
    monkeypatch.setattr(renderer, "_key_for", lambda *a: np.ones(64, np.float32))
    moving = {"slot": {"threshold_db": ([0.0, 1.0], [-10.0, -20.0])}}
    monkeypatch.setattr(renderer, "fx_automation", lambda t: moving)
    renderer._render_track_uncached(track, 0, 64)
    assert seen["automation"] == moving and seen["sidechain"] is not None


def test_mpe_toggle_changes_the_track_keys(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    renderer = studio.renderer
    track.instrument.mpe = False
    before = (renderer.track_key(track), renderer.dry_key(track))
    track.instrument.mpe = True
    after = (renderer.track_key(track), renderer.dry_key(track))
    assert before[0] != after[0] and before[1] != after[1]


def test_span_outside_the_recording_is_silence(tmp_path):
    studio = make(tmp_path)
    ctx = SimpleNamespace(clip=None, analysis=None, source=np.zeros(0, np.float32),
                          time_map=None, out_total=0.5)
    piece = studio.renderer._span(ctx, 0.0, 0.5)
    assert isinstance(piece, np.ndarray) and piece.size == int(round(0.5 * studio.renderer.sample_rate))
    assert not np.any(piece)


def test_beat_hits_of_a_trimmed_clip_do_not_count_the_cut(tmp_path, monkeypatch):
    studio = make(tmp_path)
    renderer = studio.renderer
    from acapella.dsp import beatbox

    calls = []
    monkeypatch.setattr(beatbox, "detect_hits", lambda audio, sr, at_take_start=True: calls.append(at_take_start) or [])
    monkeypatch.setattr(renderer, "clip_source", lambda clip: np.ones(100, np.float32))
    monkeypatch.setattr(renderer, "_analysis_key", lambda clip: f"k{clip.source_start}")
    renderer.beat_hits(SimpleNamespace(id="c1", source_start=0.5))
    renderer.beat_hits(SimpleNamespace(id="c2", source_start=0.0))
    assert calls == [False, True]


def test_a_missing_take_is_warned_about_once(tmp_path):
    studio = make(tmp_path)
    take, _clip = add_audio(studio, np.zeros(SR // 10, np.float32))
    (studio.session.audio_dir / take.file).unlink()
    renderer = studio.renderer
    renderer.warnings = []
    renderer._sources.clear()
    renderer.take_audio(take.id)
    renderer.take_audio(take.id)
    assert sum("missing audio" in w for w in renderer.warnings) == 1


def test_clip_audio_is_held_in_a_budgeted_store(tmp_path):
    studio = make(tmp_path)
    clips = studio.renderer._clips
    assert isinstance(clips, render_mod._BufferCache)
    clips.put("clipA:au:1", np.ones(10, np.float32))
    clips.put("clipB:au:1", np.ones(10, np.float32))
    assert "clipA:au:1" in clips and sorted(clips) == ["clipA:au:1", "clipB:au:1"]
    studio.renderer.invalidate("clipA")
    assert list(clips) == ["clipB:au:1"]


# ----------------------------------------------------------------------------
# dsp/live_pitch.py
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("rate", [48000, 96000, 192000])
def test_live_pitch_hears_a_low_voice_at_any_rate(rate):
    tracker = LivePitch(rate)
    t = np.arange(rate) / rate
    tracker.feed((0.3 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32))
    midi, conf = tracker.current()
    assert midi == pytest.approx(45.0, abs=0.2) and conf > 0.5


# ----------------------------------------------------------------------------
# fx/builtins.py, fx/chain.py
# ----------------------------------------------------------------------------
class VST3Plugin:
    """Stands in for a hosted plug-in: its class name is the same for every one."""

    def __init__(self, latency=0):
        self.latency = latency
        self._delay = np.zeros(0, np.float32)

    def process(self, audio, sample_rate, reset=True):
        audio = np.asarray(audio, np.float32)
        if len(audio) > 1024:
            return audio.copy()                   # one whole call: compensated, as pedalboard does
        if reset or self._delay.size == 0 or self._delay.shape[1:] != audio.shape[1:]:
            self._delay = np.zeros((self.latency,) + audio.shape[1:], np.float32)
        joined = np.concatenate([self._delay, audio])
        self._delay = joined[len(audio):]
        return joined[:len(audio)]

    def reset(self):
        self._delay = np.zeros(0, np.float32)


def test_hosted_plugins_are_measured_one_by_one():
    a, b = bi.PedalboardProcessor(VST3Plugin()), bi.PedalboardProcessor(VST3Plugin(latency=300))
    assert a._verdicts() is not b._verdicts()
    assert a._verdicts() is not bi._CHUNK_SAFE
    audio = np.zeros((10, 1), np.float32)
    assert a._block_latency(48000, audio, 1024) == 0
    assert b._block_latency(48000, audio, 1024) == 300


def test_automation_on_a_latent_plugin_is_not_late():
    proc = bi.PedalboardProcessor(VST3Plugin(latency=240))
    rng = np.random.default_rng(3)
    audio = (rng.standard_normal((20000, 1)) * 0.3).astype(np.float32)
    out = proc.process_automated(audio, 48000, {"#0": ([0.0, 1.0], [0.5, 0.5])})
    assert out.shape == audio.shape
    np.testing.assert_allclose(out, audio, atol=1e-6)


def test_automated_brickwall_limiter_lines_up_with_the_plain_pass():
    spec = bi.get("brickwall")
    proc = spec.factory(spec.sanitise({}))
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((48000, 2)) * 0.5).astype(np.float32)
    plain = proc.process(x, 48000)
    moved = proc.process_automated(x, 48000, {"ceiling_db": ([0.0, 1.0], [-1.0, -1.0])})
    # The first block primes the look-ahead differently; after it, the same samples.
    # (Before the fix every sample was 240 frames late: differences near 1.0.)
    np.testing.assert_allclose(moved[2048:], plain[2048:], atol=2e-3)


def test_a_failing_effect_is_reported_once():
    class Broken:
        def process(self, audio, sr):
            raise RuntimeError("boom")

    runtime = ChainRuntime(slots=[BuiltSlot("s1", Broken())])
    audio = np.ones((16, 1), np.float32)
    runtime.process(audio, 48000)
    runtime.process(audio, 48000)
    assert len(runtime.errors) == 1 and "boom" in runtime.errors[0]


# ----------------------------------------------------------------------------
# util/cache.py
# ----------------------------------------------------------------------------
def test_prune_survives_files_that_will_not_go(tmp_path, monkeypatch):
    cache = DiskCache(tmp_path / "c", ".cache", max_entries=1)
    cache.put("a", 1)
    (tmp_path / "c" / "x.cache.1-ab.tmp").write_bytes(b"x")
    real = Path.unlink

    def refuse(self, missing_ok=False):
        raise PermissionError(32, "in use")

    monkeypatch.setattr(Path, "unlink", refuse)
    cache.put("b", 2)
    cache.put("c", 3)
    cache.prune()                                  # raised PermissionError out of put()
    monkeypatch.setattr(Path, "unlink", real)


# ----------------------------------------------------------------------------
# midi/
# ----------------------------------------------------------------------------
def test_single_channel_bend_returns_to_centre():
    enc = mpe.MpeEncoder("single", mpe.MASTER_BEND_DEFAULT)
    notes = [
        {"pitch": 60, "start": 0.0, "end": 1.0, "velocity": 100,
         "expression": {"bend": [(0.0, 0.0), (0.5, 2.0)]}},
        {"pitch": 62, "start": 1.0, "end": 2.0, "velocity": 100, "expression": {}},
    ]
    msgs = enc.encode(notes)
    before_second = [m for t, m in msgs if t <= 1.0 and m[0] & 0xF0 == 0xE0]
    assert before_second[-1] == bytes([0xE0, 0x00, 0x40])      # centred
    on = next(i for i, (t, m) in enumerate(msgs) if m[0] == 0x90 and m[1] == 62)
    bend = max(i for i, (t, m) in enumerate(msgs) if m[0] & 0xF0 == 0xE0 and t <= 1.0)
    assert bend < on


def test_invalid_time_signatures_are_dropped():
    events = _signatures_to_bars([(0.0, 0, 4), (4.0, 3, 0), (8.0, 3, 4), (12.0, 99, 4), (16.0, 4, 3)])
    assert [(e.numerator, e.denominator) for e in events] == [(4, 4), (3, 4)]
    assert _signatures_to_bars([(0.0, 0, 0)])[0].numerator == 4


def test_building_parts_leaves_the_import_unchanged(tmp_path):
    notes = [(i * 1.0, 1.0 + 1.0 / 8.0, p) for i, p in enumerate([60, 62, 64, 65, 67, 65])]
    imported = load_midi(write(tmp_path, "legato", [("Lead", notes)]))
    before = [(n.start_beat, n.end_beat) for t in imported.tracks for n in t.notes]
    plans = plan_for(imported)
    first = build_parts(imported, plans)
    after = [(n.start_beat, n.end_beat) for t in imported.tracks for n in t.notes]
    second = build_parts(imported, plans)
    assert after == before
    assert [[(n.start_beat, n.end_beat) for n in p.notes] for p in first] == \
           [[(n.start_beat, n.end_beat) for n in p.notes] for p in second]


# ----------------------------------------------------------------------------
# audio/realtime.py
# ----------------------------------------------------------------------------
class StubConn:
    def __init__(self, fail=None, alive=True):
        self.fail, self.alive, self.killed, self.calls = fail, alive, False, []

    def start(self):
        pass

    def call(self, cmd, **kw):
        self.calls.append(cmd)
        if self.fail is not None:
            raise self.fail
        return {"ok": True}

    def kill(self):
        self.killed = True
        self.alive = False

    def close(self):
        self.alive = False


def test_a_failed_subscribe_kills_the_new_server():
    made = []

    def factory(on_event=None, on_lost=None):
        made.append(StubConn(fail=EngineError("subscribe: refused")))
        return made[-1]

    client = rt.EngineClient(connection_factory=factory)
    with pytest.raises(EngineError):
        client.ensure_server()
    assert made[0].killed and client.conn is None


def test_no_second_server_while_reconnecting():
    made = []
    client = rt.EngineClient(connection_factory=lambda **kw: made.append(StubConn()) or made[-1])
    client._reconnecting = True
    client._reconnect_thread = threading.Thread(target=lambda: None)
    with pytest.raises(rt.ServerUnavailable):
        client.call("play")
    assert made == []


def test_one_server_for_two_racing_starters():
    made = []
    gate = threading.Event()

    class Slow(StubConn):
        def start(self):
            gate.wait(1.0)

    client = rt.EngineClient(connection_factory=lambda **kw: made.append(Slow()) or made[-1])
    threads = [threading.Thread(target=client.ensure_server) for _ in range(2)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join(2.0)
    assert len(made) == 1


def test_a_failed_start_after_the_count_in_stops_the_transport():
    client = rt.EngineClient(connection_factory=lambda **kw: StubConn())
    client.conn = StubConn(fail=EngineError("record_start: input busy"))
    stopped = []
    client.on_stop = lambda: stopped.append(True)
    pending = {"kind": "record", "kw": {}}
    client._pending_start = pending
    client._state = TransportState.RECORDING
    client._rec_path = Path("take.wav")
    client._begin_deferred(pending)
    assert client.state is TransportState.STOPPED
    assert client._rec_path is None and stopped == [True]
    assert "could not start" in client.last_status


def test_stop_forgets_that_the_server_was_playing():
    client = rt.EngineClient(connection_factory=lambda **kw: StubConn())
    client._was_playing_remote = True
    client.stop()
    assert client._was_playing_remote is False


def test_a_closed_connection_is_the_engines_own_error():
    conn = rt.Connection(["unused"])
    assert not conn.alive
    with pytest.raises(rt.ServerUnavailable):
        conn.call("stop")
