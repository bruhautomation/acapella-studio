"""The real-time engine client (acapella/audio/realtime.py), against a fake server.

tests/fake_engine_server.py speaks the server's protocol without opening any
audio device, and logs every command, so these check what the app *sends* and
how it reacts -- the C++ side is covered by engine/scene_check.py and
engine/fx/fx_parity.py, which need the built server.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio import realtime as rt  # noqa: E402
from acapella.audio.engine import AudioEngine, EngineError, TransportState  # noqa: E402
from acapella.core.model import FxSlot  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import SR  # noqa: E402

FAKE = Path(__file__).with_name("fake_engine_server.py")


def factory(log: Path, *extra: str):
    def build(on_event=None, on_lost=None):
        return rt.Connection([sys.executable, str(FAKE), "--app", "--port", "0", "--log", str(log), *extra],
                             on_event=on_event, on_lost=on_lost)
    return build


def sent(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]


def wait_for(cond, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


class Dev:
    def __init__(self, name, host_api="Windows WASAPI", ins=2, outs=2):
        self.name, self.host_api = name, host_api
        self.max_input_channels, self.max_output_channels = ins, outs


# ----------------------------------------------------------------------------
# Connection
# ----------------------------------------------------------------------------
def test_connection_matches_replies_and_delivers_events(tmp_path):
    events = []
    conn = factory(tmp_path / "log.jsonl")(on_event=events.append)
    conn.start()
    try:
        assert conn.alive and conn.port > 0
        reply = conn.call("devices")
        assert reply["ok"] and reply["types"][0]["type"] == "Windows Audio"
        assert reply["rtt_ms"] >= 0
        conn.call("subscribe", on=True)
        assert wait_for(lambda: any(e.get("event") == "status" for e in events))
    finally:
        conn.close()
    assert not conn.alive
    cmds = [m["cmd"] for m in sent(tmp_path / "log.jsonl")]
    assert cmds[:2] == ["devices", "subscribe"] and cmds[-1] == "quit"


def test_scene_ids_do_not_collide_with_request_ids(tmp_path):
    """Scene commands carry the track id in "id"; replies are matched on "req"."""
    conn = factory(tmp_path / "log.jsonl")()
    conn.start()
    try:
        conn.call("owner_add", id="trk_a", kind="track")
        conn.call("owner_set", id="trk_a", gain=0.5)
        with pytest.raises(EngineError, match="unknown owner"):
            conn.call("owner_set", id="nope", gain=0.5)
    finally:
        conn.close()


def test_missing_executable_is_server_unavailable(tmp_path):
    conn = rt.Connection([str(tmp_path / "missing.exe"), "--app"])
    with pytest.raises(rt.ServerUnavailable):
        conn.start()


def test_server_exe_finds_a_packaged_copy(monkeypatch, tmp_path):
    """A frozen (PyInstaller) app finds the server next to its executable or in its engine folder."""
    monkeypatch.delenv("ACAPELLA_ENGINE_EXE", raising=False)
    monkeypatch.setattr(rt, "_BUILD_CANDIDATES", ())
    monkeypatch.setattr(rt.sys, "frozen", True, raising=False)
    monkeypatch.setattr(rt.sys, "_MEIPASS", str(tmp_path / "bundle"), raising=False)
    monkeypatch.setattr(rt.sys, "executable", str(tmp_path / "app" / "Acapella Studio"))
    assert rt.server_exe() == rt.SERVER_EXE                     # nothing packaged: the default
    packaged = tmp_path / "bundle" / "engine" / rt.SERVER_NAME
    packaged.parent.mkdir(parents=True)
    packaged.write_bytes(b"")
    assert rt.server_exe() == packaged
    beside = tmp_path / "bundle" / rt.SERVER_NAME
    beside.write_bytes(b"")
    assert rt.server_exe() == beside                            # next to the executable wins


def test_server_name_matches_the_os():
    assert rt.SERVER_NAME.endswith(".exe") == (rt.sys.platform == "win32")


def test_wants_realtime(monkeypatch, tmp_path):
    exe = tmp_path / "strata_audio_server.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv("ACAPELLA_ENGINE_EXE", str(exe))
    monkeypatch.delenv("ACAPELLA_NO_AUDIO", raising=False)
    assert rt.wants_realtime("auto")
    assert rt.wants_realtime("realtime")
    assert not rt.wants_realtime("classic")
    monkeypatch.setenv("ACAPELLA_NO_AUDIO", "1")
    assert not rt.wants_realtime("auto")          # tests and headless runs never start it
    monkeypatch.delenv("ACAPELLA_NO_AUDIO")
    monkeypatch.setenv("ACAPELLA_ENGINE_EXE", str(tmp_path / "gone.exe"))
    assert not rt.wants_realtime("auto")          # not built -> classic


# ----------------------------------------------------------------------------
# EngineClient
# ----------------------------------------------------------------------------
def make_client(tmp_path, *extra):
    engine = rt.EngineClient(connection_factory=factory(tmp_path / "log.jsonl", *extra))
    engine.configure(Dev("Mic (Test)"), Dev("Speakers (Test)"), sample_rate=48000,
                     block_size=256, exclusive=False, in_channels=1)
    return engine


def test_open_maps_portaudio_devices_to_juce(tmp_path):
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        assert engine.is_open
        opened = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "open"][0]
        assert opened["type"] == "Windows Audio"            # shared, as configured
        assert opened["output"] == "Speakers (Test)" and opened["input"] == "Mic (Test)"
        assert opened["rate"] == 48000 and opened["block"] == 256
    finally:
        engine.close()
    assert not engine.is_open


def test_open_failure_is_an_engine_error(tmp_path):
    engine = make_client(tmp_path, "--fail-open")
    try:
        with pytest.raises(EngineError, match="could not open"):
            engine.open(attempts=1, backoff=0.0)
        assert not engine.is_open
    finally:
        engine.close()


def test_transport_follows_the_status_stream(tmp_path):
    engine = make_client(tmp_path)
    stopped = []
    engine.on_stop = lambda: stopped.append(True)
    try:
        engine.open(attempts=1)
        engine.play(from_frame=48000, stop_at=48000 + 4800)   # 1.0 s -> 1.1 s
        assert engine.state is TransportState.PLAYING
        assert engine.position >= 48000
        # The server reaches stop_at by itself; the client notices and says so.
        assert wait_for(lambda: engine.state is TransportState.STOPPED, 3.0)
        assert stopped == [True]
        assert abs(engine.position - 52800) < 4800
        engine.play(from_frame=0)
        engine.stop()
        assert engine.state is TransportState.STOPPED
        assert stopped == [True]                    # an explicit stop is not "stopped by itself"
        engine.seek(96000)
        assert engine.position == 96000
        cmds = [m["cmd"] for m in sent(tmp_path / "log.jsonl")]
        assert "play" in cmds and "stop" in cmds and "seek" in cmds
    finally:
        engine.close()


def test_meters_come_from_the_status_stream(tmp_path):
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.call("owner_add", id="trk_a", kind="track")
        assert wait_for(lambda: engine.levels.level_at("trk_a") > 0.0)
        assert engine.levels.level_at("trk_a") == pytest.approx(10 ** (-12 / 20), rel=0.2)
        assert engine.levels.level_at("master") == pytest.approx(10 ** (-6 / 20), rel=0.2)
        assert engine.levels.level_at("unknown") == 0.0
    finally:
        engine.close()


def test_preview_sends_float32_audio(tmp_path):
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.preview(np.linspace(-0.5, 0.5, 480, dtype=np.float32))
        msg = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "preview"][0]
        import base64
        data = np.frombuffer(base64.b64decode(msg["data"]), dtype=np.float32)
        assert msg["channels"] == 1 and data.size == 480 and data[0] == pytest.approx(-0.5)
    finally:
        engine.close()


def test_crash_is_reported_and_the_server_is_restarted(tmp_path):
    engine = make_client(tmp_path)
    lost, back = [], []
    engine.on_lost = lost.append
    engine.on_reconnect = lambda: back.append(True)
    try:
        engine.open(attempts=1)
        first = engine.conn.proc
        first.kill()
        assert wait_for(lambda: bool(lost), 3.0)
        assert wait_for(lambda: bool(back), 8.0)
        assert engine.is_open and engine.conn.proc is not first
        assert [m["cmd"] for m in sent(tmp_path / "log.jsonl")].count("open") == 2
    finally:
        engine.close()


def test_recording_goes_through_the_server(tmp_path):
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.latency_samples = 123
        engine.monitor_gain = 0.5
        engine.start_record(tmp_path / "take.wav", 48000, stop_at=96000)
        assert engine.state is TransportState.RECORDING
        start = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "record_start"][0]
        assert start["sec"] == pytest.approx(1.0) and start["stop_at"] == pytest.approx(2.0)
        assert start["channels"] == 1 and start["monitor"] is True and start["gain"] == 0.5
        assert wait_for(lambda: engine.recording_peaks().size > 0, 2.0)   # from __input__ meter
        engine.stop()
        result = engine.stop_record()
        assert result is not None and result.path == tmp_path / "take.wav" and result.path.is_file()
        assert result.start_frame == 48000 and result.frames == 4800 and result.sample_rate == 48000
        assert result.latency_samples == 123        # the Studio trims its own calibrated delay
        assert engine.state is TransportState.STOPPED
        assert engine.stop_record() is None
    finally:
        engine.close()


def test_monitoring_follows_the_attributes(tmp_path):
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.monitor_gain = 0.8
        engine.monitor_active = True
        msgs = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "input"]
        assert msgs[-1]["monitor"] is True and msgs[-1]["gain"] == 0.8
        engine.monitor_active = False
        msgs = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "input"]
        assert msgs[-1]["monitor"] is False
    finally:
        engine.close()


def test_recording_needs_an_input(tmp_path):
    engine = rt.EngineClient(connection_factory=factory(tmp_path / "log.jsonl"))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256,
                     exclusive=False, in_channels=0)
    with pytest.raises(EngineError, match="no input"):
        engine.start_record(tmp_path / "take.wav", 0)


# ----------------------------------------------------------------------------
# SceneSync
# ----------------------------------------------------------------------------
@pytest.fixture
def scene(tmp_path):
    studio = make(tmp_path)
    t = np.arange(SR * 2) / SR
    add_audio(studio, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), track_index=0)
    add_audio(studio, (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), track_index=1)
    conn = factory(tmp_path / "log.jsonl")()
    conn.start()
    renderer = Renderer(studio.session)
    sync = rt.SceneSync(conn.call, renderer, tmp_path / "stems")
    sync.reset()
    yield studio, sync, tmp_path / "log.jsonl"
    conn.close()


def after(log, mark):
    return sent(log)[mark:]


def test_first_sync_builds_the_scene_buses_first(scene):
    studio, sync, log = scene
    report = sync.sync_stems()
    msgs = sent(log)
    adds = [m for m in msgs if m["cmd"] == "owner_add"]
    kinds = [m["kind"] for m in adds]
    assert kinds == sorted(kinds, key=lambda k: k != "bus")          # buses before tracks
    project = studio.project
    assert {m["id"] for m in adds} >= {t.id for t in project.tracks}
    stems = [m for m in msgs if m["cmd"] == "stem" and m["file"]]
    assert len(stems) == report.stems_written == 2                   # the two tracks with audio
    for m in stems:
        assert Path(m["file"]).is_file()
    assert any(m["cmd"] == "chain" and m["id"] == "master" for m in msgs)
    assert any(m["cmd"] == "master" for m in msgs)


def test_nothing_changed_sends_nothing(scene):
    studio, sync, log = scene
    sync.sync_stems()
    mark = len(sent(log))
    report = sync.sync_stems()
    assert report.commands == 0 and report.stems_written == 0
    assert after(log, mark) == []


def test_a_fader_move_is_one_message_and_no_render(scene):
    studio, sync, log = scene
    sync.sync_stems()
    mark = len(sent(log))
    track = studio.project.tracks[0]
    track.gain_db = -6.0
    sync.sync_mix()
    msgs = after(log, mark)
    assert [m["cmd"] for m in msgs] == ["owner_set"]
    assert msgs[0]["id"] == track.id and msgs[0]["gain"] == pytest.approx(10 ** (-6 / 20))
    assert "pan" not in msgs[0]


def test_solo_is_resolved_into_mutes(scene):
    studio, sync, log = scene
    sync.sync_stems()
    mark = len(sent(log))
    project = studio.project
    project.tracks[1].solo = True
    sync.sync_mix()
    muted = {m["id"]: m["mute"] for m in after(log, mark) if "mute" in m}
    for t in project.tracks:
        assert muted.get(t.id, False) == (t is not project.tracks[1])


def test_an_effect_edit_resends_the_chain_but_not_the_stem(scene):
    studio, sync, log = scene
    sync.sync_stems()
    mark = len(sent(log))
    track = studio.project.tracks[0]
    track.fx.slots.append(FxSlot(kind="builtin", name="compressor", params={"threshold_db": -20.0}))
    sync.sync_stems()
    msgs = after(log, mark)
    assert [m["cmd"] for m in msgs] == ["chain"]
    assert msgs[0]["chain"]["slots"][0]["name"] == "compressor"


def test_a_clip_edit_resends_only_that_stem(scene):
    studio, sync, log = scene
    sync.sync_stems()
    mark = len(sent(log))
    clip = studio.project.clips_on(studio.project.tracks[0].id)[0]
    clip.gain_db = -3.0
    report = sync.sync_stems()
    msgs = after(log, mark)
    assert [m["cmd"] for m in msgs] == ["stem"]
    assert msgs[0]["id"] == studio.project.tracks[0].id and report.stems_written == 1


def test_routing_into_a_bus(scene):
    studio, sync, log = scene
    sync.sync_stems()
    project = studio.project
    if not project.buses:
        pytest.skip("this template has no bus")
    bus = project.buses[0]
    track = project.tracks[0]
    assert track.output == bus.id                       # the template routes parts to its bus
    first = [m for m in sent(log) if m["cmd"] == "owner_set" and m["id"] == track.id][0]
    assert first["output"] == bus.id
    mark = len(sent(log))
    track.output = "master"
    sync.sync_mix()
    msgs = [m for m in after(log, mark) if m["cmd"] == "owner_set"]
    assert [(m["id"], m["output"]) for m in msgs] == [(track.id, "master")]


def test_removed_track_is_removed(scene):
    studio, sync, log = scene
    sync.sync_stems()
    project = studio.project
    gone = project.tracks.pop()
    mark = len(sent(log))
    sync.sync_mix()
    assert {"cmd": "owner_remove", "id": gone.id} in [
        {k: m[k] for k in ("cmd", "id")} for m in after(log, mark) if m["cmd"] == "owner_remove"]


def test_dry_stem_is_the_track_before_its_effects(scene):
    """What is sent is exactly what the renderer puts through the chain."""
    studio, sync, log = scene
    renderer = sync.renderer
    track = studio.project.tracks[0]
    dry = renderer.track_dry(track)
    track.fx.slots.append(FxSlot(kind="builtin", name="gain", params={"gain_db": -6.0}))
    renderer.invalidate()
    wet = renderer.render_track_full(track)
    assert wet is not None and dry is not None
    np.testing.assert_allclose(wet[:, 0], dry * 10 ** (-6 / 20), atol=1e-6)
    # And an effect edit does not change the dry key; a clip edit does.
    key = renderer.dry_key(track)
    track.fx.slots[0].params["gain_db"] = -12.0
    assert renderer.dry_key(track) == key
    studio.project.clips_on(track.id)[0].gain_db = -1.0
    assert renderer.dry_key(track) != key


# ----------------------------------------------------------------------------
# Studio
# ----------------------------------------------------------------------------
def test_studio_uses_the_classic_engine_in_tests(tmp_path):
    studio = make(tmp_path)
    assert type(studio.engine) is AudioEngine
    assert not studio.realtime


def test_studio_falls_back_when_the_server_will_not_start(tmp_path, monkeypatch):
    studio = make(tmp_path)

    class Broken(rt.Connection):
        def start(self, timeout=1.0):
            raise rt.ServerUnavailable("not built")

    engine = rt.EngineClient(connection_factory=lambda **kw: Broken([sys.executable], **kw))
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    monkeypatch.setattr(AudioEngine, "configure", lambda self, *a, **k: None)
    monkeypatch.setattr(AudioEngine, "open", lambda self, attempts=4, backoff=0.3: None)

    class Neg:
        input_device = output_device = None
        sample_rate, block_size, exclusive = SR, 256, False

    assert studio._try_open(Neg(), 1, attempts=1)
    assert type(studio.engine) is AudioEngine and studio._bridge is None
    assert any("classic engine" in m for m in studio.messages)


def test_studio_realtime_path_syncs_instead_of_rendering(tmp_path):
    studio = make(tmp_path)
    t = np.arange(SR) / SR
    add_audio(studio, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), track_index=0)
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    engine.on_stop = studio._on_transport_stopped
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    engine.ensure_server()
    try:
        studio.request_render("test")
        assert studio.wait_for_render(30)
        assert studio.render_state.last_result is engine.levels
        assert engine.mix_frames == studio.renderer.full_length()
        cmds = [m["cmd"] for m in sent(log)]
        assert "stem" in cmds and "render" not in cmds
        # A mixer edit goes out before request_render returns -- no debounce.
        mark = len(sent(log))
        track = studio.project.tracks[0]
        track.pan = 0.5
        studio.request_render("mixer")
        assert wait_for(lambda: any(m["cmd"] == "owner_set" and m.get("pan") == 0.5
                                    for m in after(log, mark)), 1.0)
        studio.wait_for_render(30)
    finally:
        studio.shutdown()


def test_export_on_the_realtime_engine_comes_from_the_engine(tmp_path):
    """Export must match playback, so on the real-time engine it is the engine's render."""
    import soundfile as sf

    studio = make(tmp_path)
    t = np.arange(SR) / SR
    add_audio(studio, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), track_index=0)
    studio.project.master.normalise_on_export = False
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    engine.ensure_server()
    try:
        studio.request_render("test")
        studio.wait_for_render(30)
        result = studio.export_mix(tmp_path / "mix.wav", subtype="FLOAT")
        renders = [m for m in sent(log) if m["cmd"] == "render"]
        assert len(renders) == 1 and "owner" not in renders[0]
        audio, sr = sf.read(str(result.path), dtype="float32", always_2d=True)
        assert sr == SR
        # The fake engine renders a 440 Hz tone at 0.25; the export is that tone
        # (bar the end fade), not the Python mix of a 220 Hz part.
        body = audio[: len(audio) // 2, 0]
        spectrum = np.abs(np.fft.rfft(body))
        assert abs(np.argmax(spectrum) * SR / len(body) - 440.0) < 5.0
        assert np.max(np.abs(body)) == pytest.approx(0.25, abs=0.01)
        assert studio.renderer.external_mix is None          # hooks removed afterwards

        folder = tmp_path / "stems"
        written = studio.export_stems(folder, subtype="FLOAT")
        # The stems are separated by the Python mixer (the engine's per-track renders
        # do not isolate a track) and checked against the engine's mix: this fake
        # engine plays a different tone, so the difference is its own stem.
        owners = [m.get("owner") for m in sent(log) if m["cmd"] == "render" and m.get("owner")]
        assert not owners
        names = {p.stem for p in written}
        assert studio.project.tracks[0].name in names and "Master effects" in names
        assert written and all(p.is_file() for p in written)
    finally:
        studio.shutdown()


def test_export_on_the_classic_engine_is_unchanged(tmp_path):
    studio = make(tmp_path)
    t = np.arange(SR) / SR
    add_audio(studio, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), track_index=0)
    studio.wait_for_render(30)
    assert studio.renderer.external_mix is None
    result = studio.export_mix(tmp_path / "mix.wav")
    assert result.path.is_file()


def test_every_configured_input_is_recorded_into_one_file(tmp_path):
    """Several parts armed on a multichannel interface: one file, one channel each."""
    import soundfile as sf

    engine = rt.EngineClient(connection_factory=factory(tmp_path / "log.jsonl"))
    engine.configure(Dev("Mic (Test)", ins=4), Dev("Speakers (Test)"), sample_rate=48000,
                     block_size=256, exclusive=False, in_channels=4)
    try:
        engine.open(attempts=1)
        engine.start_record(tmp_path / "take.wav", 0)
        start = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "record_start"][0]
        assert start["channels"] == 4
        engine.stop()
        result = engine.stop_record()
        audio, sr = sf.read(str(result.path), dtype="float32", always_2d=True)
        assert result.channels == 4 and audio.shape == (4800, 4) and result.frames == 4800
        np.testing.assert_allclose(audio[0], [0.1, 0.2, 0.3, 0.4], rtol=1e-6)   # channel order kept
    finally:
        engine.close()


def test_input_tap_is_fed_from_the_server(tmp_path):
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        chunks: list = []
        engine.input_tap = chunks
        msgs = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "input"]
        assert msgs[-1]["tap"] is True
        assert wait_for(lambda: len(chunks) >= 2, 3.0)
        assert chunks[0].dtype == np.float32 and chunks[0][0] == pytest.approx(0.25)
        engine.input_tap = None
        msgs = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "input"]
        assert msgs[-1]["tap"] is False
    finally:
        engine.close()


def test_meter_only_input(tmp_path):
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.meter_input(True, channel=1)
        msg = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "input"][-1]
        assert msg["meter"] is True and msg["channel"] == 1 and msg["monitor"] is False
    finally:
        engine.close()


def test_focus_first_patches_the_window_before_the_whole_part(scene):
    """A clip edit is heard in the focused stretch before the whole part re-renders."""
    import soundfile as sf

    studio, sync, log = scene
    sync.sync_stems()
    track = studio.project.tracks[0]
    seen = []                                   # (file, audio) as each stem is sent
    call = sync.call

    def spy(cmd, **kw):
        if cmd == "stem" and kw.get("file"):
            seen.append((kw["file"], sf.read(kw["file"], dtype="float32")[0]))
        return call(cmd, **kw)

    sync.call = spy
    studio.project.clips_on(track.id)[0].gain_db = -6.0
    report = sync.sync_stems(focus=(SR // 2, SR // 2))
    assert [Path(f).name.endswith("-focus.wav") for f, _ in seen] == [True, False]
    assert report.focus_patches == 1
    patched, final = seen[0][1], seen[1][1]
    # Inside the window the patch is already the edited audio, and the final stem agrees --
    # past the crossfades at its two seams, where the old stem hands over to it (laid in
    # hard, those seams were a step in the waveform: a click on every edit while playing).
    k = int(rt.SPLICE_XFADE_S * SR)
    np.testing.assert_allclose(patched[SR // 2 + k:SR - k], final[SR // 2 + k:SR - k], atol=1e-6)
    assert np.max(np.abs(patched[SR // 2 + k:SR - k])) < 0.2 * 10 ** (-5 / 20)
    edge = np.abs(np.diff(patched[SR // 2 - 4:SR // 2 + 4]))
    assert edge.max() < 0.05, "no step where the patch begins"
    # The replaced patch is released for deletion, but only after a grace period:
    # the server may still be reading it while it swaps to the final stem.
    assert Path(seen[0][0]).name in sync._released


def test_a_loop_take_is_captured_straight_and_aligned(tmp_path):
    import soundfile as sf

    engine = rt.EngineClient(connection_factory=factory(tmp_path / "log.jsonl"))
    engine.configure(Dev("Mic (Test)", ins=2), Dev("Speakers (Test)"), sample_rate=48000,
                     block_size=256, exclusive=False, in_channels=2)
    try:
        engine.open(attempts=1)
        engine.loop_record = True
        engine.start_record(tmp_path / "take.wav", 48000)
        cmds = [m["cmd"] for m in sent(tmp_path / "log.jsonl")]
        assert "capture_start" in cmds and "record_start" not in cmds
        engine.stop()
        result = engine.stop_record()
        audio, sr = sf.read(str(result.path), dtype="float32", always_2d=True)
        # 10 ms late first block -> 480 samples of silence put in front, so sample 0
        # is the record position; both inputs kept, in order.
        assert audio.shape == (9600 + 480, 2) and result.frames == 9600 + 480
        assert np.all(audio[:480] == 0.0)
        np.testing.assert_allclose(audio[480], [0.1, 0.2], rtol=1e-6)
    finally:
        engine.close()


# ----------------------------------------------------------------------------
# The window never waits for a busy engine
# ----------------------------------------------------------------------------
def test_a_long_preview_goes_through_a_file_not_the_message(tmp_path):
    """Minutes of audio as text in the message held the window up for ten seconds."""
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    engine.ensure_server()
    try:
        engine.preview(np.zeros(engine.PREVIEW_INLINE_FRAMES + 1, dtype=np.float32))
        engine.preview(np.zeros(480, dtype=np.float32))
        long, short = [m for m in sent(log) if m["cmd"] == "preview"]
        assert long["file"] and "data" not in long
        assert not Path(long["file"]).exists()               # removed once the server has read it
        assert short["data"] and "file" not in short
    finally:
        engine.close()


def test_edits_do_not_wait_for_a_plugin_to_load(tmp_path):
    """While the engine loads a plug-in it answers nothing: an edit made then is sent by the
    render worker, and the edit that brings the plug-in in never loads it on the window's thread."""
    import threading

    studio = make(tmp_path)
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    engine.ensure_server()
    try:
        studio.request_render("test")
        assert studio.wait_for_render(30)
        threads = []
        real = engine.call

        def call(cmd, **kw):
            if cmd == "live_notes" and (kw.get("instrument") or {}).get("plugin_path"):
                threads.append(threading.current_thread())
            return real(cmd, **kw)
        engine.call = call
        studio._bridge.forget()                              # the scene binds engine.call
        studio.request_render("test")
        assert studio.wait_for_render(30)
        keys = studio.add_instrument_track("Keys", plugin_path="C:/none/Big Sampler.vst3")
        assert studio.wait_for_render(30)
        assert threads and threading.current_thread() not in threads
        assert any(m["cmd"] == "live_notes" and m["id"] == keys.id for m in sent(log))

        # Busy with something slow: the edit returns without a word, the worker's pass follows.
        conn = engine.conn
        with conn._pending_lock:
            conn._in_flight[-1] = ("instrument_render", time.monotonic())
        assert conn.busy
        mark = len(sent(log))
        studio.project.tracks[0].pan = 0.25
        studio._bridge.sync_edit()
        assert not after(log, mark)
        with conn._pending_lock:
            del conn._in_flight[-1]
        assert not conn.busy
        studio._bridge.sync_edit()
        assert any(m.get("pan") == 0.25 for m in after(log, mark))
    finally:
        studio.shutdown()
