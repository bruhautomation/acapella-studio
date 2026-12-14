"""Rendering, effects and cache keys: the 2026-09-23 review's reproductions.

Thirteen findings, each with the check that fails on the code as it was. They
follow this suite's rule -- never "did something happen", always "did *this*
happen, against a baseline differing only by the change" -- because every one of
these was quiet: a song key that changed no audio, a blend slider that faded the
mix to digital silence with nothing taking its place, an impulse response
coerced to "", a windowed render that returned 0.100 s where 0.350 s was asked
for, and two effects chains re-run over the whole song on every render.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import (  # noqa: E402
    Clip,
    CorrectionSettings,
    FxChain,
    FxSlot,
    PitchMode,
    Take,
)
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import (  # noqa: E402
    STAGE_CACHE_BYTES,
    RenderRequest,
    Renderer,
    envelope,
    write_audio,
)
from acapella.fx import builtins as bi  # noqa: E402
from acapella.fx import meter, plugins, presets  # noqa: E402
from acapella.fx.chain import ChainRuntime, build_slot  # noqa: E402
from acapella.util.ids import new_id  # noqa: E402
from tests.test_clip_edit import add_audio, make, pitch_between, render, tone  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR, sing_part  # noqa: E402


# ==========================================================================
# F25 -- the song's key reaches pitch correction
# ==========================================================================
def scale_clip(studio) -> Clip:
    """A held note 40 cents under B4: B natural in C major, Bb in D minor."""
    hz = float(midi_to_hz(71)) * 2 ** (-40 / 1200.0)
    _take, clip = add_audio(studio, voice_like(hz, 2.0, sr=SR), track_index=0)
    clip.correction = CorrectionSettings(
        enabled=True, mode=PitchMode.SCALE, strength=1.0, vibrato_retain=0.0,
        max_shift_semitones=4.0,
    )
    return clip


def test_the_song_key_decides_a_scale_clips_target(tmp_path):
    """Set the song to D minor and a note under B must be pulled to Bb, not B."""
    studio = make(tmp_path)
    clip = scale_clip(studio)

    before_key = studio.renderer._clip_key(clip)
    in_c = render(studio)
    assert pitch_between(in_c, 0.3, 1.7) == pytest.approx(71.0, abs=0.2), (
        "C major has B natural, so the note should come up to B4"
    )

    assert studio.set_key(2, "minor")
    studio.wait_for_render()
    assert studio.renderer._clip_key(clip) != before_key, (
        "changing the song key has to be a cache miss for a clip that follows it"
    )
    in_d_minor = render(studio)
    assert not np.array_equal(in_c, in_d_minor)
    assert pitch_between(in_d_minor, 0.3, 1.7) == pytest.approx(70.0, abs=0.2), (
        "D minor has Bb, so the same note should go down to Bb4"
    )


def test_a_clip_can_be_pinned_to_its_own_scale(tmp_path):
    studio = make(tmp_path)
    clip = scale_clip(studio)
    clip.correction.scale_follows_song = False
    clip.correction.scale_root, clip.correction.scale_type = 0, "major"

    pinned = studio.renderer._clip_key(clip)
    in_c = render(studio)
    assert studio.set_key(2, "minor")
    assert studio.renderer._clip_key(clip) == pinned, "a pinned clip must not budge"
    assert np.array_equal(in_c, render(studio))
    assert pitch_between(in_c, 0.3, 1.7) == pytest.approx(71.0, abs=0.2)


def test_the_song_key_is_not_a_cache_miss_for_clips_that_cannot_hear_it(tmp_path):
    """Only Scale mode reads a scale, so only Scale mode should invalidate."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.correction = CorrectionSettings(enabled=True, mode=PitchMode.MIDI)
    midi_key = studio.renderer._clip_key(clip)

    clip.correction.enabled = False
    off_key = studio.renderer._clip_key(clip)
    for label, key in (("MIDI mode", midi_key), ("correction off", off_key)):
        studio.project.score.key_root, studio.project.score.key_mode = 0, "major"
        clip.correction.enabled = label == "MIDI mode"
        assert studio.renderer._clip_key(clip) == key
        studio.project.score.key_root, studio.project.score.key_mode = 7, "minor"
        assert studio.renderer._clip_key(clip) == key, (
            f"{label} ignores the scale, so the song key must not invalidate it"
        )


def test_resolving_a_scale_against_the_song():
    following = CorrectionSettings()
    assert following.scale_follows_song, "new clips follow the song by default"
    assert following.resolved_scale(2, "minor") == (2, "minor")
    pinned = CorrectionSettings(scale_follows_song=False, scale_root=5,
                                scale_type="minor")
    assert pinned.resolved_scale(2, "major") == (5, "minor")


def test_a_project_saved_before_the_flag_existed_follows_the_song_key(tmp_path):
    """No schema bump: an absent field takes the dataclass default.

    A stored 0/"major" cannot be told apart from an untouched default -- every
    project ever saved wrote both fields out -- so the flag is what carries the
    decision, and its absence means "follow". For almost every old project that
    is still C major and so byte-identical audio, because `set_key` reached no
    clip and nobody can have been relying on a song key that did nothing.
    """
    from acapella.util.serial import from_jsonable, to_jsonable

    stored = to_jsonable(CorrectionSettings(scale_root=0, scale_type="major"))
    stored.pop("scale_follows_song")
    revived = from_jsonable(CorrectionSettings, stored)
    assert revived.scale_follows_song is True
    assert revived.resolved_scale(2, "minor") == (2, "minor")


# ==========================================================================
# F31 -- moving bar 1 is a display change for everything but beat work
# ==========================================================================
def test_moving_bar_1_keeps_every_ordinary_clips_audio(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.correction = CorrectionSettings(enabled=True, mode=PitchMode.MIDI,
                                         strength=1.0)
    renderer = studio.renderer
    before = renderer._clip_key(clip)
    audio = renderer.clip_audio(clip).copy()

    studio.set_bar_origin(1.6)          # the whole song moves (nothing before bar 1): the clip sounds the same
    clip = studio.project.clip_by_id(clip.id)
    del before
    moved = renderer.clip_audio(clip)
    assert moved.shape == audio.shape and np.allclose(moved, audio, atol=1e-4)


def test_moving_bar_1_does_invalidate_a_tightened_beatbox_clip(tmp_path):
    """`beat_moves` quantizes against `tm.bar_to_beat(0)`, so this one must move."""
    sr = SR
    hit = np.zeros(int(0.4 * sr), dtype=np.float32)
    hit[:200] = np.linspace(1.0, 0.0, 200, dtype=np.float32)
    audio = np.tile(hit, 8)

    studio = make(tmp_path)
    _take, clip = add_audio(studio, audio)
    clip.beat_quantize = 1.0
    clip.beat_division = 16
    renderer = studio.renderer
    before_key = renderer._clip_key(clip)
    before_targets = [m.target for m in renderer.beat_moves(clip)]
    assert before_targets, "the fixture needs hits to tighten"

    studio.set_bar_origin(1.6)
    assert renderer._clip_key(clip) != before_key
    after_targets = [m.target for m in renderer.beat_moves(clip)]
    assert after_targets != before_targets, "every hit's target should have moved"


# ==========================================================================
# F35 -- one plugin instance per slot
# ==========================================================================
class _FakePlugin:
    """Stands in for pb.VST3Plugin: mutable state, and a raw_state that works.

    `raw_state` really does round-trip, because that is the mechanism under test:
    a reused instance is put back to its freshly instantiated state before the
    slot's own settings go on. Checked against the real thing -- Tape Cassette 2
    hands back 666 bytes and restoring them takes 0.09 ms.
    """

    made = 0

    def __init__(self, path, plugin_name=None):
        _FakePlugin.made += 1
        self.path = path
        self.saturation = 0.0

    @property
    def raw_state(self) -> bytes:
        return repr(self.saturation).encode("ascii")

    @raw_state.setter
    def raw_state(self, value: bytes) -> None:
        self.saturation = float(bytes(value).decode("ascii"))

    def process(self, audio, sample_rate, reset=True):
        return np.asarray(audio, dtype=np.float32) * np.float32(
            10.0 ** (self.saturation / 20.0)
        )


@pytest.fixture
def fake_vst(monkeypatch):
    monkeypatch.setattr(plugins.pb, "VST3Plugin", _FakePlugin)
    plugins._CACHE.clear()
    _FakePlugin.made = 0
    yield _FakePlugin
    plugins._CACHE.clear()


def test_two_slots_naming_one_plugin_file_get_their_own_instance(fake_vst):
    """Whichever chain compiled last used to decide the settings for both."""
    path = "C:/fake/Tape.vst3"
    quiet = build_slot(FxSlot(id="a", kind="vst3", name="Tape",
                              plugin_path=path, params={"saturation": -24.0}))
    loud = build_slot(FxSlot(id="b", kind="vst3", name="Tape",
                             plugin_path=path, params={"saturation": 24.0}))
    assert quiet.processor.plugin is not loud.processor.plugin
    assert quiet.processor.plugin.saturation == -24.0, (
        "the other slot's settings reached this one"
    )
    assert loud.processor.plugin.saturation == 24.0

    x = np.full((256, 1), 0.1, dtype=np.float32)
    assert float(np.max(np.abs(quiet.processor.process(x, 48000)))) < 0.02
    assert float(np.max(np.abs(loud.processor.process(x, 48000)))) > 1.0


def test_building_one_chain_does_not_change_what_another_renders(fake_vst):
    path = "C:/fake/Tape.vst3"
    quiet = ChainRuntime.build(FxChain(slots=[
        FxSlot(id="a", kind="vst3", name="Tape", plugin_path=path,
               params={"saturation": -24.0})
    ]))
    x = np.full((256, 1), 0.1, dtype=np.float32)
    first = np.asarray(quiet.process(x, 48000)).copy()

    ChainRuntime.build(FxChain(slots=[
        FxSlot(id="b", kind="vst3", name="Tape", plugin_path=path,
               params={"saturation": 24.0})
    ]))
    assert np.array_equal(quiet.process(x, 48000), first), (
        "another track's chain changed this one's sound"
    )


def test_rebuilding_a_chain_keeps_its_own_plugin_instances(fake_vst):
    """Instantiating a VST3 is 478 ms for Tape Cassette 2, and a chain rebuilds
    on every change to it -- including each notch of its Mix slider."""
    path = "C:/fake/Tape.vst3"
    chain = FxChain(slots=[FxSlot(id="a", kind="vst3", name="Tape",
                                 plugin_path=path, params={"saturation": -6.0})])
    runtime = ChainRuntime.build(chain)
    plugin = runtime.slots[0].processor.plugin
    made = _FakePlugin.made

    chain.slots[0].wet = 0.4                   # a Mix notch: one rebuild
    rebuilt = runtime.refresh(chain)
    assert rebuilt is not runtime, "the fingerprint changed, so it must rebuild"
    assert rebuilt.slots[0].processor.plugin is plugin
    assert _FakePlugin.made == made, "the plugin was instantiated again"
    assert rebuilt.slots[0].wet == 0.4


def test_a_reused_instance_does_not_inherit_the_last_builds_settings(fake_vst):
    """A rebuild has to be indistinguishable from a first build.

    Otherwise undoing back to a slot that asks for nothing keeps whatever the
    build before it wrote onto the plugin -- stored perfectly, heard wrongly.
    """
    path = "C:/fake/Tape.vst3"
    chain = FxChain(slots=[FxSlot(id="a", kind="vst3", name="Tape",
                                 plugin_path=path, params={"saturation": 18.0})])
    runtime = ChainRuntime.build(chain)
    assert runtime.slots[0].processor.plugin.saturation == 18.0

    chain.slots[0].params = {}                 # undo, back to asking for nothing
    rebuilt = runtime.refresh(chain)
    assert rebuilt.slots[0].processor.plugin.saturation == 0.0, (
        "the reused instance kept the previous build's parameter"
    )


def test_swapping_the_plugin_file_does_not_reuse_the_old_instance(fake_vst):
    chain = FxChain(slots=[FxSlot(id="a", kind="vst3", name="Tape",
                                 plugin_path="C:/fake/One.vst3")])
    runtime = ChainRuntime.build(chain)
    first = runtime.slots[0].processor.plugin
    chain.slots[0].plugin_path = "C:/fake/Two.vst3"
    rebuilt = runtime.refresh(chain)
    assert rebuilt.slots[0].processor.plugin is not first
    assert rebuilt.slots[0].processor.plugin.path == "C:/fake/Two.vst3"


def test_a_plugin_that_fails_to_load_is_still_not_retried(fake_vst):
    """The cache exists for failures, and that part has to keep working."""
    def explode(path, plugin_name=None):
        _FakePlugin.made += 1
        raise RuntimeError("no such plugin")

    plugins.pb.VST3Plugin = explode
    first = plugins.load_vst3("C:/fake/Broken.vst3")
    assert first[0] is None and "Broken.vst3" in first[1]
    made = _FakePlugin.made
    assert plugins.load_vst3("C:/fake/Broken.vst3") == first
    assert _FakePlugin.made == made, "a failed load was retried"


# ==========================================================================
# F36 -- a file parameter is not a number
# ==========================================================================
def impulse_response(folder: Path) -> Path:
    path = folder / "ir.wav"
    rng = np.random.default_rng(3)
    tail = (rng.standard_normal(4800) * np.exp(-np.arange(4800) / 900.0)).astype(
        np.float32
    )
    tail[0] = 1.0
    sf.write(str(path), tail, 48000, subtype="FLOAT")
    return path


def test_a_file_parameter_survives_sanitise(tmp_path):
    path = str(impulse_response(tmp_path))
    spec = bi.get("convolution")
    clean = spec.sanitise({"impulse_response": path, "mix": 0.5})
    assert clean["impulse_response"] == path, (
        "the chosen file was coerced to a float and thrown away"
    )
    assert clean["mix"] == 0.5, "numbers are still clamped"


def test_numbers_are_still_clamped_and_rubbish_still_defaults():
    spec = bi.get("highpass")
    assert spec.sanitise({"cutoff_frequency_hz": 99999.0})["cutoff_frequency_hz"] == 1000
    assert spec.sanitise({"cutoff_frequency_hz": "rubbish"})[
        "cutoff_frequency_hz"] == 80.0
    band = bi.get("eq").params[0]                    # a choices parameter
    assert band.clamp("not a band type") == band.default


def test_convolution_reverb_actually_convolves(tmp_path):
    path = str(impulse_response(tmp_path))
    slot = FxSlot(id="c", kind="builtin", name="convolution",
                  params={"impulse_response": path, "mix": 0.5})
    built = build_slot(slot)
    assert built.error == "", built.error
    assert built.processor is not None

    rng = np.random.default_rng(11)
    dry = (rng.standard_normal((48000, 1)) * 0.2).astype(np.float32)
    wet = np.asarray(ChainRuntime.build(FxChain(slots=[slot])).process(dry, 48000))
    assert not np.allclose(wet[:len(dry)], dry), "the render was byte-identical to dry"
    # A reverb smears energy forwards, so the tail has to gain against the dry.
    dry_tail = float(np.sqrt(np.mean(np.square(dry[-2400:]))))
    wet_tail = float(np.sqrt(np.mean(np.square(wet[-2400:]))))
    assert wet_tail > dry_tail * 0.5


def test_a_missing_impulse_response_names_the_file():
    built = build_slot(FxSlot(id="c", kind="builtin", name="convolution",
                              params={"impulse_response": "C:/nope/missing.wav"}))
    assert built.processor is None
    assert "missing.wav" in built.error, built.error


# ==========================================================================
# F37 -- the SOURCE slider is a crossfade, not an attenuator
# ==========================================================================
def blend_song(tmp_path):
    studio = make(tmp_path)
    _take, _clip = add_audio(studio, sing_part(0, 0.0))
    for track in studio.project.tracks[1:]:
        track.guide_enabled = False              # keep it to one part
    return studio, studio.project.tracks[0]


def mix_rms(studio, **kw) -> float:
    audio = render(studio, **kw)
    return float(np.sqrt(np.mean(np.square(audio))))


def test_the_blend_does_nothing_while_the_midi_guide_is_off(tmp_path):
    """With no guide there is nothing to cross to, so this must be inert.

    It used to be pure attenuation: dragging SOURCE to "MIDI" took the mix to
    digital silence (rms 0.25251 -> 0.00000) with nothing taking the recordings'
    place, while the slider's tooltip promised a crossfade.
    """
    studio, track = blend_song(tmp_path)
    full = mix_rms(studio)
    assert full > 0.01, "the fixture needs audible singing"
    for blend in (0.75, 0.5, 0.25, 0.0):
        studio.set_source_blend(blend, track.id)
        assert mix_rms(studio) == pytest.approx(full, rel=1e-6), (
            f"blend {blend} changed the mix with the guide off"
        )


def test_the_blend_still_crossfades_while_the_midi_guide_is_on(tmp_path):
    studio, track = blend_song(tmp_path)
    studio.project.settings.guide_mode = "always"
    full = mix_rms(studio, include_guide=True)
    studio.set_source_blend(0.0, track.id)
    at_midi = mix_rms(studio, include_guide=True)
    assert at_midi < full, "the recording should have faded out"
    assert at_midi > 0.005, "and the written part should have taken its place"


def test_a_part_whose_own_guide_is_off_keeps_its_recording(tmp_path):
    studio, track = blend_song(tmp_path)
    studio.project.settings.guide_mode = "always"
    track.guide_enabled = False
    full = mix_rms(studio, include_guide=True)
    studio.set_source_blend(0.0, track.id)
    assert mix_rms(studio, include_guide=True) == pytest.approx(full, rel=1e-6)


def test_a_bounce_ignores_the_blend(tmp_path):
    """Guide tones are never exported, so the crossfade cannot apply there."""
    studio, track = blend_song(tmp_path)
    before = mix_rms(studio, for_export=True)
    studio.set_source_blend(0.0, track.id)
    assert mix_rms(studio, for_export=True) == pytest.approx(before, rel=1e-6)


# ==========================================================================
# F38 -- the bus and master chains are cached
# ==========================================================================
def mixed_song(tmp_path, parts: int = 3):
    """Four parts with the shipped chains: two on the choir bus, the rest direct."""
    studio = make(tmp_path)
    bus = studio.project.buses[0]
    for i in range(parts):
        add_audio(studio, sing_part(i, 0.0), track_index=i)
    for i, track in enumerate(studio.project.tracks[:parts]):
        track.fx = presets.clean_vocal()
        track.output = bus.id if i < 2 else "master"
    bus.fx = presets.choir_bus()
    studio.project.master.fx = presets.master_transparent()
    return studio, bus


def count_chain_runs(monkeypatch):
    """How many times any ChainRuntime.process call happens."""
    runs = {"n": 0}
    real = ChainRuntime.process

    def counted(self, audio, sample_rate):
        runs["n"] += 1
        return real(self, audio, sample_rate)

    monkeypatch.setattr(ChainRuntime, "process", counted)
    return runs


def test_a_repeated_render_runs_no_chain_at_all(tmp_path, monkeypatch):
    studio, _bus = mixed_song(tmp_path)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    renderer.render(request)
    runs = count_chain_runs(monkeypatch)
    renderer.render(request)
    assert runs["n"] == 0, f"{runs['n']} chains re-ran with nothing changed"


def test_a_master_fader_move_runs_no_chain(tmp_path, monkeypatch):
    """The master gain is applied after the chain, so it cannot need it again."""
    studio, _bus = mixed_song(tmp_path)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    quiet = renderer.render(request).audio.copy()
    runs = count_chain_runs(monkeypatch)
    studio.project.master.gain_db = -6.0
    louder = renderer.render(request).audio
    assert runs["n"] == 0, f"{runs['n']} chains re-ran for a master fader"
    # ...and it still has to be audible, at exactly half the amplitude.
    assert float(np.max(np.abs(louder))) == pytest.approx(
        float(np.max(np.abs(quiet))) * 0.5, rel=0.01
    )


def test_a_fader_on_a_part_that_misses_the_bus_leaves_the_bus_chain_alone(
        tmp_path, monkeypatch):
    studio, _bus = mixed_song(tmp_path)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    renderer.render(request)
    runs = count_chain_runs(monkeypatch)
    studio.project.tracks[2].gain_db = -3.0       # straight to master
    renderer.render(request)
    assert runs["n"] == 1, (
        f"{runs['n']} chains ran; only the master's input changed"
    )


def test_a_fader_on_a_bus_part_reruns_its_bus_and_the_master_and_no_more(
        tmp_path, monkeypatch):
    studio, _bus = mixed_song(tmp_path)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    renderer.render(request)
    runs = count_chain_runs(monkeypatch)
    studio.project.tracks[0].gain_db = -3.0       # feeds the choir bus
    renderer.render(request)
    assert runs["n"] == 2, f"{runs['n']} chains ran; wanted the bus and the master"


#: Everything a summing stage's key has to notice. Each is applied to a mix with
#: real chains and has to change the audio -- a stage keyed on too little serves
#: stale samples at a plausible level, which is this codebase's failure shape.
STAGE_INPUTS = [
    ("track gain", lambda p, b: setattr(p.tracks[0], "gain_db", -6.0)),
    ("track gain, master-routed", lambda p, b: setattr(p.tracks[2], "gain_db", -6.0)),
    ("track pan", lambda p, b: setattr(p.tracks[0], "pan", -0.8)),
    ("track mute", lambda p, b: setattr(p.tracks[0], "mute", True)),
    ("track solo", lambda p, b: setattr(p.tracks[2], "solo", True)),
    ("track routing", lambda p, b: setattr(p.tracks[0], "output", "master")),
    ("track fx", lambda p, b: p.tracks[0].fx.slots.append(
        FxSlot(id="x", kind="builtin", name="highpass",
               params={"cutoff_frequency_hz": 900.0}))),
    ("track automation", lambda p, b: p.tracks[0].automation.__setitem__(
        "volume", [_point(0.0, -18.0), _point(4.0, 0.0)])),
    ("bus fx", lambda p, b: b.fx.slots.append(
        FxSlot(id="y", kind="builtin", name="gain", params={"gain_db": -8.0}))),
    ("bus fx edited", lambda p, b: b.fx.slots[0].params.__setitem__(
        "threshold_db", -40.0)),
    ("bus fx bypass", lambda p, b: setattr(b.fx, "bypassed", True)),
    ("bus gain", lambda p, b: setattr(b, "gain_db", -4.0)),
    ("bus pan", lambda p, b: setattr(b, "pan", 0.7)),
    ("bus mute", lambda p, b: setattr(b, "mute", True)),
    ("master gain", lambda p, b: setattr(p.master, "gain_db", -2.0)),
    ("master fx", lambda p, b: p.master.fx.slots.append(
        FxSlot(id="z", kind="builtin", name="gain", params={"gain_db": -5.0}))),
    ("master fx edited", lambda p, b: p.master.fx.slots[0].params.__setitem__(
        "gain_db", 6.0)),
    ("master fx bypass", lambda p, b: setattr(p.master.fx, "bypassed", True)),
    ("others_level while rehearsing", lambda p, b: (
        setattr(p.tracks[1], "armed", True),
        setattr(p.settings, "others_level", 0.2))),
]


def _point(beat: float, value: float):
    from acapella.core.model import AutomationPoint

    return AutomationPoint(beat, value)


@pytest.mark.parametrize("label,mutate", STAGE_INPUTS, ids=[s[0] for s in STAGE_INPUTS])
def test_every_input_to_a_summing_stage_changes_the_audio(tmp_path, label, mutate):
    studio, bus = mixed_song(tmp_path)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    before = renderer.render(request).audio.copy()
    mutate(studio.project, bus)
    after = renderer.render(request).audio
    assert not np.array_equal(before, after), (
        f"{label} left the mix byte-identical: the stage key did not notice it"
    )


@pytest.mark.parametrize("label,mutate", STAGE_INPUTS, ids=[s[0] for s in STAGE_INPUTS])
def test_the_cached_stages_produce_the_same_audio_as_rebuilding_them(
        tmp_path, label, mutate):
    """The cache has to be invisible. A stage cache that is *mostly* right is
    worse than none: it sounds plausible and it is wrong."""
    studio, bus = mixed_song(tmp_path)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)

    uncached = Renderer(studio.session)
    uncached._stages.budget = 0                 # nothing stored: the old renderer
    cached = Renderer(studio.session)
    cached.render(request)                      # fill the stage cache first
    mutate(studio.project, bus)

    a = cached.render(request).audio
    b = uncached.render(request).audio
    assert a.shape == b.shape
    assert np.array_equal(a, b), (
        f"{label}: the cached mix differs from a rebuilt one by "
        f"{float(np.max(np.abs(a - b))):.3g}"
    )


def test_the_mixer_still_gets_a_meter_for_every_part_and_bus(tmp_path):
    """Envelopes are cached too, and a skipped part must still report one."""
    studio, bus = mixed_song(tmp_path)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    first = renderer.render(request)
    studio.project.tracks[2].gain_db = -3.0      # only the master stage changes
    second = renderer.render(request)

    for key in list(first.envelopes):
        assert key in second.envelopes, f"no meter for {key} on the second render"
    for track in studio.project.tracks[:3]:
        assert second.envelopes[track.id].size > 0
    assert second.envelopes[bus.id].size > 0
    assert second.envelopes["master"].size > 0
    # The part that moved has to show it; the others must read the same as before.
    assert not np.array_equal(first.envelopes[studio.project.tracks[2].id],
                              second.envelopes[studio.project.tracks[2].id])
    assert np.array_equal(first.envelopes[studio.project.tracks[0].id],
                          second.envelopes[studio.project.tracks[0].id])
    assert np.array_equal(second.envelopes["master"],
                          envelope(second.audio, studio.project.settings.sample_rate))


def test_a_windowed_render_and_a_full_one_do_not_share_a_stage(tmp_path):
    """The windowed pass starts the effects cold, so its samples are different.

    Keying a bus on the track key alone would serve a preview's approximate
    audio as the full render's -- plausible level, wrong audio.
    """
    studio, _bus = mixed_song(tmp_path)
    renderer = Renderer(studio.session)
    whole = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    slice_of = RenderRequest(start_beat=0.0, end_beat=1.0, tail_seconds=0.0)
    assert not renderer._is_whole_song(*_window(renderer, slice_of))

    track = studio.project.tracks[0]
    length = _window(renderer, whole)[1]
    span_tag = renderer._track_pass(track, 0, _window(renderer, slice_of)[1], False)
    assert span_tag == "span", "no whole-song buffer yet, so this is the cold pass"
    renderer.render(whole)
    assert renderer._track_pass(track, 0, _window(renderer, slice_of)[1], False) == "full"
    assert renderer._track_pass(track, 0, length, False) == "full"


def _window(renderer: Renderer, request: RenderRequest) -> tuple[int, int]:
    start, end = renderer._frame_window(request)
    return start, end - start


# ==========================================================================
# F40 -- forget_take and take_audio on two threads
# ==========================================================================
def test_dropping_a_take_while_the_render_thread_loads_them(tmp_path):
    """`forget_take` used to walk a dict the render thread inserted into."""
    studio = make(tmp_path)
    project = studio.project
    track = project.tracks[0]
    renderer = Renderer(studio.session)

    tiny = (np.random.default_rng(0).standard_normal(480) * 0.1).astype(np.float32)
    ids = []
    for _ in range(400):
        take_id = new_id("take")
        sf.write(str(studio.session.audio_dir / f"{take_id}.wav"), tiny, SR,
                 subtype="FLOAT")
        project.takes.append(Take(id=take_id, track_id=track.id,
                                  file=f"{take_id}.wav", duration=len(tiny) / SR,
                                  sample_rate=SR, channels=1))
        ids.append(take_id)
    for take_id in ids:
        renderer.take_audio(take_id)

    errors: list[str] = []
    stop = threading.Event()

    def loader():
        n = 0
        while not stop.is_set():
            try:
                renderer.take_audio(ids[n % len(ids)])
            except Exception as exc:  # noqa: BLE001 - the point of the test
                errors.append(f"take_audio: {type(exc).__name__}: {exc}")
                return
            n += 1

    def dropper():
        n = 0
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            try:
                renderer.forget_take(ids[n % len(ids)])
            except Exception as exc:  # noqa: BLE001
                errors.append(f"forget_take: {type(exc).__name__}: {exc}")
                break
            n += 1
        stop.set()

    threads = [threading.Thread(target=loader), threading.Thread(target=dropper)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    stop.set()
    assert errors == [], errors


def test_forgetting_a_take_waits_for_the_store_that_holds_it(tmp_path):
    """The walk has to sit inside the lock that guards the inserts.

    It used to sit inside ``Renderer._lock``, as if the dict were protected,
    while ``take_audio`` inserted into a bare dict under no lock at all -- on the
    background render worker. That is not a race the timing test above can be
    relied on to catch, so this asserts the structure directly: a thread holding
    the store's own lock must be able to block ``forget_take``.
    """
    studio = make(tmp_path)
    take, _clip = add_audio(studio, tone(60, 0.5))
    renderer = Renderer(studio.session)
    renderer.take_audio(take.id)

    holding = threading.Event()

    def holder():
        with renderer._sources._lock:
            holding.set()
            time.sleep(0.4)

    thread = threading.Thread(target=holder)
    thread.start()
    assert holding.wait(5), "the holder thread never started"
    started = time.perf_counter()
    renderer.forget_take(take.id)
    waited = time.perf_counter() - started
    thread.join(10)
    assert waited > 0.15, (
        f"forget_take returned in {waited * 1000:.0f} ms without waiting for the "
        f"lock that guards the inserts it is walking past"
    )


def test_forgetting_a_take_drops_its_drum_slices_too(tmp_path):
    studio = make(tmp_path)
    take, _clip = add_audio(studio, tone(60, 1.0))
    renderer = Renderer(studio.session)

    class Sound:
        take_id = take.id
        lane = "kick"
        start = 0.0
        end = 0.2

    assert renderer.drum_sound(Sound()).size > 0
    assert renderer.take_audio(take.id)[0].size > 0
    held = len(renderer._sources._items)
    assert held == 2, f"expected the take and one slice, held {held}"
    renderer.forget_take(take.id)
    assert renderer._sources._items == {}


# ==========================================================================
# F41 -- an export measures the mix once
# ==========================================================================
def test_an_export_measures_the_mix_once(tmp_path, monkeypatch):
    studio = make(tmp_path)
    add_audio(studio, sing_part(0, 0.0))
    studio.project.master.normalise_on_export = True
    renderer = Renderer(studio.session)

    calls = {"n": 0}
    real = meter.measure

    def counted(audio, sample_rate, loudness=True, true_peak=True):
        calls["n"] += 1
        return real(audio, sample_rate, loudness, true_peak)

    monkeypatch.setattr(meter, "measure", counted)
    monkeypatch.setattr("acapella.dsp.render.measure", counted)
    result = renderer.render(RenderRequest(for_export=True, end_beat=8.0,
                                           tail_seconds=0.05))
    assert calls["n"] == 1, f"the whole mix was measured {calls['n']} times"

    # And the derived numbers have to be the real ones, not merely present.
    fresh = real(result.audio, result.sample_rate)
    assert result.levels.peak_db == pytest.approx(fresh.peak_db, abs=0.02)
    assert result.levels.true_peak_db == pytest.approx(fresh.true_peak_db, abs=0.02)
    assert result.levels.rms_db == pytest.approx(fresh.rms_db, abs=0.05)
    assert result.levels.lufs == pytest.approx(fresh.lufs, abs=0.1)
    assert result.levels.lufs > -100.0, "silence would make this vacuous"


def test_shifting_levels_matches_measuring_the_scaled_audio():
    rng = np.random.default_rng(5)
    audio = (rng.standard_normal((48000 * 2, 2)) * 0.1).astype(np.float32)
    before = meter.measure(audio, 48000)
    for db in (-6.0, -0.5, 3.0):
        scaled = (audio * float(10.0 ** (db / 20.0))).astype(np.float32)
        after = meter.measure(scaled, 48000)
        moved = before.shifted(db)
        assert moved.peak_db == pytest.approx(after.peak_db, abs=1e-3)
        assert moved.true_peak_db == pytest.approx(after.true_peak_db, abs=1e-3)
        assert moved.rms_db == pytest.approx(after.rms_db, abs=1e-3)
        assert moved.lufs == pytest.approx(after.lufs, abs=1e-3)


def test_silence_does_not_sink_below_the_floor():
    assert meter.Levels().shifted(-20.0).peak_db == pytest.approx(-120.0)
    assert meter.normalise(np.zeros((100, 2), dtype=np.float32), 48000, -14.0).gain_db == 0.0


def test_normalise_to_still_returns_two_values():
    rng = np.random.default_rng(6)
    audio = (rng.standard_normal((48000, 2)) * 0.1).astype(np.float32)
    scaled, gain = meter.normalise_to(audio, 48000, -14.0)
    assert scaled.shape == audio.shape
    assert isinstance(gain, float)


# ==========================================================================
# F42 -- 16-bit dither in float32 blocks
# ==========================================================================
def test_a_16_bit_bounce_is_dithered_and_reproducible(tmp_path):
    sr = 48000
    # Quiet enough that plain truncation would be audible grit.
    audio = (np.sin(np.arange(sr) / sr * 2 * np.pi * 440.0) * 0.0004).astype(np.float32)
    stereo = np.column_stack([audio, audio])

    first = write_audio(tmp_path / "a", stereo, sr, "PCM_16")
    second = write_audio(tmp_path / "b", stereo, sr, "PCM_16")
    a, sr_a = sf.read(str(first), dtype="float32", always_2d=True)
    b, _sr_b = sf.read(str(second), dtype="float32", always_2d=True)
    assert sr_a == sr
    assert a.shape == stereo.shape
    assert np.array_equal(a, b), "the same mix must bounce to the same file"

    step = 1.0 / 32768.0
    truncated = np.round(stereo / step) * step
    assert not np.allclose(a, truncated, atol=step * 0.2), "no dither was applied"
    assert float(np.max(np.abs(a - stereo))) < 2.5 * step, "the dither is one step"


def test_a_16_bit_bounce_crosses_block_boundaries_cleanly(tmp_path):
    """Two blocks' worth, so the loop itself is under test."""
    from acapella.dsp.render import DITHER_BLOCK_FRAMES

    sr = 48000
    n = DITHER_BLOCK_FRAMES + 1000
    ramp = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    path = write_audio(tmp_path / "long", ramp, sr, "PCM_16")
    back, _sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert back.shape == (n, 1)
    assert float(np.max(np.abs(back[:, 0] - ramp))) < 2.5 / 32768.0
    # Every block has to carry signal: a loop that wrote one and stopped, or
    # padded with silence, is exactly the quiet failure this codebase produces.
    edge = DITHER_BLOCK_FRAMES
    assert float(np.sqrt(np.mean(np.square(back[edge:, 0])))) > 0.4


def test_a_16_bit_bounce_allocates_per_block_not_per_song(tmp_path):
    """The cost has to be flat in the mix's length, not linear in it.

    Six song-length float64 temporaries for a float32 mix: a four-minute 192 kHz
    bounce drew 2949 MB of transient allocation against a 369 MB mix, and one
    minute drew 737 MB, so it was strictly linear. On a 16 GB machine with long
    takes loaded and the caches full, that is a MemoryError on the last step of
    an export. So this measures a mix and a mix three times longer and asserts
    the peak barely moves.
    """
    import tracemalloc

    from acapella.dsp.render import DITHER_BLOCK_FRAMES

    sr = 48000
    rng = np.random.default_rng(8)

    def peak_for(blocks: int) -> int:
        frames = DITHER_BLOCK_FRAMES * blocks
        mix = (rng.standard_normal((frames, 2)) * 0.2).astype(np.float32)
        tracemalloc.start()
        tracemalloc.reset_peak()
        write_audio(tmp_path / f"bounce{blocks}", mix, sr, "PCM_16")
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return peak

    one = peak_for(1)
    three = peak_for(3)
    assert three < one * 1.5, (
        f"three blocks peaked at {three / 1e6:.0f} MB against {one / 1e6:.0f} MB "
        f"for one: the allocation is still growing with the song"
    )


def test_a_16_bit_bounce_holds_its_ceiling(tmp_path):
    loud = np.full((1000, 2), 1.0, dtype=np.float32)
    path = write_audio(tmp_path / "loud", loud, 48000, "PCM_16")
    back, _sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert float(np.max(back)) < 1.0, "16-bit full scale must not wrap"


# ==========================================================================
# F43 -- the take cache has a budget
# ==========================================================================
def test_take_audio_is_evicted_once_the_budget_is_reached(tmp_path):
    studio = make(tmp_path)
    project = studio.project
    track = project.tracks[0]
    renderer = Renderer(studio.session)

    audio = (np.random.default_rng(1).standard_normal(SR) * 0.1).astype(np.float32)
    one_take = audio.nbytes
    renderer._sources.budget = int(one_take * 2.5)

    ids = []
    for i in range(6):
        take_id = new_id("take")
        sf.write(str(studio.session.audio_dir / f"{take_id}.wav"), audio, SR,
                 subtype="FLOAT")
        project.takes.append(Take(id=take_id, track_id=track.id,
                                  file=f"{take_id}.wav", duration=len(audio) / SR,
                                  sample_rate=SR, channels=1))
        ids.append(take_id)
        renderer.take_audio(take_id)

    assert len(renderer._sources._items) <= 3, (
        f"held {len(renderer._sources._items)} takes against a budget of 2.5"
    )
    assert renderer._sources.megabytes * 1024 * 1024 <= renderer._sources.budget
    # The most recently touched one is still there, and the oldest is gone.
    assert renderer._sources._items.get(f"{ids[-1]}:{SR}") is not None
    assert renderer._sources._items.get(f"{ids[0]}:{SR}") is None
    # ...and an evicted take still comes back correct rather than empty.
    again, rate = renderer.take_audio(ids[0])
    assert rate == SR
    assert np.allclose(again, audio, atol=1e-6)


def test_the_take_cache_is_still_keyed_by_rate(tmp_path):
    studio = make(tmp_path)
    take, _clip = add_audio(studio, tone(60, 1.0))
    renderer = Renderer(studio.session)
    at_project_rate, rate = renderer.take_audio(take.id)
    assert rate == SR
    studio.project.settings.sample_rate = SR * 2
    resampled, faster = renderer.take_audio(take.id)
    assert faster == SR * 2
    assert resampled.size == pytest.approx(at_project_rate.size * 2, rel=0.01)


# ==========================================================================
# F44 -- float32 coefficients and a power-law gain curve
# ==========================================================================
def test_the_eq_filters_in_float32():
    params = dict(bi.get("eq").defaults())
    params["b3_gain"] = 6.0
    from acapella.fx import eq

    sections = eq.sos_for(params, 48000)
    assert sections.dtype == np.float32, "float64 sos promote sosfilt's output"
    x = (np.random.default_rng(2).standard_normal((4800, 1)) * 0.2).astype(np.float32)
    out = eq.ParametricEq(params).process(x, 48000)
    assert out.dtype == np.float32
    # And the band still does what it says: +6 dB at 700 Hz.
    assert eq.response_db(params, [700.0], 48000)[0] == pytest.approx(6.0, abs=0.2)


def test_the_crossover_hands_sosfilt_float32_sections(monkeypatch):
    """float64 sections promote sosfilt's *output*, whatever the input dtype."""
    seen = []
    real = bi.sosfilt

    def watched(sos, x, axis=0):
        out = real(sos, x, axis=axis)
        seen.append((np.asarray(sos).dtype, np.asarray(x).dtype,
                     np.asarray(out).dtype))
        return out

    monkeypatch.setattr(bi, "sosfilt", watched)
    x = (np.random.default_rng(9).standard_normal((4800, 1)) * 0.2).astype(np.float32)
    bi._crossover(x, 48000, 6000.0)
    assert seen, "the crossover did not filter anything"
    for sections, given, produced in seen:
        assert sections == np.float32, (
            "float64 sections hand back 92 MB of float64 where 46 MB of float32 "
            "would do, on a 60 s mono part at 192 kHz"
        )
        assert given == np.float32 and produced == np.float32


def test_the_crossover_filters_in_float32():
    sr = 48000
    split = 6000.0
    x = (np.random.default_rng(3).standard_normal((4800, 1)) * 0.2).astype(np.float32)
    low, high = bi._crossover(x, sr, split)
    assert low.dtype == np.float32 and high.dtype == np.float32
    assert low.shape == x.shape and high.shape == x.shape
    # It still splits where it says: the low band keeps 220 Hz and drops 12 kHz,
    # the high band the other way about.
    t = np.arange(sr) / sr

    def amplitude(signal, settled=slice(4800, None)):
        return float(np.max(np.abs(signal[settled])))

    for freq, keeps_low in ((220.0, True), (12000.0, False)):
        tone_in = np.sin(2 * np.pi * freq * t, dtype=np.float32).reshape(-1, 1)
        lo, hi = bi._crossover(tone_in, sr, split)
        kept, dropped = (lo, hi) if keeps_low else (hi, lo)
        assert amplitude(kept) > 0.9, freq
        assert amplitude(dropped) < 0.1, freq
    # And a true LR4 pair sums to unity *at* the crossover -- each side is -6 dB
    # and they are in phase there. The 4th-order Butterworth pair this replaced
    # summed to +3 dB, so a de-esser that was not compressing at all boosted the
    # very band it exists to tame.
    at_split = np.sin(2 * np.pi * split * t, dtype=np.float32).reshape(-1, 1)
    lo, hi = bi._crossover(at_split, sr, split)
    assert amplitude(lo + hi) == pytest.approx(1.0, abs=0.05)


def test_the_power_law_gain_curve_is_the_db_round_trip():
    """The same curve, not merely a similar one."""
    env = np.logspace(-5, 0.3, 4000, dtype=np.float32)[:, None]
    for threshold, ratio in ((-28.0, 4.0), (-6.0, 2.0), (-40.0, 12.0), (-20.0, 1.0)):
        env_db = 20.0 * np.log10(np.maximum(env, 1e-9))
        over = np.maximum(0.0, env_db - threshold)
        old = np.power(10.0, (-over * (1.0 - 1.0 / max(1.0, ratio))) / 20.0)
        new = bi._downward_gain(env, threshold, ratio)
        assert new.dtype == np.float32
        assert float(np.max(np.abs(new - old))) < 2e-6, (threshold, ratio)
    # Below the threshold it is exactly unity, so quiet material is untouched.
    quiet = np.full((16, 1), 10.0 ** (-40.0 / 20.0), dtype=np.float32)
    assert np.all(bi._downward_gain(quiet, -20.0, 4.0) == 1.0)


def test_the_de_esser_still_reduces_sibilance_by_the_same_amount():
    """A bright band over the threshold has to come down, and the low band must not."""
    sr = 48000
    n = sr
    t = np.arange(n) / sr
    low = np.sin(2 * np.pi * 220.0 * t, dtype=np.float32) * np.float32(0.3)
    bright = np.sin(2 * np.pi * 9000.0 * t, dtype=np.float32) * np.float32(0.3)
    x = (low + bright).reshape(-1, 1)

    out = bi.DeEsser(6500.0, -28.0, 4.0, 60.0).process(x, sr)
    assert out.dtype == np.float32
    assert out.shape == x.shape

    def band(signal, freq):
        window = np.hanning(len(signal)).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(signal[:, 0] * window))
        bin_index = int(round(freq / (sr / len(signal))))
        return float(np.max(spectrum[bin_index - 3:bin_index + 4]))

    assert band(out, 220.0) == pytest.approx(band(x, 220.0), rel=0.05), (
        "the low band passes untouched"
    )
    assert band(out, 9000.0) < band(x, 9000.0) * 0.5, "the bright band was not tamed"


def test_the_multiband_compressor_still_compresses_each_band():
    sr = 48000
    t = np.arange(sr) / sr
    x = sum(
        np.sin(2 * np.pi * f * t, dtype=np.float32) * np.float32(0.3)
        for f in (80.0, 1000.0, 8000.0)
    ).reshape(-1, 1)
    out = bi.MultibandCompressor(180.0, 4000.0, -20.0, -18.0, -16.0, 2.5,
                                 15.0, 180.0, 0.0).process(x, sr)
    assert out.dtype == np.float32
    assert out.shape == x.shape
    settled = slice(sr // 2, None)
    assert float(np.max(np.abs(out[settled]))) < float(np.max(np.abs(x[settled])))
    assert float(np.sqrt(np.mean(np.square(out[settled])))) > 0.05, "not silence"


# ==========================================================================
# F45 -- Stereo Width writes into one array
# ==========================================================================
def test_stereo_width_is_unchanged_by_the_preallocated_write():
    rng = np.random.default_rng(4)
    x = (rng.standard_normal((9600, 2)) * 0.3).astype(np.float32)
    for width in (0.0, 0.5, 1.0, 1.15, 2.0):
        mid = (x[:, 0] + x[:, 1]) * np.float32(0.5)
        side = (x[:, 0] - x[:, 1]) * np.float32(0.5 * width)
        wanted = np.column_stack([mid + side, mid - side]).astype(np.float32)
        got = bi.WidthProcessor(width).process(x, 48000)
        assert got.dtype == np.float32
        assert np.array_equal(got, wanted), f"width {width} changed the output"
    # Width 1.0 is a no-op, and width 0 collapses to mono.
    assert np.allclose(bi.WidthProcessor(1.0).process(x, 48000), x, atol=1e-6)
    collapsed = bi.WidthProcessor(0.0).process(x, 48000)
    assert np.allclose(collapsed[:, 0], collapsed[:, 1], atol=1e-6)


def test_stereo_width_still_returns_two_channels_for_wider_input():
    """`np.empty_like` would have handed back uninitialised extra columns."""
    x = (np.random.default_rng(5).standard_normal((100, 3)) * 0.3).astype(np.float32)
    assert bi.WidthProcessor(1.5).process(x, 48000).shape == (100, 2)


def test_stereo_width_leaves_mono_alone():
    x = np.ones((100, 1), dtype=np.float32)
    assert np.array_equal(bi.WidthProcessor(1.5).process(x, 48000), x)


# ==========================================================================
# The stage cache's own budget
# ==========================================================================
def test_the_stage_cache_is_bounded(tmp_path):
    studio, _bus = mixed_song(tmp_path, parts=2)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    renderer._stages.budget = 1 << 20              # one megabyte: far too small
    for gain in (-1.0, -2.0, -3.0, -4.0, -5.0):
        studio.project.tracks[0].gain_db = gain
        renderer.render(request)
    assert renderer._stages.megabytes <= 1.0 + 1e-6
    assert STAGE_CACHE_BYTES > 0
