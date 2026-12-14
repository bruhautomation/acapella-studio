from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import (  # noqa: E402
    Clip,
    CorrectionSettings,
    PitchMode,
    Take,
)
from acapella.core.session import Session  # noqa: E402
from acapella.dsp import analysis  # noqa: E402
from acapella.dsp.analysis import hz_to_midi, midi_to_hz  # noqa: E402
from acapella.dsp.render import Renderer, RenderRequest  # noqa: E402
from acapella.fx import presets  # noqa: E402
from acapella.fx.chain import apply_chain  # noqa: E402
from acapella.midi.build import apply_import  # noqa: E402
from acapella.midi.importer import load_midi  # noqa: E402
from acapella.util.ids import new_id  # noqa: E402
from tests.midi_fixtures import CHORDS, satb_multitrack  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402

SR = 44100
BPM = 96.0
BEAT = 60.0 / BPM


def build_session(tmp_path: Path) -> Session:
    imported = load_midi(satb_multitrack(tmp_path / "satb.mid"))
    session = Session.new("Render Test")
    apply_import(session, imported)
    session.project.settings.sample_rate = SR
    session.save(tmp_path / "Render Test")
    return session


def sing_part(voice_index: int, cents_flat: float) -> np.ndarray:
    """A take of one SATB line, uniformly out of tune by ``cents_flat``."""
    pieces = []
    for chord in CHORDS:
        hz = float(midi_to_hz(chord[voice_index])) * 2 ** (-cents_flat / 1200.0)
        note = voice_like(hz, BEAT * 0.92, sr=SR)
        pieces.append(note)
        pieces.append(np.zeros(int(SR * BEAT * 0.08), dtype=np.float32))
    return np.concatenate(pieces)


def add_take(session: Session, track_index: int, audio: np.ndarray, *, correct: bool) -> Clip:
    project = session.project
    track = project.tracks[track_index]
    take_id = new_id("take")
    filename = f"{take_id}.wav"
    sf.write(str(session.audio_dir / filename), audio, SR, subtype="FLOAT")

    take = Take(
        id=take_id, track_id=track.id, file=filename,
        duration=len(audio) / SR, sample_rate=SR, channels=1, name=f"{track.name} 1",
    )
    project.takes.append(take)

    clip = Clip(
        id=new_id("clip"), track_id=track.id, take_id=take_id, start_beat=0.0,
        correction=CorrectionSettings(
            enabled=correct, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.0
        ),
    )
    project.clips.append(clip)
    return clip


def rendered_pitch(result, note_index: int) -> float:
    """Median MIDI pitch of one beat of the rendered mix."""
    sr = result.sample_rate
    start = int((note_index * BEAT + 0.12) * sr)
    end = int((note_index * BEAT + BEAT * 0.85) * sr)
    seg = result.audio[start:end].mean(axis=1)
    return float(hz_to_midi(analysis.analyze_f0(seg, sr).median_hz()))


def test_render_places_a_clip_and_leaves_it_alone_when_correction_is_off(tmp_path):
    session = build_session(tmp_path)
    add_take(session, 0, sing_part(0, cents_flat=40.0), correct=False)

    renderer = Renderer(session)
    result = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))

    assert result.sample_rate == SR
    assert result.audio.shape[1] == 2
    assert np.max(np.abs(result.audio)) > 0.05
    # 40 cents flat, untouched.
    assert rendered_pitch(result, 0) == pytest.approx(CHORDS[0][0] - 0.40, abs=0.12)


def test_render_corrects_pitch_against_the_score(tmp_path):
    session = build_session(tmp_path)
    add_take(session, 0, sing_part(0, cents_flat=40.0), correct=True)

    renderer = Renderer(session)
    result = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))

    for i in (0, 2, 4, 6):
        assert rendered_pitch(result, i) == pytest.approx(CHORDS[i][0], abs=0.15), f"note {i}"


def test_four_parts_mix_together(tmp_path):
    session = build_session(tmp_path)
    for voice in range(4):
        add_take(session, voice, sing_part(voice, cents_flat=25.0), correct=True)

    renderer = Renderer(session)
    result = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert np.max(np.abs(result.audio)) > 0.1

    # Each part, on its own, lands on the written pitch...
    parts = []
    for voice, track in enumerate(session.project.tracks):
        solo = renderer.render(
            RenderRequest(end_beat=8.0, tail_seconds=0.1, track_ids=[track.id])
        )
        assert rendered_pitch(solo, 0) == pytest.approx(CHORDS[0][voice], abs=0.2), track.name
        parts.append(solo.audio)

    # ...and the mix is exactly their sum, since the buses here are empty.
    stacked = np.sum(parts, axis=0)[: len(result.audio)]
    assert np.allclose(stacked, result.audio[: len(stacked)], atol=1e-5)


def test_solo_and_mute_control_the_mix(tmp_path):
    session = build_session(tmp_path)
    for voice in range(2):
        add_take(session, voice, sing_part(voice, cents_flat=0.0), correct=False)
    renderer = Renderer(session)

    full = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    session.project.tracks[0].mute = True
    muted = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert np.sum(np.abs(muted.audio)) < np.sum(np.abs(full.audio))

    session.project.tracks[0].mute = False
    session.project.tracks[1].solo = True
    soloed = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert np.sum(np.abs(soloed.audio)) < np.sum(np.abs(full.audio))


def test_track_fx_and_bus_routing_change_the_sound(tmp_path):
    session = build_session(tmp_path)
    add_take(session, 0, sing_part(0, cents_flat=0.0), correct=False)
    renderer = Renderer(session)
    dry = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))

    session.project.tracks[0].fx = presets.background_stack()
    session.project.buses[0].fx = presets.choir_bus()
    wet = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))

    assert not np.allclose(dry.audio, wet.audio)
    assert not renderer.warnings, renderer.warnings


def test_render_caches_clip_audio(tmp_path):
    session = build_session(tmp_path)
    add_take(session, 0, sing_part(0, cents_flat=30.0), correct=True)
    renderer = Renderer(session)

    import time

    t0 = time.perf_counter()
    renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    first = time.perf_counter() - t0

    t0 = time.perf_counter()
    renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    second = time.perf_counter() - t0

    assert second < first * 0.6, f"cache did not help: {first:.2f}s then {second:.2f}s"


def test_export_writes_a_wav_and_stems(tmp_path):
    session = build_session(tmp_path)
    for voice in range(2):
        add_take(session, voice, sing_part(voice, cents_flat=10.0), correct=False)
    session.project.master.fx = presets.master_transparent()

    renderer = Renderer(session)
    target = session.export_dir / "mix.wav"
    result = renderer.export(target, RenderRequest(end_beat=8.0, tail_seconds=0.5))

    assert target.exists()
    data, sr = sf.read(str(target), dtype="float32")
    assert sr == SR
    assert data.shape[1] == 2
    assert np.max(np.abs(data)) <= 1.0
    assert result.levels.true_peak_db <= -0.5

    stems = renderer.export_stems(session.export_dir / "stems")
    names = {p.stem for p in stems}
    # A stem per sung part; buses and returns get their own; the master limiter's
    # change to the sound is the "Master effects" stem, so they sum to the mix.
    assert {t.name for t in session.project.tracks[:2]} <= names | {p.stem for p in stems if p.parent.name == "Inside buses"}
    assert all(p.exists() for p in stems)


def test_missing_take_file_is_reported_not_crashed(tmp_path):
    session = build_session(tmp_path)
    clip = add_take(session, 0, sing_part(0, 0.0), correct=False)
    (session.audio_dir / session.project.take_by_id(clip.take_id).file).unlink()

    renderer = Renderer(session)
    result = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert any("missing audio" in w for w in result.warnings)


def test_every_builtin_effect_runs(tmp_path):
    from acapella.core.model import FxChain, FxSlot
    from acapella.fx import builtins as bi

    noise = (np.random.default_rng(7).standard_normal((SR // 2, 2)) * 0.1).astype(np.float32)
    for key, spec in bi.REGISTRY.items():
        if key == "convolution":
            continue                       # needs an impulse response file
        chain = FxChain(slots=[FxSlot(kind="builtin", name=key, params=spec.defaults())])
        out = apply_chain(noise, SR, chain)
        assert np.all(np.isfinite(out)), key
        assert out.shape[0] == noise.shape[0], key
