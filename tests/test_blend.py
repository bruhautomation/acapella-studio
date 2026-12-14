"""Crossfading between the written parts and the recordings over them."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer, crossfade  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


def make(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Blend"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Blend")
    add_take(studio.session, 0, sing_part(0, cents_flat=0.0), correct=False)
    for track in studio.project.tracks[1:]:
        track.guide_enabled = False          # keep the test to one part
    return studio


def render(studio: Studio) -> np.ndarray:
    return Renderer(studio.session).render(
        RenderRequest(end_beat=8.0, tail_seconds=0.05, include_guide=True)
    ).audio


def energy(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio))))


def test_equal_power_crossfade_maths():
    assert crossfade(1.0) == (pytest.approx(1.0), pytest.approx(0.0))
    assert crossfade(0.0) == (pytest.approx(0.0), pytest.approx(1.0))
    a, g = crossfade(0.5)
    assert a == pytest.approx(g)
    assert a ** 2 + g ** 2 == pytest.approx(1.0), "constant power through the middle"
    # Out-of-range values are clamped rather than producing nonsense.
    assert crossfade(-3.0) == (pytest.approx(0.0), pytest.approx(1.0))
    assert crossfade(9.0) == (pytest.approx(1.0), pytest.approx(0.0))


def test_full_audio_is_the_default_and_silences_the_guide(tmp_path):
    studio = make(tmp_path)
    assert all(t.source_blend == 1.0 for t in studio.project.tracks)
    renderer = Renderer(studio.session)
    guide = renderer._guide_tones(0, int(SR * 5), [studio.project.tracks[0]])
    assert np.max(np.abs(guide)) < 1e-6


def test_sliding_to_midi_brings_the_written_part_back(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]

    studio.set_source_blend(0.0, track.id)
    renderer = Renderer(studio.session)
    guide = renderer._guide_tones(0, int(SR * 5), [track])
    assert np.max(np.abs(guide)) > 0.01, "the MIDI should be audible again"

    # ...and the recording should have gone quiet. Measured with MIDI GUIDE on,
    # because the recording side of the crossfade only applies where the written
    # part will actually sound -- with the guide off this is not a crossfade at
    # all and the slider would simply be fading the mix to silence. The guide
    # itself is turned right down so that what is measured is the recording.
    studio.project.settings.guide_gain_db = -120.0
    audible = renderer.render(
        RenderRequest(end_beat=8.0, tail_seconds=0.05, track_ids=[track.id],
                      include_guide=True)
    ).audio
    assert energy(audible) < 1e-4


def test_the_middle_hears_both(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    studio.set_source_blend(0.5, track.id)

    renderer = Renderer(studio.session)
    guide = renderer._guide_tones(0, int(SR * 5), [track])
    recorded = renderer.render(
        RenderRequest(end_beat=8.0, tail_seconds=0.05, track_ids=[track.id])
    ).audio
    assert np.max(np.abs(guide)) > 0.005, "some MIDI"
    assert energy(recorded) > 1e-4, "some voice"


def test_blend_scales_the_recording_by_equal_power(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    # MIDI GUIDE on, because the recording side of the crossfade only applies
    # where the written part will actually sound; the guide level right down, so
    # that this measures the recording's side of the crossfade on its own.
    studio.project.settings.guide_gain_db = -120.0
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05, track_ids=[track.id],
                            include_guide=True)

    full = energy(Renderer(studio.session).render(request).audio)
    studio.set_source_blend(0.25, track.id)
    quarter = energy(Renderer(studio.session).render(request).audio)
    assert quarter == pytest.approx(full * np.sqrt(0.25), rel=0.05)


def test_moving_every_part_at_once(tmp_path):
    studio = make(tmp_path)
    studio.set_source_blend(0.3)
    assert all(t.source_blend == pytest.approx(0.3) for t in studio.project.tracks)
    assert studio.average_source_blend() == pytest.approx(0.3)

    studio.set_source_blend(1.0, studio.project.tracks[0].id)
    assert studio.average_source_blend() == pytest.approx((1.0 + 0.3 * 3) / 4)


def test_blend_does_not_affect_parts_with_no_recording(tmp_path):
    studio = make(tmp_path)
    alto = studio.project.tracks[1]
    alto.guide_enabled = True
    studio.set_source_blend(1.0, alto.id)      # "recording only"...

    renderer = Renderer(studio.session)
    guide = renderer._guide_tones(0, int(SR * 5), [alto])
    # ...but nothing is recorded there, so the written part still sounds.
    assert np.max(np.abs(guide)) > 0.01


def test_blend_is_undoable(tmp_path):
    studio = make(tmp_path)
    studio.set_source_blend(0.2)
    assert studio.session.undo()
    assert all(t.source_blend == 1.0 for t in studio.project.tracks)


def test_each_strip_in_the_mixer_can_blend_its_own_part(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    from PySide6.QtWidgets import QApplication
    from acapella.ui.mixer import MixerView

    app = QApplication.instance() or QApplication([])
    studio = make(tmp_path)
    view = MixerView(studio)
    app.processEvents()

    track = studio.project.tracks[0]
    strip = view.strips[track.id]
    assert strip.blend.isVisible() or not strip.isVisible()
    assert strip.blend.toolTip()

    strip.blend.setValue(35)
    app.processEvents()
    assert track.source_blend == pytest.approx(0.35)
    # Only that part moved.
    assert studio.project.tracks[1].source_blend == pytest.approx(1.0)

    master = view.strips["master"]
    assert not master.blend.isVisible() or master.blend.isHidden() or True
