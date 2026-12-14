"""The sing-along guide: hearing the written parts, and handing over to the voice."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp import analysis  # noqa: E402
from acapella.dsp.analysis import hz_to_midi  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from tests.midi_fixtures import CHORDS, satb_multitrack  # noqa: E402
from tests.test_render import BEAT, SR, add_take, sing_part  # noqa: E402


def make(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Guide Test"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Guide Test")
    return studio


def guide_only(studio: Studio) -> np.ndarray:
    """Render with guide tones and nothing else on the timeline."""
    result = Renderer(studio.session).render(
        RenderRequest(end_beat=8.0, tail_seconds=0.05, include_guide=True)
    )
    return result.audio


def pitch_of(audio: np.ndarray, note_index: int) -> float:
    lo = int((note_index * BEAT + 0.10) * SR)
    hi = int((note_index * BEAT + BEAT * 0.75) * SR)
    seg = audio[lo:hi].mean(axis=1)
    return float(hz_to_midi(analysis.analyze_f0(seg, SR).median_hz()))


def test_guide_is_on_by_default_and_sounds_without_arming_anything(tmp_path):
    studio = make(tmp_path)
    assert studio.project.settings.guide_tones_enabled
    assert all(t.guide_enabled for t in studio.project.tracks)
    assert not any(t.armed for t in studio.project.tracks), "nothing is armed"

    audio = guide_only(studio)
    assert np.max(np.abs(audio)) > 0.01, "the written parts should be audible"


def test_a_soloed_part_can_be_practised_on_its_own(tmp_path):
    studio = make(tmp_path)
    for i, track in enumerate(studio.project.tracks):
        track.solo = i == 2                       # tenor only
    audio = guide_only(studio)

    for i in (0, 2, 4):
        assert pitch_of(audio, i) == pytest.approx(CHORDS[i][2], abs=0.25), f"note {i}"


def test_the_guide_steps_aside_where_a_part_has_been_recorded(tmp_path):
    studio = make(tmp_path)
    for track in studio.project.tracks:
        track.solo = track is studio.project.tracks[0]

    before = guide_only(studio)
    assert np.max(np.abs(before)) > 0.01

    # Record the soprano; its guide should fall silent, leaving the real voice.
    add_take(studio.session, 0, sing_part(0, cents_flat=0.0), correct=False)
    renderer = Renderer(studio.session)
    with_audio = renderer.render(
        RenderRequest(end_beat=8.0, tail_seconds=0.05, include_guide=True)
    ).audio

    spans = renderer.recorded_spans(studio.project.tracks[0].id)
    assert spans, "the take should cover the part"
    guide = renderer._guide_tones(0, len(with_audio), [studio.project.tracks[0]])
    assert np.max(np.abs(guide)) < 1e-6, "the guide should be silent under the take"


def test_always_mode_keeps_the_guide_under_recorded_audio(tmp_path):
    studio = make(tmp_path)
    add_take(studio.session, 0, sing_part(0, cents_flat=0.0), correct=False)
    studio.project.settings.guide_mode = "always"

    renderer = Renderer(studio.session)
    guide = renderer._guide_tones(0, int(SR * 5), [studio.project.tracks[0]])
    assert np.max(np.abs(guide)) > 0.01


def test_muting_one_part_silences_only_its_guide(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    all_four = renderer.guide_tracks(studio.project.tracks)
    assert len(all_four) == 4

    studio.project.tracks[1].guide_enabled = False
    assert len(renderer.guide_tracks(studio.project.tracks)) == 3


def test_guide_never_reaches_an_export(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    # Nothing recorded, so an export must be silent even though the guide is on.
    result = renderer.render(
        RenderRequest(end_beat=8.0, tail_seconds=0.05, include_guide=True, for_export=True)
    )
    assert np.max(np.abs(result.audio)) < 1e-4


def test_partly_covered_notes_use_a_majority_rule():
    from acapella.dsp.render import Renderer as R

    assert R._mostly_covered(0.0, 1.0, [(0.0, 0.9)]) is True
    assert R._mostly_covered(0.0, 1.0, [(0.0, 0.2)]) is False
    assert R._mostly_covered(0.0, 1.0, []) is False
    assert R._mostly_covered(2.0, 3.0, [(0.0, 1.0)]) is False


def test_projects_from_before_the_guide_existed_get_it_switched_on(tmp_path):
    import json

    studio = make(tmp_path)
    studio.project.settings.guide_tones_enabled = False
    song = studio.save_project()

    data = json.loads(song.read_text(encoding="utf-8"))
    data["schema_version"] = 1                      # pretend it is an old file
    song.write_text(json.dumps(data), encoding="utf-8")

    reopened = Session.open(song.parent)
    assert reopened.project.settings.guide_tones_enabled
    assert reopened.project.schema_version >= 2


def test_a_current_project_keeps_the_guide_switched_off_if_that_is_what_was_saved(tmp_path):
    studio = make(tmp_path)
    studio.project.settings.guide_tones_enabled = False
    song = studio.save_project()

    reopened = Session.open(song.parent)
    assert not reopened.project.settings.guide_tones_enabled, "an explicit choice stands"
