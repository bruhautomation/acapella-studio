"""A style's feel rewrites the whole song (compose/theory/feel.py), not only the parts added under it.

Ben, listening to the audit: the styles were chord charts under a straight nursery rhyme -- doo-wop with no
shuffle, jazz with no swing, a carol with no lilt. "Here is what I have, mutate it to the vision." So with
``Spec.restyle`` the melody's rhythm moves into the feel (meter, swing, pushes), the backing grooves in it,
and the musicality gates still hold.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "musicality_audit"))
sys.path.insert(0, str(ROOT / "tools"))

from acapella.compose import arranger as A  # noqa: E402
from acapella.compose.theory import engine as EN  # noqa: E402
from acapella.compose.theory import feel as FE  # noqa: E402
from acapella.core.model import Note  # noqa: E402
from acapella.core.timebase import TempoEvent, TempoMap, TimeSignatureEvent  # noqa: E402

import metrics as M  # noqa: E402  (the audit's own, independent measures)

C4, D4, E4, F4, G4, A4 = 60, 62, 64, 65, 67, 69
WORDS = "twin kle twin kle lit tle star how I won der what you are".split()


def twinkle() -> A.Song:
    seq = [C4, C4, G4, G4, A4, A4, (G4, 2), F4, F4, E4, E4, D4, D4, (C4, 2)]
    notes, t = [], 0.0
    for k, x in enumerate(seq):
        p, d = x if isinstance(x, tuple) else (x, 1)
        notes.append(Note(t, t + d, p, 90, WORDS[k]))
        t += d
    tm = TempoMap([TempoEvent(0.0, 96.0)], [TimeSignatureEvent(0, 4, 4)])
    return A.Song(notes, tm, 0, "major", [], "Twinkle")


def three_four() -> A.Song:
    """A tune in 3/4: q q q | h q | q q q | h. (C E G | A G | F D B | C)"""
    seq = [(C4, 1), (E4, 1), (G4, 1), (A4, 2), (G4, 1), (F4, 1), (D4, 1), (59, 1), (C4, 3)]
    notes, t = [], 0.0
    for p, d in seq:
        notes.append(Note(t, t + d, p, 90, ""))
        t += d
    tm = TempoMap([TempoEvent(0.0, 120.0)], [TimeSignatureEvent(0, 3, 4)])
    return A.Song(notes, tm, 0, "major", [], "Waltz tune")


def arranged(style: str, song=None, feel: str = ""):
    spec = A.Spec.for_style(style)
    spec.restyle = True
    if feel:
        spec.feel = feel
    return EN.arrange(song or twinkle(), spec)


def sig(res):
    s = res.song.tempo_map.signatures[0]
    return s.numerator, s.denominator


def melody(res):
    v = next(v for v in res.arrangement.voices if v.plan.melody)
    return [(round(s, 3), round(e, 3), p, y) for s, e, p, _v, y in v.notes]


# --------------------------------------------------------------------------- the melody moves
def test_the_melody_keeps_its_notes_and_words_in_every_feel():
    src = twinkle()
    for key in FE.FEELS:
        res = arranged("pop", feel=key)
        mel = melody(res)
        assert [p for _s, _e, p, _y in mel] == [n.pitch for n in src.melody], key
        assert [y for *_x, y in mel] == WORDS, key
        assert all(e > s for s, e, _p, _y in mel), key
        assert all(a[1] <= b[0] + 1e-6 for a, b in zip(mel, mel[1:])), f"{key}: notes overlap"


def test_a_waltz_turns_each_pair_of_beats_into_long_short():
    res = arranged("folk")
    assert res.feel == "waltz" and sig(res) == (3, 4)
    mel = melody(res)
    assert mel[:4] == [(0.0, 2.0, C4, "twin"), (2.0, 3.0, C4, "kle"), (3.0, 5.0, G4, "twin"), (5.0, 6.0, G4, "kle")]
    assert mel[6][:3] == (9.0, 12.0, G4)                   # the half note fills a bar
    tm = res.song.tempo_map
    assert tm.bpm_at(0) == pytest.approx(144.0)             # each old pair of beats lasts as long as it did


def test_a_carol_lilts_in_six_eight():
    res = arranged("carol")
    assert res.feel == "lilt" and sig(res) == (6, 8)
    mel = melody(res)
    assert [(s, e) for s, e, *_x in mel[:4]] == [(0.0, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 3.0)]   # q e q e
    # the chords change on the dotted beats: every backing onset is on an eighth of the 6/8 bar
    for v in res.arrangement.voices:
        assert all(abs(s * 2 - round(s * 2)) < 1e-6 for s, *_x in v.notes), v.plan.name


def test_swing_dots_the_repeated_notes_and_swings_every_voice_together():
    res = arranged("jazz")
    assert res.feel == "swing"
    mel = melody(res)
    assert mel[0][:2] == (0.0, 1.64) and mel[1][:2] == (1.64, 2.0)        # "twin-kle", long-short
    fracs = set()
    for v in res.arrangement.voices:
        fracs |= {round(s - np.floor(s + 1e-9), 2) for s, *_x in v.notes}
    assert fracs <= {0.0, 0.64}, "off-beats fall late in every voice, the same amount"
    backing = [v for v in res.arrangement.voices if not v.plan.melody and not v.plan.bass]
    assert any(any(abs((s % 1) - 0.64) < 1e-6 for s, *_x in v.notes) for v in backing), "the comping swings"


def test_a_shuffle_is_triplets():
    res = arranged("doowop")
    assert res.feel == "shuffle"
    for v in res.arrangement.voices:
        for s, *_x in v.notes:
            f = s - np.floor(s + 1e-9)
            assert min(abs(f - x) for x in (0.0, 2 / 3, 1.0)) < 0.01, (v.plan.name, s)


def test_pop_pushes_beat_three_and_holds_it_over():
    res = arranged("pop")
    assert res.feel == "pop"
    mel = melody(res)
    pushed = [(s, e) for s, e, *_x in mel if abs((s % 2) - 1.53) < 0.01]
    assert len(pushed) >= 4
    assert all(e - s > 0.5 for s, e in pushed), "a push is held over the beat, not clipped"
    assert mel[-1][0] == pytest.approx(14.0), "never the last note"


def test_a_three_four_tune_goes_to_four_four_as_three_three_two():
    res = arranged("pop", song=three_four(), feel="Straight")      # straight: no meter change asked
    assert sig(res) == (3, 4)
    res = arranged("collegiate", song=three_four(), feel="Pop (pushed)")
    assert sig(res) == (4, 4)
    starts = [s for s, *_x in melody(res)][:3]
    assert starts[0] == 0.0 and starts[1] == pytest.approx(1.5, abs=0.04) and starts[2] == pytest.approx(3.0, abs=0.04)


def test_without_restyle_nothing_moves():
    spec = A.Spec.for_style("jazz")
    res = EN.arrange(twinkle(), spec)
    assert res.feel == "" and sig(res) == (4, 4)
    assert [(s, e) for s, e, *_x in melody(res)] == [(n.start_beat, n.end_beat) for n in twinkle().melody]


# --------------------------------------------------------------------------- still good music
@pytest.mark.parametrize("style", list(A.STYLE_BY_KEY))
def test_every_style_restyled_still_passes_the_musicality_gates(style):
    res = arranged(style)
    tm = res.song.tempo_map
    s0 = tm.signatures[0]
    voices = [("Melody" if v.plan.melody else v.plan.name, [(s, e, p) for s, e, p, *_x in v.notes])
              for v in sorted(res.arrangement.voices, key=lambda v: -np.mean([n[2] for n in v.notes]))]
    m = M.harmony_metrics(voices, "Melody", 0, "major", int(round(s0.numerator * 4 / s0.denominator)), 0.0)
    assert m["bass_above_share"] <= 0.03
    assert m["crossings_per_bar"] <= 0.5
    assert m["final_bass_tonic"]
    assert m["melody_semitone_clash"] <= 0.12
    assert m["b9_over_bass"] <= 0.03


# --------------------------------------------------------------------------- in the wizard
def test_the_wizard_rewrites_the_song_and_one_undo_puts_it_back(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.ui.arrange_wizard import ArrangeWizard
    from tests.test_clip_edit import add_audio, make

    app = QApplication.instance() or QApplication([])
    studio = make(tmp_path)
    sr = studio.project.settings.sample_rate
    t = np.arange(int(sr * 4.0)) / sr
    _take, clip = add_audio(studio, (0.2 * np.sin(2 * np.pi * 262 * t)).astype(np.float32), track_index=0)
    canned = {"tempo_bpm": 120.0, "first_beat_s": 0.0, "key_root": 0, "key_mode": "major", "sung_seconds": 4.0,
              "raw_notes": 4, "notes": [[0.0, 0.5, 60, 0.8, 60.1], [0.5, 1.0, 60, 0.8, 60.0],
                                        [1.0, 1.5, 67, 0.8, 67.0], [1.5, 2.0, 67, 0.8, 67.0],
                                        [2.0, 3.0, 69, 0.8, 69.0], [3.0, 4.0, 60, 0.8, 60.0]]}
    monkeypatch.setattr(A, "transcribe", lambda *a, **k: canned)
    monkeypatch.setattr(A, "heard_melody", lambda *a, **k: canned)     # the Pitch editor's notes, as corrected
    w = ArrangeWizard(studio, clip_id=clip.id)

    def run(step):
        step()
        for _ in range(3000):
            app.processEvents()
            if not w._running:
                break
            import time
            time.sleep(0.01)
        app.processEvents()

    run(w._next)
    run(w._next)
    w.style_list.setCurrentRow([s.key for s in A.STYLES].index("folk"))
    assert w.feel.currentText() == "Waltz (3/4)" and not w.restyle_box.isChecked()   # kept as sung by default
    w.restyle_box.setChecked(True)                                 # Restyle my melody too
    melody_track = studio.project.track_by_id(w.melody_track_id)
    tracks = len(studio.project.tracks)
    undo_before = len(studio.session._undo)
    run(w._next)
    w._finish_drop()
    tm = studio.project.score.tempo_map
    assert (tm.signatures[0].numerator, tm.signatures[0].denominator) == (3, 4)
    names = [studio.project.track_by_id(t).name for t in w.made]
    assert any(n.endswith("(Waltz (3/4))") for n in names), names
    lead = next(t for t in w.made if studio.project.track_by_id(t).name.endswith("(Waltz (3/4))"))
    lead_notes = studio.project.score.part_by_id(studio.project.track_by_id(lead).part_id).notes
    assert [n.pitch for n in lead_notes][:3] == [60, 60, 67] and lead_notes[0].end_beat > lead_notes[1].end_beat - \
        lead_notes[1].start_beat, "long-short"
    assert melody_track.mute, "your own take is muted while the rewritten lead stands in"
    assert len(studio.project.tracks) == tracks + len(w.made)
    assert len(studio.session._undo) == undo_before + 1
    # straight again: the song's own meter and the take come back
    w.restyle_box.setChecked(False)
    w.spec = w._spec()
    w._solve()
    w._finish_drop()
    tm = studio.project.score.tempo_map
    assert (tm.signatures[0].numerator, tm.signatures[0].denominator) == (4, 4)
    assert not melody_track.mute
    assert not any("(Waltz" in studio.project.track_by_id(t).name for t in w.made)
    w.close()
