"""Arrange my melody: the voices, the checks, and putting the arrangement in a song.

Claude is replaced by tests/fake_claude_code.py (FAKE_CC_ANSWER), as for every one-shot Claude job in the
app: no test here reaches Claude.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.compose import arranger as A  # noqa: E402
from acapella.compose.cowriter import pitch_from_name  # noqa: E402
from acapella.core.model import Note, PartRole  # noqa: E402
from acapella.core.timebase import TempoMap  # noqa: E402


@pytest.fixture()
def fake_cc(monkeypatch, tmp_path):
    from acapella.core import claude_code as CC

    cmd = [sys.executable, str(Path(__file__).with_name("fake_claude_code.py"))]
    monkeypatch.setattr(CC, "find", lambda refresh=False: {"cmd": cmd, "version": "9.9.9", "status": {}})
    record = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CC_RECORD", str(record))
    return lambda answer: monkeypatch.setenv("FAKE_CC_ANSWER", json.dumps(answer)), record


def _song(sections=True) -> A.Song:
    """Two bars of C major in 4/4 at 120: C4 D4 E4 F4 | G4 (2 beats) E4 C4."""
    tm = TempoMap()
    pitches = [(0, 1, 60), (1, 2, 62), (2, 3, 64), (3, 4, 65), (4, 6, 67), (6, 7, 64), (7, 8, 60)]
    melody = [Note(a, b, p, 90, "") for a, b, p in pitches]
    secs = [("Verse", 0.0, 4.0), ("Chorus", 4.0, 8.0)] if sections else []
    return A.Song(melody, tm, 0, "major", secs, "Test")


def _plans(song, voices=4, top=0, style="choral"):
    spec = A.Spec.for_style(style)
    spec.voices, spec.melody_from_top = voices, top
    return spec, A.plan_voices(spec, 60, 67)


def _answer(voices):
    return {"why": "Hymn-like thirds and a root bass.", "voices": voices}


def _arranged(song, spec, plans, answer) -> A.Arrangement:
    """An answer in the old Claude JSON shape (bars and beats, note names) as a checked arrangement: the
    melody kept as sung, each other voice as written, then :func:`A.check` over it."""
    tm = song.tempo_map
    written = {v["name"]: v["notes"] for v in answer["voices"]}
    voices = []
    for p in plans:
        if p.melody:
            voices.append(A.Voice(p, [(n.start_beat, n.end_beat, n.pitch, n.velocity, n.lyric or "")
                                      for n in song.melody], locked=True))
            continue
        notes = []
        for n in written.get(p.name, []):
            start = tm.bar_to_beat(n["bar"] - 1) + n["beat"] - 1
            pitch = n["pitch"] if isinstance(n["pitch"], int) else pitch_from_name(n["pitch"])
            notes.append((start, start + n["length"], pitch, 90, n.get("syllable", "oo")))
        voices.append(A.Voice(p, sorted(notes)))
    return A.check(song, A.Arrangement(spec, voices, answer.get("why", "")))


def _thirds_below(song, name="Alto"):
    # a sixth/third below the melody, on the melody's rhythm
    under = {60: "E3", 62: "F3", 64: "G3", 65: "A3", 67: "B3"}
    out = []
    for n in song.melody:
        bar, beat = int(n.start_beat // 4) + 1, n.start_beat % 4 + 1
        out.append({"bar": bar, "beat": beat, "pitch": under[n.pitch], "length": n.end_beat - n.start_beat,
                    "syllable": "oo"})
    return {"name": name, "notes": out}


# ---------------------------------------------------------------------------- styles and voices
def test_twelve_styles_each_described_with_a_texture():
    assert len(A.STYLES) == 12
    for s in A.STYLES:
        assert s.blurb and s.texture.count("\n") >= 2 and s.how, s.key
    assert A.STYLE_BY_KEY["barbershop"].melody_from_top == 1


def test_voices_are_planned_around_the_melody_as_sung():
    spec, plans = _plans(_song(), voices=4, top=1, style="barbershop")
    assert [p.name for p in plans] == ["Tenor", "Lead", "Baritone", "Bass"]
    tenor, lead, bari, bass = plans
    assert lead.melody and (lead.lo, lead.hi) == (60, 67)
    assert tenor.hi > lead.hi and bass.hi <= lead.lo and bass.bass
    for p in plans:
        assert A.HUMAN[0] <= p.lo < p.hi <= A.HUMAN[1]


def test_a_low_melody_still_gets_a_singable_bass():
    spec = A.Spec(style="pop", voices=5, bass=True)
    plans = A.plan_voices(spec, 43, 57)              # a man's melody, G2-A3
    bass = plans[-1]
    assert bass.bass and bass.lo >= A.HUMAN[0] and bass.hi - bass.lo >= 12
    assert len({p.name for p in plans}) == len(plans)


# ---------------------------------------------------------------------------- the melody
def test_notes_are_snapped_to_the_key_by_what_was_sung():
    assert A.snap_pitch(60.6, 0, "major") == 60       # a sharp C in C major -> C
    assert A.snap_pitch(61.7, 0, "major") == 62       # nearer D
    assert A.snap_pitch(63.0, 0, "minor") == 63       # Eb is in C minor
    tm = TempoMap()                                   # 120 BPM: a beat is 0.5 s
    result = {"key_root": 0, "key_mode": "major",
              "notes": [[0.0, 0.5, 61, 0.8, 60.8], [0.5, 1.0, 64, 0.8, 64.1], [0.98, 1.6, 66, 0.5, 65.4]]}
    notes = A.melody_notes(result, tm, offset_beat=4.0)
    assert [n.pitch for n in notes] == [60, 64, 65]
    assert notes[0].start_beat == pytest.approx(4.0) and notes[1].start_beat == pytest.approx(5.0)
    assert all(a.end_beat <= b.start_beat + 1e-9 for a, b in zip(notes, notes[1:]))   # one line
    raw = A.melody_notes(result, tm, snap=False)
    assert [n.pitch for n in raw] == [61, 64, 66]


def test_take_alignment_moves_the_take_less_than_a_beat():
    tm = TempoMap()
    start = A.aligned_start(tm, 0.0, 0.3)            # first beat 0.3 s in, a beat is 0.5 s
    assert 0.0 <= start < 1.0
    assert tm.beat_to_time(start) + 0.3 == pytest.approx(tm.beat_to_time(1.0))


# ---------------------------------------------------------------------------- reading Claude's JSON
def test_json_is_read_from_a_fence_or_surrounding_text():
    body = json.dumps(_answer([]))
    for text in (body, f"Here you go:\n```json\n{body}\n```\nEnjoy!", f"Sure. {body} Done."):
        assert A._json_object(text)["why"].startswith("Hymn")
    with pytest.raises(A.ArrangeError):
        A._json_object("I can't do that.")


# ---------------------------------------------------------------------------- the checks
def _check(notes, name="Alto", style="choral"):
    song = _song()
    _spec, plans = _plans(song)
    plan = next(p for p in plans if p.name == name)
    return A.check_voice(song, A.STYLE_BY_KEY[style], plan, notes, song.start, song.end), plan


def test_overlapping_notes_become_one_line():
    r, _ = _check([(0, 2, 55, 90, "oo"), (1, 3, 57, 90, "oo"), (1.0, 2, 59, 90, "oo"), (3, 4, 57, 90, "oo")])
    starts = [n[0] for n in r.notes]
    assert starts == sorted(set(starts))
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(r.notes, r.notes[1:]))
    assert any("one line" in f for f in r.fixed)


def test_out_of_range_notes_move_an_octave_or_are_reported():
    r, plan = _check([(0, 1, 55 + 24, 90, "oo"), (1, 2, 20, 90, "oo"), (2, 3, plan_mid := 57, 90, "oo")])
    pitches = [n[2] for n in r.notes]
    assert all(plan.lo - 1 <= p <= plan.hi + 1 for p in pitches)
    assert any("octave into the range" in f for f in r.fixed)


def test_big_leaps_are_shrunk_by_an_octave_or_reported():
    song = _song()
    _spec, plans = _plans(song)
    alto = next(p for p in plans if p.name == "Alto")
    # a 10th up (fixed by an octave down if it stays in range), then a 6th that the choral style forbids
    r = A.check_voice(song, A.STYLE_BY_KEY["choral"], alto,
                      [(0, 1, alto.lo, 90, "oo"), (1, 2, alto.lo + 9, 90, "oo"), (2, 3, alto.lo, 90, "oo")],
                      0, 8)
    assert r.problems and "leap" in r.problems[0]
    bass = plans[-1]
    ok = A.check_voice(song, A.STYLE_BY_KEY["choral"], bass,
                       [(0, 1, bass.lo + 2, 90, "dm"), (1, 2, bass.lo + 14, 90, "dm")], 0, 8)
    assert not any("leap" in p for p in ok.problems)        # the bass may leap an octave


def test_dissonance_against_the_melody_is_measured_on_its_strong_beats():
    song = _song()
    good = [(n.start_beat, n.end_beat, n.pitch - 4 if n.pitch != 65 else 62, 90, "oo") for n in song.melody]
    r, _ = _check([(s, e, p, v, x) for s, e, p, v, x in good])
    assert r.dissonance <= 0.2 and not any("dissonant" in p for p in r.problems)
    bad = [(n.start_beat, n.end_beat, n.pitch - 1, 90, "oo") for n in song.melody]
    r, _ = _check(bad)
    assert r.dissonance > 0.8 and any("dissonant" in p for p in r.problems)


def test_notes_stop_at_section_boundaries_and_the_song_end():
    r, _ = _check([(2, 6, 57, 90, "oo"), (6, 12, 55, 90, "oo"), (9, 10, 55, 90, "oo")])
    assert r.notes[0][:2] == (2, 4.0)                        # cut at the Verse/Chorus line
    assert all(n[1] <= 8.0 for n in r.notes) and all(n[0] < 8.0 for n in r.notes)
    assert any("section boundary" in f for f in r.fixed) and any("outside" in f for f in r.fixed)


def test_equals_sings_the_melodys_syllable():
    song = _song()
    song.melody[0].lyric = "Hold"
    filled = A.fill_syllables(song, [(0, 1, 55, 90, "="), (1, 2, 55, 90, "=")])
    assert [n[4] for n in filled] == ["Hold", "oo"]


# ---------------------------------------------------------------------------- into the song
def test_the_arrangement_lands_on_new_tracks_as_one_undo_step(tmp_path):
    from tests.test_clip_edit import make

    studio = make(tmp_path)
    project = studio.project
    melody_track = project.tracks[0]
    tm = project.score.tempo_map
    notes = [Note(0, 1, 60), Note(1, 2, 62), Note(2, 4, 64), Note(4, 8, 60)]
    A.set_melody(studio, melody_track, notes, key=(0, "major"))
    part = project.score.part_by_id(melody_track.part_id)
    assert [n.pitch for n in part.notes] == [60, 62, 64, 60]
    song = A.song_from_project(project, part)
    spec = A.Spec.for_style("pop")
    spec.voices, spec.perc = 3, True
    plans = A.plan_voices(spec, 60, 64)
    names = [p.name for p in plans if not p.melody]
    arr = _arranged(song, spec, plans, _answer([
        {"name": n, "notes": [{"bar": 1, "beat": 1, "pitch": "G3", "length": 4, "syllable": "doo"},
                              {"bar": 2, "beat": 1, "pitch": "E3", "length": 4, "syllable": "="}]}
        for n in names]))
    tracks_before = len(project.tracks)
    made = A.apply_arrangement(studio, arr, song)
    assert len(project.tracks) == tracks_before + len(names) + 1          # + the vocal percussion track
    new = [project.track_by_id(t) for t in made]
    taken = {"soprano", "alto", "tenor", "bass"}                     # the SATB test song's own tracks
    assert [t.name for t in new[:-1]] == [f"{n} (arranged)" if n.lower() in taken else n for n in names]
    sung = project.score.part_by_id(new[0].part_id).notes
    assert [n.lyric for n in sung] == ["doo", "oo"] and sung[0].pitch in range(plans[1].lo, plans[1].hi + 1)
    assert project.pattern_clips and project.pattern_clips[-1].track_id == made[-1]
    assert studio.undo()
    assert len(studio.project.tracks) == tracks_before                     # one undo step
    audio = A.preview_audio(arr, tm)
    assert audio.dtype == np.float32 and 0.5 < np.max(np.abs(audio)) <= 0.61
    assert A.texture_summary(arr, song).startswith("Lead: 4 notes")


def test_new_tracks_never_repeat_a_name_and_existing_ones_are_matched(tmp_path):
    from tests.test_clip_edit import make

    studio = make(tmp_path)
    project = studio.project
    assert A.unique_track_name(project, "Tenor") == "Tenor (arranged)"
    assert A.unique_track_name(project, "Descant") == "Descant"
    studio.add_track("Tenor (arranged)", PartRole.TENOR)
    assert A.unique_track_name(project, "Tenor") == "Tenor (arranged 2)"
    spec = A.Spec.for_style("choral")
    plans = A.plan_voices(spec, 60, 67)
    arr = A.Arrangement(spec, [A.Voice(p, [(0, 1, (p.lo + p.hi) // 2, 90, "oo")]) for p in plans])
    soprano = next(t for t in project.tracks if t.name == "Soprano")
    m = A.existing_matches(project, arr, {soprano.id})
    assert project.track_by_id(m["Tenor"]).name == "Tenor"        # by name
    assert project.track_by_id(m["Bass"]).name == "Bass"
    assert soprano.id not in m.values()                            # the melody's track is never offered


def test_the_meter_is_confirmed_with_toggles_and_remembered(fake_cc, tmp_path, monkeypatch):
    """A take in a song with no tempo of its own: the grid follows the singing, the meter toggles are live, a
    choice re-places the melody in that meter and is remembered for the take."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui.arrange_wizard import ArrangeWizard
    from tests.test_clip_edit import add_audio

    app = QApplication.instance() or QApplication([])
    studio = Studio(Session.new("Free"))
    studio.add_track("Melody", PartRole.LEAD)
    sr = studio.project.settings.sample_rate
    studio.save_project(tmp_path / "Free")
    t = np.arange(int(sr * 20.0)) / sr
    _take, clip = add_audio(studio, (0.2 * np.sin(2 * np.pi * 262 * t)).astype(np.float32), track_index=0)
    canned = json.loads((Path(__file__).with_name("data") / "amazing_grace_melody.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(A, "transcribe", lambda *a, **k: canned)

    def open_wizard():
        import time

        w = ArrangeWizard(studio, clip_id=clip.id)
        w._next()
        end = time.time() + 60
        while time.time() < end:
            app.processEvents()
            if not w._running:
                break
            time.sleep(0.01)
        app.processEvents()
        return w

    w = open_wizard()
    assert w.pages.currentIndex() == 1 and w.meter_buttons[3].isEnabled()
    guess = w.meter_badge.text()
    assert guess.startswith("best guess")
    w._meter_picked(3)
    tm = studio.project.score.tempo_map
    assert tm.signatures[0].numerator == 3 and w.meter_buttons[3].isChecked()
    assert "remembered" in w.meter_badge.text()
    saved = json.loads((Path(studio.session.folder) / "arrange" / "meter-choices.json").read_text(encoding="utf-8"))
    assert saved[clip.id]["meter"] == 3
    w._taps = [w.grid.time_of(b) for b in (1, 5, 9, 13)]              # tapping along, four bars of four
    w._tap_done()
    assert studio.project.score.tempo_map.signatures[0].numerator == 4
    w.reject()
    w2 = open_wizard()               # the same take again: the song now has that tempo and meter, and keeps them
    assert not w2.find_tempo.isChecked() and w2.keep_tempo
    assert studio.project.score.tempo_map.signatures[0].numerator == 4
    assert w2.meter_buttons[4].isChecked() and "song's own 4/4" in w2.meter_badge.text()
    w2.reject()


def test_a_low_melody_sits_in_the_middle_by_default():
    pop = A.Spec.for_style("pop")
    assert A.default_melody_voice(pop, 50) >= 1                  # a man's G2-A3 melody: voices above too
    assert A.default_melody_voice(pop, 67) == 0                  # a high melody stays on top
    assert A.default_melody_voice(A.Spec.for_style("barbershop"), 50) == 1
    pop.melody_from_top = A.default_melody_voice(pop, 50)
    names = [p.name for p in A.plan_voices(pop, 44, 58)]
    assert names[0] == "High harmony" and "Melody" in names and names[-1] == "Bass"


# ---------------------------------------------------------------------------- the wizard, headless
def test_the_wizard_runs_every_step_with_one_undo_step_each(fake_cc, tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.core import ai_voice as AV
    from acapella.core.from_recording import EngineRun
    from acapella.ui.arrange_wizard import ArrangeWizard
    from tests.test_clip_edit import add_audio, make

    app = QApplication.instance() or QApplication([])
    set_answer, _ = fake_cc
    studio = make(tmp_path)
    sr = studio.project.settings.sample_rate
    t = np.arange(int(sr * 4.0)) / sr
    _take, clip = add_audio(studio, (0.2 * np.sin(2 * np.pi * 262 * t)).astype(np.float32), track_index=0)
    # the engine's answer for a C-D-E-C tune (seconds into the take); E is sung a little flat
    canned = {"tempo_bpm": 120.0, "first_beat_s": 0.0, "key_root": 0, "key_mode": "major", "sung_seconds": 4.0,
              "raw_notes": 6, "notes": [[0.0, 0.5, 60, 0.8, 60.1], [0.5, 1.0, 62, 0.8, 62.0],
                                        [1.0, 2.0, 63, 0.8, 63.6], [2.0, 4.0, 60, 0.8, 59.9]]}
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

    assert w.take_list.currentData() == clip.id
    undo_before = len(studio.session._undo)
    run(w._next)                                                   # transcribe: the melody goes into the song
    part = studio.project.score.part_by_id(studio.project.tracks[0].part_id)
    assert w.pages.currentIndex() == 1 and [n.pitch for n in part.notes] == [60, 62, 64, 60]
    assert len(studio.session._undo) == undo_before + 1
    assert w.notes_editor.canvas.part_id == part.id                # the app's own note editor shows it
    part.notes[1].pitch = 60                                       # a note fixed by hand in the editor
    run(w._next)
    # meter confirmation (a song with its own tempo keeps it: the toggles are off) -- see the free-take test
    assert not w.meter_buttons[3].isEnabled()
    assert [n.pitch for n in w.song.melody] == [60, 60, 64, 60]
    w.style_list.setCurrentRow([s.key for s in A.STYLES].index("barbershop"))
    assert not w.restyle_box.isChecked()                           # the melody is kept as sung unless asked
    tracks = len(studio.project.tracks)
    undo_before = len(studio.session._undo)
    run(w._next)                                                   # the engine arranges, no Claude call
    w._finish_drop()
    names = [p.name for p in w._plans(w.spec) if not p.melody]
    assert names == ["Tenor", "Baritone", "Bass"]
    assert w.arr is not None and w.next.isEnabled() and len(w.made) == 3
    assert len(studio.project.tracks) == tracks + 3
    assert len(studio.session._undo) == undo_before + 1             # one undo step for the new tracks
    assert all(studio.project.score.part_by_id(studio.project.track_by_id(t).part_id).notes for t in w.made)
    report = w.check_report.toPlainText()
    assert "style" in report and "/bar" not in report                # plain words on the page ...
    assert "band" in w.check_report.toolTip()                       # ... the engine's numbers in the tooltip
    # the SATB test song already has a Tenor and a Bass: new tracks never repeat a name ...
    names_now = [t.name for t in studio.project.tracks]
    assert len(names_now) == len(set(n.lower() for n in names_now))
    assert {"Tenor (arranged)", "Bass (arranged)", "Baritone"} <= set(names_now)
    # ... and the wizard offers to write into the existing ones instead
    assert w.replace_box.isVisibleTo(w) and "Tenor" in w.replace_box.text()
    tenor = next(t for t in studio.project.tracks if t.name == "Tenor")
    tenor_before = [(n.start_beat, n.pitch) for n in studio.project.score.part_by_id(tenor.part_id).notes]
    w.replace_box.setChecked(True)
    w._finish_drop()
    tracks_now = [t.name for t in studio.project.tracks]
    assert "Tenor (arranged)" not in tracks_now and "Bass (arranged)" not in tracks_now
    assert len(studio.project.tracks) == tracks + 1                 # only the Baritone is new
    tenor_now = [(n.start_beat, n.pitch) for n in studio.project.score.part_by_id(tenor.part_id).notes]
    assert tenor_now != tenor_before and set(w.replaced) == {"Tenor", "Bass"}
    assert len(w._arranged_track_ids()) == 3
    w.replace_box.setChecked(False)                                # back: the Tenor's own notes return
    w._finish_drop()
    assert [(n.start_beat, n.pitch) for n in studio.project.score.part_by_id(tenor.part_id).notes] == tenor_before
    assert len(studio.project.tracks) == tracks + 3
    w._another()                                                   # another version replaces them
    w._finish_drop()
    assert len(studio.project.tracks) == tracks + 3
    w.command.setText("make the bass simpler")
    w._command()
    w._finish_drop()
    assert "Bass" in w.knobs.simpler
    # listening: solo a track (not an edit), restored when the wizard closes
    tid = w.made[0]
    w.playback.set_solo(tid, True)
    assert studio.project.track_by_id(tid).solo
    # Claude's take arrives in the background as an alternative
    sections = list(w.engine_result.alternatives)
    set_answer({"sections": [{"name": sections[0], "progression": 1, "energy": 0.8}], "why": "More lift."})
    w._ask_claude()
    import time as _t
    for _ in range(1500):
        app.processEvents()
        if w.ask.isEnabled():
            break
        _t.sleep(0.01)
    app.processEvents()
    assert w.claude_result is not None and w.claude_why == "More lift."
    assert not w.use_claude.isHidden()
    w.use_claude.click()
    w._finish_drop()
    assert w.arr is w.claude_result.arrangement and len(studio.project.tracks) == tracks + 3
    run(w._next)                                                   # on to the voice
    assert w.pages.currentIndex() == 4 and w.fit_table.rowCount() == 3

    # singing: the engine is replaced by a run that "sang" each part as a quiet tone
    def fake_sing(studio_, job, on_progress=None, cancel=None):
        out = tmp_path / f"sung-{job['parts'][0]['name']}"
        out.mkdir(exist_ok=True)
        import soundfile as sf
        sf.write(str(out / "x.wav"), (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), sr)
        return EngineRun({"parts": [{"name": job["parts"][0]["name"], "file": "x.wav"}], "job": job}, out, [])

    monkeypatch.setattr(AV, "sing", fake_sing)
    monkeypatch.setattr(AV, "voice_problem", lambda: None)
    monkeypatch.setattr(AV, "voice_info", lambda name: {"median_pitch": 50})
    w.voice_name = "Test voice"
    w._go(5)
    undo_before = len(studio.session._undo)
    run(w._sing)
    assert sorted(w.placed) == sorted(studio.project.track_by_id(t).name for t in w._arranged_track_ids()
                                      if studio.project.track_by_id(t).part_id)
    assert len(studio.session._undo) == undo_before + 1             # one undo step for every sung take
    assert all(r.text() == "sung" for r in (w.sing_table.item(i, 3) for i in range(3)))
    last = w.made[0]
    w.playback.set_solo(last, True)
    w.reject()
    assert not studio.project.track_by_id(last).solo               # the wizard's listening choices put back


# ---------------------------------------------------------------------------- less static at Medium
def _eight_bars() -> A.Song:
    """Eight bars of a C major tune, two notes a bar, in C4-G4."""
    tune = [60, 64, 62, 65, 64, 67, 65, 62, 60, 64, 67, 65, 64, 62, 60, 60]
    melody = [Note(2.0 * i, 2.0 * i + 2.0, p, 90, "") for i, p in enumerate(tune)]
    return A.Song(melody, TempoMap(), 0, "major", [("Verse", 0.0, 16.0), ("Chorus", 16.0, 32.0)], "Test")


def _pop_plans(song, complexity="medium"):
    spec = A.Spec.for_style("pop")
    spec.voices, spec.melody_from_top, spec.complexity, spec.perc = 4, 1, complexity, False
    return spec, A.plan_voices(spec, 60, 67)


def _bars(notes_per_bar):
    """[(bar, beat, pitch, length)] -> JSON notes."""
    return [{"bar": b, "beat": beat, "pitch": p, "length": ln, "syllable": "dn"} for b, beat, p, ln in notes_per_bar]


def _static_answer(names):
    high, mid, bass = names
    loop = lambda pitch: _bars([(b, beat, pitch, ln) for b in range(1, 9) for beat, ln in ((1, 1.5), (2.5, 0.5),
                                                                                         (3, 1.5), (4.5, 0.5))])
    return _answer([{"name": high, "notes": loop(64)},           # E4: under the tune when it climbs
                    {"name": mid, "notes": loop(55)},
                    {"name": bass, "notes": _bars([(b, beat, 48 if b % 2 else 43, 1.5)
                                                   for b in range(1, 9) for beat in (1, 3)])}])


def _moving_answer(names, song):
    high, mid, bass = names
    third_above = {60: 64, 62: 65, 64: 67, 65: 69, 67: 71}
    rhythms = [((1, 1.5), (2.5, 1.5)), ((1, 2), (3, 1), (4, 1)), ((1, 0.5), (1.5, 1), (2.5, 1.5)), ((1, 4),)]
    hi_notes, mid_notes, bass_notes = [], [], []
    roots = [48, 45, 50, 43, 48, 41, 43, 48]
    for b in range(1, 9):
        for k, (beat, ln) in enumerate(rhythms[(b - 1) % 4]):
            t = (b - 1) * 4 + beat - 1
            m = next(n.pitch for n in song.melody if n.start_beat <= t < n.end_beat)
            hi_notes.append((b, beat, third_above[m], ln))
            mid_notes.append((b, beat, m - 5 if m - 5 >= 52 else m - 3, ln))
        r = roots[b - 1]
        bass_notes += [(b, 1, r, 1.5), (b, 2.5, r + 7, 0.5), (b, 3, r + (12 if b % 2 else 5), 1), (b, 4, r + 2, 1)] \
            if b % 3 else [(b, 1, r, 3), (b, 4, r - 1, 1)]
    return _answer([{"name": high, "notes": _bars(hi_notes)}, {"name": mid, "notes": _bars(mid_notes)},
                    {"name": bass, "notes": _bars(bass_notes)}])


def test_voices_above_the_melody_start_above_it():
    song = _eight_bars()
    spec, plans = _pop_plans(song)
    top = plans[0]
    assert top.above and top.lo > 60 and not plans[2].above


def test_a_static_arrangement_is_flagged_and_a_moving_one_passes():
    song = _eight_bars()
    spec, plans = _pop_plans(song)
    names = [p.name for p in plans if not p.melody]
    static = " ".join(_arranged(song, spec, plans, _static_answer(names)).problems)
    assert "below the melody" in static and "static -- the same one-bar rhythm 8 bars" in static
    assert "only 2 different pitch" in static
    arr = _arranged(song, spec, plans, _moving_answer(names, song))
    assert arr.problems == [], arr.problems
    high = arr.voices[0]
    above = sum(_mp(song, n[0]) is not None and n[2] > _mp(song, n[0]) for n in high.notes)
    assert above >= 0.9 * len(high.notes)
    rhythms = A.bar_rhythms(song.tempo_map, arr.voice(names[-1]).notes, song.start, song.end)
    assert A.longest_repeat(rhythms)[0] <= 4 and len({n[2] for n in arr.voice(names[-1]).notes}) >= 6


def _mp(song, beat):
    return next((n.pitch for n in song.melody if n.start_beat <= beat < n.end_beat), None)


def test_simple_may_loop_but_rich_wants_more_change():
    song = _eight_bars()
    names = None
    for complexity, static_ok in (("simple", True), ("medium", False), ("rich", False)):
        spec, plans = _pop_plans(song, complexity)
        names = [p.name for p in plans if not p.melody]
        arr = _arranged(song, spec, plans, _static_answer(names))
        statics = [p for p in arr.problems if "static" in p]
        assert (not statics) == static_ok, (complexity, statics)
    assert A.repeat_limit("rich") == 2 and A.longest_repeat([(1,), (1,), (1,), (), (1,)]) == (3, 0)
