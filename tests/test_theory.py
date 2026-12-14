"""The arranging engine (acapella/compose/theory): the grid, chords, voicing, rhythm, the measured bands, the
leave-one-out set, the time budget, the command box and the director (Claude only through the fake).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import theory_cases as TC  # noqa: E402
from acapella.compose import arranger as A  # noqa: E402
from acapella.compose.theory import chords as C  # noqa: E402
from acapella.compose.theory import commands as CMD  # noqa: E402
from acapella.compose.theory import director as DIR  # noqa: E402
from acapella.compose.theory import engine as EN  # noqa: E402
from acapella.compose.theory import evaluate as E  # noqa: E402
from acapella.compose.theory import grid as G  # noqa: E402
from acapella.compose.theory.styles import THEORY  # noqa: E402
from acapella.core.model import Note  # noqa: E402

AMAZING = Path(__file__).with_name("data") / "amazing_grace_melody.json"


class Clock:
    """The engine's own time: the smaller of wall-clock and this process's CPU time since it was made. The full
    suite runs on every core at once, which stretches wall-clock several times over (a pop arrangement that
    takes 0.26 s took 3.4 s there); CPU time is what the engine itself costs, so the budgets hold to that."""

    def __init__(self) -> None:
        self.wall, self.cpu = time.perf_counter(), time.process_time()

    def __call__(self) -> float:
        return min(time.perf_counter() - self.wall, time.process_time() - self.cpu)


def spec(style: str, voices: int = 4, top: int = 0) -> A.Spec:
    s = A.Spec.for_style(style)
    s.voices, s.complexity = voices, "medium"
    if style != "barbershop":
        s.melody_from_top = top
    return s


def measure(case, style, voices=4, top=0):
    res = EN.arrange(case.song, spec(style, voices, top))
    arr = res.arrangement
    parts = [(v.plan.name, [(n[0], n[1], n[2]) for n in v.notes]) for v in arr.voices if v.notes]
    mel = next(v.plan.name for v in arr.voices if v.plan.melody)
    bass = next((v.plan.name for v in arr.voices if v.plan.bass), None)
    return res, E.analyse(parts, mel, case.num), mel, bass


# ---------------------------------------------------------------------------- the grid
def _sung_waltz(seed=0):
    """A melody in 3/4 sung with rubato: long notes on beat 1, the tempo drifting +-12 %."""
    rng = np.random.default_rng(seed)
    beats, t = [], 0.5
    for k in range(40):
        beats.append(t)
        t += 0.6 * (1 + 0.12 * math.sin(k / 5.0)) * (1 + rng.normal(0, 0.02))
    on, en, pi = [], [], []
    pattern = [(0, 2, 67), (2, 1, 64), (3, 2, 65), (5, 1, 62), (6, 2, 64), (8, 1, 60), (9, 3, 62)] * 3
    pos = 0
    for start, length, pitch in pattern:
        b = pos + start % 12
        if b + length >= len(beats) - 1:
            break
        on.append(beats[int(b)] + rng.normal(0, 0.02))
        en.append(beats[int(b + length)] - 0.05)
        pi.append(pitch)
        if start == 9:
            pos += 12
    return np.array(on), np.array(en), np.array(pi)


def test_the_grid_follows_a_drifting_singer_and_hears_three_beats():
    on, en, pi = _sung_waltz()
    t0 = Clock()
    grid, notes = G.fit(on, en, pi, guess_bpm=95)
    assert t0() < 0.5
    assert grid.beats_per_bar == 3
    assert G.on_grid_share(notes) >= 0.9                   # 1 in 45 on the beat before (the audit)
    starts = [n.start for n in notes]
    assert all(b > a for a, b in zip(starts, starts[1:]))
    assert len(grid.tempos()) > 2                           # the tempo map bends with the singing


def test_the_meter_can_be_set_and_bar_one_moves_with_it():
    on, en, pi = _sung_waltz(1)
    g4, _ = G.fit(on, en, pi, guess_bpm=95, meter=4)
    assert g4.beats_per_bar == 4
    root, mode, _ = G.detect_key([67, 64, 65, 62, 64, 60, 62, 60], [1] * 8, last_pitch=60)
    assert (root, mode) == (0, "major")


def test_amazing_grace_on_the_grid_and_placed_in_a_song():
    r = json.loads(AMAZING.read_text(encoding="utf-8"))
    grid, notes = G.fit_result(r, meter=3)
    assert G.on_grid_share(notes) >= 0.6                    # was 1 of 45 (2 %) in the real run
    place = A.place_on_grid(grid, notes, 1, "major")
    tm = place.tempo_map
    assert place.beats_per_bar == 3 and place.clip_start >= 0
    # bar 1 is beat 0 and nothing is before it; the downbeat lands on a bar line
    assert tm.signatures[0].numerator == 3 and tm.bar_origin_beat == 0.0
    assert tm.beat_to_bar(place.bar_one)[1] == 0.0 and min(n.start_beat for n in place.notes) >= 0
    # the take and the notes agree: a note's song time is where its onset is in the take
    first = notes[0]
    song_t = tm.beat_to_time(place.notes[0].start_beat)
    take_t = song_t - tm.beat_to_time(place.clip_start)
    assert abs(take_t - grid.time_of(first.start)) < 0.03


# ---------------------------------------------------------------------------- chords
def test_a_simple_tune_gets_tonic_at_the_ends_and_a_dominant_before_the_last():
    from acapella.core.timebase import TempoMap

    tune = [(0, 1, 64), (1, 2, 62), (2, 3, 60), (3, 4, 62), (4, 5, 64), (5, 6, 64), (6, 8, 64),
            (8, 9, 62), (9, 10, 62), (10, 12, 62), (12, 13, 64), (13, 14, 67), (14, 16, 67),
            (16, 17, 64), (17, 18, 62), (18, 19, 60), (19, 20, 62), (20, 21, 64), (21, 22, 64), (22, 23, 64),
            (23, 24, 64), (24, 25, 62), (25, 26, 62), (26, 27, 64), (27, 28, 62), (28, 32, 60)]
    progs = C.solve(tune, TempoMap(), 0, 32, 0, "major", THEORY["choral"], k=6)
    best = progs[0]
    assert C.parse(best.chords[-1].label)[0] == 0                       # ends on I
    assert C.parse(best.at(0).label)[0] == 0
    before = best.at(27.0)
    assert C.parse(before.label)[0] in (7, 11, 2, 5)                    # a dominant/pre-dominant before it
    assert len({tuple(p.slots) for p in progs}) == len(progs)            # k distinct progressions


# ---------------------------------------------------------------------------- the leave-one-out gates
LOO = TC.leave_one_out()


@pytest.mark.parametrize("case", LOO, ids=[c.name[:20] for c in LOO])
def test_leave_one_out_rearrangements_stay_inside_the_style_bands(case):
    t0 = Clock()
    res, m, mel, bass = measure(case, case.style)
    elapsed = t0()
    assert elapsed < 1.0, f"{case.name}: {elapsed:.2f} s"                # the 1-second gate
    band = E.check_band(m, case.style, mel, bass, case.num)
    band = [b for b in band if not b.startswith("changes/bar")]          # harmonic rhythm: next test
    assert band == [], band
    for v in res.arrangement.voices:                                       # 100 % in range
        assert all(v.plan.lo - 1 <= n[2] <= v.plan.hi + 1 for n in v.notes), v.plan.name
    if case.style in ("choral", "carol"):
        assert m["parallels_per_bar"] == 0.0


@pytest.mark.parametrize("case", [c for c in LOO if not c.name.startswith("13_")], ids=lambda c: c.name[:20])
def test_leave_one_out_harmonic_rhythm_and_chords_match_the_original(case):
    """Chord changes per bar within +-40 % of the original's; Bach's own chords recognised on a share of the
    beats (melody-only harmonisation agrees with Bach on ~40-60 % of beats -- the label noise of passing notes
    caps it). Case 13 (a synthetic hymn whose chords change 1.9 times a bar) is measured in the report only."""
    res, m, mel, bass = measure(case, case.style)
    ref = E.analyse([(f"v{i}", p) for i, p in enumerate(case.original)], "v0", case.num)
    assert abs(m["chord_changes_per_bar"] / ref["chord_changes_per_bar"] - 1) <= 0.4
    top = min(n[0] for n in case.original[0])
    end = max(n[1] for n in case.original[0])
    truth = E.label_chords(case.original, case.song.key_root, top, end)
    parts = [[(n[0], n[1], n[2]) for n in v.notes] for v in res.arrangement.voices if v.notes]
    agree = E.chord_agreement(E.label_chords(parts, case.song.key_root, top, end), truth)
    floor = {"choral": 0.3, "carol": 0.2, "pop": 0.1}[case.style]
    assert agree["triad"] >= floor, agree


def test_bach_chords_on_chorales_the_engine_never_learned_from():
    """The 64 held-out chorales (tools/learn_chord_tables.py): the soprano alone, through the engine's real
    chord search in the choral style, against Bach's chord on every beat. 59.9 % triad agreement and 78.9 % by
    function when written (46.8 % / 71.5 % before the melody network); the floors leave a little room."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import chord_eval as CE
    from acapella.compose.theory import melody_model as MM

    data = CE.cases()
    names = {d["name"] for d in data}
    assert len(data) == 64 and {"bwv66.6", "bwv269", "bwv347"} <= names
    assert names == set(MM.held_out())                     # the network never saw them
    r = CE.evaluate(data)
    assert r["triad"] >= 0.58 and r["function"] >= 0.76, r
    assert abs(r["changes_per_bar_vs_bach"]) < 0.6, r
    assert r["ms_mean"] < 100, r


def test_the_melody_network_reads_a_cadence():
    """A plain tune ending 3-2-1 over a held note: the network's best class on the last beat is I, and V just
    before it -- learned, not hand-set (the cadence bonuses are off here)."""
    from acapella.compose.theory import melody_model as MM

    mel = [(0, 1, 64), (1, 2, 67), (2, 3, 65), (3, 4, 64), (4, 5, 62), (5, 6, 64), (6, 7, 62), (7, 8, 62),
           (8, 9, 64), (9, 10, 64), (10, 11, 62), (11, 12, 62), (12, 16, 60)]
    lp = MM.class_logprobs(mel, 0, "major", 4, [b % 4 for b in range(16)], 16)
    assert lp is not None and lp.shape == (16, 48)
    assert int(lp[12].argmax()) == MM.class_of("0:")
    assert int(lp[11].argmax()) == MM.class_of("7:")


# ---------------------------------------------------------------------------- Amazing Grace in every style
@pytest.fixture(scope="module")
def amazing():
    case, _grid = TC.sung_case(AMAZING, 3, "Amazing Grace")
    return case


@pytest.mark.parametrize("style", [s.key for s in A.STYLES])
def test_amazing_grace_in_every_style(amazing, style):
    import statistics

    voices = 5 if style in ("pop", "collegiate", "gospel", "contemporary", "closeharmony") else 4
    sp = spec(style, voices)
    sp.melody_from_top = A.default_melody_voice(sp, statistics.median(n.pitch for n in amazing.song.melody))
    t0 = Clock()
    res = EN.arrange(amazing.song, sp)
    assert t0() < 1.0
    arr = res.arrangement
    parts = [(v.plan.name, [(n[0], n[1], n[2]) for n in v.notes]) for v in arr.voices if v.notes]
    mel = next(v.plan.name for v in arr.voices if v.plan.melody)
    m = E.analyse(parts, mel, 3)
    assert m["chord_tone_share"] >= 0.9
    harm = [v for n, v in m["voices"].items() if n != mel]
    assert min(v["pcs"] for v in harm) >= 1
    if A.STYLE_BY_KEY[style].rhythmic:                       # the audit: four voices pulsing one rhythm 8 bars
        assert max(v["longest_rhythm_loop"] for v in harm) <= 4
    if THEORY[style].voicing == "satb":
        assert m["parallels_per_bar"] == 0.0
    # every voice keeps its side of the melody (above stays above, below stays below) where both sound
    order = [v for v in arr.voices]
    m_i = next(i for i, v in enumerate(order) if v.plan.melody)
    for i, v in enumerate(order):
        if v.plan.melody or v.plan.bass:
            continue
        for s, e, p, *_ in v.notes:
            under = [n.pitch for n in amazing.song.melody if n.start_beat <= s < n.end_beat]
            if under:
                assert (p > under[0]) == (i < m_i), (style, v.plan.name, s)


def test_before_and_after_on_the_audit_metrics(amazing):
    """The real Claude run (audit): 2.4 chord changes a bar, 2-4 pitches per pad voice, all four pads one
    rhythm for 8 bars. The engine on the same melody, pop at Medium:"""
    import statistics

    sp = spec("pop", 5)
    sp.melody_from_top = A.default_melody_voice(sp, statistics.median(n.pitch for n in amazing.song.melody))
    res = EN.arrange(amazing.song, sp)
    parts = [(v.plan.name, [(n[0], n[1], n[2]) for n in v.notes]) for v in res.arrangement.voices if v.notes]
    m = E.analyse(parts, "Melody", 3)
    harm = [v for n, v in m["voices"].items() if n != "Melody"]
    assert m["chord_changes_per_bar"] > 2.42 * 1.3
    assert min(v["pcs"] for v in harm) >= 4
    assert max(v["longest_rhythm_loop"] for v in harm) <= 4


# ---------------------------------------------------------------------------- versions, locks, streaming
def test_another_version_differs_and_locked_voices_stay(amazing):
    sp = spec("collegiate", 5, 2)
    first = EN.arrange(amazing.song, sp)
    second = EN.arrange(amazing.song, sp, version=1)
    a = [n for v in first.arrangement.voices if not v.plan.melody for n in v.notes]
    b = [n for v in second.arrangement.voices if not v.plan.melody for n in v.notes]
    assert a != b
    keep = {first.arrangement.voices[0].plan.name: list(first.arrangement.voices[0].notes)}
    third = EN.arrange(amazing.song, sp, version=2, locked=keep)
    assert third.arrangement.voices[0].notes == first.arrangement.voices[0].notes


def test_the_stream_hands_over_every_note_bar_by_bar(amazing):
    sp = spec("pop", 5, 2)
    items = list(EN.stream(amazing.song, sp))
    assert items[0][0] == "chords"
    res = items[0][1]
    streamed = {}
    for kind, (a, b, voices) in items[1:]:
        assert kind == "bar" and b > a
        for name, notes in voices.items():
            assert all(a - 1e-6 <= n[0] < b - 1e-6 for n in notes)
            streamed.setdefault(name, []).extend(notes)
    for v in res.arrangement.voices:
        if not v.plan.melody:
            assert sorted(streamed.get(v.plan.name, [])) == sorted(v.notes)


# ---------------------------------------------------------------------------- the command box
def test_commands_become_structured_edits():
    voices, sections = ["Soprano", "Alto", "Tenor", "Bass"], ["Verse", "Chorus"]
    k, said = CMD.apply("make the altos simpler in the chorus", EN.Knobs(), voices, sections)
    assert k.simpler == {"Alto": {"Chorus"}} and "Alto" in said
    k, said = CMD.apply("busier bass", k, voices, sections)
    assert k.busier == {"Bass": {"*"}}
    k, said = CMD.apply("more energy at the end", k, voices, sections)
    assert k.energy["Chorus"] > 0.5
    k, said = CMD.apply("different chords in the verse", k, voices, sections, {"Verse": 0})
    assert k.progression["Verse"] == 1
    k, said = CMD.apply("tenor an octave higher", k, voices, sections)
    assert k.register == {"Tenor": 12}
    k, said = CMD.apply("fewer chords", k, voices, sections)
    assert k.harmonic_rhythm < 1.0
    assert CMD.apply("what a lovely day", EN.Knobs(), voices, sections) is None


def test_a_command_resolves_in_milliseconds_and_changes_what_it_said(amazing):
    sp = spec("pop", 5, 2)
    base = EN.arrange(amazing.song, sp)
    voices = [v.plan.name for v in base.arrangement.voices if not v.plan.melody]
    k, _ = CMD.apply("make the bass simpler", EN.Knobs(), voices, [n for n, *_ in EN._sections(amazing.song)])
    t0 = Clock()
    again = EN.arrange(amazing.song, sp, k)
    assert t0() < 0.5
    bass0 = next(v for v in base.arrangement.voices if v.plan.bass).notes
    bass1 = next(v for v in again.arrangement.voices if v.plan.bass).notes
    assert len(bass1) < len(bass0)
    k, _ = CMD.apply("make the bass busier", EN.Knobs(), voices, [n for n, *_ in EN._sections(amazing.song)])
    busy = EN.arrange(amazing.song, sp, k)
    bass2 = next(v for v in busy.arrangement.voices if v.plan.bass).notes
    assert len(bass2) > len(bass0)
    assert not [p for p in busy.arrangement.problems if "static" in p]      # busier, and still not a loop


# ---------------------------------------------------------------------------- the director (fake Claude)
@pytest.fixture()
def fake_cc(monkeypatch, tmp_path):
    from acapella.core import claude_code as CC

    cmd = [sys.executable, str(Path(__file__).with_name("fake_claude_code.py"))]
    monkeypatch.setattr(CC, "find", lambda refresh=False: {"cmd": cmd, "version": "9.9.9", "status": {}})
    record = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CC_RECORD", str(record))
    return lambda answer: monkeypatch.setenv("FAKE_CC_ANSWER", json.dumps(answer)), record


class Prefs:
    claude_backend = "subscription"
    claude_model = ""


def test_the_director_chooses_among_the_engines_options(fake_cc, amazing):
    set_answer, record = fake_cc
    sp = spec("pop", 5, 2)
    base = EN.arrange(amazing.song, sp)
    sections = list(base.alternatives)
    voices = [v.plan.name for v in base.arrangement.voices]
    set_answer({"sections": [{"name": sections[-1], "progression": 1, "energy": 0.9},
                             {"name": "Nonsense", "progression": 3}],
                "harmonic_rhythm": 9, "texture": "pads", "simpler": [{"voice": voices[0], "section": "*"}],
                "why": "Lift the second half with a new progression."})
    knobs, why = DIR.direct(amazing.song, sp, base, Prefs(), voices)
    assert why.startswith("Lift")
    assert knobs.progression == {sections[-1]: min(1, len(base.alternatives[sections[-1]]) - 1)}
    assert knobs.harmonic_rhythm == 1.5 and knobs.texture == "pads" and voices[0] in knobs.simpler
    calls = [json.loads(x) for x in record.read_text(encoding="utf-8").splitlines()]
    args = calls[0]["args"]
    assert "--include-partial-messages" in args                           # streamed
    prompt = calls[-1]["prompt"]
    assert "Do not write notes" in prompt and "option 0 is the engine's choice" in prompt
    assert len(prompt) < 6000
    again = EN.arrange(amazing.song, sp, knobs)                           # the take, solved again
    assert again.chosen[sections[-1]] == knobs.progression[sections[-1]]


def test_the_directors_bad_answer_is_an_error_not_a_crash(fake_cc, amazing):
    set_answer, _ = fake_cc
    sp = spec("pop", 5, 2)
    base = EN.arrange(amazing.song, sp)
    set_answer("I would rather write the notes myself.")
    with pytest.raises(A.ArrangeError):
        DIR.direct(amazing.song, sp, base, Prefs(), ["Melody"])


# ---------------------------------------------------------------------------- meter from a score, v2
def test_meter_is_read_from_written_melodies():
    import glob

    right = total = 0
    for f in sorted(glob.glob(str(TC.CORPUS / "*" / "truth.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if len(d["time_signatures"]) != 1:
            continue
        notes = sorted(n for n in d["parts"][0]["notes"] if n[2])
        meter, _off, _margin, _sc = G.detect_meter([n[0] for n in notes], [n[1] for n in notes], [n[2] for n in notes])
        right += meter == d["time_signatures"][0][1]
        total += 1
    assert total >= 12 and right / total >= 0.8, (right, total)


def test_a_waltz_written_out_reads_in_three_and_a_jig_in_six_eight():
    waltz = [(b * 3.0, 2.0, 67) for b in range(8)] + [(b * 3.0 + 2.0, 1.0, 64) for b in range(8)]
    waltz.sort()
    assert G.detect_meter([n[0] for n in waltz], [n[1] for n in waltz])[0] == "3/4"
    jig = []
    for b in range(8):                                     # dotted-quarter beats: long-short, long-short
        for s, d in ((0, 1.0), (1.0, 0.5), (1.5, 1.0), (2.5, 0.5)):
            jig.append((b * 3.0 + s, d, 62 + (b % 3)))
    assert G.detect_meter([n[0] for n in jig], [n[1] for n in jig])[0] == "6/8"


# ---------------------------------------------------------------------------- styles: folk drone only on request
def test_folk_bass_moves_unless_a_drone_is_asked_for(amazing):
    sp = spec("folk", 3, 1)
    moving = EN.arrange(amazing.song, sp)
    bass = next(v for v in moving.arrangement.voices if v.plan.bass)
    assert len({n[2] for n in bass.notes}) >= 3
    k, said = CMD.apply("give it a drone", EN.Knobs(), [bass.plan.name], [])
    assert k.drone and "drone" in said
    droned = EN.arrange(amazing.song, sp, k)
    dbass = next(v for v in droned.arrangement.voices if v.plan.bass)
    assert len({n[2] % 12 for n in dbass.notes}) <= 2


# ---------------------------------------------------------------------------- Harmonize in the Notes tab
def test_harmonize_any_selection_in_any_song(tmp_path):
    from tests.test_clip_edit import make
    from acapella.ui.harmonize import harmonize

    studio = make(tmp_path)
    project = studio.project
    soprano = next(p for p in project.score.parts if p.name == "Soprano")
    chosen = {n.id for n in sorted(soprano.notes, key=lambda n: n.start_beat)[:6]}
    before = len(project.tracks)
    undo = len(studio.session._undo)
    t0 = Clock()
    made, res = harmonize(studio, soprano.id, chosen, "choral", 4)
    assert t0() < 1.0
    names = [t.name for t in studio.project.tracks]
    assert len(made) == 3 and len(studio.project.tracks) == before + 3
    assert all(studio.project.track_by_id(t).name.endswith("(harmony)") for t in made)
    assert len(names) == len({n.lower() for n in names})
    assert len(studio.session._undo) == undo + 1
    last = max(n.end_beat for n in soprano.notes if n.id in chosen)
    for t in made:
        notes = studio.project.score.part_by_id(studio.project.track_by_id(t).part_id).notes
        assert notes and max(n.end_beat for n in notes) <= last + 4      # only around the selection


def test_taps_on_the_downbeats_set_the_meter_and_bar_one():
    beats = np.arange(0.0, 30.0, 0.6)
    grid = G.Grid(beats=beats)
    assert G.meter_from_taps([beats[1], beats[4], beats[7], beats[10]], grid) == (3, 1)
    assert G.meter_from_taps([beats[2], beats[6], beats[10]], grid) == (4, 2)
    grid.subdivision = 3
    assert G.meter_from_taps([beats[0], beats[2], beats[4], beats[6]], grid) == (6, 0)
    with pytest.raises(ValueError):
        G.meter_from_taps([1.0], grid)


def test_six_eight_places_dotted_quarter_beats_in_three_quarter_bars():
    r = json.loads(AMAZING.read_text(encoding="utf-8"))
    grid, notes = G.fit_result(r, 6)
    assert G.meter_label(grid) == "6/8"
    place = A.place_on_grid(grid, notes, 1, "major")
    tm = place.tempo_map
    assert (tm.signatures[0].numerator, tm.signatures[0].denominator) == (6, 8) and tm.beats_per_bar(0) == 3.0
    t_song = tm.beat_to_time(place.notes[0].start_beat) - tm.beat_to_time(place.clip_start)
    assert abs(t_song - grid.time_of(notes[0].start)) < 0.03


def test_meter_of_real_sung_takes():
    """Real takes with known meters (tests/data/sung_takes.json): Ben's voice-session songs and the Dagstuhl
    ChoirSet (Locus iste, Tebe poem). Phrase-by-phrase bars: 19 of 21 right (18 with one bar phase for the
    whole take), Amazing Grace in three, every Dagstuhl take in four; a margin over 0.15 (the wizard's
    "fairly sure") is right 13 times of 14."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import meter_eval as ME

    t0 = Clock()
    r = ME.evaluate(synthetic=False)["real"]
    assert t0() < 20
    assert r["right"] >= 19 and r["melodies_right"] >= 7, r
    assert r["sure_right"] >= r["sure"] - 1, r
    by = {c["name"]: c for c in r["cases"]}
    assert by["ben 01-middle"]["meter"] == 3
    assert all(c["meter"] == 4 for n, c in by.items() if n.startswith("dcs"))


def test_sung_meter_lets_each_phrase_find_its_own_bar():
    """A waltz whose singer holds every phrase end an extra beat: one bar phase for the whole take breaks at
    the first hold; phrase by phrase it still reads in three."""
    notes, t = [], 0.0
    for _phrase in range(4):
        for dur in (2, 1, 2, 1, 2, 1):
            notes.append(G.QNote(t, t + dur, 60))
            t += dur
        notes.append(G.QNote(t, t + 4, 62))                 # held a beat longer than its bar
        t += 4 + 1                                          # then a breath
    meter, margin = G.sung_meter(notes)
    assert meter == 3 and margin > 0.15
