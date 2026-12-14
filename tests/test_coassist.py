"""The co-writer core (acapella/compose/coassist.py): every intent gives good, different ideas from the theory
engine; words steer it; the destination says exactly what Accept does, and Accept is one undo step; the preview
is built fast. Claude appears only through the director, and only as a fake here."""
from __future__ import annotations

import json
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
from acapella.compose import coassist as CA  # noqa: E402
from acapella.core.model import Note, PartRole  # noqa: E402

AMAZING = Path(__file__).with_name("data") / "amazing_grace_melody.json"


def cpu_clock():
    wall, cpu = time.perf_counter(), time.process_time()
    return lambda: min(time.perf_counter() - wall, time.process_time() - cpu)


@pytest.fixture()
def song(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ACAPELLA_NO_AUDIO", "1")
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    case, _g = TC.sung_case(AMAZING, 3, "Amazing Grace")
    studio = Studio(Session.new("Co-writer test"))
    studio.project.score.tempo_map = case.song.tempo_map
    studio.project.score.key_root, studio.project.score.key_mode = case.song.key_root, case.song.key_mode
    lead = studio.add_track("Lead", PartRole.TENOR)
    bass = studio.add_track("Bass", PartRole.BASS)
    studio.session.begin("setup")
    studio.project.score.part_by_id(lead.part_id).notes = [Note(n.start_beat, n.end_beat, n.pitch)
                                                           for n in case.song.melody]
    studio.project.score.part_by_id(bass.part_id).notes = [Note(0, 3, 43), Note(3, 6, 48)]
    studio.session.commit("score")
    part = studio.project.score.part_by_id(lead.part_id)
    return studio, lead, bass, {n.id for n in part.notes[1:10]}


def _state(studio):
    return sorted((t.name, sorted((round(n.start_beat, 3), round(n.end_beat, 3), n.pitch)
                                  for n in studio.project.score.part_by_id(t.part_id).notes))
                  for t in studio.project.tracks if t.part_id)


@pytest.mark.parametrize("intent", [k for k, *_x in CA.INTENTS])
def test_every_intent_gives_different_good_ideas_fast(song, intent):
    studio, lead, _bass, sel = song
    clock = cpu_clock()
    req = CA.request_for(studio.project, lead.part_id, intent, sel, 0.0)
    ideas = CA.suggest(studio.project, req)
    assert clock() < 1.0
    assert 2 <= len(ideas) <= 3
    assert len({s.label for s in ideas}) == len(ideas)                 # the cards say how they differ
    assert [s.score for s in ideas] == sorted((s.score for s in ideas), reverse=True)
    for s in ideas:
        assert s.why and (s.lanes or s.drums)
        for lane in s.lanes:
            assert all(req.start - 1e-6 <= a < b <= req.end + 1e-6 for a, b, *_x in lane.notes)
        if intent in ("harmonize", "reharmonize", "bass"):
            assert s.metrics["parallels_per_bar"] == 0.0 or s.style in ("pop", "folk", "jazz", "gospel")
            assert s.metrics["out_of_range"] == 0
        if intent in ("continue", "variation", "answer", "fill", "ending"):
            assert s.metrics["octave_plus_leaps"] == 0 and s.metrics["out_of_range"] == 0
    if intent in ("answer", "ending"):
        assert ideas[0].metrics["cadence"] >= 0.5                       # it comes home


def test_continue_writes_after_the_selection_and_variation_over_it(song):
    studio, lead, _bass, sel = song
    notes = studio.project.score.part_by_id(lead.part_id).notes
    last = max(n.end_beat for n in notes if n.id in sel)
    cont = CA.request_for(studio.project, lead.part_id, "continue", sel, 0.0)
    var = CA.request_for(studio.project, lead.part_id, "variation", sel, 0.0)
    assert cont.start >= last - 1e-6 and var.start <= min(n.start_beat for n in notes if n.id in sel) + 1e-6


def test_words_steer_the_ideas_in_code():
    w = CA.read_text("darker, more like barbershop, fewer notes")
    assert w.style == "barbershop" and w.darker == 1 and w.density == -1 and w.register < 0 and not w.unknown
    assert CA.read_text("make it sound like a sunrise").unknown


def test_more_like_barbershop_gives_barbershop(song):
    studio, lead, _bass, sel = song
    req = CA.request_for(studio.project, lead.part_id, "harmonize", sel, 0.0, text="more like barbershop")
    assert {s.style for s in CA.suggest(studio.project, req)} == {"barbershop"}


@pytest.mark.parametrize("dest", ["new", "replace", "merge"])
def test_accept_does_exactly_what_the_destination_says_and_undo_restores(song, dest):
    studio, lead, bass, sel = song
    before = _state(studio)
    depth = len(studio.session._undo)
    s = CA.suggest(studio.project, CA.request_for(studio.project, lead.part_id, "bass", sel, 0.0))[0]
    said = CA.describe_destination(studio.project, s, dest)
    made = CA.apply(studio, s, dest)
    lane = sorted((round(a, 3), round(b, 3), p) for a, b, p, *_x in s.lanes[0].notes)
    after = dict(_state(studio))
    if dest == "new":
        assert said == f"→ new track '{studio.project.track_by_id(made[0]).name}'"
        assert studio.project.track_by_id(made[0]).name not in ("Bass", "Lead")
        assert sorted(after[studio.project.track_by_id(made[0]).name]) == lane
        assert after["Bass"] == dict(before)["Bass"]
    else:
        assert made == [bass.id] and "on Bass" in said if dest == "replace" else "into Bass" in said
        assert all(x in after["Bass"] for x in lane)
        if dest == "replace":                    # nothing else left in those bars
            assert all(x in lane for x in after["Bass"] if s.start - 1e-6 <= x[0] < s.end - 1e-6)
    assert after["Lead"] == dict(before)["Lead"]
    assert len(studio.session._undo) == depth + 1                       # one undo step
    assert studio.undo()
    assert _state(studio) == before


def test_continue_over_existing_notes_defaults_to_a_new_track(song):
    studio, lead, _bass, sel = song
    s = CA.suggest(studio.project, CA.request_for(studio.project, lead.part_id, "continue", sel, 0.0))[0]
    assert CA.default_destination(s, studio.project) == "new"           # the melody goes on there
    assert CA.describe_destination(studio.project, s, "new") == "→ new track 'Lead (continue)'"


def test_preview_is_the_idea_over_the_song_or_alone(song):
    studio, lead, _bass, sel = song
    s = CA.suggest(studio.project, CA.request_for(studio.project, lead.part_id, "harmonize", sel, 0.0))[0]
    tm, sr = studio.project.score.tempo_map, 44100
    clock = cpu_clock()
    mix = np.full((sr * 20, 2), 0.1, dtype=np.float32)
    with_song = CA.preview_audio(s, tm, sr, s.start, s.end, song_mix=mix, song_start_frame=0)
    alone = CA.preview_audio(s, tm, sr, s.start, s.end, solo=True)
    assert clock() < 0.1
    seconds = tm.beat_to_time(s.end) - tm.beat_to_time(s.start)
    assert abs(len(alone) / sr - seconds) < 0.05 and len(with_song) == len(alone)
    assert not np.allclose(with_song, alone) and np.max(np.abs(with_song)) <= 1.0


def test_claude_only_directs(song):
    studio, lead, _bass, sel = song
    req = CA.request_for(studio.project, lead.part_id, "harmonize", sel, 0.0, text="like a sunrise")
    asked = []

    def fake_ask(prompt, prefs, **kw):
        asked.append(prompt)
        return json.dumps({"sections": [], "harmonic_rhythm": 1.2, "texture": "", "simpler": [],
                           "why": "Build slowly, like light coming up."})
    s = CA.directed(studio.project, req, studio.prefs, ask=fake_ask)
    assert len(asked) == 1 and '"like a sunrise"' in asked[0]
    assert s.label == "Claude's direction" and "light" in s.why and s.lanes and s.lanes[0].notes
