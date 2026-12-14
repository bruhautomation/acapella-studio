"""Regression tests for the core and compose review fixes (2026-12).

Each test is a reviewer's reproduction turned into an assertion: model edits,
playback, the AI/Claude glue and the co-writer / arranger heuristics.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.core import clip_edit, playback, templates, warp  # noqa: E402
from acapella.core.model import (Clip, DrumSound, Note, Pattern, Project, Rack, RackRow, Section,  # noqa: E402
                                 Take, Track, TrackGroup)
from acapella.core.timebase import TempoEvent, TempoMap  # noqa: E402


def _project_with_take(duration: float = 4.0, **clip_kw) -> tuple[Project, Clip]:
    project = Project()
    project.tracks.append(Track(id="trk-a"))
    project.takes.append(Take(id="take-a", track_id="trk-a", duration=duration))
    clip = Clip(id="clip-a", track_id="trk-a", take_id="take-a", fade_in=0.0, fade_out=0.0, **clip_kw)
    project.clips.append(clip)
    return project, clip


# ============================================================================ core-model
def test_follow_pins_the_tail_of_a_clip_that_starts_late_in_its_take():
    project, clip = _project_with_take(10.0, source_start=0.01)
    project.score.tempo_map = TempoMap(events=[TempoEvent(0.0, 120.0), TempoEvent(8.0, 60.0)])
    warp.follow(project, clip, True)
    assert clip.warp_markers[-1][0] == pytest.approx(10.0)
    tm = project.score.tempo_map
    assert tm.beat_to_time(warp.end_beat(clip, 10.0)) == pytest.approx(9.99, abs=1e-3)


def _breathy(clip: Clip) -> None:
    clip.breath_edits = {"2.000": {"start": 2.0, "end": 2.3, "gain_db": -12.0}}
    clip.align_anchors = [[0.5, 0.5], [2.5, 2.6]]


def test_split_rekeys_breaths_and_anchors_on_the_right_half():
    project, clip = _project_with_take(4.0)
    _breathy(clip)
    right = clip_edit.split(project, clip.id, 2.0)          # 1 s at 120 bpm
    delta = right.source_start
    (edit,) = right.breath_edits.values()
    assert edit["start"] == pytest.approx(2.0 - delta)
    assert list(right.breath_edits) == [f"{2.0 - delta:.3f}"]
    assert right.align_anchors == [[pytest.approx(2.5 - delta), pytest.approx(2.6 - delta)]]
    assert clip.breath_edits["2.000"]["start"] == 2.0            # the left half is untouched


def test_trim_start_moves_breaths_with_the_audio():
    project, clip = _project_with_take(4.0)
    _breathy(clip)
    assert clip_edit.trim(project, clip.id, "start", 1.0)      # 0.5 s
    (edit,) = clip.breath_edits.values()
    assert edit["start"] == pytest.approx(1.5)
    assert clip.align_anchors[0] == [pytest.approx(0.0), pytest.approx(0.0)]


def test_slip_moves_only_the_take_side_of_anchors():
    project, clip = _project_with_take(4.0, source_end=3.0)
    _breathy(clip)
    assert clip_edit.slip(project, clip.id, 0.25)
    assert clip.align_anchors == [[pytest.approx(0.25), 0.5], [pytest.approx(2.25), 2.6]]
    assert next(iter(clip.breath_edits.values()))["start"] == pytest.approx(1.75)


def test_comp_follows_tempo_like_the_takes_other_clips():
    project, clip = _project_with_take(8.0)
    warp.follow(project, clip, True)
    clip.source_end = 2.0
    new = clip_edit.comp(project, "trk-a", "take-a", 6.0, 10.0)
    assert new is not None and new.follow_tempo and new.source_bpm == clip.source_bpm
    assert new.warp_markers == clip.warp_markers


def test_latency_rate_travels_with_the_latency():
    from acapella.core import prefs as P

    assert "latency_samples_rate" in P.Preferences.AUDIO_KEYS
    p = P.Preferences(input_latency_samples=528, latency_samples_rate=48000)
    settings = SimpleNamespace(input_latency_samples=0, latency_samples_rate=0)
    p.apply_to(settings, audio_only=True)
    assert settings.latency_samples_rate == 48000
    with pytest.raises(TypeError):
        P._coerce(dict, ["not", "a", "dict"])


def test_template_ids_remap_groups_racks_overdubs_and_strip_drops_files():
    project = Project()
    project.tracks += [Track(id="t1", frozen_file="frozen.wav"), Track(id="t2", overdub_of="t1")]
    project.groups.append(TrackGroup(track_ids=["t1", "t2"]))
    project.racks.append(Rack(rows=[RackRow(track_id="t1")], members={"t1": "pat1"}))
    project.patterns.append(Pattern(id="pat1", sounds=[DrumSound("kick", "take1", 0.0, 1.0)],
                                    source_take_id="take1"))
    out = templates.strip(project)
    assert out.tracks[0].frozen_file == ""
    assert out.patterns[0].sounds == [] and out.patterns[0].source_take_id == ""
    templates._fresh_ids(out)
    ids = [t.id for t in out.tracks]
    assert "t1" not in ids
    assert out.groups[0].track_ids == ids
    assert out.tracks[1].overdub_of == ids[0]
    assert list(out.racks[0].members) == [ids[0]] and out.racks[0].rows[0].track_id == ids[0]


class _Engine:
    def __init__(self):
        self.previews, self.loops = [], []
        self.loop_start = self.loop_end = 0
        self.state = playback.TransportState.STOPPED

    def preview(self, audio):
        self.previews.append(len(audio))

    def stop_preview(self):
        pass

    def set_loop(self, a, b, enabled=True):
        self.loops.append((a, b, enabled))
        self.loop_start, self.loop_end = a, b


def _playback():
    studio = SimpleNamespace(engine=_Engine(), position_beat=0.0, beat_to_frame=lambda b: int(b * 1000),
                             frame_to_beat=lambda f: f / 1000.0, stop=lambda: None,
                             stop_audition=lambda: None, _recording_context=None)
    return playback.Playback(studio), studio


def test_clear_loop_and_reset_tell_the_engine():
    pb, studio = _playback()
    pb.loop_range = (4.0, 8.0)
    pb.clear_loop()
    assert studio.engine.loops[-1] == (0, 0, False) and pb.active_loop() is None
    pb.loop_range = (1.0, 2.0)
    pb.load_source("x", np.zeros(10), 1000)
    pb.reset()
    assert pb.loop_range is None and pb.source is None


def test_a_looping_source_is_handed_more_before_it_runs_out(monkeypatch):
    monkeypatch.setattr(playback, "LOOP_QUEUE_SECONDS", 0.2)
    pb, studio = _playback()
    src = pb.load_source("loop", np.zeros(100, dtype=np.float32), 1000, loop=True)
    pb.play_source(0.0)
    assert len(studio.engine.previews) == 1
    src._started_at -= 1.0                                   # a second has gone by
    pb.tick()
    assert len(studio.engine.previews) == 2 and src.playing


def test_a_source_that_ends_says_so():
    pb, _studio = _playback()
    heard = []
    pb.subscribe(heard.append)
    src = pb.load_source("once", np.zeros(100, dtype=np.float32), 1000)
    pb.play_source(0.0)
    heard.clear()
    src._started_at -= 1.0
    pb.tick()
    assert "transport" in heard and not src.playing


def test_small_maths():
    from acapella.core import sections
    from acapella.core.loop_record import LoopTarget, PatternLoopRecorder, PlayedNote

    rec = PatternLoopRecorder(TempoMap(), LoopTarget(0.0, 4.0, 0.0))
    rec.played = [PlayedNote(60, 100, -0.1, 0.5)]
    assert rec.passes(32)[0][0][0] == 0.0

    project = Project()
    a, b = Section(name="A", start_beat=0.0, end_beat=8.0), Section(name="B", start_beat=12.0, end_beat=16.0)
    project.sections += [a, b]
    sections.move_boundary(project, b.id, "start", 4.0)
    assert b.start_beat >= a.end_beat

    assert TempoMap().format_position(0.9999) == "1.2.000"
    assert TempoMap().format_position(3.9999) == "2.1.000"


# ============================================================================ core-rest
def test_a_double_has_no_written_part_of_its_own():
    from acapella.core import vocal_tools

    project, clip = _project_with_take(4.0)
    project.tracks[0].part_id = "part-1"
    studio = SimpleNamespace(
        project=project, session=SimpleNamespace(begin=lambda *a, **k: None, commit=lambda *a, **k: None),
        renderer=SimpleNamespace(analyse=lambda c: SimpleNamespace(notes=[])),
        emit=lambda *a: None, request_render=lambda *a: None)
    double = vocal_tools.add_double(studio, "trk-a")
    assert double.part_id == "" and project.tracks[0].part_id == "part-1"


def test_sung_parts_with_one_name_go_to_their_own_tracks():
    from acapella.core.ai_voice import _spec_for

    parts = [{"name": "Tenor", "part_id": "a"}, {"name": "Tenor", "part_id": "b"}]
    by_name = {p["name"]: p for p in parts}
    done = [{"name": "Tenor", "file": "1.wav"}, {"name": "Tenor", "file": "2.wav"}]
    assert [_spec_for(parts, by_name, d, i)["part_id"] for i, d in enumerate(done)] == ["a", "b"]
    assert _spec_for(parts, by_name, {"name": "Tenor", "part_id": "a"}, 1)["part_id"] == "a"


def test_a_failed_sing_leaves_one_undo_step(tmp_path):
    from acapella.core.ai_voice import apply_sung
    from acapella.core.from_recording import EngineRun
    from acapella.core.model import PartRole
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    studio = Studio(Session.new("Sing"))
    studio.save_project(tmp_path / "Sing")
    track = studio.add_track("Tenor", PartRole.TENOR)
    out = tmp_path / "out"
    out.mkdir()
    sf.write(str(out / "a.wav"), np.zeros(4800, dtype=np.float32), 48000)
    job = {"voice": "v", "parts": [{"name": "Tenor", "part_id": track.part_id}]}
    run = EngineRun({"job": job, "parts": [{"name": "Tenor", "file": "a.wav"}, {"name": "Tenor"}]}, out, [])
    takes = len(studio.project.takes)
    with pytest.raises(KeyError):
        apply_sung(studio, run)
    assert len(studio.project.takes) == takes + 1
    assert studio.session.undo()
    assert len(studio.project.takes) == takes


def test_stop_is_heard_while_the_engine_is_silent(tmp_path, monkeypatch):
    from acapella.core import from_recording as FR

    (tmp_path / "slowmod.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(FR, "AI_DIR", tmp_path)
    monkeypatch.setattr(FR, "engine_python", lambda: Path(sys.executable))
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(FR.EngineError):
        FR.run_ai("slowmod", "x", tmp_path / "out", cancel=cancel)
    assert time.monotonic() - t0 < 10


def test_a_problem_from_find_is_not_kept_for_ever(monkeypatch):
    from acapella.core import claude_code as CC

    calls = []
    monkeypatch.setattr(CC, "_find", lambda: calls.append(1) or {"problem": "not signed in"})
    try:
        CC.find(refresh=True)
        CC.find()
        assert len(calls) == 1                                 # briefly reused
        monkeypatch.setattr(CC, "_FOUND_AT", CC._FOUND_AT - CC.PROBLEM_TTL - 1)
        CC.find()
        assert len(calls) == 2                                 # then asked again
    finally:
        CC._FOUND = {}


def test_a_damaged_session_file_does_not_lock_the_voice(tmp_path, monkeypatch):
    from acapella.core import voice_training as VT

    monkeypatch.setattr(VT, "VOICES", tmp_path)
    (tmp_path / "me" / "session").mkdir(parents=True)
    (tmp_path / "me" / "session" / "session.json").write_text('{"middle": {"seconds": 1', encoding="utf-8")
    s = VT.Session("me")
    assert s.checks == {}
    s.remove(VT.SCRIPT[0])
    assert (tmp_path / "me" / "session" / "session.json").read_text(encoding="utf-8").strip() == "{}"


def test_section_labels_read_whole_numerals():
    from acapella.core.form import label_for

    assert label_for("Chorus vocals") == ("Chorus", "")
    assert label_for("Verse in D") == ("Verse", "")
    assert label_for("v2") == ("Verse", "2")
    assert label_for("VERSE II") == ("Verse", "2")
    assert label_for("Chorus 3") == ("Chorus", "3")
    assert label_for("Breakdown") == ("Interlude", "")


def test_renaming_a_voice_to_its_own_name_is_fine(tmp_path, monkeypatch):
    from acapella.core import ai_voice as AV
    from acapella.core import voice_library as VL

    monkeypatch.setattr(AV, "VOICES", tmp_path)
    (tmp_path / "Bob").mkdir()
    (tmp_path / "Bob" / "prompt.json").write_text("{}", encoding="utf-8")
    assert VL.rename("Bob", "Bob") == "Bob"
    if (tmp_path / "bob").exists():                     # a case-insensitive file system
        assert VL.rename("Bob", "BOB") == "BOB"


def test_source_search_does_not_walk_environments(tmp_path):
    from acapella.core.assistant import _walk_source

    for rel in (".venv/lib/x.py", "ai/models/m.py", "projects/song/a.json", "acapella/core/ok.py",
                "ai/core/ok2.py", "acapella/__pycache__/c.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x", encoding="utf-8")
    names = sorted(p.name for p in _walk_source(tmp_path))
    assert names == ["ok.py", "ok2.py"]


def test_no_phone_set_sends_no_requests(monkeypatch):
    from acapella.core import claude_tasks as CT

    monkeypatch.setattr(CT, "phoneme_set", lambda: [])
    monkeypatch.setattr(CT, "ask", lambda *a, **k: pytest.fail("asked Claude for nothing"))
    assert CT.lyric_phonemes([{"name": "Lead", "syllables": ["la", "la"]}], prefs=None) == {}


# ============================================================================ compose
def test_harmonize_keeps_the_song_key_for_a_few_bars_without_the_tonic():
    from acapella.compose import coassist as CO

    project = SimpleNamespace(score=SimpleNamespace(key_root=0, key_mode="major"))
    melody = [(i, i + 1, p) for i, p in enumerate((62, 64, 65, 67, 69))]
    assert CO._key(project, melody) == (0, "major")


def test_the_command_box_reads_up_and_down_only_as_moves():
    from acapella.compose.theory import commands as CMD
    from acapella.compose.theory import engine as EN

    voices, sections = ["Soprano", "Alto", "Tenor", "Bass"], ["Verse", "Chorus"]
    k, _ = CMD.apply("build up the chorus", EN.Knobs(), voices, sections)
    assert k.register == {} and k.energy["Chorus"] > 0.5
    k, _ = CMD.apply("calm down the tenor", EN.Knobs(), voices, sections)
    assert k.register == {}
    k, _ = CMD.apply("simpler chords", EN.Knobs(), voices, sections)
    assert k.simpler == {} and k.harmonic_rhythm < 1.0
    k, _ = CMD.apply("an octave up and more energy", EN.Knobs(), voices, sections)
    assert set(k.register.values()) == {12} and k.energy
    k, _ = CMD.apply("move the tenor up", EN.Knobs(), voices, sections)
    assert k.register == {"Tenor": 4}


def test_wish_text_does_not_read_bare_up_as_higher():
    from acapella.compose.coassist import read_text

    assert read_text("build up to the chorus").register == 0
    assert read_text("higher").register > 0


def test_grooves_keep_sixteenths_in_three_four():
    from acapella.compose import arranger as A

    hits = A.groove_hits(A.GROOVES["pop"], 3.0)
    assert ("snare", 1.0) in [(lane, b) for b, lane, _v in hits]
    assert max(b for b, *_x in hits) < 3.0
    assert len(A.groove_hits(A.GROOVES["pop"], 4.0)) == len(A.GROOVES["pop"])


def test_voice_ranges_stay_inside_what_people_sing():
    from acapella.compose import arranger as A

    spec = A.Spec.for_style("choral")
    for p in A.plan_voices(spec, 76, 84):
        assert A.HUMAN[0] <= p.lo and p.hi <= A.HUMAN[1]


def test_replace_trims_a_note_held_into_the_span():
    from acapella.compose.coassist import _outside_span

    notes = [Note(3.0, 5.0, 60), Note(5.0, 6.0, 62), Note(7.0, 10.0, 64), Note(0.0, 1.0, 65)]
    keep = _outside_span(notes, 4.0, 8.0)
    spans = sorted((n.start_beat, n.end_beat, n.pitch) for n in keep)
    assert spans == [(0.0, 1.0, 65), (3.0, 4.0, 60), (8.0, 10.0, 64)]


def test_more_like_this_asks_for_other_versions(monkeypatch):
    from acapella.compose import coassist as CO

    seen = []

    def fake(project, req, style, wish, version=0, bass_only=False, progression=0):
        seen.append((style, version, progression))
        return None, [], []
    monkeypatch.setattr(CO, "_arranged", fake)
    project = SimpleNamespace(score=SimpleNamespace(tempo_map=TempoMap()))
    req = CO.Request("harmonize", "p", 0.0, 8.0, [], style="pop")
    CO._harmony_suggestions(project, req, CO.Wish())
    first = list(seen)
    seen.clear()
    CO._harmony_suggestions(project, CO.more_like(project, req, CO.Suggestion("harmonize", "", "", [], style="pop")),
                            CO.Wish())
    assert first != seen and {v for _s, v, _p in seen}.isdisjoint({v for _s, v, _p in first})


def test_a_register_move_is_checked_against_the_moved_range():
    from acapella.compose import arranger as A
    from acapella.compose.theory import engine as EN

    melody = [Note(a, b, p, 90, "") for a, b, p in
              [(0, 1, 60), (1, 2, 62), (2, 3, 64), (3, 4, 65), (4, 6, 67), (6, 7, 64), (7, 8, 60)]]
    song = A.Song(melody, TempoMap(), 0, "major", [], "Test")
    spec = A.Spec.for_style("choral")
    base = EN.arrange(song, spec)
    k = EN.Knobs()
    k.register = {v.plan.name: -4 for v in base.arrangement.voices if not v.plan.melody}
    moved = EN.arrange(song, spec, k)
    for v0, v1 in zip(base.arrangement.voices, moved.arrangement.voices):
        if v0.plan.melody:
            continue
        assert v1.plan.hi == min(A.HUMAN[1], v0.plan.hi - 4)
        assert all(v1.plan.lo <= n[2] <= v1.plan.hi for n in v1.notes)


def test_opening_the_demo_again_keeps_the_earlier_copy(tmp_path, monkeypatch):
    from acapella import demo_song as D

    pristine = tmp_path / "pristine" / "Demo.acapproj"
    pristine.mkdir(parents=True)
    (pristine / "song.acap").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(D, "ensure_demo", lambda progress=None: pristine)
    monkeypatch.setattr(D, "demo_folder", lambda: tmp_path)
    first = D.fresh_copy()
    (first / "my-edit.txt").write_text("saved work", encoding="utf-8")
    second = D.fresh_copy()
    assert first != second and (first / "my-edit.txt").exists()
    assert (second / "song.acap").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
