"""Acapella Studio's demo song: "Harmony Road", an original song that always opens.

Everything in it belongs to the app -- nothing copyrighted, no plug-ins but the built-in ones, no AI engine
needed:

- the melody, the words and the four-part harmony are original (written below, bar by bar);
- the voices sing the words. They are recordings kept in ``demo_audio``, made by ``tools/sing_demo.py`` from
  the notes below: **change the notes and that tool has to be run again**;
- the vocal percussion is painted patterns.

Then it uses every feature the tutorial points at: three lead takes rated and comped, a punch-in take, a
doubled lead (ADT), breaths found and turned down, a reverb and a delay return with sends, an instrument
track (the built-in synth) whose level is automated into the chorus, markers, sections and a loop region
over the chorus.

``ensure_demo()`` builds it once into the config folder (a few seconds) and returns the pristine copy;
``fresh_copy()`` gives File > Open demo song a copy to play with, so the pristine one is never changed.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

#: Bumped whenever the song changes, so an old build is made again.
VERSION = 3
TITLE = "Harmony Road"
SR = 48000
BPM = 92.0
KEY = (2, "major")                 # D major
BAR = 4.0                          # beats per bar (4/4)

#: (name, first bar, bars) -- bar numbers from 1.
SECTIONS = (("Intro", 1, 4), ("Verse", 5, 8), ("Chorus", 13, 8))

#: The melody, one bar per line: (beat in bar, length, MIDI pitch, syllable). Original, written for Acapella Studio.
MELODY_BARS: dict[int, list[tuple[float, float, int, str]]] = {
    # Intro: hummed
    1: [(0, 2, 66, "oo"), (2, 2, 69, "oo")],
    2: [(0, 3, 71, "oo"), (3, 1, 69, "oo")],
    3: [(0, 2, 67, "oo"), (2, 1, 66, "oo"), (3, 1, 64, "oo")],
    4: [(0, 3, 66, "oo")],
    # Verse: "Morning comes on the river road / light is spilling through the trees /
    #         every voice that we carry home / rises softly on the breeze"
    5: [(0, 1, 62, "Morn"), (1, 1, 64, "ing"), (2, 1, 66, "comes"), (3, 1, 66, "on")],
    6: [(0, .5, 67, "the"), (.5, .5, 66, "riv"), (1, 1, 64, "er"), (2, 1.25, 62, "road")],
    7: [(0, 1, 62, "light"), (1, 1, 64, "is"), (2, 1, 66, "spill"), (3, 1, 69, "ing")],
    8: [(0, 1, 67, "through"), (1, 1, 66, "the"), (2, 1.25, 64, "trees")],
    9: [(0, 1, 62, "ev"), (1, 1, 64, "ery"), (2, 1, 66, "voice"), (3, 1, 66, "that")],
    10: [(0, .5, 67, "we"), (.5, .5, 69, "car"), (1, 1, 71, "ry"), (2, 1.25, 69, "home")],
    11: [(0, 1, 71, "ris"), (1, 1, 69, "es"), (2, 1, 67, "soft"), (3, 1, 66, "ly")],
    12: [(0, 1, 64, "on"), (1, 1, 66, "the"), (2, 1.25, 64, "breeze")],
    # Chorus: "Sing it out, let the high notes ring / every heart in a different key /
    #          hold the line and the rest will sing / all together in harmony"
    13: [(0, 1, 69, "Sing"), (1, 1, 71, "it"), (2, 2, 74, "out")],
    14: [(0, .5, 71, "let"), (.5, .5, 69, "the"), (1, 1, 71, "high"), (2, 1, 73, "notes"), (3, 1, 74, "ring")],
    15: [(0, 1, 76, "ev"), (1, 1, 74, "ery"), (2, 1, 73, "heart"), (3, .5, 71, "in"), (3.5, .5, 69, "a")],
    16: [(0, 1, 71, "dif"), (1, 1, 69, "ferent"), (2, 1.25, 66, "key")],
    17: [(0, 1, 69, "hold"), (1, 1, 71, "the"), (2, 2, 74, "line")],
    18: [(0, .5, 71, "and"), (.5, .5, 69, "the"), (1, 1, 71, "rest"), (2, 1, 73, "will"), (3, 1, 74, "sing")],
    19: [(0, 1, 76, "all"), (1, 1, 74, "to"), (2, 1, 73, "geth"), (3, 1, 71, "er")],
    20: [(0, .5, 71, "in"), (.5, .5, 69, "har"), (1, 1, 64, "mo"), (2, 2, 62, "ny")],
}
BARS = 20
#: The punch-in: bars 17-18 sung again ("hold the line..."), the way Record does with punch on.
PUNCH_BARS = (17, 19)
#: Seconds recorded before the punch-in point.
PUNCH_LEAD_IN = 0.25
#: The sung recordings, made by tools/sing_demo.py.
AUDIO_DIR = Path(__file__).resolve().parent / "demo_audio"

#: The harmony, written by hand: one chord per row, as (High harmony, Mid harmony, Low harmony, Bass) under the tune.
#: Intro and Verse are held chords, (beats, chord), one bar per line, sung "oo" over a "doo" bass.
PAD_BARS: dict[int, list[tuple[float, tuple[int, int, int, int]]]] = {
    1: [(2, (62, 57, 54, 50)), (2, (64, 61, 57, 42))],                # D       F#m7
    2: [(3, (67, 62, 59, 43)), (1, (66, 62, 57, 42))],                # G       D/F#
    3: [(2, (62, 59, 55, 40)), (1, (62, 57, 54, 42)), (1, (61, 57, 52, 45))],     # Em7  D/F#  A
    4: [(3, (62, 57, 54, 38))],                                       # D
    5: [(2, (57, 54, 50, 38)), (2, (59, 54, 50, 47))],                # D       Bm
    6: [(2, (59, 55, 50, 43)), (2, (57, 54, 50, 42))],                # G       D/F#
    7: [(2, (59, 54, 50, 47)), (2, (62, 57, 54, 50))],                # Bm      D
    8: [(2, (62, 59, 55, 43)), (2, (61, 57, 52, 45))],                # G       A
    9: [(2, (62, 57, 54, 50)), (2, (62, 59, 54, 47))],                # D       Bm
    10: [(2, (62, 59, 55, 43)), (2, (66, 62, 57, 42))],               # G       D/F#
    11: [(2, (67, 62, 59, 43)), (2, (64, 59, 55, 40))],               # G       Em7
    12: [(2, (62, 57, 52, 45)), (2, (64, 61, 57, 45))],               # Asus4   A, lifting into the chorus
}
#: The Chorus: everyone sings the words, in the tune's own rhythm, one chord per syllable of ``MELODY_BARS``.
CHORUS_CHORDS: dict[int, list[tuple[int, int, int, int]]] = {
    13: [(66, 62, 57, 50), (67, 62, 59, 50), (71, 66, 62, 47)],
    14: [(67, 62, 59, 43), (66, 62, 57, 43), (67, 62, 59, 43), (69, 64, 57, 45), (69, 66, 57, 50)],
    15: [(73, 69, 64, 45), (71, 66, 62, 47), (69, 66, 61, 42), (66, 62, 59, 42), (66, 61, 57, 42)],
    16: [(67, 62, 59, 43), (64, 61, 57, 45), (62, 57, 54, 50)],
    17: [(66, 62, 57, 50), (67, 62, 59, 50), (71, 66, 62, 47)],
    18: [(67, 62, 59, 43), (66, 62, 57, 43), (67, 62, 59, 43), (69, 64, 57, 45), (66, 62, 59, 47)],
    19: [(73, 69, 64, 45), (71, 66, 62, 47), (69, 66, 61, 42), (67, 62, 59, 43)],
    20: [(67, 62, 59, 43), (66, 62, 57, 43), (69, 61, 55, 45), (66, 57, 54, 38)],     # the high part tops the end
}
#: Vocal percussion: (pattern, first bar, bars, hits as (sound, beat, how hard)). None in the Intro, a light beat
#: under the Verse, the full one in the Chorus, and a last hit to end on.
GROOVES = (
    ("Verse beat", 5, 8, (("kick", 0, .8), ("hat", 1, .35), ("snare", 2, .55), ("kick", 2.5, .45), ("hat", 3, .35))),
    ("Chorus beat", 13, 7, (("kick", 0, .95), ("hat", .5, .35), ("snare", 1, .7), ("hat", 1.5, .35), ("kick", 2, .8),
                            ("kick", 2.5, .6), ("snare", 3, .7), ("hat", 3.5, .35))),
    ("Ending", 20, 1, (("kick", 0, .9), ("snare", 1, .7), ("kick", 2, .9))),
)
HARMONY_NAMES = ("High harmony", "Mid harmony", "Low harmony", "Bass")


def beat_of_bar(bar: int) -> float:
    return (bar - 1) * BAR


def melody_notes():
    from .core.model import Note

    out = []
    for bar in sorted(MELODY_BARS):
        for at, length, pitch, syl in MELODY_BARS[bar]:
            start = beat_of_bar(bar) + at
            out.append(Note(start, start + length, pitch, 96, syl))
    return out


def harmony_notes(voice: int):
    """The written part of ``HARMONY_NAMES[voice]``: "oo" chords (a "doo" pulse in the bass), then the words."""
    from .core.model import Note

    bass = voice == len(HARMONY_NAMES) - 1
    out = []
    for bar, chords in PAD_BARS.items():
        at = beat_of_bar(bar)
        for length, chord in chords:
            pitch = chord[voice]
            if bass and bar > 4 and length == 2:                      # doo -- doo, a pulse under the verse
                out += [Note(at, at + 1.5, pitch, 88, "doo"), Note(at + 1.5, at + 2, pitch, 76, "doo")]
            elif out and not bass and out[-1].pitch == pitch and out[-1].end_beat == at and (bar - 1) % 4:
                out[-1].end_beat = at + length                        # a common tone is held, not sung again
            else:
                out.append(Note(at, at + length, pitch, 80, "doo" if bass else "oo"))
            at += length
        if bar in (8, 12):                                            # room to breathe before the next phrase
            if out[-1].end_beat - out[-1].start_beat > 0.5:
                out[-1].end_beat -= 0.5
            else:
                out.pop()
    for bar, chords in CHORUS_CHORDS.items():
        for (at, length, _pitch, syl), chord in zip(MELODY_BARS[bar], chords, strict=True):
            start = beat_of_bar(bar) + at
            out.append(Note(start, start + length, chord[voice], 92, syl))
    return out


# ------------------------------------------------------------------------------------------ the voices
def recording(name: str, *, seed: int = 0) -> np.ndarray:
    """One of the sung recordings, at the song's sample rate, with the faint noise floor any microphone hears
    (which is what breaths are measured against)."""
    import soundfile as sf
    from scipy.signal import lfilter, resample_poly

    audio, sr = sf.read(str(AUDIO_DIR / f"{name}.ogg"), dtype="float64")
    audio = resample_poly(audio, SR // sr, 1)
    rng = np.random.default_rng(seed)
    room = lfilter([1.0], [1.0, -0.95], rng.standard_normal(len(audio))) * 10 ** (-66 / 20) * 0.3
    return (audio * 1.4 + room).astype(np.float32)


# ------------------------------------------------------------------------------------------ the build
def _write_take(studio, track, audio: np.ndarray, name: str, *, start_beat: float = 0.0, rating: int = 0,
                flagged: bool = False):
    import soundfile as sf

    from .core.model import Take, new_id

    take_id = new_id("take")
    filename = f"{take_id}.wav"
    sf.write(str(studio.session.audio_dir / filename), audio, SR, subtype="PCM_16")
    take = Take(id=take_id, track_id=track.id, file=filename, start_beat=start_beat,
                duration=len(audio) / SR, sample_rate=SR, channels=1, name=name, rating=rating,
                flagged=flagged, recorded_at="2026-12-02T10:00:00")
    studio.project.takes.append(take)
    return take


def _add_clip(studio, track, take, start_beat: float = 0.0, **kw):
    from .core.model import Clip, new_id

    clip = Clip(id=new_id("clip"), track_id=track.id, take_id=take.id, start_beat=start_beat,
                name=take.name, **kw)
    clip.correction.enabled = False          # sung in tune: the Pitch editor still shows every note
    studio.project.clips.append(clip)
    return clip


def _held(notes):
    """The chords the voices sing, held as a pad would: a repeated note is one long one."""
    out = []
    for note in notes:
        if out and out[-1].pitch == note.pitch and out[-1].end_beat == note.start_beat:
            out[-1].end_beat = note.end_beat
        else:
            out.append(note)
    return out


def build(folder: Path, progress=None) -> Path:
    """Make the demo song in ``folder`` (a new .acapproj folder). ``progress(fraction, text)`` is told how far
    it has got. Returns the project folder."""
    from .core.model import DrumHit, Marker, Note, PartRole, Section, new_id
    from .core.session import Session
    from .core.studio import Studio

    def step(f: float, text: str) -> None:
        if progress is not None:
            progress(f, text)

    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    step(0.02, "Writing the song")
    studio = Studio(Session.new(TITLE))
    try:
        project = studio.project
        project.settings.sample_rate = SR
        studio.save_project(folder)                       # takes need the song's audio folder
        studio.set_tempo(BPM)
        studio.set_key(*KEY)
        tm = project.score.tempo_map
        project.sections = [Section(id=new_id("sec"), name=name, start_beat=beat_of_bar(first),
                                    end_beat=beat_of_bar(first + bars),
                                    color=("#3c4557", "#3f5a6e", "#5b4a7a")[i])
                            for i, (name, first, bars) in enumerate(SECTIONS)]
        melody = melody_notes()

        # -- the written parts: the tune, four harmony voices, and vocal percussion that grows with the song
        step(0.08, "Writing the harmony")
        lead = studio.add_track("Lead", PartRole.LEAD)
        project.score.part_by_id(lead.part_id).notes = melody
        harmony_tracks = []
        for i, (name, role) in enumerate(zip(HARMONY_NAMES, (PartRole.ALTO, PartRole.TENOR, PartRole.BARITONE,
                                                            PartRole.BASS), strict=True)):
            track = studio.add_track(name, role)
            project.score.part_by_id(track.part_id).notes = harmony_notes(i)
            harmony_tracks.append(track)
        studio.session.commit("score")
        beat = studio.add_beat_track("Vocal percussion")
        for name, first, bars, hits in GROOVES:
            pattern = studio.create_pattern(name, 1)
            pattern.hits = [DrumHit(beat=at, lane=lane, velocity=vel) for lane, at, vel in hits]
            studio.session.commit("patterns")
            studio.paint_pattern(beat.id, pattern.id, beat_of_bar(first), bars * BAR)

        # -- the lead: three takes (rated, one flagged), comped: Intro + Verse from take 2, Chorus from take 3
        step(0.2, "Singing the lead takes")
        takes = []
        for i, stars in enumerate((2, 4, 3)):                # the first is a little flat, and loose
            audio = recording(f"lead-{i + 1}", seed=11 + i)
            takes.append(_write_take(studio, lead, audio, f"Lead {i + 1}", rating=stars, flagged=(i == 1)))
        _add_clip(studio, lead, takes[1])               # the best take (4 stars) plays...
        studio.session.commit("takes")
        chorus = project.sections[2]
        take_end = tm.time_to_beat(takes[2].duration)
        studio.comp_take(lead.id, takes[2].id, chorus.start_beat, take_end)   # ...and take 3 sings the chorus

        # -- a punch-in over bars 17-18, recorded with the punch range on and comped in
        step(0.32, "Recording a punch-in")
        p0, p1 = beat_of_bar(PUNCH_BARS[0]), beat_of_bar(PUNCH_BARS[1])
        studio.set_punch_range(p0, p1, enabled=False)
        start_s = tm.beat_to_time(p0)
        audio = recording("lead-punch-in", seed=29)
        punch_start = tm.time_to_beat(max(0.0, start_s - PUNCH_LEAD_IN))
        punch = _write_take(studio, lead, audio, "Lead punch-in (bars 17-18)", start_beat=punch_start, rating=5)
        studio.session.commit("takes")
        studio.comp_take(lead.id, punch.id, p0, p1)
        studio.set_show_takes(lead.id, True)

        # -- the harmony voices, sung from their notes (one take each)
        step(0.42, "Singing the harmony")
        for i, track in enumerate(harmony_tracks):
            audio = recording(track.name.lower().replace(" ", "-"), seed=40 + i)
            take = _write_take(studio, track, audio, f"{track.name} 1", rating=3)
            _add_clip(studio, track, take)
        for track in project.tracks:
            if track.kind == "beat":
                track.gain_db = -9.0                        # the groove sits under the voices
        studio.session.commit("takes")

        # -- an instrument track: the built-in synth playing the chords, faded in for the chorus
        step(0.55, "Adding the keys")
        keys = studio.add_instrument_track("Keys", preset="pad")
        kpart = project.score.part_by_id(keys.part_id)
        knotes = [Note(n.start_beat, n.end_beat, n.pitch, 60)
                  for i in range(len(HARMONY_NAMES)) for n in _held(harmony_notes(i))]
        kpart.notes = sorted(knotes, key=lambda n: (n.start_beat, n.pitch))
        studio.session.commit("score")
        keys.gain_db = -16.0                                # a cushion under the voices, not a sixth one
        studio.add_automation_point(keys.id, "volume", 0.0, -24.0)
        studio.add_automation_point(keys.id, "volume", chorus.start_beat - BAR, -24.0)
        studio.add_automation_point(keys.id, "volume", chorus.start_beat, 0.0)
        studio.set_automation_view(keys.id, "volume")

        # -- sends and effects: a reverb and a delay return
        step(0.62, "Setting up the mix")
        reverb = studio.add_return("Reverb", "Hall")
        delay = studio.add_return("Delay", "Echo")
        studio.set_send(lead.id, reverb.id, level_db=-10.0)
        studio.set_send(lead.id, delay.id, level_db=-18.0)
        for track in harmony_tracks:
            studio.set_send(track.id, reverb.id, level_db=-14.0)
            track.gain_db = -5.0
        studio.add_automation_point(lead.id, f"send:{delay.id}", chorus.start_beat - 0.01, -40.0)
        studio.add_automation_point(lead.id, f"send:{delay.id}", chorus.start_beat, -18.0)
        lead.pan, harmony_tracks[0].pan, harmony_tracks[-2].pan = 0.0, -0.35, 0.35

        # -- breaths found and turned down, then the doubled lead (ADT), which keeps those edits
        step(0.7, "Finding breaths")
        for clip in list(project.clips_on(lead.id)):
            try:
                if studio.find_breaths(clip.id):
                    studio.set_breath_gain(clip.id, -8.0)
            except Exception:  # noqa: BLE001 - breaths are a nicety; the song is whole without them
                pass
        step(0.76, "Doubling the lead")
        studio.add_double(lead.id, "adt")

        # -- markers, the loop region over the chorus
        project.score.markers = [Marker(beat_of_bar(9), "Second verse line"),
                                 Marker(beat_of_bar(17), "Punch-in"),
                                 Marker(beat_of_bar(20), "Big finish")]
        s = project.settings
        s.loop_start_beat, s.loop_end_beat = chorus.start_beat, chorus.end_beat
        s.song_brief = ("Harmony Road: Acapella Studio's demo song. A warm pop a cappella tune in D major, "
                        "five voices, vocal percussion and a soft synth pad.")
        project.name = TITLE
        # Every clip filed under its section (the arranged voices were added with none), so per-section
        # tools (Tune this section, the Sections page) find them.
        from .core.sections import reassign_clips

        reassign_clips(project)
        studio.session.commit("project")
        step(0.9, "Saving")
        studio.save_project(folder)
        (folder / "demo-version.txt").write_text(str(VERSION), encoding="utf-8")
    finally:
        try:
            studio.engine.close()
        except Exception:  # noqa: BLE001
            pass
    step(1.0, "Done")
    return folder


# ------------------------------------------------------------------------------------------ where it lives
def demo_folder() -> Path:
    from .core import prefs

    return prefs.settings_dir() / "demo"


def pristine_path() -> Path:
    return demo_folder() / "pristine" / f"{TITLE}.acapproj"


def is_current(path: Path) -> bool:
    try:
        return (path / "demo-version.txt").read_text(encoding="utf-8").strip() == str(VERSION)
    except OSError:
        return False


def ensure_demo(progress=None) -> Path:
    """The pristine demo, built if missing or out of date."""
    path = pristine_path()
    if not is_current(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        build(path, progress)
    return path


def working_copy(progress=None) -> Path:
    """The demo to open: the copy made last time if there is one, else a new one.

    Opening the demo again goes back to the same song, with whatever was changed
    and saved in it, instead of piling up "Harmony Road 2", "Harmony Road 3"...
    A copy made from an older version of the demo is left alone (it may hold
    saved work) and a new one is made beside it, so a newer demo is still seen.
    """
    ensure_demo(progress)
    current = [path for path in demo_folder().glob(f"{TITLE}*.acapproj")
               if (path / "song.acap").is_file() and is_current(path)]
    if current:
        return max(current, key=lambda path: (path / "song.acap").stat().st_mtime)
    return fresh_copy(progress)


def fresh_copy(progress=None) -> Path:
    """A new copy of the demo to open and change freely.

    Never deletes an earlier copy: it may hold saved changes, or be the song open
    right now (on Windows a take file held open made the old delete-then-copy stop
    half way, leaving the open project half deleted). So an earlier copy is left
    as it is and the new one gets the next free name ("Harmony Road 2"...). The
    copy is made beside it under a temporary name and only then renamed, so a
    failed copy never leaves a broken song where a good one was expected.
    """
    import uuid

    src = ensure_demo(progress)
    folder = demo_folder()
    dst = folder / f"{TITLE}.acapproj"
    n = 2
    while dst.exists():
        dst = folder / f"{TITLE} {n}.acapproj"
        n += 1
    tmp = folder / f".{TITLE}-{uuid.uuid4().hex[:8]}.tmp"
    try:
        shutil.copytree(src, tmp)
        tmp.rename(dst)
    except OSError as exc:
        shutil.rmtree(tmp, ignore_errors=True)       # only our own half-made copy
        raise OSError(f"Could not make a copy of the demo song in {folder}. Check there is free disk "
                      f"space and that the folder can be written to, then try again.") from exc
    return dst
