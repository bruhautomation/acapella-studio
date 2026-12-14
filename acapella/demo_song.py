"""Acapella Studio's demo song: "Harmony Road", an original song built from code, so it always opens.

Everything in it is made here, from scratch, with what Acapella Studio already has -- nothing copyrighted, no
plug-ins but the built-in ones, no AI voice needed:

- the melody and the words are original (written below, bar by bar);
- the theory arranger (``compose/theory``) writes the other parts: a five-voice pop a cappella
  arrangement over Intro / Verse / Chorus, with a vocal percussion groove;
- the voices are sung by a small formant synth (a vowel per syllable, vibrato, breaths between phrases),
  so every track has real audio to edit, tune, align and comp.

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
VERSION = 2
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


# ------------------------------------------------------------------------------------------ the voice synth
#: Vowel formants (Hz, relative gain), a rough adult voice.
VOWELS = {
    "a": ((730, 1.0), (1090, 0.5), (2440, 0.22)),
    "e": ((530, 1.0), (1840, 0.45), (2480, 0.2)),
    "i": ((300, 1.0), (2200, 0.35), (2950, 0.18)),
    "o": ((520, 1.0), (920, 0.5), (2500, 0.15)),
    "u": ((330, 1.0), (870, 0.35), (2250, 0.12)),
    "m": ((260, 1.0), (1000, 0.08), (2200, 0.04)),
}


def vowel_of(syllable: str) -> str:
    s = (syllable or "").lower()
    if s in ("oo", "ooh", "doo", "du"):
        return "u"
    if s in ("mm", "hm", "n", "dn"):
        return "m"
    for ch in s:
        if ch in "aeiou":
            return {"y": "i"}.get(ch, ch)
        if ch == "y":
            return "i"
    return "a"


def _bandpass(x: np.ndarray, centre: float, q: float, sr: int) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    bw = centre / q
    sos = butter(2, [max(30.0, centre - bw), min(sr / 2 - 100, centre + bw)], btype="band", fs=sr, output="sos")
    return sosfilt(sos, x)


def sing(notes, tempo_map, seconds: float, *, sr: int = SR, seed: int = 0, drift_cents: float = 0.0,
         timing_ms: float = 0.0, breaths: bool = True, level: float = 0.35) -> np.ndarray:
    """A sung line: each note a vowel (from its syllable) on a band-limited glottal pulse, with vibrato,
    a little scoop into each note, and (``breaths``) a breath of filtered noise before each phrase."""
    rng = np.random.default_rng(seed)
    n_total = int(seconds * sr)
    out = np.zeros(n_total, dtype=np.float64)
    notes = sorted(notes, key=lambda n: n.start_beat)
    prev_end = -1e9
    for k, note in enumerate(notes):
        t0 = tempo_map.beat_to_time(note.start_beat) + rng.normal(0, timing_ms / 1000.0)
        t1 = tempo_map.beat_to_time(note.end_beat) - 0.03
        a, b = int(max(0, t0) * sr), int(min(seconds, t1) * sr)
        if b - a < int(0.05 * sr):
            continue
        n = b - a
        t = np.arange(n) / sr
        hz = 440.0 * 2 ** ((note.pitch - 69 + drift_cents / 100.0 + rng.normal(0, 0.06)) / 12.0)
        vib = 0.012 * np.clip(t / 0.35 - 0.4, 0, 1) * np.sin(2 * np.pi * (5.2 + rng.normal(0, 0.2)) * t)
        scoop = -0.25 * np.exp(-t / 0.05)                               # semitones, into the note
        f = hz * 2 ** ((scoop) / 12.0) * (1 + vib)
        phase = 2 * np.pi * np.cumsum(f) / sr
        src = np.zeros(n)
        for h in range(1, 40):
            if hz * h > 0.45 * sr:
                break
            src += np.sin(h * phase) / h ** 1.1
        src += 0.01 * rng.standard_normal(n)
        body = np.zeros(n)
        for centre, gain in VOWELS[vowel_of(note.lyric)]:
            body += gain * _bandpass(src, centre, 7.0, sr)
        body /= np.max(np.abs(body)) + 1e-9
        env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (t[-1] - t) / 0.06 + 1e-3)
        loud = (note.velocity / 127.0) ** 0.7
        out[a:b] += body * env * loud
        # A breath before a phrase (a gap of more than half a beat before this note).
        gap = t0 - prev_end
        if breaths and gap > 0.4:
            length = min(0.3, gap - 0.12)
            ba = int((t0 - length - 0.04) * sr)
            if ba > 0 and length > 0.12:
                m = int(length * sr)
                noise = _bandpass(rng.standard_normal(m), 1800.0, 1.5, sr)
                noise /= np.max(np.abs(noise)) + 1e-9
                shape = np.sin(np.pi * np.arange(m) / m) ** 2
                out[ba:ba + m] += 0.22 * noise * shape
        prev_end = tempo_map.beat_to_time(note.end_beat)
    out *= level / (np.max(np.abs(out)) + 1e-9)
    # The room: a faint noise floor, as any microphone hears (and what breaths are measured against).
    from scipy.signal import lfilter

    room = lfilter([1.0], [1.0, -0.95], rng.standard_normal(n_total)) * 10 ** (-66 / 20) * 0.3
    return (out + room).astype(np.float32)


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


def build(folder: Path, progress=None) -> Path:
    """Make the demo song in ``folder`` (a new .acapproj folder). ``progress(fraction, text)`` is told how far
    it has got. Returns the project folder."""
    from .compose import arranger as A
    from .compose.theory import engine as EN
    from .core.model import AutomationPoint, Marker, Note, PartRole, ScorePart, Section, new_id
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
        song_s = tm.beat_to_time(beat_of_bar(BARS + 1)) + 1.0

        # -- the arrangement: five voices, pop, with vocal percussion
        step(0.08, "Arranging the harmony")
        spec = A.Spec.for_style("pop")
        spec.voices, spec.complexity, spec.perc, spec.syllables = 5, "medium", True, "oo/ah"
        song = A.Song(melody, tm, KEY[0], KEY[1], [(s.name, s.start_beat, s.end_beat) for s in project.sections],
                      TITLE)
        result = EN.arrange(song, spec)
        arr = result.arrangement

        lead = studio.add_track("Lead", PartRole.LEAD)
        part = project.score.part_by_id(lead.part_id)
        part.notes = [Note(n.start_beat, n.end_beat, n.pitch, n.velocity, n.lyric) for n in melody]
        made = A.apply_arrangement(studio, arr, song)
        harmony_tracks = [project.track_by_id(t) for t in made if project.track_by_id(t).kind == "voice"]

        # -- the lead: three takes (rated, one flagged), comped: Intro + Verse from take 2, Chorus from take 3
        step(0.2, "Singing the lead takes")
        takes = []
        for i, (drift, ms, stars) in enumerate(((-18.0, 28.0, 2), (-4.0, 12.0, 4), (6.0, 16.0, 3))):
            audio = sing(melody, tm, song_s, seed=11 + i, drift_cents=drift, timing_ms=ms)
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
        lead_in = 0.25                                     # seconds of handle before punch-in
        shift = lead_in * BPM / 60.0                       # the same, in beats (one tempo)
        local = type(tm)()
        local.events[0].bpm = BPM
        phrase = [Note(n.start_beat - p0 + shift, n.end_beat - p0 + shift, n.pitch, n.velocity, n.lyric)
                  for n in melody if p0 - 1e-6 <= n.start_beat < p1]
        audio = sing(phrase, local, (p1 - p0) * 60.0 / BPM + lead_in + 0.4, seed=29, timing_ms=8.0,
                     breaths=False)
        punch_start = tm.time_to_beat(max(0.0, start_s - lead_in))
        punch = _write_take(studio, lead, audio, "Lead punch-in (bars 17-18)", start_beat=punch_start, rating=5)
        studio.session.commit("takes")
        studio.comp_take(lead.id, punch.id, p0, p1)
        studio.set_show_takes(lead.id, True)

        # -- the harmony voices, sung from their notes (one take each)
        step(0.42, "Singing the harmony")
        for i, track in enumerate(harmony_tracks):
            notes = project.score.part_by_id(track.part_id).notes
            audio = sing(notes, tm, song_s, seed=40 + i, drift_cents=0.0, timing_ms=10.0, level=0.3)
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
        from .compose.theory import chords as CH

        knotes = []
        for chord in result.progression.chords:           # each chord's own tones, voiced around middle C
            root, pcs = CH.tones(chord.label, result.tonic)
            bass = 48 + (root - 48) % 12                    # the root, C3..B3
            knotes.append(Note(chord.start, chord.end, bass - 12 if bass > 52 else bass, 64))
            for pc in pcs[:4]:
                knotes.append(Note(chord.start, chord.end, 60 + (pc - 60) % 12 - (12 if (pc - 60) % 12 > 7 else 0),
                                   60))
        kpart.notes = sorted(knotes, key=lambda n: (n.start_beat, n.pitch))
        studio.session.commit("score")
        keys.gain_db = -9.0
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
            track.gain_db = -4.0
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
