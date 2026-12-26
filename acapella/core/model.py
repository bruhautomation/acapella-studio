"""The project data model.

Every edit in this app is non-destructive: recorded takes on disk are never
modified. A clip is a *description* of how a slice of a take should be trimmed,
warped, retuned and processed, and the renderer turns that description into
audio. So the model below is the entire truth of a song.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..util.ids import new_id
from .timebase import TempoMap

#: 2 added the sing-along guide, per-track guide switches and note ids.
#: 3 keyed per-note edits by time into the take instead of into the clip.
#: 4 gathered every per-note decision into one record per note.
#: 5 let a note carry harmony voices -- copies of itself, moved in pitch.
#: 6 added beatbox patterns, and the playlist clips that place them.
SCHEMA_VERSION = 7


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------
class PartRole(str, Enum):
    OTHER = "other"
    SOPRANO = "soprano"
    ALTO = "alto"
    TENOR = "tenor"
    BARITONE = "baritone"
    BASS = "bass"
    LEAD = "lead"
    HARMONY = "harmony"
    VOCAL_BASS = "vocal_bass"
    VOCAL_PERCUSSION = "vocal_percussion"


#: Nominal comfortable range per role, used to guess parts from a MIDI file.
ROLE_RANGES: dict[PartRole, tuple[int, int]] = {
    PartRole.SOPRANO: (60, 81),        # C4 - A5
    PartRole.ALTO: (55, 74),           # G3 - D5
    PartRole.TENOR: (48, 69),          # C3 - A4
    PartRole.BARITONE: (45, 64),
    PartRole.BASS: (40, 62),           # E2 - D4
    PartRole.VOCAL_BASS: (28, 55),
    PartRole.VOCAL_PERCUSSION: (35, 50),
}

#: The logo's layers, top to bottom -- amber, coral, rose, violet, blue -- so a song's parts stack up like the
#: Acapella Studio mark: the high voices warm, the low voices cool.
ROLE_COLORS: dict[PartRole, str] = {
    PartRole.LEAD: "#FFC857",
    PartRole.SOPRANO: "#FF8A4C",
    PartRole.ALTO: "#FF5A72",
    PartRole.TENOR: "#E5479E",
    PartRole.BARITONE: "#A35CFF",
    PartRole.BASS: "#5B7CFF",
    PartRole.VOCAL_BASS: "#3FA7FF",
    PartRole.VOCAL_PERCUSSION: "#2EC4B6",
    PartRole.HARMONY: "#8B5CFF",
    PartRole.OTHER: "#7FD3A0",          # an instrument: a soft green, not a grey its notes vanish in
}


class WorkStatus(str, Enum):
    """Where a given part is, in a given section of the song."""

    NOT_STARTED = "not_started"
    RECORDING = "recording"
    RECORDED = "recorded"
    COMPED = "comped"
    TUNED = "tuned"
    MIXED = "mixed"
    APPROVED = "approved"


STATUS_COLORS: dict[WorkStatus, str] = {
    WorkStatus.NOT_STARTED: "#3a3f4b",
    WorkStatus.RECORDING: "#c0392b",
    WorkStatus.RECORDED: "#b7791f",
    WorkStatus.COMPED: "#8e7cc3",
    WorkStatus.TUNED: "#2f80ed",
    WorkStatus.MIXED: "#16a085",
    WorkStatus.APPROVED: "#27ae60",
}

STATUS_LABELS: dict[WorkStatus, str] = {
    WorkStatus.NOT_STARTED: "Not started",
    WorkStatus.RECORDING: "Recording",
    WorkStatus.RECORDED: "Recorded",
    WorkStatus.COMPED: "Comped",
    WorkStatus.TUNED: "Tuned",
    WorkStatus.MIXED: "Mixed",
    WorkStatus.APPROVED: "Approved",
}


class PitchMode(str, Enum):
    OFF = "off"
    SCALE = "scale"      # snap to the song's key/scale
    MIDI = "midi"        # snap to this part's written notes  <- the good one


class QuantizeMode(str, Enum):
    OFF = "off"
    GRID = "grid"        # snap onsets to a rhythmic grid
    MIDI = "midi"        # align onsets to the written part


# --------------------------------------------------------------------------
# Score (what the MIDI file says)
# --------------------------------------------------------------------------
@dataclass
class Note:
    start_beat: float
    end_beat: float
    pitch: int                 # MIDI note number
    velocity: int = 96
    lyric: str = ""
    #: Stable handle so the editor can refer to a note across edits. Scores
    #: saved before this existed simply get fresh ids on load.
    id: str = field(default_factory=lambda: new_id("n"))
    #: Lift: how fast the key was let go (note-off velocity; 64 = no information).
    release_velocity: int = 64
    #: The note's own expression, as played on an MPE controller (or drawn):
    #: {"bend": [[beat offset, semitones]...], "slide": [[offset, 0..1]...],
    #:  "press": [[offset, 0..1]...]}. Empty for an ordinary note.
    expression: dict = field(default_factory=dict)
    #: The chance this note plays on each pass of a looping pattern (the step
    #: sequencer's probability lane). 1 = always; a song part ignores it.
    probability: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end_beat - self.start_beat)


@dataclass
class Marker:
    beat: float
    name: str


@dataclass
class ScorePart:
    """One monophonic line extracted from the imported MIDI."""

    id: str = field(default_factory=lambda: new_id("part"))
    name: str = "Part"
    role: PartRole = PartRole.OTHER
    notes: list[Note] = field(default_factory=list)
    channel: int = 0
    program: int = 0
    source_track: int = 0
    voice_index: int = 0        # which voice this was, when a track held chords
    color: str = "#8B5CFF"
    #: An instrument part plays chords: overlapping notes are kept (only the same
    #: key twice is trimmed). A sung part stays one note at a time.
    polyphonic: bool = False

    def pitch_range(self) -> tuple[int, int]:
        if not self.notes:
            return (60, 60)
        pitches = [n.pitch for n in self.notes]
        return (min(pitches), max(pitches))

    def note_at(self, beat: float) -> Note | None:
        for n in self.notes:
            if n.start_beat - 1e-6 <= beat < n.end_beat:
                return n
        return None

    def notes_between(self, start: float, end: float) -> list[Note]:
        return [n for n in self.notes if n.end_beat > start and n.start_beat < end]

    def end_beat(self) -> float:
        return max((n.end_beat for n in self.notes), default=0.0)


@dataclass
class Score:
    tempo_map: TempoMap = field(default_factory=TempoMap)
    parts: list[ScorePart] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)
    key_root: int = 0            # 0 = C
    key_mode: str = "major"
    source_file: str = ""
    ticks_per_beat: int = 480

    def part_by_id(self, part_id: str) -> ScorePart | None:
        return next((p for p in self.parts if p.id == part_id), None)

    def end_beat(self) -> float:
        return max((p.end_beat() for p in self.parts), default=0.0)


# --------------------------------------------------------------------------
# Effects
# --------------------------------------------------------------------------
@dataclass
class FxSlot:
    id: str = field(default_factory=lambda: new_id("fx"))
    kind: str = "builtin"        # "builtin" | "vst3"
    name: str = "Gain"           # builtin key, or plugin display name
    enabled: bool = True
    params: dict[str, float | str | bool] = field(default_factory=dict)
    plugin_path: str = ""        # vst3 only
    plugin_state: str = ""       # vst3 only: base64 of the plugin's own state
    wet: float = 1.0             # parallel blend, 0..1
    #: vst3 only: knobs learned to MIDI controllers, "channel:cc" -> {"index", "name"}.
    midi_params: dict = field(default_factory=dict)


@dataclass
class FxChain:
    slots: list[FxSlot] = field(default_factory=list)
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    bypassed: bool = False


@dataclass
class Bus:
    id: str = field(default_factory=lambda: new_id("bus"))
    name: str = "Bus"
    fx: FxChain = field(default_factory=FxChain)
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    output: str = "master"
    color: str = "#5a6472"


@dataclass
class TrackGroup:
    """Tracks that move together -- "all backing voices": one fader (a dB offset
    added to each member's own level, which keeps their balance), one mute, one
    solo. Like a VCA: the members' own faders keep working inside it."""

    id: str = field(default_factory=lambda: new_id("grp"))
    name: str = "Group"
    track_ids: list[str] = field(default_factory=list)
    gain_db: float = 0.0
    mute: bool = False
    solo: bool = False
    color: str = "#8a7cff"


@dataclass
class MasterSettings:
    fx: FxChain = field(default_factory=FxChain)
    gain_db: float = 0.0
    #: Mastering targets applied by the final stage on export.
    target_lufs: float = -14.0
    ceiling_dbtp: float = -1.0
    limiter_enabled: bool = True
    normalise_on_export: bool = True


# --------------------------------------------------------------------------
# Correction settings
# --------------------------------------------------------------------------
@dataclass
class CorrectionSettings:
    """Pitch correction for one clip."""

    mode: PitchMode = PitchMode.MIDI
    strength: float = 0.85           # 0 = untouched, 1 = fully on the target
    retune_ms: float = 45.0          # how fast the correction chases a new note
    transition_ms: float = 60.0      # glide time across note boundaries
    vibrato_retain: float = 0.75     # keep this much of the natural vibrato
    drift_correction: float = 1.0    # how hard slow flat/sharp drift is pulled in
    preserve_formants: bool = True
    formant_shift: float = 0.0       # semitones, for tone shaping
    max_shift_semitones: float = 4.0  # refuse to "fix" a genuinely wrong note
    scale_root: int = 0
    scale_type: str = "major"
    #: Take the scale from the song's own key (``Score.key_root`` /
    #: ``Score.key_mode``) instead of the two fields above.
    #:
    #: A separate flag rather than a ``None`` sentinel on ``scale_root``,
    #: because a stored 0/"major" cannot be told apart from an untouched
    #: default: every project ever saved wrote both fields out, and the
    #: Inspector's combo showed "C" whatever key the song was in. An *absent*
    #: flag can be told apart, and takes this default -- the same trick
    #: ``NoteEdit.harmonies`` uses, so no schema bump. So an old project follows
    #: the song key, which for almost all of them is still 0/"major" and
    #: therefore byte-identical audio: ``set_key`` reached no clip, so a song
    #: key other than C major changed nothing and nobody can have been relying
    #: on one. Where the user *had* set a key, the clip now finally uses it.
    scale_follows_song: bool = True
    protect_unvoiced: bool = True
    enabled: bool = False
    #: Legacy per-note storage, kept only so that projects saved before
    #: schema 4 can be read; :meth:`Clip.note_edit` is where these live now.
    note_offsets: dict[str, float] = field(default_factory=dict)
    note_bypass: list[str] = field(default_factory=list)

    def resolved_scale(self, key_root: int, key_mode: str) -> tuple[int, str]:
        """The (root, type) this clip is actually corrected to."""
        if not self.scale_follows_song:
            return int(self.scale_root), str(self.scale_type)
        return int(key_root), str(key_mode)

    def scale_matters(self) -> bool:
        """Does the scale reach the audio at all?

        Only Scale mode asks for a nearest scale degree; MIDI mode snaps to the
        written notes and reads neither field. Worth knowing so that changing
        the song's key is a cache miss for the clips that follow it and for
        nothing else.
        """
        return bool(self.enabled) and self.mode is PitchMode.SCALE


@dataclass
class QuantizeSettings:
    """Timing correction for one clip."""

    mode: QuantizeMode = QuantizeMode.MIDI
    strength: float = 0.7
    grid_division: int = 8           # 8 = eighth notes, when mode is GRID
    swing: float = 0.0
    window_ms: float = 220.0         # how far to look for the matching onset
    max_shift_ms: float = 180.0
    align_note_ends: bool = False    # also stretch note lengths to the score
    protect_transients: bool = True
    enabled: bool = False
    #: Legacy per-note timing, migrated into :attr:`Clip.note_edits` on load.
    note_time_offsets: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Audio content
# --------------------------------------------------------------------------
@dataclass
class Take:
    """An immutable recording on disk. Never edited, only referenced."""

    id: str = field(default_factory=lambda: new_id("take"))
    track_id: str = ""
    section_id: str = ""
    file: str = ""               # relative to <project>/audio
    start_beat: float = 0.0      # where recording began in the song
    duration: float = 0.0        # seconds
    sample_rate: int = 48000
    channels: int = 1
    recorded_at: str = ""
    input_name: str = ""
    name: str = "Take"
    rating: int = 0              # 0..5, for comping decisions
    #: Takes that belong together -- the passes of one loop recording -- share a
    #: folder name, and the take lanes show them as one folder lane, not one
    #: lane per pass. "" for a take on its own.
    folder: str = ""
    #: Seconds of count-in at the start of the file (after the latency): kept as
    #: a handle, but not part of the take as sung -- lanes and "whole take" start
    #: after it. 0 for takes recorded before this existed.
    preroll: float = 0.0
    #: A reversed copy of another take (Reverse clip): the original's id. Reversing
    #: again goes back to the original rather than stacking copies.
    reversed_of: str = ""
    #: Comping marks: a flag ("this one has the good bits") and an optional colour
    #: chosen by hand ("" = the automatic one, comping.source_colours).
    flagged: bool = False
    colour: str = ""
    #: Round-trip latency at record time. Stored per take so that recalibrating
    #: later can re-align old recordings instead of stranding them.
    latency_samples: int = 0
    #: Where the user says notes begin, in seconds into the take. These belong
    #: to the recording rather than to any clip, so that splitting, trimming or
    #: comping a clip cannot lose them.
    note_splits: list[float] = field(default_factory=list)
    #: Boundaries the analyser invented that the user has dissolved.
    note_joins: list[float] = field(default_factory=list)
    #: "take" is singing that belongs in the song. "sound" is audio kept only
    #: because a drum kit plays a slice of it -- a re-dubbed kick, or a take
    #: whose part was deleted -- and never appears in take or comp lists.
    kind: str = "take"

    def has_separations(self) -> bool:
        return bool(self.note_splits or self.note_joins)


@dataclass
class NoteEdit:
    """Everything the user has decided about one sung note, by hand.

    One record per note rather than a dictionary per parameter: a note is the
    thing being edited, and the editor's tools each write one field of it.
    ``None`` means "not set, follow the clip's settings", which is different
    from an explicit zero -- flattening a note's vibrato completely is a real
    decision and has to survive a round trip.

    Notes are keyed by their start time *in the take*, so edits stay attached
    through splitting, trimming and comping.
    """

    #: Semitones up or down, applied exactly -- see :mod:`acapella.dsp.correct`.
    pitch: float = 0.0
    #: Seconds earlier or later.
    time: float = 0.0
    #: Seconds added to the note's length (its end moves, its start stays): the
    #: Pitch editor's stretch. Negative shortens it.
    length: float = 0.0
    #: How much of this note's own vibrato to keep: 0 flat, 1 untouched, 2 more.
    vibrato: float | None = None
    #: How hard to pull out slow drift inside the note: 1 flattens it, 0 leaves
    #: it as sung, below 0 exaggerates it (-1 doubles it).
    drift: float | None = None
    #: Pitch-centre correction, 0..1: how far the note's average pitch is pulled
    #: onto the nearest semitone (after ``pitch``). Melodyne's "pitch centre".
    centre: float | None = None
    #: Semitones of formant (vowel character) shift, pitch unchanged.
    formant: float = 0.0
    #: Level for this note alone.
    gain_db: float = 0.0
    mute: bool = False
    #: Leave this note entirely alone when correcting automatically.
    bypass: bool = False
    #: Extra voices sung from this same note, as semitone offsets. The
    #: recording is one voice; these are copies of it moved in pitch, so a line
    #: sung once can be turned into a chord. Deliberately a list rather than a
    #: single value -- a third *and* a fifth is the whole point.
    harmonies: list[float] = field(default_factory=list)

    def moves_pitch(self) -> bool:
        """Does this need the pitch curve rebuilt?"""
        return (
            abs(self.pitch) > 1e-9
            or self.vibrato is not None
            or self.drift is not None
            or (self.centre is not None and self.centre > 1e-9)
        )

    def moves_time(self) -> bool:
        return abs(self.time) > 1e-9 or abs(self.length) > 1e-9

    def changes_level(self) -> bool:
        return self.mute or abs(self.gain_db) > 1e-9

    def adds_voices(self) -> bool:
        return any(abs(float(s)) > 1e-9 for s in self.harmonies)

    def touched(self) -> bool:
        return (
            self.moves_pitch()
            or self.changes_level()
            or self.moves_time()
            or abs(self.formant) > 1e-9
            or self.bypass
            # Without this a harmonised note is pruned the moment anything
            # calls prune_note_edits(), and the voices vanish silently.
            or self.adds_voices()
        )


@dataclass
class BeatEdit:
    """What has been done to one hit of a beatbox take kept as audio.

    The "processed" way of beatboxing: the recording is the instrument, and a
    hit is moved, silenced or levelled where it lies. Keyed like note edits, by
    the hit's time in the *take*, so trimming or comping the clip keeps them.
    """

    #: Seconds moved by hand, on top of whatever quantizing does.
    time: float = 0.0
    gain_db: float = 0.0
    #: Silenced -- a stray breath between hits, or a double-hit.
    mute: bool = False

    def touched(self) -> bool:
        return self.mute or abs(self.time) > 1e-9 or abs(self.gain_db) > 1e-9


@dataclass
class Clip:
    """A slice of a take, placed on a track, with its processing settings."""

    id: str = field(default_factory=lambda: new_id("clip"))
    track_id: str = ""
    take_id: str = ""
    section_id: str = ""
    start_beat: float = 0.0
    source_start: float = 0.0    # seconds into the take
    source_end: float = 0.0      # seconds into the take (0 = to the end)
    gain_db: float = 0.0
    fade_in: float = 0.005
    fade_out: float = 0.010
    #: "linear" where a clip meets another piece of the same take (they sum
    #: back to the original); "power" where it meets a different performance.
    fade_in_shape: str = "linear"
    fade_out_shape: str = "linear"
    mute: bool = False
    correction: CorrectionSettings = field(default_factory=CorrectionSettings)
    quantize: QuantizeSettings = field(default_factory=QuantizeSettings)
    #: Hand edits, keyed by the note's start time in the take.
    note_edits: dict[str, NoteEdit] = field(default_factory=dict)
    #: Beatboxing kept as audio: per-hit edits, keyed the same way.
    beat_edits: dict[str, BeatEdit] = field(default_factory=dict)
    #: How firmly the hits are pulled onto the grid: 0 as played, 1 exactly on
    #: it. Applied when the clip is rendered, never written into the audio.
    beat_quantize: float = 0.0
    beat_division: int = 16
    beat_swing: float = 0.0
    name: str = ""
    #: Aligned to another take (dsp/align): [[take time, where it should sound], ...]
    #: in the clip's own seconds, how far to go (0 as sung .. 1 exactly), and which
    #: clip it was aligned to. Applied through the timing warp, never into the audio.
    align_anchors: list = field(default_factory=list)
    align_strength: float = 1.0
    align_reference: str = ""
    #: Breaths turned down, faded or removed: start (s, clip time, "%.3f") ->
    #: {"start", "end", "gain_db"} (gain_db <= -90 removes it).
    breath_edits: dict = field(default_factory=dict)
    #: Audio follows tempo (core/warp.py): pinned to beats, stretched (pitch kept)
    #: when the tempo changes. On by default for recordings, off for one-shots.
    follow_tempo: bool = False
    #: The tempo it was recorded at: the speed it plays unstretched.
    source_bpm: float = 0.0
    #: Warp markers: [[seconds into the take, beat]] -- that moment of the audio
    #: sits on that beat (counted from the take's second 0 at source_bpm).
    warp_markers: list = field(default_factory=list)

    # -- beatboxing kept as audio -----------------------------------------
    def beat_edit(self, key: str) -> BeatEdit:
        return self.beat_edits.setdefault(key, BeatEdit())

    def prune_beat_edits(self) -> None:
        for key in [k for k, e in self.beat_edits.items() if not e.touched()]:
            del self.beat_edits[key]

    def has_beat_work(self) -> bool:
        """Is anything being done to this take's hits?"""
        return bool(self.beat_quantize > 1e-9 or any(
            e.touched() for e in self.beat_edits.values()
        ))

    def source_duration(self, take_duration: float) -> float:
        end = self.source_end if self.source_end > 0 else take_duration
        return max(0.0, min(end, take_duration) - self.source_start)

    # -- per-note edits ----------------------------------------------------
    def note_edit(self, key: str) -> NoteEdit:
        """The record for one note, created empty on first use."""
        return self.note_edits.setdefault(key, NoteEdit())

    def prune_note_edits(self) -> None:
        """Forget records that no longer say anything."""
        for key in [k for k, e in self.note_edits.items() if not e.touched()]:
            del self.note_edits[key]

    def has_pitch_edits(self) -> bool:
        return any(e.moves_pitch() for e in self.note_edits.values())

    def has_time_edits(self) -> bool:
        return bool(getattr(self, "align_anchors", None)) or any(
            e.moves_time() for e in self.note_edits.values())

    def has_level_edits(self) -> bool:
        return bool(getattr(self, "breath_edits", None)) or any(
            e.changes_level() for e in self.note_edits.values())

    def has_formant_edits(self) -> bool:
        return any(abs(e.formant) > 1e-9 for e in self.note_edits.values())

    def has_harmonies(self) -> bool:
        return any(e.adds_voices() for e in self.note_edits.values())

    def harmony_intervals(self) -> list[float]:
        """Every distinct offset asked for, so each is rendered once.

        A third on twenty notes is one extra pass over the clip, not twenty.
        """
        found = {
            round(float(s), 3)
            for edit in self.note_edits.values()
            for s in edit.harmonies
            if abs(float(s)) > 1e-9
        }
        return sorted(found)


# --------------------------------------------------------------------------
# Beat box
# --------------------------------------------------------------------------
@dataclass
class DrumHit:
    """One hit in a pattern.

    ``beat`` is where it was *performed*, in beats from the pattern's start --
    not where it lands after quantizing. The grid is applied when the pattern is
    heard and drawn, so division, swing and strength can all change after the
    take without beatboxing it again. A hit painted by hand is just a hit
    performed exactly on its line.
    """

    beat: float
    lane: str = "kick"
    velocity: float = 1.0
    id: str = field(default_factory=lambda: new_id("hit"))
    #: The chance this hit plays on each pass of the loop. 1 = always.
    probability: float = 1.0
    #: Semitones from the lane sound's own pitch (a hummed bass line's notes). 0 = as sampled.
    pitch: float = 0.0
    #: How long it sounds, in beats. 0 = the sound's own length (a drum rings out).
    length: float = 0.0
    #: How sure the beatbox transcriber was that this hit is this sound, 0..1.
    #: Under 0.5 the Beat Box marks it for a second look; 1 = painted, or checked.
    confidence: float = 1.0


@dataclass
class DrumLane:
    """One row of a drum pattern: one of the singer's sounds.

    Older patterns have no lanes of their own and use the four built-in drums
    (``dsp.drums.LANES``). A transcribed beatbox take has as many as it had
    sounds -- three kinds of kick, an inward snare, a hummed bass line.
    """

    id: str = field(default_factory=lambda: new_id("lane"))
    name: str = "Sound"
    #: What it is closest to (kick, snare, hat, open_hat, clap, rim, click, bass,
    #: tone): orders the kit, colours the row and picks the built-in drum it falls
    #: back to when it has no sample of its own.
    category: str = "snare"
    #: A pitched lane (a hummed bass) shows and edits each hit's note.
    pitched: bool = False


@dataclass
class DrumSound:
    """One drum of a kit, played from a slice of a recording.

    A reference into a take rather than a copy of its audio: the take is
    already on disk and never rewritten, so a kit costs nothing to save and a
    sound can be re-cut later without recording it again.
    """

    lane: str
    take_id: str
    #: Seconds into the take -- latency included, as the file was written.
    start: float
    end: float
    #: The sound's level against the loudest sound of the take it came from, in
    #: dB: a whispered hat stays a whisper at full velocity.
    gain_db: float = 0.0
    #: Cleaned up for playback: rumble and room noise taken out, the tail faded
    #: where the sound ends, the attack kept whole. Off plays the slice as cut,
    #: as every sound did before transcription chose samples (so older songs
    #: sound as they did).
    polish: bool = False
    #: The slice's own pitch as a MIDI number (0 = unpitched), so a hit's
    #: ``pitch`` can be played by retuning it.
    base_pitch: float = 0.0


@dataclass
class Pattern:
    """A drum loop, defined once and placed any number of times.

    FL Studio's model taken literally: the playlist holds *instances* of a
    pattern, so editing the pattern changes every place it has been painted.
    """

    id: str = field(default_factory=lambda: new_id("pat"))
    name: str = "Pattern"
    bars: int = 1
    beats_per_bar: float = 4.0
    #: Quantizing, with QuantizeSettings' meanings: 16 is sixteenth notes.
    grid_division: int = 16
    strength: float = 1.0
    swing: float = 0.0
    hits: list[DrumHit] = field(default_factory=list)
    color: str = "#d98f4a"
    #: The beatbox recording this came from, if any -- kept so it can be
    #: detected again with different settings instead of performed again.
    source_take_id: str = ""
    #: The singer's own sounds, one per drum at most. A drum with none plays
    #: the built-in synthesised hit, so an empty kit still makes a beat.
    sounds: list[DrumSound] = field(default_factory=list)
    #: "drums" (hits on the Beat Box lanes, painted on beat tracks) or "notes": a
    #: melody, bass line or chord part for an instrument track, edited in the
    #: piano roll and played by whichever instrument track it is painted on.
    #: Older songs have only drum patterns and default to "drums".
    kind: str = "drums"
    #: A "notes" pattern's notes, in beats from the pattern's start.
    notes: list[Note] = field(default_factory=list)
    #: The piano roll reads a part's role; a pattern has none of its own.
    role: PartRole = PartRole.OTHER
    #: A length in beats that is not a whole number of bars (a step-sequencer
    #: pattern of 8 or 12 sixteenths). 0 = ``bars`` bars, as every older pattern.
    length: float = 0.0
    #: The step sequencer's per-row mix, by row key (a pitch as text, or "*" for
    #: every note): {"gain": 0..1.5, "mute": bool, "solo": bool}. Applied where the
    #: pattern is played (dsp/patterns.py), so the notes themselves are untouched.
    row_mix: dict = field(default_factory=dict)
    #: Set by the step sequencer when a row of *another* pattern in the same rack
    #: is soloed and none of this one's is: the whole pattern sits out.
    solo_elsewhere: bool = False
    #: The singer's own sounds, as rows. Empty = the four built-in drums.
    lanes: list[DrumLane] = field(default_factory=list)
    #: Beats that are not written on the pattern's grid: {beat index from the
    #: pattern's start: steps per beat}. 3 = eighth-note triplets, 6 = sixteenth
    #: triplets, 8 = 32nds -- a fill inside a straight groove.
    beat_grids: dict[int, int] = field(default_factory=dict)
    #: The tempo the beatboxing was performed at, when it was transcribed (0 =
    #: drawn by hand). Shown so the song can be set to it.
    performed_bpm: float = 0.0

    @property
    def polyphonic(self) -> bool:
        """A melodic pattern holds chords; see core/score_edit."""
        return self.kind in ("notes", "kit")

    @property
    def length_beats(self) -> float:
        if self.length and self.length > 0:
            return float(self.length)
        return max(1, int(self.bars)) * float(self.beats_per_bar)

    def end_beat(self) -> float:
        return self.length_beats

    def pitch_range(self) -> tuple[int, int]:
        if not self.notes:
            return (60, 60)
        pitches = [n.pitch for n in self.notes]
        return (min(pitches), max(pitches))

    def lane_ids(self) -> list[str]:
        """The rows of a drum pattern, top to bottom."""
        if self.lanes:
            return [lane.id for lane in self.lanes]
        from ..dsp.drums import LANES

        return list(LANES)

    def lane(self, lane_id: str) -> DrumLane | None:
        return next((lane for lane in self.lanes if lane.id == lane_id), None)

    def lane_name(self, lane_id: str) -> str:
        found = self.lane(lane_id)
        if found is not None:
            return found.name
        from ..dsp.drums import LABELS

        return LABELS.get(lane_id, lane_id)

    def lane_category(self, lane_id: str) -> str:
        found = self.lane(lane_id)
        return found.category if found is not None else lane_id

    def sound_for(self, lane: str) -> DrumSound | None:
        return next((s for s in self.sounds if s.lane == lane), None)

    def set_sound(self, sound: DrumSound) -> None:
        self.sounds = [s for s in self.sounds if s.lane != sound.lane] + [sound]


@dataclass
class PatternClip:
    """One placement of a pattern in the playlist."""

    id: str = field(default_factory=lambda: new_id("pclip"))
    track_id: str = ""
    pattern_id: str = ""
    start_beat: float = 0.0
    #: How long this placement runs. Longer than the pattern repeats it --
    #: dragging a clip's end out loops the pattern -- and shorter cuts it off.
    length_beats: float = 4.0
    mute: bool = False

    @property
    def end_beat(self) -> float:
        return self.start_beat + max(0.0, self.length_beats)


@dataclass
class RackRow:
    """One row of the step sequencer: a sound, and the steps that play it.

    ``kind`` says where its notes live:

    * ``"kit"`` -- a drum of the built-in beatbox kit, as a note at its GM pitch
      (``dsp/patterns.KIT_PITCH``) in the rack's kit pattern on a beat track;
    * ``"pad"`` -- one pad of a sampler (or any) instrument track, as notes at the
      pad's MIDI note in that track's pattern;
    * ``"instrument"`` -- an instrument track; every note in its pattern is this
      row's, and a step's pitch can differ from ``pitch`` (the pitch lane).
    """

    id: str = field(default_factory=lambda: new_id("row"))
    kind: str = "kit"
    track_id: str = ""
    pitch: int = 36
    name: str = ""
    #: Step size as notes to a whole note (16 = sixteenths); 0 = the rack's.
    division: int = 0
    #: Steps before this row repeats; 0 = the whole pattern. Shorter rows loop
    #: inside the pattern (a 3-step hat over 16 steps), written out as notes.
    steps: int = 0
    mute: bool = False
    solo: bool = False
    volume: float = 1.0


@dataclass
class Rack:
    """A step-sequencer pattern, FL's Channel Rack page: rows of sounds by steps.

    It owns one ordinary :class:`Pattern` per track it plays (``members``: track id
    -> pattern id), and those patterns hold the notes. So the piano roll edits the
    same notes the grid shows, the renderer and the live engine play them as they
    play any pattern, and dropping the rack into the song paints one pattern clip
    on each of those tracks.
    """

    id: str = field(default_factory=lambda: new_id("rack"))
    name: str = "Pattern"
    steps: int = 16
    division: int = 16
    swing: float = 0.0
    color: str = "#d98f4a"
    rows: list[RackRow] = field(default_factory=list)
    members: dict[str, str] = field(default_factory=dict)


@dataclass
class AutomationPoint:
    beat: float
    value: float


#: What can be automated, as (lowest, highest, neutral). Volume is a dB offset
#: on top of the fader, so the fader keeps working as a trim; pan replaces the
#: pan knob wherever the lane has points.
class _AutomationParams(dict):
    """What a track can automate -> (low, high, neutral).

    The fixed ones (volume, pan) are entries; any other parameter is named by its key
    and resolved on the fly:

    - ``send:<bus id>``                      a send's level, dB
    - ``fx:<slot id>:<effect>:<param>``      a built-in effect's parameter (its own range)
    - ``plugin:<instance id>:<index>``       a plug-in's parameter, 0..1

    so every ``param in AUTOMATION_PARAMS`` / ``AUTOMATION_PARAMS[param]`` in the app
    works for all of them unchanged.
    """

    def _resolve(self, key):
        if not isinstance(key, str):
            return None
        if key.startswith("send:") and len(key) > 5:
            return (-60.0, 6.0, -6.0)
        if key.startswith("plugin:") and key.count(":") == 2:
            return (0.0, 1.0, 0.5)
        if key.startswith("fx:") and key.count(":") == 3:
            _fx, _slot, effect, param = key.split(":")
            try:
                from ..fx import builtins as bi

                spec = bi.get(effect) if hasattr(bi, "get") else bi.BUILTINS.get(effect)
                for p in getattr(spec, "params", []) or []:
                    if getattr(p, "key", "") == param and getattr(p, "unit", "") != "file":
                        low, high = float(p.minimum), float(p.maximum)
                        return (low, high, float(getattr(p, "default", low)))
            except Exception:  # noqa: BLE001
                return None
        return None

    def __contains__(self, key):
        return dict.__contains__(self, key) or self._resolve(key) is not None

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        found = self._resolve(key)
        if found is None:
            raise KeyError(key)
        return found

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


AUTOMATION_PARAMS: dict[str, tuple[float, float, float]] = _AutomationParams({
    "volume": (-40.0, 12.0, 0.0),
    "pan": (-1.0, 1.0, 0.0),
})


@dataclass
class SamplerSlice:
    """One slice of the sampler's sound (seconds into its file), and how it plays."""
    start: float = 0.0
    end: float = 0.0
    fade_in: float = 0.002
    fade_out: float = 0.010
    gain_db: float = 0.0
    reverse: bool = False
    #: Slices in the same group (1..8) cut each other off: an open hi-hat and a
    #: closed one, or a vocal chop that should not pile up. 0 = none.
    choke: int = 0
    id: str = field(default_factory=lambda: new_id("slice"))


@dataclass
class SamplerSettings:
    """Acapella Studio's built-in sampler/slicer (acapella/dsp/sampler.py, and its C++ twin
    engine/server/StrataSampler.h). The sound is a file in <project>/audio.

    * ``classic``: plays the sound chromatically from ``root``, held as long as the
      note (ADSR), repitched like tape or with its pitch kept per key (``pitch_mode``);
    * ``oneshot``: any note fires the whole sound at its own pitch, to the end;
    * ``slice``: cut into slices (``slice_by`` onsets or the beat grid); slice i is
      note ``pad_base + i`` (36 = C2, the usual drum-pad layout), each fired to its end.
    """
    file: str = ""
    name: str = ""
    mode: str = "classic"            # "classic" | "oneshot" | "slice"
    root: int = 60
    pitch_mode: str = "repitch"      # "repitch" | "preserve"
    #: The region of the file classic and one-shot play (seconds; end 0 = to the end).
    start: float = 0.0
    end: float = 0.0
    fade_in: float = 0.002
    fade_out: float = 0.010
    gain_db: float = 0.0
    reverse: bool = False
    choke: int = 0
    attack: float = 0.002
    decay: float = 0.0
    sustain: float = 1.0
    release: float = 0.06
    slices: list[SamplerSlice] = field(default_factory=list)
    slice_by: str = "onsets"         # "onsets" | "grid"
    grid_beats: float = 0.5
    pad_base: int = 36
    #: Slices held like notes (ADSR) instead of fired to their end.
    gate_slices: bool = False


@dataclass
class InstrumentSlot:
    """What an instrument part plays its notes through.

    ``synth`` is Acapella Studio's built-in synth (acapella/dsp/synth.py; ``preset`` picks
    its sound). ``vst3`` is a VST3 instrument, with its saved state. ``sampler``
    is the built-in sampler/slicer, set up by ``sampler``.
    """
    kind: str = "synth"            # "synth" | "vst3" | "sampler"
    preset: str = "soft"
    plugin_path: str = ""
    plugin_name: str = ""
    plugin_state: str = ""         # base64 of the plugin's own state
    #: This plug-in's own MPE switch: True / False, or None to follow its track's
    #: (Track.mpe). MPE: each note on its own channel with its own bend, slide and
    #: press; off: plain MIDI on one channel, the newest note's bend merged in.
    mpe: bool | None = None
    #: Knobs learned to MIDI controllers: "channel:cc" -> {"index": parameter, "name": ...}.
    midi_params: dict = field(default_factory=dict)
    sampler: SamplerSettings = field(default_factory=SamplerSettings)
    #: This plug-in instance's own id: its window, its live copy in the audio server
    #: and its saved state are all keyed on it, so two tracks with the same plug-in
    #: never share anything. Given on load to songs that predate it ("inst-<track id>").
    id: str = ""


@dataclass
class Send:
    """A copy of a part's sound fed to a bus, alongside wherever its output goes.

    The usual use is a shared reverb or delay: one "return" bus with the effect
    at 100 % wet, and each part sending as much as it wants into it.

    Post-fader (the default) sends what the part plays: after its effects, fader,
    pan and automation, so turning the part down turns its reverb down too.
    Pre-fader sends the part's sound after its effects but before the fader,
    centred, at the send's own level -- the fader, pan and the rehearsal level do
    not touch it. Either way a muted part sends nothing.
    """
    target: str = ""               # bus id
    level_db: float = -6.0
    pre_fader: bool = False
    enabled: bool = True


#: A track name that says beatboxing: "Vocal percussion", "Beatbox", "VP", "Drums".
_PERCUSSION_NAME = __import__("re").compile(r"\bvp\b|beat\s*box|percussion|drum", __import__("re").I)


def looks_like_percussion(name: str) -> bool:
    return bool(_PERCUSSION_NAME.search(name or ""))


def track_type(track) -> str:
    """What a vocal track is for: "percussion" (beatboxing: Beat Box and Steps) or "singing" (Notes and
    Pitch). Instrument tracks answer "instrument". A beat track is always percussion; a recorded vocal
    track is percussion when its role is vocal percussion."""
    kind = getattr(track, "kind", "voice")
    if kind == "instrument":
        return "instrument"
    if kind == "beat" or getattr(track, "role", None) == PartRole.VOCAL_PERCUSSION:
        return "percussion"
    return "singing"


@dataclass
class Track:
    id: str = field(default_factory=lambda: new_id("trk"))
    name: str = "Track"
    role: PartRole = PartRole.OTHER
    part_id: str = ""            # the ScorePart this track sings
    color: str = "#8B5CFF"
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False
    armed: bool = False
    #: Freeze: the track rendered to this stereo file (in the project's audio
    #: folder), played instead of its instrument and effects. "" = live.
    frozen_file: str = ""
    #: An overdub track: the track it layers over (REC MODE Overdub records here,
    #: directly under that track, and reuses it for later overdubs). "" otherwise.
    overdub_of: str = ""
    #: Which takes the take lanes show: "all", "flagged" or a minimum star rating
    #: as a digit ("3" = three stars and up).
    take_filter: str = "all"
    monitor: bool = False
    input_channel: int = 0       # 0-based channel on the interface
    #: Record from the project's default input (Audio settings) rather than
    #: ``input_channel``. One mic for everything is how most people work;
    #: a part can still be broken out to its own input.
    use_default_input: bool = True
    output: str = "master"       # bus id, or "master"
    fx: FxChain = field(default_factory=FxChain)
    height: int = 64             # UI row height (84 before schema 7: 2 1/2 parts fitted a laptop)
    frozen: bool = False
    #: Play this part's written notes as a reference tone to sing against.
    guide_enabled: bool = True
    guide_gain_db: float = 0.0   # trim relative to the master guide level
    #: Crossfade between the written part and what has been recorded over it.
    #: 0 = the MIDI only, 1 = the recording only, anything between hears both.
    #: Only has an effect where a recording actually exists.
    source_blend: float = 1.0
    #: Automation lanes, keyed by parameter name (see AUTOMATION_PARAMS).
    automation: dict[str, list[AutomationPoint]] = field(default_factory=dict)
    #: Which lane the arrangement is showing over the clips ("" = none).
    automation_view: str = ""
    #: Show every take as its own lane under the part, for comping.
    show_takes: bool = False
    #: "voice" sings into takes and clips; "beat" holds painted drum patterns;
    #: "instrument" plays its part's notes through :attr:`instrument`.
    #: One track type with a kind, rather than two classes, so that every
    #: part-level control -- mute, solo, level, pan, effects, output -- works on
    #: both without being written twice.
    kind: str = "voice"
    #: Only used when ``kind == "instrument"``. Older songs have none and get the
    #: default (the built-in synth), which is never heard on a voice track.
    instrument: InstrumentSlot = field(default_factory=InstrumentSlot)
    #: Sends to buses (shared reverbs, delays); older songs have none.
    sends: list[Send] = field(default_factory=list)
    #: The MIDI keyboard an instrument track plays from: a device name, or "" for
    #: the keyboard chosen in Audio > MIDI keyboard (itself "" = any connected one).
    midi_input: str = ""
    #: The track's MPE default for its instrument (each plug-in can override it).
    mpe: bool = False


@dataclass
class Section:
    """A named span of the song: verse, chorus, bridge, tag."""

    id: str = field(default_factory=lambda: new_id("sec"))
    name: str = "Section"
    start_beat: float = 0.0
    end_beat: float = 0.0
    color: str = "#3c4557"
    notes: str = ""
    #: Why section detection drew it here and named it so ("same tune as bars
    #: 1-24, new words"). Shown as the Sections list tooltip; "" for sections a
    #: person made.
    why: str = ""

    def contains(self, beat: float) -> bool:
        return self.start_beat - 1e-6 <= beat < self.end_beat


@dataclass
class PartProgress:
    """One cell of the section x part workflow board."""

    status: WorkStatus = WorkStatus.NOT_STARTED
    notes: str = ""
    updated: str = ""


# --------------------------------------------------------------------------
# Project
# --------------------------------------------------------------------------
@dataclass
class ProjectSettings:
    #: What the song is, in the writer's own words: given to the co-writer (Claude).
    song_brief: str = ""
    sample_rate: int = 48000
    block_size: int = 256
    input_device: str = ""
    output_device: str = ""
    host_api: str = ""
    exclusive_mode: bool = True
    #: "auto" trusts the driver's own ADC/DAC timestamps, which needs no cable
    #: and is right for almost every interface. "manual" uses the numbers below,
    #: measured by the loopback calibration wizard.
    latency_mode: str = "auto"
    input_latency_samples: int = 0     # measured by the calibration wizard
    output_latency_samples: int = 0
    #: The sample rate the two figures above were measured at. A sample count is
    #: only meaningful at one rate, and the rate genuinely moves underneath a
    #: stored calibration -- devices.negotiate() follows the interface's own
    #: control panel -- so without this, 528 samples measured as 11 ms at 48 kHz
    #: silently became 2.75 ms at 192 kHz and every overdub landed 8 ms late.
    #: 0 means unknown: a project saved before this was recorded, which is read
    #: as "measured at whatever rate the project is at now", the old behaviour.
    latency_samples_rate: int = 0
    click_enabled: bool = False
    click_gain_db: float = -8.0
    count_in_bars: int = 2
    #: The METRONOME group's Count-in box. Off, Record starts on the downbeat.
    count_in_enabled: bool = True
    #: Loop-recording an instrument into a pattern: merge with the notes there
    #: (overdub) instead of replacing what each pass covers.
    pattern_record_overdub: bool = False
    #: What a new recording does to what is already on the track, over the
    #: stretch it records: "new" (a new take plays; the old ones wait in the take
    #: lanes), "replace" (the old material there is removed) or "overdub" (both
    #: play). For instrument tracks: "overdub" merges notes, otherwise the notes
    #: in the range played are replaced. The transport's REC MODE box.
    record_mode: str = "new"
    #: The punch range (the red markers on the ruler): with it on, Record plays
    #: the count-in bars before punch-in and records only from punch-in to
    #: punch-out, stopping by itself. Shift+P toggles it.
    punch_enabled: bool = False
    #: Moving a clip over a neighbour on its track crossfades the overlap
    #: (equal power), instead of the later clip simply cutting in.
    auto_crossfade: bool = True
    #: Practice judging: "strict" (+-25 cents), "normal" (+-40) or "relaxed" (+-50).
    practice_level: str = "normal"
    punch_in_beat: float = 0.0
    punch_out_beat: float = 0.0
    #: Input quantize for those takes, as a grid division (16 = 1/16); 0 is off.
    pattern_record_quantize: int = 0
    monitor_gain_db: float = 0.0
    monitor_enabled: bool = False
    #: 1: the click and Monitor start off. A song saved before that carries the old default (on), which
    #: nobody chose, so Session._read switches both off once.
    hearing_defaults: int = 1
    loop_enabled: bool = False
    #: "song" plays from the playhead to the end; "loop" repeats the section
    #: being worked on, FL Studio's pattern/song switch. What Space does.
    play_mode: str = "song"
    loop_start_beat: float = 0.0
    loop_end_beat: float = 0.0
    guide_tones_enabled: bool = True    # play the written parts as reference tones
    guide_gain_db: float = -12.0
    #: "auto"  - a part's guide falls silent wherever it has been recorded,
    #:           so the MIDI is replaced by the real voice as you go
    #: "always"- keep the guide sounding even under recorded audio
    guide_mode: str = "auto"
    #: The input every part records from unless it is broken out to its own.
    default_input_channel: int = 0
    #: How loud the parts you are *not* recording are while you rehearse and
    #: record, 0..1. Monitoring only -- an export always has everything.
    others_level: float = 1.0


@dataclass
class Project:
    schema_version: int = SCHEMA_VERSION
    name: str = "Untitled Song"
    created: str = ""
    modified: str = ""
    score: Score = field(default_factory=Score)
    tracks: list[Track] = field(default_factory=list)
    buses: list[Bus] = field(default_factory=list)
    #: Track groups (VCA-style): see TrackGroup.
    groups: list[TrackGroup] = field(default_factory=list)
    master: MasterSettings = field(default_factory=MasterSettings)
    sections: list[Section] = field(default_factory=list)
    takes: list[Take] = field(default_factory=list)
    clips: list[Clip] = field(default_factory=list)
    #: Drum patterns, each defined once, and every place one has been painted.
    patterns: list[Pattern] = field(default_factory=list)
    pattern_clips: list[PatternClip] = field(default_factory=list)
    #: Step-sequencer patterns (see Rack); their notes live in ``patterns``.
    racks: list[Rack] = field(default_factory=list)
    #: progress[section_id][track_id]
    progress: dict[str, dict[str, PartProgress]] = field(default_factory=dict)
    settings: ProjectSettings = field(default_factory=ProjectSettings)

    # -- lookups -----------------------------------------------------------
    def track_by_id(self, tid: str) -> Track | None:
        return next((t for t in self.tracks if t.id == tid), None)

    def bus_by_id(self, bid: str) -> Bus | None:
        return next((b for b in self.buses if b.id == bid), None)

    def take_by_id(self, tid: str) -> Take | None:
        return next((t for t in self.takes if t.id == tid), None)

    def clip_by_id(self, cid: str) -> Clip | None:
        return next((c for c in self.clips if c.id == cid), None)

    def section_by_id(self, sid: str) -> Section | None:
        return next((s for s in self.sections if s.id == sid), None)

    def clips_on(self, track_id: str) -> list[Clip]:
        return sorted(
            (c for c in self.clips if c.track_id == track_id),
            key=lambda c: c.start_beat,
        )

    def pattern_by_id(self, pid: str) -> Pattern | None:
        return next((p for p in self.patterns if p.id == pid), None)

    def rack_by_id(self, rid: str) -> Rack | None:
        return next((r for r in self.racks if r.id == rid), None)

    def pattern_clip_by_id(self, cid: str) -> PatternClip | None:
        return next((c for c in self.pattern_clips if c.id == cid), None)

    def pattern_clips_on(self, track_id: str) -> list[PatternClip]:
        return sorted(
            (c for c in self.pattern_clips if c.track_id == track_id),
            key=lambda c: c.start_beat,
        )

    def takes_for(self, track_id: str, section_id: str | None = None,
                  include_sounds: bool = False) -> list[Take]:
        return [
            t for t in self.takes
            if t.track_id == track_id and (section_id is None or t.section_id == section_id)
            and (include_sounds or t.kind != "sound")
        ]

    def takes_used_by_kits(self) -> set[str]:
        return {s.take_id for p in self.patterns for s in p.sounds}

    def section_at(self, beat: float) -> Section | None:
        return next((s for s in self.ordered_sections() if s.contains(beat)), None)

    def ordered_sections(self) -> list[Section]:
        return sorted(self.sections, key=lambda s: s.start_beat)

    def part_for_track(self, track: Track) -> ScorePart | None:
        return self.score.part_by_id(track.part_id) if track.part_id else None

    # -- workflow board ----------------------------------------------------
    def status_of(self, section_id: str, track_id: str) -> PartProgress:
        return self.progress.setdefault(section_id, {}).setdefault(track_id, PartProgress())

    def set_status(self, section_id: str, track_id: str, status: WorkStatus) -> None:
        import datetime as _dt

        cell = self.status_of(section_id, track_id)
        cell.status = status
        cell.updated = _dt.datetime.now().isoformat(timespec="seconds")

    # -- derived -----------------------------------------------------------
    def any_solo(self) -> bool:
        return any(t.solo for t in self.tracks)

    def audible(self, track: Track) -> bool:
        return (not track.mute) and (track.solo or not self.any_solo())

    def clip_end_beat(self, clip: Clip) -> float:
        """Where a clip stops, in beats, given its source length in seconds."""
        take = self.take_by_id(clip.take_id)
        if take is None:
            return clip.start_beat
        if getattr(clip, "follow_tempo", False):
            from .warp import end_beat

            return end_beat(clip, clip.source_start + clip.source_duration(take.duration))
        tm = self.score.tempo_map
        start_time = tm.beat_to_time(clip.start_beat)
        return tm.time_to_beat(start_time + clip.source_duration(take.duration))

    def end_beat(self) -> float:
        ends = [self.score.end_beat()]
        ends += [s.end_beat for s in self.sections]
        ends += [self.clip_end_beat(c) for c in self.clips]
        # Without this a song made only of drums would be zero beats long, and
        # nothing would render or play.
        ends += [c.end_beat for c in self.pattern_clips]
        return max(ends + [0.0])
