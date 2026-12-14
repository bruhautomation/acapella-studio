"""Pitch, voicing, onsets and note segmentation for a monophonic vocal take.

Analysis runs at a reduced sample rate: pYIN's cost is dominated by the frame
length in samples, and nothing about a sung note needs 192 kHz to be measured.
The results are returned on a time axis in seconds, so the caller can apply
them at whatever rate the audio actually lives at.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

#: Bumped whenever the shape of a stored analysis changes. It is part of the
#: cache key, so results pickled by an older build are ignored rather than
#: restored without the fields the current code expects.
ANALYSIS_VERSION = 3

ANALYSIS_SR = 22050
HOP = 128                       # 5.8 ms at 22050 Hz
FRAME = 1024

#: Sensible search range for a human voice, in Hz (E1 .. C7-ish).
FMIN = 55.0
FMAX = 1200.0

#: Energy above this is "bright" for the purpose of finding sibilants.
SIBILANT_HZ = 4000.0
#: ...and this much of the energy has to be up there. Measured on sung
#: material: an "s" sits near 0.99, a breath near 0.62 and a vowel near 0.004,
#: so this has room either side without being near any of them.
SIBILANT_BRIGHTNESS = 0.80
#: Below this share of the clip's own loudness it is silence, not a sibilant.
SIBILANT_FLOOR = 0.05
#: Sibilants shorter than this are clicks and mouth noise, not consonants.
SIBILANT_MIN_SECONDS = 0.03


def hz_to_midi(hz: np.ndarray | float) -> np.ndarray | float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 69.0 + 12.0 * np.log2(np.asarray(hz, dtype=float) / 440.0)


def midi_to_hz(midi: np.ndarray | float) -> np.ndarray | float:
    return 440.0 * np.power(2.0, (np.asarray(midi, dtype=float) - 69.0) / 12.0)


@dataclass
class F0Track:
    """Fundamental frequency over time."""

    times: np.ndarray            # seconds, evenly spaced
    f0: np.ndarray               # Hz; NaN where unvoiced
    voiced: np.ndarray           # bool
    probability: np.ndarray      # 0..1
    hop_seconds: float
    duration: float

    @property
    def midi(self) -> np.ndarray:
        return np.asarray(hz_to_midi(self.f0), dtype=float)

    def voiced_fraction(self) -> float:
        return float(np.mean(self.voiced)) if self.voiced.size else 0.0

    def at(self, seconds: np.ndarray | float) -> np.ndarray:
        """Sample the (gap-filled) f0 curve at arbitrary times."""
        filled = fill_gaps(self.f0)
        return np.interp(np.asarray(seconds, dtype=float), self.times, filled)

    def median_hz(self) -> float:
        v = self.f0[self.voiced]
        return float(np.median(v)) if v.size else 0.0


@dataclass
class DetectedNote:
    """A sung note as the analyser heard it."""

    start: float                 # seconds
    end: float
    midi: float                  # median pitch, fractional
    confidence: float = 1.0
    cents_error: float = 0.0     # how far the median sat from the nearest semitone

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def nearest_semitone(self) -> int:
        return int(round(self.midi))


@dataclass
class ClipAnalysis:
    """Everything the correction stages need to know about one clip's audio."""

    sample_rate: int
    duration: float
    f0: F0Track
    onsets: np.ndarray = field(default_factory=lambda: np.zeros(0))
    notes: list[DetectedNote] = field(default_factory=list)
    rms_db: float = -120.0
    #: Loudness per frame, on the same time axis as :attr:`f0`. A note is drawn
    #: from this -- its own shape rather than an identical box -- and it is what
    #: a levelling pass or a sibilance detector would measure.
    level: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Unpitched, bright stretches -- the "s" and "sh" sounds -- as (start,
    #: end) in the same time base as the notes. They are deliberately not
    #: notes: a note exists where the pitch track is voiced, and a sibilant is
    #: what sits between two of them.
    sibilants: list[tuple[float, float]] = field(default_factory=list)
    #: Where clip-local time zero sits in the take, in seconds. Analysis runs
    #: once per take and is sliced for each clip, so a note keeps the same
    #: identity however the clip around it is split, trimmed or comped.
    origin: float = 0.0


def empty_analysis(sample_rate: int) -> ClipAnalysis:
    return ClipAnalysis(
        sample_rate, 0.0,
        F0Track(np.zeros(0), np.zeros(0), np.zeros(0, bool), np.zeros(0), 0.0, 0.0),
    )


def slice_analysis(whole: ClipAnalysis, start: float, end: float) -> ClipAnalysis:
    """The part of a take's analysis that one clip covers, in clip-local time.

    Notes that straddle the edges are kept with their true start and end
    (which may fall outside the clip), because that is what keeps their
    identity stable; everything downstream clamps to the clip anyway.
    """
    track = whole.f0
    duration = max(0.0, end - start)
    level = np.zeros(0)
    if track.times.size:
        pad = max(track.hop_seconds, 1e-3)
        lo = int(np.searchsorted(track.times, start - pad))
        hi = int(np.searchsorted(track.times, end + pad))
        source = np.asarray(whole.level, dtype=float)
        level = source[lo:hi] if source.size >= hi else np.zeros(0)
        f0 = F0Track(
            times=track.times[lo:hi] - start,
            f0=track.f0[lo:hi],
            voiced=track.voiced[lo:hi],
            probability=track.probability[lo:hi],
            hop_seconds=track.hop_seconds,
            duration=duration,
        )
    else:
        f0 = empty_analysis(whole.sample_rate).f0

    notes = [
        DetectedNote(n.start - start, n.end - start, n.midi, n.confidence, n.cents_error)
        for n in whole.notes
        if n.end > start and n.start < end
    ]
    onsets = np.asarray(whole.onsets, dtype=float)
    onsets = onsets[(onsets >= start) & (onsets < end)] - start
    # Sibilants keep their true edges too, for the same reason the notes do:
    # `sibilant_key_for` names a span by its start in take time, so clamping the
    # start to the clip edge renamed every "s" the clip was trimmed into and
    # orphaned the de-ess stored against it -- stored perfectly, changing no
    # audio. `apply_note_gain` and `span_level` both clamp, so edges outside the
    # clip are safe downstream.
    sibilants = [
        (lo - start, hi - start)
        for lo, hi in getattr(whole, "sibilants", [])
        if hi > start and lo < end
    ]
    return ClipAnalysis(
        sample_rate=whole.sample_rate,
        duration=duration,
        f0=f0,
        onsets=onsets,
        notes=notes,
        rms_db=whole.rms_db,
        level=level,
        sibilants=sibilants,
        origin=whole.origin + start,
    )


def fill_gaps(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate across NaNs so curves stay continuous."""
    v = np.asarray(values, dtype=float).copy()
    bad = ~np.isfinite(v)
    if bad.all():
        return np.zeros_like(v)
    if bad.any():
        idx = np.arange(v.size)
        v[bad] = np.interp(idx[bad], idx[~bad], v[~bad])
    return v


def _resample(y: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    if sr == target_sr:
        return y, sr
    import librosa

    return librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq"), target_sr


def analyze_f0(
    y: np.ndarray,
    sr: int,
    fmin: float = FMIN,
    fmax: float = FMAX,
    hop: int = HOP,
) -> F0Track:
    """Run pYIN and return the pitch track on the *original* time axis."""
    import librosa

    duration = len(y) / float(sr)
    mono = np.asarray(y, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)

    small, small_sr = _resample(mono, sr, ANALYSIS_SR)
    if small.size < FRAME:
        small = np.pad(small, (0, FRAME - small.size))

    f0, voiced, prob = librosa.pyin(
        small,
        fmin=fmin,
        fmax=fmax,
        sr=small_sr,
        frame_length=FRAME,
        hop_length=hop,
        fill_na=np.nan,
        center=True,
    )
    times = librosa.times_like(f0, sr=small_sr, hop_length=hop)
    return F0Track(
        times=np.asarray(times, dtype=float),
        f0=np.asarray(f0, dtype=float),
        voiced=np.asarray(voiced, dtype=bool),
        probability=np.asarray(prob, dtype=float),
        hop_seconds=hop / float(small_sr),
        duration=duration,
    )


#: A new note has to show a dip in level, not merely a change in brightness.
#: Vibrato sweeps a voice's harmonics across its formants, so the level wobbles
#: once per cycle; taking those for onsets machine-gunned a strongly sung note
#: into one fragment per swing. Measured on a sung vowel, a vibrato swing dips
#: about 1 dB and a real re-articulation 14 dB or more, so this sits clear of
#: both.
ONSET_DIP_DB = 3.0


def _rms_envelope(y: np.ndarray, hop: int, frame: int) -> np.ndarray:
    """Level per analysis frame, from a running sum so it stays O(n)."""
    if y.size < frame:
        return np.asarray([float(np.sqrt(np.mean(np.square(y))))] if y.size else [0.0])
    cumulative = np.concatenate([[0.0], np.cumsum(np.square(np.asarray(y, dtype=float)))])
    starts = np.arange(0, y.size - frame + 1, hop)
    return np.sqrt((cumulative[starts + frame] - cumulative[starts]) / frame)


def _rms_frames(
    y: np.ndarray, sr: int, hop: int = HOP, frame: int = FRAME
) -> tuple[np.ndarray, np.ndarray]:
    """The level envelope together with the time each of its frames sits on.

    Frame i spans samples [i*hop, i*hop+frame), so it is centred on
    i*hop + frame/2 -- *not* on i*hop. Reading it without that half-frame means
    reading the envelope FRAME/2 = 512 samples = 23.2 ms late at ANALYSIS_SR,
    which is how :func:`_articulated` came to search for a note's attack dip in
    a window sitting inside the new note instead of in the gap before it: every
    onset of "la la la" on one pitch was discarded and the five notes came back
    as one. Both callers read the envelope through here so that the two
    framings cannot drift apart again.
    """
    rms = _rms_envelope(y, hop, frame)
    if rms.size == 0:
        return rms, np.zeros(0)
    if rms.size == 1 and y.size < frame:
        # The degenerate branch of _rms_envelope measures the whole short
        # buffer in one go, so its one "frame" is centred on the buffer's middle.
        return rms, np.asarray([y.size / (2.0 * float(sr))])
    return rms, (np.arange(rms.size) * hop + frame / 2.0) / float(sr)


def _articulated(times: np.ndarray, y: np.ndarray, sr: int) -> np.ndarray:
    """Keep only the onsets where the singer actually restarted the note.

    See :data:`ONSET_DIP_DB`. A slur to a new pitch has no dip either, but that
    is caught by the pitch test in :func:`segment_notes`, so nothing is lost by
    being strict here.
    """
    if times.size == 0:
        return times
    rms, frame_times = _rms_frames(y, sr)
    if rms.size < 3:
        return times

    hop_seconds = HOP / float(sr)
    # Where frame 0 sits, so an onset time converts to the frame that actually
    # covers it rather than to one half a frame later.
    first_frame = float(frame_times[0])
    near = max(1, int(round(0.04 / hop_seconds)))
    wide = max(near + 1, int(round(0.20 / hop_seconds)))
    kept: list[float] = []

    def window(centre: int, half: int) -> np.ndarray:
        """``rms`` around ``centre``. Clamped at both ends: subtracting the
        frame centre can make ``centre`` negative for an onset in the first
        23 ms, and a negative slice bound would count back from the far end."""
        return rms[max(0, centre - half): max(0, centre + half + 1)]

    for t in times:
        i = int(round((float(t) - first_frame) / hop_seconds))
        lowest = window(i, near)
        around = window(i, wide)
        if lowest.size == 0 or around.size == 0:
            continue
        reference = float(np.median(around))
        if reference <= 1e-9:
            continue
        dip = 20.0 * np.log10(max(float(lowest.min()), 1e-9) / reference)
        if dip <= -ONSET_DIP_DB:
            kept.append(float(t))
    return np.asarray(kept, dtype=float)


def detect_onsets(y: np.ndarray, sr: int, sensitivity: float = 0.5) -> np.ndarray:
    """Onset times in seconds. Tuned for sung syllables, not drum hits."""
    import librosa

    mono = np.asarray(y, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    small, small_sr = _resample(mono, sr, ANALYSIS_SR)

    envelope = librosa.onset.onset_strength(
        y=small, sr=small_sr, hop_length=HOP, aggregate=np.median
    )
    delta = float(np.clip(0.9 - sensitivity, 0.05, 0.9)) * 0.25
    frames = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=small_sr,
        hop_length=HOP,
        backtrack=True,
        delta=delta,
        wait=int(0.045 * small_sr / HOP),
    )
    times = librosa.frames_to_time(frames, sr=small_sr, hop_length=HOP)
    return _articulated(times, small, small_sr)


#: Vibrato runs at roughly 5-6 Hz, so a note has only really changed pitch if
#: it stays changed for longer than one cycle of it.
VIBRATO_WINDOW_MS = 200.0

#: How far back to look for "the pitch this note has been sitting at". It has
#: to span several vibrato cycles: a reference shorter than one cycle rides the
#: wobble itself, which made the same vibrato split a note at one pitch and not
#: at another.
CENTRE_WINDOW_MS = 350.0


def vibrato_free(midi: np.ndarray, hop_seconds: float) -> np.ndarray:
    """The pitch curve with the vibrato averaged out of it.

    Used to decide where notes end. Judging that on the raw curve treats each
    swing of a vibrato as a new note: a held note sung with an ordinary
    +/-0.75 semitone vibrato came back as a dozen 90 ms fragments, and each
    fragment was then tuned to whatever semitone it happened to sit on.

    A running median over about one cycle, rather than a smoothing window:
    the median of an oscillation is its centre, and unlike an average it
    leaves a real change of note as a step instead of a ramp -- which is
    precisely what deciding note boundaries needs. A weighted average wide
    enough to cancel 5.5 Hz would have to span two cycles, and would smear
    the very boundaries it is being used to find.
    """
    values = fill_gaps(np.asarray(midi, dtype=float))
    width = max(1, int(round((VIBRATO_WINDOW_MS / 1000.0) / max(hop_seconds, 1e-6))))
    if width % 2 == 0:
        width += 1                       # odd, so the window stays centred
    if width < 3 or values.size < width:
        return values
    half = width // 2
    padded = np.pad(values, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=1)


def segment_notes(
    track: F0Track,
    onsets: np.ndarray | None = None,
    min_duration: float = 0.055,
    split_semitones: float = 0.75,
) -> list[DetectedNote]:
    """Cut the pitch track into notes.

    A note ends when the singer stops (unvoiced), when the pitch settles more
    than ``split_semitones`` away from the note's running median, or at a
    detected onset -- which is what catches a repeated note on the same pitch.
    """
    if track.f0.size == 0:
        return []

    midi = track.midi
    voiced = track.voiced & np.isfinite(midi)
    steady = vibrato_free(midi, track.hop_seconds)
    centre_frames = max(12, int(round(
        CENTRE_WINDOW_MS / 1000.0 / max(track.hop_seconds, 1e-6)
    )))
    onset_times = np.asarray(onsets if onsets is not None else [], dtype=float)

    notes: list[DetectedNote] = []
    start_i: int | None = None
    values: list[float] = []
    probs: list[float] = []
    centres: list[float] = []

    def flush(end_i: int) -> None:
        nonlocal start_i, values, probs, centres
        if start_i is None or not values:
            start_i, values, probs, centres = None, [], [], []
            return
        start_t = float(track.times[start_i])
        end_t = float(track.times[min(end_i, track.times.size - 1)])
        if end_t - start_t >= min_duration:
            median = float(np.median(values))
            notes.append(
                DetectedNote(
                    start=start_t,
                    end=end_t,
                    midi=median,
                    confidence=float(np.mean(probs)) if probs else 0.0,
                    cents_error=(median - round(median)) * 100.0,
                )
            )
        start_i, values, probs, centres = None, [], [], []

    for i in range(midi.size):
        if not voiced[i]:
            flush(i)
            continue

        at_onset = (
            onset_times.size > 0
            and start_i is not None
            and np.any(np.abs(onset_times - track.times[i]) < track.hop_seconds * 0.5)
            and (track.times[i] - track.times[start_i]) > min_duration
        )
        drifted = (
            start_i is not None
            and len(centres) > 3
            and abs(steady[i] - float(np.median(centres[-centre_frames:]))) > split_semitones
        )
        if at_onset or drifted:
            flush(i)

        if start_i is None:
            start_i = i
            values, probs, centres = [], [], []
        values.append(float(midi[i]))
        centres.append(float(steady[i]))
        probs.append(float(track.probability[i]))

    flush(midi.size - 1)
    return notes


#: How close a separation has to be to a boundary to count as that boundary.
SEPARATION_TOLERANCE = 0.04


def note_over(track: F0Track, start: float, end: float) -> DetectedNote:
    """Measure one note over a span of the pitch track."""
    lo = int(np.searchsorted(track.times, start))
    hi = max(lo + 1, int(np.searchsorted(track.times, end)))
    midi = np.asarray(track.midi, dtype=float)[lo:hi]
    voiced = np.asarray(track.voiced, dtype=bool)[lo:hi]
    usable = midi[np.isfinite(midi) & voiced] if voiced.size else midi[np.isfinite(midi)]
    if usable.size == 0:
        usable = midi[np.isfinite(midi)]
    centre = float(np.median(usable)) if usable.size else 0.0
    probs = np.asarray(track.probability, dtype=float)[lo:hi]
    return DetectedNote(
        start=float(start),
        end=float(end),
        midi=centre,
        confidence=float(np.mean(probs)) if probs.size else 0.0,
        cents_error=(centre - round(centre)) * 100.0,
    )


def span_level(analysis: ClipAnalysis, start: float, end: float) -> float:
    """How loud a stretch is, from the analysis's own loudness envelope.

    Zero when there is no envelope (an analysis from an older build) or the
    stretch falls outside it, which the callers read as "nothing to measure".
    """
    level = np.asarray(getattr(analysis, "level", np.zeros(0)), dtype=float)
    times = analysis.f0.times
    if level.size == 0 or times.size == 0:
        return 0.0
    lo = int(np.searchsorted(times, start))
    hi = int(np.searchsorted(times, end))
    hi = min(max(hi, lo + 1), level.size)
    if lo >= level.size or hi <= lo:
        return 0.0
    return float(np.mean(level[lo:hi]))


def note_level(analysis: ClipAnalysis, note: DetectedNote) -> float:
    """How loud one note is."""
    return span_level(analysis, note.start, note.end)


def resegment(
    analysis: ClipAnalysis,
    splits=None,
    joins=None,
    tolerance: float = SEPARATION_TOLERANCE,
) -> ClipAnalysis:
    """Apply the user's own note boundaries on top of the analyser's guess.

    ``joins`` dissolve a boundary the analyser invented; ``splits`` add one it
    missed. Both are times into the same audio the analysis covers. Each
    resulting note is re-measured from the pitch track, so a note split in two
    reports the pitch of each half rather than inheriting an average of both.
    """
    notes = list(analysis.notes)
    splits = [float(p) for p in (splits or [])]
    joins = [float(p) for p in (joins or [])]
    if not notes or not (splits or joins):
        return analysis

    # Joins first: dissolving a boundary only makes notes longer, so a split
    # asked for inside the merged note still lands where it was put.
    for point in sorted(joins):
        for i in range(len(notes) - 1):
            boundary = (notes[i].end + notes[i + 1].start) / 2.0
            if abs(boundary - point) <= tolerance:
                notes[i:i + 2] = [
                    note_over(analysis.f0, notes[i].start, notes[i + 1].end)
                ]
                break

    for point in sorted(splits):
        for i, note in enumerate(notes):
            if note.start + tolerance < point < note.end - tolerance:
                notes[i:i + 1] = [
                    note_over(analysis.f0, note.start, point),
                    note_over(analysis.f0, point, note.end),
                ]
                break

    return replace(analysis, notes=notes)


def level_envelope(y: np.ndarray, sr: int, times: np.ndarray) -> np.ndarray:
    """Loudness per frame, sampled onto ``times``.

    Interpolated onto the pitch track's own axis rather than trusting two
    framings to agree: the two are measured from different resamplings, and an
    off-by-one frame would lean every note's drawn shape to one side.
    """
    times = np.asarray(times, dtype=float)
    if times.size == 0:
        return np.zeros(0)
    small, small_sr = _resample(np.asarray(y, dtype=np.float32), sr, ANALYSIS_SR)
    rms, frame_times = _rms_frames(small, small_sr)
    if rms.size == 0:
        return np.zeros(times.size)
    return np.interp(times, frame_times, rms)


def brightness_curve(y: np.ndarray, sr: int, times: np.ndarray) -> np.ndarray:
    """Share of the energy above :data:`SIBILANT_HZ`, per analysis frame.

    A real measurement rather than a reuse of the loudness envelope, because
    loudness cannot tell an "s" from a breath -- a loud breath outweighs a
    quiet sibilant -- while brightness parts them with room to spare.
    """
    times = np.asarray(times, dtype=float)
    if times.size == 0 or y.size < 64:
        return np.zeros(times.size)

    small, small_sr = _resample(np.asarray(y, dtype=np.float32), sr, ANALYSIS_SR)
    window = max(64, int(0.025 * small_sr))
    step = max(1, HOP)
    if small.size < window:
        # Less than one brightness window of audio (25 ms; the `y.size < 64`
        # guard above is only 0.33 ms of it at 192 kHz). `starts` would collapse
        # to [0] rather than to nothing, and the taper would then be multiplied
        # by a short slice -- a numpy broadcast error out of analyse_take for a
        # take truncated by a crash. Everything else here answers "nothing".
        return np.zeros(times.size)
    starts = np.arange(0, max(1, small.size - window + 1), step)
    if starts.size == 0:
        return np.zeros(times.size)

    taper = np.hanning(window)
    freqs = np.fft.rfftfreq(window, 1.0 / small_sr)
    high = freqs > SIBILANT_HZ
    values = np.empty(starts.size, dtype=float)
    for i, begin in enumerate(starts):
        spectrum = np.abs(np.fft.rfft(small[begin:begin + window] * taper))
        total = float(spectrum.sum())
        values[i] = float(spectrum[high].sum()) / total if total > 1e-9 else 0.0

    frame_times = (starts + window / 2.0) / float(small_sr)
    return np.interp(times, frame_times, values)


def find_sibilants(
    track: F0Track,
    level: np.ndarray,
    bright: np.ndarray,
    min_seconds: float = SIBILANT_MIN_SECONDS,
) -> list[tuple[float, float]]:
    """Unpitched, bright stretches: the consonants worth de-essing.

    Silence is excluded by level, which is the only thing level is good for
    here; what actually separates a sibilant from a breath is brightness.
    """
    times = np.asarray(track.times, dtype=float)
    if times.size == 0 or bright.size != times.size:
        return []
    loud_enough = np.zeros(times.size, dtype=bool)
    if level.size == times.size:
        ceiling = float(np.max(level)) if level.size else 0.0
        if ceiling > 1e-9:
            loud_enough = level > ceiling * SIBILANT_FLOOR

    hissing = (~np.asarray(track.voiced, dtype=bool)) & (bright > SIBILANT_BRIGHTNESS)
    hissing &= loud_enough

    spans: list[tuple[float, float]] = []
    start: float | None = None
    for i, on in enumerate(hissing):
        if on and start is None:
            start = float(times[i])
        elif not on and start is not None:
            end = float(times[i])
            if end - start >= min_seconds:
                spans.append((start, end))
            start = None
    if start is not None:
        end = float(times[-1])
        if end - start >= min_seconds:
            spans.append((start, end))
    return spans


def analyze(y: np.ndarray, sr: int, sensitivity: float = 0.5) -> ClipAnalysis:
    """Full analysis pass for one clip."""
    mono = np.asarray(y, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)

    f0 = analyze_f0(mono, sr)
    onsets = detect_onsets(mono, sr, sensitivity)
    notes = segment_notes(f0, onsets)
    level = level_envelope(mono, sr, f0.times)
    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    return ClipAnalysis(
        sample_rate=sr,
        duration=len(mono) / float(sr),
        f0=f0,
        onsets=onsets,
        notes=notes,
        rms_db=20.0 * np.log10(max(rms, 1e-9)),
        level=level,
        sibilants=find_sibilants(f0, level, brightness_curve(mono, sr, f0.times)),
    )
