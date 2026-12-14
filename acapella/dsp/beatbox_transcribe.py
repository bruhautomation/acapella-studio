"""Transcribing a beatbox performance: every sound, where it falls, how hard, at what pitch.

:mod:`beatbox` sorts hits into four fixed drums with three rules. A real
performance has more than four sounds -- a kick with a hummed bass under it, an
inward snare, a rimshot click, three kinds of hat -- and the singer's sounds are
their own, so no fixed list fits everybody. This module does not ask "which of
four drums is it?" but "which of the *singer's* sounds is it?":

1. **Find every hit**, including the ones sung *over* something still sounding:
   a "t" on top of a hummed bass barely moves the overall level, so hits are
   also looked for in the top of the spectrum on its own.
2. **Describe each hit** by what it *added*: the spectrum of its attack with
   whatever was already ringing taken away, how it decays, whether it is pitched.
3. **Group hits that sound alike** into sounds, as many as there are, and give
   each a suggested name ("Kick", "Snare 2", "Bass") that the singer can change.
4. **Choose a sample per sound** from the best performance of it: typical of the
   group, loud, clean before and after.
5. **Find the time**: the tempo the singer actually performed at (which need not
   be the song's), where beat one is, the swing, and beat by beat whether the
   rhythm is straight sixteenths, triplets or a 32nd-note fill.

Velocity is measured *within* a sound -- a soft snare against the loudest snare
-- and the balance between sounds is kept separately as each sound's gain, so a
quiet hat stays a quiet hat at full velocity.

Like :mod:`beatbox`, nothing here knows about projects. It takes audio and
seconds and hands back plain records.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import beatbox

# --------------------------------------------------------------------------
# Finding hits
# --------------------------------------------------------------------------
#: Hits sung over a held sound are looked for above this frequency, where a hum
#: has little energy and a "t" or a "k" has most of its own.
HIGH_BAND_HZ = 2500.0
#: A high-band rise this close to a full-band onset is the same hit.
MERGE_SECONDS = 0.045
#: A high-band hit must reach within this of the loudest high-band moment.
HIGH_FLOOR_DB = -38.0
#: Above the harmonics of a hummed bass: where a sound's noise is measured.
NOISE_BAND_HZ = 1500.0

#: The attack window a hit is described by, and the stretch before it that
#: counts as "already sounding".
ATTACK_SECONDS = 0.035
BEFORE_SECONDS = 0.025
#: Mel bands of the description.
MEL_BANDS = 32
#: The hit is over when it falls this far below its own peak.
TAIL_DB = 32.0
#: ...or at this long, whichever comes first.
MAX_SOUND_SECONDS = 1.2

# --------------------------------------------------------------------------
# Pitch
# --------------------------------------------------------------------------
PITCH_FRAME_SECONDS = 0.04
PITCH_LOW_HZ = 45.0
PITCH_HIGH_HZ = 700.0
#: A frame is voiced when its normalised autocorrelation peak reaches this.
VOICED_CORRELATION = 0.5
#: A sound is pitched when this share of its body is voiced and it lasts this long.
PITCHED_SHARE = 0.55
PITCHED_MIN_SECONDS = 0.09

# --------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------
#: Where the grouping tree is cut (Ward distance over :func:`vectors`). Tuned on
#: real takes: lower splits one sound by how hard it was hit, higher merges a
#: "k" snare into a "pf" snare.
GROUP_DISTANCE = 2.6
#: A pitched sound shorter than this that falls by more than TAIL_FALL_DB from
#: its start to its end is a drum ringing out, not a hummed note.
TAIL_MAX_SECONDS = 0.3
TAIL_FALL_DB = 15.0
#: A pitched scrap shorter than this, running straight into a longer note, is
#: that note's start garbled by the drum hit on it.
ATTACK_NOTE_SECONDS = 0.14
#: A sound heard only once and this far under the loudest hit is a stray.
STRAY_DB = 32.0
#: The most sounds one take is split into. Past this, the closest are merged.
MAX_SOUNDS = 16


@dataclass
class SoundHit:
    """One hit of a transcription."""

    time: float                   # seconds into the audio
    end: float                    # where it stopped sounding (or the next hit began)
    sound: int = 0                # index into Transcription.sounds
    velocity: float = 1.0         # 0..1, against the loudest hit of the *same* sound
    level_db: float = 0.0         # attack level, dBFS
    confidence: float = 1.0       # how typical of its sound it is, 0..1
    pitch_hz: float = 0.0         # 0 = unpitched
    beat: float = 0.0             # performed position in beats on the transcription's grid
    #: The description it was grouped by (attack shape + a few numbers).
    vector: np.ndarray | None = field(default=None, repr=False)
    #: For naming: share of attack energy below 200 Hz, centroid, decay seconds.
    low_share: float = 0.0
    centroid: float = 0.0
    decay: float = 0.0
    overlaps: bool = False        # sung over something already sounding
    high_share: float = 0.0       # share of attack energy above HIGH_BAND_HZ
    voiced: float = 0.0           # share of the body that is periodic
    shape: np.ndarray | None = field(default=None, repr=False)   # attack spectrum, dB under its peak
    noise_decay: float = 0.0      # seconds the noisy part takes to fall 20 dB
    tone: bool = False            # a note of the hummed line, not a drum hit

    @property
    def length(self) -> float:
        return max(0.0, self.end - self.time)


@dataclass
class Sound:
    """One of the singer's sounds: the hits that are it, and the sample that plays it."""

    index: int
    name: str
    category: str                 # kick / snare / hat / open_hat / click / bass / tone / ...
    hits: list[int] = field(default_factory=list)
    #: The sample, in seconds into the audio.
    sample: tuple[float, float] = (0.0, 0.0)
    pitched: bool = False
    base_hz: float = 0.0          # the sample's own pitch
    #: How loud this sound sits against the loudest sound, in dB (<= 0).
    gain_db: float = 0.0
    #: Mean feature vector, for matching later takes to these sounds.
    centre: np.ndarray | None = field(default=None, repr=False)


@dataclass
class Timing:
    """How the performance sits in time."""

    bpm: float
    #: Seconds into the audio of beat 0 (the first downbeat; may be before 0).
    origin: float
    beats_per_bar: float = 4.0
    #: The song's own tempo was used (it was performed to the click).
    from_song: bool = False
    swing: float = 0.0
    #: Steps per beat where a beat is not straight sixteenths: {beat index: 3, 6 or 8}.
    beat_grids: dict[int, int] = field(default_factory=dict)
    #: How well the chosen grid explains the hits: rms distance to the nearest
    #: line, as a share of a sixteenth. Under ~0.25 is tight.
    error: float = 0.0
    #: The tracked beats, in seconds; beat k of the result is beat_times[k + beat_offset].
    beat_times: np.ndarray | None = field(default=None, repr=False)
    beat_offset: float = 0.0
    #: The pattern's grid: 16 (sixteenths), or 8 for a groove of swung eighths
    #: with no real sixteenths in it, whose ``swing`` is then a share of an eighth.
    division: int = 16


@dataclass
class Transcription:
    hits: list[SoundHit]
    sounds: list[Sound]
    timing: Timing | None
    duration: float
    sample_rate: int

    def hits_of(self, sound: int) -> list[SoundHit]:
        return [h for h in self.hits if h.sound == sound]


# --------------------------------------------------------------------------
# Stage 1: where the hits are
# --------------------------------------------------------------------------
def _highpass(mono: np.ndarray, sample_rate: int, cutoff: float) -> np.ndarray:
    nyquist = sample_rate / 2.0
    if cutoff >= nyquist * 0.95 or mono.size < 64:
        return np.zeros_like(mono)
    sos = butter(4, cutoff / nyquist, btype="highpass", output="sos")
    return sosfiltfilt(sos, mono)


def find_hits(audio, sample_rate: int, at_take_start: bool = True) -> np.ndarray:
    """Every onset, in seconds: the level rises :func:`beatbox.find_onsets` hears,
    plus hits that only stand out in the top of the spectrum -- a hat or a click
    sung over a hummed bass, which moves the overall level by a decibel or two."""
    mono = beatbox._mono(audio)
    if mono.size == 0:
        return np.zeros(0)
    found = list(beatbox.find_onsets(mono, sample_rate, at_take_start))

    high = _highpass(mono, sample_rate, HIGH_BAND_HZ)
    envelope, hop = beatbox._envelope_db(high, sample_rate)
    if envelope.size >= 3:
        floor = float(envelope.max()) + HIGH_FLOOR_DB
        lookback = max(1, int(round(beatbox.LOOKBACK_SECONDS / beatbox.HOP_SECONDS)))
        gap = max(1, int(round(beatbox.MIN_GAP_SECONDS / beatbox.HOP_SECONDS)))
        last = -gap
        i = lookback
        while i < envelope.size:
            before = float(envelope[i - lookback:i].min())
            if envelope[i] >= floor and envelope[i] - before >= beatbox.RISE_DB + 3.0 and i - last >= gap:
                peak = i
                while peak + 1 < envelope.size and envelope[peak + 1] >= envelope[peak]:
                    peak += 1
                at = beatbox._attack_sample(high, sample_rate, i, hop) / sample_rate
                if not any(abs(at - f) < MERGE_SECONDS for f in found):
                    found.append(at)
                last = peak
                i = peak + 1
                continue
            i += 1
    return np.asarray(sorted(found), dtype=float)


# --------------------------------------------------------------------------
# Stage 2: what each hit is
# --------------------------------------------------------------------------
_MEL_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _mel_matrix(sample_rate: int, n_fft: int) -> np.ndarray:
    key = (sample_rate, n_fft)
    if key not in _MEL_CACHE:
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
        top = min(16000.0, sample_rate / 2.0)

        def mel(f):
            return 2595.0 * np.log10(1.0 + f / 700.0)

        def hz(m):
            return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

        edges = hz(np.linspace(mel(40.0), mel(top), MEL_BANDS + 2))
        bank = np.zeros((MEL_BANDS, freqs.size))
        for b in range(MEL_BANDS):
            lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
            up = (freqs - lo) / max(mid - lo, 1e-9)
            down = (hi - freqs) / max(hi - mid, 1e-9)
            bank[b] = np.clip(np.minimum(up, down), 0.0, None)
        bank /= np.maximum(bank.sum(axis=1, keepdims=True), 1e-12)
        _MEL_CACHE[key] = bank
    return _MEL_CACHE[key]


def _power(segment: np.ndarray, n_fft: int) -> np.ndarray:
    if segment.size == 0:
        return np.zeros(n_fft // 2 + 1)
    padded = np.zeros(n_fft)
    take = segment[:n_fft]
    padded[:take.size] = take * np.hanning(take.size)
    return np.square(np.abs(np.fft.rfft(padded)))


def _pitch(segment: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """(median f0 in Hz, voiced share) of a stretch, by normalised autocorrelation."""
    frame = int(PITCH_FRAME_SECONDS * sample_rate)
    if segment.size < frame:
        return 0.0, 0.0
    lo = max(2, int(sample_rate / PITCH_HIGH_HZ))
    hi = min(frame - 1, int(sample_rate / PITCH_LOW_HZ))
    if hi <= lo + 2:
        return 0.0, 0.0
    f0s, frames = [], 0
    for start in range(0, segment.size - frame + 1, frame // 2):
        x = segment[start:start + frame]
        x = x - x.mean()
        energy = float(np.dot(x, x))
        if energy <= 1e-12:
            continue
        frames += 1
        spectrum = np.fft.rfft(x, 2 * frame)
        acf = np.fft.irfft(np.abs(spectrum) ** 2)[:frame] / energy
        window = acf[lo:hi]
        top = float(window.max())
        if top >= VOICED_CORRELATION:
            # The shortest lag that is nearly as good as the best: the
            # fundamental, not a multiple of its period an octave down.
            k = int(np.nonzero(window >= 0.9 * top)[0][0])
            while k + 1 < window.size and window[k + 1] > window[k]:
                k += 1
            lag = float(lo + k)
            if 0 < k < window.size - 1:          # parabolic refinement
                a, b, c = window[k - 1], window[k], window[k + 1]
                curve = a - 2.0 * b + c
                if curve < -1e-12:
                    lag += float(np.clip(0.5 * (a - c) / curve, -0.5, 0.5))
            f0s.append(sample_rate / lag)
    if frames == 0:
        return 0.0, 0.0
    share = len(f0s) / frames
    return (float(np.median(f0s)) if f0s else 0.0), share


def describe(audio, sample_rate: int, onsets) -> list[SoundHit]:
    """Measure every hit: the shape of what it added, its decay, level and pitch."""
    mono = beatbox._mono(audio)
    duration = mono.size / float(sample_rate)
    n_fft = 1 << int(np.ceil(np.log2(max(64, ATTACK_SECONDS * sample_rate))))
    bank = _mel_matrix(sample_rate, n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    envelope, hop = beatbox._envelope_db(mono, sample_rate)
    # The noisy part of a sound, without the hum a beatboxer often carries
    # under it: what rings above the voice's harmonics.
    noise_env, _hop = beatbox._envelope_db(_highpass(mono, sample_rate, NOISE_BAND_HZ), sample_rate)
    onsets = [float(t) for t in onsets]

    hits: list[SoundHit] = []
    for index, start in enumerate(onsets):
        following = onsets[index + 1] if index + 1 < len(onsets) else duration
        a = int(start * sample_rate)
        attack = mono[a:a + int(ATTACK_SECONDS * sample_rate)]
        b0 = max(0, a - int((BEFORE_SECONDS + 0.003) * sample_rate))
        before = mono[b0:max(b0, a - int(0.003 * sample_rate))]

        p_attack = _power(attack, n_fft)
        p_before = _power(before, n_fft) * (attack.size / max(before.size, 1)) if before.size else 0.0
        added = np.maximum(p_attack - p_before, p_attack * 0.02)
        mel = bank @ added
        mel_db = 10.0 * np.log10(np.maximum(mel, 1e-14))
        shape = np.clip(mel_db - mel_db.max(), -45.0, 0.0)

        total = float(added.sum()) or 1e-14
        low_share = float(added[freqs < 200.0].sum() / total)
        centroid = float((freqs * added).sum() / total)

        # How long it sounds: to TAIL_DB under its peak, the next hit, or the cap.
        level_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(np.square(attack)))) if attack.size else 0.0, 1e-9))
        end = min(following, start + MAX_SOUND_SECONDS, duration)
        decay = end - start
        if envelope.size:
            i0 = min(envelope.size - 1, int(start / beatbox.HOP_SECONDS))
            i1 = min(envelope.size, max(i0 + 1, int(end / beatbox.HOP_SECONDS)))
            local = envelope[i0:i1]
            if local.size:
                top = int(np.argmax(local[: max(1, int(0.06 / beatbox.HOP_SECONDS))]))
                peak = float(local[top])
                fallen = np.nonzero(local[top:] < peak - TAIL_DB)[0]
                if fallen.size:
                    end = min(end, start + (top + fallen[0]) * beatbox.HOP_SECONDS + beatbox.FRAME_SECONDS)
                twenty = np.nonzero(local[top:] < peak - 20.0)[0]
                decay = (twenty[0] if twenty.size else local.size - top) * beatbox.HOP_SECONDS

        noise_decay = 0.0
        if noise_env.size:
            i0 = min(noise_env.size - 1, int(start / beatbox.HOP_SECONDS))
            i1 = min(noise_env.size, max(i0 + 1, int(min(following, start + MAX_SOUND_SECONDS) / beatbox.HOP_SECONDS)))
            local = noise_env[i0:i1]
            if local.size:
                top = int(np.argmax(local[: max(1, int(0.05 / beatbox.HOP_SECONDS))]))
                fallen = np.nonzero(local[top:] < local[top] - 20.0)[0]
                noise_decay = (fallen[0] if fallen.size else local.size - top) * beatbox.HOP_SECONDS

        body = mono[a + int(0.02 * sample_rate): int(end * sample_rate)]
        f0, voiced = _pitch(body, sample_rate)
        pitched = f0 > 0 and voiced >= PITCHED_SHARE and (end - start) >= PITCHED_MIN_SECONDS
        prior = 20.0 * np.log10(max(float(np.sqrt(np.mean(np.square(before)))) if before.size else 0.0, 1e-9))

        hits.append(SoundHit(
            time=start, end=max(end, start + 0.01), level_db=level_db,
            pitch_hz=f0 if pitched else 0.0,
            low_share=low_share, centroid=centroid, decay=float(decay),
            overlaps=prior > level_db - 14.0,
            high_share=float(added[freqs >= HIGH_BAND_HZ].sum() / total),
            voiced=float(voiced if f0 > 0 else 0.0), shape=shape,
            noise_decay=float(noise_decay),
        ))
    return hits


#: A second rise this soon after a hit, with nothing new up top, is the same
#: sound swelling -- the hum after a "b" -- not a new hit.
SWELL_SECONDS = 0.11
SWELL_HIGH_SHARE = 0.08


def merge_swells(hits: list[SoundHit]) -> list[SoundHit]:
    """Fold a "b" and the hum that grows out of it into one hit.

    A beatboxed kick-and-bass is one gesture: a lip burst, then a hum. The level
    rises twice, 60-100 ms apart, and counting both would put a ghost kick on
    the next 32nd. The second rise is folded in when it comes quickly, adds
    nothing in the top of the spectrum, and the first hit had real low end.
    """
    out: list[SoundHit] = []
    for hit in hits:
        if out:
            prev = out[-1]
            if (hit.time - prev.time < SWELL_SECONDS and hit.high_share < SWELL_HIGH_SHARE
                    and prev.low_share >= 0.25 and hit.level_db <= prev.level_db + 3.0):
                prev.end = max(prev.end, hit.end)
                if hit.pitch_hz > 0:
                    prev.pitch_hz, prev.voiced = hit.pitch_hz, max(prev.voiced, hit.voiced)
                prev.decay = max(prev.decay, hit.end - prev.time if hit.voiced > 0.5 else prev.decay)
                continue
        out.append(hit)
    return out


#: How much each part of a hit's description counts when grouping.
SHAPE_WEIGHT = 1.0
RING_WEIGHT = 1.2
LOW_WEIGHT = 1.4
HIGH_WEIGHT = 1.0


def vectors(hits: list[SoundHit]) -> None:
    """The description each hit is grouped by, written onto it.

    The attack's spectral shape, smoothed to eight broad bands so that how hard
    a sound was hit (which tilts its spectrum a little) does not split it, plus
    how long it rings, how tonal it is, and where its energy sits.
    """
    for hit in hits:
        shape = hit.shape if hit.shape is not None else np.zeros(MEL_BANDS)
        broad = shape.reshape(8, -1).mean(axis=1) if shape.size % 8 == 0 else shape
        hit.vector = np.concatenate([
            SHAPE_WEIGHT * broad / 12.0,
            [RING_WEIGHT * np.log2(max(hit.noise_decay, 0.01) / 0.06) / 2.0,
             LOW_WEIGHT * hit.low_share,
             HIGH_WEIGHT * hit.high_share],
        ])


# --------------------------------------------------------------------------
# Stage 2b: the hummed line under the drums
# --------------------------------------------------------------------------
#: Pitch is tracked on frames this long, this far apart.
TRACK_FRAME_SECONDS = 0.04
TRACK_HOP_SECONDS = 0.01
#: Frames quieter than this under the loudest are not part of any line.
TRACK_FLOOR_DB = -38.0
#: A note changes when the pitch moves this far (semitones) and stays moved.
NOTE_STEP_SEMITONES = 1.2
NOTE_STEP_FRAMES = 5
#: Notes shorter than this are a voiced edge of a drum, not a note.
MIN_NOTE_SECONDS = 0.08
#: A take carries a line when its notes fill at least this share of it, or there
#: are at least MIN_LINE_NOTES of them.
LINE_SHARE = 0.15
MIN_LINE_NOTES = 4


def pitch_track(mono: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, f0 Hz or 0, level dB) on a 10 ms hop."""
    frame = int(TRACK_FRAME_SECONDS * sample_rate)
    hop = int(TRACK_HOP_SECONDS * sample_rate)
    if mono.size < frame or hop < 1:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    starts = np.arange(0, mono.size - frame + 1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(mono, frame)[::hop][: starts.size]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = np.einsum("ij,ij->i", frames, frames)
    level = 10.0 * np.log10(np.maximum(energy / frame, 1e-18))
    lo = max(2, int(sample_rate / PITCH_HIGH_HZ))
    hi = min(frame - 1, int(sample_rate / PITCH_LOW_HZ))
    spectrum = np.fft.rfft(frames, 2 * frame, axis=1)
    acf = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :frame]
    acf /= np.maximum(energy[:, None], 1e-18)
    window = acf[:, lo:hi]
    f0 = np.zeros(starts.size)
    floor = float(level.max()) + TRACK_FLOOR_DB
    for i in range(starts.size):
        if level[i] < floor:
            continue
        w = window[i]
        top = float(w.max())
        if top < VOICED_CORRELATION:
            continue
        k = int(np.nonzero(w >= 0.9 * top)[0][0])
        while k + 1 < w.size and w[k + 1] > w[k]:
            k += 1
        f0[i] = sample_rate / float(lo + k)
    times = (starts + frame / 2.0) / sample_rate
    return times, f0, level


def tone_notes(mono: np.ndarray, sample_rate: int, hits: list[SoundHit]) -> list[SoundHit]:
    """The hummed line, as notes: where each starts and stops, and its pitch.

    A beatboxer often hums a bass line through the drums. Folded into the drum
    sounds it would make every kick a different "sound" by the note under it;
    kept apart it is a line that can be edited as pitches.
    """
    times, f0, level = pitch_track(mono, sample_rate)
    if times.size == 0:
        return []
    voiced = f0 > 0
    # Bridge one- and two-frame dropouts inside a held note.
    for i in range(1, voiced.size - 2):
        if not voiced[i] and voiced[i - 1]:
            j = i
            while j < voiced.size and not voiced[j] and j - i < 2:
                j += 1
            if j < voiced.size and voiced[j]:
                f0[i:j] = f0[i - 1]
                voiced[i:j] = True
    semis = np.where(voiced, 12.0 * np.log2(np.maximum(f0, 1.0) / 440.0) + 69.0, 0.0)
    # A new low hit restarts the hum: split there too.
    restarts = sorted(h.time for h in hits if h.low_share >= 0.3)

    notes: list[tuple[int, int]] = []
    i = 0
    while i < voiced.size:
        if not voiced[i]:
            i += 1
            continue
        start = i
        reference = [semis[i]]
        j = i + 1
        while j < voiced.size and voiced[j]:
            centre = float(np.median(reference[-8:]))
            if (j + NOTE_STEP_FRAMES <= voiced.size and np.all(voiced[j:j + NOTE_STEP_FRAMES])
                    and np.all(np.abs(semis[j:j + NOTE_STEP_FRAMES] - centre) > NOTE_STEP_SEMITONES)):
                break
            if any(times[j - 1] < r <= times[j] for r in restarts) and j - start > 3:
                break
            reference.append(semis[j])
            j += 1
        notes.append((start, j))
        i = j
    hop = TRACK_HOP_SECONDS
    out: list[SoundHit] = []
    for a, b in notes:
        start = float(times[a] - TRACK_FRAME_SECONDS / 2.0)
        end = float(times[b - 1] + TRACK_FRAME_SECONDS / 2.0)
        if end - start < MIN_NOTE_SECONDS:
            continue
        # A drum's own ring -- a kick's boom -- is pitched too, but it dies away
        # at once; a hummed note holds.
        seg = level[a:b]
        if seg.size >= 4 and end - start < TAIL_MAX_SECONDS:
            quarter = max(1, seg.size // 4)
            if float(np.mean(seg[:quarter]) - np.mean(seg[-quarter:])) > TAIL_FALL_DB:
                continue
        # A note that starts on a drum hit starts *at* the hit.
        near = [h.time for h in hits if abs(h.time - start) < 0.04]
        if near:
            start = min(near)
        pitch = float(440.0 * 2.0 ** ((np.median(semis[a:b]) - 69.0) / 12.0))
        out.append(SoundHit(
            time=max(0.0, start), end=end, level_db=float(np.median(level[a:b])),
            pitch_hz=pitch, voiced=1.0, tone=True,
        ))
    del hop
    # A wobble is not a new note: neighbours within a semitone, touching, are one.
    merged: list[SoundHit] = []
    for note in out:
        if merged:
            prev = merged[-1]
            gap = note.time - prev.end
            step = abs(12.0 * np.log2(note.pitch_hz / prev.pitch_hz))
            restart = any(abs(h.time - note.time) < 0.03 and h.low_share >= 0.3 for h in hits)
            if gap < 0.03 and step < 1.0 and not restart:
                weight = prev.length / max(prev.length + note.length, 1e-9)
                prev.pitch_hz = float(prev.pitch_hz ** weight * note.pitch_hz ** (1.0 - weight))
                prev.end = note.end
                prev.level_db = max(prev.level_db, note.level_db)
                continue
        merged.append(note)
    # A drum under the start of a note garbles its first few frames into a
    # short note of its own; that is the start of the note that follows.
    out = []
    for note in merged:
        if out:
            prev = out[-1]
            if (prev.length < ATTACK_NOTE_SECONDS and note.time - prev.end < 0.04
                    and note.length > prev.length):
                note.time = prev.time
                note.level_db = max(prev.level_db, note.level_db)
                out[-1] = note
                continue
        out.append(note)
    total = sum(n.length for n in out)
    duration = mono.size / float(sample_rate)
    if len(out) < MIN_LINE_NOTES and total < LINE_SHARE * duration:
        return []
    if out and _drum_ring(out, hits):
        return []
    return out


def _drum_ring(notes: list[SoundHit], hits: list[SoundHit]) -> bool:
    """True when the "line" is a drum's own pitched ring caught now and then: every
    note short, starting on a hit, all on one pitch, and on only a few of the hits.
    A hummed line moves, or holds, or comes with most of the hits it rides on."""
    if len(notes) * 3 > len(hits):
        return False
    if any(n.length >= TAIL_MAX_SECONDS for n in notes):
        return False
    if not all(any(abs(h.time - n.time) < 0.04 for h in hits) for n in notes):
        return False
    semis = [12.0 * np.log2(n.pitch_hz / 440.0) for n in notes]
    return max(semis) - min(semis) < 1.0


def _cut_tails(hits: list[SoundHit], notes: list[SoundHit]) -> None:
    """With a hummed line carried separately, a drum's sample stops where its own
    noise does, rather than carrying the hum along a second time."""
    for hit in hits:
        under = any(n.time - 0.03 <= hit.time + 0.03 and n.end > hit.time + 0.06 for n in notes)
        if under:
            keep = float(np.clip(hit.noise_decay + 0.04, 0.06, 0.25))
            hit.end = min(hit.end, hit.time + keep)


# --------------------------------------------------------------------------
# Stage 3: which hits are the same sound
# --------------------------------------------------------------------------
def group(hits: list[SoundHit], distance: float = GROUP_DISTANCE,
          max_sounds: int = MAX_SOUNDS) -> list[int]:
    """A sound index per hit: hits that sound alike share one.

    Ward clustering of the hits' descriptions, cut at ``distance``: how many
    sounds there are is the very thing being found out, so no count is fixed in
    advance. A lone hit far quieter than everything else -- a breath, a lip
    smack -- is not a sound of its own; it joins the sound it is nearest.
    """
    n = len(hits)
    if n == 0:
        return []
    if n == 1:
        return [0]
    from scipy.cluster.hierarchy import fcluster, linkage

    data = np.vstack([h.vector for h in hits])
    tree = linkage(data, method="ward")
    labels = fcluster(tree, t=distance, criterion="distance")
    if labels.max() > max_sounds:
        labels = fcluster(tree, t=max_sounds, criterion="maxclust")
    labels = np.asarray(labels)
    loudest = max(h.level_db for h in hits)
    for label in np.unique(labels):
        members = np.nonzero(labels == label)[0]
        if members.size > 1 or labels.max() <= 1:
            continue
        hit = hits[int(members[0])]
        if hit.level_db > loudest - STRAY_DB:
            continue
        others = [l for l in np.unique(labels) if l != label]
        centres = {l: data[labels == l].mean(axis=0) for l in others}
        labels[members] = min(others, key=lambda l: np.linalg.norm(data[members[0]] - centres[l]))
    # Renumber by first appearance, so sound 0 is the first sound performed.
    order: dict[int, int] = {}
    out = []
    for label in labels:
        order.setdefault(int(label), len(order))
        out.append(order[int(label)])
    return out


#: Suggested names, by category, in the order a kit is usually listed.
CATEGORY_ORDER = ("kick", "bass", "snare", "clap", "rim", "hat", "open_hat", "click", "tone", "noise")
CATEGORY_LABELS = {
    "kick": "Kick", "bass": "Bass", "snare": "Snare", "clap": "Clap", "rim": "Rim",
    "hat": "Hi-hat", "open_hat": "Open hat", "click": "Click", "tone": "Tone", "noise": "Noise",
}
#: The built-in drum each category falls back to when its own sample is gone.
BUILT_IN = {
    "kick": "kick", "bass": "kick", "snare": "snare", "clap": "snare", "rim": "snare",
    "hat": "hat", "open_hat": "open_hat", "click": "hat", "tone": "kick", "noise": "snare",
}


#: A sound brighter than this is not named a kick, unless its low end dominates.
KICK_MAX_CENTROID_HZ = 1000.0


def categorise(hits: list[SoundHit]) -> str:
    """A suggested kind for a group of drum hits, from their medians.

    Pitch plays no part: a hummed line is carried separately (see
    :func:`tone_notes`), and the drum under a note is still a drum.
    """
    low = float(np.median([h.low_share for h in hits]))
    centroid = float(np.median([h.centroid for h in hits]))
    ring = float(np.median([h.noise_decay for h in hits]))
    high = float(np.median([h.high_share for h in hits]))

    # A mouth snare ("pf", "k") has a low body too; what it adds is a noisy,
    # bright burst on top. Only a dark sound with a low body is a kick.
    if low >= beatbox.KICK_LOW_SHARE and (centroid < KICK_MAX_CENTROID_HZ or low >= 0.6):
        return "kick"
    if centroid >= beatbox.BRIGHT_CENTROID_HZ or high >= 0.6:
        if ring < 0.02:
            return "click"
        return "open_hat" if ring >= beatbox.OPEN_DECAY_SECONDS else "hat"
    if ring < 0.025:
        return "rim" if centroid >= 1500 else "click"
    if centroid >= 2500 and ring < 0.07:
        return "clap"
    return "snare"


def add_line(sounds: list[Sound], hits: list[SoundHit], notes: list[SoundHit],
             duration: float) -> None:
    """Add the hummed line as one more sound: "Bass" (or "Tone" when it sits high)."""
    index = len(sounds)
    loudest = max([h.level_db for h in hits] + [n.level_db for n in notes])
    top = max(n.level_db for n in notes)
    for n in notes:
        n.sound = index
        n.velocity = float(np.clip(10.0 ** ((n.level_db - top) / 28.0), 0.2, 1.0))
        n.confidence = 1.0
    pitch = float(np.median([n.pitch_hz for n in notes]))
    hit_times = [h.time for h in hits]

    def steady(n: SoundHit) -> float:
        clear = not any(n.time + 0.06 < t < n.end - 0.03 for t in hit_times)
        return n.length * (1.0 if clear else 0.4) * (0.5 + 0.5 * n.velocity)

    best = max(notes, key=steady)
    # Past the drum it may start on: the sample is the hum itself.
    start = best.time + (0.05 if any(abs(t - best.time) < 0.04 for t in hit_times) else 0.0)
    end = min(best.end, start + 0.8, duration)
    loud = float(np.percentile([n.level_db for n in notes], 75))
    sounds.append(Sound(
        index=index, name="Bass" if pitch < 260 else "Tone",
        category="bass" if pitch < 260 else "tone", hits=[],
        sample=(start, max(end, start + 0.05)), pitched=True, base_hz=best.pitch_hz,
        gain_db=float(min(0.0, loud - loudest)),
    ))


# --------------------------------------------------------------------------
# Stage 4: the sample for each sound
# --------------------------------------------------------------------------
#: A sample is never cut shorter than this...
MIN_SAMPLE_SECONDS = 0.04
#: ...and is taken from this far before the attack, so the transient is whole.
PRE_ROLL_SECONDS = 0.004


def _sample_score(hit: SoundHit, centre: np.ndarray, spread: float, next_onset: float,
                  wanted: float) -> float:
    typical = float(np.exp(-np.linalg.norm(hit.vector - centre) / max(spread, 0.25)))
    room = min(1.0, (next_onset - hit.time) / max(wanted, 0.02))
    clean = 0.45 if hit.overlaps else 1.0
    return typical * (0.35 + 0.65 * hit.velocity) * room * clean


def build_sounds(hits: list[SoundHit], labels: list[int], duration: float) -> list[Sound]:
    """Name each group, measure velocities within it, and pick its sample."""
    if not hits:
        return []
    for hit, label in zip(hits, labels):
        hit.sound = int(label)
    count = max(labels) + 1
    loudest = max(h.level_db for h in hits)
    onsets = [h.time for h in hits]

    sounds: list[Sound] = []
    for index in range(count):
        members = [i for i, h in enumerate(hits) if h.sound == index]
        group_hits = [hits[i] for i in members]
        vectors = np.vstack([h.vector for h in group_hits])
        centre = vectors.mean(axis=0)
        distances = np.linalg.norm(vectors - centre, axis=1)
        spread = float(np.median(distances)) if distances.size > 1 else 0.5
        top = max(h.level_db for h in group_hits)
        for h, d in zip(group_hits, distances):
            # Amplitude against the loudest of the same sound, gently curved so
            # a ghost note is soft but audible.
            h.velocity = float(np.clip(10.0 ** ((h.level_db - top) / 28.0), 0.12, 1.0))
            h.confidence = float(np.clip(1.0 - d / max(2.5 * spread, GROUP_DISTANCE), 0.0, 1.0))
        category = categorise(group_hits)
        pitched = np.mean([h.pitch_hz > 0 for h in group_hits]) >= 0.5
        wanted = float(np.median([h.length for h in group_hits]))
        best = max(
            members,
            key=lambda i: _sample_score(
                hits[i], centre, spread,
                onsets[i + 1] if i + 1 < len(onsets) else duration, wanted),
        )
        chosen = hits[best]
        start = max(0.0, chosen.time - PRE_ROLL_SECONDS)
        end = max(chosen.end, chosen.time + MIN_SAMPLE_SECONDS)
        if best + 1 < len(onsets):
            end = min(end, onsets[best + 1] - 0.002)
        end = min(end, duration)
        # The balance between sounds: this sound's typical loud hit against the loudest sound.
        loud = float(np.percentile([h.level_db for h in group_hits], 75))
        sounds.append(Sound(
            index=index, name="", category=category, hits=members,
            sample=(start, max(end, start + 0.01)), pitched=bool(pitched),
            base_hz=chosen.pitch_hz if chosen.pitch_hz > 0 else float(
                np.median([h.pitch_hz for h in group_hits if h.pitch_hz > 0] or [0.0])),
            gain_db=float(min(0.0, loud - loudest)), centre=centre,
        ))

    # Order the kit the way kits are listed, then name: "Snare", "Snare 2"...
    sounds.sort(key=lambda s: (CATEGORY_ORDER.index(s.category)
                               if s.category in CATEGORY_ORDER else 99, s.index))
    remap = {s.index: new for new, s in enumerate(sounds)}
    for new, s in enumerate(sounds):
        s.index = new
    for hit in hits:
        hit.sound = remap[hit.sound]
    for s in sounds:
        s.hits = [i for i, h in enumerate(hits) if h.sound == s.index]
    seen: dict[str, int] = {}
    for s in sounds:
        seen[s.category] = seen.get(s.category, 0) + 1
    numbered: dict[str, int] = {}
    for s in sounds:
        label = CATEGORY_LABELS.get(s.category, s.category.title())
        if seen[s.category] > 1:
            numbered[s.category] = numbered.get(s.category, 0) + 1
            label = f"{label} {numbered[s.category]}"
        s.name = label
    return sounds


# --------------------------------------------------------------------------
# Stage 5: the time
# --------------------------------------------------------------------------
#: Tempi searched, and the prior that settles "is it 90 or 180?".
MIN_BPM, MAX_BPM = 60.0, 180.0
PRIOR_BPM = 100.0
#: Timing spread a grid line allows, in seconds.
SIGMA_SECONDS = 0.018
#: How much each kind of line is worth when a hit lands on it.
LINE_WEIGHTS = ((1, 1.0), (2, 0.75), (4, 0.45), (3, 0.3))
#: Steps per beat a beat may be written in, and what each costs in "fuss".
BEAT_GRIDS = (4, 3, 6, 8)
#: What choosing a finer or odder grid for one beat costs, once per beat: the
#: fit has to be clearly better to be worth it.
GRID_FUSS = {4: 0.0, 3: 0.0015, 6: 0.003, 8: 0.004}
#: How close, in beats (root mean square), the hits of a beat must sit on a
#: grid of its own for the beat to be given it.
TIGHT_FIT = 0.03
#: How far, in sixteenths, off-beats may scatter round their swing (median
#: absolute deviation), and how far the first half's swing may differ from the
#: second's, before it is called drift instead.
SWING_SPREAD = 0.12
SWING_DRIFT = 0.15
#: The song's grid is kept for a take that fits it nearly as well as its own
#: only when the two tempos agree this closely (a share): performed to the click.
TEMPO_AGREE = 0.06


def _hit_weight(hit: SoundHit, sounds: list[Sound]) -> float:
    strong = {"kick": 1.5, "bass": 0.6, "snare": 1.4, "clap": 1.2, "rim": 1.0}
    category = sounds[hit.sound].category if sounds and hit.sound < len(sounds) else ""
    return strong.get(category, 0.7) * (0.4 + 0.6 * hit.velocity)


def _weights(hits: list[SoundHit], sounds: list[Sound]) -> np.ndarray:
    return np.asarray([_hit_weight(h, sounds) for h in hits], dtype=float)


def _grid_score(times: np.ndarray, weights: np.ndarray, period: float, origin: float) -> float:
    beats = (times - origin) / period
    score = np.zeros(times.size)
    for per_beat, worth in LINE_WEIGHTS:
        position = beats * per_beat
        off = (position - np.round(position)) * (period / per_beat)
        score = np.maximum(score, worth * np.exp(-0.5 * (off / SIGMA_SECONDS) ** 2))
    return float(np.sum(weights * score))


def _prior(bpm: float) -> float:
    return float(np.exp(-0.5 * (np.log2(bpm / PRIOR_BPM) / 0.6) ** 2))


def find_tempo(times, weights) -> tuple[float, float, float]:
    """(bpm, a beat line in seconds, score) of the steady tempo that best explains the hits."""
    times = np.asarray(times, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if times.size < 3:
        return 0.0, float(times[0]) if times.size else 0.0, 0.0
    best = (0.0, 0.0, -1.0)
    anchors = times[np.argsort(-weights)[:12]]
    for bpm in np.arange(MIN_BPM, MAX_BPM + 0.01, 0.5):
        period = 60.0 / bpm
        factor = 0.6 + 0.4 * _prior(bpm)
        for anchor in anchors:
            score = _grid_score(times, weights, period, anchor) * factor
            if score > best[2]:
                best = (float(bpm), float(anchor), score)
    bpm, origin, score = best
    for bpm_f in np.arange(bpm - 0.5, bpm + 0.51, 0.05):
        period = 60.0 / bpm_f
        factor = 0.6 + 0.4 * _prior(bpm_f)
        for shift in np.linspace(-0.02, 0.02, 21):
            s = _grid_score(times, weights, period, origin + shift) * factor
            if s > score:
                bpm, origin, score = float(bpm_f), float(origin + shift), s
    return bpm, origin, score


#: How firmly the beat follows a steady tempo when tracking a drifting one
#: (librosa's "tightness"): high, because a beatboxer drifts slowly.
TIGHTNESS = 1000.0


def track_beats(times: np.ndarray, weights: np.ndarray, duration: float, bpm: float,
                origin: float) -> np.ndarray:
    """Beat times through the whole take, following the singer's drift.

    Nobody holds a tempo for a minute without a click; across Ben's first take
    the beat went from 109 to 120 BPM. A steady grid fitted to that lands the
    backbeat on an off-beat by the end. Dynamic-programming beat tracking over
    the hits follows the drift, and the steady estimate seeds it. Short takes,
    where there is nothing to track, keep the steady grid.
    """
    period = 60.0 / bpm
    steady = origin + period * np.arange(
        np.floor((-origin) / period) - 1, np.ceil((duration - origin) / period) + 2)
    if times.size < 8 or duration < 6 * period:
        return steady
    import librosa

    rate = 200
    envelope = np.zeros(int(duration * rate) + 64)
    for t, w in zip(times, weights):
        i = int(round(t * rate))
        if 0 <= i < envelope.size:
            envelope[i] += w
    kernel = np.exp(-0.5 * (np.arange(-8, 9) / 2.5) ** 2)
    envelope = np.convolve(envelope, kernel, mode="same")
    try:
        _tempo, frames = librosa.beat.beat_track(
            onset_envelope=envelope, sr=rate, hop_length=1, start_bpm=bpm,
            tightness=TIGHTNESS, trim=False)
    except Exception:  # noqa: BLE001 - a tracker failure falls back to the steady grid
        return steady
    tracked = np.asarray(frames, dtype=float) / rate
    if tracked.size < 4:
        return steady
    # Extend past both ends at the local period, so every hit has beats around it.
    head = tracked[0] - (tracked[1] - tracked[0]) * np.arange(4, 0, -1)
    tail = tracked[-1] + (tracked[-1] - tracked[-2]) * np.arange(1, 5)
    return np.concatenate([head, tracked, tail])


def beats_at(times, beat_times: np.ndarray) -> np.ndarray:
    """Fractional beat numbers (index into ``beat_times``) of ``times``."""
    return np.interp(np.asarray(times, dtype=float), beat_times, np.arange(beat_times.size, dtype=float))


def _backbeat_score(beats: np.ndarray, hits: list[SoundHit], sounds: list[Sound],
                    beats_per_bar: int) -> float:
    score = 0.0
    for h, b in zip(hits, beats):
        category = sounds[h.sound].category if h.sound < len(sounds) else ""
        nearest = round(b)
        if abs(b - nearest) > 0.15:
            continue
        in_bar = int(nearest) % beats_per_bar
        low = category in ("kick",)
        back = category in ("snare", "clap", "rim")
        weight = 0.4 + 0.6 * h.velocity
        if in_bar == 0:
            score += (2.0 if low else 0.3 if back else 0.4) * weight
        elif beats_per_bar == 4 and in_bar == 2:
            score += (1.0 if low else 0.2) * weight
        elif beats_per_bar == 4 and in_bar in (1, 3):
            score += (1.5 if back else -0.3 if low else 0.1) * weight
        elif beats_per_bar == 3 and in_bar in (1, 2):
            score += (0.8 if back else 0.0) * weight
    return score


#: Hits this far under the loudest, before the first louder one, are a pickup
#: noise rather than where the groove begins.
PICKUP_DB = 24.0


def find_downbeat(beats: np.ndarray, hits: list[SoundHit], sounds: list[Sound],
                  beats_per_bar: int = 4) -> float:
    """How many beats to subtract so beat 0 is the downbeat of bar one.

    Half-beat shifts are tried too: a tracker that locked onto the off-beats
    puts every snare on an "and". Kicks on one and three and snares on two and
    four decide it; a tie goes to the bar that starts at the first hit.
    """
    # Bar one is where the groove starts: a breath or a lip smack before it is
    # left out rather than turned into a bar of near silence.
    loudest = max(h.level_db for h in hits)
    strong = [b for h, b in zip(hits, beats) if h.level_db >= loudest - PICKUP_DB]
    first = float(min(strong)) if strong else float(beats.min())
    best, best_score = 0.0, -1e9
    for half in (0.0, 0.5):
        for shift in range(beats_per_bar):
            offset = np.floor(first + 0.125 - half) + shift + half
            score = _backbeat_score(beats - offset, hits, sounds, beats_per_bar)
            score -= 0.05 * shift + (0.4 if half else 0.0)
            if score > best_score:
                best, best_score = float(offset), score
    # Bar one holds the first hit.
    while first - best < -0.125:
        best -= beats_per_bar
    while first - best >= beats_per_bar - 0.125:
        best += beats_per_bar
    return best


def _beat_grid_error(positions: np.ndarray, per_beat: int) -> np.ndarray:
    scaled = positions * per_beat
    return np.abs(scaled - np.round(scaled)) / per_beat


def choose_beat_grids(beats: np.ndarray, base: int = 4) -> dict[int, int]:
    """Beat by beat, the steps per beat that fit what was performed.

    Straight sixteenths unless another grid fits clearly better: triplets for a
    swung or tresillo beat, sixteenth-note triplets or 32nds for a fill. "Clearly"
    is a real improvement in error, *and* a reason -- two hits the sixteenth grid
    would pile onto one line, or an error a sixteenth grid cannot get under.
    """
    out: dict[int, int] = {}
    if beats.size == 0:
        return out
    owner = np.floor(beats + 0.5 / 8.0).astype(int)        # a hair early belongs to the next beat
    for beat in np.unique(owner):
        local = beats[owner == beat] - beat
        if local.size < 2:
            continue
        costs = {}
        for per_beat in BEAT_GRIDS:
            error = _beat_grid_error(local, per_beat)
            lines = np.round(local * per_beat)
            piled = local.size - np.unique(lines).size
            costs[per_beat] = float(np.mean(error ** 2)) + 0.02 * piled + GRID_FUSS[per_beat]
        winner = min(costs, key=costs.get)
        straight_rms = float(np.sqrt(np.mean(_beat_grid_error(local, base) ** 2)))
        piled = local.size - np.unique(np.round(local * base)).size
        if winner == base or costs[winner] >= 0.6 * costs[base]:
            continue
        # Sloppy timing fits any fine grid a little better; a real triplet or
        # fill fits its grid *tightly*. And 32nds only where the sixteenths
        # would stack two hits on one line.
        winner_rms = float(np.sqrt(np.mean(_beat_grid_error(local, winner) ** 2)))
        if winner_rms > TIGHT_FIT or winner_rms > 0.5 * straight_rms:
            continue
        if winner == 8 and piled == 0:
            continue
        if piled > 0 or straight_rms > 0.045:
            out[int(beat)] = int(winner)
    return out


def measure_swing(beats: np.ndarray, beat_grids: dict[int, int]) -> float:
    """How late the off-beat sixteenths sit, as a share of a sixteenth (-0.5..0.5)."""
    owner = np.floor(beats + 0.5 / 8.0).astype(int)
    offsets = []
    for beat, b in zip(owner, beats):
        if int(beat) in beat_grids:
            continue
        position = (b - beat) * 4.0                          # in sixteenths
        for odd in (1.0, 3.0):
            d = position - odd
            if -0.35 <= d <= 0.55:
                offsets.append(d)
                break
    if len(offsets) < 4:
        return 0.0
    swing = float(np.median(offsets))
    if abs(swing) < 0.08:
        return 0.0
    # Swing is a feel held all the way through. Off-beats that scatter, or that
    # sit differently in the first half than the second, are a tempo drifting
    # away from the grid, not a swing.
    values = np.asarray(offsets)
    if float(np.median(np.abs(values - swing))) > SWING_SPREAD:
        return 0.0
    if values.size >= 8:
        half = values.size // 2
        if abs(float(np.median(values[:half])) - float(np.median(values[half:]))) > SWING_DRIFT:
            return 0.0
    return float(np.clip(swing, -0.5, 0.5))


def measure_eighth_swing(beats: np.ndarray, beat_grids: dict[int, int]) -> float | None:
    """Swung eighths: how late the off-beat sits, as a share of an eighth.

    For a groove whose off-beats land between the straight "and" (half a beat)
    and three quarters of the way through the beat -- a shuffle -- with no
    sixteenths of its own. A sixteenth-note swing (:func:`measure_swing`) never
    sees these: the "and" is an even sixteenth. None when it is not such a groove.
    """
    owner = np.floor(beats + 0.5 / 8.0).astype(int)
    offbeats, sixteenths = [], 0
    for beat, b in zip(owner, beats):
        if int(beat) in beat_grids:
            continue
        position = float(b - beat)
        if 0.38 <= position <= 0.8:
            offbeats.append(position)
        elif abs(position - 0.25) < 0.07:
            sixteenths += 1
    if len(offbeats) < 4 or sixteenths > 0.2 * len(offbeats):
        return None
    late = (float(np.median(offbeats)) - 0.5) / 0.5
    spread = float(np.median(np.abs(np.asarray(offbeats) - np.median(offbeats))))
    if late < 0.12 or spread > 0.06:
        return None
    return float(np.clip(late, 0.0, 0.5))


def _tightness(beats: np.ndarray, grids: dict[int, int], swing: float) -> float:
    """rms distance of hits from their lines, as a share of a sixteenth."""
    errors = []
    for b in beats:
        beat = int(np.floor(b + 0.5 / 8.0))
        per = grids.get(beat, 4)
        local = (b - beat) * per
        line = np.round(local)
        target = line + (swing if per == 4 and int(line) % 2 == 1 else 0.0)
        errors.append((local - target) / per * 4.0)
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0


def find_timing(hits: list[SoundHit], sounds: list[Sound], duration: float, *,
                song_beats=None, beats_per_bar: int = 4) -> Timing | None:
    """The beat, downbeat, swing and per-beat grids of a performance.

    ``song_beats``, if given, maps seconds into the audio to the song's beats.
    When the hits sit on the song's grid about as well as on the singer's own --
    they performed to the click -- the song's grid is kept, and nothing has to
    change tempo. Otherwise the singer's own (tracked) beat is used.
    """
    if len(hits) < 2:
        return None
    times = np.asarray([h.time for h in hits])
    weights = _weights(hits, sounds)
    bpm, origin, _score = find_tempo(times, weights)
    if bpm <= 0:
        return None
    beat_times = track_beats(times, weights, duration, bpm, origin)
    beats = beats_at(times, beat_times)
    offset = find_downbeat(beats, hits, sounds, beats_per_bar)
    own = beats - offset
    # A beat's grid is read from the drums alone: where a hummed note starts is
    # too loose to call a beat a fill.
    drum = np.asarray([not h.tone for h in hits], dtype=bool)
    if not drum.any():
        drum[:] = True
    own_grids = choose_beat_grids(own[drum])
    own_swing = measure_swing(own, own_grids)
    own_error = _tightness(own, own_grids, own_swing)

    chosen, from_song = own, False
    grids, swing, error = own_grids, own_swing, own_error
    if song_beats is not None:
        song = np.asarray(song_beats(times), dtype=float)
        song_grids = choose_beat_grids(song[drum])
        song_swing = measure_swing(song, song_grids)
        song_error = _tightness(song, song_grids, song_swing)
        # The song's tempo where the take is, against the singer's own.
        middle = float(np.median(times))
        song_bpm = 60.0 * float(np.diff(np.asarray(song_beats(np.array([middle, middle + 1.0])), dtype=float))[0])
        agree = abs(song_bpm / max(bpm, 1e-6) - 1.0) < TEMPO_AGREE
        if song_error <= own_error or (agree and song_error <= 1.2 * own_error + 0.03):
            chosen, from_song = song, True
            grids, swing, error = song_grids, song_swing, song_error

    division = 16
    if swing == 0.0:
        # A shuffle reads as a run of triplet beats using only their first and
        # last line. Those are swung eighths, not triplets; a triplet *fill*
        # (all three lines) keeps its grid.
        drums_at = chosen[drum]
        owner = np.floor(drums_at + 0.5 / 8.0).astype(int)
        shuffle = {b for b, g in grids.items() if g == 3 and set(
            np.round((drums_at[owner == b] - b) * 3).astype(int) % 3) <= {0, 2}}
        rest = {b: g for b, g in grids.items() if b not in shuffle}
        eighths = measure_eighth_swing(drums_at, rest)
        if eighths is not None:
            division, swing, grids = 8, eighths, rest
    for h, b in zip(hits, chosen):
        h.beat = float(b)
    # The performed tempo, as one number: the median beat length over the hits.
    spans = np.diff(beat_times)
    performed = 60.0 / float(np.median(spans)) if spans.size else bpm
    origin_seconds = float(np.interp(offset, np.arange(beat_times.size), beat_times))
    return Timing(bpm=performed, origin=origin_seconds, beats_per_bar=float(beats_per_bar),
                  from_song=from_song, swing=swing, beat_grids=grids, error=error,
                  beat_times=beat_times - 0.0, beat_offset=float(offset), division=division)


# --------------------------------------------------------------------------
# All of it
# --------------------------------------------------------------------------
def transcribe(audio, sample_rate: int, *, at_take_start: bool = True, song_beats=None,
               beats_per_bar: int = 4, hum_line: bool = True) -> Transcription:
    """Everything above, in order. ``song_beats``: see :func:`find_timing`."""
    mono = beatbox._mono(audio)
    duration = mono.size / float(sample_rate)
    onsets = find_hits(mono, sample_rate, at_take_start)
    hits = merge_swells(describe(mono, sample_rate, onsets))
    notes = tone_notes(mono, sample_rate, hits) if hum_line else []
    if notes:
        _cut_tails(hits, notes)
    vectors(hits)
    labels = group(hits)
    sounds = build_sounds(hits, labels, duration)
    if notes:
        add_line(sounds, hits, notes, duration)
    everything = sorted(hits + notes, key=lambda h: h.time)
    for s in sounds:
        s.hits = [i for i, h in enumerate(everything) if h.sound == s.index]
    timing = find_timing(everything, sounds, duration, song_beats=song_beats,
                         beats_per_bar=beats_per_bar) if everything else None
    return Transcription(hits=everything, sounds=sounds, timing=timing, duration=duration,
                         sample_rate=int(sample_rate))
