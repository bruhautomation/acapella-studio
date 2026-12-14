"""Turning beatboxing into drum hits.

Three stages, each on its own so that each can be tested on its own:

1. **Find the hits.** Percussion is transients, so this looks for sharp rises in
   level. It is deliberately *not* the onset detector in :mod:`analysis`, which
   ignores level changes under 3 dB so that vibrato cannot shatter a held note
   -- exactly the filter that would swallow a soft hi-hat.
2. **Decide which drum each hit is**, from the shape of its spectrum and how
   long it rings: a "b" is low and dull, a "k" a mid-range burst of noise, a
   "ts" bright and short, a "tss" bright and long.
3. **Put it on a grid.** Division and swing mean exactly what they mean in
   :mod:`quantize` for sung parts, so "16ths, swing 0.2" is one thing
   everywhere in the app.

Nothing here knows what a project, a take or a tempo map is. It works in seconds
and beats and hands back plain records, and the studio does the translating.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .drums import LANES

# --------------------------------------------------------------------------
# Finding the hits
# --------------------------------------------------------------------------
#: Envelope hop and frame. 5 ms sits well inside any grid a pattern uses: a
#: sixteenth note at 180 BPM is 83 ms.
HOP_SECONDS = 0.005
FRAME_SECONDS = 0.010
#: A hit has to rise at least this far above the quietest moment just before it.
RISE_DB = 9.0
#: How far back "just before" looks.
LOOKBACK_SECONDS = 0.03
#: ...and it has to peak within this far of the loudest hit, or it is breath.
FLOOR_DB = -36.0
#: Two rises closer than this are one hit ringing, not two hits.
MIN_GAP_SECONDS = 0.06
#: The onset is placed at the first sample reaching this share of the hit's
#: local peak. Placing it on an RMS frame instead would smear every hit late by
#: up to a frame before quantizing had even started.
ATTACK_SHARE = 0.2

#: Whether the buffer *opens* on an attack is judged at this resolution, not on
#: the 5 ms envelope: a mouth attack builds in about 1.5 ms, which one envelope
#: frame cannot see at all.
OPENING_BLOCK_SECONDS = 0.0005
#: How much of the opening that rise is measured across.
OPENING_SPAN_SECONDS = 0.030
#: How far the first block has to sit below the loudest of the opening for the
#: buffer to count as beginning with a hit. Measured over 800 synthetic mouth
#: sounds placed 0-5 ms into the buffer, the least convincing opening (a snare)
#: read -9.6 dB, so this sits 3.6 dB clear of the worst of them; it rejects 79%
#: of the ring-outs that a trim leaves sitting at the first sample.
OPENING_RISE_DB = 6.0


def _mono(audio) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float64)
    return data.mean(axis=1) if data.ndim > 1 else data


def _envelope_db(mono: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    hop = max(1, int(HOP_SECONDS * sample_rate))
    frame = max(hop, int(FRAME_SECONDS * sample_rate))
    if mono.size < frame:
        return np.zeros(0), hop
    running = np.concatenate([[0.0], np.cumsum(np.square(mono))])
    starts = np.arange(0, mono.size - frame + 1, hop)
    rms = np.sqrt(np.maximum(running[starts + frame] - running[starts], 0.0) / frame)
    return 20.0 * np.log10(np.maximum(rms, 1e-9)), hop


def _attack_sample(mono: np.ndarray, sample_rate: int, frame_index: int, hop: int) -> int:
    frame = max(hop, int(FRAME_SECONDS * sample_rate))
    low = max(0, frame_index * hop - frame)
    high = min(mono.size, frame_index * hop + 4 * frame)
    segment = np.abs(mono[low:high])
    if segment.size == 0:
        return frame_index * hop
    peak = float(segment.max())
    if peak <= 0.0:
        return frame_index * hop
    rising = np.nonzero(segment >= peak * ATTACK_SHARE)[0]
    return low + int(rising[0]) if rising.size else frame_index * hop


def _opens_on_a_rise(mono: np.ndarray, sample_rate: int) -> bool:
    """Whether the buffer *begins* with a hit, rather than part way through one.

    The opening-window rule below has to invent a "before" for the first frames,
    and on a buffer that merely starts loud it invents a hit. A clip trimmed
    mid-decay starts loud: `beat_view` then listed a hit at the clip's own first
    sample that nobody played, tightening moved that ring-out, and
    `convert_clip_to_beatbox` wrote it into the pattern as a kick off the grid.

    So ask whether the opening is an attack. Not from the 5 ms envelope, which
    falls from frame 0 for a hit at sample 0 exactly as it does for a ring-out
    (measured: identical slopes, -0.60, -0.65, -0.57 dB per frame) -- but at
    sample resolution, where a mouth attack's 1.5 ms build-up is visible and a
    decay's is not.

    This is evidence, not proof: a ring-out cut within half a millisecond of a
    zero crossing of a low thump opens on a rise too, and no test on the buffer
    alone can tell those apart -- the two signals are the same signal. A caller
    that knows the buffer is a trimmed slice should say so instead, with
    ``at_take_start=False``.
    """
    block = max(4, int(OPENING_BLOCK_SECONDS * sample_rate))
    span = min(mono.size, int(OPENING_SPAN_SECONDS * sample_rate))
    if span < 4 * block:
        return True                       # too little to judge; answer as before
    usable = mono[:span - span % block]
    blocks = np.sqrt(np.square(usable.reshape(-1, block)).mean(axis=1))
    loudest = float(blocks.max())
    if loudest <= 1e-9:
        return False
    head = max(float(blocks[0]), 1e-12)
    return 20.0 * np.log10(head / loudest) <= -OPENING_RISE_DB


def find_onsets(audio, sample_rate: int, at_take_start: bool = True) -> np.ndarray:
    """Where each hit starts, in seconds.

    ``at_take_start`` says whether this buffer begins where the *recording*
    does. A caller handing over a trimmed slice of a take should pass False:
    there is then no reason to treat its first frames specially, and a hit
    cannot be invented at its first sample. See :func:`_opens_on_a_rise`.
    """
    mono = _mono(audio)
    envelope, hop = _envelope_db(mono, sample_rate)
    if envelope.size < 3:
        return np.zeros(0)

    floor = float(envelope.max()) + FLOOR_DB
    lookback = max(1, int(round(LOOKBACK_SECONDS / HOP_SECONDS)))
    gap = max(1, int(round(MIN_GAP_SECONDS / HOP_SECONDS)))

    # The recording's own quiet level. Before the audio begins there is nothing
    # to rise out of, so a hit on the very first sample -- which trimming the
    # latency can easily produce -- never registered as a rise. Measured: a kick
    # 0, 1 or 5 ms in was missed outright, and found only from 20 ms. The first
    # frames compare against this instead; every later frame is unchanged.
    #
    # Padding the signal with silence would have been simpler, and wrong. Every
    # real take starts in room noise, and the jump from digital silence into
    # that noise is itself an enormous rise -- it would have reported a hit at
    # the start of every recording.
    background = float(np.percentile(envelope, 10))
    opening_counts = at_take_start and _opens_on_a_rise(mono, sample_rate)

    found: list[float] = []
    last_peak = -gap
    i = 0
    while i < envelope.size:
        window = envelope[max(0, i - lookback):i]
        if window.size:
            before = float(window.min())
            if i < lookback and opening_counts:
                before = min(before, background)
        elif opening_counts:
            before = background
        else:
            # The buffer carries on from audio we were not given, so frame 0 is
            # not a rise out of anything: leave it no room to look like one.
            before = float(envelope[i])
        if (envelope[i] >= floor and envelope[i] - before >= RISE_DB
                and i - last_peak >= gap):
            peak = i
            while peak + 1 < envelope.size and envelope[peak + 1] >= envelope[peak]:
                peak += 1
            found.append(_attack_sample(mono, sample_rate, i, hop) / sample_rate)
            last_peak = peak
            i = peak + 1
            continue
        i += 1
    return np.asarray(found, dtype=float)


# --------------------------------------------------------------------------
# Telling drums apart
# --------------------------------------------------------------------------
#: A kick has at least this share of its opening energy below LOW_HZ.
KICK_LOW_SHARE = 0.35
LOW_HZ = 200.0
#: Anything brighter than this, and not a kick, is a hi-hat of some kind.
BRIGHT_CENTROID_HZ = 3500.0
#: A hat that takes longer than this to fall 20 dB was left open.
OPEN_DECAY_SECONDS = 0.15
#: The opening stretch of a hit that its spectrum is judged on.
BODY_SECONDS = 0.06
#: The longest a single hit is allowed to ring before the next one is assumed.
MAX_HIT_SECONDS = 0.5


@dataclass(frozen=True)
class HitFeatures:
    low_share: float      # share of opening energy below LOW_HZ
    centroid: float       # Hz, of the opening stretch
    decay: float          # seconds from the peak to 20 dB below it
    peak: float           # absolute sample peak


@dataclass(frozen=True)
class Hit:
    time: float           # seconds into the audio, as performed
    lane: str
    velocity: float       # 0..1, relative to the loudest hit in the take
    confidence: float     # 0..1, how clearly it fell on one side of the rules
    features: HitFeatures


def measure(audio, sample_rate: int, start: float, end: float) -> HitFeatures:
    """The features of one hit, from its onset to ``end``."""
    mono = _mono(audio)
    a = max(0, int(start * sample_rate))
    b = min(mono.size, max(a + 8, int(end * sample_rate)))
    segment = mono[a:b]
    if segment.size < 8:
        return HitFeatures(0.0, 0.0, 0.0, 0.0)

    body = segment[: max(8, int(BODY_SECONDS * sample_rate))]
    power = np.square(np.abs(np.fft.rfft(body * np.hanning(body.size))))
    freqs = np.fft.rfftfreq(body.size, 1.0 / sample_rate)
    total = float(power.sum())
    if total <= 1e-18:
        return HitFeatures(0.0, 0.0, 0.0, float(np.max(np.abs(segment))))
    low_share = float(power[freqs < LOW_HZ].sum() / total)
    centroid = float((freqs * power).sum() / total)

    envelope, hop = _envelope_db(segment, sample_rate)
    decay = segment.size / sample_rate
    if envelope.size:
        top = int(np.argmax(envelope))
        fallen = np.nonzero(envelope[top:] < envelope[top] - 20.0)[0]
        if fallen.size:
            decay = float(fallen[0]) * hop / sample_rate

    return HitFeatures(low_share, centroid, decay, float(np.max(np.abs(segment))))


def classify(features: HitFeatures) -> tuple[str, float]:
    """Which drum, and how sure. Rules rather than a model, so they can be read.

    The confidence is how far the hit sat from the nearest rule it had to pass,
    as a share of that rule's own scale -- a hit right on a boundary is 0, one
    comfortably inside its class approaches 1. The editor can use that to point
    at the hits worth checking by ear.
    """
    def margin(value: float, threshold: float, scale: float) -> float:
        return float(np.clip(abs(value - threshold) / scale, 0.0, 1.0))

    if features.low_share >= KICK_LOW_SHARE:
        return "kick", margin(features.low_share, KICK_LOW_SHARE, 0.35)

    bright = margin(features.centroid, BRIGHT_CENTROID_HZ, 2500.0)
    kick_gap = margin(features.low_share, KICK_LOW_SHARE, 0.35)
    if features.centroid >= BRIGHT_CENTROID_HZ:
        lane = "open_hat" if features.decay >= OPEN_DECAY_SECONDS else "hat"
        held = margin(features.decay, OPEN_DECAY_SECONDS, 0.12)
        return lane, min(bright, kick_gap, held)
    return "snare", min(bright, kick_gap)


def detect_hits(audio, sample_rate: int, at_take_start: bool = True) -> list[Hit]:
    """Every hit in the audio: where it starts, which drum, how hard.

    ``at_take_start`` is passed straight to :func:`find_onsets`.
    """
    # Converted once, and reused for every hit. `measure` starts with its own
    # `_mono(audio)`, so calling it per onset with the whole take cast and copied
    # the entire recording once per hit -- 92 MB a time for a 60 s take at
    # 192 kHz, and O(hits x take length) overall. Measured at 192 kHz: a 60 s
    # take with 200 hits took 3.84 s in detect_hits against 0.10 s of actual
    # measurement, and a two-minute take blocked the GUI thread for 18 s.
    # `_mono` is a no-op on an array that is already 1-D float64, so `measure`
    # keeps its signature and callers see no change.
    mono = _mono(audio)
    onsets = find_onsets(mono, sample_rate, at_take_start)
    if onsets.size == 0:
        return []
    duration = mono.size / sample_rate

    measured: list[tuple[float, HitFeatures]] = []
    for index, start in enumerate(onsets):
        following = onsets[index + 1] if index + 1 < onsets.size else duration
        end = min(float(following), start + MAX_HIT_SECONDS)
        measured.append((float(start), measure(mono, sample_rate, start, end)))

    loudest = max((f.peak for _t, f in measured), default=0.0) or 1.0
    hits: list[Hit] = []
    for start, features in measured:
        lane, confidence = classify(features)
        hits.append(Hit(
            time=start,
            lane=lane,
            # Never so soft it vanishes: a ghost note is still a note.
            velocity=float(np.clip(features.peak / loudest, 0.15, 1.0)),
            confidence=confidence,
            features=features,
        ))
    return hits


# --------------------------------------------------------------------------
# The grid
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Grid:
    """A rhythmic grid, in beats.

    ``division`` counts notes to a whole note, as :class:`QuantizeSettings` does:
    16 is sixteenths, a quarter of a beat each. ``swing`` pushes every other
    line late by that share of a step (-0.5..0.5). ``strength`` is how far a hit
    is pulled toward its line: 1 is fully on it, 0 leaves the performance alone.
    """

    division: int = 16
    strength: float = 1.0
    swing: float = 0.0

    @property
    def step(self) -> float:
        return 4.0 / max(1, int(self.division))

    def line(self, index: int) -> float:
        beat = index * self.step
        if self.swing and index % 2 == 1:
            beat += self.step * float(np.clip(self.swing, -0.5, 0.5))
        return beat

    def nearest(self, beat: float) -> int:
        """The index of the grid line closest to ``beat``, swing included."""
        base = int(np.floor(beat / self.step))
        return min(range(base - 1, base + 3), key=lambda k: abs(self.line(k) - beat))

    def quantize(self, beat: float) -> float:
        target = self.line(self.nearest(beat))
        return beat + (target - beat) * float(np.clip(self.strength, 0.0, 1.0))


LANE_ORDER = {lane: i for i, lane in enumerate(LANES)}
