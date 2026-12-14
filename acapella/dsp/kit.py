"""A drum kit made of the singer's own sounds.

Converting a beatbox take keeps one real hit per drum -- the cleanest one -- and
patterns play those instead of the synthesised kit. Any of them can be replaced
later by dubbing that one sound on its own.

"Cleanest" is judged on three things the detector already measured: how sure
the classifier was that it is that drum, how loud it was, and how much room it
had before the next hit. A kick with a hat sung straight over its tail is a
confident kick and a bad sample.
"""
from __future__ import annotations

import numpy as np

from . import drums

#: The longest each drum's sound is kept for. Long enough for the body of the
#: hit, short enough that a sound never smears into the next step.
SOUND_SECONDS = {"kick": 0.35, "snare": 0.30, "hat": 0.15, "open_hat": 0.45}
#: Anything shorter than this is a click, not a drum.
MIN_SOUND_SECONDS = 0.03
#: Start this far before the detected attack, so the transient is not shaved.
PRE_ROLL_SECONDS = 0.004
#: Fades on the slice: a hair at the front, and a longer tail so a sound cut
#: off by the next hit dies away instead of clicking.
FADE_IN_SECONDS = 0.001
FADE_OUT_SHARE = 0.3
#: Every sound is scaled to the synthesised kit's peak, so velocity means the
#: same thing whichever kit is playing.
PEAK = 0.9


def region_for(hit, next_onset: float, duration: float) -> tuple[float, float]:
    """The slice of audio one hit occupies, in seconds into that audio."""
    start = max(0.0, float(hit.time) - PRE_ROLL_SECONDS)
    end = min(
        float(hit.time) + SOUND_SECONDS.get(hit.lane, 0.3),
        float(next_onset) - 0.002,
        float(duration),
    )
    return start, max(end, start)


def _score(hit, room: float) -> float:
    wanted = SOUND_SECONDS.get(hit.lane, 0.3)
    return float(hit.confidence) * (0.5 + 0.5 * float(hit.velocity)) * min(1.0, room / wanted)


def choose_sounds(hits, duration: float) -> dict[str, tuple[float, float]]:
    """The cleanest hit of each drum, as ``{lane: (start, end)}`` in seconds."""
    ordered = sorted(hits, key=lambda h: h.time)
    best: dict[str, tuple[float, tuple[float, float]]] = {}
    for index, hit in enumerate(ordered):
        following = ordered[index + 1].time if index + 1 < len(ordered) else duration
        start, end = region_for(hit, following, duration)
        if end - start < MIN_SOUND_SECONDS or hit.lane not in drums.LANES:
            continue
        score = _score(hit, following - hit.time)
        if hit.lane not in best or score > best[hit.lane][0]:
            best[hit.lane] = (score, (start, end))
    return {lane: region for lane, (_score_, region) in best.items()}


def loudest_sound(hits, duration: float, lane: str) -> tuple[float, float] | None:
    """For a dub: the one sound that was meant, whatever it was classified as.

    Somebody asked to make a kick noise makes a kick noise. The classifier's
    opinion does not matter here; the loudest thing in the recording does.
    """
    ordered = sorted(hits, key=lambda h: h.time)
    if not ordered:
        return None
    index = max(range(len(ordered)), key=lambda i: ordered[i].features.peak)
    hit = ordered[index]
    following = ordered[index + 1].time if index + 1 < len(ordered) else duration
    start = max(0.0, float(hit.time) - PRE_ROLL_SECONDS)
    end = min(float(hit.time) + SOUND_SECONDS.get(lane, 0.3), float(following) - 0.002,
              float(duration))
    if end - start < MIN_SOUND_SECONDS:
        return None
    return start, end


#: Polish: rumble under this is taken out of every sound but a kick or a bass...
POLISH_HIGHPASS_HZ = 70.0
#: ...and a kick or bass keeps everything above this.
POLISH_LOW_HZ = 28.0
#: The tail is faded out where it sinks this far under the sound's peak, so room
#: noise and breath after the hit do not ride along on every repeat.
POLISH_TAIL_DB = -42.0


def polish(audio: np.ndarray, sample_rate: int, low: bool | None = None) -> np.ndarray:
    """Make a mouth sound ready to be a drum: no rumble, no DC, a clean ending.

    Deliberately gentle. The singer's sound is the point: nothing here changes
    its colour, only what is not the sound (a hum of the room under it, the
    breath after it, the click of a cut).
    """
    from scipy.signal import butter, sosfiltfilt

    out = np.asarray(audio, dtype=np.float64).reshape(-1)
    if out.size < 64:
        return out.astype(np.float32)
    out = out - float(np.mean(out))
    if low is None:
        # A sound with real weight down low (a kick, a hummed bass) keeps its sub.
        power = np.square(np.abs(np.fft.rfft(out)))
        freqs = np.fft.rfftfreq(out.size, 1.0 / sample_rate)
        low = float(power[freqs < 150.0].sum()) > 0.2 * float(power.sum() or 1.0)
    cutoff = POLISH_LOW_HZ if low else POLISH_HIGHPASS_HZ
    if cutoff < sample_rate * 0.45 and out.size > 3 * 64:
        sos = butter(2, cutoff, btype="highpass", fs=sample_rate, output="sos")
        out = sosfiltfilt(sos, out, padlen=min(out.size - 1, 3 * 64))
    # Where the sound has died into the noise floor: fade out there and stop.
    block = max(16, int(0.005 * sample_rate))
    usable = out[: out.size - out.size % block]
    if usable.size >= 2 * block:
        levels = 20.0 * np.log10(np.sqrt(np.mean(np.square(usable.reshape(-1, block)), axis=1)) + 1e-12)
        peak_at = int(np.argmax(levels))
        quiet = np.nonzero(levels[peak_at:] < levels[peak_at] + POLISH_TAIL_DB)[0]
        if quiet.size:
            end = min(out.size, (peak_at + int(quiet[0]) + 1) * block)
            out = out[:max(end, 2 * block)]
    return out.astype(np.float32)


def prepare(audio: np.ndarray, sample_rate: int, *, polished: bool = False, low: bool | None = None,
            gain_db: float = 0.0) -> np.ndarray:
    """A slice made ready to trigger: faded at both ends, scaled to the kit.

    ``polished`` runs :func:`polish` first (``low``: keep the sub, as a kick or a
    bass needs; None decides from the sound). ``gain_db`` sets the sound against the kit: 0 is as loud as
    the synthesised drums, a hat transcribed 18 dB under the kick stays there.

    Read-only, like the synthesised voices, because it is shared by every hit.
    """
    out = np.array(audio, dtype=np.float32, copy=True).reshape(-1)
    if out.size == 0:
        out.setflags(write=False)
        return out
    if polished:
        out = polish(out, sample_rate, low=low)
    rise = min(out.size, max(1, int(FADE_IN_SECONDS * sample_rate)))
    out[:rise] *= np.linspace(0.0, 1.0, rise, dtype=np.float32)
    fall = min(out.size, max(1, int(out.size * FADE_OUT_SHARE)))
    out[-fall:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fall))).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out *= PEAK / peak * float(10.0 ** (min(0.0, float(gain_db)) / 20.0))
    out.setflags(write=False)
    return out
