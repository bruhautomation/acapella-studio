"""Sing the demo song: makes the voice recordings in ``acapella/demo_audio``.

Only needed when the song in ``acapella/demo_song.py`` changes: the recordings are kept in the repository, so
the app needs none of this. Each phrase is spoken by Kokoro-82M (an Apache-2.0 speech model) from the phonemes
below, taken apart with the WORLD vocoder, and put back together on the written notes: consonants keep their
length and land just before the beat, vowels are held, and the pitch follows the tune with a little vibrato.

    pip install onnxruntime pyworld soundfile scipy numpy
    python tools/sing_demo.py MODEL_FOLDER [recording ...]

MODEL_FOLDER holds ``model.onnx`` from huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX-timestamped (the one
that reports how long each phoneme lasts), its ``voices/*.bin``, and ``config.json`` from hexgrad/Kokoro-82M.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella import demo_song as D  # noqa: E402

SR = 24000
HOP = 0.005                            # WORLD's frame, seconds
#: The model reports each phoneme this much later than it is heard, seconds.
MODEL_LATE = 0.075
MODEL_HOP = 600                        # samples per unit of the model's phoneme durations

#: Each sung syllable as (onset, vowel, coda) in the model's phonemes. A leading space starts a word.
WORDS = """
 m.ˈɔ.ɹn  .ɪ.ŋ  k.ˈʌ.mz  .ˈɔ.n   ð.ə.  ɹ.ˈɪ.v  .ə.ɹ  ɹ.ˈO.d
 l.ˈI.t  .ɪ.z  sp.ˈɪ.l  .ɪ.ŋ   θɹ.ˈu.  ð.ə.  tɹ.ˈi.z
 .ˈɛ.v  ɹ.i.  v.ˈY.s  ð.ˈæ.t   w.ˌi.  k.ˈæ.ɹ  .i.  h.ˈO.m
 ɹ.ˈI.z  .ə.z  s.ˈɔ.ft  l.i.   .ˈɔ.n  ð.ə.  bɹ.ˈi.z
 s.ˈɪ.ŋ  .ɪ.t  .ˈW.t   l.ˈɛ.t  ð.ə.  h.ˈI.  n.ˈO.ts  ɹ.ˈɪ.ŋ
 .ˈɛ.v  ɹ.i.  h.ˈɑ.ɹt  .ˈɪ.n  .ə.   d.ˈɪ.f  ɹ.ə.nt  k.ˈi.
 h.ˈO.ld  ð.ə.  l.ˈI.n   .ˈæ.nd  ð.ə.  ɹ.ˈɛ.st  w.ˈɪ.l  s.ˈɪ.ŋ
 .ˈɔ.l  t.ə.  ɡ.ˈɛ.ð  .ə.ɹ   .ˈɪ.n  h.ˈɑ.ɹ  m.ə.  n.i.
"""
#: Syllables (counted from 0) that carry on the word before them.
INSIDE_WORD = {1, 6, 11, 16, 21, 24, 26, 39, 44, 56, 57, 60, 61}
#: Spoken after every phrase and thrown away: a voice fades and creaks on the last word it says.
CARRIER = " ænd nˈW."
WORDLESS = {"oo": ("", "ˈuː", ""), "doo": ("d", "ˈuː", "")}
DIPHTHONGS = set("AIOWYQ")

#: recording: (written part, model voice, seed, cents off, timing wobble in ms, vibrato in cents)
#: Lead 1 is the rough first try the lessons improve on; Lead 2 and 3 are the keepers.
RECORDINGS = {
    "lead-1": ("lead", "af_heart", 11, -22.0, 26.0, 22.0),
    "lead-2": ("lead", "af_heart", 12, 0.0, 6.0, 26.0),
    "lead-3": ("lead", "af_heart", 13, 0.0, 6.0, 26.0),
    "lead-punch-in": ("punch", "af_heart", 14, 0.0, 5.0, 26.0),
    "high-harmony": (0, "af_bella", 21, 0.0, 6.0, 14.0),
    "mid-harmony": (1, "bf_emma", 22, 0.0, 6.0, 14.0),
    "low-harmony": (2, "am_michael", 23, 0.0, 6.0, 14.0),
    "bass": (3, "am_fenrir", 24, 0.0, 5.0, 10.0),
}


def syllables() -> list[tuple[str, str, str]]:
    return [tuple(w.split(".")) for w in WORDS.split()]


class Speaker:
    def __init__(self, folder: Path, voice: str):
        import onnxruntime

        self.vocab = json.loads((folder / "config.json").read_text(encoding="utf-8"))["vocab"]
        self.model = onnxruntime.InferenceSession(str(folder / "model.onnx"))
        self.style = np.fromfile(folder / f"{voice}.bin", dtype=np.float32).reshape(-1, 1, 256)

    def say(self, syls, inside: list[bool], speed: float):
        """Speak syllables; returns the audio and, per syllable, its (onset, vowel, coda, end) times."""
        text, spans = "", []
        for k, parts in enumerate(syls):
            if k and not inside[k]:
                text += " "
            span = [len(text)]
            for part in parts:
                text += part
                span.append(len(text))
            spans.append(span)
        text += CARRIER
        ids = [self.vocab[c] for c in text]
        audio, lengths = self.model.run(None, {
            "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
            "style": self.style[len(ids)],
            "speed": np.array([speed], dtype=np.float32)})
        edges = np.concatenate([[0], np.cumsum(np.ravel(lengths))])[1:] * MODEL_HOP / SR - MODEL_LATE
        edges = np.maximum(edges, 0.0)
        return np.ravel(audio).astype(np.float64), [[float(edges[i]) for i in span] for span in spans]


def phrases(notes):
    """The part cut at its rests, where "oo" turns to words, and at each line of the words (two bars)."""
    out = []
    for note in notes:
        wordless = note.lyric in WORDLESS
        if out and note.start_beat - out[-1][-1].end_beat < 0.2 and (
                wordless or (out[-1][-1].lyric not in WORDLESS and note.start_beat % (2 * D.BAR))):
            out[-1].append(note)
        else:
            out.append([note])
    return out


def sing_phrase(speaker: Speaker, notes, syls, inside, rng, cents, wobble_ms, vibrato, hush):
    """One phrase on its notes. Returns (audio, start in seconds from beat 0)."""
    import pyworld
    from scipy.special import expit

    beat = 60.0 / D.BPM
    if notes[0].lyric in WORDLESS:                         # one good "oo", held and moved from note to note
        audio, spans = speaker.say([syls[0]] * 3, [False] * 3, 0.75)
        spans = [list(spans[1]) for _ in notes]
    else:
        audio, spans = speaker.say(syls, inside, 0.75)
    f0, times = pyworld.harvest(audio, SR, f0_floor=60, f0_ceil=500, frame_period=HOP * 1000)
    f0 = pyworld.stonemask(audio, f0, times, SR)
    spectrum = np.log(pyworld.cheaptrick(audio, f0, times, SR) + 1e-16)
    noise = pyworld.d4c(audio, f0, times, SR)

    lead_in, tail = 0.35, 0.25
    origin = notes[0].start_beat * beat - lead_in
    count = int((notes[-1].end_beat * beat - origin + tail) / HOP)
    clock = np.arange(count) * HOP
    on = [n.start_beat * beat - origin + rng.normal(0, wobble_ms / 1000) for n in notes]
    onset = [float(np.clip(s[1] - s[0], 0.0, 0.16)) for s in spans]
    coda = [float(np.clip(s[3] - s[2], 0.0, 0.17)) for s in spans]

    # The phoneme times are only good to a few hundredths of a second, and a vowel's end can be too quiet to
    # hold: keep the loud, voiced stretch around where each vowel should be.
    energy = np.log(np.mean(np.exp(spectrum), axis=1) + 1e-16)
    loudness = np.where(f0 > 0, energy, -20.0)
    for k, span in enumerate(spans):
        middle = (span[1] + span[2]) / 2
        i0 = int(max(0.0, min(span[1] - 0.02, middle - 0.05)) / HOP)
        i1 = int(max(span[2] + 0.02, middle + 0.05) / HOP) + 1
        part = loudness[i0:i1]
        top = i0 + int(np.argmax(part))
        low = high = top
        while low > i0 and loudness[low - 1] > loudness[top] - 1.6:
            low -= 1
        while high < i1 and high + 1 < len(loudness) and loudness[high + 1] > loudness[top] - 1.6:
            high += 1
        span[1], span[2] = low * HOP, max(high, low + 3) * HOP
        span[0], span[3] = min(span[0], span[1]), max(span[2], span[3])
    usual = np.median([energy[int((s[1] + s[2]) / 2 / HOP)] for s in spans])

    # Where in the speech each moment of the song comes from.
    song_t, speech_t, held = [0.0], [max(0.0, spans[0][0] - 0.05)], np.zeros(count, dtype=bool)
    gain = np.zeros(count)
    level = np.zeros(count)
    for k, (note, (s0, s1, s2, s3)) in enumerate(zip(notes, spans)):
        last = k + 1 == len(notes)
        stop = note.end_beat * beat - origin - 0.02 if last else on[k + 1] - onset[k + 1]
        gap = 0 if last else (notes[k + 1].start_beat - note.end_beat) * beat
        stop -= max(0.0, gap)
        coda[k] = min(coda[k], (stop - on[k]) * 0.35)
        vowel_end = stop - coda[k]
        length, room = s2 - s1, vowel_end - on[k]
        glide = any(c in DIPHTHONGS for c in syls[k][1])
        lo, hi = (0.25, 0.45) if glide else (0.4, 0.65)
        rise, fall = min(0.06, room * 0.25), min(0.16 if glide else 0.06, room * 0.35)
        song_t += [on[k] - onset[k], on[k], on[k] + rise, vowel_end - fall, vowel_end, stop]
        speech_t += [s0, s1, s1 + lo * length, s1 + hi * length, s2, s3]
        a, b = np.searchsorted(clock, [on[k] + 0.01, vowel_end - 0.01])
        held[a:b] = True
        # Speech is louder on some words than others: sung notes are evened out, then shaped by the part.
        i0, i1 = int((s1 + lo * length) / HOP), int((s1 + hi * length) / HOP) + 1
        a, b = np.searchsorted(clock, [on[k] - onset[k], stop])
        level[a:b] = -np.clip(np.mean(energy[i0:i1]), usual - 3, usual + 3)
        gain[a:b] = 20 * np.log10(note.velocity / 96)
    song_t, order = np.unique(np.maximum.accumulate(song_t), return_index=True)
    where = np.interp(clock, song_t, np.maximum.accumulate(np.array(speech_t))[order]) / HOP
    base = np.clip(where.astype(int), 0, len(f0) - 2)
    part = np.clip(where - base, 0, 1)[:, None]
    env = spectrum[base] * (1 - part) + spectrum[base + 1] * part
    air = noise[base] * (1 - part) + noise[base + 1] * part
    voiced = (f0[base] > 0) | held
    # Breathiness flickers in speech, and a held frame of it would drop the voice out of the note: vowels all
    # get this phrase's usual amount.
    clear = (f0 > 0) & (noise[:, 1] < 0.5)
    air[held] = np.median(noise[clear], axis=0)

    # The tune: glides between notes, a small scoop into the phrase, slow drift, and vibrato on long notes.
    pitch = np.full(count, float(notes[0].pitch))
    for k in range(1, len(notes)):
        step = notes[k].pitch - notes[k - 1].pitch
        pitch += step * expit((clock - on[k] + onset[k] * 0.3) / 0.013)
    pitch -= 0.7 * np.exp(-np.maximum(0, clock - on[0]) / 0.045)
    for k, note in enumerate(notes):
        a, b = np.searchsorted(clock, [on[k], on[k] + (note.end_beat - note.start_beat) * beat])
        t = clock[a:b] - on[k]
        depth = np.clip((t - 0.3) / 0.35, 0, 1) * vibrato / 100
        pitch[a:b] += depth * np.sin(2 * np.pi * rng.uniform(5.1, 5.6) * t) * np.clip((t[-1:] - t) / 0.08, 0, 1)
    knots = np.arange(0, count + 60, 60)
    pitch += np.interp(np.arange(count), knots, rng.normal(0, 0.035, len(knots))) + cents / 100
    hz = 440 * 2 ** ((pitch - 69) / 12)

    from scipy.ndimage import gaussian_filter1d, uniform_filter1d

    level = gaussian_filter1d(level, 6, mode="nearest") * 0.85
    swell = np.interp(np.arange(count), knots, rng.normal(0, 0.05, len(knots)))
    env = env + (level + swell + gaussian_filter1d(gain, 6) / 4.343)[:, None]
    # Hisses and bursts sit under the vowels, more so in the harmony: five singers' esses together are harsh.
    env -= (gaussian_filter1d(np.where(voiced, 0.0, 1.0), 2) * hush / 4.343)[:, None]
    env[held] = uniform_filter1d(env, 5, axis=0)[held]
    # WORLD puts the same energy in every pulse, so a high note comes out louder than a low one.
    env -= np.log(hz / 220.0)[:, None] * 0.5
    out = pyworld.synthesize(np.where(voiced, hz, 0.0), np.exp(env).copy(order="C"),
                             np.clip(air, 0, 1).copy(order="C"), SR, HOP * 1000)
    # A last pass over what came out, so no word sticks out or gets lost.
    t = np.arange(len(out)) / SR
    middles, trims = [], []
    for note, at in zip(notes, on):
        a, b = int((at + 0.03) * SR), int((at + (note.end_beat - note.start_beat) * beat * 0.75) * SR)
        middles.append((a + b) / 2 / SR)
        trims.append(20 * np.log10(0.1 / (np.std(out[a:b]) + 1e-6)) + 20 * np.log10(note.velocity / 96))
    out *= 10 ** (np.interp(t, middles, np.clip(trims, -20, 20)) * 0.85 / 20)
    end = notes[-1].end_beat * beat - origin
    fade = 0.18 if syls[-1][2] == "" else 0.06
    out *= np.clip((end + 0.04 - t) / fade, 0, 1) ** 1.3 * np.clip((t - on[0] + onset[0] + 0.02) / 0.03, 0, 1)
    return out, origin


def record(folder: Path, name: str) -> np.ndarray:
    from scipy.signal import butter, sosfilt, sosfiltfilt

    which, voice, seed, cents, wobble, vibrato = RECORDINGS[name]
    rng = np.random.default_rng(seed)
    speaker = Speaker(folder, voice)
    beat = 60.0 / D.BPM
    words = syllables()
    melody = D.melody_notes()
    sung = [n for n in melody if n.lyric != "oo"]
    if len(sung) != len(words):
        raise SystemExit(f"{len(sung)} syllables in the song but {len(words)} written in phonemes")
    index = {n.start_beat: k for k, n in enumerate(sung)}
    notes = melody if which in ("lead", "punch") else D.harmony_notes(which)
    shift = 0.0
    seconds = D.BARS * D.BAR * beat + 1.0
    if which == "punch":
        first, last = (D.beat_of_bar(b) for b in D.PUNCH_BARS)
        notes = [n for n in notes if first <= n.start_beat < last]
        shift = first * beat - D.PUNCH_LEAD_IN
        seconds = (last - first) * beat + D.PUNCH_LEAD_IN + 0.4
    out = np.zeros(int(seconds * SR) + SR)
    breath = butter(2, [900, 5000], btype="band", fs=SR, output="sos")
    before = -10.0
    for phrase in phrases(notes):
        syls = [WORDLESS.get(n.lyric) or words[index[n.start_beat]] for n in phrase]
        inside = [n.lyric not in WORDLESS and index[n.start_beat] in INSIDE_WORD for n in phrase]
        audio, start = sing_phrase(speaker, phrase, syls, inside, rng, cents, wobble, vibrato,
                                   6.0 if which in ("lead", "punch") else 10.0)
        at = int(round((start - shift) * SR))
        audio, at = audio[max(0, -at):], max(0, at)
        audio = audio[:len(out) - at]
        out[at:at + len(audio)] += audio
        onset = phrase[0].start_beat * beat - shift - 0.13
        room = onset - before
        if which != "punch" and room > 0.2 and onset > 0.3:        # a breath before the phrase
            n = int(min(0.32, room - 0.05) * SR)
            hiss = sosfilt(breath, rng.standard_normal(n + 500))[500:]
            shape = np.sin(np.pi * np.linspace(0, 1, n) ** 1.6) ** 2
            i = int(onset * SR) - n
            out[i:i + n] += 0.012 * hiss / np.std(hiss) * shape
        before = phrase[-1].end_beat * beat - shift
    out = sosfiltfilt(butter(2, 45 if which == 3 else 90, btype="high", fs=SR, output="sos"), out)
    out = out[:int(seconds * SR)]
    # Vowels come out at a set level (see sing_phrase); only the odd peak above 0.3 is rounded off.
    loud = np.abs(out)
    out = np.where(loud > 0.3, np.sign(out) * (0.3 + 0.25 * np.tanh((loud - 0.3) / 0.25)), out)
    return out.astype(np.float32)


def main() -> None:
    import soundfile as sf

    folder = Path(sys.argv[1])
    D.AUDIO_DIR.mkdir(exist_ok=True)
    for name in sys.argv[2:] or RECORDINGS:
        audio = record(folder, name)
        with sf.SoundFile(str(D.AUDIO_DIR / f"{name}.ogg"), "w", SR, 1, format="OGG", subtype="VORBIS",
                          compression_level=0.4) as f:
            for i in range(0, len(audio), 8192):
                f.write(audio[i:i + 8192])
        print(f"{name}: {len(audio) / SR:.1f} s")


if __name__ == "__main__":
    main()
