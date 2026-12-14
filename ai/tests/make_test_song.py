"""Synthesize a fake a cappella song (3 harmony voices + bass + beatbox) with known ground-truth MIDI."""
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import lfilter, butter

SR = 44100
rng = np.random.default_rng(1)
TEMPO = 96
BEAT = 60 / TEMPO

# progression (one chord per bar of 4 beats): I  vi  IV  V  in C, voiced with smooth leading
# each voice: list of (pitch, beats)
top = [76, 76, 74, 72, 72, 72, 74, 76, 77, 76, 74, 74, 74, 72, 71, 71,
       76, 79, 77, 76, 76, 74, 72, 72, 72, 74, 76, 77, 79, 77, 74, 76]
mid = [72, 72, 71, 67, 69, 69, 71, 72, 72, 72, 69, 69, 67, 67, 67, 67,
       72, 72, 71, 72, 69, 71, 69, 69, 69, 69, 72, 72, 74, 71, 71, 72]
low = [67, 67, 67, 64, 64, 64, 65, 64, 65, 65, 65, 65, 62, 62, 62, 62,
       67, 67, 67, 67, 64, 64, 64, 64, 65, 65, 65, 65, 62, 65, 67, 67]
bass = [48, 48, 48, 48, 45, 45, 45, 47, 41, 41, 41, 43, 43, 43, 43, 43,
        48, 48, 52, 48, 45, 45, 45, 45, 41, 41, 45, 41, 43, 43, 43, 36]


def to_notes(seq, legato=0.92):
    """Merge repeated pitches into longer notes? No - singers re-articulate each beat in this test."""
    out, t = [], 0.0
    for p in seq:
        out.append((t, t + BEAT * legato, p))
        t += BEAT
    return out


FORMANTS = {"ah": [(730, 80), (1090, 90), (2440, 120)], "oo": [(300, 60), (870, 80), (2240, 120)],
            "ee": [(270, 60), (2290, 100), (3010, 120)], "oh": [(570, 70), (840, 80), (2410, 120)]}


def resonator(x, f, bw):
    r = np.exp(-np.pi * bw / SR)
    th = 2 * np.pi * f / SR
    return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def voice(notes, vowel, gain, length):
    out = np.zeros(length)
    for s, e, p in notes:
        i0, i1 = int(s * SR), int(e * SR)
        t = np.arange(i1 - i0) / SR
        f0 = pretty_midi.note_number_to_hz(p) * (1 + 0.006 * np.sin(2 * np.pi * 5.3 * t + rng.uniform(0, 6)) * np.minimum(1, t / 0.3))
        ph = 2 * np.pi * np.cumsum(f0) / SR
        src = sum(np.sin(h * ph) / h for h in range(1, 40) if h * f0.max() < SR / 2)  # sawtooth-ish glottal source
        sig = sum(resonator(src, f, bw) for f, bw in FORMANTS[vowel])
        sig += 0.01 * rng.standard_normal(len(sig))
        env = np.minimum(1, t / 0.05) * np.minimum(1, (t[-1] - t + 1e-3) / 0.06)
        out[i0:i1] += sig * env
    return gain * out / (np.max(np.abs(out)) + 1e-9)


def beatbox(length, bars):
    out = np.zeros(length)
    hits = []
    for b in range(bars * 8):
        t = b * BEAT / 2
        if b % 8 in (0, 3, 5):
            kind = 36
        elif b % 8 in (2, 6):
            kind = 38
        else:
            kind = 42
        hits.append((t, t + 0.1, kind))
        i0 = int(t * SR)
        n = int(0.18 * SR)
        tt = np.arange(n) / SR
        if kind == 36:
            s = np.sin(2 * np.pi * (45 + 90 * np.exp(-tt * 35)) * tt) * np.exp(-tt * 16)
        elif kind == 38:
            bb, aa = butter(2, [800 / (SR / 2), 6000 / (SR / 2)], "band")
            s = lfilter(bb, aa, rng.standard_normal(n)) * np.exp(-tt * 22) * 2
        else:
            bb, aa = butter(2, 7000 / (SR / 2), "high")
            s = lfilter(bb, aa, rng.standard_normal(n)) * np.exp(-tt * 70) * 1.5
        out[i0:i0 + n] += s[: max(0, min(n, length - i0))]
    return out / np.max(np.abs(out)), hits


def main(dst):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    parts = {"top": (to_notes(top), "ah", 0.55), "mid": (to_notes(mid), "oo", 0.45),
             "low": (to_notes(low), "oh", 0.45), "bass": (to_notes(bass), "oh", 0.6)}
    length = int((len(top) * BEAT + 1.5) * SR)
    mix = np.zeros(length)
    pm = pretty_midi.PrettyMIDI(initial_tempo=TEMPO)
    for name, (ns, vw, g) in parts.items():
        mix += voice(ns, vw, g, length)
        inst = pretty_midi.Instrument(52, name=name)
        inst.notes = [pretty_midi.Note(90, p, s, e) for s, e, p in ns]
        pm.instruments.append(inst)
    bb, hits = beatbox(length, len(top) // 4)
    mix += 0.55 * bb
    d = pretty_midi.Instrument(0, is_drum=True, name="perc")
    d.notes = [pretty_midi.Note(90, p, s, e) for s, e, p in hits]
    pm.instruments.append(d)
    mix = 0.9 * mix / np.max(np.abs(mix))
    stereo = np.stack([mix, mix], 1)
    sf.write(dst / "test_song.mp3", stereo, SR, format="MP3")
    pm.write(str(dst / "truth.mid"))
    print("wrote", dst / "test_song.mp3")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test_out")
