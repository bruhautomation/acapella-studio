"""One sung melody -> notes, key and tempo (the "Arrange my melody" wizard's first step).

A solo take needs no singer separation: RMVPE follows the pitch (10 ms frames) and the same
note-making as the ensemble transcriber (core.ensemble.notes_from_curve) turns the curve into notes,
holding through vibrato and scoops and splitting repeated notes at a new syllable.

Usage:  python -m core.melody take.wav -o OUTDIR [--bpm 92 --first-beat 0.0]
        --bpm given (the song already has a tempo): the notes are only placed on it.
        no --bpm: the tempo and the first beat are found from the recording.
Writes  OUTDIR/result.json  {notes: [[start_s, end_s, pitch, amp]], tempo_bpm, first_beat_s, key, ...}
Progress lines on stdout:  PROGRESS <0..1> <message>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import paths  # noqa: E402,F401  (offline mode + vendor path)

import librosa  # noqa: E402
import numpy as np  # noqa: E402

from core.ensemble import FRAME, estimate_key, frame_energy_db, notes_from_curve, onsets, progress  # noqa: E402
from core.transcribe import detect_tempo, load_audio  # noqa: E402

SR = 16000
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def melody_notes(y: np.ndarray, sr: int, hz: np.ndarray, conf: np.ndarray):
    """(notes, tuning in semitones, voiced share) from an RMVPE curve of a solo voice."""
    n = len(hz)
    e = frame_energy_db(y, sr, n)
    on = onsets(y, sr, n)
    loud = np.percentile(e[hz > 0], 95) if (hz > 0).any() else 0.0
    voiced = (hz > 0) & (conf > 0.05) & (e > loud - 40)
    m = librosa.hz_to_midi(np.where(hz > 0, hz, 1.0))
    dev = m[voiced] - np.round(m[voiced])
    tuning = float(np.angle(np.mean(np.exp(2j * np.pi * dev))) / (2 * np.pi)) if voiced.any() else 0.0
    # A solo singer: a little quicker to change note than a separated choir part (no bleed to ride over),
    # breaths of 120 ms end a note, repeated notes split at a new syllable after 250 ms.
    notes = notes_from_curve(m, voiced, e, on, tuning, min_dur=0.09, change_frames=9, gap_frames=12,
                             merge_gap=0.05, split_min=0.25)
    return notes, tuning, float(voiced.mean()) if n else 0.0, (m - tuning, voiced)


def sung_pitch(note, curve) -> float:
    """The pitch actually sung on a note, in fractional semitones (tuning removed): the median of its
    voiced frames' middle half (the scoop in and the fall off left out)."""
    m, voiced = curve
    a, b = int(note.start / FRAME), max(int(note.start / FRAME) + 1, int(note.end / FRAME))
    seg = m[a:b][voiced[a:b]]
    if len(seg) >= 4:
        seg = seg[len(seg) // 4: len(seg) - len(seg) // 4]
    return float(np.median(seg)) if len(seg) else float(note.pitch)


def fix_octaves(notes, curve, jump: float = 10.0):
    """A note whose sung pitch (the middle of its curve) is an octave from the pitch it was given took
    its pitch from a stretch where the pitch tracker jumped an octave: give it the sung one."""
    for n in notes:
        sung = sung_pitch(n, curve)
        if abs(sung - n.pitch) >= jump:
            n.pitch = int(round(sung))
    return notes


def drop_faint(notes, amp_max: float = 0.2, max_dur: float = 0.4):
    """Short, faint notes (about 24 dB under the take's loud singing) are not the singer: another voice
    or a backing track leaking into the microphone, or the room, between phrases."""
    return [n for n in notes if not (n.amp <= amp_max and n.end - n.start < max_dur)]


def split_at_dips(notes, energy_db, min_part: float = 0.15, depth: float = 9.0):
    """Split a held note where the voice briefly drops away and comes back on the same pitch: the
    consonant between two syllables sung on one note ("twin-kle", "lit-tle"). The onset detector misses
    many of these on a soft voice; the loudness dip is the surer sign. A dip counts when it is ``depth``
    dB under the louder part of the singing on both sides and leaves at least ``min_part`` s each side."""
    from core.transcribe import Note

    out = []
    side = int(0.15 / FRAME)
    for n in notes:
        pieces = [(n.start, n.end)]
        changed = True
        while changed:
            changed = False
            for k, (s0, e0) in enumerate(pieces):
                a, b = int(round(s0 / FRAME)), int(round(e0 / FRAME))
                lo, hi = a + int(min_part / FRAME), b - int(min_part / FRAME)
                if hi <= lo or b > len(energy_db):
                    continue
                best, best_depth = None, depth
                for i in range(lo, hi):
                    left = energy_db[max(a, i - side):i]
                    right = energy_db[i + 1:min(b, i + 1 + side)]
                    if len(left) == 0 or len(right) == 0:
                        continue
                    d = min(float(np.percentile(left, 80)), float(np.percentile(right, 80))) - float(energy_db[i])
                    if d >= best_depth:
                        best, best_depth = i, d
                if best is not None:
                    # the new syllable starts where the voice comes back, not at the bottom of the dip
                    back = float(np.percentile(energy_db[best + 1:min(b, best + 1 + side)], 80)) - 6.0
                    j = best
                    while j + 1 < b - int(min_part / FRAME) and energy_db[j] < back:
                        j += 1
                    t = j * FRAME
                    pieces[k:k + 1] = [(s0, t), (t, e0)]
                    changed = True
                    break
        out += [Note(s0, e0, n.pitch, n.amp) for s0, e0 in pieces]
    return out


def place_syllable_starts(notes, energy_db, reach: float = 0.12, drop: float = 9.0):
    """Two touching notes on one pitch are two syllables: the second starts where the voice comes back
    after the consonant between them, not where an onset detector or a frame boundary happened to put
    the split (often at the start of the dip, a sixth of a beat early)."""
    r = int(reach / FRAME)
    for a, b in zip(notes, notes[1:]):
        if a.pitch != b.pitch or b.start - a.end > 0.02:
            continue
        t = int(round(b.start / FRAME))
        lo, hi = max(int(a.start / FRAME) + 1, t - r), min(int(b.end / FRAME) - 1, t + r)
        if hi - lo < 3 or hi > len(energy_db):
            continue
        seg = energy_db[lo:hi]
        k = lo + int(np.argmin(seg))
        after = energy_db[k:min(len(energy_db), k + int(0.15 / FRAME))]
        if len(after) == 0 or float(after.max()) - float(energy_db[k]) < drop:
            continue                                    # no real dip here: leave the split alone
        back = float(np.percentile(after, 80)) - 6.0
        j = k
        while j + 1 < hi and energy_db[j] < back:
            j += 1
        a.end = b.start = j * FRAME
    return notes


def _joined(a, b, energy_db, drop: float = 6.0) -> bool:
    """Whether two touching notes are one breath with no new syllable between: the loudness around
    where one meets the other stays within ``drop`` dB of the quieter note."""
    if energy_db is None:
        return True
    t = int(round(b.start / FRAME))
    w = int(0.04 / FRAME)
    seg = energy_db[max(0, t - w):t + w + 1]
    if len(seg) == 0:
        return True

    def level(n):
        x = energy_db[int(n.start / FRAME):max(int(n.start / FRAME) + 1, int(n.end / FRAME))]
        return float(np.median(x)) if len(x) else -120.0

    return float(seg.min()) >= min(level(a), level(b)) - drop


def tidy(notes, short: float = 0.16, join_gap: float = 0.06, glide: float = 0.24, energy_db=None):
    """Fold the scoops and glides of an untrained voice into the notes they lead to.

    A note shorter than ``short`` that touches a neighbour (gap under ``join_gap``) is a transition, not a
    sung note, when its pitch lies between its neighbours' (a slide on the way), or when it sits within a
    semitone of the neighbour it touches (a scoop or a wobble). It is absorbed by that neighbour: the
    longer one touching it, preferring the note it leads into (singers scoop up to a note). Shortest first,
    so a run of tiny pieces collapses onto the note they belong to.

    Up to ``glide`` long, sung in one breath with the note it leads into (no new syllable between, see
    _joined), two more shapes are transitions: a slide through a leap (between neighbours at least 3
    semitones apart) and a scoop up into the first note of a phrase."""
    from core.transcribe import Note

    out = [Note(n.start, n.end, n.pitch, n.amp) for n in notes]
    changed = True
    while changed:
        changed = False
        order = sorted(range(len(out)), key=lambda i: out[i].end - out[i].start)
        for i in order:
            n = out[i]
            dur = n.end - n.start
            if dur >= max(short, glide):
                break
            prev = out[i - 1] if i > 0 and n.start - out[i - 1].end < join_gap else None
            nxt = out[i + 1] if i + 1 < len(out) and out[i + 1].start - n.end < join_gap else None
            if prev is None and nxt is None:
                continue
            between = (prev is not None and nxt is not None
                       and min(prev.pitch, nxt.pitch) <= n.pitch <= max(prev.pitch, nxt.pitch))
            near = [x for x in (nxt, prev) if x is not None and abs(x.pitch - n.pitch) <= 1]
            if dur < short and between:
                into = nxt if (nxt.end - nxt.start) >= 0.6 * (prev.end - prev.start) else prev
            elif dur < short and near:
                into = max(near, key=lambda x: (x.end - x.start) + (0.05 if x is nxt else 0.0))
            elif (between and abs(nxt.pitch - prev.pitch) >= 3 and nxt.end - nxt.start > dur
                  and _joined(n, nxt, energy_db)):
                into = nxt                                           # a slide through a leap
            elif (prev is None and nxt is not None and 0 < nxt.pitch - n.pitch <= 12
                  and _joined(n, nxt, energy_db)):
                into = nxt                                           # a scoop up into a phrase
            elif nxt is not None and abs(nxt.pitch - n.pitch) <= 1 and nxt.end - nxt.start > dur \
                    and _joined(n, nxt, energy_db):
                into = nxt                                           # a slow scoop onto the note
            else:
                continue
            if into is nxt:
                nxt.start = n.start
            else:
                prev.end = n.end
            del out[i]
            changed = True
            break
    # neighbours that ended up on the same pitch with no gap and no new syllable between: one note
    merged = []
    for n in out:
        if merged and n.pitch == merged[-1].pitch and n.start - merged[-1].end < 0.02 \
                and _joined(merged[-1], n, energy_db):
            merged[-1].end = n.end
        else:
            merged.append(n)
    return merged


def clean(notes, y, curve):
    """The raw notes of a solo take made singable: octave slips fixed, leakage dropped, repeated notes
    split at their syllables, scoops and slides folded into the notes they lead to."""
    energy = frame_energy_db(y, SR, len(curve[0]))
    notes = fix_octaves(notes, curve)
    notes = drop_faint(notes)
    notes = split_at_dips(notes, energy)
    return place_syllable_starts(tidy(notes, energy_db=energy), energy)


def run(audio: str, out_dir: Path, bpm: float = 0.0, first_beat: float = 0.0) -> dict:
    from core import rmvpe

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    progress(0.05, "Loading the recording")
    stereo = load_audio(audio, 44100)
    mono44 = stereo.mean(0) if stereo.ndim > 1 else stereo
    y = librosa.resample(mono44, orig_sr=44100, target_sr=SR)
    dur = len(y) / SR
    progress(0.15, "Following the pitch of your voice")
    hz, conf = rmvpe.f0(y, SR)
    rmvpe.unload()
    np.savez_compressed(out_dir / "curve.npz", hz=hz, conf=conf)   # to re-make the notes without RMVPE
    progress(0.75, "Finding the notes")
    notes, tuning, voiced, curve = melody_notes(y, SR, hz, conf)
    raw_count = len(notes)
    notes = clean(notes, y, curve)
    if bpm and bpm > 0:
        tempo, phase, found = float(bpm), float(first_beat), False
    else:
        progress(0.85, "Finding the tempo")
        tempo, phase = detect_tempo(mono44, 44100)
        found = True
    key = estimate_key([("melody", notes, False)])
    pitches = [x.pitch for x in notes]
    result = {
        "source": str(audio), "duration_s": round(dur, 2), "tempo_bpm": round(tempo, 2), "tempo_found": found,
        "first_beat_s": round(phase, 3), "key": f"{NAMES[key[0]]} {key[1]}", "key_root": key[0],
        "key_mode": key[1], "tuning_cents": round(tuning * 100, 1), "voiced_share": round(voiced, 3), "raw_notes": raw_count,
        "sung_seconds": round(float(sum(x.end - x.start for x in notes)), 2),
        "lowest": int(min(pitches)) if pitches else None, "highest": int(max(pitches)) if pitches else None,
        "notes": [[round(x.start, 3), round(x.end, 3), int(x.pitch), round(float(x.amp), 3),
                   round(sung_pitch(x, curve), 2)] for x in notes],
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    progress(1.0, "Done")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--bpm", type=float, default=0.0)
    ap.add_argument("--first-beat", type=float, default=0.0)
    a = ap.parse_args(argv)
    try:
        r = run(a.audio, Path(a.out), a.bpm, a.first_beat)
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"ERROR {e}", flush=True)
        return 1
    print(f"{len(r['notes'])} notes, key {r['key']}, {r['tempo_bpm']} BPM, {r['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
