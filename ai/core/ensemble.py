"""A cappella recording -> one MIDI part per singer, plus each singer's separated audio.

  1. SepACap splits the mix into singers: lead, soprano, alto, tenor, bass, vocal percussion.
  2. RMVPE tracks the pitch of each singer (10 ms frames).
  3. Pitch curves become notes: tuning-corrected, held through vibrato, split on new syllables.
  4. Vocal percussion becomes kick / snare / hi-hat hits.

Usage:  python -m core.ensemble song.mp3 -o OUTDIR
Writes  OUTDIR/parts.mid, OUTDIR/stems/<part>.wav, OUTDIR/stems/Original.wav, OUTDIR/result.json
Progress lines on stdout:  PROGRESS <0..1> <message>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import paths  # noqa: E402,F401  (offline mode + vendor path)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

from core.transcribe import Note, detect_tempo, load_audio, transcribe_perc, write_midi  # noqa: E402

OUT_SR = 44100
FRAME = 0.01  # RMVPE hop
# SepACap stem -> part name, in score order (top to bottom)
PARTS = [("lead_vocal", "Lead"), ("soprano", "Soprano"), ("alto", "Alto"), ("tenor", "Tenor"), ("bass", "Bass")]
PERC = ("vocal_percussion", "Vocal Percussion")


_HOOK = None  # set by an app (Voice Lab) to show progress on screen


def set_progress_hook(fn) -> None:
    global _HOOK
    _HOOK = fn


def progress(frac: float, msg: str) -> None:
    print(f"PROGRESS {frac:.3f} {msg}", flush=True)
    if _HOOK is not None:
        try:
            _HOOK(frac, msg)
        except Exception:  # noqa: BLE001 - a display problem must not stop the work
            pass


# --------------------------------------------------------------------------- pitch curve -> notes
def frame_energy_db(y: np.ndarray, sr: int, n: int) -> np.ndarray:
    hop = int(sr * FRAME)
    e = librosa.feature.rms(y=y, frame_length=hop * 4, hop_length=hop, center=True)[0]
    e = 20 * np.log10(e + 1e-9)
    return np.pad(e, (0, max(0, n - len(e))), constant_values=-120)[:n]


def onsets(y: np.ndarray, sr: int, n: int) -> np.ndarray:
    """Frame indices where a new syllable starts (energy jump), for splitting repeated same-pitch notes."""
    hop = int(sr * FRAME)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_mels=64, fmax=4000)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, delta=0.25, wait=8, units="frames")
    return on[on < n]


def notes_from_curve(midi: np.ndarray, voiced: np.ndarray, energy_db: np.ndarray, onset_frames: np.ndarray,
                     tuning: float, min_dur: float = 0.08, change_frames: int = 6, gap_frames: int = 4,
                     merge_gap: float = 0.03, split_min: float | None = None) -> list[Note]:
    """Hysteresis note segmentation: a note holds its pitch through vibrato and scoops; it changes only when the
    curve sits >0.6 semitone away for `change_frames` frames; it ends at an unvoiced gap of `gap_frames`, and
    splits at a new syllable (onset) once it is `split_min` long (None = never split on onsets).
    Same-pitch notes less than `merge_gap` apart with no new syllable between are joined."""
    m = midi - tuning
    n = len(m)
    sm = m.copy()
    sm[voiced] = median_filter(m[voiced], size=5) if voiced.sum() > 5 else m[voiced]
    is_on = np.zeros(n, bool)
    is_on[onset_frames] = True
    notes: list[tuple[int, int, int]] = []
    cur, start, pend, gap = None, 0, 0, 0
    for i in range(n):
        if not voiced[i]:
            gap += 1
            if cur is not None and gap >= gap_frames:
                notes.append((start, i - gap + 1, cur))
                cur = None
            continue
        gap = 0
        p = int(round(sm[i]))
        if cur is None:
            cur, start, pend = p, i, 0
            continue
        if abs(sm[i] - cur) > 0.6:
            pend += 1
            if pend >= change_frames:
                s = i - pend + 1
                notes.append((start, s, cur))
                cur, start, pend = int(round(np.median(sm[s:i + 1]))), s, 0
        else:
            pend = 0
            if split_min is not None and is_on[i] and i - start >= int(split_min / FRAME):
                notes.append((start, i, cur))
                start = i
    if cur is not None:
        notes.append((start, n, cur))
    out = []
    peak = np.percentile(energy_db[voiced], 95) if voiced.any() else -20
    for s, e, p in notes:
        if (e - s) * FRAME < min_dur:
            continue
        seg = sm[s:e]
        seg = seg[voiced[s:e]]
        pitch = int(round(np.median(seg))) if len(seg) else p
        amp = float(np.clip(1 + (np.median(energy_db[s:e]) - peak) / 30, 0.15, 1.0))
        out.append(Note(s * FRAME, e * FRAME, pitch, amp))
    # absorb tiny same-pitch gaps that had no new syllable
    merged: list[Note] = []
    for nt in out:
        if merged and nt.pitch == merged[-1].pitch and nt.start - merged[-1].end < merge_gap and \
                not is_on[int(nt.start / FRAME)]:
            merged[-1].end = nt.end
        else:
            merged.append(nt)
    return merged


@dataclass
class Voicing:
    """When does a separated part count as singing at a given moment?"""
    conf: float = 0.05       # RMVPE confidence (tuned on real quartets: low wins; the loudness tests do the work)
    self_rel_db: float = -50  # loudness vs the part's own loud passages
    mix_rel_db: float = -40   # loudness vs the whole recording at that moment
    exclusive_db: float = 0.0  # >0: two parts on the same pitch, the one this much quieter is bleed
    exclusive_range: float = 0.0  # >0: two parts on the same pitch, the one for whom it is this many semitones
    #                               further from where it has been singing (last/next ~3 s) is bleed
    min_dur: float = 0.15
    stray_semis: float = 9.0  # >0: drop short notes this far from the part's local range (leakage)
    change_frames: int = 14  # 140 ms off the note before it counts as a new note (rides through vibrato/scoops)
    gap_frames: int = 25      # an unvoiced gap this long (x10 ms) ends a note (breaths and consonants do not)
    merge_gap: float = 0.03   # same pitch, no new syllable, closer than this: one note
    split_min: float | None = 0.3  # split a held note at a new syllable once it is this long (None: never)
    syllables: bool = True    # the solo-take cleanup too (core.melody): split repeated notes at the consonant
    #                           dip, fold slides and scoops into their notes (DCS note F1 0.25 -> 0.29)


def notes_from_curves(raw: dict, mix_db: np.ndarray, P: Voicing | None = None):
    """{part: (hz, conf, energy_db, onset_frames)} -> ({part: (notes, share of song active)}, tuning)."""
    P = P or Voicing()
    curves = {}
    for key, (hz, conf, e, on) in raw.items():
        n = len(hz)
        mdb = np.pad(mix_db, (0, max(0, n - len(mix_db))), constant_values=-120)[:n]
        loud = np.percentile(e[hz > 0], 95) if (hz > 0).any() else 0.0
        voiced = (hz > 0) & (conf > P.conf) & (e > loud + P.self_rel_db) & (e > mdb + P.mix_rel_db)
        curves[key] = [librosa.hz_to_midi(np.where(hz > 0, hz, 1.0)), voiced, e, on]
    if P.exclusive_db > 0:
        keys = list(curves)
        n = min(len(c[0]) for c in curves.values())
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ma, va, ea = curves[a][0][:n], curves[a][1][:n], curves[a][2][:n]
                mb, vb, eb = curves[b][0][:n], curves[b][1][:n], curves[b][2][:n]
                same = va & vb & (np.abs(ma - mb) < 0.5)
                curves[a][1][:n] &= ~(same & (ea < eb - P.exclusive_db))
                curves[b][1][:n] &= ~(same & (eb < ea - P.exclusive_db))
    if P.exclusive_range > 0:
        keys = list(curves)
        n = min(len(c[0]) for c in curves.values())
        centre = {}
        for k in keys:
            m, v = curves[k][0][:n], curves[k][1][:n]
            filled = np.where(v, m, np.nan)
            idx = np.where(v, np.arange(n), 0)
            np.maximum.accumulate(idx, out=idx)
            filled = np.where(np.isnan(filled), m[idx] if v.any() else 60.0, filled)
            centre[k] = median_filter(filled, size=601, mode="nearest")
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ma, va = curves[a][0][:n], curves[a][1][:n]
                mb, vb = curves[b][0][:n], curves[b][1][:n]
                same = va & vb & (np.abs(ma - mb) < 0.5)
                da, db = np.abs(ma - centre[a]), np.abs(mb - centre[b])
                curves[a][1][:n] &= ~(same & (da > db + P.exclusive_range))
                curves[b][1][:n] &= ~(same & (db > da + P.exclusive_range))
    # one tuning offset for the whole group (they tune to each other, not always to A440)
    dev = np.concatenate([m[v] - np.round(m[v]) for m, v, _, _ in curves.values() if v.any()] or [np.zeros(0)])
    tuning = float(np.angle(np.mean(np.exp(2j * np.pi * dev))) / (2 * np.pi)) if len(dev) else 0.0
    out = {}
    for key, (m, v, e, on) in curves.items():
        notes = notes_from_curve(m, v, e, on, tuning, P.min_dur, P.change_frames, P.gap_frames, P.merge_gap,
                                 P.split_min)
        if P.stray_semis > 0:
            notes = drop_strays(notes, P.stray_semis)
        if P.syllables and notes:
            from core import melody as _mel    # here: core.melody imports this module

            notes = _mel.split_at_dips(notes, e)
            notes = _mel.place_syllable_starts(_mel.tidy(notes, energy_db=e), e)
        out[key] = (notes, float(v.mean()))
    return out, tuning


def drop_strays(notes: list[Note], semis: float = 9.0, window: float = 6.0, max_dur: float = 0.5) -> list[Note]:
    """Remove short notes far from where the part is singing around them (leakage from another singer):
    more than `semis` semitones from the duration-weighted median of the notes within +-`window`/2 s."""
    if len(notes) < 5:
        return notes
    st = np.array([n.start for n in notes])
    keep = []
    for i, n in enumerate(notes):
        lo, hi = np.searchsorted(st, [n.start - window / 2, n.start + window / 2])
        idx = [j for j in range(lo, hi) if j != i]
        if not idx:
            keep.append(n)
            continue
        p = np.array([notes[j].pitch for j in idx])
        w = np.array([notes[j].end - notes[j].start for j in idx])
        order = np.argsort(p)
        cw = np.cumsum(w[order])
        centre = p[order][np.searchsorted(cw, cw[-1] / 2)]
        off = abs(n.pitch - centre)
        if off > semis and (n.end - n.start < max_dur or off > semis + 9):  # long notes only if very far out
            continue
        keep.append(n)
    return keep


def load_curves(out_dir: Path) -> tuple[dict, np.ndarray]:
    z = np.load(out_dir / "curves.npz")
    raw = {k: tuple(z[f"{k}_{f}"] for f in ("hz", "conf", "e", "on")) for k, _ in PARTS if f"{k}_hz" in z}
    return raw, z["mix_db"]


# --------------------------------------------------------------------------- key
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def estimate_key(parts) -> tuple[int, str]:
    """Krumhansl-Schmuckler key from duration-weighted pitch classes of all sung notes."""
    hist = np.zeros(12)
    for _, notes, drum in parts:
        if not drum:
            for n in notes:
                hist[n.pitch % 12] += n.end - n.start
    if hist.sum() == 0:
        return 0, "major"
    best = (-2.0, 0, "major")
    for root in range(12):
        for prof, mode in ((_MAJOR, "major"), (_MINOR, "minor")):
            r = float(np.corrcoef(hist, np.roll(prof, root))[0, 1])
            if r > best[0]:
                best = (r, root, mode)
    return best[1], best[2]


def write_midi_aligned(path: Path, parts, tempo: float, offset_s: float, key: tuple[int, str]) -> None:
    """MIDI with every note moved later by `offset_s`, so the song's first beat falls on a beat of the grid
    (bar lines then follow the music), plus a key signature."""
    import pretty_midi

    shifted = [(nm, [Note(n.start + offset_s, n.end + offset_s, n.pitch, n.amp) for n in notes], d)
               for nm, notes, d in parts]
    write_midi(path, shifted, tempo)
    pm = pretty_midi.PrettyMIDI(str(path))
    pm.key_signature_changes = [pretty_midi.KeySignature(key[0] + (12 if key[1] == "minor" else 0), 0.0)]
    pm.write(str(path))


# --------------------------------------------------------------------------- main
def run(audio_path: str, out_dir: Path, log=print) -> dict:
    from core import rmvpe
    from core import separate_singers as S

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stems").mkdir(exist_ok=True)
    progress(0.02, "Loading the recording")
    stereo = load_audio(audio_path, OUT_SR)
    mono = stereo.mean(0)
    dur = len(mono) / OUT_SR
    sf.write(out_dir / "stems" / "Original.wav", stereo.T, OUT_SR, subtype="PCM_16")

    progress(0.05, "Separating the singers")
    stems = S.separate(mono, OUT_SR, progress=lambda f: progress(0.05 + 0.55 * f, "Separating the singers"))
    S.unload()
    log(f"separated in {time.time() - t0:.0f} s")

    # pitch curves (saved, so note-making can be re-tuned without separating again)
    mix_db = frame_energy_db(librosa.resample(mono, orig_sr=OUT_SR, target_sr=S.SR), S.SR, int(dur / FRAME) + 1)
    raw = {}
    for k, (key, name) in enumerate(PARTS):
        progress(0.62 + 0.2 * k / len(PARTS), f"Following the {name.lower()} line")
        y = stems[key]
        hz, conf = rmvpe.f0(y, S.SR)
        n = len(hz)
        raw[key] = (hz, conf, frame_energy_db(y, S.SR, n), onsets(y, S.SR, n))
    rmvpe.unload()
    np.savez_compressed(out_dir / "curves.npz", mix_db=mix_db,
                        **{f"{k}_{f}": v for k, vals in raw.items() for f, v in zip(("hz", "conf", "e", "on"), vals)})

    found, tuning = notes_from_curves(raw, mix_db)
    log(f"group tuning: {tuning * 100:+.0f} cents from A440")

    parts: list[tuple[str, list[Note], bool]] = []
    report = []
    for key, name in PARTS:
        notes, active = found[key]
        if active < 0.04 or len(notes) < 8:
            log(f"{name}: not present ({active:.0%} of the song)")
            continue
        parts.append((name, notes, False))
        y = librosa.resample(stems[key], orig_sr=S.SR, target_sr=OUT_SR)
        sf.write(out_dir / "stems" / f"{name}.wav", y, OUT_SR, subtype="PCM_16")
        ps = [x.pitch for x in notes]
        report.append({"name": name, "notes": len(notes), "active": round(float(active), 3),
                       "lowest": librosa.midi_to_note(min(ps), unicode=False),
                       "highest": librosa.midi_to_note(max(ps), unicode=False),
                       "stem": f"stems/{name}.wav"})
        log(f"{name}: {len(notes)} notes, {report[-1]['lowest']}-{report[-1]['highest']}, sings {active:.0%} of the song")

    progress(0.86, "Finding the beatbox")
    perc_y = stems[PERC[0]]
    perc_on = 20 * np.log10(np.sqrt(np.mean(perc_y ** 2)) + 1e-9) > -45
    if perc_on:
        hits = transcribe_perc(perc_y, S.SR, 0.5)
        if len(hits) >= 16:
            parts.append((PERC[1], hits, True))
            sf.write(out_dir / "stems" / f"{PERC[1]}.wav", librosa.resample(perc_y, orig_sr=S.SR, target_sr=OUT_SR),
                     OUT_SR, subtype="PCM_16")
            report.append({"name": PERC[1], "notes": len(hits), "drum": True, "stem": f"stems/{PERC[1]}.wav"})
            log(f"{PERC[1]}: {len(hits)} hits")

    progress(0.92, "Finding the tempo")
    tempo, phase = detect_tempo(mono, OUT_SR)
    beat = 60.0 / tempo
    # delay everything (notes and, in the DAW, the audio) so a detected beat lands exactly on a grid beat
    offset = (beat - (phase % beat)) % beat
    key = estimate_key(parts)
    log(f"tempo {tempo:.1f} BPM, key {_NAMES[key[0]]} {key[1]}")
    write_midi_aligned(out_dir / "parts.mid", parts, tempo, offset, key)
    result = {"source": str(audio_path), "duration_s": round(dur, 2), "tempo_bpm": round(tempo, 2),
              "first_beat_s": round(phase, 3), "audio_offset_s": round(offset, 4),
              "key": f"{_NAMES[key[0]]} {key[1]}",
              "tuning_cents": round(tuning * 100, 1), "midi": "parts.mid",
              "original": "stems/Original.wav", "parts": report, "seconds": round(time.time() - t0, 1)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    progress(1.0, "Done")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    try:
        r = run(a.audio, Path(a.out))
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"ERROR {e}", flush=True)
        return 1
    print(json.dumps({"ok": True, "result": str(Path(a.out) / "result.json"), "seconds": r["seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
