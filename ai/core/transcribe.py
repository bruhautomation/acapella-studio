"""
acapella2midi - turn an a cappella recording (MP3/WAV/FLAC/...) into one MIDI track per singer.

Pipeline
  1. Demucs splits the mix into stems. On a cappella music the vocal bass lands mostly in the
     "bass" stem, beatbox/vocal percussion in "drums", and the upper harmonies in "vocals"+"other".
  2. Bass line   -> pYIN monophonic pitch tracking on the bass stem.
  3. Upper parts -> Basic Pitch polyphonic transcription, then a voice-leading assignment step that
                    estimates how many singers there are and splits the notes into smooth,
                    non-crossing lines (top voice = Part 1).
  4. Percussion  -> onset detection on the drums stem, each hit classified as kick / snare / hi-hat.
  5. Writes a multi-track MIDI, one MIDI per part, a piano-roll PNG, the stems, and practice mixes.

All components are free and open source (Demucs: MIT, Basic Pitch: Apache-2.0, librosa: ISC,
pretty_midi: MIT).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, asdict
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import paths as _paths  # noqa: E402,F401  (offline mode + local model folders)

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import librosa  # noqa: E402
import pretty_midi  # noqa: E402
import soundfile as sf  # noqa: E402

SR = 44100


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    amp: float = 0.7

    @property
    def dur(self) -> float:
        return self.end - self.start


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- audio io
def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Return float32 array shaped (2, n) at `sr`."""
    try:
        y, _ = librosa.load(path, sr=sr, mono=False)
    except Exception:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, "decoded.wav")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", path, "-ar", str(sr), wav], check=True)
            y, _ = librosa.load(wav, sr=sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    return y[:2].astype(np.float32)


def write_audio(path: Path, y: np.ndarray, sr: int) -> Path:
    """Write MP3 if libsndfile supports it, else WAV. y is (n,) or (ch, n)."""
    from core.dsp import CEILING, limit

    y = limit(y, sr) if y.size and np.max(np.abs(y)) > CEILING else y  # never hard-clip; MP3 headroom
    data = y.T if y.ndim == 2 else y
    try:
        p = path.with_suffix(".mp3")
        sf.write(p, data, sr, format="MP3")
        return p
    except Exception:
        p = path.with_suffix(".wav")
        sf.write(p, data, sr, subtype="PCM_16")
        return p


# --------------------------------------------------------------------------- separation
def load_demucs(model_name: str):
    """Load a Demucs bag from models/demucs/<name>/ (yaml + safetensors). No network."""
    import yaml
    from demucs.apply import BagOfModels
    from demucs.hf import load_safetensors_model

    from core.paths import DEMUCS_DIR

    d = DEMUCS_DIR / model_name
    if not d.exists():
        raise FileNotFoundError(f"Demucs model '{model_name}' not found in {d}")
    bag = yaml.safe_load((d / f"{model_name}.yaml").read_text())
    models = [load_safetensors_model(d / f"{sig}.safetensors") for sig in bag["models"]]
    return BagOfModels(models, bag.get("weights"), bag.get("segment"))


def separate(y: np.ndarray, model_name: str, device: str) -> dict[str, np.ndarray]:
    import torch
    from demucs.apply import apply_model

    model = load_demucs(model_name)
    model.eval()
    wav = torch.tensor(y, dtype=torch.float32)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    with torch.no_grad():
        out = apply_model(model, wav[None], device=device, shifts=1, split=True, overlap=0.25, progress=True)[0]
    out = out * std + mean
    stems = {name: out[i].cpu().numpy() for i, name in enumerate(model.sources)}
    del model, out, wav
    free_gpu()
    return stems


def free_gpu():
    """Give cached GPU memory back so the next model (Whisper, SoulX-Singer) has the whole card."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def rms_db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)


# --------------------------------------------------------------------------- bass (monophonic)
def transcribe_mono(y: np.ndarray, sr: int, fmin: float, fmax: float, min_dur: float) -> tuple[list[Note], float]:
    """pYIN -> notes. Returns (notes, voiced_fraction)."""
    sr_low = 22050
    y = librosa.resample(y, orig_sr=sr, target_sr=sr_low)
    hop = 256
    f0, voiced, vprob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr_low, frame_length=2048, hop_length=hop,
                                     max_transition_rate=40.0)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    n = min(len(f0), len(rms))
    f0, voiced, rms = f0[:n], voiced[:n], rms[:n]
    gate = rms > (np.max(rms) * 10 ** (-40 / 20))
    voiced = voiced & gate & ~np.isnan(f0)
    midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), np.nan)
    times = librosa.frames_to_time(np.arange(n), sr=sr_low, hop_length=hop)
    dt = hop / sr_low

    notes: list[Note] = []
    seg: list[int] = []

    def close():
        if len(seg) * dt >= min_dur:
            p = int(round(np.median(midi[seg])))
            amp = float(np.clip(np.mean(rms[seg]) / (np.max(rms) + 1e-9) * 1.5, 0.15, 1.0))
            notes.append(Note(times[seg[0]], times[seg[-1]] + dt, p, amp))
        seg.clear()

    for i in range(n):
        if not voiced[i]:
            if seg:
                close()
            continue
        if seg and abs(midi[i] - np.median(midi[seg[-8:]])) > 0.75:
            close()
        seg.append(i)
    if seg:
        close()
    return merge_same_pitch(notes, gap=0.02), float(np.mean(voiced))


# --------------------------------------------------------------------------- upper voices (polyphonic)
def transcribe_poly(y_mono: np.ndarray, sr: int, onset_t: float, frame_t: float, min_dur: float,
                    fmin: float, fmax: float) -> list[Note]:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "upper.wav")
        sf.write(p, y_mono, sr)
        _, _, events = predict(p, ICASSP_2022_MODEL_PATH, onset_threshold=onset_t, frame_threshold=frame_t,
                               minimum_note_length=min_dur * 1000, minimum_frequency=fmin,
                               maximum_frequency=fmax, multiple_pitch_bends=False, melodia_trick=True)
    return [Note(float(s), float(e), int(p), float(a)) for s, e, p, a, *_ in events]


def overlap(a: Note, b: Note) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def clean_poly(notes: list[Note], bass: list[Note]) -> list[Note]:
    """Remove harmonic ghosts (octave/12th above a louder note) and bass bleed."""
    notes = sorted(notes, key=lambda n: n.start)
    keep = []
    for n in notes:
        ghost = False
        for m in notes:
            if m is n or m.amp <= n.amp:
                continue
            if n.pitch - m.pitch in (12, 19, 24) and overlap(n, m) > 0.6 * n.dur and n.amp < 0.3 * m.amp:
                ghost = True
                break
        if ghost:
            continue
        for b in bass:
            if overlap(n, b) > 0.5 * n.dur and (n.pitch == b.pitch or (n.pitch == b.pitch + 12 and n.amp < 0.35)):
                ghost = True
                break
        if bass and n.pitch < 48:  # below C3 with a dedicated bass singer -> almost always bass bleed
            ghost = True
        if not ghost:
            keep.append(n)
    return keep


def estimate_voice_count(notes: list[Note], hop: float = 0.05, pct: float = 90) -> tuple[int, dict]:
    if not notes:
        return 0, {}
    end = max(n.end for n in notes)
    grid = np.zeros(int(end / hop) + 1, dtype=int)
    for n in notes:
        grid[int(n.start / hop):int(n.end / hop) + 1] += 1
    active = grid[grid > 0]
    # largest c such that >= c notes sound together for at least `share` of the singing time
    share = 0.25
    k = max([c for c in range(1, int(active.max()) + 1) if np.mean(active >= c) >= share] or [1])
    k = int(np.clip(k, 1, 6))
    hist = {int(c): round(float(np.mean(active == c)), 3) for c in range(1, int(active.max()) + 1)}
    return k, hist


def kmeans_1d(x: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    order = np.argsort(x)
    cw = np.cumsum(w[order]) / w.sum()
    c = np.array([x[order][min(len(x) - 1, np.searchsorted(cw, (i + 0.5) / k))] for i in range(k)], dtype=float)
    for _ in range(20):
        lab = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
        for i in range(k):
            m = lab == i
            if m.any():
                c[i] = np.average(x[m], weights=w[m])
    return np.sort(c)[::-1]  # index 0 = highest voice


def assign_voices(notes: list[Note], K: int, min_dur: float) -> list[list[Note]]:
    """Split polyphonic notes into K monophonic lines (0 = top) using voice-leading costs."""
    voices: list[list[Note]] = [[] for _ in range(K)]
    if not notes or K == 0:
        return voices
    pitches = np.array([n.pitch for n in notes], float)
    w = np.array([n.dur for n in notes], float)
    centers = kmeans_1d(pitches, w, K)
    last_pitch = centers.copy()
    last_end = np.full(K, -1e9)

    notes = sorted(notes, key=lambda n: (n.start, -n.pitch))
    i = 0
    while i < len(notes):
        j = i + 1
        while j < len(notes) and notes[j].start - notes[i].start < 0.04:
            j += 1
        chord = {}
        for n in notes[i:j]:  # de-duplicate identical pitches in one onset cluster
            if n.pitch not in chord or n.dur > chord[n.pitch].dur:
                chord[n.pitch] = n
        chord = sorted(chord.values(), key=lambda n: -n.amp)[:K]
        chord.sort(key=lambda n: -n.pitch)
        i = j
        t = chord[0].start

        sounding = [bool(voices[k]) and voices[k][-1].end > t + 0.06 for k in range(K)]
        cur = [voices[k][-1].pitch if voices[k] else None for k in range(K)]

        def cost(n: Note, k: int) -> float:
            gap = max(0.0, t - last_end[k])
            leap = abs(n.pitch - last_pitch[k])
            c = np.exp(-gap / 3.0) * (leap + max(0, leap - 7)) + 0.35 * abs(n.pitch - centers[k])
            if sounding[k]:
                c += -15 if cur[k] == n.pitch else 25
            return c

        best, best_combo = None, None
        for combo in combinations(range(K), len(chord)):
            c = sum(cost(n, k) for n, k in zip(chord, combo))
            for n, k in zip(chord, combo):
                for u in range(K):
                    if u in combo or not sounding[u]:
                        continue
                    if u < k and n.pitch > cur[u]:
                        c += 6 * (n.pitch - cur[u]) + 6
                    if u > k and n.pitch < cur[u]:
                        c += 6 * (cur[u] - n.pitch) + 6
            if best is None or c < best:
                best, best_combo = c, combo

        for n, k in zip(chord, best_combo):
            if voices[k] and voices[k][-1].end > n.start:
                prev = voices[k][-1]
                if n.start - prev.start < min_dur:  # duplicate onset of the same event
                    if prev.pitch == n.pitch:
                        prev.end = max(prev.end, n.end)
                        last_end[k] = prev.end
                    continue
                prev.end = n.start  # new onset (re-sung syllable or new pitch) cuts the previous note
            voices[k].append(Note(n.start, n.end, n.pitch, n.amp))
            last_pitch[k] = n.pitch
            last_end[k] = n.end
            centers[k] = 0.95 * centers[k] + 0.05 * n.pitch

    return [[n for n in v if n.dur >= min_dur * 0.6] for v in voices]


def merge_same_pitch(notes: list[Note], gap: float) -> list[Note]:
    out: list[Note] = []
    for n in sorted(notes, key=lambda n: n.start):
        if out and out[-1].pitch == n.pitch and n.start - out[-1].end <= gap:
            out[-1].end = max(out[-1].end, n.end)
            out[-1].amp = max(out[-1].amp, n.amp)
        else:
            out.append(Note(n.start, n.end, n.pitch, n.amp))
    return out


# --------------------------------------------------------------------------- percussion
KICK, SNARE, HAT = 36, 38, 42


def transcribe_perc(y: np.ndarray, sr: int, sensitivity: float) -> list[Note]:
    sr_p = 22050
    y = librosa.resample(y, orig_sr=sr, target_sr=sr_p)
    hop = 256
    env = librosa.onset.onset_strength(y=y, sr=sr_p, hop_length=hop)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr_p, hop_length=hop, units="samples", backtrack=False,
                                    delta=0.07 / max(sensitivity, 0.05), wait=4)
    gmax = np.max(np.abs(y)) + 1e-9
    win = int(0.06 * sr_p)
    freqs = np.fft.rfftfreq(win, 1 / sr_p)
    hits = []
    for s in on:
        seg = y[s:s + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        peak = np.max(np.abs(seg)) / gmax
        if peak < 0.06:
            continue
        spec = np.abs(np.fft.rfft(seg * np.hanning(win))) ** 2
        tot = spec.sum() + 1e-12
        low = spec[freqs < 150].sum() / tot
        high = spec[freqs > 5000].sum() / tot
        if low > 0.40:
            p = KICK
        elif high > 0.35:
            p = HAT
        else:
            p = SNARE
        t = s / sr_p
        hits.append(Note(t, t + 0.1, p, float(np.clip(peak ** 0.5, 0.2, 1.0))))
    return hits


# --------------------------------------------------------------------------- naming / tempo / quantize
def range_label(median_pitch: float) -> str:
    if median_pitch >= 66:
        return "Soprano range"
    if median_pitch >= 61:
        return "Alto range"
    if median_pitch >= 56:
        return "Tenor range"
    if median_pitch >= 50:
        return "Baritone range"
    return "Bass range"


def detect_tempo(y_mono: np.ndarray, sr: int) -> tuple[float, float]:
    y = librosa.resample(y_mono, orig_sr=sr, target_sr=22050)
    tempo, beats = librosa.beat.beat_track(y=y, sr=22050, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    if not np.isfinite(tempo) or tempo <= 0:
        tempo = 120.0
    first = float(beats[0]) if len(beats) else 0.0
    return tempo, first


def quantize(notes: list[Note], tempo: float, phase: float, subdiv: int) -> list[Note]:
    step = 60.0 / tempo / (subdiv / 4)
    out = []
    for n in notes:
        s = phase + round((n.start - phase) / step) * step
        e = phase + round((n.end - phase) / step) * step
        if e <= s:
            e = s + step
        out.append(Note(max(0.0, s), e, n.pitch, n.amp))
    return merge_same_pitch(out, gap=0.0)


# --------------------------------------------------------------------------- outputs
def write_midi(path: Path, parts: list[tuple[str, list[Note], bool]], tempo: float) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    for name, notes, is_drum in parts:
        inst = pretty_midi.Instrument(program=0 if is_drum else 52, is_drum=is_drum, name=name)
        for n in notes:
            inst.notes.append(pretty_midi.Note(velocity=int(np.clip(30 + n.amp * 97, 1, 127)),
                                               pitch=int(n.pitch), start=n.start, end=n.end))
        pm.instruments.append(inst)
    pm.write(str(path))


def synth(notes: list[Note], sr: int, length: int, drum: bool = False) -> np.ndarray:
    out = np.zeros(length, np.float32)
    rng = np.random.default_rng(0)
    for n in notes:
        s = int(n.start * sr)
        if s >= length:
            continue
        if drum:
            L = min(int(0.15 * sr), length - s)
            t = np.arange(L) / sr
            if n.pitch == KICK:
                sig = np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
            elif n.pitch == HAT:
                noise = rng.standard_normal(L)
                sig = np.diff(noise, prepend=0) * 0.5 * np.exp(-t * 60)
            else:
                sig = (rng.standard_normal(L) * 0.6 + np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 25)
            out[s:s + L] += 0.5 * n.amp * sig
            continue
        e = min(length, int(n.end * sr))
        if e <= s:
            continue
        t = np.arange(e - s) / sr
        f = librosa.midi_to_hz(n.pitch)
        tone = np.zeros_like(t)
        for h in range(1, 7):
            if f * h < sr / 2:
                tone += np.sin(2 * np.pi * f * h * t) / h ** 1.3
        env = np.minimum(1, t / 0.03) * np.minimum(1, (t[-1] - t + 1e-3) / 0.05)
        out[s:e] += 0.25 * (0.4 + 0.6 * n.amp) * tone * env
    return out


def plot_roll(path: Path, parts: list[tuple[str, list[Note], bool]], title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pitched = [(nm, ns) for nm, ns, d in parts if not d]
    end = max([n.end for _, ns, _ in parts for n in ns] + [1])
    fig, ax = plt.subplots(figsize=(min(60, max(14, end / 6)), 7))
    colors = ["#d1495b", "#edae49", "#00798c", "#30638e", "#6a4c93", "#2a9d8f", "#003d5b"]
    for i, (nm, ns) in enumerate(pitched):
        c = colors[i % len(colors)]
        for n in ns:
            ax.add_patch(plt.Rectangle((n.start, n.pitch - 0.4), n.dur, 0.8, color=c, lw=0))
        ax.plot([], [], color=c, lw=6, label=nm)
    for nm, ns, d in parts:
        if d and ns:
            ax.scatter([n.start for n in ns], [{KICK: 26, SNARE: 28, HAT: 30}.get(n.pitch, 28) for n in ns],
                       s=6, color="#555", marker="|")
            ax.plot([], [], color="#555", label=nm + " (bottom strip)")
    ps = [n.pitch for _, ns in pitched for n in ns] or [60]
    ax.set_ylim(min(ps + [32]) - 6, max(ps) + 3)
    ax.set_xlim(0, end)
    ticks = list(range(24, 97, 12))
    ax.set_yticks(ticks)
    ax.set_yticklabels([pretty_midi.note_number_to_name(t) for t in ticks])
    ax.grid(axis="y", alpha=0.3)
    ax.set_xlabel("seconds")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in " -_()" else "_" for c in s).strip()


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Turn an a cappella recording into one MIDI track per singer.")
    ap.add_argument("input", help="audio file (mp3, wav, flac, m4a, ...)")
    ap.add_argument("-o", "--out", help="output folder (default: '<song> - parts' next to the input)")
    ap.add_argument("--voices", type=int, default=0,
                    help="number of UPPER (non-bass) voices; 0 = auto-detect (default)")
    ap.add_argument("--no-bass", action="store_true", help="no dedicated bass singer: treat all voices as harmony")
    ap.add_argument("--no-perc", action="store_true", help="skip vocal percussion / beatbox track")
    ap.add_argument("--force-perc", action="store_true", help="always write a percussion track")
    ap.add_argument("--no-separate", action="store_true", help="skip Demucs (faster, worse)")
    ap.add_argument("--model", default="htdemucs_ft", help="Demucs model: htdemucs_ft (best, default) or htdemucs (4x faster)")
    ap.add_argument("--quantize", type=int, default=0, choices=[0, 4, 8, 16, 32],
                    help="snap notes to a grid (16 = sixteenth notes). Default 0 = keep exact timing")
    ap.add_argument("--onset-threshold", type=float, default=0.5, help="Basic Pitch onset threshold (lower = more notes)")
    ap.add_argument("--frame-threshold", type=float, default=0.3, help="Basic Pitch frame threshold (lower = more notes)")
    ap.add_argument("--min-note", type=float, default=0.10, help="shortest note kept, seconds")
    ap.add_argument("--perc-sensitivity", type=float, default=1.0, help="higher = more beatbox hits detected")
    ap.add_argument("--no-practice", action="store_true", help="don't render practice audio")
    ap.add_argument("--cpu", action="store_true", help="force CPU for Demucs")
    a = ap.parse_args(argv)

    src = Path(a.input).expanduser().resolve()
    if not src.exists():
        log(f"File not found: {src}")
        return 1
    out = Path(a.out).resolve() if a.out else src.parent / f"{src.stem} - parts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stems").mkdir(exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)

    log(f"[1/6] Loading {src.name}")
    y = load_audio(str(src))
    mono = y.mean(0)
    dur = len(mono) / SR
    log(f"      {dur:.1f} s")

    if a.no_separate:
        log("[2/6] Separation skipped")
        stems = {"vocals": y, "other": np.zeros_like(y), "bass": y, "drums": y}
    else:
        import torch

        from core import paths

        device = "cpu" if a.cpu else paths.torch_device()
        log(f"[2/6] Separating stems with Demucs ({a.model}, {device})")
        stems = separate(y, a.model, device)
        for name, s in stems.items():
            write_audio(out / "stems" / name, s, SR)
    upper = (stems["vocals"] + stems["other"]).mean(0)
    bass_y = stems["bass"].mean(0)
    drums_y = stems["drums"].mean(0)
    mix_db = rms_db(mono)

    log("[3/6] Tracking the bass line")
    bass_notes: list[Note] = []
    has_bass = False
    if not a.no_bass:
        if a.no_separate:
            bass_notes, vf = [], 0.0
        else:
            bass_notes, vf = transcribe_mono(bass_y, SR, fmin=librosa.note_to_hz("B0"),
                                             fmax=librosa.note_to_hz("D4"), min_dur=a.min_note)
        bass_db = rms_db(bass_y) - mix_db
        has_bass = vf > 0.12 and bass_db > -24 and len(bass_notes) >= 8
        log(f"      bass stem level {bass_db:.1f} dB vs mix, voiced {vf:.0%} of the time, "
            f"{len(bass_notes)} notes -> {'bass singer found' if has_bass else 'no dedicated bass singer'}")
        if not has_bass:
            bass_notes = []
            upper = upper + bass_y if not a.no_separate else upper

    log("[4/6] Transcribing upper harmonies (Basic Pitch)")
    poly = transcribe_poly(upper, SR, a.onset_threshold, a.frame_threshold, a.min_note,
                           fmin=librosa.note_to_hz("C2" if not has_bass else "C3"), fmax=librosa.note_to_hz("C6"))
    raw_count = len(poly)
    poly = clean_poly(poly, bass_notes)
    k_auto, hist = estimate_voice_count(poly)
    K = a.voices if a.voices > 0 else k_auto
    log(f"      {raw_count} raw notes, {len(poly)} after cleanup")
    log(f"      simultaneous-note histogram {hist} -> {k_auto} upper voices"
        + (f" (overridden to {K})" if a.voices > 0 else ""))
    upper_parts = assign_voices(poly, K, a.min_note)

    log("[5/6] Vocal percussion")
    perc: list[Note] = []
    has_perc = False
    if not a.no_perc:
        perc_src = drums_y if not a.no_separate else librosa.effects.percussive(mono)
        perc = transcribe_perc(perc_src, SR, a.perc_sensitivity)
        drums_db = rms_db(drums_y) - mix_db
        rate = len(perc) / max(dur, 1)
        has_perc = a.force_perc or (rate > 0.5 and drums_db > -26)
        log(f"      drum stem level {drums_db:.1f} dB vs mix, {rate:.1f} hits/s -> "
            f"{'beatboxer found' if has_perc else 'no vocal percussion'}")
        if not has_perc:
            perc = []

    tempo, phase = detect_tempo(drums_y if has_perc else mono, SR)
    log(f"      tempo ~{tempo:.1f} BPM")

    # name parts top -> bottom
    parts: list[tuple[str, list[Note], bool]] = []
    for idx, ns in enumerate(upper_parts):
        if not ns:
            continue
        med = float(np.median([n.pitch for n in ns]))
        label = range_label(med)
        if not has_bass and idx == len(upper_parts) - 1 and K > 1:
            label = "Bass / lowest voice"
        parts.append((f"Part {len(parts) + 1} - {label}", ns, False))
    if has_bass:
        parts.append((f"Part {len(parts) + 1} - Bass", bass_notes, False))
    if has_perc:
        parts.append(("Vocal Percussion (beatbox)", perc, True))
    if a.quantize:
        parts = [(nm, quantize(ns, tempo, phase, a.quantize) if not d else ns, d) for nm, ns, d in parts]

    log("[6/6] Writing files")
    write_midi(out / f"{safe(src.stem)} - all parts.mid", parts, tempo)
    for nm, ns, d in parts:
        write_midi(out / "parts" / f"{safe(nm)}.mid", [(nm, ns, d)], tempo)
    plot_roll(out / "piano roll.png", parts, f"{src.stem} - {len(parts)} parts")

    summary = {"file": src.name, "duration_s": round(dur, 1), "tempo_bpm": round(tempo, 1),
               "singers_detected": len(parts), "upper_voices": K, "upper_voices_auto": k_auto,
               "has_bass_singer": bool(has_bass), "has_vocal_percussion": bool(has_perc), "polyphony_histogram": hist,
               "parts": []}
    for nm, ns, d in parts:
        info = {"name": nm, "notes": len(ns)}
        if ns and not d:
            ps = [n.pitch for n in ns]
            info.update(lowest=pretty_midi.note_number_to_name(min(ps)), highest=pretty_midi.note_number_to_name(max(ps)),
                        median=pretty_midi.note_number_to_name(int(np.median(ps))))
        summary["parts"].append(info)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    if not a.no_practice:
        sr_p = 22050
        L = int(dur * sr_p) + sr_p
        orig = librosa.resample(mono, orig_sr=SR, target_sr=sr_p)
        orig = np.pad(orig, (0, max(0, L - len(orig))))[:L]
        orig = orig / (np.max(np.abs(orig)) + 1e-9)
        synths = [synth(ns, sr_p, L, d) for _, ns, d in parts]
        full = sum(synths) if synths else np.zeros(L)
        (out / "practice").mkdir(exist_ok=True)
        write_audio(out / "practice" / "all parts (synth check)", full, sr_p)
        for (nm, ns, d), s in zip(parts, synths):
            s = s / (np.max(np.abs(s)) + 1e-9)
            write_audio(out / "practice" / f"{safe(nm)} + original", np.stack([0.8 * s + 0.3 * orig, 0.8 * s + 0.3 * orig]), sr_p)

    log("")
    log(f"Found {len(parts)} parts:")
    for p in summary["parts"]:
        rng = f"  {p.get('lowest', '')}-{p.get('highest', '')}" if "lowest" in p else ""
        log(f"   - {p['name']}: {p['notes']} notes{rng}")
    log(f"\nOutput: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
