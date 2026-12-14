"""Scan audio files for clipping and static/noise bursts. Usage: python tests/audio_health.py <files or folders>"""
import sys
from pathlib import Path

import librosa
import numpy as np


def analyze(path: str) -> dict:
    y, sr = librosa.load(path, sr=None, mono=False)
    y = np.atleast_2d(y)
    nan = int(np.sum(~np.isfinite(y)))
    y = np.nan_to_num(y)
    peak = float(np.max(np.abs(y)))
    if peak < 1e-3:
        return {"peak": round(peak, 4), "silent": True, "clipped_samples": 0, "clip_runs": 0, "nan": nan,
                "static_bursts": 0, "burst_times": [], "garbled_secs": [], "dur": round(y.shape[1] / sr, 1)}
    clipped = int(np.sum(np.abs(y) >= 0.999))
    # runs of >=3 consecutive near-full-scale samples = audible clipping
    runs = 0
    for ch in y:
        hot = np.abs(ch) >= 0.98
        if hot.any():
            d = np.diff(np.concatenate([[0], hot.astype(int), [0]]))
            starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
            runs += int(np.sum(ends - starts >= 3))
    m = y.mean(0)
    hop = int(0.05 * sr)
    S = np.abs(librosa.stft(m, n_fft=2048, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    rms = np.sqrt(S.sum(0)) + 1e-12
    hf = S[freqs > 7000].sum(0) / (S.sum(0) + 1e-12)
    flat = librosa.feature.spectral_flatness(S=S)[0]
    # only audible frames: within 30 dB of the file's loud level
    ref = np.percentile(rms, 95)
    loud = rms > ref * 10 ** (-30 / 20)
    base_hf = np.median(hf[loud]) if loud.any() else 0
    burst = loud & (hf > max(0.25, base_hf * 4)) & (flat > 0.15)
    # garbled stretches: >=1 s where audible frames are mostly noise-like (flat spectrum)
    sec = max(1, int(1.0 * sr / hop))
    garbled = []
    for k in range(0, len(rms) - sec, sec // 2):
        lw = loud[k:k + sec]
        if lw.sum() > sec * 0.5 and np.median(flat[k:k + sec][lw]) > 0.12:
            garbled.append(round(k * hop / sr, 1))
    times = librosa.frames_to_time(np.where(burst)[0], sr=sr, hop_length=hop)
    # merge burst frames into events
    events = []
    for t in times:
        if events and t - events[-1][1] < 0.2:
            events[-1][1] = t
        else:
            events.append([t, t])
    return {"peak": round(peak, 3), "clipped_samples": clipped, "clip_runs": runs, "nan": nan,
            "static_bursts": len(events), "burst_times": [float(round(a, 1)) for a, _ in events[:8]],
            "garbled_secs": garbled[:10], "dur": round(m.size / sr, 1)}


if __name__ == "__main__":
    files = []
    for a in sys.argv[1:]:
        p = Path(a)
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in (".wav", ".mp3", ".flac")) if p.is_dir() else [p]
    for f in files:
        r = analyze(str(f))
        flag = "SILENT " if r.get("silent") else "BAD " if r["clip_runs"] > 10 or r["static_bursts"] > 3 or r["nan"] or r["garbled_secs"] else "ok  "
        print(f"{flag}{f.name[:52]:52s} {r}")
