"""Calibrate Practice scoring on real singers with annotated parts (Dagstuhl ChoirSet).

    .venv\\Scripts\\python.exe tools\\practice_calibrate.py [seconds]

Each of the four single-singer microphone takes of Locus iste (soprano, alto,
tenor, bass) is run once through the live tracker in input-tap chunks. The same
readings are then scored under several rules -- own part, the part a semitone up,
and another singer's part -- so a rule can be judged by both what it accepts and
what it still rejects.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.core import practice as P  # noqa: E402
from acapella.dsp.live_pitch import LivePitch  # noqa: E402

DCS = Path(__file__).resolve().parents[1] / "ai" / "testdata" / "dcs"
SINGERS = {"S": "S2", "A": "A1", "T": "T1", "B": "B1"}


def notes(part: str):
    with open(DCS / f"DCS_LI_QuartetA_Take01_Stereo_STM_{part}.csv", newline="") as f:
        return [(float(a), float(b), int(round(float(p)))) for a, b, p in csv.reader(f)]


def readings(part: str, seconds: float):
    audio, sr = sf.read(str(DCS / f"DCS_LI_QuartetA_Take01_{SINGERS[part]}_DYN.wav"), dtype="float32", always_2d=True)
    x = audio.mean(axis=1)[: int(seconds * sr)]
    tracker = LivePitch(sr, window=int(round(sr * 2048 / 48000)))
    chunk = int(round(sr / 100.0))                      # the engine's input tap: ~100 pushes a second
    out = []
    for i in range(0, len(x), chunk):
        tracker.feed(x[i:i + chunk])
        midi, conf = tracker.current()
        out.append(((i + chunk) / sr, midi, conf))
    return out


def score(reads, targets, **rules) -> float | None:
    saved = {k: getattr(P, k) for k in rules}
    try:
        for k, v in rules.items():
            setattr(P, k, v)
        s = P.PracticeSession(targets)
        for t, m, c in reads:
            s.feed(t, m, c)
        return s.score()
    finally:
        for k, v in saved.items():
            setattr(P, k, v)


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 140.0
    parts = {p: notes(p) for p in SINGERS}
    reads = {p: readings(p, seconds) for p in SINGERS}
    rules = [("as shipped", {})] + [(label, r) for label, r in getattr(P, "CALIBRATION_RULES", [])]
    wrong = {"S": "B", "A": "T", "T": "S", "B": "A"}
    print(f"{'rule':38s} " + "  ".join(f"{p}:own  +1st  wrong" for p in SINGERS))
    for label, r in rules:
        cells = []
        for p in SINGERS:
            own = score(reads[p], parts[p], **r)
            up = score(reads[p], [(a, b, n + 1) for a, b, n in parts[p]], **r)
            other = score(reads[p], parts[wrong[p]], **r)
            cells.append(" ".join(f"{(v or 0) * 100:4.0f}%" for v in (own, up, other)))
        print(f"{label:38s} " + "  ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
