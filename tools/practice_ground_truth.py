"""Practice mode on a real singer with known notes (Dagstuhl ChoirSet).

    .venv\\Scripts\\python.exe tools\\practice_ground_truth.py [seconds]

The soprano's single-singer microphone take of Bruckner's Locus iste is fed
through the live pitch tracker in the chunks the real-time engine's input tap
delivers (1600 samples at 48 kHz, every ~33 ms), and scored against her
annotated score notes. Controls: the same take against the notes a semitone up
(must score near 0), and the bass's take against the soprano's notes (wrong
part: must score low). Prints the score, the coverage and the time per chunk.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.core.practice import PracticeSession  # noqa: E402
from acapella.dsp.live_pitch import LivePitch  # noqa: E402

DCS = Path(__file__).resolve().parents[1] / "ai" / "testdata" / "dcs"


def notes(name: str) -> list[tuple[float, float, int]]:
    with open(DCS / name, newline="") as f:
        return [(float(a), float(b), int(round(float(p)))) for a, b, p in csv.reader(f)]


def run(wav: str, targets, seconds: float, shift: int = 0):
    audio, sr = sf.read(str(DCS / wav), dtype="float32", always_2d=True)
    x = audio.mean(axis=1)[: int(seconds * sr)]
    chunk = int(round(sr / 30.0))
    tracker = LivePitch(sr, window=int(round(sr * 2048 / 48000)))
    session = PracticeSession([(a, b, p + shift) for a, b, p in targets if a < seconds])
    spent = []
    for start in range(0, len(x), chunk):
        tracker.feed(x[start:start + chunk])
        t0 = time.perf_counter()
        midi, conf = tracker.current()
        now = (start + chunk) / sr                       # the newest sample: "now" on screen
        session.feed(now, midi, conf)
        spent.append(time.perf_counter() - t0)
    voiced = [r for r in session.history if r.status in ("green", "amber", "red")]
    on_notes = [r for r in session.history if r.target is not None]
    return session, len(voiced) / max(1, len(on_notes)), 1000 * float(np.mean(spent)), sr


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    soprano = notes("DCS_LI_QuartetA_Take01_Stereo_STM_S.csv")
    rows = [
        ("soprano vs her notes", "DCS_LI_QuartetA_Take01_S2_DYN.wav", soprano, 0),
        ("soprano vs notes +1 semitone", "DCS_LI_QuartetA_Take01_S2_DYN.wav", soprano, 1),
        ("bass vs soprano's notes", "DCS_LI_QuartetA_Take01_B1_DYN.wav", soprano, 0),
    ]
    for label, wav, targets, shift in rows:
        session, heard, ms, sr = run(wav, targets, seconds, shift)
        score = session.score()
        print(f"{label:30s}: {session.summary():>14s}  (pitch found on {heard:.0%} of note moments; "
              f"{ms:.2f} ms per chunk; {sr} Hz)")
        if shift == 0 and "soprano vs her" in label:
            for spot in session.weak_spots(3):
                print(f"    weak spot: {spot['note']} at {spot['start']:.1f}s, {spot['in_tune']:.0%} in tune, "
                      f"{spot['drift']} by {abs(spot['cents']):.0f} c on average")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
