"""Does the server's synth twin (StrataSynth.h) sound exactly like acapella/dsp/synth.py?

    .venv\\Scripts\\python.exe engine\\synth_parity.py

Renders the same notes, for every preset, in Python and in the server (offline,
through a Tracktion MIDI clip) and compares them. No audio device is used.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.audio.realtime import Connection  # noqa: E402
from acapella.dsp import synth  # noqa: E402

SR = 48000


def main() -> None:
    # Notes on exact sample boundaries, overlapping, across the range.
    raw = [(60, 0.10, 0.60, 100), (64, 0.35, 1.20, 80), (67, 0.90, 1.40, 127),
           (48, 1.50, 2.70, 60), (72, 2.00, 2.05, 110), (84, 2.40, 3.30, 90)]
    notes = [(p, round(a * SR) / SR, round(b * SR) / SR, v) for p, a, b, v in raw]
    length = 4.0
    conn = Connection()
    conn.start()
    worst = -999.0
    try:
        for preset in synth.PRESETS:
            py = synth.render([synth.SynthNote(int(round(a * SR)), int(round(b * SR)), p, v)
                               for p, a, b, v in notes], int(length * SR), SR, preset)
            out = Path(tempfile.mkdtemp()) / f"{preset}.wav"
            conn.call("synth_check", notes=[list(n) for n in notes], preset=preset,
                      length=length, file=str(out), rate=SR, timeout=60)
            eng, _ = sf.read(str(out), dtype="float32", always_2d=True)
            e = eng[:, 0]
            n = min(len(e), len(py))
            # Find any fixed offset first (MIDI timing), then compare.
            best = min(range(-4, 5), key=lambda k: float(np.sum((np.roll(e[:n], -k) - py[:n]) ** 2)))
            d = np.roll(e[:n], -best) - py[:n]
            rel = 20 * np.log10(np.sqrt(np.mean(d ** 2)) / np.sqrt(np.mean(py[:n] ** 2)) + 1e-30)
            worst = max(worst, rel)
            print(f"{preset:6s}: offset {best:+d} samples, max abs diff {np.max(np.abs(d)):.2e}, "
                  f"difference {rel:.1f} dB rel RMS, L==R {np.allclose(eng[:, 0], eng[:, 1])}")
    finally:
        conn.close()
    print(f"worst: {worst:.1f} dB")


if __name__ == "__main__":
    main()
