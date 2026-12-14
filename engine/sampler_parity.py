"""Does the server's sampler (StrataSampler.h) play exactly like acapella/dsp/sampler.py?

    .venv\\Scripts\\python.exe engine\\sampler_parity.py

Builds keymaps for every mode -- classic repitched, classic with pitch kept, one-shot,
slices (reversed, faded, gained, choked) -- renders the same notes in Python and in
the server (offline, through a Tracktion MIDI clip, no audio device) and compares.
Exit code 1 if any differs by more than -55 dB. Fired zones (one-shot, slices) agree to
float rounding (about -150 dB). Gated ones (classic) differ only round each note-off:
Tracktion delivers a MIDI clip's note-off 4 samples early, the same as for the built-in
synth (engine/synth_parity.py shows the same -65..-74 dB).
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
from acapella.core.model import SamplerSettings, SamplerSlice  # noqa: E402
from acapella.dsp import sampler  # noqa: E402
from acapella.dsp.synth import SynthNote  # noqa: E402

SR = 48000
LIMIT_DB = -55.0


def sound() -> np.ndarray:
    t = np.arange(int(1.6 * SR)) / SR
    env = np.exp(-((t % 0.4) / 0.12))
    return (0.4 * np.sin(2 * np.pi * 220 * t + 2 * np.sin(2 * np.pi * 3 * t)) * env).astype(np.float32)


def cases():
    yield "classic repitch", SamplerSettings(mode="classic", attack=0.01, decay=0.1, sustain=0.6, release=0.08), \
        [(60, 0.0, 0.5, 100), (67, 0.2, 0.9, 80), (48, 1.0, 1.6, 127), (84, 1.5, 1.7, 60)]
    yield "classic pitch kept", SamplerSettings(mode="classic", pitch_mode="preserve", release=0.05), \
        [(60, 0.0, 0.5, 100), (63, 0.4, 0.8, 90), (79, 0.9, 1.3, 70), (40, 1.2, 1.9, 110)]
    yield "one-shot", SamplerSettings(mode="oneshot", start=0.2, end=1.1, reverse=True, fade_out=0.05), \
        [(10, 0.0, 0.01, 127), (70, 0.5, 0.6, 64)]
    slices = [SamplerSlice(a, a + 0.4, gain_db=g, reverse=r, choke=c, fade_in=0.004, fade_out=0.02)
              for a, g, r, c in ((0.0, 0, False, 1), (0.4, -6, True, 1), (0.8, 3, False, 0), (1.2, 0, True, 2))]
    yield "slices", SamplerSettings(mode="slice", slices=slices, attack=0.001), \
        [(36, 0.0, 0.1, 127), (37, 0.15, 0.2, 100), (38, 0.3, 0.31, 90), (39, 0.5, 0.6, 80),
         (36, 0.9, 1.0, 127), (36, 1.05, 1.1, 60), (40, 1.3, 1.4, 127)]


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="sampler_parity_"))
    conn = Connection()
    conn.start()
    worst = -999.0
    try:
        for name, settings, raw in cases():
            km = sampler.build_keymap(settings, sound(), SR)
            spec = sampler.write_keymap(km, work, name, SR)
            notes = [(p, round(a * SR) / SR, round(b * SR) / SR, v) for p, a, b, v in raw]
            length = 3.0
            py = sampler.render(km, [SynthNote(int(round(a * SR)), int(round(b * SR)), p, v)
                                     for p, a, b, v in notes], int(length * SR), SR)
            out = work / f"{name}.wav"
            conn.call("synth_check", notes=[list(n) for n in notes], sampler=spec, preset="soft",
                      length=length, file=str(out), rate=SR, timeout=60)
            eng, _ = sf.read(str(out), dtype="float32", always_2d=True)
            e = eng[:, 0]
            n = min(len(e), len(py))
            best = min(range(-4, 5), key=lambda k: float(np.sum((np.roll(e[:n], -k) - py[:n]) ** 2)))
            d = np.roll(e[:n], -best) - py[:n]
            rel = 20 * np.log10(np.sqrt(np.mean(d ** 2)) / max(1e-12, np.sqrt(np.mean(py[:n] ** 2))) + 1e-30)
            worst = max(worst, rel)
            print(f"{name:20s}: offset {best:+d} samples, max abs diff {np.max(np.abs(d)):.2e}, "
                  f"difference {rel:.1f} dB rel RMS, L==R {np.allclose(eng[:, 0], eng[:, 1])}")
    finally:
        conn.close()
    print(f"worst: {worst:.1f} dB (limit {LIMIT_DB} dB)")
    return 0 if worst <= LIMIT_DB else 1


if __name__ == "__main__":
    sys.exit(main())
