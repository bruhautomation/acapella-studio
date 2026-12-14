"""Do the C++ voice effects (StrataVoxFx.h) give the same samples as acapella/fx/voxfx.py?

    .venv\\Scripts\\python.exe engine\\fx\\voxfx_parity.py [--exe PATH]

Each effect, at its defaults and at a second setting (every preset and character),
mono and stereo, at two block sizes, through strata_fx_render; the vocoder keyed by a
second signal too. Prints the difference in dB relative to the output's RMS (below
-100 dB is float rounding). Exit code 1 if any is worse than -80 dB.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from acapella.fx.chain import apply_chain  # noqa: E402
from engine.fx.fx_parity import DEFAULT_EXE, run_cli, slot, to_fxchain, chain_dict  # noqa: E402

LIMIT_DB = -80.0
CASES = [
    ("ensemble", {}), ("ensemble", {"rate_hz": 2.3, "depth_ms": 8.0, "spread": 0.3, "mix": 0.9}),
    ("flanger", {}), ("flanger", {"feedback": -0.8, "depth": 1.0, "delay_ms": 7.0}),
    ("saturator", {}), ("saturator", {"character": "tube", "drive_db": 24, "tone": 0.7}),
    ("saturator", {"character": "fuzz", "drive_db": 30, "tone": -0.5, "mix": 0.6}),
    ("harmonizer", {}), ("harmonizer", {"voice1_st": -12, "voice2_st": 12, "voice2_db": 0, "window_ms": 25}),
    ("vocoder", {}), ("vocoder", {"bands": 32, "noise": 0.4, "attack_ms": 1, "release_ms": 200}),
    ("space_reverb", {}), ("space_reverb", {"preset": "Room", "size": 0.2, "decay_s": 0.6, "predelay_ms": 0}),
    ("space_reverb", {"preset": "Plate", "size": 1.0, "decay_s": 6.0, "damping": 0.9, "width": 0.3}),
]


def signal(sr: int, seconds: float, channels: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    voice = 0.25 * np.sin(2 * np.pi * 196 * t + 3 * np.sin(2 * np.pi * 5 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t))
    voice += 0.05 * rng.standard_normal(t.size) * (np.sin(2 * np.pi * 2 * t) > 0.6)       # "consonants"
    cols = [voice * (1.0 if c == 0 else 0.8) + 0.02 * c * np.sin(2 * np.pi * 440 * t) for c in range(channels)]
    return np.stack(cols, axis=1).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    args = ap.parse_args()
    sr = 48000
    work = Path(tempfile.mkdtemp(prefix="voxfx_parity_"))
    worst = -999.0
    for channels in (1, 2):
        audio = signal(sr, 3.0, channels)
        wav = work / f"in{channels}.wav"
        sf.write(str(wav), audio, sr, subtype="FLOAT")
        key = signal(sr, 3.0, 1, seed=7)[:, 0] * 0.0 + 0.3 * np.sign(np.sin(2 * np.pi * 110 * np.arange(3 * sr) / sr))
        key_wav = work / "key.wav"
        sf.write(str(key_wav), key.astype(np.float32), sr, subtype="FLOAT")
        for i, (name, params) in enumerate(CASES):
            keyed = [False, True] if name == "vocoder" else [False]
            for use_key in keyed:
                p = dict(params)
                if use_key:
                    p["sidechain"] = "key"
                chain = chain_dict([slot("s1", name, p)])
                py = apply_chain(audio, sr, to_fxchain(chain), sidechain=key[:, None] if use_key else None)
                py = np.asarray(py, dtype=np.float32).reshape(audio.shape[0], -1)
                for block in (512, 97):
                    tag = f"{name}{i}-{channels}-{block}-{int(use_key)}"
                    cpp, _info = run_cli(args.exe, wav, chain, work, tag, block=block,
                                         sidechain=key_wav if use_key else None)
                    n = min(len(cpp), len(py))
                    d = cpp[:n, : py.shape[1]] - py[:n]
                    ref = float(np.sqrt(np.mean(py[:n] ** 2))) or 1e-12
                    rel = 20 * np.log10(max(1e-30, float(np.sqrt(np.mean(d ** 2)))) / ref)
                    worst = max(worst, rel)
                    print(f"{name:12s} {str(params)[:46]:46s} ch{channels} blk{block:4d}"
                          f"{' keyed' if use_key else '      '}  diff {rel:7.1f} dB  max {np.max(np.abs(d)):.1e}")
    print(f"worst: {worst:.1f} dB (limit {LIMIT_DB} dB)")
    return 0 if worst <= LIMIT_DB else 1


if __name__ == "__main__":
    sys.exit(main())
