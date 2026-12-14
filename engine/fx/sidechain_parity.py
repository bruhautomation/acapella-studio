"""Sidechain parity: Compressor / Noise Gate keyed by a sidechain, Python vs C++.

Usage (from the repo root):
    .venv\\Scripts\\python.exe engine\\fx\\sidechain_parity.py [--exe PATH] [--workdir DIR] [--no-md]

Three checks, each over several threshold / ratio / attack / release settings, mono and stereo,
44.1 and 48 kHz:

  * py-vs-cpp: a vocal-like signal keyed by a pulsing kick-like signal, through
    acapella.fx.chain.apply_chain(..., sidechain=key) (acapella/fx/dynamics.py) and through
    strata_fx_render --sidechain (StrataFx.cpp SidechainDynamicsFx). Key layouts: mono key on a mono
    part, mono key on a stereo bus, stereo key on a stereo bus (per channel), stereo key on a mono
    part (averaged). Plus a keyed chain (high-pass -> keyed compressor -> keyed gate at wet 0.7) and
    odd block sizes.
  * py-self-vs-pedalboard: dynamics.process_sidechain(x, key=x) against pedalboard's Compressor /
    NoiseGate -- the evidence that the keyed algorithm is JUCE's.
  * cpp-self-vs-pedalboard: the C++ chain keyed by its own input against pedalboard.

Target: below -100 dB rms(diff) / rms(reference). The results go to engine/fx/PARITY_SIDECHAIN.md
and into the "Sidechain" section of engine/fx/PARITY.md (fx_parity.py includes that file whenever
it regenerates PARITY.md).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pedalboard as pb
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import fx_parity as fp  # noqa: E402
from acapella.fx.chain import apply_chain  # noqa: E402
from acapella.fx.dynamics import process_sidechain  # noqa: E402

TARGET_DB = -100.0
SECTION_BEGIN = "<!-- sidechain-parity:begin -->"
SECTION_END = "<!-- sidechain-parity:end -->"

SETTINGS: dict[str, list[tuple[str, dict]]] = {
    "compressor": [
        ("duck hard", {"threshold_db": -30.0, "ratio": 8.0, "attack_ms": 1.0, "release_ms": 60.0}),
        ("duck medium", {"threshold_db": -20.0, "ratio": 4.0, "attack_ms": 10.0, "release_ms": 150.0}),
        ("pump", {"threshold_db": -40.0, "ratio": 20.0, "attack_ms": 0.1, "release_ms": 30.0}),
        ("gentle", {"threshold_db": -12.0, "ratio": 1.6, "attack_ms": 30.0, "release_ms": 250.0}),
    ],
    "gate": [
        ("key opens", {"threshold_db": -30.0, "ratio": 10.0, "attack_ms": 0.5, "release_ms": 50.0}),
        ("soft", {"threshold_db": -45.0, "ratio": 4.0, "attack_ms": 2.0, "release_ms": 200.0}),
        ("tight", {"threshold_db": -20.0, "ratio": 20.0, "attack_ms": 0.1, "release_ms": 10.0}),
    ],
}
#: (label, main channels, key channels)
LAYOUTS = [("mono part, mono key", 1, 1), ("stereo bus, mono key", 2, 1),
           ("stereo bus, stereo key", 2, 2), ("mono part, stereo key", 1, 2)]
RATES = (44100, 48000)
SECONDS = 8.0


# --------------------------------------------------------------------------------------------
def vocal_signal(sr: int, channels: int, seconds: float = SECONDS) -> np.ndarray:
    """Sung-vowel-like: a vibrato harmonic series through two formant-ish peaks, in phrases with
    breaths between them, a little noise; channels differ (pitch, phase)."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    out = np.zeros((n, channels))
    for c in range(channels):
        rng = np.random.default_rng(77 + c)
        f0 = (196.0 + 24.0 * c) * (1 + 0.012 * np.sin(2 * np.pi * 5.2 * t + c))
        phase = 2 * np.pi * np.cumsum(f0) / sr
        x = np.zeros(n)
        for k in range(1, 20):
            fk = k * f0.mean()
            amp = 1.0 / k * (1 + 3 * np.exp(-((fk - 700) / 250) ** 2) + 2 * np.exp(-((fk - 1200) / 300) ** 2))
            x += amp * np.sin(k * phase + 0.3 * k * c)
        x += 0.02 * rng.standard_normal(n)
        phrase = np.clip(np.sin(np.pi * (t % 2.5) / 2.2), 0.0, 1.0) ** 0.3 * ((t % 2.5) < 2.2)
        x *= phrase * (0.7 + 0.3 * np.sin(2 * np.pi * 0.31 * t + c))
        out[:, c] = x
    out *= 0.35 / np.max(np.abs(out))
    return out.astype(np.float32)


def kick_signal(sr: int, channels: int, seconds: float = SECONDS) -> np.ndarray:
    """Pulsing kick: a pitch-dropping decaying sine every beat (118 bpm) with a click; channel 2 is
    off-beat and quieter, so a stereo key keys each channel differently."""
    n = int(sr * seconds)
    out = np.zeros((n, channels))
    length = int(0.25 * sr)
    tt = np.arange(length) / sr
    thump = np.sin(2 * np.pi * (45 + 110 * np.exp(-tt * 35)) * tt) * np.exp(-tt * 14)
    thump[: int(0.002 * sr)] += 0.3 * np.random.default_rng(5).standard_normal(int(0.002 * sr))
    period = int(sr * 60.0 / 118.0)
    for c in range(channels):
        offset = 0 if c == 0 else period // 2
        level = 0.9 if c == 0 else 0.5
        for start in range(offset, n - length, period):
            out[start:start + length, c] += level * thump
    return out.astype(np.float32)


def write(path: Path, x: np.ndarray, sr: int) -> Path:
    sf.write(str(path), x, sr, subtype="FLOAT")
    return path


def compare(ref: np.ndarray, test: np.ndarray) -> tuple[float, float, float]:
    return fp.compare(ref, test)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


# --------------------------------------------------------------------------------------------
class Row:
    def __init__(self, check: str, effect: str, case: str, sr: int, layout: str, max_abs: float, diff_db: float,
                 ref_db: float, block: int = 512, reduction_db: float | None = None):
        self.check, self.effect, self.case, self.sr, self.layout = check, effect, case, sr, layout
        self.max_abs, self.diff_db, self.ref_db, self.block, self.reduction_db = max_abs, diff_db, ref_db, block, reduction_db

    def line(self) -> str:
        red = "" if self.reduction_db is None else f"{self.reduction_db:.1f}"
        return (f"| {self.check} | {self.effect} | {self.case} | {self.sr} | {self.layout} | {self.block} | "
                f"{self.max_abs:.2e} | {fp.fmt_db(self.diff_db)} | {self.ref_db:.1f} | {red} |")


def report(row: Row, t0: float) -> Row:
    print(f"  {row.check:22s} {row.effect:10s} {row.case:14s} {row.sr:5d} {row.layout:24s} b{row.block:<5d}"
          f" max {row.max_abs:9.2e} {fp.fmt_db(row.diff_db):>8s} dB ({time.perf_counter() - t0:.1f}s)", flush=True)
    return row


def run(exe: Path, work: Path) -> list[Row]:
    rows: list[Row] = []
    for sr in RATES:
        vocals = {ch: vocal_signal(sr, ch) for ch in (1, 2)}
        kicks = {ch: kick_signal(sr, ch) for ch in (1, 2)}
        vwav = {ch: write(work / f"vocal_{sr}_{ch}.wav", vocals[ch], sr) for ch in (1, 2)}
        kwav = {ch: write(work / f"kick_{sr}_{ch}.wav", kicks[ch], sr) for ch in (1, 2)}

        for effect, settings in SETTINGS.items():
            for si, (label, params) in enumerate(settings):
                keyed = fp.chain_dict([fp.slot("s", effect, {**params, "sidechain": "kick"})])
                for li, (layout, mch, kch) in enumerate(LAYOUTS):
                    t0 = time.perf_counter()
                    main, key = vocals[mch], kicks[kch]
                    ref = np.asarray(apply_chain(main, sr, fp.to_fxchain(keyed), sidechain=key), dtype=np.float32)
                    test, _ = fp.run_cli(exe, vwav[mch], keyed, work, f"sc_{effect}_{si}_{sr}_{li}",
                                         sidechain=kwav[kch])
                    mx, rel, ref_db = compare(ref, test)
                    red = fp.db(rms(ref) / rms(main))
                    rows.append(report(Row("py-vs-cpp", effect, label, sr, layout, mx, rel, ref_db, reduction_db=red), t0))

                # sidechain == main  =>  pedalboard (Python and C++)
                cls = pb.Compressor if effect == "compressor" else pb.NoiseGate
                for ch in (1, 2):
                    t0 = time.perf_counter()
                    x = vocals[ch] + kicks[1] * np.float32(0.6)
                    xw = write(work / f"self_{sr}_{ch}.wav", x, sr)
                    ref = cls(**params).process(x, sr, reset=True)
                    py = process_sidechain(effect, x, x, sr, params["threshold_db"], params["ratio"],
                                           params["attack_ms"], params["release_ms"])
                    mx, rel, ref_db = compare(ref, py)
                    rows.append(report(Row("py-self-vs-pedalboard", effect, label, sr, f"{ch}ch, key = input",
                                           mx, rel, ref_db), t0))
                    t0 = time.perf_counter()
                    cpp, _ = fp.run_cli(exe, xw, keyed, work, f"self_{effect}_{si}_{sr}_{ch}", sidechain=xw)
                    mx, rel, ref_db = compare(ref, cpp)
                    rows.append(report(Row("cpp-self-vs-pedalboard", effect, label, sr, f"{ch}ch, key = input",
                                           mx, rel, ref_db), t0))

        # a keyed chain, and block-size independence
        chain = fp.chain_dict([
            fp.slot("hp", "highpass", {"cutoff_frequency_hz": 120.0}),
            fp.slot("c", "compressor", {**SETTINGS["compressor"][1][1], "sidechain": "kick"}),
            fp.slot("g", "gate", {**SETTINGS["gate"][1][1], "sidechain": "kick"}, wet=0.7),
            fp.slot("e", "peak_eq", {"gain_db": 3.0}),
        ], input_gain_db=-2.0, output_gain_db=1.5)
        for block in ((512,) if sr != RATES[0] else (512, 64, 1000, 4096)):
            for layout, mch, kch in (LAYOUTS[0], LAYOUTS[2]):
                t0 = time.perf_counter()
                ref = np.asarray(apply_chain(vocals[mch], sr, fp.to_fxchain(chain), sidechain=kicks[kch]),
                                 dtype=np.float32)
                test, _ = fp.run_cli(exe, vwav[mch], chain, work, f"scchain_{sr}_{mch}_{kch}_{block}", block=block,
                                     sidechain=kwav[kch])
                mx, rel, ref_db = compare(ref, test)
                rows.append(report(Row("py-vs-cpp", "chain", "hp>comp>gate", sr, layout, mx, rel, ref_db, block), t0))
    return rows


def markdown(rows: list[Row], exe: Path, elapsed: float) -> str:
    def worst(check: str, effect: str | None = None) -> Row | None:
        rs = [r for r in rows if r.check == check and (effect is None or r.effect == effect)]
        return max(rs, key=lambda r: r.diff_db) if rs else None

    lines = [SECTION_BEGIN, "## Sidechain (compressor / gate)", "",
             f"Generated by `engine/fx/sidechain_parity.py` on {time.strftime('%Y-%m-%d %H:%M')} in {elapsed:.0f} s. "
             f"Target: below {TARGET_DB:.0f} dB. A vocal-like signal keyed by a pulsing kick-like signal "
             "(stereo key: off-beat, quieter kick on the right); Python is "
             "`apply_chain(..., sidechain=key)` (`acapella/fx/dynamics.py`, numba), C++ is "
             "`strata_fx_render --sidechain` (`SidechainDynamicsFx`). `self-vs-pedalboard` rows key each "
             "effect with its own input and compare with pedalboard's `Compressor` / `NoiseGate` "
             "(= juce::dsp), which shows the keyed code is JUCE's algorithm. `GR dB` = output rms / input "
             "rms, to show the case actually works the dynamics.", "",
             "| check | effect | worst diff dB | worst max abs | cases | status |", "|---|---|---|---|---|---|"]
    for check in ("py-vs-cpp", "py-self-vs-pedalboard", "cpp-self-vs-pedalboard"):
        for effect in ("compressor", "gate", "chain"):
            w = worst(check, effect)
            if w is None:
                continue
            n = sum(1 for r in rows if r.check == check and r.effect == effect)
            lines.append(f"| {check} | {effect} | {fp.fmt_db(w.diff_db)} | {w.max_abs:.2e} | {n} | "
                         f"{'ok' if w.diff_db <= TARGET_DB else 'above target'} |")
    lines += ["", "<details><summary>All sidechain cases</summary>", "",
              "| check | effect | setting | sr | layout | block | max abs | diff dB | ref rms dB | GR dB |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [r.line() for r in rows]
    lines += ["", "</details>", "", SECTION_END]
    return "\n".join(lines)


def splice(parity_md: Path, section: str) -> None:
    text = parity_md.read_text(encoding="utf-8") if parity_md.exists() else ""
    pattern = re.compile(re.escape(SECTION_BEGIN) + ".*?" + re.escape(SECTION_END), re.S)
    if pattern.search(text):
        text = pattern.sub(lambda _m: section, text)
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    parity_md.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=fp.DEFAULT_EXE)
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--no-md", action="store_true")
    args = ap.parse_args()
    exe = args.exe.resolve()
    if not exe.exists():
        print(f"renderer not found: {exe}", file=sys.stderr)
        return 2
    work = args.workdir or Path(tempfile.mkdtemp(prefix="strata_sidechain_parity_"))
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"work dir: {work}")
    rows = run(exe, work)
    elapsed = time.perf_counter() - t0
    if not args.no_md:
        section = markdown(rows, exe, elapsed)
        (HERE / "PARITY_SIDECHAIN.md").write_text(section + "\n", encoding="utf-8")
        splice(HERE / "PARITY.md", section)
        print(f"wrote {HERE / 'PARITY_SIDECHAIN.md'} and the sidechain section of {HERE / 'PARITY.md'}")
    bad = [r for r in rows if r.diff_db > TARGET_DB]
    print(f"{len(rows)} cases, {len(bad)} above {TARGET_DB} dB; worst "
          f"{fp.fmt_db(max(r.diff_db for r in rows))} dB")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
