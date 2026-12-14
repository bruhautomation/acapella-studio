"""Offline parity test: acapella.fx.chain.apply_chain (Python/pedalboard) vs strata_fx_render (C++/JUCE).

Usage (from the repo root):
    .venv\\Scripts\\python.exe engine\\fx\\fx_parity.py [--exe PATH] [--workdir DIR] [--quick]
        [--only KEY[,KEY...]] [--no-project] [--no-md]

For every built-in effect key it renders defaults plus one or two non-default settings over a
10 s test signal (noise + sines + bursts) in mono and stereo at 44.1 and 48 kHz, then the real
FX chains of the reference song on 25 s excerpts of its dry takes, and compares the two outputs
sample by sample (the renderer compensates the chain latency, so they should line up).

Reported per case: max |diff|, and rms(diff) relative to rms(reference) in dB. The table goes to
engine/fx/PARITY.md. Nothing is written inside projects/; the project is opened read-only and
never saved. Temporary WAV/JSON files go to a temp dir (or --workdir).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from acapella.core.model import FxChain, FxSlot  # noqa: E402
from acapella.fx.chain import apply_chain  # noqa: E402

DEFAULT_EXE = HERE.parent / "build_fx" / "strata_fx_render_artefacts" / "Release" / "strata_fx_render.exe"
PROJECT = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"
TARGET_DB = -60.0

# --------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------
IR_PLACEHOLDER = "<IR>"

EFFECT_CASES: dict[str, list[tuple[str, dict]]] = {
    "gain": [("default", {}), ("-12 dB", {"gain_db": -12.0}), ("+9.5 dB", {"gain_db": 9.5})],
    "eq": [
        ("default (flat)", {}),
        ("mixed bands", {"b1_type": "high-pass", "b1_freq": 90.0, "b1_q": 0.8,
                          "b2_gain": -3.5, "b3_gain": 4.0, "b3_q": 2.5,
                          "b4_type": "high shelf", "b4_gain": 3.0, "b5_type": "off",
                          "b6_type": "low-pass", "b6_freq": 15000.0}),
        ("shelves + clamps", {"b1_type": "low shelf", "b1_gain": 6.0, "b1_freq": 150.0,
                               "b2_type": "bogus", "b2_gain": -30.0, "b6_q": 50.0, "b6_gain": 2.0}),
    ],
    "highpass": [("default", {}), ("300 Hz", {"cutoff_frequency_hz": 300.0})],
    "lowpass": [("default", {}), ("2 kHz", {"cutoff_frequency_hz": 2000.0})],
    "peak_eq": [("default", {}), ("+6 dB 2.5k Q3", {"cutoff_frequency_hz": 2500.0, "gain_db": 6.0, "q": 3.0}),
                ("-9 dB 300 Q0.5", {"cutoff_frequency_hz": 300.0, "gain_db": -9.0, "q": 0.5})],
    "low_shelf": [("default", {}), ("+5 dB 150", {"cutoff_frequency_hz": 150.0, "gain_db": 5.0, "q": 1.0})],
    "high_shelf": [("default", {}), ("-4 dB 6k", {"cutoff_frequency_hz": 6000.0, "gain_db": -4.0, "q": 0.5})],
    "gate": [("default", {}), ("-30 dB fast", {"threshold_db": -30.0, "ratio": 10.0, "attack_ms": 0.5, "release_ms": 50.0})],
    "compressor": [("default", {}), ("hard", {"threshold_db": -30.0, "ratio": 8.0, "attack_ms": 1.0, "release_ms": 60.0}),
                   ("gentle", {"threshold_db": -12.0, "ratio": 1.6, "attack_ms": 30.0, "release_ms": 250.0})],
    "de_esser": [("default", {}), ("4k -40", {"frequency": 4000.0, "threshold_db": -40.0, "ratio": 8.0, "release_ms": 30.0})],
    "multiband": [("default", {}), ("heavy", {"low_freq": 120.0, "high_freq": 6000.0, "low_threshold_db": -35.0,
                                              "mid_threshold_db": -30.0, "high_threshold_db": -40.0, "ratio": 6.0,
                                              "attack_ms": 3.0, "release_ms": 80.0, "makeup_db": 4.0})],
    "limiter": [("default", {}), ("-12 dB", {"threshold_db": -12.0, "release_ms": 40.0})],
    "brickwall": [("default", {}), ("-6 dB short", {"ceiling_db": -6.0, "release_ms": 30.0, "lookahead_ms": 1.5}),
                  ("-3 dB long", {"ceiling_db": -3.0, "release_ms": 400.0, "lookahead_ms": 15.0})],
    "reverb": [("default", {}), ("big", {"room_size": 0.9, "damping": 0.2, "wet_level": 0.5, "dry_level": 0.6, "width": 0.5})],
    "convolution": [("no IR (bypassed)", {}), ("synthetic IR", {"impulse_response": IR_PLACEHOLDER, "mix": 0.4})],
    "delay": [("default", {}), ("long fb", {"delay_seconds": 0.5, "feedback": 0.7, "mix": 0.5})],
    "chorus": [("default", {}), ("deep", {"rate_hz": 2.5, "depth": 0.8, "centre_delay_ms": 7.0, "feedback": 0.4, "mix": 0.6})],
    "phaser": [("default", {}), ("fast fb", {"rate_hz": 3.0, "depth": 0.9, "centre_frequency_hz": 800.0, "feedback": -0.6, "mix": 0.7})],
    "pitch_shift": [("default (0 st)", {}), ("+5 st", {"semitones": 5.0})],
    "width": [("default", {}), ("1.6", {"width": 1.6}), ("0 (mono)", {"width": 0.0})],
    "distortion": [("default", {}), ("20 dB", {"drive_db": 20.0})],
    "clipping": [("default", {}), ("-12 dB", {"threshold_db": -12.0})],
}

APPROXIMATE = {"pitch_shift": "different algorithm (Rubber Band in Python, SoundTouch in C++)"}
#: Groups whose misses are explained by something outside the C++ code.
KNOWN = {"vst3": "third-party plugin output is not reproducible under pedalboard (Python vs Python about -40 dB, "
                 "worse after other instances ran in the same process); C++ runs are bit-identical to each other"}


def chain_dict(slots: list[dict], *, bypassed=False, input_gain_db=0.0, output_gain_db=0.0) -> dict:
    return {"bypassed": bypassed, "input_gain_db": input_gain_db, "output_gain_db": output_gain_db, "slots": slots}


def slot(sid: str, key: str, params: dict, *, enabled=True, wet=1.0, kind="builtin") -> dict:
    return {"id": sid, "kind": kind, "name": key, "enabled": enabled, "wet": wet, "params": dict(params),
            "plugin_path": "", "plugin_state": ""}


def to_fxchain(d: dict) -> FxChain:
    return FxChain(
        slots=[FxSlot(id=s["id"], kind=s["kind"], name=s["name"], enabled=s["enabled"], params=dict(s["params"]),
                      plugin_path=s["plugin_path"], plugin_state=s["plugin_state"], wet=s["wet"])
               for s in d["slots"]],
        input_gain_db=d["input_gain_db"], output_gain_db=d["output_gain_db"], bypassed=d["bypassed"])


CHAIN_CASES: list[tuple[str, dict]] = [
    ("wet 0.5 compressor", chain_dict([slot("a", "compressor", {"threshold_db": -30.0, "ratio": 6.0}, wet=0.5)])),
    ("wet 0.35 brickwall (latency-aligned dry)", chain_dict([slot("a", "brickwall", {"ceiling_db": -8.0}, wet=0.35),
                                                            slot("b", "highpass", {"cutoff_frequency_hz": 200.0})])),
    ("in/out gain + disabled slot", chain_dict([slot("a", "distortion", {"drive_db": 12.0}, enabled=False),
                                                slot("b", "peak_eq", {"gain_db": 5.0})],
                                               input_gain_db=-6.0, output_gain_db=3.5)),
    ("disabled brickwall then gain", chain_dict([slot("a", "brickwall", {}, enabled=False), slot("b", "gain", {"gain_db": -3.0})])),
    ("bypassed chain", chain_dict([slot("a", "distortion", {"drive_db": 30.0})], bypassed=True)),
    ("unknown effect + convolution w/o IR", chain_dict([slot("a", "nonexistent", {}), slot("b", "convolution", {}),
                                                        slot("c", "gain", {"gain_db": 2.0})])),
    ("vocal strip", chain_dict([slot("a", "highpass", {"cutoff_frequency_hz": 90.0}),
                                slot("b", "gate", {"threshold_db": -50.0, "ratio": 4.0, "attack_ms": 2.0, "release_ms": 150.0}),
                                slot("c", "de_esser", {"frequency": 7000.0, "ratio": 5.0}),
                                slot("d", "compressor", {"threshold_db": -22.0, "ratio": 3.5}),
                                slot("e", "eq", {"b3_gain": 2.0}),
                                slot("f", "reverb", {}, wet=0.3),
                                slot("g", "brickwall", {})])),
]


# --------------------------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------------------------
def test_signal(sr: int, channels: int, seconds: float = 10.0) -> np.ndarray:
    """Noise + sines + gated bursts with silent gaps, deterministic; channels differ."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    out = np.zeros((n, channels), dtype=np.float64)
    for c in range(channels):
        rng = np.random.default_rng(1234 + c)
        x = 0.02 * rng.standard_normal(n)
        for f, a in ((110.0, 0.15), (440.0, 0.1), (3000.0, 0.04), (7200.0, 0.03)):
            x += a * np.sin(2 * np.pi * f * t + c * 0.7)
        # bursts: 0.4 s loud chunks every 1.3 s, loud noise + sibilant band
        env = np.zeros(n)
        period, length = int(1.3 * sr), int(0.4 * sr)
        for start in range(int(0.5 * sr), n - length, period):
            ramp = np.minimum(1.0, np.minimum(np.arange(length), length - np.arange(length)) / (0.005 * sr))
            env[start:start + length] = ramp
        x += env * (0.5 * rng.standard_normal(n) * 0.5 + 0.4 * np.sin(2 * np.pi * 5500.0 * t))
        # slow swell and near-silent gaps (gate / release behaviour)
        x *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.17 * t + c)
        gap = ((t % 3.0) > 2.6)
        x[gap] *= 0.002
        out[:, c] = x
    peak = np.max(np.abs(out))
    return (out * (0.95 / peak)).astype(np.float32)


def write_ir(path: Path, sr: int = 44100) -> None:
    rng = np.random.default_rng(99)
    n = int(0.6 * sr)
    t = np.arange(n) / sr
    ir = np.zeros((n, 2), dtype=np.float32)
    for c in range(2):
        ir[:, c] = (rng.standard_normal(n) * np.exp(-t / 0.15)).astype(np.float32)
        ir[0, c] = 1.0
    sf.write(str(path), ir, sr, subtype="FLOAT")


# --------------------------------------------------------------------------------------------
# Running and comparing
# --------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Row:
    group: str
    case: str
    sr: int
    channels: int
    max_abs: float
    diff_db: float
    ref_rms_db: float
    latency: int
    note: str = ""
    lag: int | None = None
    lag_diff_db: float | None = None


def run_cli(exe: Path, wav_in: Path, chain: dict, work: Path, tag: str, block: int = 512,
            sidechain: Path | None = None) -> tuple[np.ndarray, dict]:
    js = work / f"{tag}.json"
    out = work / f"{tag}.out.wav"
    js.write_text(json.dumps(chain), encoding="utf-8")
    cmd = [str(exe), str(wav_in), str(js), str(out), "--block", str(block)]
    if sidechain is not None:
        cmd += ["--sidechain", str(sidechain)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=170)
    if proc.returncode != 0:
        raise RuntimeError(f"strata_fx_render failed ({proc.returncode}): {proc.stderr.strip()}")
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    data, _ = sf.read(str(out), dtype="float32", always_2d=True)
    return data, info


def db(x: float) -> float:
    return 20.0 * math.log10(x) if x > 0 else -math.inf


def best_lag(ref: np.ndarray, test: np.ndarray, max_lag: int = 8192) -> int:
    a = ref.mean(axis=1).astype(np.float64)
    b = test.mean(axis=1).astype(np.float64)
    n = 1 << int(math.ceil(math.log2(len(a) + len(b))))
    xc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([xc[: max_lag + 1], xc[-max_lag:]])
    return int(lags[int(np.argmax(vals))])


def compare(ref: np.ndarray, test: np.ndarray) -> tuple[float, float, float]:
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[:, None]
    n = min(len(ref), len(test))
    d = ref[:n] - test[:n]
    ref_rms = float(np.sqrt(np.mean(ref[:n] ** 2)))
    diff_rms = float(np.sqrt(np.mean(d ** 2)))
    rel = db(diff_rms / ref_rms) if ref_rms > 0 else (-math.inf if diff_rms == 0 else math.inf)
    return float(np.max(np.abs(d))) if n else 0.0, rel, db(ref_rms)


def evaluate(exe: Path, work: Path, group: str, case: str, chain: dict, audio: np.ndarray, sr: int,
             wav_in: Path, tag: str, block: int = 512, note: str = "") -> Row:
    t0 = time.perf_counter()
    ref = apply_chain(audio, sr, to_fxchain(chain))
    ref = np.asarray(ref, dtype=np.float32)
    if ref.ndim == 1:
        ref = ref[:, None]
    test, info = run_cli(exe, wav_in, chain, work, tag, block)
    max_abs, rel, ref_db = compare(ref, test)
    row = Row(group, case, sr, audio.shape[1], max_abs, rel, ref_db, int(info.get("latency", 0)), note)
    if info.get("errors"):
        row.note = (row.note + "; " if row.note else "") + "errors: " + " | ".join(info["errors"])
    if rel > TARGET_DB:
        lag = best_lag(ref, test)
        if lag != 0:
            shifted = np.zeros_like(test)
            if lag > 0:
                shifted[: len(test) - lag] = test[lag:]
            else:
                shifted[-lag:] = test[: len(test) + lag]
            row.lag = lag
            row.lag_diff_db = compare(ref, shifted)[1]
        else:
            row.lag = 0
    print(f"  {group:12s} {case:42s} {sr:5d} {audio.shape[1]}ch  max {max_abs:9.2e}  {rel:8.1f} dB"
          f"  lat {row.latency:5d}  ({time.perf_counter() - t0:.1f}s)"
          + (f"  lag {row.lag} -> {row.lag_diff_db:.1f} dB" if row.lag else ""), flush=True)
    return row


# --------------------------------------------------------------------------------------------
# VST3 slots (only if the plugin the Python code was tuned with is installed)
# --------------------------------------------------------------------------------------------
VST3_PATH = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Common Files" / "VST3" / "Tape Cassette 2.vst3"
#: noise / wow / flutter off: those are random or time-varying in the plugin itself
VST3_QUIET = {"noise": -80.0, "wow": 0.0, "flutter": 0.0}


def vst3_rows(exe: Path, work: Path, signals: dict, sr: int) -> list[Row]:
    rows: list[Row] = []
    missing = chain_dict([slot("v", "Missing", {}, kind="vst3") | {"plugin_path": r"C:\nope\Missing.vst3"},
                          slot("g", "gain", {"gain_db": -2.0})])
    for (s, ch), (sig, wav) in signals.items():
        if s == sr:
            rows.append(evaluate(exe, work, "vst3", "missing plugin -> slot bypassed", missing, sig, sr, wav,
                                 f"vst3_missing_{ch}"))
    if not VST3_PATH.exists():
        return rows

    import base64
    import pedalboard as pb
    plugin = pb.load_plugin(str(VST3_PATH))
    for k, v in {**VST3_QUIET, "saturation": 9.0, "low_pass": 12000.0}.items():
        setattr(plugin, k, v)
    state = base64.b64encode(bytes(plugin.raw_state)).decode("ascii")
    del plugin

    cases = [
        ("Tape Cassette 2, named params", {**VST3_QUIET, "saturation": 9.0, "low_pass": 12000.0}, "", 1.0),
        ("Tape Cassette 2, saved state only", {}, state, 1.0),
        ("Tape Cassette 2, state + wet 0.5", {}, state, 0.5),
    ]
    for ci, (label, params, st, wet) in enumerate(cases):
        s_ = slot("v", "Tape Cassette 2", params, kind="vst3", wet=wet) | {"plugin_path": str(VST3_PATH),
                                                                          "plugin_state": st}
        chain = chain_dict([s_])
        for (s, ch), (sig, wav) in signals.items():
            if s == sr:
                rows.append(evaluate(exe, work, "vst3", label, chain, sig, sr, wav, f"vst3_{ci}_{ch}",
                                     note="third-party plugin; may contain its own randomness"))
    return rows


# --------------------------------------------------------------------------------------------
# Project chains
# --------------------------------------------------------------------------------------------
def project_rows(exe: Path, work: Path) -> list[Row]:
    from acapella.core.session import Session

    rows: list[Row] = []
    session = Session.open(str(PROJECT))      # read-only use; never saved
    project = session.project
    audio_dir = PROJECT / "audio"
    files = {p.name: p for p in audio_dir.glob("*.wav")}

    start_s, seconds = 40.0, 25.0
    excerpts: dict[str, tuple[np.ndarray, int]] = {}
    for track in project.tracks:
        match = next((p for name, p in files.items() if name.startswith(track.name + " ")
                      or name.startswith(track.name + "-")), None)
        if match is None:
            continue
        info = sf.info(str(match))
        sr = info.samplerate
        data, _ = sf.read(str(match), start=int(start_s * sr), frames=int(seconds * sr), dtype="float32",
                          always_2d=True)
        excerpts[track.id] = (data[:, :1], sr)

    def asdict_chain(fx: FxChain) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(fx)))

    mix_l = mix_r = None
    sr_mix = 44100
    for idx, track in enumerate(project.tracks):
        if track.id not in excerpts:
            continue
        audio, sr = excerpts[track.id]
        sr_mix = sr
        chain = asdict_chain(track.fx)
        wav = work / f"proj_trk_{idx}.wav"
        sf.write(str(wav), audio, sr, subtype="FLOAT")
        if chain["slots"]:
            rows.append(evaluate(exe, work, "project", f"track '{track.name}' ({len(chain['slots'])} slots)",
                                 chain, audio, sr, wav, f"proj_trk_{idx}"))
        processed = np.asarray(apply_chain(audio, sr, track.fx), dtype=np.float32)[:, 0]
        pan = (idx % 5 - 2) * 0.25          # spread the parts for a realistic stereo bus input
        gl, gr = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        mix_l = processed * gl if mix_l is None else mix_l + processed * gl
        mix_r = processed * gr if mix_r is None else mix_r + processed * gr

    if mix_l is not None:
        stereo = np.stack([mix_l, mix_r], axis=1).astype(np.float32)
        stereo *= np.float32(0.5 / max(1e-9, float(np.max(np.abs(stereo)))))
        wav = work / "proj_mix.wav"
        sf.write(str(wav), stereo, sr_mix, subtype="FLOAT")
        bus_out = stereo
        for b, bus in enumerate(project.buses):
            chain = asdict_chain(bus.fx)
            if chain["slots"]:
                rows.append(evaluate(exe, work, "project", f"bus '{bus.name}' ({len(chain['slots'])} slots)",
                                     chain, stereo, sr_mix, wav, f"proj_bus_{b}"))
                bus_out = np.asarray(apply_chain(stereo, sr_mix, bus.fx), dtype=np.float32)
        master = asdict_chain(project.master.fx)
        if master["slots"]:
            wav_m = work / "proj_master_in.wav"
            sf.write(str(wav_m), bus_out, sr_mix, subtype="FLOAT")
            rows.append(evaluate(exe, work, "project", f"master ({len(master['slots'])} slots)",
                                 master, bus_out, sr_mix, wav_m, "proj_master"))
    return rows


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def fmt_db(x: float | None) -> str:
    if x is None:
        return ""
    if x == -math.inf:
        return "exact"
    return f"{x:.1f}"


def write_markdown(rows: list[Row], path: Path, exe: Path, elapsed: float) -> None:
    lines = ["# StrataFx parity (C++ vs Python)", "",
             f"Generated by `engine/fx/fx_parity.py` on {time.strftime('%Y-%m-%d %H:%M')} in {elapsed:.0f} s, "
             f"renderer `{exe.relative_to(ROOT) if exe.is_relative_to(ROOT) else exe}` (block 512 unless noted).", "",
             "`diff dB` = rms(C++ - Python) / rms(Python output), in dB; `exact` = bit-identical. "
             f"Target: below {TARGET_DB:.0f} dB. Python is `acapella.fx.chain.apply_chain` (pedalboard "
             f"0.9.25); the C++ output is latency-compensated by the renderer. Where a case misses the target, "
             "`lag` is the best cross-correlation offset and `@lag` the difference after shifting by it.", ""]

    # summary per effect / group
    lines += ["## Summary (worst case per effect)", "", "| effect | worst diff dB | worst max abs | cases | status |",
              "|---|---|---|---|---|"]
    groups: dict[str, list[Row]] = {}
    for r in rows:
        groups.setdefault(r.group, []).append(r)
    for g, rs in groups.items():
        worst = max(rs, key=lambda r: r.diff_db)
        ok = worst.diff_db <= TARGET_DB
        status = "ok" if ok else ("approximate: " + APPROXIMATE[g] if g in APPROXIMATE
                                  else "known: " + KNOWN[g] if g in KNOWN else "above target")
        lines.append(f"| {g} | {fmt_db(worst.diff_db)} | {worst.max_abs:.2e} | {len(rs)} | {status} |")
    lines += ["", "## All cases", "",
              "| group | case | sr | ch | latency | max abs | diff dB | ref rms dB | lag | @lag dB | note |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.group} | {r.case} | {r.sr} | {r.channels} | {r.latency} | {r.max_abs:.2e} | "
                     f"{fmt_db(r.diff_db)} | {r.ref_rms_db:.1f} | {'' if r.lag is None else r.lag} | "
                     f"{fmt_db(r.lag_diff_db)} | {r.note} |")
    sidechain_file = HERE / "PARITY_SIDECHAIN.md"     # written by sidechain_parity.py
    if sidechain_file.exists():
        lines += ["", sidechain_file.read_text(encoding="utf-8").strip()]
    notes_file = HERE / "PARITY_NOTES.md"
    if notes_file.exists():
        lines += ["", notes_file.read_text(encoding="utf-8").strip()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="44.1 kHz only, first setting of each effect")
    ap.add_argument("--only", default="", help="comma-separated effect keys (also: chain, project)")
    ap.add_argument("--no-project", action="store_true")
    ap.add_argument("--no-md", action="store_true")
    args = ap.parse_args()

    exe = args.exe.resolve()
    if not exe.exists():
        print(f"renderer not found: {exe}", file=sys.stderr)
        return 2
    work = args.workdir or Path(tempfile.mkdtemp(prefix="strata_fx_parity_"))
    work.mkdir(parents=True, exist_ok=True)
    if str(work.resolve()).lower().startswith(str((ROOT / "projects").resolve()).lower()):
        print("refusing to write inside projects/", file=sys.stderr)
        return 2
    only = {k.strip() for k in args.only.split(",") if k.strip()}
    t_start = time.perf_counter()

    ir_path = work / "synthetic_ir.wav"
    write_ir(ir_path)

    rates = [44100] if args.quick else [44100, 48000]
    signals: dict[tuple[int, int], tuple[np.ndarray, Path]] = {}
    for sr in rates:
        for ch in (1, 2):
            sig = test_signal(sr, ch)
            wav = work / f"sig_{sr}_{ch}.wav"
            sf.write(str(wav), sig, sr, subtype="FLOAT")
            signals[(sr, ch)] = (sig, wav)

    rows: list[Row] = []
    print(f"work dir: {work}")
    for key, cases in EFFECT_CASES.items():
        if only and key not in only:
            continue
        for ci, (label, params) in enumerate(cases[:2] if args.quick else cases):
            params = {k: (str(ir_path) if v == IR_PLACEHOLDER else v) for k, v in params.items()}
            chain = chain_dict([slot("s1", key, params)])
            for (sr, ch), (sig, wav) in signals.items():
                rows.append(evaluate(exe, work, key, label, chain, sig, sr, wav, f"{key}_{ci}_{sr}_{ch}",
                                     note=APPROXIMATE.get(key, "")))

    if not only or "chain" in only:
        for ci, (label, chain) in enumerate(CHAIN_CASES):
            for (sr, ch), (sig, wav) in signals.items():
                if args.quick and ch == 1:
                    continue
                rows.append(evaluate(exe, work, "chain", label, chain, sig, sr, wav, f"chain_{ci}_{sr}_{ch}"))
        # block-size independence: the vocal strip at odd block sizes
        sig, wav = signals[(rates[0], 2)]
        for block in (64, 1000, 4096):
            rows.append(evaluate(exe, work, "chain", f"vocal strip, block {block}", CHAIN_CASES[-1][1], sig, rates[0],
                                 wav, f"chain_block_{block}", block=block))

    if not only or "vst3" in only:
        rows += vst3_rows(exe, work, signals, rates[0])

    if not args.no_project and (not only or "project" in only):
        rows += project_rows(exe, work)

    elapsed = time.perf_counter() - t_start
    if not args.no_md:
        write_markdown(rows, HERE / "PARITY.md", exe, elapsed)
        print(f"wrote {HERE / 'PARITY.md'}")
    worst = [r for r in rows if r.diff_db > TARGET_DB and r.group not in APPROXIMATE and r.group not in KNOWN]
    print(f"{len(rows)} cases, {len(worst)} above {TARGET_DB} dB (excluding approximate effects / third-party plugins)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
