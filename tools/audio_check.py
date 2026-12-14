"""Diagnostic: prove the interface works before blaming the app.

    .venv\\Scripts\\python.exe tools\\audio_check.py            list + negotiate
    .venv\\Scripts\\python.exe tools\\audio_check.py --play      play a test tone
    .venv\\Scripts\\python.exe tools\\audio_check.py --record 3  record 3 s and report
    .venv\\Scripts\\python.exe tools\\audio_check.py --latency   measure round trip
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio import devices as dv  # noqa: E402
from acapella.audio.engine import AudioEngine  # noqa: E402
from acapella.core.timebase import TempoMap  # noqa: E402


def show_devices() -> None:
    print("Host APIs:", ", ".join(dv.available_host_apis()))
    print("ASIO available:", dv.asio_available())
    print()
    for d in dv.list_devices():
        if d.max_input_channels == 0 and d.max_output_channels == 0:
            continue
        star = "*" if d.is_preferred_hardware else " "
        print(
            f"{star}{d.index:3d} [{d.host_api:20s}] "
            f"in={d.max_input_channels:2d} out={d.max_output_channels:2d} "
            f"{d.default_samplerate / 1000:6.1f}kHz  {d.name}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--play", action="store_true", help="play a 2-bar click and tone")
    ap.add_argument("--record", type=float, default=0.0, metavar="SEC")
    ap.add_argument("--latency", action="store_true", help="measure round-trip latency")
    ap.add_argument("--tune", action="store_true",
                    help="try every buffer size and report latency and dropouts")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--channel", type=int, default=0, help="input channel, 0-based")
    args = ap.parse_args()

    show_devices()
    inp, out = dv.best_pair()
    print("\nChosen ->", dv.describe_setup(inp, out, True))

    neg = dv.negotiate(inp, out, args.rate, args.block, True, in_channels=args.channel + 1)
    if not neg.ok:
        print("FAILED:", neg.error)
        return 1
    print(f"Negotiated: {neg.sample_rate} Hz, {neg.block_size} frames, "
          f"exclusive={neg.exclusive}")
    if neg.warning:
        print("Note:", neg.warning)

    if args.tune:
        from acapella.core.session import Session
        from acapella.core.studio import Studio

        studio = Studio(Session.new())
        settings = studio.project.settings
        settings.input_device = inp.label("in") if inp else ""
        settings.output_device = out.label("out") if out else ""
        settings.sample_rate = neg.sample_rate
        settings.exclusive_mode = neg.exclusive
        print("\nbuffer   round trip   dropouts")
        for row in studio.tune_buffer():
            if not row.get("ok"):
                print(f"{row['block']:>6}   refused: {row['reason']}")
            else:
                print(f"{row['block']:>6}   {row['round_trip_ms']:7.1f} ms   "
                      f"+/-{row.get('jitter_ms', float('nan')):4.1f}   {row['xruns']}")
        print("\nThe first clean row is the best setting for this interface.")
        return 0

    if args.latency:
        from acapella.audio import calibrate

        print("\nMeasuring round-trip latency (loopback cable or mic near speaker)...")
        res = calibrate.measure(
            inp, out, neg.sample_rate, neg.block_size, neg.exclusive, args.channel
        )
        print(f"  round trip: {res.round_trip_samples} samples "
              f"({res.milliseconds:.1f} ms), confidence {res.confidence:.2f}")
        print(f"  PortAudio reported: {res.reported_samples} samples")
        if not res.trustworthy:
            print("  -> low confidence: raise the output level or move the mic closer.")
        return 0

    if not args.play and args.record <= 0:
        return 0

    engine = AudioEngine(neg.sample_rate, neg.block_size)
    engine.configure(
        inp, out, sample_rate=neg.sample_rate, block_size=neg.block_size,
        exclusive=neg.exclusive, in_channels=args.channel + 1,
    )
    engine.monitor_channel = args.channel
    engine.click_gain = 0.4

    sr = neg.sample_rate
    seconds = max(args.record, 2.0)
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    tone = 0.12 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    tone *= np.clip(np.sin(np.pi * t / seconds), 0, 1) ** 0.5   # gentle bed
    engine.set_mix(np.column_stack([tone, tone]))
    engine.set_click_from_tempo(TempoMap(), end_beat=seconds * 2.0)

    try:
        engine.open()
    except Exception as exc:  # noqa: BLE001
        print("Could not open the stream:", exc)
        return 1

    print(f"\nStream open. PortAudio latency in/out: "
          f"{engine.stream_latency[0] * 1000:.1f} / {engine.stream_latency[1] * 1000:.1f} ms")

    try:
        if args.record > 0:
            path = Path(tempfile.gettempdir()) / "acapella_audio_check.wav"
            print(f"Recording {args.record:.1f}s from input {args.channel + 1} -> {path}")
            engine.start_record(path, 0, input_name=inp.name if inp else "")
        else:
            print("Playing 2 seconds...")
            engine.play(0)

        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            time.sleep(0.1)
            bar = int(engine.input_peak * 40)
            print(f"\r  in {'#' * bar:<40} {engine.input_peak:.3f}", end="")
        print()

        if args.record > 0:
            result = engine.stop_record()
            if result:
                import soundfile as sf

                data, _sr = sf.read(str(result.path), dtype="float32")
                print(f"Wrote {result.frames} frames ({result.duration:.2f}s), "
                      f"peak {np.max(np.abs(data)):.3f}, rms {np.sqrt(np.mean(data ** 2)):.4f}")
                if np.max(np.abs(data)) < 1e-4:
                    print("  -> silence. Check the gain knob and that INST/LINE matches.")
        else:
            engine.stop()
    finally:
        engine.close()

    print(f"xruns: {engine.xruns}  last status: {engine.last_status or 'clean'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
