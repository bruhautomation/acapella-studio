"""Benchmark the render pipeline on a realistically sized song.

    .venv\\Scripts\\python.exe tools\\bench_render.py [--parts 6] [--minutes 2]

Reports where the time goes for the edits you actually make while mixing: a
first render, then a fader move, an effect tweak, and a tuning change.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import Clip, CorrectionSettings, PitchMode, Take  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from acapella.fx import presets  # noqa: E402
from acapella.util.ids import new_id  # noqa: E402

SR = 48000
BPM = 96.0


def build(parts: int, minutes: float, folder: Path) -> Studio:
    from acapella.midi.build import apply_import
    from acapella.midi.importer import load_midi
    from tests.midi_fixtures import satb_multitrack

    midi = folder / "bench.mid"
    satb_multitrack(midi)
    studio = Studio(Session.new("Bench"))
    studio.import_midi(midi)
    studio.project.settings.sample_rate = SR
    studio.save_project(folder / "Bench")

    while len(studio.project.tracks) < parts:
        studio.add_track(f"Extra {len(studio.project.tracks) + 1}")
    for track in studio.project.tracks:
        if not track.fx.slots:
            track.fx = presets.background_stack()

    seconds = minutes * 60.0
    rng = np.random.default_rng(3)
    for index, track in enumerate(studio.project.tracks[:parts]):
        # A cheap stand-in for a vocal: harmonically rich and always non-silent,
        # so the effects actually have something to work on.
        t = np.arange(int(SR * seconds), dtype=np.float32) / SR
        f0 = 180.0 + index * 40.0
        audio = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in (1, 2, 3, 4)).astype(np.float32)
        audio *= 0.2 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t)).astype(np.float32)
        audio += rng.standard_normal(audio.size).astype(np.float32) * 0.002

        take_id = new_id("take")
        name = f"bench-{index}.wav"
        sf.write(str(studio.session.audio_dir / name), audio, SR, subtype="FLOAT")
        studio.project.takes.append(Take(
            id=take_id, track_id=track.id, file=name, duration=seconds,
            sample_rate=SR, channels=1, name="Take 1",
        ))
        studio.project.clips.append(Clip(
            id=new_id("clip"), track_id=track.id, take_id=take_id, start_beat=0.0,
            name="Take 1", correction=CorrectionSettings(mode=PitchMode.MIDI),
        ))
    return studio


def timed(label: str, fn) -> float:
    start = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - start
    print(f"  {label:<40} {elapsed * 1000:8.0f} ms")
    return elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=2.0)
    args = ap.parse_args()

    folder = Path(tempfile.mkdtemp())
    studio = build(args.parts, args.minutes, folder)
    renderer = Renderer(studio.session)
    request = RenderRequest()

    print(f"\n{args.parts} parts, {args.minutes:g} minutes, {SR} Hz\n")
    timed("first render (cold)", lambda: renderer.render(request))
    timed("re-render, nothing changed", lambda: renderer.render(request))

    def fader():
        studio.project.tracks[0].gain_db = -3.0
        renderer.render(request)

    timed("after a fader move", fader)

    def pan():
        studio.project.tracks[1].pan = 0.4
        renderer.render(request)

    timed("after a pan move", pan)

    def fx():
        slot = studio.project.tracks[0].fx.slots[-1]
        slot.params["threshold_db"] = -22.0
        renderer.render(request)

    timed("after an effect tweak on one track", fx)

    def master():
        studio.project.master.gain_db = -1.0
        renderer.render(request)

    timed("after a master gain move", master)

    def guide():
        studio.project.settings.guide_gain_db = -9.0
        renderer.render(request)

    timed("after a guide level move", guide)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
