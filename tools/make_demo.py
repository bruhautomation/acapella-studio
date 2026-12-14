"""Build a demo project so the app can be tried before singing a note.

Writes a four-part SATB score and synthetic (deliberately out-of-tune) takes,
so every view has something real in it.

    .venv\\Scripts\\python.exe tools\\make_demo.py [folder]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import Clip, CorrectionSettings, PitchMode, Take  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.util.ids import new_id  # noqa: E402
from tests.midi_fixtures import CHORDS, satb_multitrack  # noqa: E402

SR = 48000
BPM = 96.0
BEAT = 60.0 / BPM
#: Each part sings a little out of tune, in cents, so tuning has something to do.
DETUNE = (32.0, -24.0, 18.0, -35.0)


def voice(hz: float, seconds: float, vibrato: float = 0.012) -> np.ndarray:
    """A rough but pitched vowel: sawtooth through three formant resonances."""
    from scipy.signal import butter, sosfilt

    n = int(SR * seconds)
    t = np.arange(n) / SR
    freq = hz * (1.0 + vibrato * np.sin(2 * np.pi * 5.2 * t))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    saw = sum(np.sin(h * phase) / h for h in range(1, 22)) * 0.25

    out = np.zeros(n)
    for centre, gain, q in ((730, 1.0, 8), (1090, 0.5, 10), (2440, 0.25, 12)):
        bw = centre / q
        sos = butter(2, [max(20, centre - bw), centre + bw], btype="band", fs=SR, output="sos")
        out += gain * sosfilt(sos, saw)
    out /= np.max(np.abs(out)) + 1e-9
    env = np.minimum(1.0, np.minimum(t, seconds - t) * 30)
    return (out * env * 0.55).astype(np.float32)


def part_audio(voice_index: int) -> np.ndarray:
    pieces = []
    cents = DETUNE[voice_index]
    for i, chord in enumerate(CHORDS):
        # A little human timing slop, so quantization has something to do too.
        slop = int(SR * (0.02 * np.sin(i * 1.7 + voice_index)))
        if slop > 0:
            pieces.append(np.zeros(slop, dtype=np.float32))
        hz = float(midi_to_hz(chord[voice_index])) * 2 ** (cents / 1200.0)
        pieces.append(voice(hz, BEAT * 0.9))
        pieces.append(np.zeros(max(0, int(SR * BEAT * 0.1) - max(0, slop)), dtype=np.float32))
    return np.concatenate(pieces)


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parents[1] / "projects" / "Demo Song"
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    midi_path = target.parent / "demo-satb.mid"
    satb_multitrack(midi_path)

    studio = Studio(Session.new("Demo Song"))
    studio.import_midi(midi_path)
    studio.project.settings.sample_rate = SR
    studio.save_project(target)
    session = studio.session
    section = studio.project.ordered_sections()[0]

    for index, track in enumerate(studio.project.tracks):
        audio = part_audio(index)
        take_id = new_id("take")
        filename = f"{track.name}-demo.wav"
        sf.write(str(session.audio_dir / filename), audio, SR, subtype="FLOAT")

        session.project.takes.append(
            Take(
                id=take_id, track_id=track.id, section_id=section.id, file=filename,
                duration=len(audio) / SR, sample_rate=SR, channels=1,
                name="Take 1", input_name="demo",
            )
        )
        session.project.clips.append(
            Clip(
                id=new_id("clip"), track_id=track.id, take_id=take_id,
                section_id=section.id, start_beat=0.0, name="Take 1",
                correction=CorrectionSettings(mode=PitchMode.MIDI),
            )
        )

    studio.save_project()
    print(f"Demo project written to {session.folder}")
    print("Open it with:  File -> Open,  or")
    print(f'  .venv\\Scripts\\python.exe main.py "{session.folder}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
