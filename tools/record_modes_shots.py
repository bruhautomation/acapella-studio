"""Screenshots (2560x1400, real fonts) of Replace and Overdub while recording.

    .venv\Scripts\python.exe tools\record_modes_shots.py OUTPUT_FOLDER

The audit song with a full Chorus take on the Alto. Replace: Record at beat 20 --
the old part greys out from there at once. Overdub: Record at 20 -- an "Alto
overdub" track appears under the Alto, armed, and records.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-modes-shots-"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


def main(out: Path) -> None:
    from acapella.audio.engine import RecordResult
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui import theme
    from acapella.ui.main_window import MainWindow
    from tests.midi_fixtures import satb_multitrack

    out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    tmp = Path(tempfile.mkdtemp())
    studio = Studio(Session.new("Modes"))
    studio.import_midi(satb_multitrack(tmp / "satb.mid"))
    studio.save_project(tmp / "Modes")
    verse, chorus = studio.project.ordered_sections()[:2]
    verse.start_beat, verse.end_beat = 0.0, 16.0
    chorus.start_beat, chorus.end_beat = 16.0, 32.0
    studio.project.settings.count_in_bars = 1
    for t in studio.project.tracks:
        t.armed = False
    alto = studio.project.tracks[1]
    alto.armed = True
    studio.audio.ready = True
    studio.engine.start_record = lambda *a, **k: None
    sr = studio.project.settings.sample_rate
    tm = studio.project.score.tempo_map

    def finish(seconds):
        ctx = studio._recording_context
        pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
        frames = int((pre + seconds) * sr)
        t = np.arange(frames) / sr
        path = studio.session.audio_dir / f"raw-{len(studio.project.takes)}.wav"
        sf.write(str(path), (0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 1.1 * t)))
                 .astype(np.float32)[:, None], sr)
        studio.engine.stop_record = lambda: RecordResult(path=path, start_frame=0, frames=frames,
                                                         sample_rate=sr, channels=1, latency_samples=0)
        studio.finish_recording()

    studio.start_recording(chorus)
    finish(tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    win = MainWindow(studio)
    win.take_prompt = lambda: "keep"
    win.resize(2560, 1400)
    win.show()
    app.processEvents()

    def shot(name):
        win._refresh_all()
        win._tick()
        app.processEvents()
        app.processEvents()
        win.grab().save(str(out / name))

    try:
        studio.set_session_setting("record_mode", "replace")
        win.transport.refresh()
        studio.start_recording(at_beat=20.0)
        studio.engine._pos = studio.beat_to_frame(21.0)
        shot("rm_1_replace_while_recording.png")
        finish(3.0)
        studio.set_session_setting("record_mode", "overdub")
        win.transport.refresh()
        studio.start_recording(at_beat=20.0)
        studio.engine._pos = studio.beat_to_frame(21.0)
        shot("rm_2_overdub_while_recording.png")
        finish(3.0)
        shot("rm_3_overdub_after.png")
    finally:
        for timer in win.findChildren(QTimer):
            timer.stop()
        studio._recording_context = None
        studio.session._dirty = False
        win.close()
    print("saved to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shots"))
