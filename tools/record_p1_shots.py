"""Offscreen screenshots (2560x1400, real fonts) of the P1 recording controls.

    .venv\\Scripts\\python.exe tools\\record_p1_shots.py OUTPUT_FOLDER

Same audit song as record_p0_shots.py. Shots: REC MODE + Punch on the transport
with the red punch markers on the ruler (20..24, over a full Chorus take); the
punched take landed (only 20..24 replaced); the take notice after a take.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-p1-shots-"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QRect, QTimer  # noqa: E402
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
    guard = QTimer()
    guard.timeout.connect(lambda: app.activeModalWidget() and app.activeModalWidget().close())
    guard.start(200)
    tmp = Path(tempfile.mkdtemp())
    studio = Studio(Session.new("Record Audit"))
    studio.import_midi(satb_multitrack(tmp / "satb.mid"))
    studio.save_project(tmp / "Record Audit")
    verse, chorus = studio.project.ordered_sections()[:2]
    verse.start_beat, verse.end_beat = 0.0, 16.0
    chorus.start_beat, chorus.end_beat = 16.0, 32.0
    studio.project.settings.count_in_bars = 1
    for t in studio.project.tracks:
        t.armed = False
    studio.project.tracks[1].armed = True
    studio.audio.ready = True
    studio.engine.start_record = lambda *a, **k: None
    sr = studio.project.settings.sample_rate
    tm = studio.project.score.tempo_map
    n = [0]

    def finish(seconds, freq=220):
        ctx = studio._recording_context
        pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
        frames = int((pre + seconds) * sr)
        n[0] += 1
        path = studio.session.audio_dir / f"raw-shot-{n[0]}.wav"
        t = np.arange(frames) / sr
        sf.write(str(path), (0.3 * np.sin(2 * np.pi * freq * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t)))
                 .astype(np.float32)[:, None], sr, subtype="FLOAT")
        studio.engine.stop_record = lambda: RecordResult(
            path=path, start_frame=0, frames=frames, sample_rate=sr, channels=1,
            latency_samples=0, input_name="Test")

    win = MainWindow(studio)
    win.take_prompt = lambda: "keep"
    win.resize(2560, 1400)
    win.show()
    app.processEvents()
    try:
        studio.start_recording(chorus)
        finish(tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
        studio.finish_recording()
        studio.set_punch_range(20.0, 24.0)
        studio.set_session_setting("record_mode", "replace")
        studio.engine._pos = studio.beat_to_frame(10.0)
        win._refresh_all()
        win.transport.refresh()
        win._tick()
        app.processEvents()
        win.grab().save(str(out / "p1_1_punch_markers_and_rec_mode.png"))
        top = win.grab(QRect(0, 0, 1400, 175))
        top.save(str(out / "p1_1b_transport_and_ruler_closeup.png"))
        # Record with punch on: only 20..24 replaced.
        win._toggle_record()
        finish(tm.beat_to_time(24.5) - tm.beat_to_time(20.0), freq=330)
        win.take_prompt = None
        win._toggle_record()                     # stop
        app.processEvents()
        win._ask_keep_take()
        win._tick()
        app.processEvents()
        win.grab().save(str(out / "p1_2_punched_take_and_notice.png"))
        # The loop brace: Loop mode, brace dragged to bars 6-8 (beats 20..28).
        studio.playback.loop(20.0, 28.0)
        win.transport.refresh()
        win._tick()
        app.processEvents()
        win.grab(QRect(0, 0, 1400, 175)).save(str(out / "p1_3_loop_brace_closeup.png"))
        alto = studio.project.tracks[1]
        print("alto clips (start, end, muted):", sorted(
            (round(c.start_beat, 2), round(studio.project.clip_end_beat(c), 2), c.mute)
            for c in studio.project.clips if c.track_id == alto.id))
    finally:
        guard.stop()
        win._timer.stop()
        studio._recording_context = None
        studio.engine.close()
        studio.session._dirty = False
        win.close()
    print("saved to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shots"))
