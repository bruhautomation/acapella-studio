"""Offscreen screenshots (2560x1400, real fonts) of recording from the playhead.

    .venv\\Scripts\\python.exe tools\\record_p0_shots.py OUTPUT_FOLDER

The audit's song: Verse 0-16, Chorus 16-32, the Alto armed, Verse chosen in the
SECTION box. Shots: (1) the playhead at beat 20 and Record pressed -- the
countdown, with the take starting at 20 in the Chorus; (2) after it, the clip
sitting at 20, and the playhead left where Stop was pressed; (3) a full Chorus
take with a short retake at 20 over it -- only 20..24 silenced.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-p0-shots-"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
    alto = studio.project.tracks[1]
    alto.armed = True
    studio.audio.ready = True
    studio.engine.start_record = lambda *a, **k: None
    sr = studio.project.settings.sample_rate
    n = [0]

    def finish(seconds):
        ctx = studio._recording_context
        tm = studio.project.score.tempo_map
        pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
        frames = int((pre + seconds) * sr)
        n[0] += 1
        path = studio.session.audio_dir / f"raw-shot-{n[0]}.wav"
        t = np.arange(frames) / sr
        sf.write(str(path), (0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t)))
                 .astype(np.float32)[:, None], sr, subtype="FLOAT")
        studio.engine.stop_record = lambda: RecordResult(
            path=path, start_frame=0, frames=frames, sample_rate=sr, channels=1,
            latency_samples=0, input_name="Test")

    win = MainWindow(studio)
    win.take_prompt = lambda: "keep"
    win.resize(2560, 1400)
    win.show()
    app.processEvents()
    win._section_selected(verse.id)
    try:
        # 1. Playhead at 20 in the Chorus, Verse chosen: Record.
        studio.engine._pos = studio.beat_to_frame(20.0)
        win._tick()
        win._toggle_record()
        first = studio._recording_context["record_beat"]
        studio.engine._pos = studio.beat_to_frame(first + 2.2)
        win.transport.update_position(studio.position_beat)
        app.processEvents()
        win.grab().save(str(out / "p0_1_record_at_playhead_countdown.png"))
        # 2. Sing 3 s, Stop at about beat 25.
        finish(3.0)
        studio.engine._pos = studio.beat_to_frame(25.0)
        win._stop()
        win._tick()
        app.processEvents()
        win.grab().save(str(out / "p0_2_take_at_20_playhead_stays.png"))
        # 3. A whole Chorus take, then a short retake at 20 over it.
        studio.undo()
        studio.start_recording(chorus)
        tm = studio.project.score.tempo_map
        finish(tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
        studio.finish_recording()
        studio.start_recording(at_beat=20.0)
        finish(tm.beat_to_time(24.0) - tm.beat_to_time(20.0))
        studio.finish_recording()
        win._refresh_all()
        win._tick()
        app.processEvents()
        win.grab().save(str(out / "p0_3_short_retake_only_covers_20_24.png"))
        spans = sorted((round(c.start_beat, 2), round(studio.project.clip_end_beat(c), 2), c.mute)
                       for c in studio.project.clips if c.track_id == alto.id)
        print("alto clips (start, end, muted):", spans)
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
