"""Offscreen screenshots (2560x1400, real fonts) of comping in the take lanes.

    .venv\\Scripts\\python.exe tools\\record_p2_shots.py OUTPUT_FOLDER

The audit song with three Chorus takes and a 4-pass loop recording on the Alto,
a comp built from them (take 1 for 20-24, take 2 for 26-28), lanes open, the
Takes tab showing.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-p2-shots-"))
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
    studio = Studio(Session.new("Comp Audit"))
    studio.import_midi(satb_multitrack(tmp / "satb.mid"))
    studio.save_project(tmp / "Comp Audit")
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
    n = [0]

    def finish(seconds, freq):
        ctx = studio._recording_context
        pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
        frames = int((pre + seconds) * sr)
        n[0] += 1
        path = studio.session.audio_dir / f"raw-shot-{n[0]}.wav"
        t = np.arange(frames) / sr
        wave = 0.3 * np.sin(2 * np.pi * freq * t) * (0.55 + 0.45 * np.sin(2 * np.pi * (0.6 + n[0] * 0.4) * t))
        sf.write(str(path), wave.astype(np.float32)[:, None], sr, subtype="FLOAT")
        studio.engine.stop_record = lambda: RecordResult(
            path=path, start_frame=0, frames=frames, sample_rate=sr, channels=1,
            latency_samples=0, input_name="Test")
        studio.finish_recording()

    chorus_len = tm.beat_to_time(32.0) - tm.beat_to_time(16.0)
    for freq in (220, 247, 262):
        studio.start_recording(chorus)
        finish(chorus_len, freq)
    studio.start_recording(chorus, loop=True)
    finish(4 * chorus_len, 294)
    takes = studio.project.takes_for(alto.id)
    studio.comp_whole_take(alto.id, takes[2].id)
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    studio.comp_take(alto.id, takes[1].id, 26.0, 28.0)
    studio.set_seam_crossfade(alto.id, 20.0, 0.25)
    studio.rate_take(takes[0].id, 4)
    studio.rate_take(takes[1].id, 2)
    studio.set_show_takes(alto.id, True)

    win = MainWindow(studio)
    win.take_prompt = lambda: "keep"
    win.resize(2560, 1400)
    win.show()
    app.processEvents()
    try:
        win._refresh_all()
        win._section_selected(chorus.id)
        win.arrangement._select_track(alto.id) if hasattr(win.arrangement, "_select_track") else None
        win._reveal_tab(win.takes) if hasattr(win, "takes") else None
        win._tick()
        app.processEvents()
        win.grab().save(str(out / "p2_1_take_lanes_comp.png"))
        print("comp:", [(round(a, 2), round(b, 2), c.name) for a, b, c in
                        __import__("acapella.core.comping", fromlist=["x"]).segments(studio.project, alto.id)])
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
