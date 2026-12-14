"""End-to-end check in the real window (2560x1400, real fonts): record -> retake ->
punch -> comp -> flatten, with a screenshot after each step and the Alto's clips
printed, so a regression anywhere along the way shows.

    .venv\\Scripts\\python.exe tools\\record_e2e_shots.py OUTPUT_FOLDER
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-e2e-shots-"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


def main(out: Path) -> int:
    from acapella.audio.engine import RecordResult
    from acapella.core import comping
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
    studio = Studio(Session.new("E2E"))
    studio.import_midi(satb_multitrack(tmp / "satb.mid"))
    studio.save_project(tmp / "E2E")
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
    problems: list[str] = []

    def sing(seconds, freq):
        ctx = studio._recording_context
        pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
        frames = int((pre + seconds) * sr)
        n[0] += 1
        path = studio.session.audio_dir / f"raw-e2e-{n[0]}.wav"
        t = np.arange(frames) / sr
        wave = 0.3 * np.sin(2 * np.pi * freq * t) * (0.55 + 0.45 * np.sin(2 * np.pi * (0.7 + 0.3 * n[0]) * t))
        sf.write(str(path), wave.astype(np.float32)[:, None], sr, subtype="FLOAT")
        studio.engine.stop_record = lambda: RecordResult(
            path=path, start_frame=0, frames=frames, sample_rate=sr, channels=1,
            latency_samples=0, input_name="Test")

    def audible():
        return sorted((round(c.start_beat, 2), round(studio.project.clip_end_beat(c), 2), c.name)
                      for c in studio.project.clips if c.track_id == alto.id and not c.mute)

    def check_covered(step):
        x, spans = 16.0, sorted((a, b) for a, b, _n in audible())
        for a, b in spans:
            if a <= x + 0.05 and b > x:
                x = b
        if x < 32.0 - 0.05:
            problems.append(f"{step}: the chorus is not covered to 32 (only to {x:.2f})")

    win = MainWindow(studio)
    win.take_prompt = lambda: "keep"
    win.resize(2560, 1400)
    win.show()
    app.processEvents()

    def shot(name):
        win._refresh_all()
        win._section_selected(chorus.id)
        win._tick()
        app.processEvents()
        app.processEvents()                  # a second pass: the header column re-lays out
        win.grab().save(str(out / name))
        print(f"{name}: {audible()}")
        if os.environ.get("E2E_DEBUG"):
            from acapella.ui.arrangement import TrackHeader, row_height
            for h in win.findChildren(TrackHeader):
                if h.isVisible():
                    t = studio.project.track_by_id(h.track_id)
                    print("   header", t.name, h.height(), "row", row_height(studio.project, t),
                          "y", h.mapTo(win, h.rect().topLeft()).y())
            lanes = win.arrangement.lanes
            print("   lanes", [(t.name, y, hgt) for t, y, hgt in lanes.lane_rects()],
                  "lanes top", lanes.mapTo(win, lanes.rect().topLeft()).y())

    try:
        chorus_len = tm.beat_to_time(32.0) - tm.beat_to_time(16.0)
        # 1. Record the chorus from the playhead at 16.
        studio.engine._pos = studio.beat_to_frame(16.0)
        win._toggle_record()
        sing(chorus_len, 220)
        win._toggle_record()
        check_covered("record")
        shot("e2e_1_record.png")
        # 2. Retake 20..24 (New take): only that stretch replaced.
        studio.engine._pos = studio.beat_to_frame(20.0)
        win._toggle_record()
        sing(tm.beat_to_time(24.0) - tm.beat_to_time(20.0), 247)
        win._toggle_record()
        check_covered("retake")
        shot("e2e_2_retake_20_24.png")
        # 3. Punch 26..28.
        studio.set_punch_range(26.0, 28.0)
        win.transport.refresh()
        win._toggle_record()
        sing(tm.beat_to_time(28.5) - tm.beat_to_time(26.0), 262)
        win._toggle_record()
        studio.set_punch_enabled(False)
        check_covered("punch")
        shot("e2e_3_punch_26_28.png")
        # 4. Comp: take lanes open, take 1 back over 20..24 by clicking its lane.
        takes = studio.project.takes_for(alto.id)
        studio.set_show_takes(alto.id, True)
        studio.promote_take(alto.id, takes[0].id, 22.0)
        seg = comping.segment_at(studio.project, alto.id, 22.0)
        if seg is None or seg[2].take_id != takes[0].id:
            problems.append("comp: take 1 is not playing at 22 after promoting it")
        check_covered("comp")
        shot("e2e_4_comp.png")
        # 5. Flatten the comp into one take.
        flat = studio.flatten_comp(alto.id, chorus.id)
        if flat is None:
            problems.append("flatten: nothing came back")
        check_covered("flatten")
        shot("e2e_5_flatten.png")
    finally:
        guard.stop()
        for timer in win.findChildren(QTimer):
            timer.stop()
        studio._recording_context = None
        studio.engine.close()
        studio.session._dirty = False
        win.close()
    print("PROBLEMS:" if problems else "no problems found", *problems, sep="\n  ")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shots")))
