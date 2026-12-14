"""Practice mode states, live in the real window on the real-time server (2560x1400, real fonts).

    .venv\\Scripts\\python.exe tools\\round8_live_shots.py OUTPUT_FOLDER

* Count-in: Record at beat 0 with a two-bar count-in; shots mid-count and on GO.
* Practice: the Dagstuhl soprano (single-singer mic) is fed into the engine's
  input tap in real time -- the path the microphone takes, minus the microphone,
  which is not available here -- with her annotated notes as the track's part;
  shots during the pass and of the score after it.
* MIC IN with Monitor off.

Audio out: "Realtek Digital Output"; in: the Yeti microphone. Hard cap 120 s.
"""
from __future__ import annotations

import csv
import faulthandler
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-r8-shots-"))
os.environ.pop("ACAPELLA_NO_AUDIO", None)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

DCS = Path(__file__).resolve().parents[1] / "ai" / "testdata" / "dcs"


def main(out: Path) -> int:
    faulthandler.dump_traceback_later(120, exit=True)
    from acapella.audio import devices as dv
    from acapella.core.model import Note
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.core.timebase import TempoEvent
    from acapella.ui import theme
    from acapella.ui.main_window import MainWindow

    out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    guard = QTimer()
    guard.timeout.connect(lambda: app.activeModalWidget() and app.activeModalWidget().close())
    guard.start(200)

    def pump(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.005)

    tmp = Path(tempfile.mkdtemp())
    studio = Studio(Session.new("Locus iste practice"))
    studio.prefs.audio_engine = "realtime"
    studio.engine.close()
    studio.engine = studio._make_engine()
    studio.engine.on_stop = studio._on_transport_stopped
    studio.project.score.tempo_map.events = [TempoEvent(0.0, 60.0)]   # one beat a second: beats = seconds
    soprano = studio.add_track("Soprano")
    part = studio.project.part_for_track(soprano)
    with open(DCS / "DCS_LI_QuartetA_Take01_Stereo_STM_S.csv", newline="") as f:
        part.notes = [Note(start_beat=float(a), end_beat=float(b), pitch=int(round(float(p))))
                      for a, b, p in csv.reader(f) if float(a) < 40.0]
    studio.add_section(None) if not studio.project.sections else None
    studio.save_project(tmp / "Locus iste practice")
    devs = dv.list_devices()
    inp = next(d for d in devs if "Yeti" in d.name and "WASAPI" in d.host_api and d.max_input_channels)
    outd = next(d for d in devs if "Realtek Digital Output" in d.name and "WASAPI" in d.host_api)
    st = studio.project.settings
    st.input_device, st.output_device, st.exclusive_mode = inp.label("in"), outd.label("out"), False
    st.count_in_bars, st.count_in_enabled, st.click_enabled = 2, True, False
    st.monitor_enabled = False
    soprano.armed = True

    win = MainWindow(studio)
    win.take_prompt = lambda: "keep"
    win.resize(2560, 1400)
    win.show()
    pump(3.0)
    print("realtime:", studio.realtime, "|", studio.audio.message)
    if not studio.realtime:
        return 2
    try:
        win._reveal_tab(win.note_editor)
        win.arrangement._select_track(soprano.id)
        pump(1.0)
        win.grab().save(str(out / "ps_1_off.png"))                       # Practice off: the editor as it is
        audio, sr = sf.read(str(DCS / "DCS_LI_QuartetA_Take01_S2_DYN.wav"), dtype="float32", always_2d=True)
        voice = audio.mean(axis=1)
        if sr != int(studio.engine.sample_rate):
            import librosa

            voice = librosa.resample(voice, orig_sr=sr, target_sr=int(studio.engine.sample_rate)).astype(np.float32)
            sr = int(studio.engine.sample_rate)

        def sing(seconds, shot=None, at=None):
            t0, fed, taken = time.monotonic(), int(max(0.0, studio.position_beat) * sr), False
            while time.monotonic() - t0 < seconds:
                due = int(max(0.0, studio.position_beat) * sr)
                if studio.engine.input_tap is not None and due > fed:
                    studio.engine.input_tap.append(voice[fed:due].copy())
                fed = max(fed, due)
                pump(0.02)
                if shot and not taken and time.monotonic() - t0 > at:
                    win.grab().save(str(out / shot))
                    taken = True

        # On: a silent first pass, stopped -> "on but stopped".
        studio.seek_beat(0.0)
        win._toggle_practice()
        pump(2.0)
        win._stop()
        pump(0.6)
        win.grab().save(str(out / "ps_3_on_but_stopped.png"))
        print("on-but-stopped banner:", win.practice_layer.banner.text.text())
        # Play: a sung pass, shot while playing; Stop -> the score and weak notes.
        studio.seek_beat(0.0)
        studio.playback.play() if getattr(studio, "playback", None) else studio.play()
        sing(14.0, "ps_2_practising_playing.png", 9.0)
        win._stop()
        pump(0.6)
        win.grab().save(str(out / "ps_4_after_a_pass.png"))
        print("after a pass:", win.practice_layer.banner.text.text())
        # Exit with the banner's button, then record a take: the overlay labelled RECORDING.
        win.practice_layer.banner.exit.click()
        pump(0.5)
        print("after exit: practice_mode", studio.practice_mode, "| overlay visible", win.practice_layer.isVisible())
        st.count_in_bars = 1
        studio.seek_beat(4.0)
        win._toggle_record()
        sing(7.0, "ps_5_recording.png", 6.0)
        win._toggle_record()
        pump(0.5)
    finally:
        guard.stop()
        for timer in win.findChildren(QTimer):
            timer.stop()
        studio._recording_context = None
        studio.engine.close()
        studio.session._dirty = False
        win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shots")))
