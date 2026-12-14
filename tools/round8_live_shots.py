"""Round 8, live in the real window on the real-time server (2560x1400, real fonts).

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
        # MIC IN with Monitor off.
        pump(1.0)
        print("MIC IN with monitor off: input_peak", round(float(studio.engine.input_peak), 5))
        win.grab().save(str(out / "r8_0_armed_offer_and_meter.png"))
        # Count-in from beat 0: real clicks, overlay over the arrangement.
        studio.seek_beat(0.0)
        win._toggle_record()
        pump(1.2)
        win.grab().save(str(out / "r8_1_countin_mid.png"))
        state = studio.count_in_state()
        print("count-in mid:", state and state["label"], "bar", state and state["bar"])
        while (s := studio.count_in_state()) is not None and s["label"] != "GO":
            pump(0.02)
        pump(0.15)
        win.grab().save(str(out / "r8_2_countin_go.png"))
        print("count-in shows:", studio.count_in_state() and studio.count_in_state()["label"])
        pump(1.0)
        win._toggle_record()
        pump(0.5)
        # Practice with the soprano fed into the input tap, in real time.
        audio, sr = sf.read(str(DCS / "DCS_LI_QuartetA_Take01_S2_DYN.wav"), dtype="float32", always_2d=True)
        voice = audio.mean(axis=1)
        if sr != int(studio.engine.sample_rate):
            import librosa

            voice = librosa.resample(voice, orig_sr=sr, target_sr=int(studio.engine.sample_rate)).astype(np.float32)
            sr = int(studio.engine.sample_rate)
        studio.seek_beat(0.0)
        win._toggle_practice()
        t0 = time.monotonic()
        fed = 0
        shot_taken = False
        while time.monotonic() - t0 < 16.0:
            due = int((studio.position_beat) * sr)            # the song's time, as the singer hears it
            if studio.engine.input_tap is not None and due > fed:
                studio.engine.input_tap.append(voice[fed:due].copy())
                fed = due
            pump(0.03)
            if not shot_taken and time.monotonic() - t0 > 8.0:
                win.grab().save(str(out / "r8_3_practice_live.png"))
                r = studio.practice_reading
                print("practice live:", r and (r.status, r.sung_name, r.target_name, r.cents and round(r.cents)))
                shot_taken = True
        win._stop()                                  # Stop ends the pass (Practice stays on, scored)
        pump(0.5)
        win.grab().save(str(out / "r8_4_practice_score.png"))
        print("practice result:", studio.practice_result["summary"],
              [(w["note"], round(w["start"], 1), f"{w['in_tune']:.0%}") for w in studio.practice_result["weak_spots"][:3]])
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
