"""Visual check: the real app window on the real-time engine.

    .venv\\Scripts\\python.exe engine\\visual_check.py

Builds the actual MainWindow (Qt offscreen) on a temporary copy of the Mary song,
with temporary preferences (Yeti, WASAPI shared, engine "auto"), plays ~8 s, takes
screenshots of the Mixer tab and the arrangement while it plays, moves the Lead
fader with the fader widget itself, and screenshots again. PNGs go to
engine/results/visual/. Hard cap 75 s; the user's preferences are never touched.
"""
from __future__ import annotations

import faulthandler
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"
OUT = Path(__file__).resolve().parent / "results" / "visual"


def main() -> None:
    faulthandler.dump_traceback_later(75, exit=True)
    cfg = Path(tempfile.mkdtemp(prefix="strata_visual_cfg_"))
    (cfg / "Acapella Studio").mkdir()
    (cfg / "Acapella Studio" / "preferences.json").write_text(json.dumps({
        "input_device": "Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]",
        "output_device": "Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]",
        "sample_rate": 48000, "block_size": 256, "exclusive_mode": False,
        "audio_configured": True, "click_enabled": False, "audio_engine": "auto",
    }))
    os.environ["ACAPELLA_CONFIG_DIR"] = str(cfg)
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from PySide6.QtCore import QTimer

    from acapella.ui.app import build_app

    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="strata_visual_")) / SONG.name
    shutil.copytree(SONG, work)
    app, w = build_app(["x", str(work)])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio
    notes: list[str] = []

    def shot(name: str) -> None:
        app.processEvents()
        w.grab().save(str(OUT / f"{name}.png"))
        notes.append(name)

    def start() -> None:
        st.apply_audio_settings()
        notes.append(f"engine={type(st.engine).__name__} realtime={st.realtime} audio={st.audio.message}")
        st.wait_for_render(40)
        bpm = st.project.score.tempo_map.events[0].bpm
        st.play(20.0 * bpm / 60.0)
        QTimer.singleShot(2500, arrangement)

    def arrangement() -> None:
        shot("1_arrangement_playing")
        w.tabs.setCurrentWidget(w.mixer)
        QTimer.singleShot(1200, mixer_before)

    def mixer_before() -> None:
        shot("2_mixer_playing")
        lead = next(t for t in st.project.tracks if t.name == "Lead")
        strip = w.mixer.strips[lead.id]
        t0 = time.perf_counter()
        strip.fader.setValue(-200)            # the widget itself: -20.0 dB
        notes.append(f"fader moved via widget; edit handled in {(time.perf_counter()-t0)*1000:.1f} ms; "
                     f"Lead gain now {lead.gain_db} dB")
        QTimer.singleShot(1500, mixer_after)

    def mixer_after() -> None:
        shot("3_mixer_after_fader")
        notes.append(f"position {st.engine.position / st.engine.sample_rate:.2f} s, "
                     f"state {st.engine.state.value}, xruns {st.engine.xruns}")
        st.stop()
        QTimer.singleShot(300, app.quit)

    QTimer.singleShot(1500, start)
    app.exec()
    st.shutdown()
    for n in notes:
        print(n)
    print("screenshots in", OUT)
    sys.stdout.flush()
    shutil.rmtree(work.parent, ignore_errors=True)
    os._exit(0)


if __name__ == "__main__":
    main()
