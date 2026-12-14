"""Visual check: the mixer with a reverb and a delay return, a part's SEND button,
the sends dialog and the "+ Bus" menu.

    .venv\\Scripts\\python.exe engine\\sends_visual_check.py

Real window, Qt offscreen, app theme, audio disabled, a temporary copy of the Mary
song and temporary preferences. Screenshots go to engine/results/sends/.
"""
from __future__ import annotations

import faulthandler
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"
OUT = Path(__file__).resolve().parent / "results" / "sends"


def main() -> None:
    faulthandler.dump_traceback_later(150, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_sends_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from acapella.ui.app import build_app
    from acapella.ui.mixer import SendsDialog

    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="strata_sends_")) / SONG.name
    shutil.copytree(SONG, work)
    app, w = build_app(["x", str(work)])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio

    def pump():
        for _ in range(8):
            app.processEvents()

    reverb = st.add_return("Reverb")
    delay = st.add_return("Delay")
    tracks = st.project.tracks
    st.set_send(tracks[0].id, reverb.id, level_db=-6.0)
    st.set_send(tracks[1].id, reverb.id, level_db=-3.0, pre_fader=True)
    st.set_send(tracks[1].id, delay.id, level_db=-12.0)
    w._refresh_all()
    mixer = w.mixer
    w.tabs.setCurrentWidget(mixer) if hasattr(w, "tabs") and w.tabs.indexOf(mixer) >= 0 else None
    mixer.refresh()
    pump()
    w.grab().save(str(OUT / "1_window_mixer.png"))
    mixer.resize(1500, 520)
    mixer.grab().save(str(OUT / "2_mixer.png"))
    dialog = SendsDialog(st, tracks[1].id, w)
    dialog.show()
    pump()
    dialog.grab().save(str(OUT / "3_sends_dialog.png"))
    print("buses:", [b.name for b in st.project.buses])
    print("strip labels:", [mixer.strips[t.id].sends.text() for t in tracks[:3]])
    st.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
