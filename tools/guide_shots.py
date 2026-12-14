"""Screenshots for docs/guide (the singer's guide to the writing and AI tools), offscreen, real fonts.

    .venv\\Scripts\\python.exe tools\\guide_shots.py [OUTPUT_FOLDER]   (default: docs\\guide\\img)

Builds a fresh copy of the demo song (Harmony Road) in a temporary folder and photographs the real
window: the Co-writer beside the Notes roll and beside the arrangement, Arrange my melody's steps,
the Beat Box and the Pitch editor.
Each shot runs in its own process (one hung grab cannot stop the rest). Nothing in your own songs or settings is touched.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="acapella-guide-shots-"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPoint, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

W, H = 1680, 1000


def main(out: Path, only: set[str]) -> None:
    from acapella import demo_song
    from acapella.core.studio import Studio
    from acapella.ui import theme
    from acapella.ui.main_window import MainWindow

    out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    theme.apply(app)

    def pump(seconds: float = 0.3) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)

    tmp = Path(tempfile.mkdtemp(prefix="acapella-guide-"))
    path = demo_song.build(tmp / "Harmony Road.acapproj")
    studio = Studio()
    studio.open_project(path)
    win = MainWindow(studio)
    win.resize(W, H)
    win.show()
    pump(1.0)
    # Dialogs the window may open by itself (first-run tour, audio setup) are closed.
    for w in app.topLevelWidgets():
        if w is not win and w.isVisible() and w.isWindow():
            w.close()
    pump(0.3)

    def shot(name: str, widget=None) -> None:
        pump(0.4)
        (widget or win).grab().save(str(out / f"{name}.png"))
        print("saved", name)

    def want(name: str) -> bool:
        return not only or name in only

    project = studio.project
    tracks = project.tracks
    print("tracks:", [(t.name, getattr(t, "kind", "")) for t in tracks])
    print("sections:", [s.name for s in project.ordered_sections()])

    if want("overview"):
        shot("overview")
    if want("transport"):
        shot("transport", win.transport)

    # -- Co-writer beside the Notes roll: Harmonize on the lead's first phrase
    lead = next((t for t in tracks if project.part_for_track(t) and project.part_for_track(t).notes), None)
    if want("cowriter") and lead is not None:
        win.arrangement._select_track(lead.id)
        win.tabs.setCurrentWidget(win.note_editor)
        pump()
        part = project.part_for_track(lead)
        first = sorted(part.notes, key=lambda n: n.start_beat)
        tm = project.score.tempo_map
        end = tm.bar_to_beat(tm.beat_to_bar(first[0].start_beat)[0] + 4)
        win.note_editor.canvas.selected = {n.id for n in first if n.start_beat < end}
        win.note_editor.open_cowriter("harmonize")
        pump(1.0)
        shot("cowriter_notes_harmonize")
        win.note_editor.cowriter.run("continue")
        pump(1.0)
        shot("cowriter_notes_continue")
        win.note_editor.cowriter.discard()
        win.note_editor.cowriter_toggle.setChecked(False)
        pump()

    # -- Co-writer beside the arrangement (Ctrl+Shift+H) on a section
    if want("cowriter_song"):
        sections = project.ordered_sections()
        if sections:
            win.arrangement.lanes.selected_section = sections[min(1, len(sections) - 1)].id
        panel = win._arrange_cowriter()
        pump(0.6)
        if panel is not None:
            panel.run("harmonize")
            pump(1.0)
        shot("cowriter_song_harmonize")
        if panel is not None:
            panel.discard()

    # -- The Mixer, and an instrument track with its notes in the song
    if want("mixer"):
        win._zone_chosen(win.mixer)
        pump(0.8)
        shot("mixer")
    if want("instrument"):
        keys = next((t for t in tracks if getattr(t, "kind", "") == "instrument"), None)
        if keys is not None:
            win.arrangement._select_track(keys.id)
            win._zone_chosen(win.note_editor)
            pump(0.4)
            header = win.arrangement.headers.headers.get(keys.id)
            if header is not None:
                win.arrangement.lanes_scroll_to = getattr(win.arrangement, "lanes_scroll_to", None)
                area = header.parentWidget()
                while area is not None and not hasattr(area, "ensureWidgetVisible"):
                    area = area.parentWidget()
                if area is not None:
                    area.ensureWidgetVisible(header)
            pump(0.6)
            shot("instrument")

    # -- Beat Box tab
    if want("beatbox"):
        win.tabs.setCurrentWidget(win.beatbox)
        pump(0.6)
        shot("beatbox")

    # -- Pitch editor on a sung clip
    if want("pitch"):
        clip = next((c for c in project.clips if not c.mute and lead is not None and c.track_id == lead.id), None)
        if clip is not None:
            win.tabs.setCurrentWidget(win.pitch_editor)
            win.pitch_editor.load(clip.id)
            pump(3.0)
            shot("pitch_editor")

    # -- A clip's right-click menu (where Arrange this melody / Convert to beatbox / Harmonize live)
    if want("clip_menu"):
        from PySide6.QtWidgets import QMenu

        clip = next((c for c in project.clips if not c.mute and lead is not None and c.track_id == lead.id), None)
        if clip is not None:
            menu = QMenu(win)
            win.arrangement.lanes.clip_actions(menu, clip)
            menu.popup(win.mapToGlobal(QPoint(400, 200)))
            pump(0.5)
            shot("clip_menu", menu)
            menu.close()

    # -- Song menu
    if want("song_menu"):
        bar = win.menuBar()
        song = next(a.menu() for a in bar.actions() if a.text().replace("&", "") == "Song")
        song.popup(win.mapToGlobal(QPoint(200, 30)))
        pump(0.5)
        shot("song_menu", song)
        song.close()

    # -- Arrange my melody: the steps, with the demo's lead as the melody (no transcription needed)
    if want("wizard") and lead is not None:
        from acapella.compose import arranger as A
        from acapella.ui.arrange_wizard import ArrangeWizard

        wiz = ArrangeWizard(studio, win)
        wiz.resize(1200, 780)
        wiz.show()
        pump(0.6)
        shot("wizard_1_melody", wiz)
        part = project.part_for_track(lead)
        wiz.melody_track_id = lead.id
        wiz.melody = sorted(part.notes, key=lambda n: n.start_beat)
        wiz.song = A.song_from_project(project, part)
        wiz._go(2)
        pump(0.6)
        shot("wizard_3_style", wiz)
        wiz.spec = wiz._spec()
        wiz._go(3)
        pump(2.5)
        wiz._finish_drop()
        pump(0.5)
        shot("wizard_4_arrange", wiz)
        wiz._go(4)
        pump(0.6)
        shot("wizard_5_voice", wiz)
        wiz.close()

    win._timer.stop()
    studio.session._dirty = False
    studio.engine.close()
    win.close()
    print("saved to", out)


SHOTS = ("overview", "mixer", "instrument", "transport", "song_menu", "clip_menu", "cowriter", "cowriter_song", "beatbox", "pitch", "wizard")


if __name__ == "__main__":
    args = sys.argv[1:]
    folder = Path(args[0]) if args and not args[0].startswith("-") else ROOT / "docs" / "guide" / "img"
    picked = {a[2:] for a in args if a.startswith("--")}
    if picked:
        main(folder, picked)
    else:
        import subprocess

        for name in SHOTS:
            subprocess.run([sys.executable, __file__, str(folder), f"--{name}"], timeout=240, check=False)
