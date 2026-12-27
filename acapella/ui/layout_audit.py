"""The window audit: open every dialog and panel, make each as small as it allows and then twice that, and
report anything cut off -- plus the main window at 1280 x 720, 1920 x 1080 and 2560 x 1440.

    python -m acapella.ui.layout_audit                 # prints a JSON report
    python -m acapella.ui.layout_audit --shots DIR     # ...and saves a screenshot of each, small and big
    QT_SCALE_FACTOR=1.5 python -m acapella.ui.layout_audit     # the same at 150 % scaling

Run it with the system's fonts (QT_QPA_FONTDIR), since sizes only mean something in the fonts people see;
tests/test_window_layout.py does. Screens are in physical pixels: at 150 %, 1920 x 1080 gives the window
1280 x 720 to lay out in. (Windows does not offer 150 % on a 1280 x 720 screen, so that pair is not checked.)
"""
from __future__ import annotations

import importlib
import inspect
import json
import os
import pkgutil
import sys
import tempfile
from pathlib import Path

#: Not checked: the arranger session is rebuilding Harmonize (with the Co-writer) as one panel, and the
#: command palette is a frameless pop-up sized to the window it is over.
LEFT_ALONE = {"HarmonizeDialog", "CommandPalette"}
SCREENS = ((1280, 720), (1920, 1080), (2560, 1440))


def dialog_classes() -> list[type]:
    from PySide6.QtWidgets import QDialog

    import acapella.ui as ui

    out = []
    for info in pkgutil.iter_modules(ui.__path__):
        if info.name == "layout_audit":
            continue
        mod = importlib.import_module(f"acapella.ui.{info.name}")
        for obj in vars(mod).values():
            if (inspect.isclass(obj) and issubclass(obj, QDialog) and obj.__module__ == mod.__name__
                    and obj.__name__ not in LEFT_ALONE):
                out.append(obj)
    return sorted(out, key=lambda c: (c.__module__, c.__name__))


def _song(studio, folder: Path) -> Path:
    """A small four-part song, and a MIDI file of it for the import dialog."""
    import mido

    from ..core.model import PartRole

    path = folder / "four.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    for i, (name, base) in enumerate((("Soprano", 72), ("Alto", 67), ("Tenor", 60), ("Bass", 48))):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        for k, step in enumerate((0, 2, 4, 5, 7, 5, 4, 2)):
            tr.append(mido.Message("note_on", note=base + step, velocity=90, channel=i, time=0))
            tr.append(mido.Message("note_off", note=base + step, velocity=0, channel=i, time=480))
        mid.tracks.append(tr)
    mid.save(str(path))
    studio.import_midi(path)
    if not studio.project.tracks:
        studio.add_track("Lead", PartRole.LEAD)
    return path


def make(cls, win, folder: Path, midi: Path):
    """One of each dialog, with what it needs."""
    studio = win.studio
    track = studio.project.tracks[0]
    name = cls.__name__
    if name == "MidiImportDialog":
        return cls(str(midi), win)
    if name == "SendsDialog":
        return cls(studio, track.id, win)
    if name == "ShortcutsDialog":
        return cls(win.shortcut_defaults(), "Acapella Studio", {}, win)
    if name == "KeyboardMap":
        return cls(win._commands, win.transport.computer_keys, win._edit_shortcuts, win)
    if name == "AssistantSettingsDialog":
        return cls(studio.prefs, win)
    if name == "UpdateDialog":
        from ..core import updates as U

        notes = "\n".join(f"- A change with a fairly long description, number {i}." for i in range(40))
        return cls(win, U.Release(tag="v9.9.9", name="Acapella Studio 9.9.9", notes=notes,
                                  page="https://example.invalid/release",
                                  assets=[U.Asset("AcapellaStudio-9.9.9-setup.exe", "https://example.invalid/a")]))
    if name == "ReadyDialog":
        from ..core import updates as U

        return cls(win, U.Prepared("9.9.9", folder / "setup.exe"))
    if name in ("RemoveVoiceDialog", "EditVoiceDialog"):
        from ..core import voice_library as VL

        vf = folder / "voice"
        vf.mkdir(exist_ok=True)
        v = VL.Voice(name="Test voice", folder=vf)
        return cls(v, [("A song", 2)], win) if name == "RemoveVoiceDialog" else cls(v, win)
    errors = []
    for args in ((studio, win), (win,), (studio.prefs, win), (studio,), ()):
        try:
            return cls(*args)
        except TypeError as exc:
            errors.append(exc)
    raise TypeError(f"no way to open {name}: {errors[-1]}")


def audit(shots: Path | None = None) -> dict:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    folder = Path(tempfile.mkdtemp(prefix="strata-layout-"))
    os.environ.setdefault("ACAPELLA_CONFIG_DIR", str(folder / "cfg"))
    from PySide6.QtWidgets import QApplication

    from ..core.session import Session
    from ..core.studio import Studio
    from . import clipcheck, theme, window_state
    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(["layout-audit"])
    theme.apply(app)
    scale = float(app.devicePixelRatio()) or 1.0
    studio = Studio(Session.new("Layout audit"))
    midi = _song(studio, folder)
    win = MainWindow(studio)
    win.resize(1280, 720)
    win.show()
    app.processEvents()
    problems: list[str] = []
    sizes: dict[str, list[int]] = {}
    cap_w, cap_h = window_state.MAX_MIN_WIDTH, window_state.MAX_MIN_HEIGHT
    classes = dialog_classes()
    for cls in classes:
        name = cls.__name__
        try:
            dialog = make(cls, win, folder, midi)
        except Exception as exc:  # noqa: BLE001 - reported
            problems.append(f"{name}: could not open ({exc!r})"[:200])
            continue
        try:
            dialog.show()
            app.processEvents()
            least = dialog.minimumSize().expandedTo(dialog.minimumSizeHint())
            sizes[name] = [least.width(), least.height()]
            if not dialog.isSizeGripEnabled() or dialog.maximumWidth() <= least.width():
                problems.append(f"{name}: cannot be resized")
            if least.width() > cap_w or least.height() > cap_h:
                problems.append(f"{name}: at its smallest {least.width()}x{least.height()}, more than a "
                                f"1280x720 screen holds")
            for label, size in (("min", least), ("big", least * 2)):
                dialog.resize(size)
                app.processEvents()
                cut = clipcheck.clipped(dialog)
                if cut:
                    problems.append(f"{name} at {size.width()}x{size.height()}: {'; '.join(cut[:3])}")
                if shots is not None:
                    dialog.grab().save(str(shots / f"{label}_{cls.__module__.split('.')[-1]}_{name}.png"))
        finally:
            dialog.hide()
            dialog.deleteLater()
            app.processEvents()
    # The main window on each screen.
    for w, h in SCREENS:
        if scale > 1.25 and (w, h) == (1280, 720):
            continue
        lw, lh = int(w / scale), int(h / scale) - int(40 / scale)        # less the taskbar
        hint = win.minimumSizeHint()
        if hint.width() > lw or hint.height() > lh:
            problems.append(f"main window: needs {hint.width()}x{hint.height()}, a {w}x{h} screen at "
                            f"{scale:.0%} gives {lw}x{lh}")
        win.resize(lw, lh)
        for _ in range(3):
            app.processEvents()
        win._apply_default_split()
        app.processEvents()
        cut = clipcheck.clipped(win)
        if cut:
            problems.append(f"main window at {w}x{h} ({scale:.0%}): {'; '.join(cut[:3])}")
        bar = win.transport.strip.horizontalScrollBar()
        if bar.isVisible() and bar.maximum() > 0:
            problems.append(f"transport scrolls at {w}x{h} ({scale:.0%}): {bar.maximum()} px out of sight")
        if shots is not None:
            win.grab().save(str(shots / f"main_{w}x{h}_{int(scale * 100)}.png"))
    win._timer.stop()
    studio.session._dirty = False
    win.close()
    studio.engine.close()
    return {"scale": scale, "dialogs": len(classes), "sizes": sizes, "problems": problems}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    shots = None
    if "--shots" in argv:
        shots = Path(argv[argv.index("--shots") + 1])
        shots.mkdir(parents=True, exist_ok=True)
    report = audit(shots)
    print("REPORT " + json.dumps(report), flush=True)
    os._exit(0)                     # no slow teardown of a whole window tree


if __name__ == "__main__":
    raise SystemExit(main())
