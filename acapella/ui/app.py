"""Application entry point."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ..core.studio import Studio
from ..version import __version__
from . import theme
from .main_window import MainWindow


def build_app(argv: list[str] | None = None) -> tuple[QApplication, MainWindow]:
    argv = list(argv if argv is not None else sys.argv)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeMenuBar, False)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("Acapella Studio")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Acapella Studio")
    icon = Path(__file__).resolve().parents[2] / "resources" / "acapella_studio.ico"
    if icon.exists():
        from PySide6.QtGui import QIcon

        app.setWindowIcon(QIcon(str(icon)))
    if sys.platform == "win32":
        # its own taskbar group and icon, not python's
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AcapellaStudio.AcapellaStudio")
        except Exception:  # noqa: BLE001
            pass
    theme.apply(app)

    # The app was called Strata for a while: its settings are copied over the first time
    # settings_dir() is asked for, and Documents/Strata (its songs) is renamed here, once.
    from ..core import prefs as _prefs

    try:
        _prefs.migrate_documents()
    except Exception:  # noqa: BLE001 - never stop the app from starting
        pass

    studio = Studio()
    for argument in argv[1:]:
        candidate = Path(argument)
        if candidate.exists():
            try:
                if candidate.suffix.lower() in (".mid", ".midi"):
                    studio.import_midi(candidate)
                else:
                    studio.open_project(candidate)
            except Exception as exc:  # noqa: BLE001
                # The shipped launcher is `start "" pythonw.exe main.py %*`: a
                # GUI process with no console, so a print here reached nobody
                # and the window came up on an empty song, indistinguishable
                # from the app having lost the song. Studio.messages survives
                # until a window shows it, which MainWindow does at startup.
                studio.note_message(f"Could not open {candidate.name}: {exc}")
            break

    window = MainWindow(studio)
    return app, window


def install_error_log(window: MainWindow | None = None) -> Path | None:
    """Keep a record of everything that goes wrong, and tell the user when it does.

    Acapella Studio runs without a console (pythonw, or the windowed packaged exe), so a traceback printed
    to stderr reached nobody. core/diagnostics.py now keeps rotating logs in ``<settings>/logs``,
    catches errors on every thread and hard crashes, and watches for a frozen window;
    ui/diagnostics_ui.py adds the bug-report dialog. Returns the log's path.
    """
    from ..core import diagnostics

    path = diagnostics.setup_logging()
    diagnostics.install_hooks()
    if window is not None:
        from . import diagnostics_ui

        diagnostics_ui.install(window)
    return path


def _startup_failed(exc: BaseException) -> None:
    """Acapella Studio could not open its window: say so, and where the details are, instead of vanishing."""
    from ..core import diagnostics

    diagnostics.log.exception("Acapella Studio could not start")
    try:
        from PySide6.QtWidgets import QMessageBox

        QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, "Acapella Studio could not start",
                             f"Acapella Studio could not start because of a problem:\n{exc}\n\n"
                             f"The details are in {diagnostics.logs_dir() / 'acapella.log'}")
    except Exception:  # noqa: BLE001 - nothing more we can do
        pass


def main(argv: list[str] | None = None) -> int:
    # First of all, so that anything going wrong from here on is written down.
    from ..core import diagnostics

    unclean = diagnostics.start()
    # Pitch analysis runs in worker processes, so it can never stall playback or the window
    # (see dsp/offload.py). Started now so the workers are ready before the first part is tuned.
    from ..dsp import offload

    offload.enable(True)
    offload.warm_up()
    try:
        app, window = build_app(argv)
    except Exception as exc:  # noqa: BLE001
        _startup_failed(exc)
        offload.shutdown()
        return 1
    from . import diagnostics_ui

    diagnostics_ui.install(window, unclean)
    window.show()
    window.start_recovery()
    try:
        from . import updates_ui

        updates_ui.install(window)          # the daily update check, and "What's new" after an update
    except Exception:  # noqa: BLE001 - never stop the app from starting
        diagnostics.log.exception("update check not started")
    try:
        from . import ai_setup_ui, mac_install

        ai_setup_ui.install(window)
        mac_install.offer(window)
    except Exception:  # noqa: BLE001 - never stop the app from starting
        diagnostics.log.exception("the first-start offers were not shown")
    if not getattr(window.studio.prefs, "tour_seen", False):
        from PySide6.QtCore import QTimer

        QTimer.singleShot(1200, window.show_tour)      # the first time: what everything is for
    try:
        code = app.exec()
        try:
            from . import ai_setup_ui, updates_ui

            ai_setup_ui.job().close()
            updates_ui.install_on_close(window)     # an update that came down while the app was open
        except Exception:  # noqa: BLE001 - the app is closing, and must close
            diagnostics.log.exception("closing the updater and the AI set-up")
        return code
    finally:
        offload.shutdown()
        diagnostics.mark_clean_exit()


if __name__ == "__main__":
    raise SystemExit(main())
