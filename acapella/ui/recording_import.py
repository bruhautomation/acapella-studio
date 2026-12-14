"""File > Import from a recording: an a cappella song becomes a new project with
one part per singer, each singer's own voice on its track, and the recording
alongside for comparison."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.from_recording import EngineError, apply_recording, engine_problem, run_engine
from ..core.prefs import songs_dir
from ..core.session import PROJECT_SUFFIX, song_name_for
from ..core.studio import Studio
from . import theme
from .ai_engine_locate import show_problem
from .widgets import error_reason, report_error

log = logging.getLogger(__name__)

AUDIO_FILTER = "Audio (*.mp3 *.wav *.m4a *.flac *.ogg *.aac)"


class _Signals(QObject):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)


class RecordingImportDialog(QDialog):
    def __init__(self, studio: Studio, parent: QWidget | None = None, audio: str = "") -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Import from a recording")
        self.setMinimumWidth(600)
        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._cancel = threading.Event()
        self._running = False
        self.summary = ""

        root = QVBoxLayout(self)
        from .ai_notes import badge_row

        root.addLayout(badge_row("recording", self))
        intro = QLabel(
            "Choose an a cappella recording. Acapella Studio separates the singers, writes down "
            "what each one sings, and makes a new song with one part per singer: lead, soprano, "
            "alto, tenor, bass, and the beatbox.\n\n"
            "Each part's track also carries that singer's own voice from the recording. Its "
            "NOTES ↔ SUNG slider (in the Mixer) fades between the written notes and the real singer, so you can hear "
            "where the notes need fixing in the Notes tab. Solo a part to learn it. The whole "
            "recording is on its own track, muted until you want it.\n\n"
            "Takes about a minute per 4 minutes of song. Everything runs on this PC."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        form = QFormLayout()
        row = QHBoxLayout()
        self.audio = QLineEdit(audio)
        self.audio.setToolTip("The a cappella song to transcribe")
        self.audio.textChanged.connect(self._suggest_folder)
        browse = QPushButton("Browse...")
        browse.setToolTip('Choose the recording (an audio file) to build the song from')
        browse.clicked.connect(self._browse_audio)
        row.addWidget(self.audio, 1)
        row.addWidget(browse)
        form.addRow("Recording", row)

        row2 = QHBoxLayout()
        self.folder = QLineEdit()
        self.folder.setToolTip("Where the new song project is saved")
        browse2 = QPushButton("Browse...")
        browse2.setToolTip('Choose the folder to save the new song in')
        browse2.clicked.connect(self._browse_folder)
        row2.addWidget(self.folder, 1)
        row2.addWidget(browse2)
        form.addRow("Save the song as", row2)
        root.addLayout(form)

        self.progress = QProgressBar()
        self.progress.hide()      # shown once the job starts: an empty bar before it looked broken
        self.progress.setRange(0, 100)
        root.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without changing anything')
        self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        self.run = buttons.addButton("Import", QDialogButtonBox.ButtonRole.AcceptRole)
        self.run.setToolTip("Separate the singers and write their parts now")
        self.run.clicked.connect(self._start)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        problem = engine_problem()
        if problem:
            show_problem(self.status, problem, self._engine_found)
            self.status.setStyleSheet(f"color:{theme.RECORD};")
            self.run.setEnabled(False)
        self._suggest_folder()

    def _engine_found(self) -> None:
        problem = engine_problem()
        if problem:
            show_problem(self.status, problem, self._engine_found)
            return
        self.status.setStyleSheet("")
        self.run.setEnabled(True)

    # ------------------------------------------------------------------ inputs
    def _browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose an a cappella recording", self.audio.text(),
                                              AUDIO_FILTER)
        if path:
            self.audio.setText(path)

    def _browse_folder(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save the new song as", self.folder.text(),
                                              f"Acapella Studio song (*{PROJECT_SUFFIX})")
        if path:
            self.folder.setText(path if path.endswith(PROJECT_SUFFIX) else path + PROJECT_SUFFIX)

    def _suggest_folder(self) -> None:
        src = Path(self.audio.text().strip())
        if not src.name:
            return
        base = songs_dir(create=True) / f"{src.stem}{PROJECT_SUFFIX}"
        n = 2
        while base.exists():
            base = songs_dir() / f"{src.stem} ({n}){PROJECT_SUFFIX}"
            n += 1
        self.folder.setText(str(base))

    # ------------------------------------------------------------------ run
    def _start(self) -> None:
        if self._running:
            return
        audio = Path(self.audio.text().strip())
        target = Path(self.folder.text().strip())
        if not audio.is_file():
            QMessageBox.warning(self, "No recording", "Choose the recording to import first.")
            return
        if not target.name:
            QMessageBox.warning(self, "No folder", "Choose where to save the new song.")
            return
        # A file of that name (not a folder) made iterdir() throw.
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            QMessageBox.warning(self, "Name in use", f"{target.name} already exists. Choose another name.")
            return
        # A new, saved project first: the separated voices are written into its audio folder.
        # (If the import fails or is stopped, _on_failed takes this folder away again.)
        try:
            self.studio.new_project(song_name_for(target))
            self.studio.save_project(target)
        except Exception as exc:  # noqa: BLE001
            report_error(self, "Could not create the song", "The new song could not be saved there.", exc,
                         "Choose another place to save it, then press Import again.")
            return
        self._created = target
        out_dir = target / "from-recording"
        # A fresh Event every run: one left set by Stop made every later run stop at once.
        self._cancel = threading.Event()
        signals, cancel = self._signals, self._cancel

        def work() -> None:
            try:
                run = run_engine(audio, out_dir, lambda f, m: signals.progress.emit(float(f), str(m)), cancel)
                signals.done.emit(run)
            except Exception as exc:  # noqa: BLE001
                if str(exc) == "Cancelled":
                    signals.failed.emit("Cancelled")
                else:
                    log.warning("Import from a recording failed", exc_info=True)
                    signals.failed.emit(error_reason(exc))

        self._set_running(True)
        self.progress.show()
        self.progress.setValue(0)
        self.status.setStyleSheet("")
        self.status.setText("Starting the engine...")
        threading.Thread(target=work, daemon=True, name="import-recording").start()

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.run.setEnabled(not running)
        self.audio.setEnabled(not running)
        self.folder.setEnabled(not running)
        self.cancel_button.setText("Stop" if running else "Cancel")

    def _on_progress(self, fraction: float, message: str) -> None:
        self.progress.setValue(int(fraction * 100))
        self.status.setText(message)

    def _on_done(self, run) -> None:
        try:
            info = apply_recording(self.studio, run)
            self.studio.save_project()
        except Exception as exc:  # noqa: BLE001
            log.warning("Loading the imported parts failed", exc_info=True)
            kept, self._created = self._created, None       # the engine's work is in it: keep it
            self._on_failed(f"The parts were written but could not be loaded. {error_reason(exc)} "
                            f"The separated voices are kept in {kept or 'the song folder'}.")
            return
        self._created = None
        self._set_running(False)
        self.progress.setValue(100)
        self.summary = (f"{len(info['parts'])} parts ({', '.join(info['parts'])}), "
                        f"tempo about {info['tempo']:.0f} BPM, done in {info['seconds']:.0f} s")
        self.accept()

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self.progress.setValue(0)
        removed = self._remove_created()
        if message == "Cancelled":
            self.status.setText("Stopped. Nothing was imported." if removed else
                                "Stopped. The empty song that was created can be deleted.")
        else:
            self.status.setText(f"Import failed: {message} Check the recording plays, then try again.")
        self.status.setStyleSheet(f"color:{theme.RECORD};")

    def _remove_created(self) -> bool:
        """Take away the song folder this run made (it was empty or absent before), leave an untitled
        song open instead of one pointing at it, and suggest the name again for the next try."""
        import shutil

        target, self._created = getattr(self, "_created", None), None
        if target is None:
            return False
        try:
            self.studio.new_project()
            shutil.rmtree(target)
        except Exception:  # noqa: BLE001 - leave it; the message says it can be deleted
            log.warning("Could not remove %s", target, exc_info=True)
            return False
        self._suggest_folder()
        return True

    def reject(self) -> None:
        if self._running:
            self._cancel.set()
            self.status.setText("Stopping...")
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._running:
            self._cancel.set()
            event.ignore()
            return
        super().closeEvent(event)
