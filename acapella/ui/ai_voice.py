"""AI Voice menu: make a voice from your singing, then hear the written parts sung in it."""
from __future__ import annotations

import tempfile
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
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
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import ai_voice as AV
from ..core.from_recording import EngineError
from ..core.studio import Studio
from . import theme
from .ai_engine_locate import show_problem
from .widgets import compact

AUDIO_FILTER = "Audio (*.wav *.mp3 *.m4a *.flac *.ogg)"


class _Signals(QObject):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)


class _Job(QDialog):
    """Shared run/progress/cancel plumbing for the two dialogs."""

    def _init_job(self, run_label: str) -> QDialogButtonBox:
        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._cancel = threading.Event()
        self._running = False
        self.progress = QProgressBar()
        self.progress.hide()      # shown once the job starts: an empty bar before it looked broken
        self.progress.setRange(0, 100)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without changing anything')
        self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        self.run = buttons.addButton(run_label, QDialogButtonBox.ButtonRole.AcceptRole)
        self.run.clicked.connect(self._start)
        buttons.rejected.connect(self.reject)
        return buttons

    def _launch(self, work) -> None:
        signals, cancel = self._signals, self._cancel

        def go():
            try:
                signals.done.emit(work(lambda f, m: signals.progress.emit(float(f), str(m)), cancel))
            except Exception as exc:  # noqa: BLE001
                # Never an empty reason: "Did not work: " with nothing after it told the singer nothing.
                signals.failed.emit(str(exc) or exc.__class__.__name__)

        self._running = True
        self.progress.show()
        self._cancel.clear()
        self.run.setEnabled(False)
        self.cancel_button.setText("Stop")
        self.status.setStyleSheet("")
        self.status.setText("Starting the AI engine...")
        self.progress.setValue(0)
        threading.Thread(target=go, daemon=True, name="ai-voice").start()

    def _on_progress(self, fraction: float, message: str) -> None:
        self.progress.setValue(int(fraction * 100))
        self.status.setText(message)

    def _on_failed(self, message: str) -> None:
        self._running = False
        self.run.setEnabled(True)
        self.cancel_button.setText("Cancel")
        self.progress.setValue(0)
        stopped = message in ("Cancelled", "Stopped.")      # the two words a stop comes back as
        self.status.setText("Stopped." if stopped else f"Did not work: {message}")
        self.status.setStyleSheet(f"color:{theme.RECORD};")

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


# ============================================================================ make a voice
def manage_button(dialog: QDialog) -> QPushButton:
    """"Manage voices..." for the make/sing dialogs: opens AI > Manage AI voices over them."""
    b = QPushButton("Manage voices...")
    b.setToolTip("See every AI voice: rename, edit, re-make, copy, export, remove or restore them.")

    def go():
        from .voice_manager import ManageVoicesDialog

        dlg = ManageVoicesDialog(dialog.studio, dialog)
        dlg.exec()
        if dlg.changed and hasattr(dialog, "_voices_changed"):
            dialog._voices_changed()

    b.clicked.connect(go)
    return b


class MakeVoiceDialog(_Job):
    """Make a voice. With ``remake``, the voice called ``name`` is made again (its name is fixed and its
    settings kept); ``audio`` and ``words`` pre-fill the recording to make it from."""

    def __init__(self, studio: Studio, parent: QWidget | None = None, name: str = "", audio: str = "",
                 words: str = "", remake: bool = False, keep_source: bool = True) -> None:
        super().__init__(parent)
        self.studio = studio
        self.voice_name = ""
        self.remake = remake
        self.keep_source = keep_source
        self.setWindowTitle(f"Re-make \u201c{name}\u201d" if remake else "Make an AI voice")
        self.setMinimumWidth(620)
        root = QVBoxLayout(self)
        from .ai_notes import badge_row

        root.addLayout(badge_row("ai_voice", self))
        intro = QLabel(
            "Sing 10–20 seconds of a song you know well: your normal voice, clear words, no music "
            "playing, about a hand's width from the mic (Blue Yeti: cardioid, sing into the front). "
            "No training is needed: the singing model copies your voice from that clip.\n\n"
            "To record it here: add a part (Parts menu), arm it and press R, sing, then choose that "
            "take below. Or use any recording of you singing."
        )
        intro.setWordWrap(True)
        compact(intro, "Sing 10–20 seconds you know well, no music.")
        root.addWidget(intro)

        form = QFormLayout()
        self.from_take = QRadioButton("A take in this song")
        self.from_file = QRadioButton("An audio file")
        group = QButtonGroup(self)
        group.addButton(self.from_take)
        group.addButton(self.from_file)
        self.take = QComboBox()
        self.take.setToolTip('Which recorded take in this song to use as the source')
        for label, clip_id in AV.voice_takes(studio):
            self.take.addItem(label, clip_id)
        row = QHBoxLayout()
        row.addWidget(self.from_take)
        row.addWidget(self.take, 1)
        form.addRow(row)
        frow = QHBoxLayout()
        self.file = QLineEdit()
        browse = QPushButton("Browse...")
        browse.setToolTip("Choose an audio file of the voice singing (WAV, MP3, M4A, FLAC or OGG).")
        browse.clicked.connect(self._browse)
        self.from_take.setToolTip("Use a take recorded in this song.")
        self.from_file.setToolTip("Use any recording of the voice singing, e.g. one made on ElevenLabs.")
        frow.addWidget(self.from_file)
        frow.addWidget(self.file, 1)
        frow.addWidget(browse)
        form.addRow(frow)
        (self.from_take if self.take.count() else self.from_file).setChecked(True)
        self.from_take.setEnabled(self.take.count() > 0)
        self.name = QLineEdit(name or "My voice")
        self.name.setToolTip("The voice's name in Acapella Studio (letters, numbers, spaces, - and _).")
        if remake:
            self.name.setReadOnly(True)
            self.name.setToolTip("Re-making keeps the name: rename it in Manage voices.")
        form.addRow("Voice name", self.name)
        self.words = QLineEdit(words)
        self.words.setPlaceholderText("Optional: the words you sang (otherwise it listens for them)")
        self.words.setToolTip("Typing the words helps it line them up with the notes; empty = it listens.")
        form.addRow("What you sang", self.words)
        if audio:
            self.file.setText(audio)
            self.from_file.setChecked(True)
        root.addLayout(form)
        buttons = self._init_job("Make it again" if remake else "Make my voice")
        self.run.setToolTip("Make the voice now (about a minute).")
        self.cancel_button.setToolTip("Close, or stop while it is being made.")
        buttons.addButton(manage_button(self), QDialogButtonBox.ButtonRole.ResetRole)
        root.addWidget(self.progress)
        root.addWidget(self.status)
        root.addWidget(buttons)
        problem = AV.voice_problem()
        if problem:
            show_problem(self.status, problem, lambda: self.run.setEnabled(AV.voice_problem() is None))
            self.run.setEnabled(False)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a recording of you singing", "", AUDIO_FILTER)
        if path:
            self.file.setText(path)
            self.from_file.setChecked(True)

    def _start(self) -> None:
        if self._running:
            return
        name = self.name.text().strip() or "My voice"
        if not self.remake:
            from ..core import voice_library as VL

            clean = VL.clean_name(name)
            if clean and (VL.root() / clean).exists() and QMessageBox.question(
                    self, "Replace the voice?",
                    f"There is already a voice called \u201c{clean}\u201d. Replace its sound with this "
                    "recording? (Its settings and any trained model are kept. To keep both, choose another "
                    "name.)") != QMessageBox.StandardButton.Yes:
                return
        self._made_from = ""
        if self.from_take.isChecked() and self.take.currentData():
            label = self.take.currentText()
            safe = "".join(c for c in label if c.isalnum() or c in " -_()").strip()[:60] or "take"
            audio = AV.take_audio(self.studio, self.take.currentData(),
                                  Path(tempfile.gettempdir()) / "strata_voice" / f"{safe}.wav")
            self._made_from = f"A take in \u201c{self.studio.project.name}\u201d: {label}"
        else:
            audio = Path(self.file.text().strip())
            if not audio.is_file():
                QMessageBox.warning(self, "No recording", "Choose a take or an audio file of you singing.")
                return
        words = self.words.text().strip()
        self._source = audio if self.keep_source else None
        self._launch(lambda prog, cancel: AV.build_voice(audio, name, words, prog, cancel))

    def _on_done(self, info) -> None:
        self._running = False
        self.voice_name = info.get("name", "")
        self.progress.setValue(100)
        try:
            from ..core import voice_library as VL

            VL.note_made(self.voice_name, getattr(self, "_source", None),
                         made_from=getattr(self, "_made_from", ""))
        except OSError:
            pass  # only the record of where it came from
        QMessageBox.information(
            self, "Voice saved",
            f"Saved \"{self.voice_name}\": {info.get('seconds', '?')} s, {info.get('notes', '?')} notes, "
            f"range {info.get('range', '?')}.\n\nWords heard: {info.get('words_heard', '')}\n\n"
            "Now use AI > Sing tracks in an AI voice. AI > Manage AI voices shows all your voices.")
        self.accept()


# ============================================================================ sing parts
_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _span(notes) -> str:
    """'G3-D5': a part's lowest and highest written note."""
    if not notes:
        return ""
    lo, hi = min(n.pitch for n in notes), max(n.pitch for n in notes)
    name = lambda m: f"{_NAMES[m % 12]}{m // 12 - 1}"  # noqa: E731
    return f"{name(lo)}-{name(hi)}"


class SingPartsDialog(_Job):
    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.placed: list[str] = []
        self.setWindowTitle("Sing tracks in an AI voice")
        self.setMinimumWidth(680)
        root = QVBoxLayout(self)
        from .ai_notes import badge_row

        root.addLayout(badge_row("ai_voice", self))
        intro = QLabel(
            "Each ticked part is sung in your voice and added to its track as an \"AI voice\" take.\n"
            "Octave: parts far from your range are sung nearer it, where the voice sounds most like you, then "
            "moved back to the written pitch (hover the boxes for more). Draft is quickest; Best about 3× "
            "slower."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)
        compact(intro, "Ticked tracks are sung and added as takes.")

        top = QHBoxLayout()
        self.voice = QComboBox()
        self._rows: list = []
        self._fill_voices()
        self.voice.currentIndexChanged.connect(lambda _i: (self._fit_octaves(), self._voice_defaults()))
        self.voice.setToolTip("The AI voice to sing in. A voice set (in Manage voices) to sing this song's "
                              "kind of tracks is chosen first.")
        make = QPushButton("Make a new voice...")
        make.setToolTip("Make a voice from 10-20 seconds of singing.")
        make.clicked.connect(self._make_voice)
        top.addWidget(QLabel("Voice"))
        top.addWidget(self.voice, 1)
        top.addWidget(make)
        top.addWidget(manage_button(self))
        root.addLayout(top)

        parts = [p for p in studio.project.score.parts if p.notes]
        self.table = QTableWidget(len(parts), 4)
        self.table.setHorizontalHeaderLabels(["Sing", "Part", "Words", "Octave"])
        self.table.verticalHeader().setVisible(False)
        for r, part in enumerate(parts):
            tick = QCheckBox()
            tick.setChecked(True)
            tick.setToolTip("Sing this track.")
            has_lyrics = any(n.lyric for n in part.notes)
            words = QComboBox()
            for w in AV.WORD_CHOICES:
                words.addItem("lyrics from the score" if w == "lyrics" else w, w)
            words.setCurrentIndex(0 if has_lyrics else 1)
            words.setToolTip("Sing the score's lyrics, or every note on one sound.")
            octave = QSpinBox()
            octave.setRange(-2, 2)
            octave.setToolTip("Sing this part this many octaves away from the page (-1 an octave down, "
                              "+1 up). Set from your voice's range; 0 sings it as written.")
            self.table.setCellWidget(r, 0, tick)
            item_label = QLabel(f"  {part.name}  ({len(part.notes)} notes, {_span(part.notes)}"
                                + (", has lyrics)" if has_lyrics else ", no lyrics)"))
            self.table.setCellWidget(r, 1, item_label)
            self.table.setCellWidget(r, 2, words)
            self.table.setCellWidget(r, 3, octave)
            self._rows.append((part.id, tick, words, octave, [n.pitch for n in part.notes]))
        self._fit_octaves()
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table)

        qrow = QHBoxLayout()
        self.quality = QComboBox()
        for label in AV.QUALITY:
            self.quality.addItem(label)
        self.quality.setToolTip("Draft is quickest; Best about 3\u00d7 slower and a little cleaner.")
        qrow.addWidget(QLabel("Quality"))
        qrow.addWidget(self.quality)
        qrow.addSpacing(16)
        self.restore = QCheckBox("Move octave-shifted parts back to the written pitch")
        self.restore.setChecked(True)
        self.restore.setToolTip("Keeps the real harmony. Untick to keep each part where your voice sang it.")
        qrow.addWidget(self.restore)
        qrow.addStretch(1)
        root.addLayout(qrow)
        self.claude_words = QCheckBox("Claude checks the pronunciation first")
        self.claude_words.setToolTip(
            "Claude reads each part's lyrics in context and gives the sounds of every syllable, so names, "
            "split words (Ma-ry) and beatbox syllables are sung as meant. Uses your Claude connection "
            "(AI > Claude settings); without it, each word is still looked up whole.")
        on = bool(getattr(studio.prefs, "claude_enabled", False))
        self.claude_words.setEnabled(on)
        self.claude_words.setChecked(on)
        root.addWidget(self.claude_words)

        buttons = self._init_job("Sing")
        self.run.setToolTip("Sing the ticked tracks; each lands on its track as an \u201cAI voice\u201d take.")
        self.cancel_button.setToolTip("Close, or stop the singing.")
        self._voice_defaults()
        root.addWidget(self.progress)
        root.addWidget(self.status)
        root.addWidget(buttons)
        problem = AV.voice_problem()
        if problem:
            show_problem(self.status, problem,
                         lambda: self.run.setEnabled(AV.voice_problem() is None and bool(parts)))
            self.run.setEnabled(False)
        elif not parts:
            self.status.setText("This song has no written parts yet: import a score first "
                                "(File > Import sheet music or Import MIDI score).")
            self.run.setEnabled(False)
        elif not self.voice.count():
            self.status.setText("No AI voice yet: make one first.")

    def _fill_voices(self, select: str = "") -> None:
        from ..core import voice_library as VL

        self.voice.blockSignals(True)
        self.voice.clear()
        voices = AV.list_voices()
        for v in voices:
            extra = f" ({v['seconds']} s, {v['range']})" if v.get("seconds") else ""
            self.voice.addItem(v["name"] + extra, v["name"])
        if not select:
            # a voice set to sing this song's kind of tracks, if there is one
            roles = {getattr(p.role, "value", str(p.role)) for p in self.studio.project.score.parts if p.notes}
            select = next((v["name"] for v in voices
                           if roles & set(VL.settings_for(v["name"]).get("roles") or [])), "")
        if select:
            i = self.voice.findData(select)
            if i >= 0:
                self.voice.setCurrentIndex(i)
        self.voice.blockSignals(False)

    def _voices_changed(self) -> None:
        """After Manage voices: the list may have new, renamed or removed voices."""
        self._fill_voices(self.voice.currentData() or "")
        self._fit_octaves()
        self._voice_defaults()

    def _voice_defaults(self) -> None:
        from ..core import voice_library as VL

        q = VL.settings_for(self.voice.currentData() or "").get("quality") if self.voice.count() else ""
        if q and q in AV.QUALITY:
            self.quality.setCurrentText(q)

    def _fit_octaves(self) -> None:
        """Set each part's octave from the chosen voice's range (0 when the voice's range is unknown), plus
        the voice's own octave adjustment (Manage voices > Edit settings)."""
        from ..core import voice_library as VL

        name = self.voice.currentData() or ""
        info = AV.voice_info(name)
        shift = int(VL.settings_for(name).get("octave_offset", 0) or 0) if name else 0
        for _pid, _tick, _w, octave, pitches in self._rows:
            octave.setValue(max(-2, min(2, AV.fit_octave(pitches, info.get("median_pitch")) + shift)))

    def _make_voice(self) -> None:
        dlg = MakeVoiceDialog(self.studio, self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._fill_voices(dlg.voice_name)
            self.status.setText("")

    def _start(self) -> None:
        if self._running:
            return
        voice = self.voice.currentData()
        if not voice:
            QMessageBox.warning(self, "No voice", "Make a voice first (\"Make a new voice...\").")
            return
        choices = [{"part_id": pid, "words": w.currentData(), "octave": o.value(),
                    "restore": self.restore.isChecked()}
                   for pid, tick, w, o, _p in self._rows if tick.isChecked()]
        if not choices:
            QMessageBox.warning(self, "No parts", "Tick at least one part to sing.")
            return
        if self.studio.session.folder is None:
            QMessageBox.warning(self, "Save first", "Save the song first (File > Save as...): the sung parts "
                                                    "are stored in its folder.")
            return
        try:
            job = AV.make_job(self.studio, voice, choices, AV.QUALITY[self.quality.currentText()])
        except EngineError as exc:
            QMessageBox.warning(self, "Nothing to sing", str(exc))
            return
        studio = self.studio
        if not self.claude_words.isChecked():
            self._launch(lambda prog, cancel: AV.sing(studio, job, prog, cancel))
            return
        names = {c["part_id"]: next(p.name for p in studio.project.score.parts if p.id == c["part_id"])
                 for c in choices}
        asked = [{"part_id": c["part_id"], "name": names[c["part_id"]],
                  "syllables": AV.part_syllables(studio, c["part_id"])}
                 for c in choices if c["words"] == "lyrics"]
        prefs = studio.prefs

        def work(prog, cancel):
            from ..core import claude_tasks as CT

            if asked:
                prog(0.01, "Claude is checking how every word is pronounced...")
                try:
                    sounds = CT.lyric_phonemes(asked, prefs, cancel)
                except CT.ClaudeTaskError as exc:
                    if str(exc) == "Stopped.":
                        raise
                    sounds = {}
                    prog(0.02, f"Claude could not check the words ({exc}); singing with the dictionary")
                # By part id: two parts with the same name each get their own sounds.
                AV.apply_phonemes(job, sounds)
            return AV.sing(studio, job, prog, cancel)

        self._launch(work)

    def _on_done(self, run) -> None:
        self._running = False
        try:
            # Not saved here: that would also save every other unsaved edit, unasked. The sung
            # files are already in the song's folder; the song is saved when the user saves it.
            self.placed = AV.apply_sung(self.studio, run)
        except Exception as exc:  # noqa: BLE001
            self._on_failed(f"sung, but could not be added to the song: {exc}")
            return
        self.progress.setValue(100)
        self.accept()
