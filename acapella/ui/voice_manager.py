"""AI > Manage AI voices: every AI voice the app knows -- what it is, where it came from, which songs
use it -- and renaming, editing, re-making, copying, exporting, removing and restoring them.

The logic lives in acapella/core/voice_library.py.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import ai_voice as AV
from ..core import voice_library as VL
from . import theme
from .widgets import compact, error_reason, report_error

DIM =f"color:{theme.TEXT_DIM};"
EXPORT_FILTER = f"Acapella Studio voice (*{VL.EXPORT_SUFFIX});;Zip file (*.zip)"
#: Import also takes voices exported while the app was called Strata.
IMPORT_FILTER = (f"Acapella Studio voice (*{VL.EXPORT_SUFFIX} "
                 + " ".join(f"*{s}" for s in VL.OLD_EXPORT_SUFFIXES) + ");;Zip file (*.zip)")


class _OnlineRelay(QObject):
    finished = Signal(str)          # the undo bar's text once ElevenLabs has answered


def _button(text: str, tip: str, slot, primary: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setToolTip(tip)
    b.clicked.connect(slot)
    if primary:
        b.setDefault(False)
        b.setStyleSheet(f"QPushButton {{ background:{theme.ACCENT_DIM}; }}")
    return b


def _label(text: str = "", style: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if style:
        lab.setStyleSheet(style)
    return lab


class ManageVoicesDialog(QDialog):
    def __init__(self, studio, parent: QWidget | None = None, select: str = "") -> None:
        super().__init__(parent)
        self.studio = studio
        self.changed = False            # a voice was added, renamed or removed (callers refresh lists)
        self._last_removed: VL.Removed | None = None
        self.setWindowTitle("Manage AI voices")
        self.setMinimumSize(900, 600)
        root = QVBoxLayout(self)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._empty_page())
        self.stack.addWidget(self._main_page())
        root.addWidget(self.stack, 1)

        # Undo bar: shown right after a voice is removed
        self.undo_bar = QFrame()
        self.undo_bar.setStyleSheet(f"QFrame {{ background:{theme.BG_RAISED}; border:1px solid {theme.LINE}; }}")
        ub = QHBoxLayout(self.undo_bar)
        ub.setContentsMargins(10, 4, 10, 4)
        self.undo_text = QLabel("")
        self.undo_text.setWordWrap(True)
        ub.addWidget(self.undo_text, 1)
        ub.addWidget(_button("Undo", "Put the voice you just removed back, exactly as it was.", self._undo_remove))
        self.undo_bar.hide()
        root.addWidget(self.undo_bar)

        bottom = QHBoxLayout()
        bottom.addWidget(_button("Make a new voice...", "Make a voice from 10-20 seconds of singing (quick: no "
                                 "training needed).", self._make_new))
        bottom.addWidget(_button("Train a voice...", "Record a guided session (about 8 minutes) and train a "
                                 "model of a voice: sounds much more like the singer.", lambda: self._train("")))
        bottom.addWidget(_button("Import...", "Add a voice from a file exported with Export (for example "
                                 "from another computer).", self._import))
        self.restore_button = _button("Restore removed voices...", "Removed voices are kept in a backup folder: "
                                      "bring any of them back.", self._restore_dialog)
        bottom.addWidget(self.restore_button)
        bottom.addStretch(1)
        close = _button("Close", "Close this window.", self.accept)
        bottom.addWidget(close)
        root.addLayout(bottom)
        self.refresh(select)

    # ------------------------------------------------------------------ pages
    def _empty_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.addStretch(1)
        title = QLabel("No AI voices yet")
        title.setStyleSheet("font-size:18px; font-weight:600;")
        v.addWidget(title, 0, Qt.AlignmentFlag.AlignHCenter)
        text = _label(
            "An AI voice is a copy of a singing voice -- yours, a friend's, or a voice made on ElevenLabs -- "
            "that Acapella Studio can use to sing the written notes and lyrics of any track. Each sung track arrives as "
            "an “AI voice” take you can solo, mute, compare and record over.\n\n"
            "Two ways to make one:\n"
            "• Quick: 10-20 seconds of clear singing, no music behind it. Ready in about a minute.\n"
            "• Trained: a guided 8-minute session across the whole range, then 10-60 minutes of "
            "training. Sounds much more like the singer.\n\n"
            "Then use AI > Sing tracks in an AI voice.")
        text.setMaximumWidth(620)
        v.addWidget(text, 0, Qt.AlignmentFlag.AlignHCenter)
        compact(text, "Make a voice to sing your tracks.")
        text.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        text.setWordWrap(False)              # eight words: one line (wrapped, it was cut to half its height)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(_button("Make a quick voice...", "Make a voice from 10-20 seconds of singing: a take in "
                              "this song or any audio file.", self._make_new, primary=True))
        row.addWidget(_button("Train a voice...", "Record a guided session and train a model of the voice.",
                              lambda: self._train("")))
        row.addWidget(_button("Import a voice...", "Add a voice exported from Acapella Studio (a .acapvoice file).",
                              self._import))
        row.addStretch(1)
        v.addLayout(row)
        v.addStretch(2)
        return page

    def _main_page(self) -> QWidget:
        page = QWidget()
        h = QHBoxLayout(page)
        h.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        left.addWidget(_label("Your AI voices", "font-weight:600;"))
        self.list = QListWidget()
        self.list.setToolTip("Every AI voice Acapella Studio knows. Pick one to see its details.")
        self.list.setMinimumWidth(240)
        self.list.currentItemChanged.connect(lambda *_: self._show())
        left.addWidget(self.list, 1)
        h.addLayout(left)

        right = QVBoxLayout()
        self.title = QLabel("")
        self.title.setStyleSheet("font-size:17px; font-weight:600;")
        right.addWidget(self.title)
        self.desc = _label("", DIM)
        right.addWidget(self.desc)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.f_engine, self.f_made, self.f_source, self.f_range = _label(), _label(), _label(), _label()
        self.f_roles, self.f_size, self.f_songs, self.f_folder = _label(), _label(), _label(), _label()
        for text, w, tip in (
                ("Engine", self.f_engine, "What sings with this voice."),
                ("Made", self.f_made, "When the voice was made (or last re-made)."),
                ("Made from", self.f_source, "The recordings the voice was copied or trained from."),
                ("Range", self.f_range, "The notes heard in its recordings. Tracks far outside it are "
                                        "sung an octave nearer, then moved back."),
                ("Sings", self.f_roles, "The kinds of track it is meant for: Sing parts picks it for "
                                        "those tracks."),
                ("Size on disk", self.f_size, "Space the voice's folder takes."),
                ("Used in", self.f_songs, "Songs (in the projects folder or opened recently) with takes sung "
                                          "in this voice."),
                ("Folder", self.f_folder, "Where the voice is stored.")):
            lab = QLabel(text)
            lab.setStyleSheet(DIM)
            lab.setToolTip(tip)
            w.setToolTip(tip)
            form.addRow(lab, w)
        details = QWidget()
        details.setLayout(form)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(details)
        right.addWidget(scroll, 1)

        grid = QGridLayout()
        self.b_play = _button("▶ Play sample", "Hear the clip this voice was copied from.", self._play)
        self.b_rename = _button("Rename...", "Give the voice a new name. Songs keep their sung takes.",
                                self._rename)
        self.b_edit = _button("Edit settings...", "Description, where it came from, which tracks it sings, "
                              "and how it sings (octave, quality, trained-model blend).", self._edit)
        self.b_remake = _button("Re-make...", "Make the voice again from its recordings or a new one (for "
                                "example a cleaner take). Its settings are kept.", self._remake)
        self.b_train = _button("Add recordings / retrain...", "Open the training session for this voice: "
                               "record more or redo takes, then train (it continues from what it has learned).",
                               lambda: self._train(self._current_name()))
        self.b_dup = _button("Duplicate", "Make a copy under a new name, e.g. to try different settings.",
                             self._duplicate)
        self.b_export = _button("Export...", "Save the voice as one file, to back it up or use it on another "
                                "computer.", self._export)
        self.b_remove = _button("Remove...", "Take the voice out of Acapella Studio. It goes to a backup folder you can "
                                "restore it from; songs keep their sung takes.", self._remove)
        self.b_remove.setStyleSheet(f"QPushButton {{ color:{theme.RECORD}; }}")
        for i, b in enumerate((self.b_play, self.b_rename, self.b_edit, self.b_remake,
                               self.b_train, self.b_dup, self.b_export, self.b_remove)):
            grid.addWidget(b, i // 4, i % 4)
        right.addLayout(grid)
        h.addLayout(right, 1)
        return page

    # ------------------------------------------------------------------ data
    def refresh(self, select: str = "") -> None:
        keep = select or self._current_name()
        self._voices = {v.name: v for v in VL.voices()}
        recent = list(getattr(getattr(self.studio, "prefs", None), "recent_projects", []) or [])
        if getattr(getattr(self.studio, "session", None), "folder", None):
            recent.append(str(self.studio.session.folder))
        self._usage = VL.songs_using(list(self._voices.values()), VL.song_files(recent))
        self.list.blockSignals(True)
        self.list.clear()
        for v in self._voices.values():
            item = QListWidgetItem(v.name)
            sub = [VL.PROVIDERS.get(v.provider, ""), "trained" if v.trained else "quick",
                   v.info.get("range", "")]
            item.setToolTip(" · ".join(s for s in sub if s))
            item.setData(Qt.ItemDataRole.UserRole, v.name)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.stack.setCurrentIndex(1 if self._voices else 0)
        names = list(self._voices)
        if names:
            self.list.setCurrentRow(names.index(keep) if keep in names else 0)
        self._show()
        removed = VL.removed_voices()
        self.restore_button.setEnabled(bool(removed))
        self.restore_button.setText(f"Restore removed voices ({len(removed)})..." if removed
                                    else "Restore removed voices...")

    def _current_name(self) -> str:
        item = self.list.currentItem() if hasattr(self, "list") else None
        return item.data(Qt.ItemDataRole.UserRole) if item else ""

    def _current(self) -> VL.Voice | None:
        return self._voices.get(self._current_name())

    def _show(self) -> None:
        v = self._current()
        for b in (self.b_play, self.b_rename, self.b_edit, self.b_remake, self.b_train, self.b_dup,
                  self.b_export, self.b_remove):
            b.setEnabled(v is not None)
        if v is None:
            return
        self.title.setText(v.name)
        self.desc.setText(v.settings.get("description") or "No description yet (Edit settings to add one).")
        self.f_engine.setText(v.engine_text())
        made = v.made()
        self.f_made.setText(made.strftime("%d %b %Y, %H:%M") if made else "Unknown")
        self.f_source.setText(v.sources_text())
        self.f_range.setText(v.range_text())
        roles = v.settings.get("roles") or []
        self.f_roles.setText(", ".join(r.replace("_", " ") for r in roles) or "Any track (not set)")
        self.f_size.setText(VL.human_size(v.size()))
        used = self._usage.get(v.name) or []
        self.f_songs.setText("\n".join(f"{song} ({n} take{'s' if n != 1 else ''})" for song, n in used)
                             or "No songs found")
        self.f_folder.setText(str(v.folder))
        self.b_play.setEnabled(v.sample is not None)
        self.b_train.setText("Add recordings / retrain..." if v.session_takes else "Train this voice...")

    # ------------------------------------------------------------------ actions
    def _play(self) -> None:
        v = self._current()
        if v is None or v.sample is None:
            return
        from .voice_training import play_file

        why = play_file(getattr(self.studio, "engine", None), v.sample)
        if why:
            QMessageBox.warning(self, "Can't play", f"Couldn't play the sample.\n\n{why}\n\n"
                                "Check the voice's folder still has its sample, and that audio is set up.")

    def _rename(self) -> None:
        v = self._current()
        if v is None:
            return
        new, ok = QInputDialog.getText(
            self, "Rename voice",
            f"New name for “{v.name}” (letters, numbers, spaces, - and _).\n"
            "Songs keep the takes already sung in it.", QLineEdit.EchoMode.Normal, v.name)
        if not ok or new.strip() == v.name:
            return
        try:
            name = VL.rename(v.name, new.strip())
        except (VL.VoiceError, OSError) as exc:
            report_error(self, "Can't rename", "The voice could not be renamed.", exc,
                         "Try another name, or close anything using the voice's folder.")
            return
        self.changed = True
        self.refresh(name)

    def _edit(self) -> None:
        v = self._current()
        if v is None:
            return
        dlg = EditVoiceDialog(v, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                VL.save_settings(v.name, **dlg.values())
            except (VL.VoiceError, OSError) as exc:
                report_error(self, "Can't save", "The voice's settings could not be saved.", exc, "Try again.")
            self.changed = True
            self.refresh(v.name)

    def _remake(self) -> None:
        v = self._current()
        if v is None:
            return
        from .ai_voice import MakeVoiceDialog

        options = VL.remake_sources(v)
        labels = [o[0] for o in options] + ["A new recording (choose a take or audio file)..."]
        choice, ok = QInputDialog.getItem(
            self, "Re-make voice",
            f"Make “{v.name}” again from:\n(its settings, description and trained model are kept)",
            labels, 0, False)
        if not ok:
            return
        audio, words, keep = "", "", True
        if choice in labels[:-1]:
            _label_, path, words = options[labels.index(choice)]
            import shutil
            import tempfile

            # the voice's own files are rewritten while it is made: work from a copy
            tmp = Path(tempfile.gettempdir()) / f"strata_remake_{path.name}"
            shutil.copy2(path, tmp)
            audio, keep = str(tmp), path.parent.name == "sources"
        dlg = MakeVoiceDialog(self.studio, self, name=v.name, audio=audio, words=words, remake=True,
                              keep_source=keep)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.changed = True
        self.refresh(v.name)

    def _train(self, name: str) -> None:
        from .voice_training import VoiceTrainingWizard

        wiz = VoiceTrainingWizard(self.studio, self)
        if name:
            page = wiz.page(VoiceTrainingWizard.PAGE_NAME)
            page.name.setText(name)
        wiz.exec()
        self.changed = True
        self.refresh(name)

    def _make_new(self) -> None:
        from .ai_voice import MakeVoiceDialog

        dlg = MakeVoiceDialog(self.studio, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.changed = True
            self.refresh(dlg.voice_name)

    def _duplicate(self) -> None:
        v = self._current()
        if v is None:
            return
        try:
            new = VL.duplicate(v.name)
        except (VL.VoiceError, OSError) as exc:
            report_error(self, "Can't duplicate", "The voice could not be copied.", exc,
                         "Check there is space on the disk, then try again.")
            return
        self.changed = True
        self.refresh(new)

    def _export(self) -> None:
        v = self._current()
        if v is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, f"Export “{v.name}”",
                                              str(Path.home() / f"{v.name}{VL.EXPORT_SUFFIX}"), EXPORT_FILTER)
        if not path:
            return
        try:
            VL.export(v.name, Path(path))
        except (VL.VoiceError, OSError) as exc:
            report_error(self, "Can't export", "The voice could not be exported.", exc,
                         "Choose another place to save it, then try again.")
            return
        QMessageBox.information(self, "Exported", f"Saved “{v.name}” to\n{path}\n\n"
                                "Use Import in this window to add it on another computer.")

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import an AI voice", str(Path.home()), IMPORT_FILTER)
        if not path:
            return
        try:
            name = VL.import_voice(Path(path))
        except (VL.VoiceError, OSError) as exc:
            report_error(self, "Can't import", "That file could not be imported as a voice.", exc,
                         "Choose a file exported from Acapella Studio's Manage voices window.")
            return
        self.changed = True
        self.refresh(name)

    # removing --------------------------------------------------------
    def _remove(self) -> None:
        v = self._current()
        if v is None:
            return
        dlg = RemoveVoiceDialog(v, self._usage.get(v.name) or [], self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self.remove_voice(v, dlg.delete_online.isChecked())

    def remove_voice(self, v: VL.Voice, delete_online: bool = False) -> None:
        # Here first, online second: the online delete cannot be undone, so it only happens once the
        # voice really is out of Acapella Studio (a failed local remove used to leave it here but gone online).
        try:
            self._last_removed = VL.remove(v.name)
        except (VL.VoiceError, OSError) as exc:
            report_error(self, "Can't remove", f"“{v.name}” could not be removed.", exc,
                         "Close anything using the voice's folder, then try again.")
            return
        self.changed = True
        removed = f"Removed “{v.name}” (moved to the removed voices folder)."
        self.undo_text.setText(removed + (" Deleting it from your ElevenLabs account..." if delete_online else ""))
        self.undo_bar.show()
        self.refresh()
        if delete_online:
            self._delete_online(v.settings.get("elevenlabs_voice_id", ""), removed)

    def _delete_online(self, voice_id: str, removed: str) -> None:
        """The ElevenLabs delete is a network call: off the GUI thread, the window stays usable."""
        import threading

        if not hasattr(self, "_online_relay"):
            self._online_relay = _OnlineRelay(self)
            self._online_relay.finished.connect(self._online_done)
        relay = self._online_relay

        def work() -> None:
            try:
                VL.delete_from_elevenlabs(voice_id)
                note = " It was also deleted from your ElevenLabs account."
            except Exception as exc:  # noqa: BLE001
                note = f" It was NOT deleted from ElevenLabs: {error_reason(exc)}"
            try:
                relay.finished.emit(removed + note)
            except RuntimeError:                    # the window was closed meanwhile
                pass

        threading.Thread(target=work, name="acapella-elevenlabs-delete", daemon=True).start()

    def _online_done(self, text: str) -> None:
        self.undo_text.setText(text)

    def _undo_remove(self) -> None:
        item = self._last_removed
        self.undo_bar.hide()
        if item is None:
            return
        self._last_removed = None
        try:
            name = VL.restore(item)
        except (VL.VoiceError, OSError) as exc:
            report_error(self, "Can't undo", "The voice could not be put back.", exc,
                         "It is still in the removed voices folder: Restore can bring it back.")
            return
        self.changed = True
        self.refresh(name)

    def _restore_dialog(self) -> None:
        dlg = RestoreDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.restored:
            self.changed = True
            self.undo_bar.hide()
            self.refresh(dlg.restored[-1])


# ============================================================================ remove
class RemoveVoiceDialog(QDialog):
    def __init__(self, v: VL.Voice, used: list[tuple[str, int]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Remove “{v.name}”?")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        songs = ""
        if used:
            listed = "\n".join(f"  • {s} ({n} take{'s' if n != 1 else ''})" for s, n in used[:8])
            more = f"\n  • and {len(used) - 8} more" if len(used) > 8 else ""
            songs = (f"\n\nThese songs have takes sung in it:\n{listed}{more}\n"
                     "Those takes stay, as ordinary audio: they still play, and you can edit, mute or "
                     "delete them. Only singing new takes in this voice stops working.")
        else:
            songs = "\n\nNo songs were found with takes sung in it."
        lay.addWidget(_label(
            f"“{v.name}” will disappear from Acapella Studio's voice lists. It is not deleted: it moves to the "
            f"removed voices folder ({VL.trash_root()}), and you can bring it back with Undo or "
            f"“Restore removed voices”." + songs))
        self.delete_online = QCheckBox("Also delete this voice from my ElevenLabs account (can't be undone there)")
        voice_id = v.settings.get("elevenlabs_voice_id", "")
        self.delete_online.setChecked(False)
        if v.provider == "elevenlabs":
            if not voice_id:
                self.delete_online.setEnabled(False)
                self.delete_online.setToolTip(
                    "Acapella Studio doesn't know which ElevenLabs voice this one came from (add its voice ID in "
                    "Edit settings to allow this). Removing here never touches your ElevenLabs account.")
            elif not VL.elevenlabs_key():
                self.delete_online.setEnabled(False)
                self.delete_online.setToolTip("Needs an ElevenLabs API key (ELEVENLABS_API_KEY).")
            else:
                self.delete_online.setToolTip(
                    f"Deletes ElevenLabs voice {voice_id} from your account as well. That part can't be "
                    "undone; the copy in Acapella Studio can still be restored.")
            lay.addWidget(self.delete_online)
            if not self.delete_online.isEnabled():
                lay.addWidget(_label(self.delete_online.toolTip(), DIM))
        else:
            self.delete_online.hide()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        ok = buttons.addButton("Remove voice", QDialogButtonBox.ButtonRole.AcceptRole)
        ok.setToolTip("Move the voice to the removed voices folder.")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip("Keep the voice.")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)


# ============================================================================ restore
class RestoreDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.restored: list[str] = []
        self.setWindowTitle("Restore removed voices")
        self.setMinimumSize(520, 360)
        lay = QVBoxLayout(self)
        lay.addWidget(_label(f"Removed voices are kept in {VL.trash_root()}. Pick one to bring it back "
                             "(if its name is taken now, it comes back as “<name> restored”).", DIM))
        self.list = QListWidget()
        self.list.setToolTip("Voices you removed, most recent first.")
        self._items = VL.removed_voices()
        for r in self._items:
            self.list.addItem(f"{r.name}  —  removed {r.removed:%d %b %Y, %H:%M}  "
                              f"({VL.human_size(VL.folder_size(r.folder))})")
        if self._items:
            self.list.setCurrentRow(0)
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.addWidget(_button("Restore", "Put the chosen voice back in Acapella Studio.", self._restore))
        row.addWidget(_button("Show folder", "Open the removed voices folder (to delete them for good, "
                              "delete them there).", self._open_folder))
        row.addStretch(1)
        row.addWidget(_button("Close", "Close this window.", self.accept))
        lay.addLayout(row)

    def _restore(self) -> None:
        i = self.list.currentRow()
        if i < 0 or i >= len(self._items):
            return
        try:
            name = VL.restore(self._items[i])
        except (VL.VoiceError, OSError) as exc:
            report_error(self, "Can't restore", "The voice could not be put back.", exc,
                         "Close anything using the voices folder, then try again.")
            return
        self.restored.append(name)
        self._items.pop(i)
        self.list.takeItem(i)

    def _open_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        VL.trash_root().mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(VL.trash_root())))


# ============================================================================ edit settings
class EditVoiceDialog(QDialog):
    def __init__(self, v: VL.Voice, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        s = v.settings
        self.setWindowTitle(f"Settings for “{v.name}”")
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        form = QFormLayout()

        self.description = QPlainTextEdit(s.get("description", ""))
        self.description.setPlaceholderText("e.g. Ben's chest voice, warm; best on bass and baritone")
        self.description.setFixedHeight(64)
        self.description.setToolTip("Your own note about the voice, shown in Manage voices.")
        form.addRow("Description", self.description)

        self.provider = QComboBox()
        self.provider.addItem("Not recorded", "")
        for k, label in VL.PROVIDERS.items():
            self.provider.addItem(label, k)
        self.provider.setCurrentIndex(max(0, self.provider.findData(v.provider)))
        self.provider.setToolTip("Who sang (or generated) the recording this voice was copied from.")
        form.addRow("Made from", self.provider)
        self.made_from = QLineEdit(s.get("made_from", ""))
        self.made_from.setPlaceholderText("e.g. ElevenLabs “Rachel” singing God Rest Ye, eleven_v3")
        self.made_from.setToolTip("Any detail about the source recording.")
        form.addRow("", self.made_from)
        self.el_id = QLineEdit(s.get("elevenlabs_voice_id", ""))
        self.el_id.setPlaceholderText("ElevenLabs voice ID (optional)")
        self.el_id.setToolTip("Only needed to let Remove also delete the voice from your ElevenLabs account.")
        self._el_label = QLabel("ElevenLabs ID")
        form.addRow(self._el_label, self.el_id)
        self.provider.currentIndexChanged.connect(self._provider_changed)
        self._provider_changed()

        roles = QWidget()
        rl = QGridLayout(roles)
        rl.setContentsMargins(0, 0, 0, 0)
        self.roles: dict[str, QCheckBox] = {}
        for i, r in enumerate(VL.ROLES):
            cb = QCheckBox(r.replace("_", " "))
            cb.setChecked(r in (s.get("roles") or []))
            cb.setToolTip(f"Sing parts chooses this voice first for {r.replace('_', ' ')} tracks.")
            self.roles[r] = cb
            rl.addWidget(cb, i // 4, i % 4)
        form.addRow("Sings these tracks", roles)

        self.octave = QSpinBox()
        self.octave.setRange(-2, 2)
        self.octave.setValue(int(s.get("octave_offset", 0)))
        self.octave.setToolTip("Added to the octave Sing parts picks from the voice's range: -1 sings every "
                               "track an octave lower than it otherwise would, +1 higher. 0 = automatic.")
        form.addRow("Octave adjustment", self.octave)
        self.quality = QComboBox()
        self.quality.addItem("Same as the Sing dialog", "")
        for q in AV.QUALITY:
            self.quality.addItem(q, q)
        self.quality.setCurrentIndex(max(0, self.quality.findData(s.get("quality", ""))))
        self.quality.setToolTip("The quality Sing parts starts at with this voice.")
        form.addRow("Default quality", self.quality)

        trained = bool(v.trained)
        self.use_trained = QCheckBox("Re-voice the singing with the trained model")
        self.use_trained.setChecked(bool(s.get("use_trained", True)))
        self.use_trained.setEnabled(trained)
        self.use_trained.setToolTip("On: sounds more like the singer. Off: the quick voice only (clearer words "
                                    "sometimes)." if trained else "This voice has no trained model yet.")
        form.addRow("Trained model", self.use_trained)
        self.index_rate = QDoubleSpinBox()
        self.index_rate.setRange(0.0, 1.0)
        self.index_rate.setSingleStep(0.05)
        self.index_rate.setValue(float(s.get("index_rate", 0.5)))
        self.index_rate.setEnabled(trained)
        self.index_rate.setToolTip("How much the trained model leans on the singer's recorded sound: higher "
                                   "sounds more like them, lower is smoother. 0.5 is the usual.")
        form.addRow("Likeness", self.index_rate)
        self.protect = QDoubleSpinBox()
        self.protect.setRange(0.0, 0.5)
        self.protect.setSingleStep(0.05)
        self.protect.setValue(float(s.get("protect", 0.33)))
        self.protect.setEnabled(trained)
        self.protect.setToolTip("Keeps consonants and breaths clear: lower protects them more (clearer words, "
                                "a little less like the singer). 0.33 is the usual.")
        form.addRow("Consonant clarity", self.protect)
        lay.addLayout(form)
        lay.addWidget(_label("ElevenLabs settings such as stability and style shape the clip when it is "
                             "generated on ElevenLabs; once it is an Acapella Studio voice they no longer apply. To "
                             "change them, generate a new clip there and use Re-make.", DIM))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setToolTip("Save these settings.")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip("Close without changing anything.")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _provider_changed(self) -> None:
        el = self.provider.currentData() == "elevenlabs"
        self.el_id.setVisible(el)
        self._el_label.setVisible(el)

    def values(self) -> dict:
        return {
            "description": self.description.toPlainText().strip(),
            "provider": self.provider.currentData() or "",
            "made_from": self.made_from.text().strip(),
            "elevenlabs_voice_id": self.el_id.text().strip(),
            "roles": [r for r, cb in self.roles.items() if cb.isChecked()],
            "octave_offset": self.octave.value(),
            "quality": self.quality.currentData() or "",
            "use_trained": self.use_trained.isChecked(),
            "index_rate": round(self.index_rate.value(), 2),
            "protect": round(self.protect.value(), 2),
        }
