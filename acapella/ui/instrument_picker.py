"""Choose what an instrument track plays through: the built-in synth or a VST3.

"Scan for plug-ins" looks in the standard VST3 folders and the places DAWs and
plug-in makers commonly install to (acapella/fx/plugins.py, EXTRA_SEARCH_PATHS),
plus any folder the user added; "Add plug-in..." links a .vst3 file or a folder by
hand. Both are remembered in the preferences. Only VST3 can be hosted: VST2 .dll
plug-ins found on the way are counted and the user is told why they are missing.
"""
from __future__ import annotations

import base64
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QRadioButton, QVBoxLayout, QWidget,
)

from ..dsp import synth
from ..fx import plugins as vst
from . import theme
from .widgets import compact, report_error

ROLE_PATH = Qt.ItemDataRole.UserRole


class _ScanRelay(QObject):
    progress = Signal(str)
    finished = Signal(object)          # (instruments, effect count, names that would not load)


class InstrumentPicker(QDialog):
    """Pick (and save) an instrument for ``track_id``, or for a new part when None."""

    def __init__(self, studio, track_id: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.track_id = track_id
        self.setWindowTitle("Instrument")
        self.setMinimumSize(560, 520)
        self.chosen_state = ""
        #: The plug-in ``chosen_state`` belongs to. A plug-in's saved settings only mean something to
        #: that plug-in: choosing another one in the list starts it from its own default sound.
        self._state_path = ""
        track = studio.project.track_by_id(track_id) if track_id else None
        current = track.instrument if track is not None else None

        root = QVBoxLayout(self)
        intro = self._note("An instrument track plays the notes you write in the Notes tab "
                           "(or play in from a MIDI keyboard) through the sound chosen here.")
        root.addWidget(intro)
        compact(intro, "The sound this track plays its notes with.")

        self.kind = QButtonGroup(self)
        self.builtin = QRadioButton("Built-in synth")
        self.builtin.setToolTip("Play this track with Acapella Studio's own synth: nothing to install, pick a preset below")
        self.vst = QRadioButton("A plug-in instrument")
        self.vst.setToolTip('Play this track with an instrument plug-in (VST3) installed on this computer')
        self.kind.addButton(self.builtin)
        self.kind.addButton(self.vst)
        root.addWidget(self.builtin)
        row = QHBoxLayout()
        row.addSpacing(24)
        row.addWidget(QLabel("Sound"))
        self.preset = QComboBox()
        self.preset.setToolTip("The built-in synth's sound for this track")
        for name in synth.PRESETS:
            self.preset.addItem(name.capitalize(), name)
        row.addWidget(self.preset, 1)
        root.addLayout(row)
        # Picking a sound picks the synth it belongs to.
        self.preset.activated.connect(lambda _i: self.builtin.setChecked(True))

        # The built-in sampler: a sound file played chromatically, as a one-shot or sliced to pads.
        self.sampler = QRadioButton("Built-in sampler")
        self.sampler.setToolTip("Play a sound file (a vocal chop, a beatbox kit): chromatically, as a one-shot "
                                "or sliced to pads. Or right-click any clip: Send to sampler")
        self.kind.addButton(self.sampler)
        root.addWidget(self.sampler)
        srow = QHBoxLayout()
        srow.addSpacing(24)
        self.sampler_file = QLabel("No sound chosen")
        self.sampler_file.setProperty("role", "dim")
        srow.addWidget(self.sampler_file, 1)
        self.sampler_mode = QComboBox()
        self.sampler_mode.setToolTip("How it plays: chromatically from C3, one sound on any key, or a pad per slice")
        for label, mode in (("Classic", "classic"), ("One-shot", "oneshot"), ("Slices on onsets", "slice")):
            self.sampler_mode.addItem(label, mode)
        srow.addWidget(self.sampler_mode)
        self.sampler_mode.activated.connect(lambda _i: self.sampler.setChecked(True))
        choose = QPushButton("Choose sound...")
        choose.setToolTip("Pick a WAV, FLAC or AIFF file; it is copied into the song")
        choose.clicked.connect(self._choose_sample)
        srow.addWidget(choose)
        root.addLayout(srow)
        self.sampler_path = ""

        root.addWidget(self.vst)
        self.vst.toggled.connect(self._pick_recommended)
        self.list = QListWidget()
        self.list.setToolTip("VST3 instruments found on this computer. Double-click to choose.")
        self.list.itemDoubleClicked.connect(lambda *_: self._accept())
        self.list.currentItemChanged.connect(self._list_choice)
        # Four rows at least: at its squeezed height the fourth was cut through the middle.
        self.list.setMinimumHeight(4 * self.list.fontMetrics().height() + 24)
        root.addWidget(self.list, 1)

        buttons = QHBoxLayout()
        self.scan_button = QPushButton("Scan for plug-ins")
        self.scan_button.setToolTip(
            "Look for VST3 instruments in the usual places: Common Files\\VST3, the "
            "VSTPlugins folders DAWs and plug-in makers use, and any folder you added")
        self.scan_button.clicked.connect(self._scan)
        buttons.addWidget(self.scan_button)
        add = QPushButton("Add plug-in...")
        add.setToolTip("Link a .vst3 file that is somewhere else on this computer")
        add.clicked.connect(self._add_file)
        buttons.addWidget(add)
        folder = QPushButton("Add folder...")
        folder.setToolTip("Add a folder to look in whenever plug-ins are scanned")
        folder.clicked.connect(self._add_folder)
        buttons.addWidget(folder)
        from .controls import plugin_open_button

        self.edit = plugin_open_button("Open plugin window")
        self.edit.setToolTip("Open the instrument's own window to pick a patch or change its sound; "
                             "Acapella Studio keeps the settings with the song")
        self.edit.clicked.connect(self._edit_sound)
        buttons.addWidget(self.edit)
        buttons.addStretch(1)
        root.addLayout(buttons)
        self.status = self._note("")
        root.addWidget(self.status)

        # Free instruments to add: a catalog, with what is already installed ticked.
        free_head = QLabel("Free instruments you can add")
        free_head.setProperty("role", "section")
        root.addWidget(free_head)
        free_note = self._note("Popular free VST3 instruments. Free plug-ins... installs the open-source "
                               "ones with one click; Get it opens the maker's own page for the rest. "
                               "Once installed they appear in the list above.")
        root.addWidget(free_note)
        compact(free_note, "One click, or Get it from the maker.")
        self.free = QListWidget()
        self.free.setMaximumHeight(150)
        # One line per instrument, cut off with "..." (the full description is its tooltip): the rows ran
        # off the right edge under a horizontal scrollbar.
        self.free.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.free.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.free.setToolTip("Free instruments; select one and press Get it")
        self.free.currentItemChanged.connect(lambda *_: self._update_get())
        self.free.itemDoubleClicked.connect(lambda *_: self._get_free())
        root.addWidget(self.free)
        get_row = QHBoxLayout()
        self.get_button = QPushButton("Get it (opens the download page)")
        self.get_button.setToolTip("Open the instrument's download page in your web browser")
        self.get_button.clicked.connect(self._get_free)
        get_row.addWidget(self.get_button)
        self.library_button = QPushButton("Free plug-ins...")
        self.library_button.setToolTip("Install free instruments and effects with one click, sorted by type")
        self.library_button.clicked.connect(self._open_library)
        get_row.addWidget(self.library_button)
        get_row.addStretch(1)
        root.addLayout(get_row)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Ok).setToolTip('Apply these choices and close')
        box.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without changing anything')
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        root.addWidget(box)

        self._fill(vst.scan(self._prefs().vst_folders, deep=False, files=self._prefs().vst_files))
        if current is not None and current.kind == "vst3":
            self.vst.setChecked(True)
            self.chosen_state = current.plugin_state
            self._state_path = current.plugin_path
            for i in range(self.list.count()):
                if self.list.item(i).data(ROLE_PATH) == current.plugin_path:
                    self.list.setCurrentRow(i)
        elif current is not None and current.kind == "sampler":
            self.sampler.setChecked(True)
            self.sampler_file.setText(current.sampler.name or current.sampler.file or "No sound chosen")
            self.sampler_mode.setCurrentIndex(max(0, self.sampler_mode.findData(current.sampler.mode)))
        else:
            self.builtin.setChecked(True)
            if current is not None:
                self.preset.setCurrentIndex(max(0, self.preset.findData(current.preset)))

    # -- helpers -----------------------------------------------------------------
    def _prefs(self):
        return self.studio.prefs

    @staticmethod
    def _note(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {theme.TEXT_DIM};")
        return label

    def _fill_free(self) -> None:
        from ..fx import free_instruments as free

        names = [self.list.item(i).text() for i in range(self.list.count())]
        names += [Path(p).stem for p in self._prefs().vst_instruments]
        self.free.clear()
        for entry in free.CATALOG:
            have = free.installed(entry, names)
            note = "  ✓ installed" if have else ("  (free account)" if entry.account else "")
            # What decides the choice first (installed? the name), the long description last.
            item = QListWidgetItem(("✓ " if have else "") + f"{entry.name}{note if not have else ''} — {entry.what}")
            item.setData(ROLE_PATH, entry.url)
            item.setToolTip(f"{entry.name} by {entry.maker}: {entry.what}{note}" + chr(10) + entry.url)
            if have:
                item.setForeground(theme.c(theme.TEXT_DIM))
            self.free.addItem(item)
        self._update_get()

    def _update_get(self) -> None:
        item = self.free.currentItem()
        self.get_button.setEnabled(item is not None)

    def _get_free(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        item = self.free.currentItem()
        if item is not None:
            QDesktopServices.openUrl(QUrl(str(item.data(ROLE_PATH))))

    def _open_library(self) -> None:
        from .free_plugins import FreePluginsDialog

        dialog = FreePluginsDialog(self.studio, self)
        dialog.exec()
        dialog.deleteLater()                    # parented to this picker: it stayed alive until it closed
        prefs = self._prefs()
        found = vst.scan(prefs.vst_folders, deep=False, files=prefs.vst_files)
        self._fill(found)

    #: Instruments that play a sound straight away (their default patch), best first.
    RECOMMENDED = ("surge xt", "ob-xf", "dexed", "odin2", "odin 2")

    def _recommend(self, found: list) -> str:
        names = {p.name.lower(): p.path for p in found}
        for want in self.RECOMMENDED:
            if want in names:
                return names[want]
        return ""

    def _fill(self, found: list) -> None:
        from ..fx import plugin_library as lib

        self.recommended = self._recommend(found)

        known = set(self._prefs().vst_instruments)
        self.list.clear()
        # Sorted by type (Synths, Samplers, ...), each under a heading.
        for category, plugins in lib.sort_by_type(found, known):
            # An effect makes no sound from notes (picking one gave silence): leave out the ones
            # known or named as effects. "Other" stays: an unscanned instrument can land there.
            plugins = [p for p in plugins if p.path in known or (
                lib.group_of(category) == "Instruments" or category == lib.OTHER) and not lib.named_effect(p.name)]
            if not plugins:
                continue
            head = QListWidgetItem(category)
            head.setFlags(Qt.ItemFlag.NoItemFlags)
            font = head.font()
            font.setBold(True)
            head.setFont(font)
            head.setForeground(theme.c(theme.TEXT_DIM))
            self.list.addItem(head)
            for p in plugins:
                # Plain marks; the file path and format are in the tooltip.
                mark = "   ✓ Ready" if p.path in known else ""
                why = ("Ready: Acapella Studio has heard it play." if p.path in known else
                       "Not tried yet: Acapella Studio checks it makes a sound when you press OK.")
                if p.path == self.recommended:
                    mark = "   ★ Recommended"
                    why = "Recommended: it plays a sound the moment it is chosen, no patch to load."
                item = QListWidgetItem(p.name + mark)
                item.setData(ROLE_PATH, p.path)
                item.setToolTip(f"{why}\n{p.path}")
                self.list.addItem(item)
        if not found:
            self.status.setText("No VST3 plug-ins found yet. Press Scan for plug-ins, or Add plug-in... "
                                "or get a free one below.")
        if hasattr(self, "free"):
            self._fill_free()

    def _scan(self) -> None:
        """Look for plug-ins and load each once to tell instruments from effects -- on a worker
        thread (as the Free plug-ins screen installs): on the GUI thread the window froze for the
        whole scan, and one plug-in that hung hung Acapella Studio."""
        import threading

        if getattr(self, "_scanning", False):
            return
        prefs = self._prefs()
        self._scanning = True
        self.scan_button.setEnabled(False)
        self.status.setText("Scanning...")
        if not hasattr(self, "_relay"):
            self._relay = _ScanRelay(self)
            self._relay.progress.connect(self._scan_progress)
            self._relay.finished.connect(self._scan_finished)
        relay = self._relay
        folders, files = list(prefs.vst_folders), list(prefs.vst_files)

        def work() -> None:
            instruments, effects, broken, vst2 = [], 0, [], []
            try:
                found = vst.scan(folders, deep=True, files=files)
                vst2 = vst.scan_vst2(folders)
                for i, p in enumerate(found, 1):
                    relay.progress.emit(f"Checking {p.name} ({i} of {len(found)})...")
                    kind = vst.is_instrument(p.path)
                    if kind is None:
                        broken.append(p.name)
                    elif kind:
                        instruments.append(p)
                    else:
                        effects += 1
            except RuntimeError:                # the picker was closed meanwhile
                return
            except Exception:  # noqa: BLE001 - report what was found so far
                import logging

                logging.getLogger(__name__).warning("Plug-in scan failed", exc_info=True)
            try:
                relay.finished.emit((instruments, effects, broken, vst2))
            except RuntimeError:
                pass

        threading.Thread(target=work, name="acapella-plugin-scan", daemon=True).start()

    def _scan_progress(self, text: str) -> None:
        self.status.setText(text)

    def _scan_finished(self, outcome) -> None:
        self._scanning = False
        self.scan_button.setEnabled(True)
        instruments, effects, broken = outcome[:3]
        prefs = self._prefs()
        prefs.vst_instruments = sorted({p.path for p in instruments} | set(prefs.vst_instruments))
        prefs.save()
        self._fill(instruments)
        vst2 = outcome[3] if len(outcome) > 3 else []
        parts = [f"{len(instruments)} instrument(s) found ({effects} effect plug-in(s) are in the Effects tab)."]
        if broken:
            parts.append(f"{len(broken)} would not load (often 32-bit): {', '.join(broken[:3])}"
                         + ("..." if len(broken) > 3 else "") + ".")
        if vst2:
            parts.append(f"{len(vst2)} VST2 plug-in file(s) were also seen; Acapella Studio can only use VST3 "
                         "versions, so install the VST3 version if the maker offers one.")
        self.status.setText(" ".join(parts))

    def _add_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Link a VST3 instrument", "", "VST3 plug-ins (*.vst3)")
        if not path:
            return
        try:
            info = vst.link(path)
        except ValueError as exc:
            report_error(self, "Instrument", "That plug-in could not be linked.", exc,
                         "Choose a .vst3 file or folder, or install the VST3 version of the plug-in.")
            return
        prefs = self._prefs()
        if info.path not in prefs.vst_files:
            prefs.vst_files.append(info.path)
            prefs.save()
        kind = vst.is_instrument(info.path)
        if kind is False:
            self.status.setText(f"{info.name} is an effect, not an instrument: use it in the Effects tab.")
            return
        if kind is None:
            self.status.setText(f"{info.name} would not load (it may be 32-bit or damaged).")
            return
        prefs.vst_instruments = sorted(set(prefs.vst_instruments) | {info.path})
        prefs.save()
        item = QListWidgetItem(info.name)
        item.setData(ROLE_PATH, info.path)
        self.list.addItem(item)
        self.list.setCurrentItem(item)
        self.status.setText(f"Linked {info.name}.")

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "A folder with VST3 plug-ins")
        if not folder:
            return
        prefs = self._prefs()
        if folder not in prefs.vst_folders:
            prefs.vst_folders.append(folder)
            prefs.save()
        self._scan()

    def _pick_recommended(self, on: bool) -> None:
        if not on or self._selected_path() or not getattr(self, "recommended", ""):
            return
        for i in range(self.list.count()):
            if self.list.item(i).data(ROLE_PATH) == self.recommended:
                self.list.setCurrentRow(i)
                return

    def _list_choice(self, item, _previous=None) -> None:
        """A plug-in picked in the list chooses "A plug-in instrument" -- but not the list being
        emptied to refill it (after a scan), which flipped a chosen built-in synth over to an
        empty plug-in choice."""
        if item is None:
            return
        self.vst.setChecked(True)
        path = item.data(ROLE_PATH) or ""
        if path and path != self._state_path:
            # Another plug-in's settings were handed to this one, on Edit sound and on OK.
            self.chosen_state, self._state_path = "", path

    def _selected_path(self) -> str:
        item = self.list.currentItem()
        return item.data(ROLE_PATH) if item is not None else ""

    def _edit_sound(self) -> None:
        path = self._selected_path()
        if not path:
            self.status.setText("Choose an instrument in the list first.")
            return
        plugin, error = vst.load_vst3(path)
        if plugin is None:
            QMessageBox.warning(self, "Instrument", error)
            return
        if self.chosen_state and self._state_path == path:
            try:
                vst.set_raw_state(plugin, vst.state_bytes(self.chosen_state))
            except Exception:  # noqa: BLE001 - start from its default sound
                pass
        try:
            plugin.show_editor()            # the plug-in's own window; returns when it closes
        except Exception as exc:  # noqa: BLE001
            report_error(self, "Instrument", "The instrument's window could not be opened.", exc,
                         "Try again, or pick a sound for it after adding the track.")
            return
        try:
            self.chosen_state = base64.b64encode(bytes(plugin.raw_state)).decode()
            self._state_path = path
            self.status.setText("Sound saved with the song.")
        except Exception:  # noqa: BLE001
            self.status.setText("This instrument doesn't let its settings be saved.")

    def _choose_sample(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, "Choose a sound", "", "Audio (*.wav *.flac *.aif *.aiff)")
        if path:
            self.sampler_path = path
            self.sampler_file.setText(Path(path).name)
            self.sampler.setChecked(True)

    def _accept(self) -> None:
        if self.sampler.isChecked():
            if not self.sampler_path:
                if self.track_id and self.studio.is_sampler(self.track_id):
                    self.studio.set_sampler(self.track_id, mode=self.sampler_mode.currentData())
                    self.accept()
                    return
                self.status.setText("Choose a sound for the sampler first.")
                return
            # Checked before a new part is made: each failed OK used to leave an empty instrument track.
            if self.studio.session.folder is None:
                self.status.setText("Save the song first: the sampler's sound is copied into the song's folder.")
                return
            if not Path(self.sampler_path).is_file():
                self.status.setText("That sound file can't be found. Choose it again.")
                return
            track_id = self.track_id
            made = not track_id
            if made:
                track_id = self.studio.add_instrument_track(Path(self.sampler_path).stem[:30] or "Sampler").id
            if not self.studio.load_sampler_file(track_id, self.sampler_path, self.sampler_mode.currentData()):
                if made:
                    self.studio.delete_track(track_id)
                self.status.setText("That sound could not be loaded. Try a WAV, FLAC or AIFF file.")
                return
            self.track_id = track_id
            self.accept()
            return
        if self.vst.isChecked():
            path = self._selected_path()
            if not path:
                self.status.setText("Choose an instrument in the list, or pick the built-in synth.")
                return
            # Prove it plays before the track depends on it, and say why if it doesn't.
            self.status.setText("Checking it plays...")
            self.repaint()
            result, why = self.studio.instrument_sound_check(
                path, self.chosen_state if self._state_path == path else "")
            self.test_result = (result, why)
            if result == "failed":
                QMessageBox.warning(self, "This instrument can't be used", why)
                self.status.setText(why)
                return
            if result == "silent":
                answer = QMessageBox.question(
                    self, "No sound yet", why + "\n\nOpen its window now to choose a sound?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                if answer == QMessageBox.StandardButton.Yes:
                    self._edit_sound()
            item = self.list.currentItem()
            name = item.text().split("   ")[0] if item is not None else ""
            state = self.chosen_state if self._state_path == path else ""
            choice = dict(kind="vst3", plugin_path=path, plugin_name=name, plugin_state=state)
        else:
            choice = dict(kind="synth", preset=self.preset.currentData(), plugin_path="", plugin_state="")
        if self.track_id:
            self.studio.set_instrument(self.track_id, **choice)
        else:
            track = self.studio.add_instrument_track(
                choice.get("plugin_name") or "Instrument", preset=choice.get("preset", "soft"),
                plugin_path=choice.get("plugin_path", ""), plugin_name=choice.get("plugin_name", ""))
            if choice.get("plugin_state"):
                self.studio.set_instrument(track.id, plugin_state=choice["plugin_state"])
            self.track_id = track.id
        self.accept()
