"""The import screen: the tracks a score becomes, each shown with its notes across the song.

Opened for every MIDI import, including a PDF or MusicXML read by the sheet-music importer. We sing, so a
track is one singer, one note at a time. The rows start as the sensible grouping
(:func:`acapella.midi.grouping.propose`): a chord track split into its voices, pieces of one voice that
rarely sound together already in one track. The user can tick rows and merge them, split one again, rename
it and hear it (click its strip), and sees on every row whether it is one line -- and, if not, where. Most of
the time the only thing left to do is press Import.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.model import ROLE_COLORS, PartRole
from ..midi import grouping
from ..midi.importer import MidiImport, load_midi
from ..midi.parts import TrackPlan
from . import theme
from .widgets import compact

USE, NAME, NOTES, RANGE, COUNT, LINE = range(6)
#: How much of a track a click on its strip plays.
PLAY_SECONDS = 8.0


def _pitch(midi: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[midi % 12]}{midi // 12 - 1}"


class NoteStrip(QWidget):
    """A track's notes across the whole song, as a small piano roll. Bars where two notes sound at once
    are shaded red. Clicking it plays the track from there."""

    clicked = Signal(float)              # the beat clicked

    def __init__(self, notes, span: tuple[int, int], end_beat: float, color: str,
                 marks: list[tuple[float, float]] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.notes = list(notes)
        self.lo, self.hi = span
        self.end = max(end_beat, 1.0)
        self.color = QColor(color)
        self.marks = list(marks or [])   # (start beat, end beat) to shade
        self.setMinimumSize(260, 34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("This track's notes across the whole song. Click to hear it from there; "
                        "Space plays or stops it.")
        #: Where this track is playing (beats), or -1.
        self.playhead = -1.0

    def set_playhead(self, beat: float) -> None:
        if abs(beat - self.playhead) > 1e-3:
            self.playhead = beat
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(theme.BG_DEEP))
        sx = (w - 4) / self.end
        for a, b in self.marks:
            p.fillRect(QRectF(2 + a * sx, 0, max(2.0, (b - a) * sx), h), QColor(255, 77, 94, 90))
        rows = max(1, self.hi - self.lo)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.color)
        for n in self.notes:
            y = 3 + (h - 8) * (1.0 - (n.pitch - self.lo) / rows)
            p.drawRect(QRectF(2 + n.start_beat * sx, y, max(1.5, (n.end_beat - n.start_beat) * sx - 0.5), 2.5))
        p.setPen(QPen(QColor(theme.LINE)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(0, 0, w - 1, h - 1)
        if self.playhead >= 0:
            x = 2 + self.playhead * sx
            p.setPen(QPen(QColor(theme.PLAYHEAD), 2))
            p.drawLine(int(x), 0, int(x), h)
        p.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt
        x = event.position().x()
        self.clicked.emit(max(0.0, (x - 2) / max(1.0, self.width() - 4) * self.end))


class MidiImportDialog(QDialog):
    """Choose the tracks an import makes: merge pieces of one voice, split chords, rename, listen."""

    def __init__(self, path: str | Path, parent: QWidget | None = None, title: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Import score")
        self.resize(980, 520)
        self.imported: MidiImport = load_midi(path)
        self.plans: list[TrackPlan] = grouping.propose(self.imported)
        #: Asked when a merge would put two notes at once in one track: returns "top" (keep the top note),
        #: "separate" (keep the tracks apart) or None (cancel). Replaceable, so tests need no message box.
        self.ask_overlap = self._ask_overlap
        self._end = max(self.imported.end_beat(), 1.0)
        every = [n.pitch for t in self.imported.musical_tracks() for n in t.notes]
        self._span = (min(every, default=48) - 1, max(every, default=72) + 1)

        root = QVBoxLayout(self)
        # The piece's name, not the file's: a library piece or a converted score arrived as
        # "parts.mid", which meant nothing to anyone who had not written the converter.
        heading = QLabel(
            f"<b>{title or Path(path).stem}</b> · {len(self.imported.musical_tracks())} voices · "
            f"{self.imported.tempo_map.bpm_at(0):.0f} BPM")
        heading.setToolTip(str(path))
        root.addWidget(heading)
        hint = QLabel(
            "Each row becomes a track, and a track is one singer, singing one note at a time. A track of "
            "chords is split into its voices; pieces of one voice that rarely sound together are already "
            "in one track. Select rows (Ctrl+click) to merge them into one track or split one again. Click "
            "a row's notes to hear it.")
        hint.setProperty("role", "dim")
        hint.setWordWrap(True)
        root.addWidget(hint)
        compact(hint, "Each row is one singer. Ctrl+click to merge.")
        from ..midi import band

        if band.is_band(self.imported):
            # A band arrangement: say what was picked, so an unticked row reads as a choice, not a loss.
            moved = band.key_shift(self.plans)
            band_note = QLabel(
                "This is a band arrangement, so it is read by job: the tune is the Lead, the chord part "
                "becomes the backing voices and the bass part the Bass, each moved by octaves into a "
                "singer's range"
                + (f" (and the song by {moved:+d} semitones, so the tune fits a lead singer)" if moved else
                   ", in the song's own key")
                + ". The other instruments are below, unticked: tick one to sing it too.")
            band_note.setWordWrap(True)
            band_note.setProperty("role", "dim")
            root.addWidget(band_note)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Import", "Track", "Notes across the song", "Range", "Notes",
                                              "One note at a time?"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(40)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(NOTES, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        root.addWidget(self.table, 1)

        actions = QHBoxLayout()
        self.merge_button = QPushButton("Merge into one track")
        self.merge_button.setToolTip("Put the selected rows in one track: for pieces of one voice that take "
                                     "turns (an Alto that divides for a few bars)")
        self.merge_button.clicked.connect(lambda: self.merge_rows(self.selected_rows()))
        actions.addWidget(self.merge_button)
        self.split_button = QPushButton("Split again")
        self.split_button.setToolTip("Undo a merge, or split a track that has chords into one track per voice")
        self.split_button.clicked.connect(lambda: self.split_row(self.selected_rows()[0])
                                          if self.selected_rows() else None)
        actions.addWidget(self.split_button)
        actions.addStretch(1)
        self.summary = QLabel("")
        actions.addWidget(self.summary)
        root.addLayout(actions)

        self.sections = QCheckBox("Create sections from markers (or from long rests)")
        self.sections.setChecked(True)
        self.sections.setToolTip("Split the song into sections (verse, chorus...) using the file's markers, "
                                 "or at long gaps where nobody sings")
        root.addWidget(self.sections)
        self.presets = QCheckBox("Give each track a starting effects chain")
        self.presets.setChecked(True)
        self.presets.setToolTip("Give each new track a sensible starting set of effects for its voice. "
                                "You can change them later in the Effects tab")
        root.addWidget(self.presets)
        # A band arrangement's drums are not a singer: they go to the Beat Box as patterns.
        self.drums: QCheckBox | None = None
        drum_tracks = [t for t in self.imported.tracks if t.is_drums and t.notes]
        if drum_tracks:
            from ..midi.drum_patterns import drum_blocks, summary

            blocks = drum_blocks(drum_tracks, self.imported.tempo_map)
            self.drums = QCheckBox(f"Drums to the Beat Box: {summary(blocks)}")
            self.drums.setChecked(True)
            self.drums.setToolTip("Put the file's drum part (MIDI channel 10) on a beat track as Beat Box "
                                  "patterns: the kit on its own rows, each repeated bar one pattern, fills "
                                  "apart. Edit them in the Beat Box, or beatbox them yourself")
            root.addWidget(self.drums)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setToolTip('Apply these choices and close')
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Import")
        ok.setToolTip("Import the ticked rows as tracks")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip("Close without importing anything")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.refresh()

    # ------------------------------------------------------------------------------------------- the rows
    def refresh(self, marks: dict[int, list[float]] | None = None) -> None:
        """Rebuild the rows from ``self.plans``; ``marks`` shades extra places (row -> beats)."""
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.plans))
        self._strips = {}           # fresh: strips of rows that are gone are deleted with their cells
        for row, plan in enumerate(self.plans):
            pn = grouping.plan_notes(self.imported, plan)
            check = QCheckBox()
            check.setChecked(plan.include)
            check.setToolTip("Tick to import this row as a track")
            check.toggled.connect(lambda v, p=plan: (setattr(p, "include", v), self._summarise()))
            holder = QWidget()
            box = QHBoxLayout(holder)
            box.setContentsMargins(0, 0, 0, 0)
            box.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box.addWidget(check)
            self.table.setCellWidget(row, USE, holder)

            name = QLineEdit(plan.name)
            name.setToolTip("The name this track will have in your song")
            name.textChanged.connect(lambda t, p=plan: setattr(p, "name", t))
            self.table.setCellWidget(row, NAME, name)

            places = list(pn.places) + list((marks or {}).get(row, []))
            shade = list(dict.fromkeys(self._bar_span(b) for b in places))    # each bar once
            color = ROLE_COLORS.get(plan.role or PartRole.OTHER, theme.ACCENT)
            strip = NoteStrip(pn.notes, self._span, self._end, color, shade)
            strip.clicked.connect(lambda beat, r=row: self.play(r, beat))
            self.table.setCellWidget(row, NOTES, strip)
            self._strips[row] = strip

            lo = min((n.pitch for n in pn.notes), default=0)
            hi = max((n.pitch for n in pn.notes), default=0)
            self._item(row, RANGE, f"{_pitch(lo)} – {_pitch(hi)}" if pn.notes else "—")
            self._item(row, COUNT, str(len(pn.notes)))
            if pn.one_line and pn.dropped:
                badge = self._item(row, LINE, f"! {pn.dropped} note(s) left out")
                badge.setForeground(QColor(theme.RECORD))
                badge.setToolTip((plan.note + "\n\n" if plan.note else "")
                                 + "Chord notes beyond the voices this staff was split into are not sung. "
                                   "Split it again for a track per voice.")
            elif pn.one_line:
                badge = self._item(row, LINE, "✓ one line")
                badge.setForeground(QColor(theme.PLAY))
                badge.setToolTip(plan.note or "Never two notes at once: one singer can sing it as it is")
            else:
                bars = grouping.bars_of(self.imported, pn.places)
                badge = self._item(row, LINE, f"✗ overlaps ({len(pn.places)} places"
                                   + (f", {pn.dropped} left out)" if pn.dropped else ")"))
                badge.setForeground(QColor(theme.RECORD))
                keep = "the top note" if plan.keep == "top" else "the note nearest the line"
                badge.setToolTip(
                    (plan.note + "\n\n" if plan.note else "")
                    + f"Two notes at once in bar {', '.join(map(str, bars[:12]))}"
                    + (" ..." if len(bars) > 12 else "")
                    + f". It imports as one line: {keep} is kept there ({pn.dropped} note(s) left out). "
                      "Split it again to keep them as tracks of their own.")
        self.table.blockSignals(False)
        # every row in view without scrolling, up to ten
        self.table.setMinimumHeight(min(10, max(2, len(self.plans))) * 40 + 34)
        self.table.resizeColumnToContents(USE)
        self.table.setColumnWidth(NAME, 190)
        self.table.resizeColumnToContents(RANGE)
        self.table.resizeColumnToContents(COUNT)
        self.table.resizeColumnToContents(LINE)
        self._selection_changed()
        self._summarise()

    def _item(self, row: int, col: int, text: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(row, col, item)
        return item

    def _bar_span(self, beat: float) -> tuple[float, float]:
        tm = self.imported.tempo_map
        bar = tm.beat_to_bar(beat)[0]
        start = tm.bar_to_beat(bar)
        return start, start + tm.beats_per_bar(bar)

    def _summarise(self) -> None:
        chosen = self.selected_plans()
        pns = [grouping.plan_notes(self.imported, p) for p in chosen]
        overlapping = [pn for pn in pns if not pn.one_line]
        lost = sum(pn.dropped for pn in pns)
        text = f"{len(chosen)} track(s) to import"
        text += (", each one line" if not overlapping else
                 f"; {len(overlapping)} will keep one note where two sound at once")
        if lost:
            text += f"; {lost} note(s) of the file are left out (see each row's badge)"
        self.summary.setText(text)

    def selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectionModel().selectedRows()})

    def _selection_changed(self) -> None:
        rows = self.selected_rows()
        self.merge_button.setEnabled(len(rows) >= 2)
        can_split = len(rows) == 1 and len(grouping.split(self.imported, self.plans[rows[0]])) > 1
        self.split_button.setEnabled(can_split)

    # -------------------------------------------------------------------------------------- merge / split
    def merge_rows(self, rows: list[int]) -> bool:
        """Merge these rows into one track. Where they would sound at once, the bars are shaded and the
        user chooses: keep the top note, or keep them as separate tracks. True if merged."""
        rows = sorted(set(rows))
        if len(rows) < 2:
            return False
        group = [self.plans[r] for r in rows]
        _ok, places = grouping.can_merge(self.imported, group)
        keep = "top"
        if places:
            self.refresh(marks={r: places for r in rows})
            answer = self.ask_overlap(grouping.bars_of(self.imported, places))
            if answer != "top":
                self.refresh()
                return False
        merged = grouping.merge(self.imported, group, keep=keep)
        self._drop_preview()
        first = rows[0]
        self.plans = [p for i, p in enumerate(self.plans) if i not in rows]
        self.plans.insert(first, merged)
        self.refresh()
        self.table.selectRow(first)
        return True

    def _ask_overlap(self, bars: list[int]) -> str | None:
        box = QMessageBox(self)
        box.setWindowTitle("Two notes at once")
        shown = ", ".join(map(str, bars[:16])) + (" ..." if len(bars) > 16 else "")
        box.setText(f"These tracks sing at the same time in bar {shown} (shaded red).\n\n"
                    "One track can only sing one note at a time.")
        top = box.addButton("Keep top note", QMessageBox.ButtonRole.AcceptRole)
        top.setToolTip("Keep only the higher of the two notes in each clash, on one track")
        apart = box.addButton("Keep both as separate tracks", QMessageBox.ButtonRole.RejectRole)
        apart.setToolTip("Keep every note, splitting the clashing ones onto a track of their own")
        box.setDefaultButton(apart)
        box.exec()
        return "top" if box.clickedButton() is top else "separate"

    def split_row(self, row: int) -> bool:
        pieces = grouping.split(self.imported, self.plans[row])
        if len(pieces) < 2:
            return False
        self._drop_preview()
        self.plans[row:row + 1] = pieces
        self.refresh()
        return True

    def _drop_preview(self) -> None:
        """Rows are about to be renumbered: the row being heard would have its playhead drawn on
        another row's strip (or on a strip that is gone), so stop and unload it."""
        studio = self._studio()
        playback = getattr(studio, "playback", None) if studio is not None else None
        src = getattr(playback, "source", None)
        if src is not None and src.meta.get("key", (None,))[0] == id(self):
            playback.unload_source()
        if hasattr(self, "_clock"):
            self._clock.stop()

    # ------------------------------------------------------------------------------------------- listen
    #: The longest stretch of a track a preview holds.
    SOURCE_SECONDS = 300.0

    def _studio(self):
        return getattr(self.parent(), "studio", None)

    def _row_source(self, row: int):
        """The row's whole track as guide tones, loaded into the playback model as a
        source: its own playhead (drawn on the strip), play from anywhere, Space, stop."""
        studio = self._studio()
        playback = studio.playback
        src = playback.source
        key = (id(self), row, tuple((n.start_beat, n.end_beat, n.pitch)
                                    for n in grouping.plan_notes(self.imported, self.plans[row]).notes))
        if src is not None and src.meta.get("key") == key:
            return src
        from ..dsp.analysis import midi_to_hz
        from ..dsp.render import Renderer

        tm = self.imported.tempo_map
        sr = int(studio.project.settings.sample_rate)
        notes = grouping.plan_notes(self.imported, self.plans[row]).notes
        end = min(self.SOURCE_SECONDS, max((tm.beat_to_time(n.end_beat) for n in notes), default=0.0) + 1.0)
        buf = np.zeros(max(1, int(sr * end)), dtype=np.float32)
        for n in notes:
            a = int(tm.beat_to_time(n.start_beat) * sr)
            k = min(max(1, int((tm.beat_to_time(n.end_beat) - tm.beat_to_time(n.start_beat)) * sr)), len(buf) - a)
            if k > 0 and a < len(buf):
                buf[a:a + k] += Renderer._guide_note(float(midi_to_hz(n.pitch)), k, sr, 0, k)[:k]
        buf *= 2.0 * 10.0 ** (studio.project.settings.guide_gain_db / 20.0)
        seconds_per_beat = max(1e-6, tm.beat_to_time(1.0) - tm.beat_to_time(0.0))
        return playback.load_source(self.plans[row].name, buf, sr, units_per_second=1.0 / seconds_per_beat,
                                    key=key, row=row)

    def play(self, row: int, beat: float = 0.0) -> bool:
        """Hear a row from ``beat`` (the whole track, not 8 seconds of it), with a playhead
        on its strip. Space stops (and plays again from where it stopped)."""
        studio = self._studio()
        if studio is None or not getattr(getattr(studio, "audio", None), "ready", False):
            self.summary.setText("Listening needs the audio output: set it up in Audio settings.")
            return False
        if not grouping.plan_notes(self.imported, self.plans[row]).notes:
            return False
        self._row_source(row)
        studio.playback.play_source(beat)
        if not hasattr(self, "_clock"):
            from PySide6.QtCore import QTimer

            self._clock = QTimer(self)
            self._clock.setInterval(33)
            self._clock.timeout.connect(self._follow)
        self._clock.start()
        return True

    def _follow(self) -> None:
        studio = self._studio()
        src = studio.playback.source if studio is not None else None
        row = src.meta.get("row") if src is not None and src.meta.get("key", (None,))[0] == id(self) else None
        for r, strip in getattr(self, "_strips", {}).items():
            strip.set_playhead(studio.playback.source_position() if r == row else -1.0)
        if src is None or not src.playing:
            self._clock.stop()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt
        """Space: play or stop the row being listened to (the selected one at first)."""
        if event.key() == Qt.Key.Key_Space:
            studio = self._studio()
            if studio is not None:
                playback = studio.playback
                src = playback.source
                if src is not None and src.playing:
                    playback.stop()
                    self._follow()
                elif src is not None and src.meta.get("key", (None,))[0] == id(self):
                    playback.play_source()
                    self._clock.start()
                else:
                    self.play(max(0, self.table.currentRow()), 0.0)
            return
        super().keyPressEvent(event)

    def done(self, result: int) -> None:  # noqa: N802 - Qt
        studio = self._studio()
        if studio is not None and hasattr(studio, "playback"):
            src = studio.playback.source
            if src is not None and src.meta.get("key", (None,))[0] == id(self):
                studio.playback.unload_source()          # a preview never outlives its dialog
        super().done(result)

    # ------------------------------------------------------------------------------------------ answers
    def selected_plans(self) -> list[TrackPlan]:
        return [p for p in self.plans if p.include]

    def make_sections(self) -> bool:
        """Whether to build sections from the file's markers and long rests."""
        return self.sections.isChecked()

    def apply_presets(self) -> bool:
        """Whether each new track gets a starting effects chain."""
        return self.presets.isChecked()

    def drums_to_beatbox(self) -> bool:
        """Whether the file's drum part goes to the Beat Box as patterns."""
        return self.drums is not None and self.drums.isChecked()
