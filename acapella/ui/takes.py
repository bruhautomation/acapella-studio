"""Take lanes: every pass at a track, and which one is in the song."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.model import WorkStatus
from ..core.studio import Studio
from . import theme
from .widgets import ToolStrip


class TakesPanel(QWidget):
    playRequested = Signal(float, float)     # start beat, end beat
    clipChosen = Signal(str)

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.track_id = ""
        self.section_id = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(6)

        # Four buttons and a filter that cannot shrink: 429 px of minimum
        # width, handed straight to the window.
        #: Enough for the title, which names the part and section being listed.
        head = ToolStrip(least=240, spacing=8)
        self.tools = head
        self.title = QLabel("Takes")
        self.title.setProperty("role", "title")
        self.title.setToolTip(
            "The part and section whose takes are listed. Select a track in the "
            "arrangement to see its takes."
        )
        head.addWidget(self.title)
        head.addStretch(1)

        self.filter = QComboBox()
        self.filter.addItem("This section", "section")
        self.filter.addItem("Whole part", "all")
        self.filter.setToolTip(
            "List only the takes for the selected section, or every take of this track"
        )
        self.filter.setItemData(
            0, "Only the takes recorded in the selected section", Qt.ItemDataRole.ToolTipRole
        )
        self.filter.setItemData(
            1, "Every take of this track, across the whole song", Qt.ItemDataRole.ToolTipRole
        )
        self.filter.currentIndexChanged.connect(lambda: self.refresh())
        head.addWidget(self.filter)

        self.play_button = QPushButton("▷ Listen")
        self.play_button.setToolTip("Play the selected take on its own (Space stops it)")
        self.play_button.clicked.connect(self._play_selected)
        head.addWidget(self.play_button)

        self.use_button = QPushButton("Use this take")
        self.use_button.setToolTip(
            "Use the whole selected take (across the selected section, if the song has "
            "sections), crossfading into the takes either side"
        )
        self.use_button.clicked.connect(self._use_selected)
        head.addWidget(self.use_button)

        self.flatten_button = QPushButton("Merge takes")
        self.flatten_button.setToolTip(
            "Flatten the comp into one take: the pieces you chose, with their crossfades, "
            "become a single recording. The tuning settings carry over, the takes stay "
            "in the lanes, and Undo puts the comp back."
        )
        self.flatten_button.clicked.connect(self._flatten)
        head.addWidget(self.flatten_button)

        self.lanes_button = QPushButton("Take lanes")
        self.lanes_button.setCheckable(True)
        self.lanes_button.setToolTip(
            "Show every take under the part in the arrangement, then drag across "
            "one to use just that stretch of it"
        )
        self.lanes_button.toggled.connect(self._toggle_lanes)
        head.addWidget(self.lanes_button)

        delete = self.delete_button = QPushButton("Delete take")
        delete.setToolTip(
            "Remove the selected take from the song. The audio file is kept in "
            "the project folder."
        )
        delete.clicked.connect(self._delete)
        head.addWidget(delete)
        root.addWidget(head)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["In song", "Take", "★", "Length", "Section", "Recorded"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.ResizeMode.Stretch
        )
        self.table.verticalHeader().setVisible(False)      # compact: the take names say it
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        # Nothing here is typed into: the "In song" column is a toggle, the rest is information
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setToolTip(
            "Every recording of this track. Double-click a take to use it in the song."
        )
        self.table.cellDoubleClicked.connect(self._choose_row)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        root.addWidget(self.table, 1)
        # Said when the list is empty, so an empty table is never a mystery
        self.empty = QLabel("")
        self.empty.setProperty("role", "dim")
        self.empty.setWordWrap(True)
        self.empty.setMinimumWidth(1)
        root.addWidget(self.empty)

        hint = QLabel("Double-click a take to use it.")
        hint.setToolTip("Double-click: use the whole take. In the take lanes, click a take where you want "
                        "it, or drag across it. Ctrl+Up / Ctrl+Down swaps the take under the playhead.")
        hint.setProperty("role", "dim")
        # A single-line QLabel reports its whole text width as a minimum, so
        # this one sentence alone held the window's minimum width at 1452 px.
        # Wrapping is not enough on its own -- a wrapped label still asks for
        # its longest word plus the layout's idea of a sensible width -- so it
        # is also told that one pixel would do.
        hint.setWordWrap(True)
        hint.setMinimumWidth(1)
        root.addWidget(hint)

    # ------------------------------------------------------------------
    def set_context(self, track_id: str, section_id: str) -> None:
        self.track_id = track_id
        self.section_id = section_id
        self.refresh()

    def refresh(self) -> None:
        project = self.studio.project
        track = project.track_by_id(self.track_id)
        section = project.section_by_id(self.section_id)
        self.title.setText(
            f"Takes · {track.name if track else 'no part'}"
            + (f" · {section.name}" if section and self.filter.currentData() == "section" else "")
        )

        scope = self.section_id if self.filter.currentData() == "section" else None
        everything = project.takes_for(self.track_id, None) if self.track_id else []
        self._fell_back = False
        if scope is None:
            takes = everything
        else:
            # A recording that belongs to no section (an imported song, one take across everything) is part
            # of every section: it was missing here, so a part that had been recorded listed nothing.
            mine = {t.id for t in project.takes_for(self.track_id, scope)}
            takes = [t for t in everything if t.id in mine or not t.section_id]
            # None in this section but some elsewhere: show those rather than an empty table and a
            # sentence asking you to switch the filter yourself.
            self._fell_back = not takes and bool(everything)
            if self._fell_back:
                takes = everything
        clips_by_take = {}
        for c in project.clips:
            if c.track_id != self.track_id:
                continue
            # Prefer a clip that is playing, so the marker tells the truth.
            held = clips_by_take.get(c.take_id)
            if held is None or (held.mute and not c.mute):
                clips_by_take[c.take_id] = c
        self.lanes_button.blockSignals(True)
        self.lanes_button.setChecked(bool(track and track.show_takes))
        self.lanes_button.setEnabled(track is not None)
        self.lanes_button.blockSignals(False)

        from ..core import clip_edit, comping

        colours = comping.source_colours(project, self.track_id) if self.track_id else {}
        self.table.setRowCount(len(takes))
        folders: dict[str, int] = {}
        for row, take in enumerate(takes):
            clip = clips_by_take.get(take.id)
            live = clip is not None and not clip.mute
            # The same answer as the lanes: how much of this take the comp uses.
            lo, hi = clip_edit.take_span_seconds(project, take.id)
            used = sum(b - a for a, b in clip_edit.used_spans(project, self.track_id, take.id))
            tm = project.score.tempo_map
            whole = tm.time_to_beat(hi) - tm.time_to_beat(lo)
            state = "on" if live and used >= 0.9 * whole else ("part" if live else "off")

            marker = QTableWidgetItem("")
            marker.setData(Qt.ItemDataRole.UserRole, (take.id, clip.id if clip else ""))
            self.table.setItem(row, 0, marker)
            self.table.setCellWidget(row, 0, self._in_song_toggle(take.id, clip.id if clip else "", live, state))

            folder = getattr(take, "folder", "")
            name = take.name
            if folder:
                n = folders[folder] = folders.get(folder, 0) + 1
                name = take.name if n == 1 else f"   ↳ pass {n}"
            item = QTableWidgetItem(name)
            if take.id in colours:
                item.setForeground(QColor(colours[take.id]))      # the lane header's colour
            item.setToolTip(take.name)
            self.table.setItem(row, 1, item)
            stars = QTableWidgetItem("★" * int(take.rating or 0))
            stars.setToolTip("Rating: click the stars in the take lane's header to change it")
            self.table.setItem(row, 2, stars)
            self.table.setItem(row, 3, QTableWidgetItem(f"{take.duration:.1f}s"))
            section_name = project.section_by_id(take.section_id)
            self.table.setItem(
                row, 4, QTableWidgetItem(section_name.name if section_name else "")
            )
            self.table.setItem(row, 5, QTableWidgetItem(take.recorded_at.replace("T", " ")[11:16]))
        self.table.resizeColumnsToContents()
        if not self.track_id:
            self.empty.setText("Select a track in the arrangement to see its takes.")
        elif not everything:
            self.empty.setText("No takes yet. Press ● to record one.")
        elif getattr(self, "_fell_back", False):
            self.empty.setText("None in this section yet \u2014 showing every take of this track.")
        else:
            self.empty.setText("")
        self.empty.setVisible(bool(self.empty.text()))
        self._update_buttons()

    def _in_song_toggle(self, take_id: str, clip_id: str, live: bool, state: str = "") -> QPushButton:
        """A switch: on = this take plays in the song (all of it, or "Partly": some
        stretches of the comp); off = it is silent."""
        state = state or ("on" if live else "off")
        toggle = QPushButton({"on": "In song", "part": "Partly", "off": "Off"}[state])
        toggle.setCheckable(True)
        toggle.setChecked(live)
        toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        toggle.setMinimumWidth(84)
        toggle.setToolTip("On: this take plays in the song (the other takes of this section go silent). "
                          "Off: silence it.")
        toggle.setStyleSheet(
            "QPushButton { border-radius: 10px; padding: 2px 10px; font-weight: 600;"
            f" background: {theme.TEXT_FAINT}; color: #1b1e24; }}"
            f"QPushButton:checked {{ background: {theme.PLAY}; color: #0d1410; }}")
        toggle.toggled.connect(lambda on, t=take_id, c=clip_id: self._set_in_song(t, c, on))
        return toggle

    def _set_in_song(self, take_id: str, clip_id: str, on: bool) -> None:
        if on:
            if clip_id:
                self.studio.choose_take(clip_id, WorkStatus.COMPED)
                self.clipChosen.emit(clip_id)
            elif take_id:
                self._use(take_id)
        elif clip_id:
            self.studio.set_clips_mute([clip_id], True)
        self.refresh()

    def _update_buttons(self) -> None:
        """Use / Delete act on the selected take: greyed while none is selected."""
        chosen = bool(self.table.selectionModel().selectedRows()) if self.table.rowCount() else False
        self.use_button.setEnabled(chosen)
        self.delete_button.setEnabled(chosen)
        self.play_button.setEnabled(chosen)

    # ------------------------------------------------------------------
    def _row_ids(self, row: int) -> tuple[str, str]:
        item = self.table.item(row, 0)
        data = item.data(Qt.ItemDataRole.UserRole) if item else None
        return data if data else ("", "")

    def _choose_row(self, row: int, _column: int) -> None:
        take_id, clip_id = self._row_ids(row)
        if clip_id and take_id and self._partly_used(take_id):
            # The hint promises "use the whole take". Unmuting the clip that is
            # left of a take a later take recorded over gave back only the tail
            # ("Partly"), so the take you picked still had a hole in it.
            self._use(take_id)
            return
        if not clip_id:
            # Nothing of this take is in the song any more (it was comped
            # away), so lay it across the section instead.
            if take_id:
                self._use(take_id)
            return
        # One double-click is one undo step: choose_take takes the status too,
        # so the mute change and the board label are a single transaction. It
        # emits "clips", which brings this table along -- no refresh() here.
        self.studio.choose_take(clip_id, WorkStatus.COMPED)
        self.clipChosen.emit(clip_id)

    def _partly_used(self, take_id: str) -> bool:
        """Whether the comp uses less than (about) all of this take -- the "Partly" state."""
        from ..core import clip_edit

        project = self.studio.project
        lo, hi = clip_edit.take_span_seconds(project, take_id)
        tm = project.score.tempo_map
        whole = tm.time_to_beat(hi) - tm.time_to_beat(lo)
        used = sum(b - a for a, b in clip_edit.used_spans(project, self.track_id, take_id))
        return whole > 0 and used < 0.9 * whole

    def _play_selected(self) -> None:
        """Listen to the selected take alone, through the shared playback model."""
        take_id, _clip_id = self._row_ids(self.table.currentRow())
        play = getattr(getattr(self.studio, "playback", None), "play_take", None)
        if take_id and play is not None:
            play(take_id)

    def _use_selected(self) -> None:
        take_id, _clip_id = self._row_ids(self.table.currentRow())
        if take_id:
            self._use(take_id)

    def _use(self, take_id: str) -> None:
        from . import hints

        hints.used("takes")
        section = self.section_id if self.filter.currentData() == "section" else ""
        new = self.studio.use_take_for_section(take_id, section or None)
        if new is not None:
            self.clipChosen.emit(new.id)
        self.refresh()

    def _flatten(self) -> None:
        if not self.track_id:
            return
        section = self.section_id if self.filter.currentData() == "section" else None
        flat = self.studio.flatten_comp(self.track_id, section or None)
        if flat is not None:
            self.clipChosen.emit(flat.id)
        self.refresh()

    def _toggle_lanes(self, value: bool) -> None:
        if self.track_id:
            self.studio.set_show_takes(self.track_id, value)

    def _delete(self) -> None:
        row = self.table.currentRow()
        take_id, clip_id = self._row_ids(row)
        if not take_id:
            return
        take = self.studio.project.take_by_id(take_id)
        if take is None:
            return
        answer = QMessageBox.question(
            self, "Delete take",
            f"Delete '{take.name}'? The audio file stays on disk in the project's "
            f"audio folder, but the take is removed from the song.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.studio.delete_take(take_id)
        self.refresh()
