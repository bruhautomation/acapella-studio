"""File > Song library: browse the built-in a cappella pieces (search, voicing, style, difficulty) and open
one as a new song. Every built-in piece is a simple song in four-part harmony (SATB). Opening goes through the ordinary import screen, so the tracks can be checked as with any
import (see MainWindow._open_from_library).

The table is a model behind a sort/filter proxy. It used to be a QTableWidget refilled on every keystroke:
with the 360 pieces the library had then, under the app's style sheet that took over 9 seconds a letter (each cell re-measured the
resize-to-contents columns), so typing a word froze the window until Windows offered to close it."""
from __future__ import annotations

import unicodedata

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSize,
    QSortFilterProxyModel,
    Qt,
    QUrl,
)
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ..core import library, midi_collection
from . import theme
from .icons import icon

ANY = "Any"
COLUMNS = ("Title", "Composer", "Harmony", "Style", "Level")

_VOICE_NAMES = {"S": "Soprano", "A": "Alto", "T": "Tenor", "B": "Bass"}


def voicing_words(voicing: str) -> str:
    """"SATB" -> "Soprano, Alto, Tenor, Bass"; "SSA" -> "Soprano 1, Soprano 2, Alto"."""
    letters = [c for c in voicing.upper() if c in _VOICE_NAMES] if voicing.isupper() else []
    if voicing == "Band":
        return "A band arrangement, opened as a Lead, backing voices and a Bass (drums to the Beat Box)"
    if not letters:
        return voicing
    out = []
    for i, c in enumerate(letters):
        name = _VOICE_NAMES[c]
        if letters.count(c) > 1:
            name += f" {letters[:i + 1].count(c)}"
        out.append(name)
    return ", ".join(out)


def voice_count(voicing: str) -> int:
    if not voicing.isupper():               # "Band", "4 parts": words, not voice letters
        return 0
    return sum(1 for c in voicing.upper() if c in _VOICE_NAMES)


def voicing_label(voicing: str) -> str:
    """What a beginner reads: "4-part harmony (SATB)"."""
    n = voice_count(voicing)
    return f"{n}-part harmony ({voicing})" if n else voicing


#: The level's colour in the table: a glance tells easy from hard.
LEVEL_COLOR = {"Easy": theme.PLAY, "Medium": theme.WARN, "Hard": theme.WARM}

#: What a column sorts by (Qt.UserRole): words without case, voices by how many, levels easy to hard.
SORT_ROLE = Qt.ItemDataRole.UserRole


def _text(value) -> str:
    """A manifest field as text: a missing or null field must never reach the table as None."""
    return "" if value is None else str(value)


def _edition(piece: library.Piece) -> str:
    if piece.editor == "Acapella Studio":
        return "Arranged for Acapella Studio"
    return f"Edition by {piece.editor or 'unknown'}"


def _sort_words(value: str) -> str:
    """Alphabetical as a reader expects: no case, and "Ännchen" among the A's rather than after Z."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c)).casefold()
    return plain.lstrip("'\"‘’“”¡¿([ ")


class PieceModel(QAbstractTableModel):
    """The library's pieces, one row each, in the manifest's order."""

    def __init__(self, pieces: list[library.Piece], parent=None) -> None:
        super().__init__(parent)
        self.pieces = pieces

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802 - Qt naming
        return 0 if parent.isValid() else len(self.pieces)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802 - Qt naming
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802 - Qt naming
        if orientation == Qt.Orientation.Horizontal and 0 <= section < len(COLUMNS):
            if role == Qt.ItemDataRole.DisplayRole:
                return COLUMNS[section]
            if role == Qt.ItemDataRole.ToolTipRole:
                return f"Sort by {COLUMNS[section].lower()} (click again to reverse)"
        return None

    def value(self, piece: library.Piece, col: int) -> str:
        return _text((piece.title, piece.composer, piece.voicing, piece.style, piece.difficulty)[col])

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.pieces):
            return None
        piece, col = self.pieces[index.row()], index.column()
        value = self.value(piece, col)
        if role == Qt.ItemDataRole.DisplayRole:
            if col == 2:
                # "SATB" means nothing to a newcomer: say how many, spell it out on hover.
                n = voice_count(value)
                return f"{n}-part ({value})" if n else value
            return value
        if role == Qt.ItemDataRole.ToolTipRole:
            return voicing_words(value) if col == 2 else piece.credit()
        if role == Qt.ItemDataRole.ForegroundRole:
            if col == 4:
                return theme.c(LEVEL_COLOR.get(value, theme.TEXT))
            if col in (2, 3):
                return theme.c(theme.TEXT_DIM)
            return None
        if role == SORT_ROLE:
            if col == 2:
                return (voice_count(value), value)
            if col == 4:
                return (library.DIFFICULTIES.index(value) if value in library.DIFFICULTIES
                        else len(library.DIFFICULTIES), value)
            return (_sort_words(value), index.row())
        return None


class PieceFilter(QSortFilterProxyModel):
    """Search and the three filters decide the rows; a header click sorts them."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.text = ""
        self.voicing = self.style = self.difficulty = ""
        self.setSortRole(SORT_ROLE)
        self.setDynamicSortFilter(True)

    def set_criteria(self, text: str, voicing: str, style: str, difficulty: str) -> None:
        criteria = (text, voicing, style, difficulty)
        if criteria == (self.text, self.voicing, self.style, self.difficulty):
            return
        self.text, self.voicing, self.style, self.difficulty = criteria
        self.invalidateFilter()

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:  # noqa: N802 - Qt naming
        piece = self.sourceModel().pieces[row]
        try:
            return library.matches(piece, self.text, self.voicing, self.style, self.difficulty)
        except (AttributeError, TypeError):
            return False                    # a broken manifest entry hides itself rather than crash

    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:  # noqa: N802 - Qt naming
        a, b = left.data(SORT_ROLE), right.data(SORT_ROLE)
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


class SongLibraryDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, pieces: list[library.Piece] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Song library: simple 4-part songs")
        self.resize(900, 600)
        # The built-in pieces, then the songs of any MIDI folder the user has added (see midi_collection).
        self.pieces = (library.load() + midi_collection.pieces()) if pieces is None else pieces
        self.chosen: library.Piece | None = None
        self._quiet = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(10)
        title = QLabel("Simple songs in 4-part harmony")
        title.setProperty("role", "title")
        root.addWidget(title)
        intro = QLabel("Simple songs in 4-part harmony: Soprano (the tune), Alto, Tenor and Bass, each on its "
                       "own track with the words. Open one, sing the tune, then add the harmony parts one by one.")
        intro.setToolTip("Public-domain songs, just the first verse and chorus. Opening one makes a new song, "
                         "each voice on its own track with its notes and words.")
        intro.setWordWrap(True)
        intro.setProperty("role", "caption")
        root.addWidget(intro)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search title, style...")
        self.search.textChanged.connect(self._refresh)
        glass = QLabel()
        glass.setPixmap(icon("search", theme.TEXT_DIM).pixmap(QSize(16, 16)))
        glass.setToolTip("Search the library")
        bar.addWidget(glass)
        bar.addWidget(self.search, 3)
        self.filters: dict[str, QComboBox] = {}
        for attr, label in (("voicing", "Voicing"), ("style", "Style"), ("difficulty", "Level")):
            box = QComboBox()
            box.addItem(f"{label}: {ANY}", "")
            for value in library.choices(self.pieces, attr):
                box.addItem(f"{label}: {voicing_label(value) if attr == 'voicing' else value}", value)
                if attr == "voicing":
                    box.setItemData(box.count() - 1, voicing_words(value), Qt.ItemDataRole.ToolTipRole)
            box.setToolTip(f"Show only the pieces of one {label.lower()}")
            box.currentIndexChanged.connect(self._refresh)
            self.filters[attr] = box
            bar.addWidget(box, 1)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Clear the search and set every filter back to Any")
        self.clear_button.clicked.connect(self.clear_filters)
        bar.addWidget(self.clear_button)
        root.addLayout(bar)

        self.model = PieceModel(self.pieces, self)
        self.proxy = PieceFilter(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(1, 240)
        # Measured once, from the header text and the widest value, never per keystroke: resize-to-contents
        # columns re-measure every row on each change, which is what made typing in the search freeze.
        metrics = self.table.fontMetrics()
        for col in range(2, len(COLUMNS)):
            values = {self.model.data(self.model.index(row, col)) or "" for row in range(len(self.pieces))}
            widest = max((metrics.horizontalAdvance(v) for v in values | {COLUMNS[col]}), default=0)
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(col, widest + 40)        # room for the padding and the sort arrow
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)     # the manifest's order until a click
        self.table.setSortingEnabled(True)
        self.proxy.sort(-1)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._show_details())
        self.table.doubleClicked.connect(lambda _index: self._open())
        self.proxy.layoutChanged.connect(self._update_count)
        root.addWidget(self.table, 1)

        card = QFrame()
        card.setProperty("role", "card")
        inside = QVBoxLayout(card)
        inside.setContentsMargins(12, 10, 12, 10)
        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setOpenExternalLinks(False)
        self.details.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.details.setMinimumHeight(66)
        self.details.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        inside.addWidget(self.details)
        root.addWidget(card)

        foot = QHBoxLayout()
        self.count = QLabel("")
        self.count.setProperty("role", "caption")
        foot.addWidget(self.count, 1)
        self.add_folder_button = QPushButton("Add a MIDI folder...")
        self.add_folder_button.setToolTip(
            "List the a cappella songs of a folder of MIDI files here too (style \"My MIDI\"): files with a "
            "part per voice. Band, piano and orchestra arrangements are left out; open those with "
            "File > Import MIDI score. Each file is read once, and your files stay where they are")
        self.add_folder_button.clicked.connect(lambda: self.add_folder())
        foot.addWidget(self.add_folder_button)
        cancel = QPushButton("Cancel")
        cancel.setToolTip("Close the library without opening anything")
        cancel.clicked.connect(self.reject)
        self.open_button = QPushButton("Open as a new song")
        self.open_button.setProperty("role", "primary")
        self.open_button.setToolTip("Make a new song from the selected piece: each voice on its own track, "
                                    "checked on the import screen first (or double-click the piece)")
        self.open_button.setIcon(icon("folder-open", theme.TEXT))
        self.open_button.setIconSize(QSize(16, 16))
        self.open_button.setDefault(True)
        self.open_button.clicked.connect(self._open)
        foot.addWidget(cancel)
        foot.addWidget(self.open_button)
        root.addLayout(foot)

        if not self.pieces:
            self.details.setText(f"<span style='color:{theme.RECORD}'>The song library is not installed "
                                 f"(expected {library.LIBRARY_DIR}).</span>")
        self._refresh()
        self.search.setFocus()

    # ------------------------------------------------------------------
    def filter_value(self, attr: str) -> str:
        return self.filters[attr].currentData() or ""

    def set_filter(self, attr: str, value: str) -> None:
        box = self.filters[attr]
        box.setCurrentIndex(max(0, box.findData(value)))

    def clear_filters(self) -> None:
        self._quiet = True
        try:
            self.search.clear()
            for box in self.filters.values():
                box.setCurrentIndex(0)
        finally:
            self._quiet = False
        self._refresh()

    def sort_by(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        """What a click on a column's header does (-1: the manifest's order)."""
        self.table.sortByColumn(column, order)

    def _piece_at(self, proxy_row: int) -> library.Piece:
        return self.pieces[self.proxy.mapToSource(self.proxy.index(proxy_row, 0)).row()]

    @property
    def _shown(self) -> list[library.Piece]:
        """The pieces in the table, top to bottom, as sorted and filtered."""
        return [self._piece_at(row) for row in range(self.proxy.rowCount())]

    def visible_titles(self) -> list[str]:
        return [p.title for p in self._shown]

    def _refresh(self) -> None:
        if getattr(self, "_quiet", False):
            return
        current = self.selected()
        self.proxy.set_criteria(self.search.text(), self.filter_value("voicing"), self.filter_value("style"),
                                self.filter_value("difficulty"))
        self._update_count()
        if current is None or not self._select_piece(current):
            if self.proxy.rowCount():
                self.table.selectRow(0)
            else:
                self.table.clearSelection()
        if self.table.currentIndex().isValid():
            self.table.scrollTo(self.table.currentIndex())
        self._show_details()

    def _update_count(self) -> None:
        shown = self.proxy.rowCount()
        filtered = bool(self.search.text().strip()) or any(self.filter_value(a) for a in self.filters)
        self.count.setText(f"{shown} of {len(self.pieces)} pieces" if filtered else f"{len(self.pieces)} pieces")
        self.clear_button.setEnabled(filtered)

    def selected(self) -> library.Piece | None:
        model = self.table.selectionModel()
        rows = model.selectedRows() if model is not None else []
        if not rows or not 0 <= rows[0].row() < self.proxy.rowCount():
            return None
        return self._piece_at(rows[0].row())

    def _select_piece(self, piece: library.Piece) -> bool:
        source = self.model.pieces.index(piece) if piece in self.model.pieces else -1
        index = self.proxy.mapFromSource(self.model.index(source, 0)) if source >= 0 else QModelIndex()
        if not index.isValid():
            return False
        self.table.selectRow(index.row())
        return True

    def select(self, title: str) -> None:
        for piece in self._shown:
            if piece.title == title:
                self._select_piece(piece)
                return
        raise KeyError(title)

    def _show_details(self) -> None:
        piece = self.selected()
        self.open_button.setEnabled(piece is not None)
        if piece is None:
            if self.pieces:
                self.details.setText(f"<span style='color:{theme.TEXT_DIM}'>No piece matches. Clear the search "
                                     "or set a filter back to Any.</span>")
            return
        if midi_collection.is_collection(piece):
            parts = ", ".join(_text(name) for name in piece.part_names or ())
            self.details.setText(
                f"<b>{piece.title}</b> <span style='color:{theme.TEXT_DIM}'>&mdash; {piece.style[9:]}</span><br>"
                f"Opens as {parts}. {piece.notes}<br>"
                f"<span style='color:{theme.TEXT_FAINT}'>{piece.midi_path}</span>")
            return
        who = _text(piece.composer) + (f", arranged by {piece.arranger}" if piece.arranger else "")
        parts = ", ".join(_text(name) for name in piece.part_names or ())
        lang = f" &middot; {piece.language}" if piece.language else ""
        self.details.setText(
            f"<b>{piece.title}</b> <span style='color:{theme.TEXT_DIM}'>&mdash; {who}</span><br>"
            f"<b>{piece.parts}-part harmony</b>: {parts} &middot; {piece.bars} bars{lang}. {piece.notes}<br>"
            f"<span style='color:{theme.TEXT_FAINT}'>{_edition(piece)}, {piece.licence}. "
            f"<a style='color:{theme.ACCENT}' href='{piece.source_url}'>Source</a></span>")

    def add_folder(self, folder: str = "") -> int:
        """Index a folder of MIDI files and list its songs. Returns how many pieces the library gained."""
        from PySide6.QtWidgets import QApplication, QFileDialog, QProgressDialog

        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Add a folder of MIDI files")
        if not folder:
            return 0
        before = len(self.pieces)
        busy = QProgressDialog("Reading the MIDI files...", "Stop", 0, 0, self)
        busy.setWindowTitle("Add a MIDI folder")
        busy.setMinimumDuration(300)

        def step(done: int, total: int, name: str) -> bool:
            busy.setMaximum(total)
            busy.setValue(done)
            busy.setLabelText(f"Reading {name} ({done + 1} of {total})")
            QApplication.processEvents()
            return not busy.wasCanceled()

        try:
            midi_collection.scan(folder, progress=step)
        finally:
            busy.close()
        self.reload()
        return len(self.pieces) - before

    def reload(self) -> None:
        """Read the library and the MIDI index again (after a folder was added)."""
        self.model.beginResetModel()
        self.pieces = library.load() + midi_collection.pieces()
        self.model.pieces = self.pieces
        self.model.endResetModel()
        box = self.filters["style"]
        current = box.currentData() or ""
        box.blockSignals(True)
        box.clear()
        box.addItem(f"Style: {ANY}", "")
        for value in library.choices(self.pieces, "style"):
            box.addItem(f"Style: {value}", value)
        box.setCurrentIndex(max(0, box.findData(current)))
        box.blockSignals(False)
        self._refresh()

    def _open(self) -> None:
        piece = self.selected()
        if piece is None:
            return
        self.chosen = piece
        self.accept()
