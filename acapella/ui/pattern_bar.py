"""The pattern picker above the arrangement: FL Studio's pattern selector.

Make patterns, then paint them into the song:

* **+ Melody** makes a melodic pattern (a riff, bass line or chord part) and opens
  it in the piano roll. Paint it on an *instrument* part's lane: it plays through
  that part's instrument, so the same pattern can be a bass on one lane and a
  pad on another.
* **+ Drums** makes a drum pattern and opens the Beat Box step editor. Paint it
  on a *beat* track.
* The chosen pattern is the brush: click an empty spot on a lane to paint it.
  Drag a block's right edge to loop it for longer. Double-click a block (or press
  **Edit**) to change the pattern; every copy plays the change. **Clone** makes a
  copy to change on its own (FL's "make unique").
* **Assign to track** places the chosen pattern over the current section: a melody on
  an instrument track, drums on a beat track.
* With **Loop** on and an instrument track armed, a banner under the bar says what
  Record will do: record the keyboard into the chosen melodic pattern (or a new
  one), one loop long, pass after pass -- replacing what each pass plays over, or
  merging with **Overdub (merge)**, optionally quantized.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .icons import icon


def _swatch(colour: str) -> QIcon:
    pix = QPixmap(12, 12)
    pix.fill(QColor(colour))
    return QIcon(pix)


class PatternBar(QFrame):
    """Pick the brush; make, clone, rename and open patterns."""

    brushChosen = Signal(str)          # pattern id ("" = none)
    editRequested = Signal(str)        # pattern id

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setObjectName("patternBar")
        self.setProperty("role", "toolbar")
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        row = QHBoxLayout()
        column.addLayout(row)
        row.setContentsMargins(theme.SPACE_S, theme.SPACE_XS, theme.SPACE_S, theme.SPACE_XS)
        row.setSpacing(theme.SPACE_XS + 2)
        caption = QLabel("PATTERNS")
        caption.setProperty("role", "section")
        caption.setToolTip("Make patterns, then click a lane to paint them into the song (as in FL Studio)")
        row.addWidget(caption)

        self.combo = QComboBox()
        self.combo.setMinimumWidth(150)
        self.combo.setToolTip("The brush: click an empty spot on a lane to paint this pattern there")
        self.combo.currentIndexChanged.connect(self._chosen)
        row.addWidget(self.combo)

        for text, tip, slot in (
            ("Melody", "A new melodic pattern (riff, bass line, chords) for instrument parts, "
                       "opened in the piano roll", self._new_melody),
            ("Drums", "A new drum pattern for beat tracks, opened in the Beat Box step editor",
             self._new_drums),
            ("Edit", "Open the chosen pattern to change it; every copy in the song follows",
             lambda: self.current() and self.editRequested.emit(self.current())),
            ("Clone", "A copy of the chosen pattern to change on its own", self._clone),
            ("Rename", "Rename the chosen pattern", self._rename),
            ("Assign to track", "Place the chosen pattern over the current section: a melody on an "
                                "instrument track, drums on a beat track (you can also click a lane "
                                "with it as the brush)",
             self._assign),
        ):
            button = QPushButton(text)
            button.setProperty("role", "compact")
            button.setFixedHeight(theme.HEIGHT_S)
            if text in ("Melody", "Drums"):
                button.setIcon(icon("plus", theme.TEXT_DIM))
                button.setIconSize(QSize(12, 12))
            button.setToolTip(tip)
            button.clicked.connect(slot)
            row.addWidget(button)
            setattr(self, "btn_" + text.strip("+ ").lower().replace(" ", "_"), button)

        # The how-to lives behind a "?" (it was a 30-word sentence across the whole bar).
        self.hint = QLabel()
        self.hint.setPixmap(icon("help", theme.TEXT_FAINT).pixmap(QSize(16, 16)))
        self.hint.setCursor(Qt.CursorShape.WhatsThisCursor)
        row.addWidget(self.hint)
        row.addStretch(1)
        self._build_banner(column)
        self.refresh()

    # ------------------------------------------------------------------
    # Loop recording into a pattern
    # ------------------------------------------------------------------
    def _build_banner(self, column: QVBoxLayout) -> None:
        from ..core.loop_record import QUANTIZE_CHOICES

        self.banner = QFrame()
        self.banner.setObjectName("loopRecBanner")
        self.banner.setStyleSheet(
            "#loopRecBanner{background:#3a1d20;border-top:1px solid #e5484d;border-bottom:1px solid #e5484d;}"
            "#loopRecBanner QLabel{color:#ffd9da;font-weight:700;}")
        line = QHBoxLayout(self.banner)
        line.setContentsMargins(10, 3, 8, 3)
        line.setSpacing(8)
        self.banner_dot = QLabel("\u25cf  LOOP REC")
        self.banner_dot.setStyleSheet("color:#e5484d;font-weight:900;")
        self.banner_dot.setToolTip("Loop recording into a pattern: Loop mode is on and an "
                                   "instrument track is armed")
        line.addWidget(self.banner_dot)
        self.banner_text = QLabel("")
        self.banner_text.setToolTip(
            "Press Record: the section loops, and what you play on the keyboard is recorded "
            "into this pattern, pass after pass, until you stop. Each pass replaces the notes "
            "in the stretch you played over (or merges, with Overdub). Undo takes the whole "
            "recording back. Pick a melodic pattern in the box above to record into it.")
        from PySide6.QtWidgets import QSizePolicy

        self.banner_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.banner_text.setMinimumWidth(1)
        line.addWidget(self.banner_text, 1)
        self.overdub = QCheckBox("Overdub (merge)")
        self.overdub.setToolTip(
            "Overdub: keep the notes already in the pattern and add what you play on top. "
            "Off, each pass replaces the notes in the stretch you played over. "
            "Same as REC MODE > Overdub on the transport.")
        self.overdub.toggled.connect(
            lambda on: self.studio.set_session_setting("record_mode", "overdub" if on else "new"))
        line.addWidget(self.overdub)
        q_label = QLabel("Quantize")
        q_label.setToolTip("Input quantize: snap the notes you play to the grid as they are recorded")
        line.addWidget(q_label)
        self.quantize = QComboBox()
        for value, text in QUANTIZE_CHOICES:
            self.quantize.addItem(text, value)
        self.quantize.setToolTip(
            "Input quantize for loop recording: snap each note's start to this grid "
            "(its length is kept). Off records exactly what you played.")
        self.quantize.currentIndexChanged.connect(
            lambda _i: self.studio.set_session_setting(
                "pattern_record_quantize", int(self.quantize.currentData() or 0)))
        line.addWidget(self.quantize)
        column.addWidget(self.banner)
        self.banner.hide()

    def update_banner(self, section=None) -> None:
        """Show what Record will do when an instrument track is armed in Loop mode
        (``section``: the one Record would loop -- the transport's choice)."""
        if section is not None:
            self._banner_section = section
        try:
            plan = self.studio.pattern_record_plan(getattr(self, "_banner_section", None))
        except Exception:  # noqa: BLE001 - a status line never breaks the window
            plan = None
        if plan is None:
            if not self.banner.isHidden():
                self.banner.hide()
            self.update_visibility()
            return
        text = plan["text"]
        if plan.get("too_long"):
            text = (f"Loop is {plan['bars']} bars -- too long for a pattern "
                    f"(at most {self.studio.MAX_PATTERN_BARS}); pick a shorter section")
        if not getattr(self.studio, "realtime", True):
            text += "  ·  needs the real-time engine (Audio settings > Engine)"
        if self.studio.recording:
            text = "RECORDING  ·  " + text
        if text != self.banner_text.text():
            self.banner_text.setText(text)
        settings = self.studio.project.settings
        for widget, value in ((self.overdub, self.studio.record_mode() == "overdub"),):
            if widget.isChecked() != value:
                widget.blockSignals(True)
                widget.setChecked(value)
                widget.blockSignals(False)
        index = self.quantize.findData(int(getattr(settings, "pattern_record_quantize", 0) or 0))
        if index >= 0 and index != self.quantize.currentIndex():
            self.quantize.blockSignals(True)
            self.quantize.setCurrentIndex(index)
            self.quantize.blockSignals(False)
        if self.banner.isHidden():
            self.banner.show()
        self.update_visibility()

    def _assign(self) -> None:
        menu = self.assign_menu()
        if menu is not None:
            menu.exec(self.btn_assign_to_track.mapToGlobal(self.btn_assign_to_track.rect().bottomLeft()))

    def assign_menu(self) -> QMenu | None:
        """Assign to track's menu: the tracks the chosen pattern can go on."""
        pattern_id = self.current()
        if not pattern_id:
            return None
        pattern = self.studio.project.pattern_by_id(pattern_id)
        # A melody goes on an instrument track, drums on a beat track -- as a click
        # with the brush paints them. Drums used to be offered instrument tracks only.
        wanted = "instrument" if getattr(pattern, "kind", "drums") == "notes" else "beat"
        tracks = [t for t in self.studio.project.tracks if getattr(t, "kind", "voice") == wanted]
        menu = QMenu(self)
        if not tracks:
            action = menu.addAction(f"No {wanted} tracks yet -- add one first")
            action.setEnabled(False)
        for track in tracks:
            action = menu.addAction(track.name)
            action.setToolTip(f"Place this pattern on {track.name} over the current section")
            action.triggered.connect(
                lambda _=False, tid=track.id: self.studio.assign_pattern_to_track(pattern_id, tid))
        return menu

    # ------------------------------------------------------------------
    def current(self) -> str:
        return self.combo.currentData() or ""

    def refresh(self) -> None:
        keep = self.current()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("(no brush)", "")
        for pattern in self.studio.project.patterns:
            kind = getattr(pattern, "kind", "drums")
            label = f"{'♪' if kind == 'notes' else '◼'} {pattern.name}  ·  {pattern.bars} bar{'s' if pattern.bars != 1 else ''}"
            self.combo.addItem(_swatch(pattern.color), label, pattern.id)
        index = self.combo.findData(keep)
        self.combo.setCurrentIndex(index if index >= 0 else 0)
        self.combo.blockSignals(False)
        if index < 0 and keep:
            # The brush's pattern is gone (deleted, or undone away): the combo fell back to "(no brush)"
            # with its signals blocked, so say so -- the lanes went on painting the deleted pattern.
            self.brushChosen.emit("")
        self.studio.record_pattern_id = self.current()
        self._update_hint()
        self.update_banner()

    def select(self, pattern_id: str) -> None:
        """Follow a block picked up in the arrangement (or a pattern made elsewhere)."""
        index = self.combo.findData(pattern_id)
        if index < 0:
            self.refresh()
            index = self.combo.findData(pattern_id)
        if index >= 0 and index != self.combo.currentIndex():
            self.combo.setCurrentIndex(index)

    def _chosen(self, _index: int) -> None:
        self.studio.record_pattern_id = self.current()
        self._update_hint()
        self.update_banner()
        self.brushChosen.emit(self.current())

    def _update_hint(self) -> None:
        pattern = self.studio.project.pattern_by_id(self.current()) if self.current() else None
        has = pattern is not None
        for name in ("edit", "clone", "rename", "assign_to_track"):
            getattr(self, "btn_" + name).setEnabled(has)
            # Shown only with a pattern chosen, rather than four greyed buttons.
            getattr(self, "btn_" + name).setVisible(has)
        if pattern is None:
            text = ("Patterns are short loops for instrument and beat tracks: make one (Melody / Drums), "
                    "then click a lane to paint it. Vocal tracks are recorded, not painted.")
        elif getattr(pattern, "kind", "drums") == "notes":
            text = ("Melody pattern: click an instrument track's lane to paint it. Drag a block's end to "
                    "loop it; double-click a block to edit it.")
        else:
            text = ("Drum pattern: click a beat track's lane to paint it. Drag a block's end to loop it; "
                    "double-click a block to edit it.")
        self.hint.setToolTip(text)
        self.hint.setAccessibleDescription(text)

    def update_visibility(self) -> None:
        """Only where patterns can go: an instrument or beat track selected, or loop recording into a
        pattern about to happen. A vocal track has no use for the bar."""
        track = self.studio.project.track_by_id(getattr(self.studio, "selected_track_id", "") or "")
        wanted = (track is not None and getattr(track, "kind", "voice") in ("instrument", "beat")) \
            or not self.banner.isHidden()
        # Its own record of what it asked for: before the window is first shown every widget reports
        # isHidden(), so comparing with that skipped the first hide and the bar appeared anyway.
        if wanted != getattr(self, "_shown", None):
            self._shown = wanted
            self.setVisible(wanted)

    def _new_melody(self) -> None:
        pattern = self.studio.create_note_pattern()
        self.refresh()
        self.select(pattern.id)
        self.editRequested.emit(pattern.id)

    def _new_drums(self) -> None:
        pattern = self.studio.create_pattern()
        self.refresh()
        self.select(pattern.id)
        self.editRequested.emit(pattern.id)

    def _clone(self) -> None:
        if not self.current():
            return
        twin = self.studio.clone_pattern(self.current())
        if twin is not None:
            self.refresh()
            self.select(twin.id)

    def _rename(self) -> None:
        pattern = self.studio.project.pattern_by_id(self.current()) if self.current() else None
        if pattern is None:
            return
        name, ok = QInputDialog.getText(self, "Rename pattern", "Name:", text=pattern.name)
        if ok and name.strip():
            self.studio.rename_pattern(pattern.id, name.strip())
            self.refresh()
