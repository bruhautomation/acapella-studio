"""The take lanes' own headers, in the track header column beside them.

Each open take lane gets a row here: its colour (click to choose), its name (or "Loop · pass 2/4" for a
loop folder), five stars to rate it and a flag, arrows to step through a folder's passes, play to listen
to it alone and a cross to delete it. The first row also holds the track's "Show:" filter. They used to be painted over the lane
itself, where they covered the start of every take and could not be clicked
through; the header column has the room.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QFont, QPainter
from PySide6.QtWidgets import QMessageBox, QToolTip, QWidget

from ..core import comping
from . import icons, theme

#: A rated star's gold.
STAR = "#F6C945"

PART_TIPS = {
    "name": "This take. Click a take lane to use it where you clicked; double-click for all of it",
    "star": "Rate this take (click the same star again to clear it)",
    "prev": "Show the previous pass of this loop recording",
    "next": "Show the next pass of this loop recording",
    "play": "Listen to this take on its own (Space stops it)",
    "delete": "Delete this take from the song (the audio file is kept; Undo brings it back)",
    "flag": "Flag this take, to find it again (Show: Flagged lists only flagged takes)",
    "colour": "This take's colour, on its lane and wherever the comp uses it: click to choose",
    "filter": "Which takes get a lane: all of them, the flagged ones, or the ones rated this many stars and up",
}

#: Take colours to choose from (the logo's layers and the track palette, toned for lanes).
SWATCHES = ("#FFC857", "#FF8A4C", "#FF5A72", "#A35CFF", "#3FA7FF", "#2EC4B6", "#7BD389", "#C8CDD8")
FILTERS = (("all", "All takes"), ("flagged", "Flagged"), ("1", "\u2605 1+"), ("2", "\u2605 2+"),
           ("3", "\u2605 3+"), ("4", "\u2605 4+"), ("5", "\u2605 5"))


#: Take rows sit indented under their track, like children in a tree: the track's colour bar runs on
#: down the left edge, a guide line drops from the track and branches to each take.
BAR, GUIDE_X, INDENT = 4, 12, 22


class TakeLaneHeaders(QWidget):
    """Rows of take-lane controls under one track's own header, indented as its children."""

    def __init__(self, studio, track_id: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.studio = studio
        self.track_id = track_id
        self.setMouseTracking(True)
        self.setToolTip("Take lanes: rate, listen to or delete each take")
        parent.installEventFilter(self)
        self.hide()

    # -- layout ------------------------------------------------------------------
    def lanes(self) -> list:
        from .arrangement import lane_takes

        track = self.studio.project.track_by_id(self.track_id)
        from .arrangement import takes_shown

        if track is None or not takes_shown(track):
            return []
        return lane_takes(self.studio.project, track)

    def sync(self) -> None:
        """Follow the track: as tall as its open take lanes, under its own row."""
        from .arrangement import lane_height, take_lane_height

        from .arrangement import take_lane_count

        track = self.studio.project.track_by_id(self.track_id)
        count = take_lane_count(self.studio.project, track) if track is not None else 0
        if track is None or not count:
            self.hide()
            return
        parent = self.parentWidget()
        self.setGeometry(0, lane_height(track), parent.width(), count * take_lane_height(track))
        self.show()
        self.raise_()
        self.update()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self.sync()
        return False

    def _lane_h(self) -> int:
        """One take lane's height: it follows its track's (rows can be resized)."""
        from .arrangement import TAKE_LANE_HEIGHT, take_lane_height

        track = self.studio.project.track_by_id(self.track_id)
        return take_lane_height(track) if track is not None else TAKE_LANE_HEIGHT

    def parts(self, index: int) -> dict:
        """Where each control of lane ``index`` is, in this widget."""
        lane_h = self._lane_h()
        top = index * lane_h
        width = self.width()
        out = {"row": QRect(0, top, width, lane_h)}
        out["colour"] = QRect(INDENT, top + 4, 7, max(4, lane_h - 9))
        left = INDENT + 12
        for k in range(5):
            out[f"star{k + 1}"] = QRect(left + k * 12, top + 16, 11, 11)
        out["flag"] = QRect(left + 5 * 12 + 5, top + 16, 11, 11)
        take, members = self.lanes()[index]
        if members:
            out["prev"] = QRect(width - 84, top + 7, 16, 16)
            out["next"] = QRect(width - 64, top + 7, 16, 16)
        out["play"] = QRect(width - 44, top + 7, 16, 16)
        out["delete"] = QRect(width - 22, top + 7, 16, 16)
        right = (width - 84) if members else (width - 44)
        if index == 0:                                               # the track's: on the first row
            if self.narrow:
                # The narrow track list: the filter as its icon alone, beside the flag (the label
                # "All takes" was drawn on top of the stars).
                out["filter"] = QRect(out["flag"].right() + 8, top + 16, 16, 12)
            else:
                out["filter"] = QRect(right - 76, top + 7, 70, 16)
                right = right - 76
        out["name"] = QRect(left, top + 2, max(40, right - left - 4), 13)
        return out

    @property
    def narrow(self) -> bool:
        return self.width() < 260

    def hit(self, point: QPoint):
        """(take, part) under a point, or None."""
        index = point.y() // self._lane_h()
        lanes = self.lanes()
        if not 0 <= index < len(lanes):
            return None
        for name, rect in self.parts(index).items():
            if name != "row" and rect.contains(point):
                return lanes[index][0], name
        return lanes[index][0], "row"

    # -- painting ----------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        track = self.studio.project.track_by_id(self.track_id)
        colours = comping.source_colours(self.studio.project, self.track_id)
        parent = theme.c(track.color if track else "#888888")
        lanes = self.lanes()
        recording = self._recording_name()
        rows = len(lanes) + (1 if recording else 0)
        if rows:
            # The parent's colour bar carries on down, and the guide line drops from the track.
            painter.fillRect(QRect(0, 0, BAR, rows * self._lane_h()), parent)
        for index, (take, members) in enumerate(lanes):
            parts = self.parts(index)
            row = parts["row"]
            painter.fillRect(row.adjusted(BAR, 0, 0, 0), theme.c(theme.BG_DEEP))
            self._paint_branch(painter, row, last=index == rows - 1, colour=parent)
            painter.fillRect(parts["colour"], theme.c(colours.get(take.id, track.color if track else "#888888")))
            painter.setPen(theme.c(theme.LINE_SOFT))
            painter.drawLine(INDENT, row.bottom(), row.right(), row.bottom())
            painter.setFont(QFont("Segoe UI", 7, QFont.Weight.DemiBold))
            painter.setPen(theme.c(theme.TEXT))
            name = f"Loop · pass {members.index(take) + 1}/{len(members)}" if members else take.name
            painter.drawText(parts["name"], Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight,
                                                              parts["name"].width()))
            rating = int(getattr(take, "rating", 0) or 0)
            for k in range(5):
                on = k < rating
                icons.paint(painter, parts[f"star{k + 1}"], "star", STAR if on else theme.TEXT_FAINT, filled=on)
            flagged = bool(getattr(take, "flagged", False))
            icons.paint(painter, parts["flag"], "flag", theme.WARN if flagged else theme.TEXT_FAINT, filled=flagged)
            if "filter" in parts and track is not None:
                value = getattr(track, "take_filter", "all") or "all"
                label = dict(FILTERS).get(value, "All takes")
                box = parts["filter"]
                icons.paint(painter, QRect(box.left(), box.top() + 2, 12, 12), "filter",
                            theme.ACCENT if value != "all" else theme.TEXT_DIM)
                if not self.narrow:
                    painter.setFont(QFont("Segoe UI", 8))
                    painter.setPen(theme.c(theme.TEXT if value != "all" else theme.TEXT_DIM))
                    painter.drawText(box.adjusted(16, 0, 0, 0),
                                     Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
            if members:
                icons.paint(painter, parts["prev"].adjusted(2, 2, -2, -2), "chevron-left", theme.TEXT_DIM)
                icons.paint(painter, parts["next"].adjusted(2, 2, -2, -2), "chevron-right", theme.TEXT_DIM)
            icons.paint(painter, parts["play"].adjusted(2, 2, -2, -2), "play", theme.TEXT_DIM)
            icons.paint(painter, parts["delete"].adjusted(2, 2, -2, -2), "close", theme.TEXT_DIM)
        if recording:
            # The take going in: its lane is there from the first moment, filling as you sing.
            row = QRect(0, len(lanes) * self._lane_h(), self.width(), self._lane_h())
            painter.fillRect(row.adjusted(BAR, 0, 0, 0), theme.c(theme.BG_DEEP))
            self._paint_branch(painter, row, last=True, colour=parent)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(theme.c(theme.RECORD))
            painter.drawEllipse(QRect(INDENT, row.top() + 5, 8, 8))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setFont(QFont("Segoe UI", 7, QFont.Weight.DemiBold))
            painter.setPen(theme.c(theme.TEXT))
            painter.drawText(QRect(INDENT + 12, row.top() + 2, self.width() - INDENT - 16, 13),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, recording)
            painter.setPen(theme.c(theme.RECORD))
            painter.drawText(QRect(INDENT + 12, row.top() + 15, self.width() - INDENT - 16, 12),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Recording…")
        painter.end()

    def _paint_branch(self, painter: QPainter, row: QRect, last: bool, colour) -> None:
        """The tree guide: a line down from the track, branching right to this take's swatch."""
        from PySide6.QtGui import QPen

        mid = row.top() + min(row.height() // 2, 9)
        guide = theme.c(colour.name(), 150)
        painter.setPen(QPen(guide, 1))
        painter.drawLine(GUIDE_X, row.top(), GUIDE_X, mid if last else row.bottom())
        painter.drawLine(GUIDE_X, mid, INDENT - 3, mid)

    def _recording_name(self) -> str:
        from .arrangement import RECORDING_TAKES

        return RECORDING_TAKES.get(self.track_id, "")

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            found = self.hit(event.pos())
            if found is not None:
                part = found[1]
                QToolTip.showText(event.globalPos(), PART_TIPS.get(
                    "star" if part.startswith("star") else part, self.toolTip()), self)
                return True
        return super().event(event)

    # -- clicks --------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        found = self.hit(event.position().toPoint())
        if found is None:
            return
        self.act(*found)

    def _menu_at(self, part: str):
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        return menu

    def _colour_menu(self, take) -> None:
        from PySide6.QtGui import QIcon, QPixmap

        menu = self._menu_at("colour")
        auto = menu.addAction("Automatic")
        auto.setToolTip("A shade of the track's colour, different from its other takes")
        auto.triggered.connect(lambda: self.studio.set_take_colour(take.id, ""))
        # Shades of the track's own colour, so a take chosen here still reads as the track's.
        track = self.studio.project.track_by_id(self.track_id)
        for colour in comping.track_shades(getattr(track, "color", "") or "#8B5CFF", 8):
            pix = QPixmap(12, 12)
            pix.fill(theme.c(colour))
            action = menu.addAction(QIcon(pix), colour)
            action.triggered.connect(lambda _c=False, col=colour: self.studio.set_take_colour(take.id, col))
        menu.exec(self.cursor().pos())

    def _filter_menu(self) -> None:
        track = self.studio.project.track_by_id(self.track_id)
        menu = self._menu_at("filter")
        current = getattr(track, "take_filter", "all") if track is not None else "all"
        for value, label in FILTERS:
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(value == current)
            action.triggered.connect(lambda _c=False, v=value: self.studio.set_take_filter(self.track_id, v))
        menu.exec(self.cursor().pos())

    def act(self, take, part: str) -> None:
        from .arrangement import FOLDER_SHOWN

        studio = self.studio
        if part.startswith("star"):
            stars = int(part[4:])
            studio.rate_take(take.id, 0 if take.rating == stars else stars)
        elif part in ("prev", "next"):
            members = next((m for t, m in self.lanes() if t is take), [])
            if members:
                i = (members.index(take) + (1 if part == "next" else -1)) % len(members)
                FOLDER_SHOWN[members[0].folder] = members[i].id
        elif part == "play":
            play = getattr(getattr(studio, "playback", None), "play_take", None)
            if play is not None:
                play(take.id)
        elif part == "flag":
            studio.flag_take(take.id, not bool(getattr(take, "flagged", False)))
        elif part == "colour":
            self._colour_menu(take)
        elif part == "filter":
            self._filter_menu()
        elif part == "delete":
            box = QMessageBox(QMessageBox.Icon.Question, "Delete take",
                              f"Delete {take.name} from the song? (The audio file is kept.)",
                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            box.button(QMessageBox.StandardButton.Yes).setToolTip("Remove this take and its clips; Undo brings it back")
            box.button(QMessageBox.StandardButton.No).setToolTip("Keep the take")
            if box.exec() == QMessageBox.StandardButton.Yes:
                studio.delete_take(take.id)
        self.update()
        window = self.window()
        lanes = getattr(getattr(window, "arrangement", None), "lanes", None)
        if lanes is not None:
            lanes.recompute_size()
            lanes.update()
