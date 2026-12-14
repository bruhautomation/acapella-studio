"""Add a track: singing, vocal percussion or instrument -- what each one is for, before you pick."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import theme
from .widgets import compact

#: One line per kind; the full explanation is the tooltip.
SHORT = {"voice": "For singing. Notes to sing against, takes, pitch.",
         "beat": "For beatboxing. Beat Box and step patterns.",
         "instrument": "Plays notes with a virtual instrument."}

CHOICES = (
    ("voice", "🎤  Singing", "#37c7b0",
     "A vocal track for singing. Press Record and sing; each try (take) lands on its lane, and you keep the "
     "best bits and tune them. Its editors are Notes (what to sing) and Pitch (how it was sung)."),
    ("beat", "🥁  Vocal percussion (beatbox)", "#f2a93b",
     "A vocal track for beatboxing. Beatbox into it and turn the recording into a pattern, or build "
     "patterns in Beat Box and Steps and paint them onto it. Change a track's type later from its "
     "right-click menu."),
    ("instrument", "🎹  Instrument", "#9b7bff",
     "Plays notes through a synth or a VST3 instrument. Write notes in the piano roll, paint "
     "melodic patterns onto it, or play a MIDI keyboard."),
)


class AddTrackDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add a track")
        self.setMinimumWidth(520)
        self.kind = ""
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<b>What kind of track?</b>"))
        for kind, title, colour, text in CHOICES:
            row = QHBoxLayout()
            button = QPushButton(title)
            button.setMinimumSize(190, 44)
            button.setStyleSheet(
                f"QPushButton{{text-align:left;padding:6px 12px;font-weight:700;"
                f"border:2px solid {colour};border-radius:6px;background:{theme.BG_RAISED};}}"
                f"QPushButton:focus{{background:{theme.BG_HOVER};}}"
                f"QPushButton:hover{{background:{colour};color:#10131a;}}")      # hover wins over focus
            button.setToolTip(text)
            button.clicked.connect(lambda _=False, k=kind: self._pick(k))
            row.addWidget(button)
            label = QLabel(text)
            label.setWordWrap(True)
            label.setProperty("role", "dim")
            row.addWidget(label, 1)
            compact(label, SHORT[kind])
            root.addLayout(row)
        cancel = QPushButton("Cancel")
        cancel.setToolTip('Close this without adding a track')
        cancel.clicked.connect(self.reject)
        root.addWidget(cancel, 0, Qt.AlignmentFlag.AlignRight)

    def _pick(self, kind: str) -> None:
        self.kind = kind
        self.accept()
