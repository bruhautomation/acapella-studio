"""Help > About Acapella Studio: the name, the version, that it is free software (GNU GPL v3), and what
it is built on. The full licence and the third-party notices open from here."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ..version import __version__

#: The app's own folder (resources/, LICENSE...): the source tree, or _internal in a packaged copy.
APP_DIR = Path(__file__).resolve().parents[2]

ABOUT_TEXT = (
    "<p>A recording studio for one singer who sings every part: import or write an a cappella "
    "arrangement, record each voice, and Acapella Studio helps you tune, comp and mix them into a choir.</p>"
    "<p><b>Free and open source.</b> Copyright © 2026 BRUH Automation. Acapella Studio is free software: you can use it, share it and change "
    "it under the terms of the GNU General Public License, version 3. It comes with no warranty.</p>"
    "<p>Built on Qt (PySide6), Tracktion Engine and JUCE, librosa, and other open-source projects listed "
    "in the third-party notices. Scans of sheet music are read by Audiveris (AGPL) with Tesseract. The optional AI features add PyTorch "
    "and open voice and transcription models; Claude (by Anthropic) and ElevenLabs are optional online services you connect yourself.</p>"
)


def _open(path: Path) -> None:
    if path.exists():
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class AboutDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("About Acapella Studio")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)

        head = QHBoxLayout()
        mark = QLabel()
        pix = QPixmap(str(APP_DIR / "resources" / "acapella_studio_mark.png"))
        if not pix.isNull():
            mark.setPixmap(pix.scaled(72, 72, Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation))
        head.addWidget(mark)
        title = QLabel(f"<h2 style='margin:0'>Acapella Studio</h2>"
                       f"<div>Version {__version__}</div><div><i>Be the whole choir.</i></div>")
        title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        head.addWidget(title, 1)
        lay.addLayout(head)

        body = QLabel(ABOUT_TEXT)
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(body)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        licence = QPushButton("Licence (GPL v3)")
        licence.setToolTip("Open the full text of the GNU General Public License, version 3")
        licence.clicked.connect(lambda: _open(APP_DIR / "LICENSE"))
        notices = QPushButton("Third-party notices")
        notices.setToolTip("Open the list of open-source projects Acapella Studio is built on, and their licences")
        notices.clicked.connect(lambda: _open(APP_DIR / "THIRD_PARTY_NOTICES.md"))
        buttons.addButton(licence, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(notices, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)


def show_about(parent=None) -> AboutDialog:
    dialog = AboutDialog(parent)
    dialog.show()
    return dialog
