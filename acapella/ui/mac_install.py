"""On a Mac: when the app was opened from the disk image or from Downloads, offer to put it in Applications.

There it opens like any other app (Launchpad, Spotlight, the Dock) and can update itself."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from ..core import diagnostics, updates as U


def offer(window) -> None:
    if U.mac_needs_moving():
        QTimer.singleShot(400, lambda: _ask(window))


def _ask(window) -> None:
    box = QMessageBox(QMessageBox.Icon.Question, "Install Acapella Studio",
                      "Put Acapella Studio in your Applications folder?", parent=window)
    box.setInformativeText("It is running from the download. In Applications you can open it like any other app, "
                           "and it keeps itself up to date.")
    yes = box.addButton("Install", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(yes)
    box.exec()
    if box.clickedButton() is not yes:
        return
    try:
        app = U.move_to_applications()
    except (U.UpdateError, OSError) as exc:
        diagnostics.log.exception("could not copy the app to Applications")
        QMessageBox.warning(window, "Install Acapella Studio", "It could not be copied: "
                            f"{exc}\n\nDrag Acapella Studio onto the Applications folder instead.")
        return
    if window.close():
        U.open_mac_app(app)
