"""When a feature needs the AI engine and it is not there: a link that sets it up (ui/ai_setup_ui.py), and one to
choose the folder of an engine that is already on this computer. That choice is kept in preferences
(ai_engine_dir). Either way the engine is used at once, without a restart."""
from __future__ import annotations

import html
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QWidget

from ..core import from_recording as FR
from ..core.prefs import Preferences

LINK = "locate-ai-engine"
SETUP_LINK = "set-up-ai"


def is_missing(message: str) -> bool:
    """The message says the engine itself could not be found (not that one model is missing)."""
    return "AI engine is not installed" in message or "needs the AI engine, which is not installed" in message


def locate(parent: QWidget | None) -> bool:
    """Ask for the engine's folder; True when one was found and is now used."""
    start = str(FR.AI_DIR.parent if FR.AI_DIR.parent.exists() else "")
    chosen = QFileDialog.getExistingDirectory(parent, "Locate the AI engine (its ai folder)", start)
    if not chosen:
        return False
    found = FR.is_engine_folder(chosen)
    if found is None:
        QMessageBox.warning(parent, "Locate the AI engine",
                            f"No AI engine in {chosen}. Choose the ai folder that holds core and .venv "
                            "(or the Acapella Studio folder that holds it).")
        return False
    prefs = Preferences.load()
    prefs.ai_engine_dir = str(found)
    prefs.save()
    FR.use_ai_dir(found)
    return True


def show_problem(label: QLabel, message: str, on_found: Callable[[], None] | None = None) -> None:
    """Put ``message`` on ``label``; when the engine is missing, follow it with links to set it up or locate it,
    which call ``on_found`` once there is one."""
    if not is_missing(message):
        label.setText(message)
        return
    from ..core import ai_setup

    links = f'<a href="{LINK}">Locate the AI engine...</a>'
    if ai_setup.available():
        links = f'<a href="{SETUP_LINK}"><b>Set up AI features...</b></a> &nbsp; {links}'
    label.setText(f"{html.escape(message)} {links}")
    label.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                  | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
    label.setOpenExternalLinks(False)
    label._ai_on_found = on_found  # the latest caller's, so a label reused for several messages stays right
    if not getattr(label, "_ai_locate_connected", False):
        label._ai_locate_connected = True

        def found(text: str) -> None:
            label.setText(text)
            callback = getattr(label, "_ai_on_found", None)
            if callback is not None:
                callback()

        def clicked(href: str) -> None:
            if href == LINK and locate(label.window()):
                found(f"Found the AI engine in {FR.AI_DIR}.")
            elif href == SETUP_LINK:
                from .ai_setup_ui import SetupDialog

                dialog = SetupDialog(label.window())
                dialog.job.finished.connect(dialog_done)
                dialog.exec()

        def dialog_done(error: str) -> None:
            try:
                if not error:
                    found("The AI features are ready.")
            except RuntimeError:          # the window with the label has closed since
                pass

        label.linkActivated.connect(clicked)
