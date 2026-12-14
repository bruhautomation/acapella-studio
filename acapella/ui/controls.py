"""Shared control styles: a fader you can grab, and the "open this plug-in" button.

Every place a VST appears (track header, mixer strip, effects rack, instrument
picker) uses :func:`plugin_open_button`, so the way into a plug-in's own window
looks the same everywhere and cannot be missed.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu, QPushButton

from . import theme

#: A horizontal fader with a groove you can see and a handle you can grab.
BIG_FADER_STYLE = (
    f"QSlider::groove:horizontal{{height:6px;background:{theme.BG_DEEP};border-radius:3px;}}"
    f"QSlider::sub-page:horizontal{{background:{theme.TEXT_FAINT};border-radius:3px;}}"  # violet = selection
    f"QSlider::handle:horizontal{{background:{theme.TEXT};width:14px;margin:-6px 0;border-radius:4px;"
    f"border:1px solid {theme.LINE};}}"
    f"QSlider::handle:horizontal:hover{{background:{theme.ACCENT};}}"
)
#: The same, standing up (mixer strips).
BIG_VFADER_STYLE = (
    f"QSlider::groove:vertical{{width:6px;background:{theme.BG_DEEP};border-radius:3px;}}"
    f"QSlider::add-page:vertical{{background:{theme.TEXT_FAINT};border-radius:3px;}}"
    f"QSlider::handle:vertical{{background:{theme.TEXT};height:16px;margin:0 -9px;border-radius:4px;"
    f"border:1px solid {theme.LINE};}}"
    f"QSlider::handle:vertical:hover{{background:{theme.ACCENT};}}"
)
#: Pan: no fill (centre is the rest position), a smaller handle.
PAN_STYLE = (
    f"QSlider::groove:horizontal{{height:6px;background:{theme.BG_DEEP};border-radius:3px;}}"
    f"QSlider::sub-page:horizontal{{background:{theme.BG_DEEP};}}"
    f"QSlider::handle:horizontal{{background:{theme.TEXT_DIM};width:11px;margin:-6px 0;border-radius:3px;}}"
    f"QSlider::handle:horizontal:hover{{background:{theme.ACCENT};}}"
)

#: Every "open this plug-in's window" button: a plug icon and a short label, neutral (violet is for
#: selection and focus only). Styled by the theme's role="plugin" rule.
PLUGIN_BUTTON_STYLE = ""
PLUGIN_BUTTON_TEXT = "Plugin"


def plugin_open_button(text: str = PLUGIN_BUTTON_TEXT) -> QPushButton:
    from PySide6.QtCore import QSize

    from .icons import icon

    # Older callers pass glyph-decorated labels ("⚙ Open ▸"): the icon replaces the glyphs.
    label = text.replace("⚙", "").replace("▸", "").strip() or PLUGIN_BUTTON_TEXT
    button = QPushButton(label)
    button.setObjectName("pluginOpen")
    button.setProperty("role", "plugin")
    button.setIcon(icon("plugin"))
    button.setIconSize(QSize(14, 14))
    button.setMinimumHeight(22)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


def plugin_menu(parent, studio, instance_id: str, at) -> None:
    """Right-click on a Plugin button: open its window, MIDI learn one of its knobs (move
    it in the window, or pick it from the list, then move your controller), forget the
    learned ones, and -- for an instrument -- its own MPE switch."""
    from PySide6.QtWidgets import QMessageBox

    info = studio.plugin_instances().get(instance_id)
    if info is None:
        return
    menu = QMenu(parent)
    menu.setToolTipsVisible(True)
    open_a = menu.addAction("Open its window")
    learn_a = menu.addAction("MIDI learn a knob: move it in the window, then your controller")
    pick_a = menu.addAction("MIDI learn a knob from the list...")
    learned = [m for m in studio.plugin_param_mappings() if m["instance"] == instance_id]
    forget_a = menu.addAction(f"Forget its learned knobs ({len(learned)})")
    forget_a.setEnabled(bool(learned))
    mpe_actions = {}
    if info["kind"] == "instrument":
        sub = menu.addMenu("MPE for this plug-in")
        own = getattr(info["obj"], "mpe", None)
        track_mpe = bool(getattr(info["track"], "mpe", False))
        for value, text in ((None, f"Follow the track (now {'on' if track_mpe else 'off'})"),
                            (True, "On: each note its own channel, glide, slide and press"),
                            (False, "Off: plain MIDI, the glide merged in")):
            action = sub.addAction(text)
            action.setCheckable(True)
            action.setChecked(own is value)
            mpe_actions[action] = value
    if not getattr(studio, "realtime", False):
        for action in (learn_a, pick_a):
            action.setEnabled(False)
            action.setToolTip("Learning plug-in knobs needs the real-time engine")
    chosen = menu.exec(at)
    why = ""
    if chosen is open_a:
        why = studio.open_plugin(instance_id)
    elif chosen is learn_a:
        why = studio.learn_plugin_param(instance_id)
    elif chosen is pick_a:
        from .plugin_params import ParameterPicker

        picker = ParameterPicker(studio, instance_id, parent)
        if picker.exec() and picker.chosen is not None:
            why = studio.learn_plugin_param(instance_id, picker.chosen["index"], picker.chosen["name"])
    elif chosen is forget_a:
        studio.forget_plugin_param(instance_id)
    elif chosen in mpe_actions:
        studio.set_plugin_mpe(instance_id, mpe_actions[chosen])
    if why:
        QMessageBox.information(parent, info["title"], why)


def attach_plugin_menu(button, studio, instance_of) -> None:
    """Right-click ``button`` for plugin_menu; ``instance_of()`` names the instance."""
    button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    def show(pos):
        instance = instance_of()
        if instance:
            plugin_menu(button, studio, instance, button.mapToGlobal(pos))
    button.customContextMenuRequested.connect(show)
