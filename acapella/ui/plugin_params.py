"""Pick one of a plug-in's parameters to MIDI learn (when its knob is hard to find in
its own window, or the plug-in has no window)."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)


class ParameterPicker(QDialog):
    def __init__(self, studio, instance_id: str, parent=None) -> None:
        super().__init__(parent)
        info = studio.plugin_instances().get(instance_id) or {"title": "Plug-in"}
        self.setWindowTitle(f"MIDI learn: {info['title']}")
        self.setMinimumSize(420, 480)
        self.chosen = None
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Choose the parameter, press OK, then move your controller."))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search, e.g. cutoff")
        self.search.setToolTip("Show only the parameters whose name contains this")
        self.search.textChanged.connect(self._filter)
        root.addWidget(self.search)
        self.list = QListWidget()
        self.list.setToolTip("The plug-in's parameters, with their current values")
        self.list.itemDoubleClicked.connect(lambda _i: self.accept())
        root.addWidget(self.list, 1)
        self.params = studio.plugin_parameters(instance_id)
        for p in self.params:
            item = QListWidgetItem(f"{p['name']}   ({p.get('text', '')})")
            item.setData(256, p)
            self.list.addItem(item)
        if not self.params:
            root.addWidget(QLabel("No parameters to show (the plug-in could not be loaded; for an "
                                  "instrument, the real-time engine is off)."))
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Ok).setToolTip("Learn this parameter")
        box.button(QDialogButtonBox.StandardButton.Cancel).setToolTip("Close without learning")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        root.addWidget(box)

    def _filter(self, text: str) -> None:
        text = text.lower().strip()
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setHidden(bool(text) and text not in item.text().lower())

    def accept(self) -> None:
        item = self.list.currentItem()
        if item is None or item.isHidden():
            # The search hid the one that was current: OK means the one you can see, if only one.
            shown = [self.list.item(i) for i in range(self.list.count()) if not self.list.item(i).isHidden()]
            item = shown[0] if len(shown) == 1 else None
        self.chosen = item.data(256) if item is not None else None
        super().accept()
