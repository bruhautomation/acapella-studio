"""How a MIDI device is read: MPE or a plain keyboard, its pitch-bend range, its
velocity curve, and what each kind of message it sends controls -- with a live
meter per message kind and a dot per finger showing all five dimensions of touch.

Saved per device. An MPE controller (the ROLI Lightpad BLOCK, a Seaboard, a
LinnStrument...) is set up as MPE the first time it is seen: Strike -> velocity,
Glide -> per-note pitch bend, Slide -> CC74, Press -> pressure, Lift -> release
velocity, +/-48 semitones.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ..midi import mpe
from . import theme
from .widgets import compact

CURVES = (("soft", "Soft: gentle playing comes out louder"), ("linear", "Linear: as played"),
          ("hard", "Hard: you have to strike harder"), ("custom", "Custom: your own points"))


class TouchView(QWidget):
    """A dot per finger: across is the pitch (plus its glide), up is Slide, size is
    Press, brightness is Strike."""

    LOW, HIGH = 36, 96

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.device = ""
        self.setMinimumHeight(150)
        self.setToolTip("Each finger on the device, live: left-right is the note (and its Glide), "
                        "up is Slide, the dot grows with Press and is brighter the harder the Strike.")

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.c(theme.BG_DEEP))
        w, h = self.width(), self.height()
        p.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
        for octave in range(self.LOW, self.HIGH + 1, 12):
            x = (octave - self.LOW) / (self.HIGH - self.LOW) * w
            p.drawLine(int(x), 0, int(x), h)
        touches = self.studio.midi_touches(self.device) if self.device else []
        if not touches:
            p.setPen(theme.c(theme.TEXT_FAINT))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Touch the pads: each finger shows here")
            return
        for t in touches:
            pitch = t["pitch"] + t["glide"]
            x = (pitch - self.LOW) / (self.HIGH - self.LOW) * w
            y = h - 8 - t["slide"] * (h - 16)
            r = 5 + 14 * t["press"]
            colour = QColor(theme.ACCENT)
            colour.setAlphaF(0.35 + 0.65 * t["strike"] / 127.0)
            p.setBrush(colour)
            p.setPen(QPen(theme.c(theme.TEXT), 1))
            p.drawEllipse(QPointF(x, y), r, r)
            p.setPen(theme.c(theme.TEXT))
            p.drawText(QRectF(x - 40, y + r + 1, 80, 14), Qt.AlignmentFlag.AlignHCenter,
                       f"ch{t['channel']} {t['glide']:+.1f}st")


class MidiMappingPanel(QWidget):
    """Set up one device. Changes are saved as they are made."""

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self._loading = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(QLabel("<b>Set up</b>"))
        self.device = QComboBox()
        self.device.setMinimumWidth(240)
        self.device.setToolTip("The device to set up; each one remembers its own setup")
        self.device.currentIndexChanged.connect(self._device_chosen)
        top.addWidget(self.device, 1)
        self.reset = QPushButton("Use its preset")
        self.reset.setToolTip("Back to how this device starts: the Lightpad preset for an MPE "
                              "controller, an ordinary keyboard otherwise")
        self.reset.clicked.connect(self._reset)
        top.addWidget(self.reset)
        root.addLayout(top)

        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        root.addWidget(self.banner)

        mode = QHBoxLayout()
        self.mode_mpe = QRadioButton("MPE: a channel per finger")
        self.mode_single = QRadioButton("Single channel: an ordinary keyboard")
        group = QButtonGroup(self)
        group.addButton(self.mode_mpe)
        group.addButton(self.mode_single)
        self.mode_mpe.setToolTip("MPE: every finger plays on its own MIDI channel, so each note keeps its own "
                                 "glide, slide and press")
        self.mode_single.setToolTip("Single channel: bend, slide and press apply to every note held, like an "
                                    "ordinary keyboard")
        self.mode_mpe.toggled.connect(self._changed)
        mode.addWidget(self.mode_mpe)
        mode.addWidget(self.mode_single)
        mode.addStretch(1)
        root.addLayout(mode)

        ranges = QHBoxLayout()
        ranges.addWidget(QLabel("Pitch-bend range: per finger ±"))
        self.member_range = QDoubleSpinBox()
        self.member_range.setRange(1, 96)
        self.member_range.setDecimals(0)
        self.member_range.setSuffix(" st")
        self.member_range.setToolTip("How far a finger's Glide bends at full travel (MPE: 48 by default)")
        self.member_range.valueChanged.connect(self._changed)
        ranges.addWidget(self.member_range)
        ranges.addWidget(QLabel("  whole device ±"))
        self.master_range = QDoubleSpinBox()
        self.master_range.setRange(1, 96)
        self.master_range.setDecimals(0)
        self.master_range.setSuffix(" st")
        self.master_range.setToolTip("The ordinary pitch wheel's range (2 by default)")
        self.master_range.valueChanged.connect(self._changed)
        ranges.addWidget(self.master_range)
        ranges.addStretch(1)
        root.addLayout(ranges)

        curve = QHBoxLayout()
        curve.addWidget(QLabel("Velocity curve"))
        self.curve = QComboBox()
        for key, text in CURVES:
            self.curve.addItem(text, key)
        self.curve.setToolTip("How hard you strike becomes the note's velocity: soft lifts gentle playing, "
                              "hard needs more force, custom follows your points")
        self.curve.currentIndexChanged.connect(self._changed)
        curve.addWidget(self.curve)
        self.points = QLineEdit()
        self.points.setPlaceholderText("in:out, in:out ...  e.g. 40:70, 100:120")
        self.points.setToolTip("Custom curve: pairs of played velocity : velocity used, 0-127")
        self.points.editingFinished.connect(self._changed)
        curve.addWidget(self.points, 1)
        root.addLayout(curve)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.addWidget(self._head("What it sends"), 0, 0)
        grid.addWidget(self._head("Activity"), 0, 1)
        grid.addWidget(self._head("Controls"), 0, 2)
        self.meters: dict[str, QProgressBar] = {}
        self.routes: dict[str, QComboBox] = {}
        for row, (kind, label) in enumerate(mpe.MESSAGE_KINDS, 1):
            grid.addWidget(QLabel(label), row, 0)
            meter = QProgressBar()
            meter.setRange(0, 100)
            meter.setTextVisible(False)
            meter.setFixedSize(90, 10)
            grid.addWidget(meter, row, 1)
            self.meters[kind] = meter
            combo = QComboBox()
            combo.setMinimumHeight(theme.HEIGHT_M)      # never pressed below its text
            for key, text in mpe.TARGETS.items():
                combo.addItem(text, key)
            combo.setToolTip(f"What {label.lower()} controls: one of the note's own MPE dimensions, a "
                             f"Acapella Studio control (MIDI learn), or nothing")
            meter.setToolTip(f"Flashes when the device sends {label.lower()}")
            combo.currentIndexChanged.connect(self._changed)
            grid.addWidget(combo, row, 2)
            self.routes[kind] = combo
        root.addLayout(grid)
        learn = QLabel("“An Acapella Studio control”: right-click a mixer channel (volume, pan) or a track's "
                       "automation and choose MIDI learn, then move the knob, pad or side button.")
        learn.setWordWrap(True)
        learn.setProperty("role", "dim")
        root.addWidget(learn)
        compact(learn, "Acapella Studio control: MIDI learn from a right-click.")

        knobs_title = QLabel("<b>Plug-in knobs learned</b>")
        knobs_title.setToolTip("Right-click a Plugin button > MIDI learn a knob")
        root.addWidget(knobs_title)
        knobs = QHBoxLayout()
        from PySide6.QtWidgets import QListWidget

        self.knobs = QListWidget()
        self.knobs.setMaximumHeight(110)
        self.knobs.setToolTip("Each controller linked to a knob inside a plug-in, per plug-in copy")
        knobs.addWidget(self.knobs, 1)
        self.forget_knob = QPushButton("Forget")
        self.forget_knob.setToolTip("Unlink the selected controller from its plug-in knob")
        self.forget_knob.clicked.connect(self._forget_knob)
        knobs.addWidget(self.forget_knob)
        root.addLayout(knobs)
        if hasattr(studio, "subscribe"):
            def _learned(kind, *_a):
                if kind != "midi-learned":
                    return
                try:
                    self._show_knobs()
                except RuntimeError:            # this panel has been closed and deleted
                    pass
            studio.subscribe(_learned)
            if hasattr(studio, "unsubscribe"):
                # Each opening added a listener for good, and kept the closed panel alive through it.
                self.destroyed.connect(lambda *_a, s=studio, fn=_learned: s.unsubscribe(fn))

        root.addWidget(QLabel("<b>Live</b> (one dot per finger: all five dimensions)"))
        self.touches = TouchView(studio)
        root.addWidget(self.touches)

        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt
        self._timer.stop()                      # no meters to move while nobody sees them
        super().hideEvent(event)

    @staticmethod
    def _head(text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("role", "section")
        return label

    # -- devices -----------------------------------------------------------------
    def refresh(self, names: list[str] | None = None) -> None:
        if names is None:
            names = list(getattr(self.studio, "midi_device_names", []) or [])
        known = list(names) + [d for d in (self.studio.prefs.midi_mappings or {}) if d not in names]
        known += [d for d in getattr(self.studio, "_mpe_decoders", {}) if d and d not in known]
        current = self.device.currentData()
        self.device.blockSignals(True)
        self.device.clear()
        for name in known:
            self.device.addItem(name if name in names else f"{name} (not connected)", name)
        self.device.blockSignals(False)
        if not known:
            self.device.addItem("No MIDI device yet", "")
        index = self.device.findData(current) if current else -1
        self.device.setCurrentIndex(max(0, index))
        self._device_chosen()
        self._show_knobs()

    def _show_knobs(self) -> None:
        from PySide6.QtWidgets import QListWidgetItem

        self.knobs.clear()
        for m in self.studio.plugin_param_mappings():
            channel, _sep, cc = m["cc"].partition(":")
            item = QListWidgetItem(f"CC {cc} (channel {channel})  →  {m['title']}: {m['name'] or m['index']}")
            item.setData(256, (m["instance"], m["cc"]))
            self.knobs.addItem(item)
        if not self.knobs.count():
            self.knobs.addItem("None yet")
        self.forget_knob.setEnabled(any(self.knobs.item(i).data(256) for i in range(self.knobs.count())))

    def _forget_knob(self) -> None:
        item = self.knobs.currentItem()
        data = item.data(256) if item is not None else None
        if data:
            self.studio.forget_plugin_param(*data)
            self._show_knobs()

    def mapping(self) -> mpe.DeviceMapping:
        return self.studio.midi_mapping(self.device.currentData() or "")

    def _device_chosen(self, *_a) -> None:
        name = self.device.currentData() or ""
        self.touches.device = name
        m = self.mapping()
        self._loading = True
        try:
            self.mode_mpe.setChecked(m.mode == "mpe")
            self.mode_single.setChecked(m.mode != "mpe")
            self.member_range.setValue(m.member_bend_range)
            self.master_range.setValue(m.master_bend_range)
            self.curve.setCurrentIndex(max(0, self.curve.findData(m.velocity_curve)))
            self.points.setText(", ".join(f"{int(a)}:{int(b)}" for a, b in m.curve_points))
            for kind, combo in self.routes.items():
                combo.setCurrentIndex(max(0, combo.findData(m.route(kind))))
        finally:
            self._loading = False
        # With no device there is nothing to set up: the controls did nothing at all, silently.
        for w in (self.reset, self.mode_mpe, self.mode_single, self.member_range, self.master_range,
                  self.curve, *self.routes.values()):
            w.setEnabled(bool(name))
        self.points.setEnabled(bool(name) and self.curve.currentData() == "custom")
        self._banner(m)

    def _banner(self, m: mpe.DeviceMapping) -> None:
        name = self.device.currentData() or ""
        if not name:
            self.banner.setText("Connect a MIDI device to set it up.")
        elif m.mode == "mpe":
            self.banner.setText(f"✔ <b>MPE controller</b>: {name} is set up as MPE — Strike, Glide, Slide, "
                                f"Press and Lift are kept for every note you play.")
        elif mpe.is_mpe_device(name):
            self.banner.setText(f"{name} looks like an MPE controller. Choose MPE above to keep each "
                                f"finger's own glide, slide and press.")
        else:
            self.banner.setText(f"{name}: an ordinary keyboard (one channel).")

    def _changed(self, *_a) -> None:
        if self._loading:
            return
        name = self.device.currentData() or ""
        if not name:
            return
        points = []
        for pair in self.points.text().replace(";", ",").split(","):
            if ":" in pair:
                a, _sep, b = pair.partition(":")
                try:
                    points.append((float(a), float(b)))
                except ValueError:
                    pass
        m = mpe.DeviceMapping(
            device=name, mode="mpe" if self.mode_mpe.isChecked() else "single",
            member_bend_range=self.member_range.value(), master_bend_range=self.master_range.value(),
            velocity_curve=self.curve.currentData() or "linear", curve_points=points,
            routes={kind: combo.currentData() for kind, combo in self.routes.items()})
        self.studio.set_midi_mapping(m)
        self.points.setEnabled(self.curve.currentData() == "custom")   # your points: only for Custom
        self._banner(m)

    def _reset(self) -> None:
        name = self.device.currentData() or ""
        if not name:
            return
        self.studio.set_midi_mapping(mpe.preset_for(name))
        self._device_chosen()

    def _tick(self) -> None:
        """Each meter flashes when its kind of message arrives, then fades out."""
        name = self.device.currentData() or ""
        decoder = getattr(self.studio, "_mpe_decoders", {}).get(name)
        now = time.monotonic()
        seen = self.__dict__.setdefault("_seen", {})
        for kind, meter in self.meters.items():
            stamp = decoder.activity.get(kind) if decoder is not None else None
            if stamp is not None and seen.get(kind, (None, 0.0))[0] != stamp:
                seen[kind] = (stamp, now)
            when = seen.get(kind, (None, -1e9))[1]
            meter.setValue(int(max(0.0, 100.0 - (now - when) * 250.0)))
        self.touches.update()
