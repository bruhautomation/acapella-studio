"""The mixer: a channel strip per track, per bus, and the master."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.studio import Studio
from . import theme
from .controls import BIG_VFADER_STYLE, PAN_STYLE, plugin_open_button
from .widgets import LevelMeter

STRIP_WIDTH = 100     # room for a fader you can grab and comfortable M / S


class ChannelStrip(QFrame):
    """One mixer channel. Works for a track, a bus or the master."""

    fxRequested = Signal(str, str)       # kind, id
    #: A structural change -- mute, solo, where this channel's sound goes --
    #: which other panels do show, so the window refreshes them.
    changed = Signal()
    #: A notch of a continuous control: fader, pan, MIDI/SUNG blend. Nothing
    #: outside this strip and the transport's SOURCE slider shows these values,
    #: and a drag emits one per notch -- refreshing the arrangement, the
    #: workflow board, the section list, every strip and the takes table for
    #: each of them cost 12-18 ms a notch, so the fader could not keep up.
    levelsChanged = Signal()

    def __init__(self, studio: Studio, kind: str, target_id: str,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.kind = kind
        self.target_id = target_id
        self._loading = False

        self.setFixedWidth(STRIP_WIDTH)
        self.setStyleSheet(
            f"ChannelStrip{{background:{theme.BG};border:1px solid {theme.LINE_SOFT};"
            f"border-radius:4px;}}"
        )
        self.setToolTip(
            "A mixer channel: set how loud this is, where it sits left to right, "
            "and which effects it goes through."
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(5, 5, 5, 5)
        root.setSpacing(4)

        self.stripe = QWidget()
        self.stripe.setFixedHeight(3)
        root.addWidget(self.stripe)

        self.name = QLabel()
        self.name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name.setWordWrap(True)
        self.name.setFixedHeight(30)
        self.name.setStyleSheet(f"font-size:10px;font-weight:600;color:{theme.TEXT};")
        self.name.setToolTip("The part, bus or master this channel controls")
        root.addWidget(self.name)

        top = QHBoxLayout()
        top.setSpacing(3)
        self.fx = QPushButton("FX")
        self.fx.setFixedHeight(20)
        self.fx.setToolTip(
            "Open this channel's effects (EQ, compression, reverb and so on) in the "
            "Effects tab"
        )
        self.fx.clicked.connect(lambda: self.fxRequested.emit(self.kind, self.target_id))
        top.addWidget(self.fx)
        self.sends = QPushButton("SEND")
        self.sends.setFixedHeight(20)
        self.sends.setToolTip(
            "Sends: feed some of this track into a shared reverb or delay (a return "
            "bus), on top of where its output goes"
        )
        self.sends.clicked.connect(self._edit_sends)
        self.sends.setVisible(kind == "track")
        # A VST instrument's own window, from its channel.
        self.plugin = plugin_open_button()
        from .controls import attach_plugin_menu

        def _instance():
            track = self.studio.project.track_by_id(self.target_id)
            inst = getattr(track, "instrument", None)
            return (inst.id or f"inst-{track.id}") if inst is not None else ""
        attach_plugin_menu(self.plugin, studio, _instance)
        self.plugin.setToolTip("Open this instrument's own window (its knobs and sounds); "
                               "changes are saved with the song")
        self.plugin.clicked.connect(self._open_plugin)
        self.plugin.setVisible(False)
        for b in (self.fx, self.sends):
            b.setProperty("role", "tiny")       # two to a strip: the default padding clipped them
        top.addWidget(self.sends)
        root.addLayout(top)
        root.addWidget(self.plugin)

        pan_label = QLabel("PAN")
        pan_label.setProperty("role", "section")
        pan_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pan_label.setToolTip("Pan: where this sits between the left and right speakers")
        root.addWidget(pan_label)
        self.pan_label = pan_label
        self.pan = QSlider(Qt.Orientation.Horizontal)
        self.pan.setRange(-100, 100)
        self.pan.setFixedHeight(22)
        self.pan.setStyleSheet(PAN_STYLE)
        self.pan.setToolTip(
            "Pan: slide left or right to place this between the speakers. "
            "The middle is centre."
        )
        self.pan.valueChanged.connect(self._set_pan)
        root.addWidget(self.pan)

        self.blend_label = QLabel("NOTES ↔ SUNG")
        self.blend_label.setProperty("role", "section")
        self.blend_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.blend_label.setToolTip(
            "How much of this track is its written notes (played by the guide sound) and how much is "
            "your recording. Right: only what you sang"
        )
        root.addWidget(self.blend_label)
        self.blend = QSlider(Qt.Orientation.Horizontal)
        self.blend.setRange(0, 100)
        self.blend.setToolTip(
            "Crossfade this track between its written notes and what you have "
            "recorded over it. Right is the recording alone; drag left to bring "
            "the written notes back. Works while the guide tones are on (Guide, in "
            "the transport bar or its ⋯ menu); an export always has the recording alone."
        )
        self.blend.valueChanged.connect(self._set_blend)
        root.addWidget(self.blend)

        middle = QHBoxLayout()
        middle.setSpacing(4)
        self.fader = QSlider(Qt.Orientation.Vertical)
        self.fader.setRange(-600, 120)
        self.fader.setToolTip(
            "Volume fader: drag up to make this louder, down to make it quieter. "
            "The number below shows the change in decibels."
        )
        self.fader.setMinimumHeight(110)
        self.fader.setMinimumWidth(30)
        self.fader.setStyleSheet(BIG_VFADER_STYLE)
        self.fader.valueChanged.connect(self._set_gain)
        middle.addWidget(self.fader, 1)
        self.meter = LevelMeter(2)
        self.meter.setFixedWidth(16)
        self.meter.setToolTip(
            "How loud this channel is while playing. Red at the top means it is too "
            "loud and may distort; click to clear it."
        )
        middle.addWidget(self.meter)
        root.addLayout(middle)

        self.readout = QLabel("+0.0 dB")
        self.readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.readout.setFont(theme.mono_font(9))
        self.readout.setStyleSheet(f"color:{theme.TEXT};")
        self.readout.setToolTip(
            "The fader setting, in decibels. 0.0 is unchanged; minus numbers are quieter"
        )
        root.addWidget(self.readout)

        buttons = QHBoxLayout()
        buttons.setSpacing(3)
        self.mute = self._small("M", theme.WARN)
        self.mute.setToolTip("Mute: silence this channel")
        self.mute.toggled.connect(self._set_mute)
        buttons.addWidget(self.mute)
        self.solo = self._small("S", theme.ACCENT)
        self.solo.setToolTip("Solo: hear only this channel (and any other soloed ones)")
        self.solo.toggled.connect(self._set_solo)
        buttons.addWidget(self.solo)
        root.addLayout(buttons)

        self.output = QComboBox()
        self.output.setFixedHeight(20)
        self.output.setToolTip(
            "Where this channel's sound goes next: straight to the master, or into "
            "a bus that groups several parts together"
        )
        self.output.currentIndexChanged.connect(self._set_output)
        root.addWidget(self.output)

        # Double-click a fader for 0 dB, the pan for centre, as on the track headers.
        for control in (self.fader, self.pan):
            control.installEventFilter(self)

        # Rows a channel may not have (the MIDI/SUNG blend, an instrument's Plugin button, the
        # master's pan, mute and output) keep their room when hidden, so every fader is the same
        # length and a dB sits at the same height on every strip. Collapsing them made a lead at
        # 0 dB look lower than a part beside it at -3 dB.
        for widget in (self.pan_label, self.pan, self.blend_label, self.blend, self.mute, self.output):
            self._keep_room(widget, True)

        self.refresh()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        from PySide6.QtCore import QEvent

        if event.type() == QEvent.Type.MouseButtonDblClick and obj in (self.fader, self.pan):
            if obj.isEnabled():
                obj.setValue(0)
            return True
        return super().eventFilter(obj, event)

    # -- MIDI learn -------------------------------------------------------------
    def _midi_target(self, param: str) -> str:
        if self.kind == "master":
            return "master:gain"
        return f"{'bus' if self.kind == 'bus' else 'track'}:{self.target_id}:{param}"

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        remove_bus = rename_bus = bounce_bus = None
        if self.kind == "bus":
            rename_bus = menu.addAction("Rename this bus...")
            bounce_bus = menu.addAction("Bounce this bus in place")
            bounce_bus.setToolTip("Record what this bus plays to a new audio track, and mute the bus")
            remove_bus = menu.addAction("Remove this bus")
            menu.addSeparator()
        learn_gain = menu.addAction("MIDI learn: volume (move a fader or knob next)")
        learn_pan = None
        if self.kind != "master":
            learn_pan = menu.addAction("MIDI learn: pan")
        mapped = [k for k, v in self.studio.prefs.midi_map.items()
                  if v in (self._midi_target("gain"), self._midi_target("pan"))]
        forget = menu.addAction(f"Forget MIDI controls ({len(mapped)})")
        forget.setEnabled(bool(mapped))
        if not getattr(self.studio, "realtime", False):
            for action in (learn_gain, learn_pan):
                if action is not None:
                    action.setEnabled(False)
                    action.setToolTip("MIDI controllers need the real-time engine")
            menu.addAction("(MIDI controllers need the real-time engine)").setEnabled(False)
        chosen = menu.exec(event.globalPos())
        if rename_bus is not None and chosen is rename_bus:
            self._rename_bus()
            return
        if bounce_bus is not None and chosen is bounce_bus:
            self._bounce_bus()
            return
        if remove_bus is not None and chosen is remove_bus:
            self.studio.remove_bus(self.target_id)
            self.changed.emit()
            return
        if chosen is learn_gain:
            self.studio.midi_learn(self._midi_target("gain"))
        elif learn_pan is not None and chosen is learn_pan:
            self.studio.midi_learn(self._midi_target("pan"))
        elif chosen is forget:
            self.studio.forget_midi(self._midi_target("gain"))
            self.studio.forget_midi(self._midi_target("pan"))

    @staticmethod
    def _keep_room(widget: QWidget, keep: bool) -> None:
        policy = widget.sizePolicy()
        policy.setRetainSizeWhenHidden(keep)
        widget.setSizePolicy(policy)

    def reserve_plugin_row(self, keep: bool) -> None:
        """Keep the Plugin button's row on a strip without one, while some strip has one (a VST
        instrument part): the faders stay level. Without any, nobody gives up the room."""
        self._keep_room(self.plugin, keep)

    def _rename_bus(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        bus = self.studio.project.bus_by_id(self.target_id)
        if bus is None:
            return
        name, ok = QInputDialog.getText(self, "Rename bus", "Name:", text=bus.name)
        if ok and self.studio.rename_bus(self.target_id, name):
            self.changed.emit()

    def _bounce_bus(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        if self.studio.session.folder is None:
            QMessageBox.information(self, "Bounce", "Save the song first: bouncing writes an audio file "
                                                    "into its folder.")
            return
        if self.studio.bounce_to_track(self.target_id) is None:
            QMessageBox.information(self, "Bounce", "Nothing plays through this bus yet, so there is "
                                                    "nothing to bounce.")
            return
        self.changed.emit()

    def _small(self, text: str, colour: str) -> QPushButton:
        button = QPushButton(text)
        button.setCheckable(True)
        button.setFixedHeight(26)
        button.setStyleSheet(
            f"QPushButton{{background:{theme.BG_RAISED};border:1px solid {theme.LINE};"
            f"border-radius:4px;font-size:11px;font-weight:800;color:{theme.TEXT_DIM};}}"
            f"QPushButton:hover{{border-color:{colour};}}"
            f"QPushButton:checked{{background:{colour};color:#10131a;}}"
        )
        return button

    # ------------------------------------------------------------------
    def _target(self):
        project = self.studio.project
        if self.kind == "track":
            return project.track_by_id(self.target_id)
        if self.kind == "bus":
            return project.bus_by_id(self.target_id)
        return project.master

    def refresh(self) -> None:
        target = self._target()
        if target is None:
            return
        self._loading = True
        project = self.studio.project

        if self.kind == "master":
            self.name.setText("MASTER")
            self.stripe.setStyleSheet(f"background:{theme.ACCENT};")
            # The master has no pan: a greyed-out slider read as a broken control.
            self.pan.setVisible(False)
            self.pan_label.setVisible(False)
            self.blend.setVisible(False)
            self.blend_label.setVisible(False)
            self.mute.setVisible(False)
            self.solo.setVisible(False)
            self.output.setVisible(False)
            self.fader.setValue(int(round(project.master.gain_db * 10)))
            self.readout.setText(f"{project.master.gain_db:+.1f} dB")
        else:
            self.name.setText(target.name)
            if self.kind == "bus":
                self.name.setToolTip(f"{target.name}: a bus. Right-click to rename, bounce or remove it.")
            colour = getattr(target, "color", theme.ACCENT)
            self.stripe.setStyleSheet(f"background:{colour};")
            # round, not truncate: 0.29 * 100 is 28.999999999999996, so int()
            # sent six of the 201 pan positions back a notch on the next
            # refresh while the model kept the value the user chose.
            self.pan.setValue(int(round(target.pan * 100)))
            is_track = self.kind == "track"
            # The MIDI/SUNG crossfade is between a sung part's notes and its recording:
            # an instrument or a beat track has nothing to blend.
            sung = is_track and getattr(target, "kind", "voice") == "voice"
            # ...and only once the part has written notes: on a plain vocal track the slider moved
            # and nothing changed, which read as a broken control.
            part = project.part_for_track(target) if sung else None
            sung = sung and part is not None and bool(part.notes)
            self.blend.setVisible(sung)
            self.blend_label.setVisible(sung)
            if is_track:
                self.blend.setValue(int(round(target.source_blend * 100)))
            self.mute.setChecked(target.mute)
            self.solo.setChecked(getattr(target, "solo", False))
            self.solo.setVisible(self.kind == "track")
            self.fader.setValue(int(round(target.gain_db * 10)))
            self.readout.setText(f"{target.gain_db:+.1f} dB")
            inst = getattr(target, "instrument", None)
            is_vst = (is_track and getattr(target, "kind", "voice") == "instrument" and inst is not None
                      and inst.kind == "vst3" and bool(inst.plugin_path))
            self.plugin.setVisible(is_vst)
            if is_vst:
                from pathlib import Path as _P

                name = inst.plugin_name or _P(inst.plugin_path).stem
                # The plug icon already says what it is (plugin_open_button): no glyphs beside it.
                self.plugin.setText(name[:11])
                self.plugin.setToolTip(f"Open {name}'s own window (its knobs and sounds); "
                                       "changes are saved with the song")
            if is_track:
                live = [s for s in getattr(target, "sends", []) if s.enabled]
                self.sends.setText(f"SEND {len(live)}" if live else "SEND")

            # A bus can go into another bus, but never into one that already
            # leads back to it (A -> B -> A): that loop has no order to sum in.
            self.output.setVisible(True)
            self.output.clear()
            self.output.addItem("Master", "master")
            for bus in project.buses:
                if self.kind == "bus" and self._loops_back(bus.id):
                    continue
                self.output.addItem(bus.name, bus.id)
            index = self.output.findData(target.output)
            self.output.setCurrentIndex(max(0, index))

        self._loading = False

    def update_meter(self, level: float) -> None:
        self.meter.set_levels([level, level])

    # ------------------------------------------------------------------
    def _edit(self, apply, control: str = "") -> None:
        """One change from this strip. ``control`` names a continuous control,
        whose drag is merged into a single undo step -- and whose value only
        this strip and the transport show, so it announces itself on the
        lighter :attr:`levelsChanged` instead of :attr:`changed`."""
        if self._loading:
            return
        target = self._target()
        if target is None:
            return
        label = f"mixer {getattr(target, 'id', '')} {control}"
        self.studio.session.begin(label, merge=bool(control))
        apply(target)
        self.studio.session.commit("mixer")
        self.studio.request_render("mixer")
        (self.levelsChanged if control else self.changed).emit()

    def _set_gain(self, value: int) -> None:
        self.readout.setText(f"{value / 10.0:+.1f} dB")
        self._edit(lambda t: setattr(t, "gain_db", value / 10.0), "gain")

    def _set_pan(self, value: int) -> None:
        self._edit(lambda t: setattr(t, "pan", value / 100.0), "pan")

    def _set_blend(self, value: int) -> None:
        if self._loading or self.kind != "track":
            return
        self.studio.set_source_blend(value / 100.0, self.target_id)
        self.levelsChanged.emit()

    def _set_mute(self, value: bool) -> None:
        self._edit(lambda t: setattr(t, "mute", value))

    def _set_solo(self, value: bool) -> None:
        self._edit(lambda t: setattr(t, "solo", value))

    def _open_plugin(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        why = self.studio.open_plugin_window(self.target_id)
        if why:
            QMessageBox.information(self, "Instrument window", why)

    def _edit_sends(self) -> None:
        dialog = SendsDialog(self.studio, self.target_id, self)
        dialog.exec()
        self.refresh()
        self.changed.emit()

    def _loops_back(self, target_id: str) -> bool:
        """Would routing this bus into ``target_id`` make a loop? True when the
        target is this bus, or its outputs lead back here."""
        project = self.studio.project
        seen: set[str] = set()
        node = target_id
        while node and node not in seen:
            if node == self.target_id:
                return True
            seen.add(node)
            bus = project.bus_by_id(node)
            node = bus.output if bus is not None else ""
        return False

    def _set_output(self, _index: int) -> None:
        target_output = self.output.currentData()
        if not target_output:
            return
        if self.kind == "bus" and target_output != "master" and self._loops_back(target_output):
            # Not offered by refresh(), but the routes can change underneath an
            # open list: put the choice back rather than store a loop.
            self.refresh()
            return
        self._edit(lambda t: setattr(t, "output", target_output))


class SendsDialog(QDialog):
    """A track's sends: how much of it goes to each bus, and from before or after
    its fader. Every change is live (and undoable), as on the strip itself."""

    def __init__(self, studio: Studio, track_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.track_id = track_id
        track = studio.project.track_by_id(track_id)
        self.setWindowTitle(f"Sends - {track.name if track else ''}")
        self.setMinimumWidth(440)
        root = QVBoxLayout(self)
        intro = QLabel(
            "Send some of this track to a bus, usually a shared reverb or delay. "
            "<b>Pre</b> sends from before the fader, so the send stays the same when "
            "you turn the part down."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(8)
        root.addLayout(self.grid)
        add = QHBoxLayout()
        for kind in ("Reverb", "Delay"):
            button = QPushButton(f"New {kind.lower()} return")
            button.setToolTip(f"Add a bus with a fully wet {kind.lower()} and send this track to it")
            button.clicked.connect(lambda _=False, k=kind: self._new_return(k))
            add.addWidget(button)
        add.addStretch(1)
        root.addLayout(add)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setToolTip('Close this window')
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        root.addWidget(buttons)
        self.rows: dict[str, tuple] = {}
        self._build()

    def _build(self) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                # Hidden at once: until deleteLater runs, a row out of the layout still paints
                # where it was (a stray "Pre" button over the text after "New reverb return").
                item.widget().hide()
                item.widget().deleteLater()
        self.rows.clear()
        project = self.studio.project
        track = project.track_by_id(self.track_id)
        if not project.buses:
            note = QLabel("No buses yet: add a return below.")
            note.setStyleSheet(f"color:{theme.TEXT_DIM};")
            self.grid.addWidget(note, 0, 0, 1, 4)
            return
        for row, bus in enumerate(project.buses):
            send = next((s for s in track.sends if s.target == bus.id), None)
            on = QCheckBox(bus.name)
            on.setChecked(send is not None and send.enabled)
            on.setToolTip(f"Send this track to {bus.name}")
            level = QSlider(Qt.Orientation.Horizontal)
            level.setRange(-600, 60)
            level.setValue(int(round((send.level_db if send else -6.0) * 10)))
            level.setToolTip("How much of the part goes to the bus, in decibels")
            readout = QLabel(f"{level.value() / 10:+.1f} dB")
            readout.setFont(theme.mono_font(8))
            readout.setMinimumWidth(60)
            pre = QPushButton("Pre")
            pre.setCheckable(True)
            pre.setChecked(bool(send and send.pre_fader))
            pre.setFixedWidth(44)
            pre.setToolTip("Pre-fader: send from before this track's fader and pan")
            for w in (level, readout, pre):
                w.setEnabled(on.isChecked())
            on.toggled.connect(lambda v, b=bus.id: self._toggle(b, v))
            level.valueChanged.connect(lambda v, b=bus.id: self._level(b, v))
            pre.toggled.connect(lambda v, b=bus.id: self._pre(b, v))
            self.grid.addWidget(on, row, 0)
            self.grid.addWidget(level, row, 1)
            self.grid.addWidget(readout, row, 2)
            self.grid.addWidget(pre, row, 3)
            self.rows[bus.id] = (on, level, readout, pre)
        self.grid.setColumnStretch(1, 1)

    def _toggle(self, bus_id: str, on: bool) -> None:
        _box, level, readout, pre = self.rows[bus_id]
        for w in (level, readout, pre):
            w.setEnabled(on)
        self.studio.set_send(self.track_id, bus_id, enabled=on, level_db=level.value() / 10.0,
                             pre_fader=pre.isChecked())

    def _level(self, bus_id: str, value: int) -> None:
        self.rows[bus_id][2].setText(f"{value / 10:+.1f} dB")
        self.studio.set_send(self.track_id, bus_id, level_db=value / 10.0, merge=True)

    def _pre(self, bus_id: str, value: bool) -> None:
        self.studio.set_send(self.track_id, bus_id, pre_fader=value)

    def _new_return(self, kind: str) -> None:
        bus = self.studio.add_return(kind)
        self.studio.set_send(self.track_id, bus.id, level_db=-6.0)
        self._build()


class MixerView(QScrollArea):
    fxRequested = Signal(str, str)
    changed = Signal()
    #: A fader, pan or blend notch from one of the strips. See
    #: :attr:`ChannelStrip.levelsChanged`.
    levelsChanged = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        # As needed, not off: off, a short tab area simply cut the bottom of every strip away
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self.body = QWidget()
        self.row = QHBoxLayout(self.body)
        self.row.setContentsMargins(8, 8, 8, 8)
        self.row.setSpacing(6)
        self.setWidget(self.body)
        self.setToolTip(
            "The mixer: one channel per track, then any buses, then the master that "
            "everything ends up in."
        )
        self.strips: dict[str, ChannelStrip] = {}
        self.rebuild()

    def rebuild(self) -> None:
        while self.row.count():
            item = self.row.takeAt(0)
            if item.widget():
                item.widget().hide()            # or it paints where it was until deleteLater runs
                item.widget().deleteLater()
        self.strips.clear()

        project = self.studio.project
        for track in project.tracks:
            self._add("track", track.id)
        if project.buses:
            self.row.addWidget(self._divider())
        for bus in project.buses:
            self._add("bus", bus.id)
        self.row.addWidget(self._add_bus_button())
        self.row.addWidget(self._divider())
        self._add("master", "master")
        # Loudness of the master as streaming services measure it (LUFS, true peak).
        from .loudness import LoudnessPanel

        self.loudness = LoudnessPanel(self.studio)
        side = QWidget()
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(theme.SPACE_S)
        column.addWidget(self.loudness)
        # How loud everyone else is while you rehearse or record a part (it was on the workflow board).
        self.others = OthersLevel(self.studio)
        column.addWidget(self.others)
        column.addStretch(1)
        self.row.addWidget(side, 0, Qt.AlignmentFlag.AlignTop)
        self.row.addStretch(1)
        self._level_faders()

    def _level_faders(self) -> None:
        """Every fader the same length: see :meth:`ChannelStrip.reserve_plugin_row`."""
        project = self.studio.project
        any_plugin = any(
            getattr(t, "kind", "voice") == "instrument" and getattr(t, "instrument", None) is not None
            and t.instrument.kind == "vst3" and bool(t.instrument.plugin_path)
            for t in project.tracks)
        for strip in self.strips.values():
            strip.reserve_plugin_row(any_plugin)

    def _add(self, kind: str, target_id: str) -> None:
        strip = ChannelStrip(self.studio, kind, target_id)
        strip.fxRequested.connect(self.fxRequested.emit)
        strip.changed.connect(self.changed.emit)
        strip.levelsChanged.connect(self.levelsChanged.emit)
        self.row.addWidget(strip)
        self.strips[target_id] = strip

    def _add_bus_button(self) -> QWidget:
        button = QToolButton()
        button.setText("+ Bus")
        button.setToolTip(
            "Add a bus: a shared reverb or delay return that parts send to, or an "
            "empty bus to group parts through"
        )
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        # Qt's menu arrow was drawn over the "s" of "Bus": the + already says it opens choices.
        button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }"
                             "QToolButton { padding: 4px 10px; }")
        menu = QMenu(button)
        for label, kind in (("Reverb return", "Reverb"), ("Delay return", "Delay"),
                            ("Empty bus", "Empty")):
            menu.addAction(label, lambda k=kind: self._add_return(k))
        button.setMenu(menu)
        return button

    def _add_return(self, kind: str) -> None:
        if kind == "Empty":
            self.studio.add_bus("Bus")
            self.studio.emit("project")
        else:
            self.studio.add_return(kind)
        self.rebuild()
        self.changed.emit()

    def _divider(self) -> QWidget:
        line = QFrame()
        line.setFixedWidth(1)
        line.setStyleSheet(f"background:{theme.LINE};")
        return line

    def refresh(self) -> None:
        expected = (
            {t.id for t in self.studio.project.tracks}
            | {b.id for b in self.studio.project.buses}
            | {"master"}
        )
        if expected != set(self.strips):
            self.rebuild()
            return
        for strip in self.strips.values():
            strip.refresh()
        self._level_faders()
        others = getattr(self, "others", None)
        if others is not None:
            others.refresh()

    def update_meters(self) -> None:
        result = self.studio.render_state.last_result
        if result is None:
            return
        frame = self.studio.engine.position
        playing = self.studio.engine.state.value != "stopped"
        for key, strip in self.strips.items():
            strip.update_meter(result.level_at(key, frame) if playing else 0.0)
        loudness = getattr(self, "loudness", None)
        if loudness is not None and loudness.isVisible():
            loudness.update_at(frame, playing)


class OthersLevel(QFrame):
    """OTHER TRACKS: how loud the parts you are not recording are while you rehearse or record one.
    Monitoring only: it never reaches an export."""

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setProperty("role", "card")
        tip = ("While you rehearse or record one track, how loud everyone else is. All the way down is just "
               "you and the click; all the way up is the full mix. Only what you hear, never an export.")
        self.setToolTip(tip)
        root = QVBoxLayout(self)
        root.setContentsMargins(theme.SPACE_S, theme.SPACE_XS, theme.SPACE_S, theme.SPACE_XS)
        root.setSpacing(2)
        caption = QLabel("OTHER TRACKS WHILE RECORDING")
        caption.setProperty("role", "group-caption")
        caption.setToolTip(tip)
        root.addWidget(caption)
        row = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setToolTip(tip)
        self.value = QLabel("100%")
        self.value.setProperty("role", "dim")
        self.value.setMinimumWidth(36)
        self.value.setToolTip(tip)
        row.addWidget(self.slider, 1)
        row.addWidget(self.value)
        root.addLayout(row)
        self.refresh()
        self.slider.valueChanged.connect(self._changed)

    def refresh(self) -> None:
        level = int(round(float(getattr(self.studio.project.settings, "others_level", 1.0)) * 100))
        self.slider.blockSignals(True)
        self.slider.setValue(level)
        self.slider.blockSignals(False)
        self.value.setText(f"{level}%")

    def _changed(self, value: int) -> None:
        self.value.setText(f"{value}%")
        self.studio.set_others_level(value / 100.0)
