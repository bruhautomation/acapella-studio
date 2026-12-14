"""The FX rack: edit the effect chain of a track, a bus or the master."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.model import FxChain, FxSlot
from ..core.studio import Studio
from ..fx import builtins as bi
from ..fx import plugins as vst
from ..fx import presets
from . import theme
from .eq_editor import EqEditor
from .icons import icon
from .widgets import ParamSlider, ToolStrip, report_error, section_label

#: An effect's sliders stop growing here: across a 1920 px window they ran 1,400 px long.
SLOT_MAX_WIDTH = 760
#: As a device chain (left to right, under the editor): each effect this wide, the EQ wider.
DEVICE_WIDTH, EQ_DEVICE_WIDTH = 300, 460

#: Plain-language help for each effect setting, by parameter key. An entry
#: keyed "effect.param" wins over the plain "param" one where they differ.
PARAM_TIPS = {
    "gain_db": "How much louder (or quieter, below zero) this makes the sound",
    "peak_eq.gain_db": "Boost (above zero) or cut (below zero) the sound around this pitch",
    "low_shelf.gain_db": "Boost or cut everything below the frequency: the boom and body",
    "high_shelf.gain_db": "Boost or cut everything above the frequency: the air and sparkle",
    "cutoff_frequency_hz": "The pitch, in hertz, where this filter starts working. "
                           "Low numbers are deep, high numbers are bright",
    "highpass.cutoff_frequency_hz": "Everything deeper than this is removed. Around 80 Hz "
                                    "clears rumble and mic thumps without thinning a voice",
    "lowpass.cutoff_frequency_hz": "Everything brighter than this is removed, softening hiss "
                                   "and harshness",
    "q": "How narrow the change is. Higher numbers touch a small range of pitches; "
         "lower numbers a broad one",
    "threshold_db": "How loud the sound must get before this effect starts working",
    "gate.threshold_db": "Sounds quieter than this are turned down, hiding breaths and "
                         "room noise between phrases",
    "limiter.threshold_db": "The level the sound is not allowed to go over",
    "clipping.threshold_db": "Peaks louder than this are shaved off",
    "ratio": "How strongly it acts once over the threshold. 2:1 is gentle, 10:1 is firm",
    "attack_ms": "How quickly it reacts when the sound gets loud. Slower keeps the "
                 "start of each word punchy",
    "release_ms": "How quickly it lets go once the sound gets quieter again",
    "frequency": "The pitch of the “s” sounds to tame. Around 5000–8000 Hz "
                 "suits most voices",
    "low_freq": "Where the low band ends and the middle band starts",
    "high_freq": "Where the middle band ends and the high band starts",
    "low_threshold_db": "When the low band (the boom) starts being evened out",
    "mid_threshold_db": "When the middle band (the body of the voice) starts being evened out",
    "high_threshold_db": "When the high band (the brightness) starts being evened out",
    "makeup_db": "Turn the result back up after compressing, so it is not quieter overall",
    "ceiling_db": "The absolute loudest the sound can ever be. -1 dB is a safe choice "
                  "for export",
    "lookahead_ms": "How far ahead it looks, to catch sudden peaks smoothly",
    "room_size": "How big the space sounds, from a small room to a large hall",
    "damping": "How quickly the echoes lose their brightness, like a room with soft furnishings",
    "wet_level": "How loud the reverb itself is",
    "dry_level": "How loud the original, untouched sound is",
    "width": "How wide the sound spreads between the speakers. 0 is mono, 1 is full width",
    "width.width": "How wide the sound spreads between the speakers. 0 is mono, "
                   "1 is unchanged, 2 is extra wide",
    "mix": "How much of the effect you hear against the original sound",
    "delay_seconds": "How long before the echo comes back",
    "feedback": "How many times the echo repeats. Higher means more repeats",
    "rate_hz": "How fast the effect sweeps back and forth",
    "depth": "How strong the sweeping movement is",
    "centre_delay_ms": "The basic delay of the doubled voice; small changes shift the character",
    "centre_frequency_hz": "The pitch the sweep is centred on",
    "semitones": "Move the pitch up or down, in semitones (12 is an octave)",
    "drive_db": "How hard the sound is pushed, for warmth or grit",
    "impulse_response": "A recording of a real space whose echo is applied to your voices",
}

PRESET_TIPS = {
    "Preset...": "Pick a ready-made chain below",
    "Clean vocal": "Gentle clean-up: removes rumble and evens out the level",
    "Lead vocal": "Brings a solo voice forward, with a little polish and space",
    "Background stack": "Sits backing voices behind the lead so they blend",
    "Vocal bass": "Firm, steady low end for the bass singer",
    "Vocal percussion": "Punchy and tight, for beatboxing",
    "Choir blend": "Glues the voices on this bus together into one sound",
    "Transparent": "A light touch on the whole mix: safe peaks, no obvious change",
    "Loud": "Makes the whole song louder and more even",
    "Warm": "A softer, rounder finish for the whole mix",
    "Empty": "No effects at all",
}


def param_tip(effect_key: str, param_key: str) -> str:
    return PARAM_TIPS.get(f"{effect_key}.{param_key}") or PARAM_TIPS.get(param_key, "")


class SlotWidget(QFrame):
    """One effect in the chain, with its parameters."""

    #: Emitted *before* the slot is changed, naming the control, so the change
    #: can be an undo step. Editing first and committing after left nothing to
    #: undo to: Ctrl+Z took back the edit before it as well.
    aboutToChange = Signal(str)
    changed = Signal()
    removeRequested = Signal(str)
    moveRequested = Signal(str, int)

    def __init__(self, slot: FxSlot, sample_rate: int = 48000,
                 parent: QWidget | None = None,
                 sources: list[tuple[str, str]] | None = None) -> None:
        super().__init__(parent)
        self.slot = slot
        self.sample_rate = int(sample_rate)
        #: (id, name) of the parts this effect's sidechain can listen to.
        self.sources = list(sources or [])
        self.key: QComboBox | None = None
        self._loading = False
        self.setProperty("role", "card")
        self.setToolTip(
            "One effect in the chain. Sound passes through the effects from top to "
            "bottom; hover a setting to see what it does."
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(7, 5, 7, 6)
        root.setSpacing(3)

        head = QHBoxLayout()
        head.setSpacing(5)

        self.power = QToolButton()
        self.power.setCheckable(True)
        self.power.setChecked(slot.enabled)
        # A drawn power icon (the U+23FB glyph rendered as an empty box in most fonts): bright when the
        # effect is on, faint when it is bypassed.
        self.power.setIcon(icon("power", theme.TEXT_FAINT, active=theme.TEXT))
        self.power.setIconSize(QSize(14, 14))
        self.power.setProperty("role", "icon")
        self.power.setStyleSheet("QToolButton:checked { background: transparent; border-color: transparent; }")
        self.power.setToolTip(
            "Turn this effect on or off, to compare the sound with and without it"
        )
        self.power.toggled.connect(self._toggle_enabled)
        head.addWidget(self.power)

        spec = bi.get(slot.name)
        title = QLabel(spec.label if spec else slot.name)
        title.setToolTip(
            spec.description if spec is not None and spec.description
            else "An effect in this chain. Sound passes through them from top to bottom."
        )
        title.setProperty("role", "title")
        head.addWidget(title, 1)

        if slot.kind == "vst3":
            from .controls import plugin_open_button

            opener = plugin_open_button("Open")
            opener.setToolTip("Open this plug-in's own window; what you change there is saved with the song")
            opener.clicked.connect(self._open_plugin)
            opener.setToolTip("Open this plug-in's own window; what you change there is saved with the song. "
                              "Right-click: MIDI learn its knobs.")

            def _menu(pos, button=opener):
                studio = getattr(self, "studio", None)
                if studio is not None:
                    from .controls import plugin_menu

                    plugin_menu(button, studio, self.slot.id, button.mapToGlobal(pos))
            opener.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            opener.customContextMenuRequested.connect(_menu)
            head.addWidget(opener)
            title.mouseDoubleClickEvent = lambda _e: self._open_plugin()
            badge = QLabel("VST3")
            badge.setToolTip("A plugin installed on your computer, not one built into the app")
            badge.setStyleSheet(
                f"background:{theme.ACCENT_DIM};border-radius:5px;padding:0 6px;"
                f"font-size:9px;color:{theme.TEXT};"
            )
            head.addWidget(badge)

        self.expand = QToolButton()
        self.expand.setCheckable(True)
        self.expand.setChecked(True)
        self.expand.setIcon(icon("chevron-down"))
        self.expand.setProperty("role", "icon")
        self.expand.setStyleSheet("QToolButton:checked { background: transparent; border-color: transparent; }")
        self.expand.setToolTip("Show or hide this effect's settings")
        self.expand.toggled.connect(self._toggle_expanded)
        head.addWidget(self.expand)

        for glyph, delta, tip in (
            ("arrow-up", -1, "Move this effect up, so the sound reaches it earlier"),
            ("arrow-down", 1, "Move this effect down, so the sound reaches it later"),
        ):
            button = QToolButton()
            button.setIcon(icon(glyph, theme.TEXT_DIM))
            button.setProperty("role", "icon")
            button.setToolTip(tip)
            button.clicked.connect(
                lambda _c=False, d=delta: self.moveRequested.emit(self.slot.id, d)
            )
            head.addWidget(button)

        remove = QToolButton()
        remove.setIcon(icon("close", theme.TEXT_DIM))
        remove.setProperty("role", "icon")
        remove.setToolTip("Remove this effect from the chain")
        remove.clicked.connect(lambda: self.removeRequested.emit(self.slot.id))
        head.addWidget(remove)
        root.addLayout(head)

        self.body = QWidget()
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 2, 0, 0)
        body_layout.setSpacing(1)
        self.controls: dict[str, ParamSlider] = {}
        #: Choice parameters (a saturator's character, a reverb's space): button strips.
        self.choices: dict = {}
        self.picture = None

        self.eq_editor: EqEditor | None = None
        if spec is not None and spec.key == "eq":
            # Twenty-four sliders would be a true rendering of an EQ's settings
            # and a useless way to use one. The curve is the instrument.
            self.eq_editor = EqEditor(slot, self.sample_rate)
            self.eq_editor.aboutToChange.connect(lambda: self.aboutToChange.emit("eq"))
            self.eq_editor.changed.connect(self.changed.emit)
            body_layout.addWidget(self.eq_editor)
        elif spec is not None:
            # Knobs over a drawing of what the effect does (ui/knobs.py), not a stack of sliders.
            from .knobs import ChoiceStrip, EffectPicture, Knob, has_picture

            values = spec.sanitise(slot.params)
            self.picture = None
            if has_picture(spec.key):
                self.picture = EffectPicture(spec.key, lambda: spec.sanitise(self.slot.params))
                body_layout.addWidget(self.picture)
            grid = QGridLayout()
            grid.setContentsMargins(0, 2, 0, 0)
            grid.setHorizontalSpacing(2)
            grid.setVerticalSpacing(2)
            column = 0
            for param in spec.params:
                if param.unit == "file":
                    body_layout.addWidget(self._file_row(param.key, str(values.get(param.key, ""))))
                    continue
                tip = param_tip(spec.key, param.key) or spec.description or param.label
                if param.choices:
                    strip = ChoiceStrip(param.label, param.choices, str(values[param.key]))
                    strip.setToolTip(tip)
                    strip.valueChanged.connect(lambda value, key=param.key: self._set_choice(key, value))
                    body_layout.addWidget(strip)
                    self.choices[param.key] = strip
                    continue
                control = Knob(
                    param.label, param.minimum, param.maximum,
                    float(values[param.key]), param.unit,
                    0 if param.unit in ("Hz", "ms") else 2, param.log, default=float(param.default),
                )
                control.setToolTip(tip + "\nDrag up or down (Shift: finer), scroll, or double-click for the default.")
                control.valueChanged.connect(
                    lambda value, key=param.key: self._set_param(key, value)
                )
                grid.addWidget(control, column // 6, column % 6)
                column += 1
                self.controls[param.key] = control
            if column:
                holder = QWidget()
                holder.setLayout(grid)
                body_layout.addWidget(holder)
            if spec.accepts_sidechain:
                body_layout.addWidget(self._key_row(str(values.get(bi.SIDECHAIN_PARAM, ""))))
        elif slot.kind == "vst3":
            note = QLabel("Plugin parameters are edited in the plugin's own window.")
            note.setProperty("role", "dim")
            note.setWordWrap(True)
            body_layout.addWidget(note)

        self.wet = ParamSlider("Mix", 0.0, 1.0, slot.wet, "", 2)
        self.wet.setToolTip(
            "How much of this effect you hear: 0 is the untouched sound, 1 is fully processed"
        )
        self.wet.valueChanged.connect(self._set_wet)
        body_layout.addWidget(self.wet)

        root.addWidget(self.body)

    # ------------------------------------------------------------------
    def rebind(self, slot: FxSlot) -> None:
        """Point at the slot of this id in a freshly restored project.

        An undo replaces every model object, so a widget still holding the old
        FxSlot would be editing something the project has dropped -- the reason
        the whole rack used to be torn down and rebuilt on every "project"
        event. Re-pointing and re-reading costs a fraction of that.
        """
        self.slot = slot
        if self.eq_editor is not None:
            self.eq_editor.rebind(slot)
        self.reload()

    def reload(self) -> None:
        """Re-read the slot's values into the controls, emitting nothing."""
        self._loading = True
        try:
            self.power.setChecked(self.slot.enabled)
            self.wet.set_value(self.slot.wet)
            spec = bi.get(self.slot.name)
            # Not only when there are knobs: an effect with just choices or a file has to follow undo too.
            if spec is not None:
                values = spec.sanitise(self.slot.params)
                for key, control in self.controls.items():
                    control.set_value(float(values[key]))
                for key, strip in self.choices.items():
                    strip.set_value(str(values[key]))
                for key, label in getattr(self, "_file_labels", {}).items():
                    label.setText(Path(str(values.get(key, "") or "")).name or "no file chosen")
                if self.picture is not None:
                    self.picture.update()
            if spec is not None and self.key is not None:
                current = str(spec.sanitise(self.slot.params).get(bi.SIDECHAIN_PARAM, ""))
                self.key.setCurrentIndex(max(0, self.key.findData(current)))
        finally:
            self._loading = False

    def _key_row(self, current: str) -> QWidget:
        """The sidechain: which part this compressor or gate listens to."""
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 2, 0, 0)
        label = QLabel("Sidechain")
        label.setProperty("role", "dim")
        row.addWidget(label)
        self.key = QComboBox()
        self.key.addItem("Its own sound", "")
        for source_id, name in self.sources:
            self.key.addItem(name, source_id)
        if current and self.key.findData(current) < 0:
            self.key.addItem("(a part that is gone)", current)
        self.key.setCurrentIndex(max(0, self.key.findData(current)))
        self.key.setToolTip(
            "Listen to another part instead: duck this under the lead, or open the "
            "gate only when the beat plays. The other part is heard after its effects "
            "and before its fader; when it is muted, it keys nothing."
        )
        self.key.currentIndexChanged.connect(
            lambda _i: self._set_param(bi.SIDECHAIN_PARAM, str(self.key.currentData() or "")))
        row.addWidget(self.key, 1)
        return holder

    def _file_row(self, key: str, current: str) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel(Path(current).name or "no file chosen")
        label.setProperty("role", "dim")
        label.setToolTip(param_tip(self.slot.name, key) or "The file this effect uses")
        row.addWidget(label, 1)
        if not hasattr(self, "_file_labels"):
            self._file_labels = {}
        self._file_labels[key] = label              # reload() re-reads it after an undo
        browse = QPushButton("Choose...")
        browse.setToolTip(
            "Pick a recording of a real room or hall (a WAV, AIFF or FLAC impulse "
            "response) to give your voices that space"
        )

        def pick() -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Choose an impulse response", "", "Audio (*.wav *.aiff *.flac)"
            )
            if path:
                label.setText(Path(path).name)
                self._set_param(key, path)

        browse.clicked.connect(pick)
        row.addWidget(browse)
        return holder

    def _open_plugin(self) -> None:
        """The effect's own window. On the real-time engine it is a window of its own
        in the audio server (move it, keep it open while you work); otherwise an offline
        copy. Either way what changes there is saved into this slot only."""
        import base64

        studio = getattr(self, "studio", None)
        if studio is not None and getattr(studio, "realtime", False):
            why = studio.open_plugin(self.slot.id)
            if why:
                QMessageBox.warning(self, "Plug-in", why)
            return

        from ..fx import plugins as vst

        plugin, error = vst.load_vst3(self.slot.plugin_path, self.slot.name or None)
        if plugin is None:
            plugin, error = vst.load_vst3(self.slot.plugin_path)
        if plugin is None:
            report_error(self, "Plug-in", "The plug-in could not be loaded to open its window.",
                         RuntimeError(error) if error else None,
                         "Check it is still installed, or remove the effect and add it again.")
            return
        if self.slot.plugin_state:
            try:
                vst.set_raw_state(plugin, vst.state_bytes(self.slot.plugin_state))
            except Exception:  # noqa: BLE001
                pass
        try:
            plugin.show_editor()
        except Exception as exc:  # noqa: BLE001
            report_error(self, "Plug-in", "The plug-in's window could not be opened.", exc,
                         "Try again; if it keeps failing, remove the effect and add it again.")
            return
        try:
            state = base64.b64encode(bytes(plugin.raw_state)).decode()
        except Exception:  # noqa: BLE001
            return
        if state != self.slot.plugin_state:
            self.aboutToChange.emit("")
            self.slot.plugin_state = state
            self.changed.emit()

    def _toggle_expanded(self, expanded: bool) -> None:
        self.body.setVisible(expanded)
        self.expand.setIcon(icon("chevron-down" if expanded else "chevron-right"))

    def _toggle_enabled(self, value: bool) -> None:
        if self._loading:
            return
        self.aboutToChange.emit("")
        self.slot.enabled = value
        self.changed.emit()

    def _set_param(self, key: str, value) -> None:
        if self._loading:
            return
        self.aboutToChange.emit(key)
        self.slot.params[key] = value
        if self.picture is not None:
            self.picture.update()
        self.changed.emit()

    def _set_choice(self, key: str, value: str) -> None:
        """A choice; a reverb's Space also sets its knobs to that space's own values."""
        if self._loading:
            return
        self.aboutToChange.emit(key)
        self.slot.params[key] = value
        self.slot.params.update(bi.preset_values(self.slot.name, key, value))
        self.reload()
        self.changed.emit()

    def _set_wet(self, value: float) -> None:
        if self._loading:
            return
        self.aboutToChange.emit("wet")
        self.slot.wet = value
        self.changed.emit()


class FxRack(QWidget):
    """The chain editor. Point it at a track, a bus or the master."""

    changed = Signal()
    #: Its Hide button: the window folds the chain away.
    hideRequested = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None, horizontal: bool = False) -> None:
        super().__init__(parent)
        self.studio = studio
        #: A device chain: the effects side by side, sound flowing left to right.
        self.horizontal = horizontal
        self.target_kind = "master"
        self.target_id = "master"
        #: The slot widgets on screen, in chain order, and what they were built
        #: from. See :meth:`_fingerprint`.
        self._slot_widgets: list[SlotWidget] = []
        self._shown: tuple | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(6)

        # The preset combo and two buttons: 394 px that do not shrink.
        #: Enough for the title, which says whose effects these are.
        head = ToolStrip(least=200, spacing=6)
        self.tools = head
        self.title = QLabel("Master")
        self.title.setToolTip(
            "Whose effects you are editing. Click FX on a channel in the Mixer to "
            "switch to another part, a bus or the master."
        )
        self.title.setProperty("role", "title")
        head.addWidget(self.title)
        head.addStretch(1)

        self.preset = QComboBox()
        self.preset.setMinimumWidth(150)
        self.preset.setToolTip(
            "Start from a ready-made chain of effects. This replaces the effects "
            "below (you can undo it)."
        )
        self.preset.currentTextChanged.connect(self._apply_preset)
        head.addWidget(self.preset)

        add = QPushButton("Add effect")
        add.setToolTip(
            "Add an effect to the end of this chain: EQ, compression, reverb and more. "
            "Hover a name in the list to see what it does."
        )
        add.clicked.connect(self._add_menu)
        head.addWidget(add)
        self.add_button = add

        clear = QPushButton("Clear")
        clear.setToolTip("Remove every effect from this chain (you can undo it)")
        clear.clicked.connect(self._clear)
        head.addWidget(clear)
        # Under the Mixer the chain opens from a strip's FX button and folds away here, so the strips
        # keep their full height the rest of the time.
        self.hide_button = QPushButton("Hide")
        self.hide_button.setToolTip("Fold the effects away; a strip's FX button opens them again")
        self.hide_button.setProperty("role", "ghost")
        self.hide_button.clicked.connect(self.hideRequested.emit)
        self.hide_button.setVisible(horizontal)
        head.addWidget(self.hide_button)
        # Its one row, always: squeezed under the editor it was pressed to half its height.
        head.setFixedHeight(head.sizeHint().height())
        root.addWidget(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.body = QWidget()
        self.list = QHBoxLayout(self.body) if horizontal else QVBoxLayout(self.body)
        self.list.setContentsMargins(0, 0, 4, 0)
        self.list.setSpacing(theme.SPACE_S if horizontal else 5)
        self.list.addStretch(1)
        self.scroll.setWidget(self.body)
        root.addWidget(self.scroll, 1)

        self.warning = QLabel("")
        self.warning.setStyleSheet(f"color:{theme.WARN};")
        self.warning.setWordWrap(True)
        self.warning.setToolTip("Problems loading or running a plugin show up here")
        root.addWidget(self.warning)

        self.set_target("master", "master")

    # ------------------------------------------------------------------
    def chain(self) -> FxChain | None:
        project = self.studio.project
        if self.target_kind == "master":
            return project.master.fx
        if self.target_kind == "bus":
            bus = project.bus_by_id(self.target_id)
            return bus.fx if bus else None
        track = project.track_by_id(self.target_id)
        return track.fx if track else None

    def revalidate(self) -> bool:
        """Fall back to the master when the remembered target has gone.

        After New song or Open, the track id belonged to the project just
        closed, so ``chain()`` was None for good: the title went on naming the
        old part while Add effect, Clear and every preset returned silently.
        Returns True when the target had to be moved.
        """
        if self.chain() is not None:
            return False
        self.set_target("master", "master")
        return True

    def set_target(self, kind: str, target_id: str) -> None:
        self.target_kind = kind
        self.target_id = target_id
        options = self._presets()
        self.title.setText(self._title_text())
        self.preset.blockSignals(True)
        self.preset.clear()
        self.preset.addItem("Preset...")
        self.preset.addItems(list(options))
        for index in range(self.preset.count()):
            tip = PRESET_TIPS.get(self.preset.itemText(index))
            if tip:
                self.preset.setItemData(index, tip, Qt.ItemDataRole.ToolTipRole)
        self.preset.blockSignals(False)
        self.refresh()

    def _presets(self) -> dict:
        """The ready-made chains for what is being edited: a part's, a bus's or the master's."""
        return (presets.MASTER_PRESETS if self.target_kind == "master"
                else presets.BUS_PRESETS if self.target_kind == "bus" else presets.TRACK_PRESETS)

    def _title_text(self) -> str:
        """Whose effects these are, by the name it has now (a part renamed while its effects
        were open kept its old name here)."""
        project = self.studio.project
        if self.target_kind == "master":
            return "Master · effects"
        if self.target_kind == "bus":
            bus = project.bus_by_id(self.target_id)
            return f"{bus.name if bus else 'Bus'} · effects"
        track = project.track_by_id(self.target_id)
        return f"{track.name if track else 'Track'} · effects"

    def _fingerprint(self, chain: FxChain | None) -> tuple:
        """What the rack's *widgets* depend on -- not the values in them.

        Slot ids, names and kinds, the target, and the sample rate the EQ curve
        is drawn at. Everything else (a parameter, the power switch, Mix) is
        re-read in place by :meth:`SlotWidget.rebind`, so a "project" event no
        longer costs a teardown: measured on a 12-part song with a 7-effect
        chain, 26.2 ms became 0.15 ms.
        """
        if chain is None:
            return ()
        return (
            self.target_kind, self.target_id,
            self.studio.project.settings.sample_rate,
            tuple((s.id, s.name, s.kind) for s in chain.slots),
            # The sidechain lists name the parts.
            tuple((t.id, t.name) for t in self.studio.project.tracks),
        )

    def refresh(self) -> None:
        chain = self.chain()
        self.title.setText(self._title_text())
        fingerprint = self._fingerprint(chain)
        if chain is not None and fingerprint and fingerprint == self._shown:
            for widget, slot in zip(self._slot_widgets, chain.slots):
                widget.rebind(slot)
            self._show_plugin_warnings()
            return

        while self.list.count() > 1:
            item = self.list.takeAt(0)
            if item.widget():
                # Hidden at once: until deleteLater runs, a widget out of the layout still paints where
                # it was, over the new rows (the "Sidechain drawn twice" overlap).
                item.widget().hide()
                item.widget().deleteLater()
        self._slot_widgets = []
        self._shown = fingerprint

        if chain is None:
            return
        for slot in chain.slots:
            sources = [(t.id, t.name) for t in self.studio.project.tracks if t.id != self.target_id]
            widget = SlotWidget(slot, self.studio.project.settings.sample_rate, sources=sources)
            widget.studio = self.studio            # its plug-in window goes through the song
            # A control name means a knob or a drag: its run of changes is one
            # undo step. The power switch has none, so each toggle is its own.
            widget.aboutToChange.connect(
                lambda control, slot_id=slot.id: self.studio.session.begin(
                    f"fx {slot_id} {control}", merge=bool(control)
                )
            )
            widget.changed.connect(self._chain_edited)
            widget.removeRequested.connect(self._remove)
            widget.moveRequested.connect(self._move)
            # Never squeezed below its own height (rows were drawn over each other when the
            # scroll area shrank the list to fit), and never wider than a readable slider.
            if self.horizontal:
                widget.setFixedWidth(EQ_DEVICE_WIDTH if widget.eq_editor is not None else DEVICE_WIDTH)
                widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                self.list.insertWidget(self.list.count() - 1, widget, 0, Qt.AlignmentFlag.AlignTop)
            else:
                widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
                widget.setMaximumWidth(SLOT_MAX_WIDTH)
                self.list.insertWidget(self.list.count() - 1, widget)
            self._slot_widgets.append(widget)

        if not chain.slots:
            empty = QLabel("No effects. Add one, or pick a preset.")
            empty.setProperty("role", "dim")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.list.insertWidget(0, empty)

        self._show_plugin_warnings()

    def _show_plugin_warnings(self) -> None:
        warnings = [w for w in self.studio.renderer.warnings if "plugin" in w.lower()]
        track = self.studio.project.track_by_id(self.target_id) if self.target_kind == "track" else None
        if track is not None and getattr(track, "frozen_file", ""):
            # A frozen part plays its frozen audio: changes here were silently not heard.
            warnings.insert(0, f"{track.name} is frozen: it plays a recording of these effects, so "
                               "changes here are not heard until you unfreeze it "
                               "(Tracks > Freeze / unfreeze this track).")
        self.warning.setText("\n".join(warnings))

    def _reveal_last_slot(self) -> None:
        """Scroll the effect just added into view.

        A part imported from MIDI gets a six-effect starter chain and the
        viewport shows about four, so a new effect landed 743 px down a 454 px
        view with the scrollbar still at 0: the panel looked identical and the
        user pressed Add effect again. Queued, because the row has just been
        inserted and has no geometry to scroll to until the layout has run.
        """
        if self._slot_widgets:
            QTimer.singleShot(0, self._scroll_to_end)

    def _scroll_to_end(self) -> None:
        """The new effect is the last one, so the end of the list is where it is.

        The list was rebuilt a moment ago and the scroll area has not yet given
        the body its new height, so the scrollbar still reports no range: both
        nudges are needed before asking it where the end is.
        """
        self.list.activate()
        self.body.adjustSize()
        bar = self.scroll.horizontalScrollBar() if self.horizontal else self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ------------------------------------------------------------------
    def _chain_edited(self) -> None:
        self.studio.session.commit("fx")
        self.studio.request_render("fx changed")
        self.changed.emit()

    def _add_menu(self) -> None:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        for category, specs in bi.by_category().items():
            # Say what is inside: a beginner looking for reverb does not look under "Space".
            submenu = menu.addMenu({"Space": "Reverb && delay", "Colour": "Saturation",
                                    "Modulation": "Chorus && phaser"}.get(category, category))
            submenu.setToolTipsVisible(True)
            for spec in specs:
                action = submenu.addAction(spec.label)
                if spec.description:
                    action.setToolTip(spec.description)
                action.triggered.connect(
                    lambda _c=False, key=spec.key: self._add_builtin(key)
                )
        menu.addSeparator()
        installed = menu.addMenu("VST3 plugins")
        installed.setToolTipsVisible(True)
        # The user's own folders and linked files too, as the instrument picker looks (not deep: this
        # is a menu opening; "Scan for plug-ins" in the instrument picker does the deep search).
        prefs = getattr(self.studio, "prefs", None)
        found = vst.scan(list(getattr(prefs, "vst_folders", []) or []), deep=False,
                         files=list(getattr(prefs, "vst_files", []) or []))
        if not found:
            installed.addAction("None found").setEnabled(False)
        elif len(found) > 400:
            installed.addAction(f"{len(found) - 400} more not listed").setEnabled(False)
        # Sorted by type, one submenu each: effects first (this is an effect chain).
        from ..fx import plugin_library as lib

        instruments = set(getattr(getattr(self.studio, "prefs", None), "vst_instruments", []) or [])
        groups = lib.sort_by_type(found[:400], instruments)
        groups.sort(key=lambda g: lib.group_of(g[0]) == "Instruments")
        for category, plugins in groups:
            label = f"Instruments: {category}" if lib.group_of(category) == "Instruments" else category
            sub = installed.addMenu(label)
            for info in plugins:
                action = sub.addAction(info.name)
                action.setToolTip(info.path)
                action.triggered.connect(
                    lambda _c=False, path=info.path, name=info.name: self._add_vst(path, name)
                )
        browse = menu.addAction("Load a VST3 from disk...")
        browse.triggered.connect(self._browse_vst)
        free = menu.addAction("Free plug-ins...")
        free.setToolTip("Install free effects and instruments with one click, sorted by type")
        free.triggered.connect(self._free_plugins)
        menu.exec(self.cursor().pos())

    def _add_builtin(self, key: str) -> None:
        chain = self.chain()
        spec = bi.get(key)
        if chain is None or spec is None:
            return
        self.studio.session.begin("add effect")
        chain.slots.append(
            FxSlot(kind="builtin", name=key, params=spec.defaults())
        )
        self._chain_edited()
        self.refresh()
        self._reveal_last_slot()

    def _add_vst(self, path: str, name: str) -> None:
        plugin, error = vst.load_vst3(path)
        if plugin is None:
            report_error(self, "Plug-in", "That plug-in could not be loaded.", RuntimeError(error),
                         "It may be 32-bit or damaged: reinstall it, or try another one.")
            return
        chain = self.chain()
        if chain is None:
            return
        self.studio.session.begin("add plugin")
        chain.slots.append(FxSlot(kind="vst3", name=name, plugin_path=path))
        self._chain_edited()
        self.refresh()
        self._reveal_last_slot()

    def _free_plugins(self) -> None:
        from .free_plugins import FreePluginsDialog

        dialog = FreePluginsDialog(self.studio, self)
        dialog.exec()
        dialog.deleteLater()

    def _browse_vst(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a VST3 plugin", "", "VST3 (*.vst3)"
        )
        if path:
            self._add_vst(path, Path(path).stem)       # the dialog gives "/" paths: rsplit("\\") kept them whole

    def _remove(self, slot_id: str) -> None:
        chain = self.chain()
        if chain is None:
            return
        self.studio.session.begin("remove effect")
        chain.slots = [s for s in chain.slots if s.id != slot_id]
        self._drop_lanes({slot_id})
        self._chain_edited()
        self.refresh()

    def _drop_lanes(self, slot_ids: set) -> None:
        """A removed effect's automation goes with it, inside the same undo step. Its lane was
        listed nowhere any more (the A menu lists the effects in the chain), so the points could
        not be cleared, and a lane on show went on drawing a parameter of an effect that was gone."""
        if self.target_kind != "track" or not slot_ids:
            return
        track = self.studio.project.track_by_id(self.target_id)
        if track is None or not track.automation:
            return

        def gone(key: str) -> bool:
            parts = key.split(":")
            return len(parts) >= 3 and parts[0] in ("fx", "plugin") and parts[1] in slot_ids

        for key in [k for k in track.automation if gone(k)]:
            track.automation.pop(key, None)
        if gone(getattr(track, "automation_view", "") or ""):
            track.automation_view = ""

    def _move(self, slot_id: str, delta: int) -> None:
        chain = self.chain()
        if chain is None:
            return
        index = next((i for i, s in enumerate(chain.slots) if s.id == slot_id), -1)
        target = index + delta
        if index < 0 or not (0 <= target < len(chain.slots)):
            return
        self.studio.session.begin("reorder effects")
        chain.slots[index], chain.slots[target] = chain.slots[target], chain.slots[index]
        self._chain_edited()
        self.refresh()

    def _clear(self) -> None:
        chain = self.chain()
        if chain is None or not chain.slots:
            return
        self.studio.session.begin("clear effects")
        self._drop_lanes({s.id for s in chain.slots})
        chain.slots.clear()
        self._chain_edited()
        self.refresh()

    def _apply_preset(self, name: str) -> None:
        if name in ("", "Preset..."):
            return
        factory = self._presets().get(name)
        if factory is None:
            return
        project = self.studio.project
        self.studio.session.begin("fx preset")
        old = self.chain()
        if old is not None:
            self._drop_lanes({s.id for s in old.slots})
        new_chain = factory()
        if self.target_kind == "master":
            project.master.fx = new_chain
        elif self.target_kind == "bus":
            bus = project.bus_by_id(self.target_id)
            if bus:
                bus.fx = new_chain
        else:
            track = project.track_by_id(self.target_id)
            if track:
                track.fx = new_chain
        self._chain_edited()
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(0)
        self.preset.blockSignals(False)
        self.refresh()
