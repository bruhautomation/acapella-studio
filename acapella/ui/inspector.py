"""Clip inspector: the clip's timing and level. Pitch correction is in the Pitch editor."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.model import Clip, QuantizeMode
from ..core.studio import Studio
from . import theme
from .correction_panel import (  # noqa: F401 - names kept importable from here
    FOLLOW_SONG,
    NOTE_NAMES,
    SCALE_TIPS,
    SONG_KEY_ENTRY,
    TUNE_PRESETS,
)
from .widgets import ParamSlider, ParamToggle

GRID_TIPS = {
    "1/1": "One grid line per bar (whole notes)",
    "1/2": "Two per bar (half notes, minims)",
    "1/4": "One per beat (quarter notes, crotchets)",
    "1/8": "Two per beat (eighth notes, quavers)",
    "1/8T": "Three per beat (eighth-note triplets)",
    "1/16": "Four per beat (sixteenth notes, semiquavers)",
    "1/16T": "Six per beat (sixteenth-note triplets)",
    "1/32": "Eight per beat (32nd notes)",
}


class ClipInspector(QScrollArea):
    """Everything you can do to one clip without opening the pitch editor."""

    changed = Signal()
    openPitchEditor = Signal(str)

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.clip_id = ""
        self._loading = False

        self.setWidgetResizable(True)
        # AlwaysOff meant the value column simply vanished when the dock was
        # squeezed on a small screen: "Strength 0.85" read "0" with no way to
        # reach the rest. A bar only when it is needed costs nothing at the
        # sizes where everything already fits.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setToolTip(
            "Tune and tidy the selected clip: fix its pitch and timing, and set "
            "its level and fades."
        )

        body = QWidget()
        self.setWidget(body)
        root = QVBoxLayout(body)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(7)

        self.title = QLabel("No clip selected")
        self.title.setProperty("role", "title")
        self.title.setToolTip("The part and take this panel is editing")
        root.addWidget(self.title)
        self.subtitle = QLabel("Select a clip in the arrangement.")
        self.subtitle.setProperty("role", "dim")
        self.subtitle.setWordWrap(True)
        root.addWidget(self.subtitle)

        # Pitch correction (the tuning presets, the PITCH group) moved to the Pitch
        # editor's "Auto-tune" slide-out, beside the notes it moves: see
        # ui/correction_panel.py. This panel keeps the clip's timing and level.
        self.pitch_hint = QLabel("Pitch correction is in the Pitch editor (Auto-tune).")
        self.pitch_hint.setProperty("role", "dim")
        self.pitch_hint.setWordWrap(True)
        self.pitch_hint.setToolTip("Open the clip in the Pitch editor (double-click it) and press "
                                   "Auto-tune for the key, speed and presets")
        root.addWidget(self.pitch_hint)

        # -- timing --------------------------------------------------------
        self.time_group = QGroupBox("TIMING")
        self.time_group.setToolTip("Move early or late notes so they land in time")
        timing = QVBoxLayout(self.time_group)
        timing.setSpacing(2)

        self.time_on = ParamToggle("Fix timing", False)
        self.time_on.setToolTip(
            "Quantize: turn timing correction on or off, nudging notes that came in early or late"
        )
        self.time_on.valueChanged.connect(lambda v: self._set_quantize(enabled=v))
        timing.addWidget(self.time_on)

        qmode_row = QHBoxLayout()
        qmode_label = QLabel("Align to")
        qmode_label.setMinimumWidth(104)
        qmode_label.setProperty("role", "dim")
        qmode_label.setToolTip("What note timings are lined up with")
        qmode_row.addWidget(qmode_label)
        self.quant_mode = QComboBox()
        self.quant_mode.addItem("Written part (MIDI)", QuantizeMode.MIDI)
        self.quant_mode.addItem("A rhythmic grid", QuantizeMode.GRID)
        self.quant_mode.addItem("Off", QuantizeMode.OFF)
        self.quant_mode.setToolTip("What note timings are lined up with")
        for index, text in enumerate((
            "Line notes up with where they start in the written part",
            "Line notes up with an even beat grid (choose the grid below)",
            "Don't move anything in time",
        )):
            self.quant_mode.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)
        self.quant_mode.currentIndexChanged.connect(
            # Qt hands the str-Enum back as a plain str, and the DSP compares modes with `is`.
            lambda: self._set_quantize(mode=QuantizeMode(self.quant_mode.currentData()))
        )
        qmode_row.addWidget(self.quant_mode, 1)
        timing.addLayout(qmode_row)
        basic_timing = timing
        timing = self._advanced(basic_timing, "timing")

        grid_row = QHBoxLayout()
        grid_label = QLabel("Grid")
        grid_label.setMinimumWidth(104)
        grid_label.setProperty("role", "dim")
        grid_label.setToolTip(
            "The beat grid used when aligning to \u201cA rhythmic grid\u201d"
        )
        grid_row.addWidget(grid_label)
        self.grid = QComboBox()
        for division, label in ((1, "1/1"), (2, "1/2"), (4, "1/4"), (8, "1/8"),
                                (12, "1/8T"), (16, "1/16"), (24, "1/16T"), (32, "1/32")):
            self.grid.addItem(label, division)
            self.grid.setItemData(
                self.grid.count() - 1, GRID_TIPS.get(label, ""), Qt.ItemDataRole.ToolTipRole
            )
        self.grid.currentIndexChanged.connect(
            lambda: self._set_quantize(grid_division=self.grid.currentData())
        )
        self.grid.setToolTip(
            "How fine the beat grid is when aligning to a grid. 1/4 is one per "
            "beat, 1/8 two per beat; T means triplets"
        )
        grid_row.addWidget(self.grid, 1)
        timing.addLayout(grid_row)

        self.quant_strength = self._slider(basic_timing, "Amount", 0, 1, 0.7, "", 2,
                                           "How firmly notes are pulled into time. "
                                           "0 leaves your groove, 1 snaps them exactly")
        self.quant_strength.valueChanged.connect(lambda v: self._set_quantize(strength=v))
        self._above_advanced(basic_timing, self.quant_strength, self.timing_advanced)

        self.quant_window = self._slider(timing, "Match range", 20, 600, 220, "ms", 0,
                                         "Search window: how far a sung note can be from its "
                                         "written one and still be matched to it")
        self.quant_window.valueChanged.connect(lambda v: self._set_quantize(window_ms=v))

        self.quant_max = self._slider(timing, "Furthest move", 5, 400, 180, "ms", 0,
                                      "Max move: the furthest any note will be moved in time")
        self.quant_max.valueChanged.connect(lambda v: self._set_quantize(max_shift_ms=v))

        self.quant_swing = self._slider(timing, "Swing", -0.5, 0.5, 0.0, "", 2,
                                        "Swing feel: pushes every other grid line "
                                        "late (or early, below zero)")
        self.quant_swing.valueChanged.connect(lambda v: self._set_quantize(swing=v))

        self.align_ends = ParamToggle("Also match note lengths", False)
        self.align_ends.setToolTip(
            "Also move where notes end, so cut-offs line up across the parts"
        )
        self.align_ends.valueChanged.connect(lambda v: self._set_quantize(align_note_ends=v))
        timing.addWidget(self.align_ends)
        root.addWidget(self.time_group)

        # -- level ---------------------------------------------------------
        self.level_group = QGroupBox("CLIP")
        level_group = self.level_group
        level_group.setToolTip("This clip's own volume and fades")
        level = QVBoxLayout(level_group)
        level.setSpacing(2)
        self.gain = self._slider(level, "Clip gain", -36, 12, 0, "dB", 1,
                                 "Make just this clip louder or quieter, before "
                                 "the part's fader")
        self.gain.valueChanged.connect(self._set_gain)
        self.fade_in = self._slider(level, "Fade in", 0, 0.5, 0.005, "s", 3,
                                    "How long the clip takes to fade up from "
                                    "silence at its start, to avoid clicks")
        self.fade_in.valueChanged.connect(lambda v: self._set_clip(fade_in=v))
        self.fade_out = self._slider(level, "Fade out", 0, 0.5, 0.01, "s", 3,
                                     "How long the clip takes to fade to silence "
                                     "at its end, to avoid clicks")
        self.fade_out.valueChanged.connect(lambda v: self._set_clip(fade_out=v))
        # The fades' shapes (the renderer's five curves; the arrangement draws them on the clip).
        from .arrangement import FADE_SHAPE_NAMES, FADE_SHAPE_TIPS

        # One shape a row: side by side they made the group 440 px wide, wider than the Pitch editor's
        # side panel and the Clip panel's dock.
        shapes = QGridLayout()
        shapes.setHorizontalSpacing(8)
        shapes.setVerticalSpacing(2)
        shapes.setColumnStretch(1, 1)
        self.fade_shapes = {}
        for row, (key, label) in enumerate((("in_shape", "In"), ("out_shape", "Out"))):
            caption = QLabel(f"{label} shape")
            caption.setProperty("role", "dim")
            combo = QComboBox()
            for shape, name in FADE_SHAPE_NAMES:
                combo.addItem(name.split(" (")[0], shape)
                combo.setItemData(combo.count() - 1, FADE_SHAPE_TIPS[shape], Qt.ItemDataRole.ToolTipRole)
            combo.setToolTip(f"The curve of the fade-{label.lower()}: equal power for crossfades between "
                             "different sounds, S-curve for long fades")
            combo.currentIndexChanged.connect(lambda _i, k=key, c=combo: self._set_fade_shape(k, c))
            caption.setToolTip(combo.toolTip())
            caption.setMinimumWidth(104)
            shapes.addWidget(caption, row, 0)
            shapes.addWidget(combo, row, 1)
            self.fade_shapes[key] = combo
        level.addLayout(shapes)
        root.addWidget(level_group)

        actions = QHBoxLayout()
        self.editor_button = QPushButton("Open pitch editor")
        self.editor_button.setToolTip(
            "Open this clip in the Pitch tab to fix notes one at a time "
            "(or double-click the clip)"
        )
        self.editor_button.clicked.connect(
            lambda: self.openPitchEditor.emit(self.clip_id)
        )
        actions.addWidget(self.editor_button)
        # The clip's right-click menu (vocal tools, send to sampler, follow tempo, delete...) where it can
        # be seen: the same menu, built by the arrangement's own function (``clip_menu``, set by the window).
        self.clip_menu = None
        self.actions_button = QPushButton("Clip actions")
        self.actions_button.setToolTip("Select a clip first")
        self.actions_button.clicked.connect(self._show_clip_actions)
        actions.addWidget(self.actions_button)
        root.addLayout(actions)

        self.analysis = QLabel("")
        self.analysis.setProperty("role", "dim")
        self.analysis.setWordWrap(True)
        self.analysis.setToolTip("What the app heard in this clip")
        root.addWidget(self.analysis)

        root.addStretch(1)
        # Show the defaults rather than whatever happened to be first in each
        # combo, so an empty inspector reads as sensible instead of arbitrary.
        self.grid.setCurrentIndex(max(0, self.grid.findData(8)))
        # A combo is as wide as its longest item by default ("Nearest note in the key", "Song key (D major)"),
        # which made the panel 356 px wide in a 300 px dock: it scrolled sideways and every slider's value
        # was cut off. Let them shrink with the dock (text elides; the open list still shows it whole).
        for combo in body.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(3)
        self.set_clip("")

    # ------------------------------------------------------------------
    def _set_fade_shape(self, key: str, combo) -> None:
        if getattr(self, "_loading", False) or not self.clip_id:
            return
        self.studio.set_fade_shapes([self.clip_id], **{key: combo.currentData()})
        self.changed.emit()

    def _advanced(self, layout, key: str) -> QVBoxLayout:
        """A folded "Advanced" box under the essentials: the engineer's knobs are there, not in the way."""
        from PySide6.QtWidgets import QToolButton, QWidget

        toggle = QToolButton()
        toggle.setText("Advanced")
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        toggle.setAutoRaise(True)
        toggle.setToolTip("More controls, for fine-tuning")
        box = QWidget()
        inner = QVBoxLayout(box)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(2)
        box.setVisible(False)

        def show(on: bool) -> None:
            box.setVisible(on)
            toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

        toggle.toggled.connect(show)
        layout.addWidget(toggle)
        layout.addWidget(box)
        setattr(self, f"{key}_advanced", toggle)
        return inner

    @staticmethod
    def _above_advanced(layout, widget, toggle) -> None:
        layout.removeWidget(widget)
        layout.insertWidget(layout.indexOf(toggle), widget)

    def _slider(self, layout, label, lo, hi, value, unit, decimals, tip) -> ParamSlider:
        slider = ParamSlider(label, lo, hi, value, unit, decimals)
        if tip:
            slider.setToolTip(tip)
        layout.addWidget(slider)
        return slider

    @property
    def clip(self) -> Clip | None:
        return self.studio.project.clip_by_id(self.clip_id) if self.clip_id else None

    def set_clip(self, clip_id: str) -> None:
        self.clip_id = clip_id
        clip = self.clip
        enabled = clip is not None
        # Everything that edits a clip is greyed together. The preset row and
        # the CLIP group were left live with nothing selected, so dragging
        # "Clip gain" to -9.0 dB moved the readout and changed nothing.
        for group in (self.time_group, self.level_group):
            group.setEnabled(enabled)
        self.editor_button.setEnabled(enabled)
        self.actions_button.setEnabled(enabled)
        self.actions_button.setToolTip(
            "Everything you can do to this clip: vocal tools, send to sampler, follow tempo, fades, delete "
            "(the same menu as right-clicking it)" if enabled else "Select a clip first")

        if clip is None:
            self.title.setText("No clip selected")
            self.subtitle.setText("Select a clip in the arrangement to tune it.")
            self.analysis.setText("")
            return

        project = self.studio.project
        track = project.track_by_id(clip.track_id)
        section = project.section_by_id(clip.section_id)
        name = clip.name or "take"
        # "Lead (recording)", not "Lead · Lead (recording)"
        same = track is not None and name.lower().startswith(track.name.lower())
        self.title.setText(name if same or track is None else f"{track.name} · {name}")
        self.subtitle.setText(
            f"{section.name if section else 'The whole song'} · "
            f"from bar {project.score.tempo_map.beat_to_bar(clip.start_beat)[0] + 1}"
        )
        self._load(clip)
        self._update_analysis(clip)

    def clip_actions_menu(self):
        """The menu the Clip actions button shows, for the clip this panel is on (None with no clip)."""
        from PySide6.QtWidgets import QMenu

        clip = self.clip
        if clip is None or self.clip_menu is None:
            return None
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self.clip_menu(menu, clip)
        return menu

    def _show_clip_actions(self) -> None:
        menu = self.clip_actions_menu()
        if menu is not None:
            menu.exec(self.actions_button.mapToGlobal(self.actions_button.rect().bottomLeft()))
            menu.deleteLater()

    def _load(self, clip: Clip) -> None:
        self._loading = True
        quantize = clip.quantize

        self.time_on.set_value(quantize.enabled)
        index = self.quant_mode.findData(quantize.mode)
        self.quant_mode.setCurrentIndex(max(0, index))
        index = self.grid.findData(quantize.grid_division)
        self.grid.setCurrentIndex(max(0, index))
        self.quant_strength.set_value(quantize.strength)
        self.quant_window.set_value(quantize.window_ms)
        self.quant_max.set_value(quantize.max_shift_ms)
        self.quant_swing.set_value(quantize.swing)
        self.align_ends.set_value(quantize.align_note_ends)

        self.gain.set_value(clip.gain_db)
        self.fade_in.set_value(clip.fade_in)
        self.fade_out.set_value(clip.fade_out)
        for key, attr in (("in_shape", "fade_in_shape"), ("out_shape", "fade_out_shape")):
            combo = self.fade_shapes[key]
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(getattr(clip, attr, "linear"))))
            combo.blockSignals(False)
        self._loading = False

    def _update_analysis(self, clip: Clip) -> None:
        """Report what was heard, without forcing an analysis pass."""
        renderer = self.studio.renderer
        key = renderer._analysis_key(clip)
        cached = renderer._analysis.get(key)
        if cached is None:
            self.analysis.setText("Analysis runs the first time this clip is rendered.")
            return
        notes = getattr(cached, "notes", None)
        if not notes:
            self.analysis.setText("No sung notes were detected in this clip.")
            return
        errors = [abs(n.cents_error) for n in notes]
        self.analysis.setText(
            f"{len(notes)} notes detected · median {sorted(errors)[len(errors) // 2]:.0f} "
            f"cents from the nearest semitone · "
            f"{cached.f0.voiced_fraction() * 100:.0f}% voiced"
        )

    # ------------------------------------------------------------------
    def _set_quantize(self, **changes) -> None:
        if self._loading or not self.clip_id:
            return
        self.studio.set_quantize(self.clip_id, **changes)
        self.changed.emit()

    def _set_clip(self, **changes) -> None:
        clip = self.clip
        if self._loading or clip is None:
            return
        self.studio.session.begin(f"clip {clip.id} {','.join(sorted(changes))}", merge=True)
        for key, value in changes.items():
            setattr(clip, key, value)
        self.studio.session.commit("clip")
        self.studio.invalidate_clip(clip.id)
        self.changed.emit()

    def _set_gain(self, value: float) -> None:
        self._set_clip(gain_db=value)
