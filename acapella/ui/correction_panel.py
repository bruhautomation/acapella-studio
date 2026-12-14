"""Pitch correction for one clip: the auto-tune controls, in the Pitch editor.

These lived in the right-hand Clip panel, away from the notes they move. They
are in the Pitch editor's own side panel now, one column: the on switch, the
presets, the target and key, the two sliders that matter, and the fine controls
folded under "More".

Same names, same behaviour as the panel they came from, so a preset is still one
undo step and a clip still follows the song's key until a key is picked by hand.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.model import Clip, PitchMode, QuantizeMode
from ..core.studio import Studio
from ..dsp.correct import SCALES
from .widgets import ParamSlider, ParamToggle

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

#: The Key row's first entry: "this clip takes the song's key".
FOLLOW_SONG = "follow"
SONG_KEY_ENTRY = "Song"

#: (label, tooltip, correction kwargs, quantize kwargs)
TUNE_PRESETS: list[tuple[str, str, dict, dict]] = [
    ("Off", "Turn tuning off: leave the performance exactly as sung",
     {"enabled": False}, {"enabled": False}),
    ("Gentle", "Nudge each note towards the right pitch; keeps all the character "
               "of your voice",
     {"enabled": True, "mode": PitchMode.MIDI, "strength": 0.55, "retune_ms": 70.0,
      "transition_ms": 90.0, "vibrato_retain": 0.9, "drift_correction": 0.7},
     {"enabled": False}),
    ("Standard", "The usual choice for a stacked part: in tune and in time, "
                 "still natural",
     {"enabled": True, "mode": PitchMode.MIDI, "strength": 0.85, "retune_ms": 45.0,
      "transition_ms": 60.0, "vibrato_retain": 0.75, "drift_correction": 1.0},
     {"enabled": True, "mode": QuantizeMode.MIDI, "strength": 0.6}),
    ("Tight", "Locked to the written notes in pitch and time",
     {"enabled": True, "mode": PitchMode.MIDI, "strength": 1.0, "retune_ms": 22.0,
      "transition_ms": 30.0, "vibrato_retain": 0.45, "drift_correction": 1.0},
     {"enabled": True, "mode": QuantizeMode.MIDI, "strength": 0.9}),
    ("Hard", "The obvious, robotic “auto-tune” sound, on purpose",
     {"enabled": True, "mode": PitchMode.MIDI, "strength": 1.0, "retune_ms": 1.0,
      "transition_ms": 1.0, "vibrato_retain": 0.0, "drift_correction": 1.0},
     {"enabled": True, "mode": QuantizeMode.MIDI, "strength": 1.0}),
]

SCALE_TIPS = {
    "chromatic": "Every note is allowed: only tunes notes that are between two notes",
    "major": "The ordinary major scale (do re mi); bright and happy",
    "minor": "The natural minor scale; darker and sadder",
    "harmonic_minor": "Minor with a raised 7th note, common in classical and folk",
    "melodic_minor": "Minor with raised 6th and 7th notes, common in jazz",
    "dorian": "A minor-sounding mode with a brighter 6th note",
    "mixolydian": "A major-sounding mode with a flattened 7th, common in rock and folk",
    "lydian": "A major-sounding mode with a raised 4th; dreamy",
    "phrygian": "A minor-sounding mode with a flattened 2nd; Spanish-sounding",
    "pentatonic_major": "Five notes of the major scale, no semitones; very forgiving",
    "pentatonic_minor": "Five notes of the minor scale, used in blues and pop",
    "blues": "The minor pentatonic plus the “blue” note",
}


class CorrectionPanel(QFrame):
    """Automatic pitch correction for the clip open in the Pitch editor."""

    changed = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.clip_id = ""
        self._loading = False
        self.setObjectName("correctionPanel")
        self.setToolTip("Automatic pitch correction for this take: every note pulled towards "
                        "its target as it plays. Hand edits on single notes always win.")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        #: Kept under the name the Clip panel used, so the enable/disable logic reads the same.
        self.pitch_group = self

        # -- one column: on, presets, target and key -----------------------------------
        # The Pitch editor's side panel is ~300 px wide, so everything stacks.
        self.pitch_on = ParamToggle("Correct all notes", False)
        self.pitch_on.setToolTip("Auto-tune: pull every note of this take towards its target "
                                 "(the written part, or the nearest note in the key)")
        self.pitch_on.valueChanged.connect(lambda v: self._set_correction(enabled=v))
        root.addWidget(self.pitch_on)
        presets = QGridLayout()
        presets.setSpacing(4)
        self.preset_buttons: list[QPushButton] = []
        for index, (label, tip, correction, quantize) in enumerate(TUNE_PRESETS):
            button = QPushButton(label)
            button.setToolTip("Preset: " + tip)
            button.clicked.connect(
                lambda _c=False, co=correction, qu=quantize: self._apply_preset(co, qu)
            )
            presets.addWidget(button, index // 3, index % 3)
            self.preset_buttons.append(button)
        root.addLayout(presets)
        self.pitch_mode = QComboBox()
        self.pitch_mode.addItem("Target: written part", PitchMode.MIDI)
        self.pitch_mode.addItem("Target: nearest note in the key", PitchMode.SCALE)
        self.pitch_mode.addItem("Target: off", PitchMode.OFF)
        self.pitch_mode.setToolTip("What each sung note is tuned towards")
        for index, text in enumerate((
            "Tune to the notes written for this part (the amber target boxes)",
            "Tune to whichever note of the key is closest. Use it when there is no written part",
            "Don't move the pitch",
        )):
            self.pitch_mode.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)
        self.pitch_mode.currentIndexChanged.connect(
            lambda: self._set_correction(mode=self.pitch_mode.currentData())
        )
        root.addWidget(self.pitch_mode)
        top = QHBoxLayout()
        top.setSpacing(6)
        key_label = QLabel("Key")
        key_label.setProperty("role", "dim")
        key_label.setToolTip("The key used when the target is “nearest note in the key”")
        top.addWidget(key_label)
        self.scale_root = QComboBox()
        self.scale_root.addItem(SONG_KEY_ENTRY, FOLLOW_SONG)
        self.scale_root.addItems(NOTE_NAMES)
        self.scale_root.setItemData(
            0, "Use the song's own key (Song > Tempo, time signature and key). Change the "
               "song's key and this clip follows it.", Qt.ItemDataRole.ToolTipRole)
        self.scale_root.setToolTip("Key: the home note used when the target is “nearest note in the key”")
        self.scale_root.currentIndexChanged.connect(self._scale_root_chosen)
        top.addWidget(self.scale_root, 1)
        self.scale_type = QComboBox()
        self.scale_type.addItems(sorted(SCALES))
        self.scale_type.setToolTip("Which notes belong to the key. Major and minor cover most "
                                   "songs; chromatic allows every note")
        for index in range(self.scale_type.count()):
            tip = SCALE_TIPS.get(self.scale_type.itemText(index))
            if tip:
                self.scale_type.setItemData(index, tip, Qt.ItemDataRole.ToolTipRole)
        self.scale_type.currentTextChanged.connect(
            lambda t: self._set_correction(scale_type=t, scale_follows_song=False)
        )
        top.addWidget(self.scale_type, 1)
        root.addLayout(top)

        # -- the fine controls ---------------------------------------------------
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(0)
        sliders = []

        def slider(label, lo, hi, value, unit, decimals, tip):
            s = ParamSlider(label, lo, hi, value, unit, decimals)
            s.setToolTip(tip)
            sliders.append(s)
            return s

        self.strength = slider("Amount", 0, 1, 0.85, "", 2,
                               "How far towards the right note to move. 1 goes all the way; "
                               "lower keeps some of the original")
        self.strength.valueChanged.connect(lambda v: self._set_correction(strength=v))
        self.retune = slider("Auto-tune speed", 1, 300, 45, "ms", 0,
                             "Retune speed: how quickly a note is pulled into tune. Lower is "
                             "faster and more obvious; higher sounds more natural")
        self.retune.valueChanged.connect(lambda v: self._set_correction(retune_ms=v))
        self.transition = slider("Note glide", 1, 300, 60, "ms", 0,
                                 "Transition: how long the voice takes to glide from one note "
                                 "to the next")
        self.transition.valueChanged.connect(lambda v: self._set_correction(transition_ms=v))
        self.vibrato = slider("Keep vibrato", 0, 1, 0.75, "", 2,
                              "How much of your natural vibrato to keep. 1 keeps it all, "
                              "0 flattens it")
        self.vibrato.valueChanged.connect(lambda v: self._set_correction(vibrato_retain=v))
        self.drift = slider("Steady long notes", 0, 1, 1.0, "", 2,
                            "Drift correction: fixes notes that slowly go flat or sharp while "
                            "you hold them. Higher pulls them back harder")
        self.drift.valueChanged.connect(lambda v: self._set_correction(drift_correction=v))
        self.max_shift = slider("Leave big misses", 0.5, 12, 4, "st", 1,
                                "Max move: notes further off than this many semitones are left "
                                "alone, so deliberate slides and wrong notes aren't dragged "
                                "somewhere odd")
        self.max_shift.valueChanged.connect(lambda v: self._set_correction(max_shift_semitones=v))
        self.formant = slider("Voice character", -12, 12, 0, "st", 1,
                              "Formant shift for the whole take: darker below zero, brighter "
                              "and smaller above, pitch unchanged")
        self.formant.valueChanged.connect(lambda v: self._set_correction(formant_shift=v))
        from PySide6.QtWidgets import QToolButton

        root.addWidget(self.strength)
        root.addWidget(self.retune)
        essentials = QHBoxLayout()
        self.more = QToolButton()
        self.more.setText("More")
        self.more.setCheckable(True)
        self.more.setArrowType(Qt.ArrowType.RightArrow)
        self.more.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.more.setAutoRaise(True)
        self.more.setToolTip("The fine controls: note glide, vibrato, steadiness, big misses, voice "
                             "character, unvoiced sounds")
        essentials.addWidget(self.more)
        essentials.addStretch(1)
        root.addLayout(essentials)
        self.advanced = QWidget()
        self.advanced.setLayout(grid)
        grid.setContentsMargins(0, 0, 0, 0)
        rest = [w for w in sliders if w not in (self.strength, self.retune)]
        for i, w in enumerate(rest):
            grid.addWidget(w, i, 0)
        self.protect = ParamToggle("Leave unvoiced sounds alone", True)
        self.protect.setToolTip("Don't tune breaths and consonants like “s”, “t” "
                                "and “f”, which have no pitch")
        self.protect.valueChanged.connect(lambda v: self._set_correction(protect_unvoiced=v))
        grid.addWidget(self.protect, len(rest), 0)
        self.advanced.setVisible(False)
        root.addWidget(self.advanced)

        def show_more(on: bool) -> None:
            self.advanced.setVisible(on)
            self.more.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

        self.more.toggled.connect(show_more)

        for combo in self.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(4)
        self.scale_type.setCurrentText("major")
        self.scale_type.setVisible(False)
        self.set_clip("")

    # ------------------------------------------------------------------
    @property
    def clip(self) -> Clip | None:
        return self.studio.project.clip_by_id(self.clip_id) if self.clip_id else None

    def set_clip(self, clip_id: str) -> None:
        self.clip_id = clip_id
        clip = self.clip
        self.setEnabled(clip is not None)
        self._relabel_song_key()
        if clip is not None:
            self._load(clip)

    def refresh(self) -> None:
        """The clip changed somewhere else (an undo): show it as it is now."""
        self.set_clip(self.clip_id)

    def _load(self, clip: Clip) -> None:
        self._loading = True
        correction = clip.correction
        self.pitch_on.set_value(correction.enabled)
        self.pitch_mode.setCurrentIndex(max(0, self.pitch_mode.findData(correction.mode)))
        # Nothing written for this part yet: "written part" tunes to the key instead, so say so
        # rather than name a target that isn't there.
        project = self.studio.project
        track = project.track_by_id(clip.track_id)
        part = project.part_for_track(track) if track is not None else None
        written = part is not None and bool(part.notes)
        self.pitch_mode.setItemText(0, "Target: written part" if written
                                    else "Target: written part (none yet: the key)")
        if correction.scale_follows_song:
            self.scale_root.setCurrentIndex(0)
            _root, mode = correction.resolved_scale(
                self.studio.project.score.key_root, self.studio.project.score.key_mode)
            self.scale_type.setCurrentText(mode if mode in SCALES else "major")
        else:
            self.scale_root.setCurrentIndex(correction.scale_root % 12 + 1)
            self.scale_type.setCurrentText(correction.scale_type)
        self.scale_type.setEnabled(not correction.scale_follows_song)
        self.scale_type.setVisible(not correction.scale_follows_song)
        self.strength.set_value(correction.strength)
        self.retune.set_value(correction.retune_ms)
        self.transition.set_value(correction.transition_ms)
        self.vibrato.set_value(correction.vibrato_retain)
        self.drift.set_value(correction.drift_correction)
        self.max_shift.set_value(correction.max_shift_semitones)
        self.formant.set_value(correction.formant_shift)
        self.protect.set_value(correction.protect_unvoiced)
        self._loading = False

    def _relabel_song_key(self) -> None:
        score = self.studio.project.score
        root = NOTE_NAMES[int(score.key_root) % 12]
        self.scale_root.setItemText(0, f"{SONG_KEY_ENTRY} ({root}{'m' if score.key_mode == 'minor' else ''})")

    def _scale_root_chosen(self, index: int) -> None:
        if index <= 0:
            self._set_correction(scale_follows_song=True)
        else:
            # The scale shown (the song's own, when following it) goes along: picking a root by hand
            # in a minor song used to switch the clip to major, the stored default.
            self._set_correction(scale_follows_song=False, scale_root=index - 1,
                                 scale_type=self.scale_type.currentText())

    def _set_correction(self, **changes) -> None:
        if self._loading or not self.clip_id:
            return
        self.studio.set_correction(self.clip_id, **changes)
        clip = self.clip
        if clip is not None and ("scale_follows_song" in changes or "scale_root" in changes):
            self._load(clip)
        self.changed.emit()

    def _apply_preset(self, correction: dict, quantize: dict) -> None:
        if not self.clip_id:
            return
        self.studio.apply_tune_preset(self.clip_id, correction, quantize)
        clip = self.clip
        if clip is not None:
            self._load(clip)
        self.changed.emit()
