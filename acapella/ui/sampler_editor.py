"""The built-in sampler's window: the sound, its slices, how it plays, and its pads.

* The waveform shows the sound. In Slice mode each slice is shaded and numbered;
  click one to select it, drag the line between two slices to move that cut. In
  Classic and One-shot the two handles mark the region that plays.
* Mode: Classic (play it up and down the keyboard), One-shot (any key fires it
  whole), Slice (a pad per slice, from C2).
* The selected slice's fades, gain, reverse and choke group; the ADSR; and a 4 x 4
  grid of pads that play each one.

Every change is one undo step (knob drags are gathered and committed once the knob
stops moving).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from . import theme
from .knobs import ChoiceStrip, Knob
from .piano_keys import note_name  # noqa: F401 - one octave convention everywhere: 60 = C4, 36 = C2 (pad 1)
from .widgets import waveform_peaks


class SampleView(QWidget):
    """The sound, with its slices (or its region), editable with the mouse."""

    sliceSelected = Signal(int)
    cutMoved = Signal(int, float)         # boundary index (between slice i-1 and i), seconds
    regionMoved = Signal(str, float)      # "start" | "end", seconds

    GRAB = 5

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.audio = np.zeros(0, dtype=np.float32)
        self.sr = 48000
        self.settings = None
        self.selected = 0
        self._drag = None
        self.setMinimumHeight(140)
        self.setMouseTracking(True)
        self.setToolTip("The sampler's sound. Slice mode: click a slice to select it, drag the line between "
                        "two slices to move the cut. Classic / One-shot: drag the handles to set what plays.")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(640, 160)

    @property
    def duration(self) -> float:
        return self.audio.size / float(self.sr) if self.audio.size else 0.0

    def x_of(self, t: float) -> float:
        return 4 + (t / max(1e-9, self.duration)) * (self.width() - 8)

    def t_of(self, x: float) -> float:
        return min(self.duration, max(0.0, (x - 4) / max(1.0, self.width() - 8) * self.duration))

    def cuts(self) -> list[float]:
        st = self.settings
        if st is None or st.mode != "slice":
            return []
        return [sl.start for sl in st.slices[1:]]

    def _grab(self, x: float):
        st = self.settings
        if st is None or not self.duration:
            return None
        if st.mode == "slice":
            for i, sl in enumerate(st.slices[1:], start=1):
                if abs(self.x_of(sl.start) - x) <= self.GRAB:
                    return ("cut", i)
            return None
        end = st.end if st.end > 0 else self.duration
        for edge, t in (("start", st.start), ("end", end)):
            if abs(self.x_of(t) - x) <= self.GRAB:
                return ("region", edge)
        return None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        grab = self._grab(x)
        if grab is not None:
            self._drag = grab
            return
        st = self.settings
        if st is not None and st.mode == "slice":
            t = self.t_of(x)
            for i, sl in enumerate(st.slices):
                if sl.start <= t < sl.end:
                    self.selected = i
                    self.sliceSelected.emit(i)
                    self.update()
                    break

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        if self._drag is None:
            self.setCursor(Qt.CursorShape.SizeHorCursor if self._grab(x) else Qt.CursorShape.ArrowCursor)
            return
        self._preview = self.t_of(x)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        drag, self._drag = self._drag, None
        if drag is None:
            return
        t = self.t_of(event.position().x())
        if drag[0] == "cut":
            self.cutMoved.emit(drag[1], t)
        else:
            self.regionMoved.emit(drag[1], t)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
        p.setBrush(theme.c(theme.BG_DEEP))
        p.drawRoundedRect(r, 6, 6)
        if not self.audio.size:
            p.setPen(theme.c(theme.TEXT_FAINT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "No sound loaded")
            return
        st = self.settings
        mid, half = r.center().y(), r.height() / 2 - 10
        drag_t = getattr(self, "_preview", None) if self._drag else None
        if st is not None and st.mode == "slice":
            for i, sl in enumerate(st.slices):
                start, end = sl.start, sl.end
                if self._drag and self._drag[0] == "cut" and drag_t is not None:
                    if i == self._drag[1]:
                        start = drag_t
                    if i == self._drag[1] - 1:
                        end = drag_t
                x0, x1 = self.x_of(start), self.x_of(end)
                colour = theme.ACCENT if i == self.selected else (theme.ACCENT_DIM if i % 2 else theme.BG_RAISED)
                p.fillRect(QRectF(x0, r.top() + 1, max(1.0, x1 - x0), r.height() - 2),
                           theme.c(colour, 90 if i == self.selected else 120))
                p.setPen(theme.c(theme.TEXT_DIM))
                p.setFont(theme.mono_font(7))
                p.drawText(QRectF(x0 + 3, r.top() + 2, 40, 12), Qt.AlignmentFlag.AlignLeft, str(i + 1))
        peaks = waveform_peaks(self.audio, max(1, int(r.width())))
        lows, highs = peaks
        scale = half / max(0.05, float(np.max(np.abs(np.concatenate([lows, highs])))))
        p.setPen(QPen(theme.c(theme.TEXT, 200), 1))
        for i in range(lows.size):
            x = r.left() + i * r.width() / lows.size
            p.drawLine(QPointF(x, mid - highs[i] * scale), QPointF(x, mid - lows[i] * scale))
        p.setPen(QPen(theme.c(theme.WARM), 2))
        for t in self.cuts():
            p.drawLine(QPointF(self.x_of(t), r.top()), QPointF(self.x_of(t), r.bottom()))
        if st is not None and st.mode != "slice":
            end = st.end if st.end > 0 else self.duration
            start = st.start
            if self._drag and self._drag[0] == "region" and drag_t is not None:
                start, end = (drag_t, end) if self._drag[1] == "start" else (start, drag_t)
            shade = theme.c(theme.BG_DEEP, 170)
            p.fillRect(QRectF(r.left(), r.top(), self.x_of(start) - r.left(), r.height()), shade)
            p.fillRect(QRectF(self.x_of(end), r.top(), r.right() - self.x_of(end), r.height()), shade)
            p.setPen(QPen(theme.c(theme.WARM), 2))
            for t in (start, end):
                p.drawLine(QPointF(self.x_of(t), r.top()), QPointF(self.x_of(t), r.bottom()))


class SamplerEditor(QDialog):
    """The sampler of one instrument track."""

    #: Studio events, delivered on the GUI thread (they may be emitted by a render thread).
    studioEvent = Signal(str)

    def __init__(self, studio, track_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.track_id = track_id
        self.setWindowTitle("Sampler")
        self.setMinimumSize(720, 560)
        self._loading = False
        self._pending: dict = {}
        self._pending_slice: dict = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._commit)

        root = QVBoxLayout(self)
        top = QHBoxLayout()
        self.title = QLabel("")
        self.title.setProperty("role", "title")
        top.addWidget(self.title, 1)
        self.mode = ChoiceStrip("Mode", ("classic", "oneshot", "slice"), "classic")
        self.mode.buttons["oneshot"].setText("One-shot")
        self.mode.setToolTip("Classic: play the sound up and down the keyboard. One-shot: any key fires the "
                             "whole sound. Slice: a pad per slice, from C2.")
        self.mode.valueChanged.connect(lambda v: self._set(mode=v))
        top.addWidget(self.mode)
        root.addLayout(top)

        self.view = SampleView()
        self.view.sliceSelected.connect(self._select_slice)
        self.view.cutMoved.connect(self._move_cut)
        self.view.regionMoved.connect(lambda edge, t: self._set(**{edge: t}))
        root.addWidget(self.view, 1)

        # -- Slice row ----------------------------------------------------------
        self.slice_row = QWidget()
        row = QHBoxLayout(self.slice_row)
        row.setContentsMargins(0, 0, 0, 0)
        onsets = QPushButton("Slice on onsets")
        onsets.setToolTip("Cut the sound at every note or hit it finds")
        onsets.clicked.connect(lambda: self.studio.reslice(self.track_id, "onsets"))
        row.addWidget(onsets)
        grid_b = QPushButton("Slice on the grid")
        grid_b.setToolTip("Cut the sound every grid step, at the song's tempo")
        grid_b.clicked.connect(lambda: self.studio.reslice(self.track_id, "grid", self.grid.currentData()))
        row.addWidget(grid_b)
        self.grid = QComboBox()
        self.grid.setToolTip("The grid step the sound is cut on")
        for label, beats in (("1/4", 1.0), ("1/8", 0.5), ("1/16", 0.25), ("1 bar", 4.0)):
            self.grid.addItem(label, beats)
        self.grid.setCurrentIndex(1)
        row.addWidget(self.grid)
        row.addStretch(1)
        self.choke = QComboBox()
        self.choke.setToolTip("Slices in the same choke group cut each other off (an open and a closed hat)")
        self.choke.addItem("No choke", 0)
        for g in range(1, 9):
            self.choke.addItem(f"Choke group {g}", g)
        self.choke.currentIndexChanged.connect(lambda _i: self._slice(choke=int(self.choke.currentData())))
        row.addWidget(self.choke)
        self.reverse = QPushButton("Reverse")
        self.reverse.setCheckable(True)
        self.reverse.setToolTip("Play the selected slice (or the sound) backwards")
        self.reverse.toggled.connect(self._toggle_reverse)
        row.addWidget(self.reverse)
        root.addWidget(self.slice_row)

        # -- Classic row --------------------------------------------------------
        self.classic_row = QWidget()
        row = QHBoxLayout(self.classic_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Root"))
        self.root = QSpinBox()
        self.root.setRange(0, 127)
        self.root.setToolTip("The key that plays the sound at its own pitch")
        self.root.valueChanged.connect(lambda v: (self._root_label(), self._set(root=int(v))))
        row.addWidget(self.root)
        self.root_name = QLabel("")
        self.root_name.setProperty("role", "dim")
        row.addWidget(self.root_name)
        self.pitch = ChoiceStrip("Pitch", ("repitch", "preserve"), "repitch")
        self.pitch.buttons["repitch"].setText("Repitch (tape)")
        self.pitch.buttons["preserve"].setText("Keep length")
        self.pitch.setToolTip("Repitch: higher keys play faster, like tape. Keep length: each key is "
                              "pitch-shifted with the timing kept (Rubber Band)")
        self.pitch.valueChanged.connect(lambda v: self._set(pitch_mode=v))
        row.addWidget(self.pitch)
        row.addStretch(1)
        root.addWidget(self.classic_row)

        # -- Knobs --------------------------------------------------------------
        knobs = QHBoxLayout()
        self.knobs: dict[str, Knob] = {}
        for key, label, lo, hi, unit, log, target in (
                ("fade_in", "Fade in", 0.0, 0.5, "s", False, "slice"),
                ("fade_out", "Fade out", 0.0, 1.0, "s", False, "slice"),
                ("gain_db", "Gain", -24.0, 12.0, "dB", False, "slice"),
                ("attack", "Attack", 0.0, 2.0, "s", False, "env"),
                ("decay", "Decay", 0.0, 4.0, "s", False, "env"),
                ("sustain", "Sustain", 0.0, 1.0, "", False, "env"),
                ("release", "Release", 0.0, 4.0, "s", False, "env")):
            knob = Knob(label, lo, hi, 0.0, unit, 3 if unit == "s" else 1, log)
            knob.setToolTip({"slice": f"{label} of the selected slice (or of the sound in Classic / One-shot)",
                             "env": f"{label} of the envelope every note gets"}[target])
            knob.valueChanged.connect(lambda v, k=key, t=target: self._knob(k, t, v))
            knobs.addWidget(knob)
            self.knobs[key] = knob
        knobs.addStretch(1)
        root.addLayout(knobs)

        # -- Pads ---------------------------------------------------------------
        banks = QHBoxLayout()
        self.bank_label = QLabel("Pads")
        self.bank_label.setProperty("role", "dim")
        banks.addWidget(self.bank_label)
        self.bank = ChoiceStrip("Bank", ("1-16", "17-32", "33-48", "49-64"), "1-16")
        self.bank.setToolTip("More than 16 slices: each bank shows the next 16 pads")
        self.bank.valueChanged.connect(lambda _v: self.reload())
        banks.addWidget(self.bank)
        banks.addStretch(1)
        root.addLayout(banks)
        self.pad_grid = QGridLayout()
        self.pad_grid.setSpacing(4)
        self.pads: list[QPushButton] = []
        for i in range(16):
            b = QPushButton("")
            b.setToolTip("A pad: click to play it")         # set per pad in reload()
            b.setMinimumHeight(38)
            b.setProperty("role", "pad")
            b.setStyleSheet(f"QPushButton {{ background: {theme.BG_RAISED}; border: 1px solid {theme.LINE}; "
                            f"border-radius: 6px; color: {theme.TEXT}; }} QPushButton:pressed {{ background: "
                            f"{theme.ACCENT}; }}")
            b.clicked.connect(lambda _c=False, k=i: self._pad(k))
            self.pad_grid.addWidget(b, 3 - i // 4, i % 4)        # pad 1 bottom-left, like a drum controller
            self.pads.append(b)
        root.addLayout(self.pad_grid)

        self.studioEvent.connect(self._on_event)
        relay = self.studioEvent

        def forward(event, *_a):
            try:
                relay.emit(str(event))
            except RuntimeError:              # the window is gone
                pass
        self._forward = forward
        studio.subscribe(forward)
        self.finished.connect(self._unsubscribe)
        self.destroyed.connect(lambda *_a, s=studio, f=forward: s.unsubscribe(f))
        self.reload()

    def _unsubscribe(self, *_args) -> None:
        self.studio.unsubscribe(self._forward)

    def showEvent(self, event) -> None:  # noqa: N802
        # Shown again after a close: listen again (once).
        self.studio.unsubscribe(self._forward)
        self.studio.subscribe(self._forward)
        super().showEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        # Closed (and, with WA_DeleteOnClose, deleted): stop listening, or the dead window is
        # called on every studio event for the rest of the session.
        if self._timer.isActive():
            self._timer.stop()
            self._commit()
        self._unsubscribe()
        super().closeEvent(event)

    # ------------------------------------------------------------------------
    @property
    def settings(self):
        track = self.studio.project.track_by_id(self.track_id)
        return track.instrument.sampler if track is not None and track.instrument.kind == "sampler" else None

    def _on_event(self, event: str) -> None:
        if event in ("project", "instrument") and not self._timer.isActive():
            self.reload()

    def _gone(self) -> bool:
        """The track was undone away or is no longer a sampler: nothing left to edit, so close."""
        if self.settings is not None:
            return False
        self._timer.stop()
        self._pending, self._pending_slice = {}, {}
        QTimer.singleShot(0, self.close)
        return True

    def reload(self) -> None:
        st = self.settings
        if st is None:
            self._gone()
            return
        self._loading = True
        try:
            self.title.setText(st.name or "Sampler")
            self.view.audio = self.studio.renderer.sampler_sound(st)
            self.view.sr = self.studio.renderer.sample_rate
            self.view.settings = st
            self.view.selected = min(self.view.selected, max(0, len(st.slices) - 1))
            self.view.update()
            self.mode.set_value(st.mode)
            self.slice_row.setVisible(True)
            self.grid.setVisible(st.mode == "slice")
            self.choke.setVisible(True)
            self.classic_row.setVisible(st.mode == "classic")
            self.root.setValue(int(st.root))
            self._root_label()
            self.pitch.set_value(st.pitch_mode)
            target = self._target()
            for key in ("fade_in", "fade_out", "gain_db"):
                self.knobs[key].set_value(float(getattr(target, key)))
            for key in ("attack", "decay", "sustain", "release"):
                self.knobs[key].set_value(float(getattr(st, key)))
            self.reverse.setChecked(bool(target.reverse))
            self.choke.setCurrentIndex(max(0, self.choke.findData(int(target.choke))))
            pads = self.studio.sampler_pads(self.track_id)
            first = 16 * ("1-16", "17-32", "33-48", "49-64").index(self.bank.value()) if st.mode == "slice" else 0
            for value, button in self.bank.buttons.items():
                lo = int(value.split("-")[0]) - 1
                button.setVisible(st.mode == "slice" and (lo == 0 or lo < len(pads)))
            self.bank.setVisible(st.mode == "slice" and len(pads) > 16)
            self.bank_label.setText(f"{len(pads)} pads" if st.mode == "slice" else "Pads")
            for i, b in enumerate(self.pads):
                k = first + i
                selected = st.mode == "slice" and k == self.view.selected
                b.setStyleSheet(self._pad_style(selected))
                if st.mode == "slice":
                    pad = pads[k] if k < len(pads) else None
                else:
                    pad = {"note": st.root + i - (0 if st.mode == "oneshot" else 0), "label": ""} \
                        if st.mode == "classic" else (pads[0] if i == 0 else None)
                b.setEnabled(pad is not None)
                # A name over its key ("Slice 3" / "D2"); a bare key once -- "C4" over "C4" said nothing twice.
                b.setText((f"{pad['label']}\n{note_name(pad['note'])}" if pad["label"]
                           else note_name(pad["note"])) if pad else "")
                b.setToolTip(f"Play {pad['label'] or 'note'} ({note_name(pad['note'])})" if pad else "No pad")
                b.setProperty("note", pad["note"] if pad else -1)
        finally:
            self._loading = False

    @staticmethod
    def _pad_style(selected: bool) -> str:
        edge, fill = (theme.ACCENT, theme.ACCENT_DIM) if selected else (theme.LINE, theme.BG_RAISED)
        return (f"QPushButton {{ background: {fill}; border: {2 if selected else 1}px solid {edge}; "
                f"border-radius: 6px; color: {theme.TEXT}; }} QPushButton:pressed {{ background: {theme.ACCENT}; }}"
                f" QPushButton:disabled {{ color: {theme.TEXT_FAINT}; }}")

    def _target(self):
        st = self.settings
        if st.mode == "slice" and st.slices:
            return st.slices[min(self.view.selected, len(st.slices) - 1)]
        return st

    def _root_label(self) -> None:
        self.root_name.setText(note_name(self.root.value()))

    # -- edits -------------------------------------------------------------------
    def _set(self, **changes) -> None:
        if not self._loading:
            self.studio.set_sampler(self.track_id, **changes)
            self.reload()

    def _slice(self, index: int | None = None, **changes) -> None:
        if self._loading or self._gone():
            return
        st = self.settings
        if st.mode == "slice" and st.slices:
            index = self.view.selected if index is None else index
            self.studio.set_slice(self.track_id, min(index, len(st.slices) - 1), **changes)
        else:
            self.studio.set_sampler(self.track_id, **changes)

    def _toggle_reverse(self, on: bool) -> None:
        self._slice(reverse=bool(on))

    def _knob(self, key: str, target: str, value: float) -> None:
        if self._loading:
            return
        if target != "env":
            # The slice being turned, remembered now: by the time the timer fires another
            # slice may be selected.
            self._pending_index = self.view.selected
        (self._pending if target == "env" else self._pending_slice)[key] = float(value)
        self._timer.start()

    def _commit(self) -> None:
        self._timer.stop()
        env, sl = self._pending, self._pending_slice
        self._pending, self._pending_slice = {}, {}
        if (env or sl) and self._gone():
            return
        if env:
            self.studio.set_sampler(self.track_id, **env)
        if sl:
            self._slice(getattr(self, "_pending_index", None), **sl)

    def _select_slice(self, index: int) -> None:
        if self._gone():
            return
        self._commit()             # a knob still settling belongs to the slice it was turned on
        self.view.selected = int(index)
        self.reload()
        note = self.settings.pad_base + index
        self.studio.audition_pad(self.track_id, note)

    def _move_cut(self, index: int, t: float) -> None:
        if self._gone():
            return
        st = self.settings
        if not (0 < index < len(st.slices)):
            return
        lo, hi = st.slices[index - 1].start + 0.01, st.slices[index].end - 0.01
        t = min(max(t, lo), hi)
        with self.studio.session.group("move slice cut"):
            self.studio.set_slice(self.track_id, index - 1, end=t)
            self.studio.set_slice(self.track_id, index, start=t)
        self.reload()

    def _pad(self, i: int) -> None:
        """Play the pad -- and in Slice mode select its slice, so the knobs edit that one."""
        note = self.pads[i].property("note")
        if note is None or int(note) < 0:
            return
        st = self.settings
        if st is not None and st.mode == "slice":
            self._commit()
            self.view.selected = int(note) - st.pad_base
            self.reload()
        self.studio.audition_pad(self.track_id, int(note))
