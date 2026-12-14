"""Practice on top of the editor you have open -- never instead of it.

Practice is a *mode*. While it is on, a slim banner sits at the top of the Notes
or Pitch editor saying so, with "Stop practice ✕" (and Esc) to leave it. Inside
the mode, playback is what makes a pass: Play (Space) starts singing along, Stop
(or Space) ends the pass and shows its score -- Practice stays on for another go.

The live pitch is drawn *over* the editor, in the editor's own coordinates: a
trail and a ball over the very notes you see in Notes (beats and rows), or over
the pitch curves in Pitch (seconds and semitones). Green within the in-tune window
(±40 cents at Normal), amber when close, red beyond. The layer passes every click
through to the editor underneath; only the banner takes clicks.

Beside the trace, two things say plainly whether you are on pitch *right now*:
the note you are singing lights up in the editor in the trace's colour, and a
pitch meter under the banner reads ON PITCH / a little sharp / too low -- with a
needle on a cents scale whose green band is the in-tune window.

The trace is drawn where the singing belongs in the song, not at the playhead:
see Studio.sung_beat (the round-trip latency, the tap's own time, the pitch
window), so a note sung on time sits on its note, as a recorded take would.

Between passes the weak notes of the last pass are outlined in red on the editor,
and the banner offers "Sing again" (from where the pass began; Space carries on from
the playhead). Recording a vocal take shows the same
pitch, labelled RECORDING.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from ..dsp.live_pitch import note_name
from . import theme

STATUS_COLOURS = {"green": "#3ddc84", "amber": "#f2a93b", "red": "#e5484d"}
#: Silent on a note, or between notes: the meter's quiet grey.
IDLE_COLOUR = "#9aa4b5"
#: The pitch meter's scale runs this many cents either side of the note.
METER_CENTS = 100.0


#: Consecutive trail points further apart than this (semitones) are not joined by a line.
JUMP_SEMITONES = 5.0


def steady_trail(trail):
    """The trail without one-reading glitches: a point an octave-ish away from both its neighbours
    (YIN catching half a note change, or an octave error) is dropped. Drawn, each one was a
    full-height wall across the roll, which read as a wild wrong note that was never sung."""
    out = []
    n = len(trail)
    for i, point in enumerate(trail):
        if 0 < i < n - 1:
            before, after = trail[i - 1][1], trail[i + 1][1]
            if abs(point[1] - before) > JUMP_SEMITONES and abs(point[1] - after) > JUMP_SEMITONES:
                continue
        out.append(point)
    return out


def indicator(reading) -> tuple[str, str, str]:
    """(headline, detail, colour) for the pitch meter: whether you are on pitch now, in words.

    The trace shows the history; this answers "am I on it?" at a glance, and which way to go.
    """
    if reading is None:
        return "Listening…", "sing along when the notes come", IDLE_COLOUR
    if reading.target is None:
        return "Rest", "no note to sing here", IDLE_COLOUR
    aim = reading.target_name
    if reading.status == "silent" or reading.cents is None:
        return f"Sing {aim}", "your note is lit in the editor", IDLE_COLOUR
    cents = reading.cents
    colour = STATUS_COLOURS.get(reading.status, IDLE_COLOUR)
    if reading.status == "green":
        return "ON PITCH ✓", f"{aim} {cents:+.0f}¢", colour
    if abs(cents) > 100:
        semis = round(abs(cents) / 100.0)
        way = "high" if cents > 0 else "low"
        return (f"Too {way} {'↓' if cents > 0 else '↑'}",
                f"{semis} semitone{'s' if semis != 1 else ''} {way} · aim for {aim}", colour)
    if reading.status == "amber":
        word = "sharp" if cents > 0 else "flat"
        return f"A little {word} {'↓' if cents > 0 else '↑'}", f"{aim} {cents:+.0f}¢", colour
    return (f"Too {'high ↓' if cents > 0 else 'low ↑'}", f"{aim} {cents:+.0f}¢ · aim for {aim}", colour)
#: How long the sung trail stays drawn, in beats.
TRAIL_BEATS = 6.0


def readout(reading) -> str:
    """What the ball says: cents near the note; plain semitones and the note to aim
    for when far off ("F3 -560¢" reads as noise to a beginner)."""
    if reading.cents is None:
        return reading.sung_name
    cents = reading.cents
    if abs(cents) <= 100:
        return f"{note_name(reading.target + cents / 100.0)} {cents:+.0f}¢"
    semis = abs(cents) / 100.0
    way = "high" if cents > 0 else "low"
    return f"{semis:.0f} semitone{'s' if round(semis) != 1 else ''} {way} → aim for {reading.target_name}"


class PitchMeter(QWidget):
    """Am I on pitch right now? A word (ON PITCH, A little sharp, Too low...) and a needle on a
    cents scale whose green band is the in-tune window. Lives in the banner, off the notes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.reading = None
        self.tolerance, self.close = 40.0, 65.0
        self.setFixedSize(380, 30)
        self.setToolTip("Whether you are on the note right now: the needle is how far off you are, in cents "
                        "(a semitone is 100). Green is in tune at this level, amber close, red off")

    def set_reading(self, reading, tolerance: float, close: float) -> None:
        key = (None if reading is None else (reading.status, reading.target,
                                              None if reading.cents is None else round(reading.cents)),
               tolerance, close)
        if key == getattr(self, "_key", object()):
            return
        self._key = key
        self.reading, self.tolerance, self.close = reading, float(tolerance), float(close)
        self.update()

    def scale_rect(self) -> QRectF:
        return QRectF(196.0, 8.0, self.width() - 200.0, 14.0)

    def x_at(self, cents: float) -> float:
        scale = self.scale_rect()
        c = max(-METER_CENTS, min(METER_CENTS, cents))
        return scale.left() + (c + METER_CENTS) / (2 * METER_CENTS) * scale.width()

    def paintEvent(self, _event) -> None:
        headline, detail, colour_name = indicator(self.reading)
        colour = QColor(colour_name)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(QFont("Segoe UI", 12, QFont.Weight.Black))
        p.setPen(colour)
        p.drawText(QRectF(0, 0, 190, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, headline)
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor("#c9cfdb"))
        p.drawText(QRectF(0, 17, 190, 13), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, detail)
        scale = self.scale_rect()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(STATUS_COLOURS["red"]).darker(250))
        p.drawRoundedRect(scale, 4, 4)
        p.setBrush(QColor(STATUS_COLOURS["amber"]).darker(180))
        p.drawRect(QRectF(QPointF(self.x_at(-self.close), scale.top()), QPointF(self.x_at(self.close), scale.bottom())))
        p.setBrush(QColor(STATUS_COLOURS["green"]).darker(150))
        p.drawRect(QRectF(QPointF(self.x_at(-self.tolerance), scale.top()),
                          QPointF(self.x_at(self.tolerance), scale.bottom())))
        p.setPen(QPen(QColor("#e8ebf1"), 1))
        p.drawLine(QPointF(self.x_at(0), scale.top() - 2), QPointF(self.x_at(0), scale.bottom() + 2))
        p.setFont(QFont("Segoe UI", 7))
        p.setPen(QColor("#9aa4b5"))
        p.drawText(QRectF(scale.left(), scale.bottom(), 60, 9), Qt.AlignmentFlag.AlignLeft, "flat")
        p.drawText(QRectF(scale.right() - 60, scale.bottom(), 60, 9), Qt.AlignmentFlag.AlignRight, "sharp")
        reading = self.reading
        if reading is not None and reading.cents is not None:
            x = self.x_at(reading.cents)
            p.setPen(QPen(QColor("#10131a"), 2))
            p.setBrush(colour)
            p.drawRoundedRect(QRectF(x - 5, scale.top() - 5, 10, scale.height() + 10), 3, 3)
        p.end()


class PracticeBanner(QFrame):
    """The one place that says Practice is on, and the way out. It covers the open editor's own
    toolbar while Practice is on -- over the roll it hid the very notes being sung."""

    def __init__(self, parent: QWidget, on_exit, on_again, studio=None) -> None:
        super().__init__(parent)
        self.setObjectName("practiceBanner")
        self.setStyleSheet(
            "#practiceBanner{background:#10131a;border:1px solid #3ddc84;border-radius:8px;}"
            "#practiceBanner QLabel{color:#e8ebf1;}")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 4, 6, 4)
        row.setSpacing(8)
        self.text = QLabel("")
        self.text.setToolTip("Practice mode: sing along with your pitch shown on the editor")
        # A narrow window clips the words rather than pushing the meter and the way out off the edge.
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.text.setMinimumWidth(120)
        row.addWidget(self.text, 1)
        self.meter = PitchMeter(self)
        self.meter.hide()
        row.addWidget(self.meter)
        from ..core.practice import LEVELS

        self.level = QComboBox()
        for key, label, _cents in LEVELS:
            self.level.addItem(label, key)
        self.level.setToolTip("How close counts as in tune: Strict ±25 cents, Normal ±40 "
                              "(the default), Relaxed ±50. It applies from the next pass")
        if studio is not None:
            i = self.level.findData(getattr(studio.project.settings, "practice_level", "normal"))
            self.level.setCurrentIndex(max(0, i))
            self.level.currentIndexChanged.connect(
                lambda _i: studio.set_session_setting("practice_level", self.level.currentData()))
        row.addWidget(self.level)
        # Not "(Space)": Space plays on from where the pass stopped, this goes back to where it began.
        self.again = QPushButton("Sing again")
        self.again.setToolTip("Go back to where this pass started and sing it again. (Space carries on "
                              "from where you stopped)")
        self.again.clicked.connect(on_again)
        row.addWidget(self.again)
        self.exit = QPushButton("Stop practice ✕")
        self.exit.setToolTip("Leave Practice mode (Esc). The editor is left exactly as it was")
        self.exit.clicked.connect(on_exit)
        row.addWidget(self.exit)
        self.hide()

    def show_level(self, level: str) -> None:
        """The song's own level: the combo was set once, so after opening another song it showed the
        last song's level while the passes were judged at this one's."""
        if self.level.currentData() != level:
            index = self.level.findData(level)
            if index >= 0:
                blocked = self.level.blockSignals(True)
                self.level.setCurrentIndex(index)
                self.level.blockSignals(blocked)

    def show_state(self, html: str, again: bool, can_exit: bool, meter: bool = False) -> None:
        if self.text.text() != html:
            self.text.setText(html)
        self.again.setVisible(again)
        self.exit.setVisible(can_exit)
        self.meter.setVisible(meter)
        if not self.isVisible():
            self.show()
        self.raise_()


class PracticeOverlay(QWidget):
    """The live pitch drawn over the open editor; transparent to the mouse."""

    def __init__(self, window, studio) -> None:
        super().__init__(window)
        self.window_ = window
        self.studio = studio
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.trail: list[tuple[float, float, str]] = []      # (beat, midi, status)
        self.pass_start = 0.0
        self.banner = PracticeBanner(window, self._exit, self._again, studio)
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self.hide()

    # -- which track: the one being sung, else the one the next pass will sing ---------------
    def _track_id(self) -> str:
        """The track Practice is on: the one listened to now, else the one the next pass will
        listen to (the armed or selected track), else the one the last pass was on.

        The last pass's track used to win while stopped: select another part after a pass and the
        banner vanished (the Pitch editor now showed a take of a track that was not "the" track), so
        Practice was on with nothing on screen to say so, and the banner named the old part."""
        s = self.studio
        tid = (s._listening or {}).get("track_id")
        if tid:
            return tid
        practised = s.practice_track()
        if practised is not None:
            return practised.id
        return (s.practice_result or {}).get("track_id") or ""

    def _result(self):
        """The last pass's score, if it was a pass on the track Practice is on now."""
        result = self.studio.practice_result
        if result and result.get("track_id") in ("", None, self._track_id()):
            return result
        return None

    # -- where to draw: the open editor's own surface and coordinates -------------------
    def surface(self):
        """(widget the overlay covers, mapper (beat, midi) -> point in it, kind, editor) or None."""
        w = self.window_
        notes, pitch = getattr(w, "note_editor", None), getattr(w, "pitch_editor", None)
        s = self.studio
        tid = self._track_id()
        clip = s.project.clip_by_id(getattr(pitch, "clip_id", "") or "") if pitch is not None else None
        # Over Pitch only for a take of the track being sung: another track's curve is not what it is judged on.
        if pitch is not None and pitch.isVisible() and clip is not None and (not tid or clip.track_id == tid):
            plot = pitch.plot
            vb = plot.getPlotItem().getViewBox()
            tm = self.studio.project.score.tempo_map
            origin = pitch.clip_origin_seconds()

            def map_pitch(beat: float, midi: float) -> QPointF:
                scene = vb.mapViewToScene(QPointF(tm.beat_to_time(beat) - origin, midi))
                return QPointF(plot.mapFromScene(scene))

            return plot, map_pitch, "pitch", pitch
        if notes is not None and notes.isVisible():
            canvas, viewport = notes.canvas, notes.scroll.viewport()

            def map_notes(beat: float, midi: float) -> QPointF:
                rh = canvas.row_height()
                y = (canvas.highest - midi) * rh + rh / 2.0
                return QPointF(canvas.mapTo(viewport, QPointF(canvas.x_of(beat), y)))

            return viewport, map_notes, "notes", notes
        return None

    # -- state ------------------------------------------------------------------------------
    def state(self) -> str:
        """"off", "playing" (a practice pass), "idle" (Practice on, stopped), "recording"."""
        s = self.studio
        if s.listening and not s.practicing:
            return "recording"
        if s.practicing:
            return "playing"
        if s.practice_mode:
            return "idle"
        return "off"

    def sync(self) -> None:
        """Place the overlay and banner over the open editor, and say what state it is in."""
        state = self.state()
        found = self.surface() if state != "off" else None
        if state == "off" or found is None:
            if self.isVisible():
                self.hide()
            if self.banner.isVisible():
                self.banner.hide()
            if state == "off":
                self.trail = []
            return
        widget, _map, _kind, editor = found
        top_left = widget.mapTo(self.window_, QPoint(0, 0))
        geom = (top_left.x(), top_left.y(), widget.width(), widget.height())
        if self.geometry().getRect() != geom:
            self.setGeometry(*geom)
        if not self.isVisible():
            self.show()
        self.raise_()
        live = state in ("playing", "recording")
        self.banner.show_level(getattr(self.studio.project.settings, "practice_level", "normal"))
        if live:
            self.banner.meter.set_reading(self.studio.practice_reading, *self._tolerances())
        self.banner.show_state(self._banner_text(state), again=state == "idle" and bool(self._result()),
                               can_exit=state != "recording", meter=live)
        # Over the editor's toolbar row, the full width of the editor: off the notes being sung.
        editor_top = editor.mapTo(self.window_, QPoint(0, 0))
        height = max(self.banner.sizeHint().height(), 40)
        rect = (editor_top.x(), max(0, editor_top.y()), editor.width(), height)
        if self.banner.geometry().getRect() != rect:
            self.banner.setGeometry(*rect)
        self.update()

    def _track_words(self) -> str:
        """Which track is being practised -- and, when it is not the one selected, why."""
        s = self.studio
        tid = self._track_id()
        track = s.project.track_by_id(tid) if tid else None
        if track is None:
            return ""
        why = ""
        selected = getattr(s, "selected_track_id", "")
        if track.armed and selected and selected != track.id:
            why = " <span style='color:#9aa4b5'>(the armed track)</span>"
        return f" {track.name}{why}"

    #: The colour key, said once in the banner so the trace's colours are never a guess.
    KEY = ("<span style='color:#3ddc84'>■ on pitch</span> &nbsp;<span style='color:#f2a93b'>■ close</span>"
           " &nbsp;<span style='color:#e5484d'>■ off</span>")

    def _banner_text(self, state: str) -> str:
        dot = f"<b style='color:#3ddc84'>● PRACTISING</b>{self._track_words()}"
        if state == "recording":
            return f"<b style='color:#e5484d'>● RECORDING</b>{self._track_words()} &nbsp;· your live pitch"
        if self._no_notes():
            return (f"{dot} &nbsp;· <span style='color:#f2a93b'>this track has no written notes to sing "
                    f"against</span> &nbsp;· write or import its part first")
        if state == "playing":
            return f"{dot} &nbsp;· {self.KEY} &nbsp;· Space ends the pass"
        result = self._result()
        if result:
            return (f"{dot} &nbsp;· <b>{result['summary']}</b>"
                    + (" &nbsp;· weak notes outlined in red" if result.get("weak_spots") else ""))
        return (f"{dot} &nbsp;· press <b>Play (Space)</b> and sing your part: your voice draws a line "
                f"over the notes &nbsp;· {self.KEY}")

    def _no_notes(self) -> bool:
        s = self.studio
        tid = (s._listening or {}).get("track_id")
        track = s.project.track_by_id(tid) if tid else s.practice_track()
        return track is not None and not s.practice_targets(track)


    def _exit(self) -> None:
        self.studio.exit_practice()
        self.trail = []
        self.sync()
        refresh = getattr(getattr(self.window_, "transport", None), "refresh", None)
        if refresh:
            refresh()

    def _again(self) -> None:
        self.trail = []
        self.studio.seek_beat(self.pass_start)
        self.studio.playback.play() if getattr(self.studio, "playback", None) else self.studio.play()

    def _tick(self) -> None:
        if not self.studio.listening:
            self._was_listening = False
            if self.isVisible() or self.studio.practice_mode:
                self.sync()
            return
        if not getattr(self, "_was_listening", False):
            # A new pass (Space again after one ended): its own trail, and "Sing again" goes back
            # to where this pass began -- the old trail stayed and pass_start kept the first pass's.
            self._was_listening = True
            self.trail = []
            self.pass_start = self.studio.position_beat
        reading = self.studio.practice_tick()
        if reading is not None and reading.sung > 0:
            if not self.trail or abs(self.trail[-1][0] - reading.beat) > 1e-6:
                self.trail.append((reading.beat, reading.sung, reading.status))
                self.trail = [p for p in self.trail if p[0] >= reading.beat - TRAIL_BEATS]
        self.sync()

    # -- drawing ------------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        found = self.surface()
        if found is None:
            return
        _widget, to_point, _kind, _editor = found
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        studio = self.studio
        state = self.state()
        result = self._result() if state == "idle" else None
        if result:
            # The weak notes of the last pass, outlined where they are.
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            metrics = p.fontMetrics()
            placed: list[QRectF] = []
            for spot in sorted(result.get("weak_spots", []), key=lambda w: w["start"]):
                a = to_point(spot["start"], spot["pitch"] + 0.5)
                b = to_point(spot["end"], spot["pitch"] - 0.5)
                rect = QRectF(a, b).normalized().adjusted(-3, -3, 3, 3)
                p.setPen(QPen(QColor(STATUS_COLOURS["red"]), 2, Qt.PenStyle.DashLine))
                p.drawRoundedRect(rect, 5, 5)
                # One short label per note, and only where it does not run into
                # another: a run of short weak notes keeps its outlines, not a pile of text.
                text = f"{spot['drift']} {abs(spot['cents']):.0f}¢"
                box = QRectF(rect.left(), rect.top() - 15, metrics.horizontalAdvance(text) + 4, 14)
                if any(box.intersects(other) for other in placed):
                    continue
                placed.append(box)
                p.setPen(QColor(STATUS_COLOURS["red"]))
                p.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        prev = None
        # Stopped, the last pass's line is drawn only over the track it was sung on.
        trail = self.trail if (state != "idle" or result is not None) else []
        for beat, midi, status in steady_trail(trail):
            pt = to_point(beat, midi)
            if prev is not None and 0 <= beat - prev[0] < 0.5 and abs(midi - prev[2]) <= JUMP_SEMITONES:
                # never a line back to an earlier point, nor a wall from one note to one far away
                p.setPen(QPen(QColor(STATUS_COLOURS.get(status, theme.TEXT_DIM)), 3,
                              Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(prev[1], pt)
            prev = (beat, pt, midi)
        reading = studio.practice_reading if studio.listening else None
        if reading is not None and reading.target is not None and reading.target_start is not None:
            # The note being sung, lit in the trace's colour: on it or not, at a glance.
            colour = QColor(STATUS_COLOURS.get(reading.status, IDLE_COLOUR))
            a = to_point(reading.target_start, reading.target + 0.5)
            b = to_point(reading.target_end, reading.target - 0.5)
            rect = QRectF(a, b).normalized().adjusted(-2, -2, 2, 2)
            fill = QColor(colour)
            fill.setAlpha(70 if reading.status != "silent" else 35)
            p.setBrush(fill)
            p.setPen(QPen(colour, 3))
            p.drawRoundedRect(rect, 4, 4)
        if reading is not None and reading.sung > 0:
            # At the moment it was sung (the end of the trail), not the playhead: the playhead runs
            # ahead of the singing by the latency, and a ball there sat off its note.
            ball = to_point(reading.beat, reading.sung)
            colour = QColor(STATUS_COLOURS.get(reading.status, theme.TEXT))
            p.setPen(QPen(QColor("#10131a"), 2))
            p.setBrush(colour)
            p.drawEllipse(ball, 9, 9)
            text = readout(reading)
            p.setFont(QFont("Segoe UI", 12, QFont.Weight.Black))
            p.setPen(colour)
            p.drawText(ball + QPointF(14, -10), text)
        p.end()

    def _tolerances(self) -> tuple[float, float]:
        session = (self.studio._listening or {}).get("session")
        tolerance = float(getattr(session, "tolerance", 40.0) or 40.0)
        return tolerance, float(getattr(session, "close", tolerance + 25.0) or tolerance + 25.0)
