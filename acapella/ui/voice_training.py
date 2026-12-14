"""AI > Train an AI voice: record a guided session, then train a model of your voice.

Pages: Your voice (name) -> Record the session (12 guided takes, each checked) ->
Train (on the GPU, with progress; stop early keeps what's learned) -> Done.
The logic lives in acapella/core/voice_training.py; training runs in the ai/ engine.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QProgressBar,
    QPushButton, QRadioButton, QVBoxLayout, QWidget, QWizard, QWizardPage,
)

from ..core import ai_voice as AV
from ..core import voice_training as VT
from . import theme
from .audio_setup import BAD, GOOD, NOTE, WARN, WIZARD_STYLE


def _wrap(text: str, style: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if style:
        label.setStyleSheet(style)
    return label


class Recorder:
    """The app's open input (any engine) at its own rate, else the system's default input at 48 kHz."""

    def __init__(self, engine) -> None:
        self.engine = engine
        self.chunks: list = []
        self.rate = 48000
        self._stream = None

    def start(self) -> None:
        self.chunks = []
        engine = self.engine
        if engine is not None and getattr(engine, "is_open", False) and getattr(engine, "_in_channels", 0) > 0:
            self.rate = int(engine.sample_rate)
            engine.input_tap = self.chunks
            return
        import sounddevice as sd

        self.rate = 48000
        self._stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                                      callback=lambda indata, *a: self.chunks.append(indata[:, 0].copy()))
        self._stream.start()

    def level(self) -> float:
        return float(np.max(np.abs(self.chunks[-1]))) if self.chunks else 0.0

    def seconds(self) -> float:
        return sum(len(c) for c in self.chunks) / float(self.rate)

    def stop(self) -> np.ndarray:
        if self.engine is not None and getattr(self.engine, "input_tap", None) is self.chunks:
            self.engine.input_tap = None
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return np.concatenate(self.chunks).astype(np.float32) if self.chunks else np.zeros(0, np.float32)


def play_file(engine, path) -> str:
    """Play a recording (a take, a voice's sample) through the app's open output, else the system's.
    Returns "" when it plays, else a plain sentence saying why not. Read as mono: librosa resamples the
    last axis, so a stereo file (frames, 2) came out as five columns of noise."""
    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1).astype(np.float32)
        if getattr(engine, "is_open", False):
            if sr != engine.sample_rate:
                import librosa

                audio = librosa.resample(audio, orig_sr=sr, target_sr=int(engine.sample_rate))
            engine.preview(audio)
        else:
            import sounddevice as sd

            sd.play(audio, sr)
    except Exception as exc:  # noqa: BLE001 - a missing or damaged file, no output device
        import logging

        logging.getLogger(__name__).warning("Could not play %s", path, exc_info=True)
        from .widgets import error_reason

        return error_reason(exc)
    return ""


class _Signals(QObject):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)


class VoiceTrainingWizard(QWizard):
    PAGE_NAME, PAGE_RECORD, PAGE_TRAIN, PAGE_DONE = range(4)

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.voice = ""
        self.session: VT.Session | None = None
        self.result: dict | None = None
        self.setWindowTitle("Train an AI voice")
        self.setWizardStyle(QWizard.WizardStyle.ClassicStyle)
        self.setStyleSheet(WIZARD_STYLE + f"QListWidget {{ background: {theme.BG_DEEP}; color: {theme.TEXT}; "
                                          f"border: 1px solid {theme.LINE}; }}")
        self.setMinimumSize(820, 620)
        self.setPage(self.PAGE_NAME, NamePage(self))
        self.setPage(self.PAGE_RECORD, RecordPage(self))
        self.setPage(self.PAGE_TRAIN, TrainPage(self))
        self.setPage(self.PAGE_DONE, DonePage(self))


# ----------------------------------------------------------------------------
class NamePage(QWizardPage):
    def __init__(self, w: VoiceTrainingWizard) -> None:
        super().__init__()
        self.w = w
        self.setTitle("Train an AI model of your voice")
        self.setSubTitle("The quick AI voice copies you from 15 seconds. Training learns your voice from "
                         "about eight minutes of guided singing, so it sounds much more like you across "
                         "your whole range.")
        v = QVBoxLayout(self)
        from .ai_notes import badge_row

        v.addLayout(badge_row("train_voice", self))
        v.addWidget(_wrap(
            "What you'll do:\n"
            "1. Sing 12 short takes: songs, scales, long notes, low and high, soft and loud. Each one is "
            "checked as you go, and you can redo any of them.\n"
            "2. Press Train. Your graphics card learns your voice (10 minutes to an hour). You can stop "
            "early and keep what it has learned, or come back and continue later.\n"
            "3. AI > Sing tracks then sings in the trained voice automatically.\n\n"
            "For the best result: a quiet room, the same microphone you sing into, headphones off the "
            "speakers, and your usual singing voice."))
        row = QHBoxLayout()
        row.addWidget(QLabel("Voice name"))
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. My voice")
        existing = [v["name"] for v in AV.list_voices()] if hasattr(AV, "list_voices") else []
        self.name.setText(existing[0] if existing else "My voice")
        self.name.textChanged.connect(lambda *_: self.completeChanged.emit())
        row.addWidget(self.name, 1)
        v.addLayout(row)
        self.note = _wrap("", NOTE)
        v.addWidget(self.note)
        v.addStretch(1)
        self.name.textChanged.connect(self._describe)
        self._describe()

    def _describe(self) -> None:
        name = self.name.text().strip()
        if not name:
            self.note.setText("")
            return
        s = VT.Session(name) if (VT.VOICES / name).exists() else None
        info = VT.trained_info(name)
        bits = []
        if s and s.done:
            bits.append(f"{len(s.done)} of {len(VT.SCRIPT)} takes already recorded "
                        f"({s.recorded_seconds / 60:.1f} min): you can carry on where you left off.")
        if info:
            bits.append(f"Trained {info.get('trained', '')} ({info.get('epoch', '?')} rounds). Training again "
                        "continues from there.")
        self.note.setText(" ".join(bits) or "A new voice.")

    def isComplete(self) -> bool:
        return bool(self.name.text().strip())

    def validatePage(self) -> bool:
        from ..core.ai_voice import voice_problem

        name = "".join(c for c in self.name.text().strip() if c.isalnum() or c in " _-").strip()
        if not name:
            return False
        problem = voice_problem()
        if problem:
            self.note.setText(problem)
            self.note.setStyleSheet(BAD)
            return False
        self.w.voice = name
        self.w.session = VT.Session(name)
        return True


# ----------------------------------------------------------------------------
class RecordPage(QWizardPage):
    def __init__(self, w: VoiceTrainingWizard) -> None:
        super().__init__()
        self.w = w
        self.setTitle("Record the session")
        self.setSubTitle("Pick a take on the left, read what to sing, press Record, sing, press Stop. "
                         "Green ticks are good to go; redo anything marked.")
        h = QHBoxLayout(self)
        self.list = QListWidget()
        self.list.setFixedWidth(260)
        self.list.currentRowChanged.connect(self._show)
        h.addWidget(self.list)
        right = QVBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet("font-size: 15px; font-weight: 600;")
        right.addWidget(self.title)
        self.how = _wrap("")
        right.addWidget(self.how)
        self.lyrics = _wrap("", f"font-size: 15px; color: {theme.TEXT}; background: {theme.BG_RAISED}; "
                                f"padding: 10px; border-radius: 6px;")
        right.addWidget(self.lyrics)
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(14)
        right.addWidget(self.meter)
        row = QHBoxLayout()
        self.record = QPushButton("Record")
        self.record.setToolTip('Record yourself reading this line (press again to stop)')
        self.record.clicked.connect(self._toggle)
        row.addWidget(self.record)
        self.play = QPushButton("Listen back")
        self.play.setToolTip('Play back what you just recorded for this line')
        self.play.clicked.connect(self._play)
        row.addWidget(self.play)
        self.redo = QPushButton("Delete take")
        self.redo.setToolTip("Delete this line's recording so you can record it again")
        self.redo.clicked.connect(self._delete)
        row.addWidget(self.redo)
        row.addStretch(1)
        right.addLayout(row)
        self.timer_label = _wrap("", NOTE)
        right.addWidget(self.timer_label)
        self.verdict = _wrap("")
        right.addWidget(self.verdict)
        right.addStretch(1)
        self.total = _wrap("", NOTE)
        right.addWidget(self.total)
        h.addLayout(right, 1)
        self.rec: Recorder | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._checking = False
        self._check_signals = _Signals()
        self._check_signals.done.connect(self._checked)
        self._check_signals.failed.connect(self._check_failed)

    def initializePage(self) -> None:
        self._fill()
        first = next((i for i, s in enumerate(VT.SCRIPT) if not self.w.session.has(s)), 0)
        self.list.setCurrentRow(first)
        self._show()        # also when the row did not change

    def _fill(self) -> None:
        current = max(0, self.list.currentRow())
        self.list.blockSignals(True)
        self.list.clear()
        for i, s in enumerate(VT.SCRIPT):
            c = self.w.session.check(s) if self.w.session.has(s) else None
            mark = "✔ " if c and c.ok else ("! " if c else "○ ")
            item = QListWidgetItem(f"{mark}{i + 1}. {s.title}")
            item.setForeground(theme.c(theme.PLAY if c and c.ok else theme.WARN if c else theme.TEXT_DIM))
            self.list.addItem(item)
        self.list.setCurrentRow(current)
        self.list.blockSignals(False)
        s = self.w.session
        lo, hi = s.range()
        ok, why = s.ready()
        self.total.setText(f"{len(s.done)} of {len(VT.SCRIPT)} takes, {s.recorded_seconds / 60:.1f} minutes"
                           + (f", range {lo} to {hi}" if lo else "") + (". Ready to train." if ok else f". {why}"))
        self.completeChanged.emit()

    def step(self) -> VT.Step:
        return VT.SCRIPT[max(0, self.list.currentRow())]

    def _show(self, *_):
        s = self.step()
        self.title.setText(s.title)
        self.how.setText(f"{s.how}  (about {s.seconds} s)")
        self.lyrics.setText(s.lyrics)
        self.lyrics.setVisible(bool(s.lyrics))
        has = self.w.session.has(s)
        self.play.setEnabled(has)
        self.redo.setEnabled(has)
        self.record.setText("Record again" if has else "Record")
        c = self.w.session.check(s) if has else None
        if c is None:
            self.verdict.setText("")
        elif c.ok:
            rng = f", {c.low_note} to {c.high_note}" if c.low_note else ""
            self.verdict.setText(f"Good take: {c.seconds:.0f} s{rng}.")
            self.verdict.setStyleSheet(GOOD)
        else:
            self.verdict.setText("\n".join(c.problems) + "\nRecord it again when you're ready.")
            self.verdict.setStyleSheet(WARN)

    def _toggle(self) -> None:
        if self.rec is None:
            try:
                self.rec = Recorder(self.w.studio.engine)
                self.rec.start()
            except Exception as exc:  # noqa: BLE001
                self.rec = None
                from .widgets import error_reason

                self.verdict.setText(f"Couldn't start recording. {error_reason(exc)} Check Audio > Set up audio.")
                self.verdict.setStyleSheet(BAD)
                return
            self.record.setText("Stop")
            self.list.setEnabled(False)
            self.verdict.setText("Recording... sing now.")
            self.verdict.setStyleSheet("")
            self.timer.start(50)
        else:
            self.timer.stop()
            audio, rate = self.rec.stop(), self.rec.rate
            self.rec = None
            self.meter.setValue(0)
            step = self.step()
            # The check is librosa's pitch analysis, which takes seconds; run in this
            # slot it froze the wizard. It runs on a worker and _checked() takes over
            # on the GUI thread; until then the take, the list and Next wait.
            self._checking = True
            for w in (self.record, self.play, self.redo):
                w.setEnabled(False)
            self.verdict.setText("Checking the take...")
            self.verdict.setStyleSheet("")
            self.completeChanged.emit()
            signals = self._check_signals

            def work() -> None:
                try:
                    check = VT.check_take(audio, rate, step)
                except Exception as exc:  # noqa: BLE001
                    signals.failed.emit(str(exc))
                    return
                signals.done.emit((step, audio, rate, check))

            threading.Thread(target=work, name="take-check", daemon=True).start()

    def _checked(self, payload) -> None:
        step, audio, rate, check = payload
        self._end_check()
        session = self.w.session
        # "Record again" then Stop by mistake replaced a good take with an empty one, for good.
        # Keep the previous take until the new one passes its check or the user says to use it.
        keep_old = False
        if session.has(step) and not check.ok:
            answer = QMessageBox.question(
                self, "Keep the new take?",
                "The new take has problems:\n" + "\n".join(check.problems)
                + "\n\nKeep your previous take instead?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes)
            keep_old = answer == QMessageBox.StandardButton.Yes
        if not keep_old:
            # Session.save() without its check, which has already run (on the worker).
            import soundfile as sf

            sf.write(str(session.path(step)), np.asarray(audio, dtype=np.float32), int(rate),
                     subtype="FLOAT")
            session.checks[step.key] = asdict(check)
            session._write()
        self._fill()
        self._show()

    def _check_failed(self, message: str) -> None:
        self._end_check()
        self._show()
        self.verdict.setText(f"Couldn't check the take, so it was not kept ({message}). "
                             "Record it again.")
        self.verdict.setStyleSheet(BAD)

    def _end_check(self) -> None:
        self._checking = False
        self.list.setEnabled(True)
        self.record.setEnabled(True)
        self.completeChanged.emit()

    def _tick(self) -> None:
        if self.rec is None:
            return
        lv = self.rec.level()
        self.meter.setValue(int(np.clip((20 * np.log10(lv + 1e-6) + 60) / 60 * 100, 0, 100)))
        self.timer_label.setText(f"{self.rec.seconds():.0f} s of about {self.step().seconds} s")

    def _play(self) -> None:
        why = play_file(self.w.studio.engine, self.w.session.path(self.step()))
        if why:
            self.verdict.setText(f"Couldn't play the take back. {why}")
            self.verdict.setStyleSheet(BAD)

    def _delete(self) -> None:
        self.w.session.remove(self.step())
        self._fill()
        self._show()

    def isComplete(self) -> bool:
        return not self._checking and self.w.session is not None and self.w.session.ready()[0]

    def cleanupPage(self) -> None:
        if self.rec is not None:
            self.timer.stop()
            self.rec.stop()
            self.rec = None


# ----------------------------------------------------------------------------
class TrainPage(QWizardPage):
    def __init__(self, w: VoiceTrainingWizard) -> None:
        super().__init__()
        self.w = w
        self.setTitle("Train")
        self.setSubTitle("Your graphics card learns your voice from the session. Longer training sounds "
                         "more like you. The rest of Acapella Studio waits until it finishes; closing this window "
                         "stops the training.")
        v = QVBoxLayout(self)
        self.group = QButtonGroup(self)
        for i, label in enumerate(VT.TRAIN_EPOCHS):
            rb = QRadioButton(label)
            rb.setToolTip(f"Train for this long: {label}. Longer sounds more like you")
            self.group.addButton(rb, i)
            v.addWidget(rb)
            if i == 1:
                rb.setChecked(True)
        self.start = QPushButton("Start training")
        self.start.setToolTip('Start teaching the voice model your voice from the recordings (uses the graphics card)')
        self.start.clicked.connect(self._start)
        self.stop = QPushButton("Stop now and keep what it learned")
        self.stop.setToolTip('Stop training early; the voice keeps what it has learned so far')
        self.stop.clicked.connect(lambda: VT.request_stop(self.w.voice))
        self.stop.setEnabled(False)
        row = QHBoxLayout()
        row.addWidget(self.start)
        row.addWidget(self.stop)
        row.addStretch(1)
        v.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        v.addWidget(self.bar)
        self.status = _wrap("")
        v.addWidget(self.status)
        v.addStretch(1)
        self.sig = _Signals()
        self.sig.progress.connect(lambda f, m: (self.bar.setValue(int(f * 1000)), self.status.setText(m)))
        self.sig.done.connect(self._done)
        self.sig.failed.connect(self._failed)
        self.running = False
        self.cancel = threading.Event()

    def initializePage(self) -> None:
        info = VT.trained_info(self.w.voice)
        self.status.setText(f"Already trained {info.get('epoch')} rounds; training again continues from there."
                            if info else "")

    def _start(self) -> None:
        label = self.group.checkedButton().text()
        epochs = VT.TRAIN_EPOCHS[label]
        info = VT.trained_info(self.w.voice)
        if info:
            epochs += int(info.get("epoch", 0))
        self.running = True
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        self.completeChanged.emit()
        self.cancel.clear()

        def work() -> None:
            try:
                self.sig.done.emit(VT.train(self.w.voice, epochs, self.sig.progress.emit, self.cancel))
            except Exception as exc:  # noqa: BLE001
                self.sig.failed.emit(str(exc))

        threading.Thread(target=work, name="voice-training", daemon=True).start()

    def _done(self, result) -> None:
        self.running = False
        self.w.result = result
        self.start.setEnabled(True)
        self.start.setText("Train more")
        self.stop.setEnabled(False)
        t = result.get("training", {})
        self.status.setText(f"Trained: {t.get('epochs')} rounds on {t.get('slices')} pieces of your singing "
                            f"in {t.get('minutes')} min.")
        self.status.setStyleSheet(GOOD)
        self.completeChanged.emit()

    def _failed(self, message: str) -> None:
        self.running = False
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        self.status.setText(f"Training stopped: {message}")
        self.status.setStyleSheet(BAD)
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return not self.running and bool(VT.trained_info(self.w.voice))

    def cleanupPage(self) -> None:
        if self.running:
            self.cancel.set()


# ----------------------------------------------------------------------------
class DonePage(QWizardPage):
    def __init__(self, w: VoiceTrainingWizard) -> None:
        super().__init__()
        self.w = w
        self.setTitle("Your voice is trained")
        v = QVBoxLayout(self)
        self.text = _wrap("")
        v.addWidget(self.text)
        v.addStretch(1)

    def initializePage(self) -> None:
        info = VT.trained_info(self.w.voice)
        lo, hi = self.w.session.range() if self.w.session else ("", "")
        self.text.setText(
            f"“{self.w.voice}” is trained ({info.get('epoch', '?')} rounds, {info.get('trained', '')})."
            + (f" Your recorded range: {lo} to {hi}." if lo else "")
            + "\n\nAI > Sing tracks in an AI voice now uses it automatically: each part is sung, "
            "then re-voiced with your trained model.\n\nTo improve it later: record any takes again, "
            "or add more, and train again; it carries on from where it got to.")
