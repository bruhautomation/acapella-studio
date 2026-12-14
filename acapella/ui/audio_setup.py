"""Guided audio setup: pick the box you sing into, and Acapella Studio picks the driver.

Pages: Interface -> Channels (live input meter, test tone) -> Buffer (10 s glitch
test) -> Latency (the existing calibration) -> Summary. Runs on first launch and
from Audio settings > "Set up audio...". The decisions live in
``acapella/audio/setup.py``; this is only the conversation around them.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QRadioButton, QScrollArea, QVBoxLayout, QWidget, QWizard, QWizardPage,
)

from ..audio import devices as dv
from ..audio import setup as su
from . import theme

GLITCH_TEST_SECONDS = 10.0


def _wrap(text: str, style: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if style:
        label.setStyleSheet(style)
    return label


WARN = f"color: {theme.WARN};"
GOOD = f"color: {theme.PLAY};"
BAD = f"color: {theme.RECORD};"
NOTE = f"color: {theme.TEXT_DIM};"

#: The wizard in Acapella Studio's own colours. Classic style draws the title and subtitle
#: inside the page (no white Windows banner), so the app stylesheet reaches all of it.
WIZARD_STYLE = f"""
QWizard, QWizardPage, QScrollArea, QScrollArea > QWidget > QWidget {{
    background: {theme.BG}; color: {theme.TEXT};
}}
QWizard QLabel#qt_wizard_title, QLabel[wizardTitle="true"] {{
    color: {theme.TEXT}; font-size: 16px; font-weight: 600;
}}
QWizard QLabel#qt_wizard_subtitle {{ color: {theme.TEXT_DIM}; }}
QWizard QFrame#qt_wizard_line {{ color: {theme.LINE}; }}
QWizard QPushButton {{
    background: {theme.BG_RAISED}; color: {theme.TEXT}; border: 1px solid {theme.LINE};
    border-radius: 6px; padding: 6px 16px; min-width: 72px;
}}
QWizard QPushButton:hover {{ background: {theme.BG_HOVER}; }}
QWizard QPushButton:default {{ border-color: {theme.ACCENT}; }}
QWizard QPushButton:disabled {{ color: {theme.TEXT_FAINT}; }}
QRadioButton {{ color: {theme.TEXT}; spacing: 8px; }}
QProgressBar {{ background: {theme.BG_DEEP}; border: 1px solid {theme.LINE}; border-radius: 4px; }}
QProgressBar::chunk {{ background: {theme.PLAY}; border-radius: 3px; }}
"""

#: What exclusive Windows audio costs, in the user's terms.
EXCLUSIVE_COST = ("While Acapella Studio is open, other apps (FL Studio, the browser) can't use "
                  "this device. Choose “shared” if you need them at the same time.")


class _Signals(QObject):
    latency_done = Signal(object)
    latency_failed = Signal(str)


class AudioSetupWizard(QWizard):
    PAGE_INTERFACE, PAGE_CHANNELS, PAGE_BUFFER, PAGE_LATENCY, PAGE_MIDI, PAGE_SUMMARY = range(6)

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Set up audio")
        # Classic: title and subtitle are drawn in the page, so the dark stylesheet
        # applies everywhere instead of a white Windows banner.
        self.setWizardStyle(QWizard.WizardStyle.ClassicStyle)
        self.setStyleSheet(WIZARD_STYLE)
        self.setMinimumSize(720, 560)
        self.types: list[dict] = []
        self.boxes: list[su.Hardware] = []
        self.option: su.Option | None = None
        self.hardware: su.Hardware | None = None
        self.input_channel = 0
        self.block = 256
        self.glitch_result = ""
        self.latency_result = ""
        self.problem: su.Problem | None = None
        self.setPage(self.PAGE_INTERFACE, InterfacePage(self))
        self.setPage(self.PAGE_CHANNELS, ChannelsPage(self))
        self.setPage(self.PAGE_BUFFER, BufferPage(self))
        self.setPage(self.PAGE_LATENCY, LatencyPage(self))
        self.setPage(self.PAGE_MIDI, MidiPage(self))
        self.setPage(self.PAGE_SUMMARY, SummaryPage(self))
        self.finished.connect(self._on_finished)

    # -- devices ----------------------------------------------------------
    def scan(self) -> None:
        engine = self.studio.engine
        self.types = []
        if getattr(engine, "realtime", False):
            try:
                self.types = engine.call("devices").get("types", [])
            except Exception:  # noqa: BLE001 - fall back to what Windows lists
                self.types = []
        if not self.types:
            # Through the Studio: a bare PortAudio rescan destroys every open stream, the engine's too.
            self.types = su.types_from_portaudio(self.studio.available_devices(True))
        self.boxes = su.catalog(self.types)

    def apply(self, block: int | None = None, exclusive: bool | None = None) -> bool:
        """Open the chosen option through the Studio. Sets self.problem on failure."""
        self.problem = None
        opt = self.option
        if opt is None:
            return False
        devices = self.studio.available_devices(True)       # closes and reopens the engine around the rescan
        inp, out = su.resolve(opt, devices)
        name = self.hardware.name if self.hardware else (opt.output or opt.input)
        if out is None:
            # Listed by the engine but not loadable by Windows' device list: for an
            # ASIO driver that almost always means its box isn't plugged in.
            listed = su.present(opt, self.types) and opt.driver != "ASIO"
            self.problem = su.explain("not found", name, present=listed)
            return False
        s = self.studio.project.settings
        s.input_device = inp.label("in") if inp else ""
        s.output_device = out.label("out")
        s.exclusive_mode = opt.exclusive if exclusive is None else exclusive
        s.block_size = int(block or self.block)
        if s.sample_rate not in (44100, 48000):
            s.sample_rate = 48000
        status = self.studio.apply_audio_settings()
        if status.ready:
            return True
        shared_works = None
        if opt.driver == "Windows Audio (Exclusive Mode)":
            s.exclusive_mode = False
            shared_works = self.studio.apply_audio_settings().ready
            s.exclusive_mode = True
        self.problem = su.explain(status.message, name, present=su.present(opt, self.types),
                                  exclusive=opt.exclusive, shared_works=shared_works,
                                  asio=opt.driver == "ASIO")
        return False

    def _on_finished(self, result: int) -> None:
        # Closed part-way: a glitch test would keep the song playing for up to 10 s, and the
        # Channels page's 50 ms meter timer would run on for good.
        buffer_page = self.page(self.PAGE_BUFFER)
        if buffer_page is not None and buffer_page.timer.isActive():
            buffer_page._stop()
        channels_page = self.page(self.PAGE_CHANNELS)
        if channels_page is not None:
            channels_page.timer.stop()
        engine = self.studio.engine
        if hasattr(engine, "meter_input"):
            engine.meter_input(False)
        if self.parent() is not None:
            # Its parent window would keep it (and its pages) for the rest of the session;
            # a parentless one goes with its caller's reference.
            self.deleteLater()
        if result == QWizard.DialogCode.Accepted:
            self.studio.prefs.audio_configured = True
            self.studio.prefs.save()


# ----------------------------------------------------------------------------
class InterfacePage(QWizardPage):
    def __init__(self, wizard: AudioSetupWizard) -> None:
        super().__init__()
        self.w = wizard
        self.setTitle("What do you sing into?")
        self.setSubTitle("Pick your mic or interface. Best driver preselected.")
        self.setToolTip("Pick your microphone or audio interface. Acapella Studio picks the right driver for it; the "
                        "recommended one is already selected.")
        layout = QVBoxLayout(self)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(self.scroll, 1)
        row = QHBoxLayout()
        self.rescan = QPushButton("Rescan")
        self.rescan.setToolTip("Look again, for example after plugging something in")
        self.rescan.clicked.connect(self._populate)
        row.addWidget(self.rescan)
        row.addStretch(1)
        layout.addLayout(row)
        self.problem = _wrap("", BAD)
        layout.addWidget(self.problem)
        self.group = QButtonGroup(self)
        self.group.buttonToggled.connect(lambda *_: self.completeChanged.emit())
        self.group.buttonToggled.connect(lambda *_: self.problem.setText(""))  # a new choice, a clean slate
        self.options: dict[int, tuple[su.Hardware, su.Option]] = {}

    def initializePage(self) -> None:
        self._populate()

    def _populate(self) -> None:
        self.w.scan()
        for b in self.group.buttons():
            self.group.removeButton(b)
        self.options.clear()
        holder = QWidget()
        v = QVBoxLayout(holder)
        current_out = self.w.studio.project.settings.output_device
        chosen = None
        fallback = None
        for box in self.w.boxes:
            title = QLabel(box.name)
            title.setStyleSheet("font-weight: 600; font-size: 13px; margin-top: 8px;")
            v.addWidget(title)
            hint = {"usb-mic": "USB microphone", "interface": "Audio interface",
                    "builtin": "Built into the computer or screen", "wrapper": "Software driver",
                    }.get(box.kind, "")
            if hint:
                v.addWidget(_wrap(hint, "color: #8a93a3; margin-left: 2px;"))
            if not box.has_input:
                v.addWidget(_wrap("Playback only (no microphone input)", "color: #8a93a3;"))
            for opt in box.options:
                # "What do you sing into?" with a speaker-only device marked "recommended" (HDMI, digital
                # outputs) read as advice to sing into it: there it is only the better of its drivers.
                best = "   — recommended" if box.has_input else "   — its better driver"
                text = opt.label + (best if opt.recommended else "")
                rb = QRadioButton(text)
                rb.setToolTip(f"Use {opt.label} on {box.name} for recording and playback" if box.has_input
                              else f"Use {opt.label} on {box.name} for playback only: it has no "
                                   f"microphone input, so nothing can be recorded through it")
                idx = len(self.options)
                self.options[idx] = (box, opt)
                self.group.addButton(rb, idx)
                v.addWidget(rb)
                if opt.warning:
                    note = _wrap("    Not recommended (hover for why)", WARN)
                    note.setToolTip(opt.warning)
                    v.addWidget(note)
                elif opt.exclusive and opt.driver != "ASIO":
                    note = _wrap("    Lowest delay; other apps can't use it.", NOTE)
                    note.setToolTip("Lowest delay. " + EXCLUSIVE_COST)
                    v.addWidget(note)
                elif not opt.exclusive:
                    v.addWidget(_wrap("    Works alongside other apps; a little more delay.", NOTE))
                if chosen is None and opt.recommended and box.has_input and box.kind in ("interface", "usb-mic"):
                    chosen = rb
                if fallback is None and opt.recommended and box.has_input:
                    fallback = rb
                if opt.output and opt.output in current_out and opt.exclusive == \
                        self.w.studio.project.settings.exclusive_mode:
                    chosen = rb
        v.addStretch(1)
        self.scroll.setWidget(holder)
        chosen = chosen or fallback
        if chosen is not None:
            chosen.setChecked(True)
        self.problem.setText("")
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return self.group.checkedId() >= 0

    def validatePage(self) -> bool:
        box, opt = self.options[self.group.checkedId()]
        self.w.hardware, self.w.option = box, opt
        self.w.block = su.recommended_buffer(opt)
        self.problem.setText("Opening it...")
        self.repaint()
        if self.w.apply():
            self.problem.setText("")
            return True
        self.problem.setText(str(self.w.problem))
        return False


# ----------------------------------------------------------------------------
class ChannelsPage(QWizardPage):
    def __init__(self, wizard: AudioSetupWizard) -> None:
        super().__init__()
        self.w = wizard
        self.setTitle("Check the microphone and the speakers")
        self.setSubTitle("Pick the mic input, then say something.")
        self.setToolTip("Choose the input your microphone is plugged into, then say something: the bar should "
                        "move. Then play the test tone.")
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Microphone input"))
        self.input = QComboBox()
        self.input.setToolTip('The input your microphone is plugged into. Say something: the level bar should move')
        self.input.currentIndexChanged.connect(self._input_changed)
        row.addWidget(self.input, 1)
        layout.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Speakers / headphones"))
        self.output = QComboBox()
        self.output.addItem("Outputs 1–2 (left and right)")
        self.output.setEnabled(False)
        self.output.setToolTip("Acapella Studio plays on the first pair of outputs")
        row.addWidget(self.output, 1)
        layout.addLayout(row)
        layout.addWidget(_wrap("Say something:"))
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(18)
        layout.addWidget(self.meter)
        self.heard = _wrap("")
        layout.addWidget(self.heard)
        self.tone = QPushButton("Play test tone")
        self.tone.setToolTip('Play a short tone through the chosen output, to check you can hear it')
        self.tone.clicked.connect(self._play_tone)
        layout.addWidget(self.tone, 0, Qt.AlignmentFlag.AlignLeft)
        self.tone_note = _wrap("")
        layout.addWidget(self.tone_note)
        layout.addStretch(1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.loudest = 0.0

    def initializePage(self) -> None:
        self.input.blockSignals(True)
        self.input.clear()
        s = self.w.studio.project.settings
        inp = dv.find_by_name(s.input_device, "in", dv.list_devices())
        n = max(1, inp.max_input_channels if inp else 1)
        for ch in range(n):
            self.input.addItem(f"Input {ch + 1}", ch)
        self.input.setCurrentIndex(min(self.w.input_channel, n - 1))
        self.input.blockSignals(False)
        self.input.setEnabled(inp is not None)
        if inp is None:
            self.heard.setText("This choice has no microphone input; you can still play, not record.")
        self._input_changed()
        self.loudest = 0.0
        self.timer.start(50)

    def cleanupPage(self) -> None:
        self.timer.stop()

    def validatePage(self) -> bool:
        self.timer.stop()
        return True

    def _input_changed(self) -> None:
        ch = int(self.input.currentData() or 0)
        self.w.input_channel = ch
        engine = self.w.studio.engine
        engine.monitor_channel = ch
        if hasattr(engine, "meter_input"):
            engine.meter_input(True, ch)
        try:
            self.w.studio.set_default_input(ch)
        except Exception:  # noqa: BLE001 - older studios
            pass

    def _tick(self) -> None:
        peak = float(getattr(self.w.studio.engine, "input_peak", 0.0) or 0.0)
        self.loudest = max(self.loudest * 0.995, peak)
        db = 20 * np.log10(max(peak, 1e-6))
        self.meter.setValue(int(np.clip((db + 60.0) / 60.0 * 100.0, 0, 100)))
        if self.loudest > 0.5:
            self.heard.setText("Loud and clear (if the bar hits the end, turn the gain on the "
                               "microphone or interface down a little).")
            self.heard.setStyleSheet(GOOD)
        elif self.loudest > 0.02:
            self.heard.setText("Heard you.")
            self.heard.setStyleSheet(GOOD)
        else:
            self.heard.setText("Nothing yet. Check the input number, that the microphone is "
                               "plugged in, and its gain or mute button.")
            self.heard.setStyleSheet("")

    def _play_tone(self) -> None:
        engine = self.w.studio.engine
        sr = int(getattr(engine, "sample_rate", 48000) or 48000)
        t = np.arange(int(sr * 1.0)) / sr
        tone = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        fade = int(0.02 * sr)
        tone[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        tone[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        engine.preview(np.stack([tone, tone], axis=1))
        self.tone_note.setText("You should have heard a one-second beep. If not, check that the "
                               "speakers or headphones are plugged into this device and turned up.")


# ----------------------------------------------------------------------------
class BufferPage(QWizardPage):
    def __init__(self, wizard: AudioSetupWizard) -> None:
        super().__init__()
        self.w = wizard
        self.setTitle("How much safety margin?")
        self.setSubTitle("Smaller buffers: less delay, more risk of crackles.")
        self.setToolTip(su.BUFFER_EXPLANATION)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Buffer size"))
        self.size = QComboBox()
        self.size.setToolTip('Buffer size: bigger is safer against crackles and dropouts, smaller feels more immediate')
        row.addWidget(self.size, 1)
        layout.addLayout(row)
        self.recommend = _wrap("")
        layout.addWidget(self.recommend)
        self.test = QPushButton(f"Run a {GLITCH_TEST_SECONDS:.0f}-second glitch test")
        self.test.setToolTip('Run the audio at this buffer size for a few seconds and count any glitches, to see whether it is safe')
        self.test.clicked.connect(self._run_test)
        layout.addWidget(self.test, 0, Qt.AlignmentFlag.AlignLeft)
        self.progress = QProgressBar()
        self.progress.setRange(0, int(GLITCH_TEST_SECONDS * 10))
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.result = _wrap("")
        layout.addWidget(self.result)
        layout.addStretch(1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._t0 = 0.0
        self._x0 = 0

    def initializePage(self) -> None:
        rec = su.recommended_buffer(self.w.option)
        sr = int(self.w.studio.project.settings.sample_rate or 48000)
        self.size.clear()
        for n in su.BUFFER_CHOICES:
            self.size.addItem(su.buffer_note(n, sr) + ("   — recommended" if n == rec else ""), n)
        self.size.setCurrentIndex(su.BUFFER_CHOICES.index(rec) if rec in su.BUFFER_CHOICES else 2)
        self.recommend.setText(f"Recommended for {self.w.option.label if self.w.option else 'this device'}: "
                               f"{rec}. If the test finds glitches, pick the next size up.")
        self.result.setText("")

    def cleanupPage(self) -> None:
        self._stop()

    def validatePage(self) -> bool:
        self._stop()
        self.w.block = int(self.size.currentData())
        if self.w.studio.project.settings.block_size != self.w.block or not self.w.studio.audio.ready:
            if not self.w.apply(block=self.w.block):
                self.result.setText(str(self.w.problem))
                self.result.setStyleSheet(BAD)
                return False
        return True

    def _run_test(self) -> None:
        self.w.block = int(self.size.currentData())
        self.result.setText("Starting...")
        self.result.setStyleSheet("")
        if not self.w.apply(block=self.w.block):
            self.result.setText(str(self.w.problem))
            self.result.setStyleSheet(BAD)
            return
        engine = self.w.studio.engine
        self._x0 = int(getattr(engine, "xruns", 0))
        self._t0 = time.monotonic()
        # Play the song (or silence) so the device works as it will in use.
        try:
            self.w.studio.play(0.0)
        except Exception:  # noqa: BLE001 - an empty song still runs the device
            pass
        self.test.setEnabled(False)
        self.progress.setVisible(True)
        self.result.setText("Listening for glitches...")
        self.timer.start(100)

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._t0
        self.progress.setValue(int(min(GLITCH_TEST_SECONDS, elapsed) * 10))
        if elapsed >= GLITCH_TEST_SECONDS:
            self._finish()

    def _finish(self) -> None:
        self._stop()
        engine = self.w.studio.engine
        glitches = int(getattr(engine, "xruns", 0)) - self._x0
        under = getattr(engine, "underruns", None)
        if glitches <= 0:
            self.w.glitch_result = f"{self.w.block}: no glitches in {GLITCH_TEST_SECONDS:.0f} s"
            self.result.setText(f"No glitches in {GLITCH_TEST_SECONDS:.0f} seconds at {self.w.block}. "
                                "You can try a smaller size for less delay, or keep this one.")
            self.result.setStyleSheet(GOOD)
        else:
            detail = f" ({under} dropouts in playback)" if under is not None else ""
            self.w.glitch_result = f"{self.w.block}: {glitches} glitch(es){detail}"
            self.result.setText(f"{glitches} glitch(es) in {GLITCH_TEST_SECONDS:.0f} seconds at "
                                f"{self.w.block}{detail}. Pick the next size up and test again.")
            self.result.setStyleSheet(WARN)

    def _stop(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
        try:
            self.w.studio.stop()
        except Exception:  # noqa: BLE001
            pass
        self.test.setEnabled(True)
        self.progress.setVisible(False)


# ----------------------------------------------------------------------------
class LatencyPage(QWizardPage):
    def __init__(self, wizard: AudioSetupWizard) -> None:
        super().__init__()
        self.w = wizard
        self.setTitle("Line up your recordings")
        self.setSubTitle("Measure how late recordings arrive.")
        self.setToolTip("Acapella Studio plays three short sweeps and listens for them, to measure how "
                         "late recordings arrive. Hold the microphone near the speakers (or put "
                         "headphones next to it), turn the volume up a little, and press Measure. "
                         "You can skip this and do it later from Audio settings.")
        layout = QVBoxLayout(self)
        self.measure = QPushButton("Measure")
        self.measure.setToolTip('Play three short sweeps and listen for them, to measure how late recordings arrive so takes line up with the music')
        self.measure.clicked.connect(self._measure)
        layout.addWidget(self.measure, 0, Qt.AlignmentFlag.AlignLeft)
        self.result = _wrap("")
        layout.addWidget(self.result)
        layout.addStretch(1)
        self._signals = _Signals()
        self._signals.latency_done.connect(self._done)
        self._signals.latency_failed.connect(self._failed)
        self._probe: dict | None = None

    def _measure(self) -> None:
        self.measure.setEnabled(False)
        self.result.setText("Measuring... you will hear three short sweeps.")
        self.result.setStyleSheet("")
        ch = self.w.input_channel
        studio, signals = self.w.studio, self._signals
        # The device is freed and the song read here, on the GUI thread; the
        # worker only measures, and the result is stored in _done.
        try:
            self._probe = studio.begin_audio_probe("configure an input and output device first")
        except Exception as exc:  # noqa: BLE001
            self._probe = None
            self._failed(str(exc))
            return
        probe = self._probe

        def work() -> None:
            try:
                signals.latency_done.emit(studio.measure_latency(ch, probe=probe))
            except Exception as exc:  # noqa: BLE001
                signals.latency_failed.emit(str(exc))

        threading.Thread(target=work, daemon=True, name="audio-measure").start()

    def _reopen(self) -> None:
        probe, self._probe = self._probe, None
        if probe is not None:
            self.w.studio.end_audio_probe(probe)

    def _done(self, result) -> None:
        self._reopen()
        if hasattr(result, "trustworthy"):
            self.w.studio.store_latency(result)
        self.measure.setEnabled(True)
        ms = getattr(result, "milliseconds", None)
        if ms is not None:
            sure = "" if getattr(result, "trustworthy", True) else " (not very sure: try again a bit louder)"
            text = f"recordings arrive {ms:.1f} ms late; Acapella Studio will shift them back{sure}"
        else:
            text = str(result)
        self.w.latency_result = text
        self.result.setText(f"Done: {text}")
        self.result.setStyleSheet(GOOD)

    def _failed(self, message: str) -> None:
        self._reopen()
        self.measure.setEnabled(True)
        self.w.latency_result = "not measured"
        self.result.setText(f"That didn't work: {message}. Make sure the microphone can hear the "
                            "speakers, then try again, or skip this step.")
        self.result.setStyleSheet(WARN)


# ----------------------------------------------------------------------------
class MidiPage(QWizardPage):
    """Optional: a MIDI keyboard for instrument tracks, with a light to prove it works."""

    def __init__(self, wizard: AudioSetupWizard) -> None:
        super().__init__()
        self.w = wizard
        self.setTitle("A MIDI keyboard? (optional)")
        self.setSubTitle("Optional: pick a MIDI keyboard and play a key.")
        self.setToolTip("If you have a MIDI keyboard or controller, choose it here and play a key: the light "
                        "flashes. No keyboard? Just press Next.")
        from .midi_panel import MidiPanel

        layout = QVBoxLayout(self)
        self.panel = MidiPanel(wizard.studio)
        layout.addWidget(self.panel)
        layout.addStretch(1)

    def initializePage(self) -> None:
        self.panel.refresh()


class SummaryPage(QWizardPage):
    def __init__(self, wizard: AudioSetupWizard) -> None:
        super().__init__()
        self.w = wizard
        self.setTitle("All set")
        layout = QVBoxLayout(self)
        self.text = _wrap("")
        layout.addWidget(self.text)
        layout.addStretch(1)

    def initializePage(self) -> None:
        w = self.w
        st = w.studio
        s = st.project.settings
        engine = "real-time engine" if getattr(st, "realtime", False) else "classic engine"
        lines = [
            f"Device: {w.hardware.name if w.hardware else '?'}",
            f"Driver: {w.option.label if w.option else '?'}",
            *([f"Note: {EXCLUSIVE_COST}"] if w.option and w.option.exclusive else []),
            f"Microphone: input {w.input_channel + 1}",
            f"Buffer: {s.block_size} samples at {s.sample_rate} Hz ({1000.0 * s.block_size / (s.sample_rate or 48000):.1f} ms)",
            f"Glitch test: {w.glitch_result or 'not run'}",
            f"Recording alignment: {w.latency_result or 'not measured'}",
            f"Playing through: {engine}",
            "",
            "Change any of this later in Audio > Audio settings, or run this again with "
            "“Set up audio...”.",
        ]
        self.text.setText("\n".join(lines))
