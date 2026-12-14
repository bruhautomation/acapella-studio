"""Audio setup, MIDI import and export dialogs."""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QScrollArea,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..audio import asio
from ..audio import devices as dv
from ..core.model import PartRole
from ..core.studio import Studio
from ..midi.importer import MidiImport, load_midi
from ..midi.parts import TrackPlan, plan_for, split_preview
from . import theme
from .widgets import compact


# ==========================================================================
# Audio settings
# ==========================================================================
class _CalibrationSignals(QObject):
    done = Signal(object)
    failed = Signal(str)
    # The buffer and backend tests: which test ("tune" / "benchmark"), then its rows or error.
    tested = Signal(str, object)
    test_failed = Signal(str, str)
    progress = Signal(str)


#: The song's audio settings the dialog can change, directly or through a test it runs.
_AUDIO_FIELDS = (
    "input_device", "output_device", "sample_rate", "block_size", "exclusive_mode",
    "latency_mode", "input_latency_samples", "output_latency_samples", "latency_samples_rate",
    "default_input_channel",
)
#: And the machine preferences: the same fields (apply_audio_settings copies them there), and two more.
_AUDIO_PREFS = _AUDIO_FIELDS + ("ask_keep_take", "audio_engine")


class AudioSettingsDialog(QDialog):
    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Audio settings")
        self.setMinimumWidth(560)
        self._signals = _CalibrationSignals()
        self._signals.done.connect(self._calibration_done)
        self._signals.failed.connect(self._calibration_failed)
        self._signals.tested.connect(self._test_done)
        self._signals.test_failed.connect(self._test_failed)
        self._signals.progress.connect(self._test_progress)
        # Cancel promises "close without changing anything", but the tests, the
        # guided setup and Apply and test all change the settings and reopen the
        # device before OK. So what they were is kept here, and reject() puts it back.
        settings = studio.project.settings
        self._opened_with = (
            {name: getattr(settings, name) for name in _AUDIO_FIELDS},
            {name: getattr(studio.prefs, name) for name in _AUDIO_PREFS if hasattr(studio.prefs, name)},
        )
        self._job: dict | None = None          # the measurement running on a worker thread
        self._close_when_idle = False

        # The settings scroll and the buttons stay put: at 749 px the dialog was taller than a 768 px
        # laptop screen less its taskbar, so OK / Apply and test / Cancel were off the bottom.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        root = QVBoxLayout(body)
        root.setSpacing(10)

        device_box = QGroupBox("DEVICE")
        form = QFormLayout(device_box)
        self.input = QComboBox()
        self.input.setToolTip(
            "The microphone or audio interface you record from, such as your "
            "Yeti or Scarlett. ASIO entries usually have the least delay."
        )
        self.output = QComboBox()
        self.output.setToolTip(
            "Where you listen: usually the same interface, with headphones plugged in"
        )
        form.addRow("Input", self.input)
        self.default_input = QComboBox()
        self.default_input.setToolTip(
            "The input every part records from, unless you break a part out to "
            "its own input in its header. Plug your microphone in here once."
        )
        form.addRow("Record from", self.default_input)
        self.input.currentIndexChanged.connect(lambda _i: self._fill_default_inputs())
        form.addRow("Output", self.output)

        self.rate = QComboBox()
        for value in dv.STANDARD_RATES:
            self.rate.addItem(f"{value / 1000:g} kHz", value)
        self.rate.setToolTip(
            "The audio quality setting. 44.1 or 48 kHz is right for singing; higher "
            "uses more computer power for little audible gain."
        )
        form.addRow("Sample rate", self.rate)

        self.block = QComboBox()
        for value in (64, 128, 256, 512, 1024, 2048):
            self.block.addItem(f"{value} frames", value)
        self.block.setToolTip(
            "How much audio is handled at a time. Smaller means less delay in your "
            "headphones but more risk of clicks and dropouts; 256 is a good start."
        )
        form.addRow("Buffer size", self.block)

        self.exclusive = QCheckBox("Take exclusive control of the device (lower latency)")
        self.exclusive.setToolTip(
            "Nothing else on the computer can use the interface while this app has "
            "it, which is what lets the delay be as short as possible"
        )
        form.addRow("", self.exclusive)

        from ..audio import realtime as rt
        self.engine_kind = QComboBox()
        for key in (rt.ENGINE_AUTO, rt.ENGINE_REALTIME, rt.ENGINE_CLASSIC):
            self.engine_kind.addItem(rt.ENGINE_LABELS[key], key)
        current = getattr(studio.prefs, "audio_engine", rt.ENGINE_AUTO)
        self.engine_kind.setCurrentIndex(max(0, self.engine_kind.findData(current)))
        self.engine_kind.setToolTip(
            "Real-time: faders, mutes and effects change the sound on the next audio block, "
            "with no re-render. Classic: the mix is rendered, then played, so every change "
            "takes a moment. Automatic uses real-time when it is installed, and falls back "
            "to classic if it cannot start."
            + ("" if rt.server_available() else " (The real-time engine is not built on this computer.)")
        )
        form.addRow("Engine", self.engine_kind)

        self.ask_keep = QCheckBox("Offer to discard each take")
        self.ask_keep.setToolTip(
            "After every take a notice at the bottom of the window offers Discard and "
            "Discard & go again for a few seconds; the take is kept either way. Off: no "
            "notice (Transport > Discard last take, Ctrl+Backspace, still works)"
        )
        self.ask_keep.setChecked(bool(getattr(studio.prefs, "ask_keep_take", True)))
        form.addRow("", self.ask_keep)

        rescan = self.rescan_button = QPushButton("Rescan devices")
        rescan.setToolTip(
            "Look for audio devices again, for example after plugging in your interface"
        )
        rescan.clicked.connect(lambda: self._populate(refresh=True))
        form.addRow("", rescan)

        guided = self.guided_button = QPushButton("Guided setup (recommended)...")
        guided.setToolTip(
            "Step by step: pick your microphone or interface, check it, test for glitches "
            "and line up recordings. Acapella Studio picks the right driver for you."
        )
        guided.clicked.connect(self._guided_setup)
        form.addRow("", guided)
        root.addWidget(device_box)

        latency_box = QGroupBox("LATENCY COMPENSATION")
        latency = QVBoxLayout(latency_box)
        explain = QLabel(
            "Recorded audio always arrives a little late, and overdubs are only in "
            "time if that delay is accounted for. The driver reports its own figure, "
            "which is right for almost every interface and needs no cable."
        )
        explain.setWordWrap(True)
        explain.setProperty("role", "dim")
        latency.addWidget(explain)
        compact(explain, "Recordings arrive a little late; this corrects it.")

        self.latency_auto = QRadioButton("Use the driver's reported round trip")
        self.latency_manual = QRadioButton("Use a measured value")
        self.latency_auto.setToolTip(
            "Trust the delay figure your interface reports. Right for almost everyone"
        )
        self.latency_manual.setToolTip(
            "Type in, or measure, your own delay figure if takes still land late or early"
        )
        self.latency_auto.toggled.connect(self._latency_mode_changed)
        latency.addWidget(self.latency_auto)

        self.live_latency = QLabel("")
        self.live_latency.setProperty("role", "dim")
        self.live_latency.setContentsMargins(22, 0, 0, 4)
        self.live_latency.setToolTip("The delay your interface is reporting right now")
        latency.addWidget(self.live_latency)
        latency.addWidget(self.latency_manual)

        row = QHBoxLayout()
        row.setContentsMargins(22, 0, 0, 0)
        self.latency_value = QSpinBox()
        self.latency_value.setRange(0, 96000)
        self.latency_value.setSuffix(" samples")
        self.latency_value.setToolTip(
            "How late recordings arrive, in samples (48,000 samples is one second at "
            "48 kHz). Recorded takes are moved earlier by this much."
        )
        row.addWidget(self.latency_value, 1)
        self.measure = QPushButton("Measure with a loopback")
        self.measure.setToolTip(
            "Patch output 1 into input 1 with a cable, or hold the mic near a speaker"
        )
        self.measure.clicked.connect(self._measure)
        row.addWidget(self.measure)
        latency.addLayout(row)

        self.latency_note = QLabel("")
        self.latency_note.setProperty("role", "dim")
        self.latency_note.setWordWrap(True)
        self.latency_note.setToolTip("The result of the last latency measurement")
        latency.addWidget(self.latency_note)
        root.addWidget(latency_box)

        best_box = QGroupBox("FIND THE BEST SETUP")
        best = QVBoxLayout(best_box)
        best_explain = QLabel(
            "Which backend is fastest depends on the driver, not on reputation. "
            "This opens every route to your interface in turn and measures what "
            "each one actually does, then offers to use the winner."
        )
        best_explain.setWordWrap(True)
        best_explain.setProperty("role", "dim")
        best.addWidget(best_explain)
        compact(best_explain, "Measures every driver route and picks the fastest.")

        best_row = QHBoxLayout()
        self.benchmark_button = QPushButton("Test every backend")
        self.benchmark_button.setToolTip(
            "Try each way of talking to your interface (ASIO, WASAPI and so on) and "
            "measure which has the least delay. Takes a few seconds."
        )
        self.benchmark_button.clicked.connect(self._benchmark)
        best_row.addWidget(self.benchmark_button)
        self.panel_button = QPushButton("Driver control panel...")
        self.panel_button.setToolTip(
            "Open the interface's own ASIO settings, where its buffer size lives"
        )
        self.panel_button.clicked.connect(self._control_panel)
        best_row.addWidget(self.panel_button)
        best_row.addStretch(1)
        best.addLayout(best_row)

        self.benchmark_result = QLabel("")
        self.benchmark_result.setFont(theme.mono_font(8))
        self.benchmark_result.setWordWrap(True)
        self.benchmark_result.setToolTip("What the backend test measured")
        best.addWidget(self.benchmark_result)
        root.addWidget(best_box)

        tune_box = QGroupBox("BUFFER SIZE")
        tune = QVBoxLayout(tune_box)
        tune_explain = QLabel(
            "A smaller buffer means less delay but more chance of dropouts. This "
            "tries each size on your interface and reports what it actually did."
        )
        tune_explain.setWordWrap(True)
        tune_explain.setProperty("role", "dim")
        tune.addWidget(tune_explain)
        compact(tune_explain, "Smaller buffers: less delay, more risk of dropouts.")

        tune_row = QHBoxLayout()
        self.tune_button = QPushButton("Test buffer sizes")
        self.tune_button.setToolTip(
            "Try each buffer size on your interface and report which run without "
            "dropouts, so you can pick the smallest safe one"
        )
        self.tune_button.clicked.connect(self._tune)
        tune_row.addWidget(self.tune_button)
        self.tune_result = QLabel("")
        self.tune_result.setFont(theme.mono_font(8))
        self.tune_result.setWordWrap(True)
        self.tune_result.setToolTip("What the buffer size test measured")
        tune_row.addWidget(self.tune_result, 1)
        tune.addLayout(tune_row)
        root.addWidget(tune_box)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setToolTip("Use these settings and close")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip(
            "Close without changing anything"
        )
        test = buttons.addButton("Apply and test", QDialogButtonBox.ButtonRole.ActionRole)
        test.setToolTip(
            "Start the audio with these settings now, keeping this window open, "
            "so you can check they work"
        )
        test.clicked.connect(self._apply)
        self.apply_button = test
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        buttons.setContentsMargins(10, 0, 10, 0)
        outer.addWidget(buttons)
        screen = self.screen().availableGeometry() if self.screen() else None
        want = body.sizeHint().height() + buttons.sizeHint().height() + 30
        if screen is not None:
            self.resize(max(560, body.sizeHint().width() + 24), min(want, int(screen.height() * 0.92)))

        self._populate()

    # ------------------------------------------------------------------
    def _fill_default_inputs(self) -> None:
        """In 1..In N for whichever input device is chosen."""
        devices = getattr(self, "_devices", None) or []
        label = self.input.currentData() or ""
        device = dv.find_by_name(label, "in", devices) if label else None
        count = max(1, device.max_input_channels if device is not None else 2)
        chosen = self.studio.project.settings.default_input_channel
        self.default_input.blockSignals(True)
        self.default_input.clear()
        for channel in range(max(count, chosen + 1)):
            self.default_input.addItem(f"In {channel + 1}", channel)
        self.default_input.setCurrentIndex(max(0, self.default_input.findData(chosen)))
        self.default_input.blockSignals(False)

    def _populate(self, refresh: bool = False) -> None:
        devices = self.studio.available_devices(refresh)
        self._devices = devices
        settings = self.studio.project.settings

        self.input.clear()
        self.output.clear()
        self.input.addItem("(none)", "")
        for device in sorted(dv.inputs(devices), key=lambda d: (d.rank, d.name)):
            self.input.addItem(device.label("in"), device.label("in"))
        for device in sorted(dv.outputs(devices), key=lambda d: (d.rank, d.name)):
            self.output.addItem(device.label("out"), device.label("out"))

        auto_in, auto_out = dv.best_pair(devices)
        # A saved device that is not connected now (the Focusrite while the Yeti is plugged in) used to
        # leave the input on "(none)" and the output on the first ASIO driver in the list -- a pair that
        # cannot run together, so Apply failed and nothing the user changed was saved.
        saved_in = dv.find_by_name(settings.input_device, "in", devices) if settings.input_device else None
        saved_out = dv.find_by_name(settings.output_device, "out", devices) if settings.output_device else None
        self._missing = [n for n, d in ((settings.input_device, saved_in), (settings.output_device, saved_out))
                         if n and d is None]
        self._select(self.input, (saved_in or auto_in).label("in") if (saved_in or auto_in) else "")
        self._select(self.output, (saved_out or auto_out).label("out") if (saved_out or auto_out) else "")

        self._fill_default_inputs()
        index = self.rate.findData(settings.sample_rate)
        self.rate.setCurrentIndex(index if index >= 0 else 0)
        index = self.block.findData(settings.block_size)
        self.block.setCurrentIndex(index if index >= 0 else 2)
        self.exclusive.setChecked(settings.exclusive_mode)
        self.latency_value.setValue(
            settings.input_latency_samples + settings.output_latency_samples
        )
        auto = settings.latency_mode != "manual"
        self.latency_auto.setChecked(auto)
        self.latency_manual.setChecked(not auto)
        self._latency_mode_changed(auto)
        self._show_status()

    @staticmethod
    def _select(combo: QComboBox, name: str) -> None:
        index = combo.findData(name)
        if index < 0:
            for i in range(combo.count()):
                if name and name.lower() in combo.itemText(i).lower():
                    index = i
                    break
        combo.setCurrentIndex(max(0, index))

    def _show_status(self) -> None:
        status = self.studio.audio
        colour = theme.PLAY if status.ready else theme.WARN
        lines = [status.message]
        if status.warning:
            lines.append(status.warning)
        missing = getattr(self, "_missing", [])
        if missing:
            lines.append("Not connected now: " + ", ".join(sorted({m.split("  [")[0] for m in missing}))
                         + " -- showing the best device that is. Press OK to use it.")
        if not dv.asio_available():
            lines.append(
                "ASIO is not available in this build of PortAudio; WASAPI in exclusive "
                "mode is the low-latency path here."
            )
        self.status.setText("\n".join(lines))
        self.status.setStyleSheet(f"color:{colour};")

    # ------------------------------------------------------------------
    def _benchmark(self) -> None:
        self._run_test("benchmark")

    def _show_benchmark(self, rows: list, stopped: bool) -> None:
        lines = []
        for row in rows:
            if not row["ok"]:
                lines.append(f"{row['label']:<26} unavailable: {row['reason'][:34]}")
                continue
            lines.append(
                f"{row['label']:<26} {row['sample_rate'] // 1000:>3} kHz "
                f"{row['round_trip_ms']:6.1f} ms{'' if row['trustworthy'] else '?'}  "
                f"±{row['jitter_ms']:4.1f}  "
                f"{row['xruns']} dropout{'s' if row['xruns'] != 1 else ''}"
            )
        if stopped:
            lines.append("Stopped before every backend was tested.")
        lines.append("")
        lines.append(
            "? = the driver only estimates this. ASIO must report its true "
            "latency, the Windows APIs need not — a loopback test settles it."
        )
        self.benchmark_result.setText("\n".join(lines))

        winner = next((r for r in rows if r["ok"]), None)
        if winner is None or stopped:
            return

        answer = QMessageBox.question(
            self, "Use the fastest setup?",
            f"{winner['label']} at {winner['sample_rate']} Hz measured "
            f"{winner['round_trip_ms']:.1f} ms round trip with "
            f"±{winner['jitter_ms']:.1f} ms of variation.\n\nUse it?",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.studio.use_backend(winner["candidate"], winner["sample_rate"])
        self._populate()

    def _control_panel(self) -> None:
        """Open the interface's own driver settings, where its buffer lives."""
        devices = self.studio.available_devices()
        out = dv.find_by_name(self.output.currentData() or "", "out", devices)
        inp = dv.find_by_name(self.input.currentData() or "", "in", devices)
        device = next((d for d in (out, inp) if d is not None and d.is_asio), None)
        if device is None:
            QMessageBox.information(
                self, "Driver control panel",
                "Only ASIO drivers have a control panel. Choose the ASIO version "
                "of your interface above, or use Focusrite Control for the rest.",
            )
            return
        was_open = self.studio.engine.is_open
        self.studio.engine.close()          # the driver will not show it while busy
        error = asio.show_control_panel(device.index)
        if was_open:
            self.studio.apply_audio_settings()
        if error:
            QMessageBox.warning(self, "Driver control panel", error)
        else:
            self._populate()

    def _latency_mode_changed(self, auto: bool) -> None:
        self.latency_value.setEnabled(not auto)
        self.measure.setEnabled(not auto)
        summary = self.studio.latency_summary()
        # The status line stays short; the full figure and how it was found are its tooltip.
        short = "Waiting for the driver's figure." if summary.startswith("waiting for the driver") else summary
        self.live_latency.setText(short)
        self.live_latency.setToolTip(summary)

    def _tune(self) -> None:
        self._run_test("tune")

    def _show_tune(self, rows: list, stopped: bool) -> None:
        lines = []
        for row in rows:
            if not row.get("ok"):
                lines.append(f"{row['block']:>5}  refused")
                continue
            lines.append(
                f"{row['block']:>5}  {row['round_trip_ms']:5.1f} ms  "
                f"±{row.get('jitter_ms', float('nan')):.1f}  "
                f"{row['xruns']} dropout{'s' if row['xruns'] != 1 else ''}"
            )
        best = next((r for r in rows if r.get("ok") and r.get("xruns") == 0), None)
        if stopped:
            lines.append("Stopped before every size was tried.")
        elif best:
            index = self.block.findData(best["block"])
            if index >= 0:
                self.block.setCurrentIndex(index)
                lines.append("")
                lines.append(f"Picked {best['block']} frames — press OK to keep it.")
        self.tune_result.setText("\n".join(lines))
        # Deliberately not _populate(): that re-reads settings.block_size, which
        # still holds the size the combo had when the test started (_write_back
        # wrote it), so it put the old buffer back and threw the
        # recommendation away before the user could see it. Nothing else the
        # test touches needs re-reading -- the stream is reopened from
        # the same settings -- so only the status line is refreshed.
        self._show_status()

    # ------------------------------------------------------------------
    # The buffer and backend tests take from 12 seconds to most of a minute.
    # Run in the button's slot they froze the window with no way to stop
    # them, so they run on a worker thread: the worker only opens streams and
    # times them, and everything that reads or changes the song, the
    # preferences or the engine happens here, before it starts and after it
    # reports back through the signals.
    def _run_test(self, kind: str) -> None:
        if self._job is not None:
            if self._job["kind"] == kind:          # the button reads "Stop test" now
                self._job["cancel"].set()
                self._job["label"].setText("Stopping after this measurement...")
            return
        label = self.benchmark_result if kind == "benchmark" else self.tune_result
        self._write_back()
        try:
            probe = self.studio.begin_audio_probe(
                "choose an input and output device first" if kind == "tune" else ""
            )
        except Exception as exc:  # noqa: BLE001
            label.setText(f"The test could not start: {exc}")
            return
        cancel = threading.Event()
        self._start_job(kind, probe, cancel, label)
        label.setText("Getting ready to measure...")
        method = self.studio.benchmark_backends if kind == "benchmark" else self.studio.tune_buffer
        signals = self._signals

        def work() -> None:
            try:
                rows = method(probe=probe, cancel=cancel, progress=signals.progress.emit)
            except Exception as exc:  # noqa: BLE001
                signals.test_failed.emit(kind, str(exc))
                return
            signals.tested.emit(kind, rows)

        threading.Thread(target=work, daemon=True, name=f"audio-{kind}").start()

    def _start_job(self, kind: str, probe: dict, cancel: threading.Event, label: QLabel) -> None:
        button = {"benchmark": self.benchmark_button, "tune": self.tune_button,
                  "measure": self.measure}[kind]
        self._job = {"kind": kind, "probe": probe, "cancel": cancel, "label": label,
                     "button": button, "text": button.text(), "tip": button.toolTip()}
        # Everything else that opens, closes or reconfigures the device waits:
        # the worker has the interface to itself until it reports back.
        for other in (self.benchmark_button, self.tune_button, self.measure, self.panel_button,
                      self.guided_button, self.rescan_button, self.ok_button, self.apply_button):
            other.setEnabled(False)
        if kind != "measure":
            button.setText("Stop test")
            button.setToolTip("Stop after the measurement under way; what was measured is kept")
            button.setEnabled(True)

    def _finish_job(self) -> dict:
        """Back on the GUI thread: reopen the device and give the buttons back."""
        job, self._job = self._job, None
        job["button"].setText(job["text"])
        job["button"].setToolTip(job["tip"])
        for other in (self.benchmark_button, self.tune_button, self.panel_button,
                      self.guided_button, self.rescan_button, self.ok_button, self.apply_button):
            other.setEnabled(True)
        self.measure.setEnabled(not self.latency_auto.isChecked())
        self.studio.end_audio_probe(job["probe"])
        return job

    def _test_progress(self, text: str) -> None:
        if self._job is not None and not self._job["cancel"].is_set():
            self._job["label"].setText(text)

    def _test_done(self, kind: str, rows) -> None:
        job = self._finish_job()
        if self._close_when_idle:
            self.reject()
            return
        stopped = job["cancel"].is_set()
        if kind == "benchmark":
            self._show_benchmark(rows, stopped)
        else:
            self._show_tune(rows, stopped)

    def _test_failed(self, kind: str, message: str) -> None:
        job = self._finish_job()
        if self._close_when_idle:
            self.reject()
            return
        job["label"].setText(f"The test could not run: {message}")
        self._show_status()

    def _write_back(self) -> None:
        settings = self.studio.project.settings
        settings.latency_mode = "manual" if self.latency_manual.isChecked() else "auto"
        settings.input_device = self.input.currentData() or ""
        settings.output_device = self.output.currentData() or ""
        settings.sample_rate = self.rate.currentData()
        settings.block_size = self.block.currentData()
        settings.exclusive_mode = self.exclusive.isChecked()
        settings.input_latency_samples = self.latency_value.value()
        settings.output_latency_samples = 0
        if self.default_input.count():
            self.studio.set_default_input(int(self.default_input.currentData() or 0))
        if self.studio.prefs.ask_keep_take != self.ask_keep.isChecked():
            self.studio.prefs.ask_keep_take = self.ask_keep.isChecked()
            self.studio.prefs.save()

    def _guided_setup(self) -> None:
        from .audio_setup import AudioSetupWizard

        AudioSetupWizard(self.studio, self).exec()
        self._populate(refresh=True)

    def _apply(self) -> None:
        self._write_back()
        kind = self.engine_kind.currentData()
        if kind != getattr(self.studio.prefs, "audio_engine", "auto"):
            self.studio.set_engine_kind(kind)
            if not self.studio.audio.ready:
                self.studio.apply_audio_settings()
        else:
            self.studio.apply_audio_settings()
        self._populate()

    def _accept(self) -> None:
        self._apply()
        self.accept()

    # ------------------------------------------------------------------
    def _measure(self) -> None:
        self._write_back()
        self.studio.apply_audio_settings()
        if not self.studio.audio.ready:
            QMessageBox.warning(self, "Audio", self.studio.audio.message)
            return
        # The device is freed and the song read here; the worker only measures,
        # and the result is stored on the way back (_calibration_done).
        try:
            probe = self.studio.begin_audio_probe("configure an input and output device first")
        except Exception as exc:  # noqa: BLE001
            self._calibration_failed(f"Could not measure: {exc}")
            return
        self._start_job("measure", probe, threading.Event(), self.latency_note)
        self.latency_note.setText("Measuring... you will hear three short sweeps.")
        signals, studio = self._signals, self.studio

        def work() -> None:
            try:
                signals.done.emit(studio.measure_latency(probe=probe))
            except Exception as exc:  # noqa: BLE001
                signals.failed.emit(str(exc))

        threading.Thread(target=work, daemon=True, name="audio-measure").start()

    def _calibration_done(self, result) -> None:
        if self._job is not None:
            self._finish_job()
            self.studio.store_latency(result)
        if self._close_when_idle:
            self.reject()
            return
        self.measure.setEnabled(True)
        if result.trustworthy:
            self.latency_manual.setChecked(True)
            self.latency_value.setValue(result.round_trip_samples)
            self.latency_note.setText(
                f"Measured {result.round_trip_samples} samples "
                f"({result.milliseconds:.1f} ms), confidence {result.confidence:.2f}. "
                f"PortAudio reported {result.reported_samples}."
            )
            self.latency_note.setStyleSheet(f"color:{theme.PLAY};")
        else:
            self.latency_note.setText(
                "Could not hear the sweep clearly. Turn the output up, or connect a "
                "loopback cable from output 1 to input 1."
            )
            self.latency_note.setStyleSheet(f"color:{theme.WARN};")

    def _calibration_failed(self, message: str) -> None:
        if self._job is not None:
            self._finish_job()
        if self._close_when_idle:
            self.reject()
            return
        self.measure.setEnabled(True)
        self.latency_note.setText(message)
        self.latency_note.setStyleSheet(f"color:{theme.RECORD};")

    # ------------------------------------------------------------------
    def reject(self) -> None:
        """Cancel, Escape and the close box: put back what the dialog changed."""
        if self._job is not None:
            # The worker has the device; it cannot be handed back half way.
            self._job["cancel"].set()
            self._close_when_idle = True
            self.status.setText("Stopping the test, then closing...")
            return
        self._close_when_idle = False
        self._restore_opened_with()
        super().reject()

    def _restore_opened_with(self) -> None:
        """The settings as the dialog found them, reopened once if anything differs.

        These are machine settings, not a song edit, so putting them back must
        not be an undo step of its own: begin() and cancel() around the change
        also make the session drop the snapshot it cached, so the next real
        edit's "before" is not taken from before this.
        """
        saved, saved_prefs = self._opened_with
        studio, settings, prefs = self.studio, self.studio.project.settings, self.studio.prefs
        changed = {k: v for k, v in saved.items() if getattr(settings, k) != v}
        prefs_changed = {k: v for k, v in saved_prefs.items() if getattr(prefs, k) != v}
        if not changed and not prefs_changed:
            return
        if changed:
            studio.session.begin("audio settings")
            for name, value in changed.items():
                setattr(settings, name, value)
            studio.session.cancel()
        engine = prefs_changed.pop("audio_engine", None)
        for name, value in prefs_changed.items():
            setattr(prefs, name, value)
        if prefs_changed:
            prefs.save()
        if engine is not None:
            studio.set_engine_kind(engine)          # reopens the device if it was running
            if changed and not studio.audio.ready:
                studio.apply_audio_settings()
        elif changed:
            studio.apply_audio_settings()


# ==========================================================================
# MIDI import
# ==========================================================================
# The import screen (tracks shown with their notes, merge / split / listen) lives in its own module;
# imported here so existing callers keep finding it as dialogs.MidiImportDialog.
from .import_tracks import MidiImportDialog  # noqa: E402,F401


def _pitch(midi: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[midi % 12]}{midi // 12 - 1}"


# ==========================================================================
# Export
# ==========================================================================
class _ExportSignals(QObject):
    """The only way the render thread may speak to the dialog."""

    progress = Signal(float, str)
    done = Signal(str)
    failed = Signal(str)
    silent = Signal(str)


class ExportDialog(QDialog):
    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Export")
        self.setMinimumWidth(520)
        self._signals = _ExportSignals()
        self._signals.progress.connect(self._export_progress)
        self._signals.done.connect(self._export_done)
        self._signals.failed.connect(self._export_failed)
        self._signals.silent.connect(self._export_silent)
        self._worker: threading.Thread | None = None
        # Set and cleared on the GUI thread only, so "is a render in flight?"
        # never depends on when a finished thread happens to die.
        self._running = False

        root = QVBoxLayout(self)

        scope = QGroupBox("WHAT")
        scope_layout = QVBoxLayout(scope)
        self.whole = QRadioButton("The whole song")
        self.whole.setChecked(True)
        self.section = QRadioButton("One section")
        self.stems = QRadioButton("Each track as its own file")
        self.whole.setToolTip("Export the full song as one mixed audio file")
        self.section.setToolTip("Export just the section chosen below as one audio file")
        self.stems.setToolTip(
            "Stems: each track as its own audio file, all in one folder, for mixing "
            "somewhere else. Each bus and return (the reverb, a choir bus) gets its own file "
            "too; a track that plays through a bus is already in that bus's file, and its own "
            "copy goes in the \"Inside buses\" folder. Played together, the files make the mix."
        )
        for button in (self.whole, self.section, self.stems):
            scope_layout.addWidget(button)

        self.section_combo = QComboBox()
        for item in studio.project.ordered_sections():
            self.section_combo.addItem(item.name, item.id)
        self.section_combo.setToolTip("Which section to export, when One section is chosen")
        scope_layout.addWidget(self.section_combo)
        # Only live when it means something: beside "The whole song" it read as a choice to make.
        self.section_combo.setEnabled(False)
        self.section.toggled.connect(self.section_combo.setEnabled)
        if not self.section_combo.count():
            self.section.setEnabled(False)
            self.section.setToolTip("This song has no sections yet. Add a section first, then you can "
                                    "export it on its own.")
            self.section_combo.hide()
        root.addWidget(scope)

        form_box = QGroupBox("HOW")
        form = QFormLayout(form_box)
        self.format = QComboBox()
        self.format.addItem("WAV 24-bit", "PCM_24")
        self.format.addItem("WAV 16-bit", "PCM_16")
        self.format.addItem("WAV 32-bit float", "FLOAT")
        self.format.addItem("FLAC", "flac")
        self.format.addItem("MP3 320 kbps", "mp3")
        self.format.setToolTip("The type of audio file to make")
        for index, text in enumerate((
            "Full quality, the usual choice for keeping or sending to someone who "
            "will mix or master it",
            "CD quality; slightly smaller files",
            "Highest precision; large files, mainly for further processing",
            "Full quality but smaller files (lossless compression)",
            "Small file for sharing and listening; a little quality is lost",
        )):
            self.format.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)
        self.format.currentIndexChanged.connect(self._format_changed)
        form.addRow("Format", self.format)

        self.normalise = QCheckBox("Make it as loud as streaming songs")
        self.normalise.setChecked(studio.project.master.normalise_on_export)
        self.normalise.setToolTip(
            "Normalise: turn the whole export up or down to the loudness below "
            "(measured in LUFS), like songs on streaming services"
        )
        form.addRow("", self.normalise)

        self.lufs = QSpinBox()
        self.lufs.setRange(-30, -6)
        self.lufs.setValue(int(studio.project.master.target_lufs))
        self.lufs.setToolTip(
            "How loud the export should be, in LUFS. -14 matches most streaming services; "
            "closer to zero is louder"
        )
        form.addRow("Loudness", self.lufs)
        # The target only means something while normalising is on.
        self.lufs.setEnabled(self.normalise.isChecked())
        self.normalise.toggled.connect(self.lufs.setEnabled)
        root.addWidget(form_box)

        path_row = QHBoxLayout()
        self.path = QLineEdit(
            str((studio.session.export_dir if studio.session.folder else Path.home())
                / f"{studio.project.name}.wav")
        )
        self.path.setToolTip(
            "Where the file is saved (for stems, the folder the files go in)"
        )
        path_row.addWidget(self.path, 1)
        browse = QPushButton("Browse...")
        browse.setToolTip("Choose where to save the export")
        browse.clicked.connect(self._browse)
        path_row.addWidget(browse)
        root.addLayout(path_row)
        self.stems.toggled.connect(self._stems_toggled)
        # One section is named for it, so it never quietly replaces the whole song's export.
        self.section.toggled.connect(self._name_for_scope)
        self.section_combo.currentIndexChanged.connect(self._name_for_scope)

        self.progress = QProgressBar()
        self.progress.hide()      # shown once rendering starts
        self.progress.setRange(0, 100)
        self.progress.setToolTip("How far the export has got")
        root.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        self.close_button.setToolTip("Close this window")
        self.run = buttons.addButton("Export", QDialogButtonBox.ButtonRole.AcceptRole)
        self.run.setToolTip("Make the audio file now")
        self.run.clicked.connect(self._export)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _format_changed(self) -> None:
        """Keep the filename extension honest about the chosen format."""
        from ..dsp.render import AUDIO_FORMATS

        extension = AUDIO_FORMATS.get(self.format.currentData(), (".wav",))[0]
        current = Path(self.path.text())
        if self.stems.isChecked():
            return                                   # a folder: it has no extension to keep honest
        if current.name and current.suffix.lower() != extension:
            self.path.setText(str(current.with_suffix(extension)))

    #: Suffixes that mark a path as one audio file rather than a stems folder.
    AUDIO_SUFFIXES = (".wav", ".flac", ".mp3")

    def _stems_toggled(self, on: bool) -> None:
        """Stems go in a folder, a mix in a file: the default path follows the choice. The stems
        used to be written into a folder named "Song.wav", which then blocked the song's export."""
        from ..dsp.render import AUDIO_FORMATS

        current = Path(self.path.text())
        if on and current.suffix.lower() in self.AUDIO_SUFFIXES:
            self.path.setText(str(current.with_name(f"{current.stem} stems")))
        elif not on and current.name and not current.suffix:
            extension = AUDIO_FORMATS.get(self.format.currentData(), (".wav",))[0]
            name = current.name[:-len(" stems")] if current.name.endswith(" stems") else current.name
            self.path.setText(str(current.with_name(name + extension)))

    def _name_for_scope(self, *_args) -> None:
        """"Song.wav" for the song, "Song - Verse.wav" for one section -- unless the name was typed."""
        if self.stems.isChecked():
            return
        current = Path(self.path.text())
        base = self.studio.project.name
        if not current.name or not (current.stem == base or current.stem.startswith(f"{base} - ")):
            return
        stem = base
        if self.section.isChecked() and self.section_combo.currentText():
            stem = f"{base} - {self.section_combo.currentText()}"
        safe = "".join(c for c in stem if c not in '<>:"/\\|?*').strip() or base
        self.path.setText(str(current.with_name(safe + current.suffix)))

    def _confirm_overwrite(self, target: Path, stems: bool) -> bool:
        """Ask before writing over an earlier export."""
        exists = target.is_dir() and any(target.iterdir()) if stems else target.is_file()
        if not exists:
            return True
        what = f"The folder \"{target.name}\" already has files in it" if stems else \
            f"\"{target.name}\" already exists"
        answer = QMessageBox.question(
            self, "Export", f"{what}. Replace it with this export?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _browse(self) -> None:
        if self.stems.isChecked():
            folder = QFileDialog.getExistingDirectory(self, "Choose a folder for stems")
            if folder:
                self.path.setText(folder)
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export to", self.path.text(), "Audio (*.wav *.flac *.mp3)"
        )
        if path:
            self.path.setText(path)

    @property
    def running(self) -> bool:
        return self._running

    def _export(self) -> None:
        if self.running:
            return
        project = self.studio.project
        normalise, lufs = self.normalise.isChecked(), float(self.lufs.value())
        if (project.master.normalise_on_export, project.master.target_lufs) != (normalise, lufs):
            # Kept with the song as an edit (saved, and undoable): set behind the history's back,
            # the choice was lost on closing unless something else had changed.
            self.studio.session.begin("export loudness")
            project.master.normalise_on_export = normalise
            project.master.target_lufs = lufs
            self.studio.session.commit("master")
        # Everything the render needs is read here, on the GUI thread, so the
        # worker never touches a widget and the answers cannot change under it.
        subtype = self.format.currentData()
        target = Path(self.path.text())
        stems = self.stems.isChecked()
        if stems and target.suffix.lower() in self.AUDIO_SUFFIXES:
            target = target.with_suffix("")          # a folder, never one named "Song.wav"
        if not self._confirm_overwrite(target, stems):
            return
        section = None
        if self.section.isChecked() and not stems:
            section = project.section_by_id(self.section_combo.currentData())
        signals = self._signals

        def report(fraction: float, message: str) -> None:
            signals.progress.emit(float(fraction), str(message))

        # The render itself, off the GUI thread. Run inside the button's slot it
        # took the whole event loop with it: measured on a 604 ms render, the
        # loop turned 0 times and not one progress value reached the screen, so
        # a minutes-long song at 192 kHz simply froze the window. Nothing in
        # here may touch a Qt object; the signals above are the way back.
        def work() -> None:
            try:
                if stems:
                    written = self.studio.export_stems(target, subtype, report)
                    signals.done.emit(f"Wrote {len(written)} stems to {target}")
                else:
                    result = self.studio.export_mix(target, section, subtype, report)
                    path = result.path or target
                    if getattr(result.levels, "peak_db", 0.0) <= self.SILENT_DB:
                        # A green "Wrote ... -inf LUFS" read as success. With nothing
                        # recorded yet the mix is silent -- the guide notes are not in it.
                        signals.silent.emit(f"{path.name} is silent: nothing is recorded yet.")
                        return
                    signals.done.emit(
                        f"Wrote {path.name} — {result.duration:.1f}s, "
                        f"{result.levels.summary()}"
                    )
            except Exception as exc:  # noqa: BLE001
                signals.failed.emit(str(exc))

        self.progress.show()
        self.progress.setValue(0)
        self.status.setText("Rendering...")
        self.status.setStyleSheet("")
        self._set_running(True)
        self._worker = threading.Thread(target=work, daemon=True, name="export")
        self._worker.start()

    def _set_running(self, running: bool) -> None:
        """Export and Close are off while a render is in flight.

        There is no way to stop a render part way, and the worker's signals are
        bound to this dialog, so closing it would be a crash rather than a
        cancelled export.
        """
        self._running = running
        self.run.setEnabled(not running)
        self.close_button.setEnabled(not running)

    def _export_progress(self, fraction: float, message: str) -> None:
        self.progress.setValue(int(fraction * 100))
        self.status.setText(message)

    def _export_done(self, message: str) -> None:
        self.progress.setValue(100)
        self.status.setText(message)
        self.status.setStyleSheet(f"color:{theme.PLAY};")
        self._set_running(False)

    #: A mix whose loudest moment is below this is silence (the meter's floor is -120 dB).
    SILENT_DB = -90.0

    def _export_silent(self, message: str) -> None:
        self.progress.setValue(100)
        self.status.setText(message)
        self.status.setToolTip("Exports contain your recordings and instrument tracks. Record a take "
                               "(press ●), or give the part an instrument, then export again.")
        self.status.setStyleSheet(f"color:{theme.RECORD};")
        self._set_running(False)

    def _export_failed(self, message: str) -> None:
        # An honest bar: a failed export did not finish. Setting 100 in a
        # finally clause left a full bar sitting beside "Export failed".
        self.progress.setValue(0)
        self.status.setText(f"Export failed: {message}")
        self.status.setStyleSheet(f"color:{theme.RECORD};")
        self._set_running(False)

    def reject(self) -> None:
        if self.running:            # Escape, as well as the disabled Close
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self.running:
            event.ignore()
            return
        super().closeEvent(event)


# ==========================================================================
# Song settings
# ==========================================================================
KEY_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


class SongSettingsDialog(QDialog):
    """Tempo, time signature and key: the grid everything else sits on."""

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Song settings")
        self.setMinimumWidth(480)
        score = studio.project.score
        tm = score.tempo_map
        self._pending_lead_in: tuple[float, bool] | None = None
        root = QVBoxLayout(self)

        tempo_box = QGroupBox("TEMPO")
        tempo_layout = QVBoxLayout(tempo_box)
        self.tempo = self._table(["From bar", "Beats per minute"])
        self.tempo.setToolTip(
            "The song's speed. The first row is the starting tempo; add rows to "
            "change speed from a later bar"
        )
        tempo_layout.addWidget(self.tempo)
        tempo_layout.addLayout(self._row_buttons(self.tempo, self._add_tempo_row))
        self.tempo_note = QLabel(self._off_bar_note(tm))
        self.tempo_note.setWordWrap(True)
        self.tempo_note.setProperty("role", "dim")
        self.tempo_note.setVisible(bool(self.tempo_note.text()))
        tempo_layout.addWidget(self.tempo_note)
        root.addWidget(tempo_box)
        for event in sorted(tm.events, key=lambda e: e.beat):
            self._add_tempo_row(tm.beat_to_bar(event.beat)[0] + 1, event.bpm)

        metre_box = QGroupBox("TIME SIGNATURE")
        metre_layout = QVBoxLayout(metre_box)
        self.metre = self._table(["From bar", "Beats in a bar", "Beat value"])
        self.metre.setToolTip(
            "How beats are grouped into bars, such as 4/4 or 3/4. Add rows to "
            "change it from a later bar"
        )
        metre_layout.addWidget(self.metre)
        metre_layout.addLayout(self._row_buttons(self.metre, self._add_metre_row))
        root.addWidget(metre_box)
        for sig in sorted(tm.signatures, key=lambda s: s.bar):
            self._add_metre_row(sig.bar + 1, sig.numerator, sig.denominator)

        start_box = QGroupBox("SONG START")
        start_form = QFormLayout(start_box)
        start_row = QHBoxLayout()
        self.bar_origin = QDoubleSpinBox()
        self.bar_origin.setRange(0.0, 512.0)
        self.bar_origin.setDecimals(3)
        self.bar_origin.setSingleStep(0.5)
        self.bar_origin.setSuffix(" beats in")
        self.bar_origin.setValue(float(getattr(tm, "bar_origin_beat", 0.0)))
        self.bar_origin.setToolTip(
            "Where the first strong beat is, when the song does not start on a "
            "bar line -- a pickup, or an imported file that starts part way "
            "through a bar. Nothing is ever before bar 1: on OK the song moves so "
            "this beat starts a bar, and what comes before it ends bar 1."
        )
        start_row.addWidget(self.bar_origin)
        use_playhead = QPushButton("Use the playhead")
        use_playhead.setToolTip("Make bar 1 start where the playhead is")
        use_playhead.clicked.connect(
            lambda: self.bar_origin.setValue(max(0.0, studio.position_beat))
        )
        start_row.addWidget(use_playhead)
        lead_in = QPushButton("The song has a lead-in…")
        lead_in.setToolTip(
            "Singing that starts before the first strong beat -- a pickup. Say how "
            "many beats come first, and choose how to count them."
        )

        def open_lead_in() -> None:
            """A chooser, not an edit.

            The sub-dialog used to call ``set_song_start`` for itself, so a
            lead-in with "add silence" had already moved every note, clip, take,
            section and automation point before this window's Cancel -- labelled
            "Close without changing anything" -- could say no.
            """
            chooser = SongStartDialog(studio, self, apply_now=False)
            if not chooser.exec():
                return
            # "Leave the song where it is" is nothing but this spin box's value;
            # only "add silence in front" needs an edit, and _apply makes it.
            self._pending_lead_in = (
                (chooser.lead_beats(), True) if chooser.add_silence() else None
            )
            self.bar_origin.setValue(chooser.resulting_bar_origin())
            # "Add silence" leaves bar 1 at beat 0, so the spin box above shows
            # nothing new and the choice would be invisible until OK moved the
            # song. Say it instead.
            self.start_pending.setText(
                "" if self._pending_lead_in is None else
                f"When you press OK: silence goes in front so the "
                f"{chooser.lead.value()}-beat lead-in ends bar 1, and the whole "
                f"song moves later with it."
            )
            self.start_pending.setVisible(bool(self.start_pending.text()))

        lead_in.clicked.connect(open_lead_in)
        start_row.addWidget(lead_in)
        start_row.addStretch(1)
        start_form.addRow("Bar 1 begins", start_row)
        self.start_pending = QLabel("")
        self.start_pending.setWordWrap(True)
        self.start_pending.setProperty("role", "dim")
        self.start_pending.setVisible(False)
        start_form.addRow("", self.start_pending)
        start_note = QLabel(
            "Nothing is ever before bar 1, so the whole song -- notes, recordings, "
            "drums and sections together -- moves to put this beat on a bar line, "
            "and what comes before it ends bar 1. Nothing changes musically; the "
            "ruler, snapping and count-in line up with it."
        )
        start_note.setWordWrap(True)
        start_note.setProperty("role", "dim")
        start_form.addRow("", start_note)
        compact(start_note, "The song moves with it, so this beat starts a bar.")
        root.addWidget(start_box)

        key_box = QGroupBox("KEY")
        key_form = QFormLayout(key_box)
        key_row = QHBoxLayout()
        self.key_root = QComboBox()
        self.key_root.addItems(KEY_NAMES)
        self.key_root.setCurrentIndex(score.key_root % 12)
        self.key_root.setToolTip("The home note of the song's key")
        self.key_mode = QComboBox()
        self.key_mode.addItem("major", "major")
        self.key_mode.addItem("minor", "minor")
        self.key_mode.setCurrentIndex(1 if score.key_mode == "minor" else 0)
        self.key_mode.setToolTip("Whether the key is major (brighter) or minor (darker)")
        self.key_mode.setItemData(0, "A major key: usually brighter, happier",
                                  Qt.ItemDataRole.ToolTipRole)
        self.key_mode.setItemData(1, "A minor key: usually darker, sadder",
                                  Qt.ItemDataRole.ToolTipRole)
        self.detect_button = QPushButton("Detect from the recordings")
        self.detect_button.setToolTip(
            "Work out the key from what has actually been sung. It fills these "
            "boxes in — nothing is saved until you press OK."
        )
        self.detect_button.clicked.connect(self._detect_key)
        key_row.addWidget(self.key_root)
        key_row.addWidget(self.key_mode)
        key_row.addWidget(self.detect_button)
        key_row.addStretch(1)
        key_form.addRow("Key", key_row)
        self.key_note = QLabel("")
        self.key_note.setProperty("role", "dim")
        self.key_note.setWordWrap(True)
        self.key_note.setToolTip("What key detection found")
        key_form.addRow("", self.key_note)
        root.addWidget(key_box)
        root.addStretch(1)                  # spare height below the groups, not inside them

        note = QLabel(
            "Clips stay on their bar when the tempo changes, and recorded audio is "
            "not stretched -- so set the tempo before recording. The key is what "
            "scale-based tuning aims at when a part has no written notes."
        )
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        root.addWidget(note)
        compact(note, "Set the tempo before recording: audio isn't stretched.")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setToolTip(
            "Save these song settings"
        )
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip(
            "Close without changing anything"
        )
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        # What the two tables held as they were loaded. _apply rebuilds the
        # whole tempo map out of bar numbers, and bar -> beat -> bar is not the
        # identity for a change that sits inside a bar, so pressing OK without
        # touching either table must not go near the map: it used to snap such a
        # change back to the bar line, and to re-place every change against a
        # new "Bar 1 begins" -- exactly what the note under that box promises
        # will not happen.
        self._tempo_as_loaded = self.tempo_rows()
        self._metre_as_loaded = self.metre_rows()

    # ------------------------------------------------------------------
    @staticmethod
    def _off_bar_note(tm) -> str:
        """Name any tempo that does not sit on a bar line, or "".

        The table has a column for the bar and none for the beat inside it, so
        such a tempo is not something it can say -- which is why OK leaves the
        map alone unless a table was edited. Saying so is better than letting an
        unrelated edit move it without a word. A pickup song trips this on its
        opening tempo, which is the case that bit hardest: bar 1 is not beat 0
        there, so a rebuild moved the song's starting tempo too.
        """
        inside = [
            tm.format_position(event.beat)
            for event in sorted(tm.events, key=lambda e: e.beat)
            if abs(tm.beat_to_bar(event.beat)[1]) > 1e-6
        ]
        if not inside:
            return ""
        return (
            "Not on a bar line: " + ", ".join(inside) + " (bar.beat.tick). This "
            "table holds whole bars only, so those tempos are left exactly as "
            "they are — editing anything here moves them to the start of the "
            "bar shown."
        )

    @staticmethod
    def _table(headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(34)       # a spin box's own height, not clipped
        table.setMinimumHeight(80)        # two rows, then it scrolls: 110 overflowed 1280x720
        table.setShowGrid(False)
        # As tall as its rows (up to four, then it scrolls): a one-row table was a 130 px empty box.
        model = table.model()
        for signal in (model.rowsInserted, model.rowsRemoved):
            signal.connect(lambda *_a, t=table: SongSettingsDialog._fit(t))
        return table

    @staticmethod
    def _fit(table: QTableWidget) -> None:
        rows = max(1, min(4, table.rowCount()))
        height = table.horizontalHeader().height() + rows * table.verticalHeader().defaultSectionSize() + 4
        table.setFixedHeight(max(80, height))

    def _row_buttons(self, table: QTableWidget, add) -> QHBoxLayout:
        row = QHBoxLayout()
        plus = QPushButton("Add a change")
        plus.setToolTip("Change it from a later bar onwards")
        plus.clicked.connect(lambda: add())
        minus = QPushButton("Remove the last change")
        minus.setToolTip("Delete the bottom row (the song's starting value always stays)")
        minus.clicked.connect(lambda: self._remove_last(table))
        row.addWidget(plus)
        row.addWidget(minus)
        row.addStretch(1)
        return row

    @staticmethod
    def _remove_last(table: QTableWidget) -> None:
        if table.rowCount() > 1:                 # the first row is the song's start
            table.removeRow(table.rowCount() - 1)

    @staticmethod
    def _next_bar(table: QTableWidget) -> int:
        bars = [table.cellWidget(r, 0).value() for r in range(table.rowCount())]
        return (max(bars) + 4) if bars else 1

    def _bar_spin(self, table: QTableWidget, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(1, 9999)
        spin.setValue(int(value))
        spin.setToolTip("The bar this change starts from")
        if table.rowCount() == 0:
            spin.setEnabled(False)                # always from bar 1
            spin.setToolTip("The song's starting value")
        return spin

    def _add_tempo_row(self, bar: int | None = None, bpm: float | None = None) -> None:
        table = self.tempo
        if bar is None:
            bar = self._next_bar(table)
        if bpm is None:
            bpm = table.cellWidget(table.rowCount() - 1, 1).value() if table.rowCount() else 120.0
        spin_bar = self._bar_spin(table, bar)
        row = table.rowCount()
        table.insertRow(row)
        table.setCellWidget(row, 0, spin_bar)
        spin = QDoubleSpinBox()
        spin.setRange(20.0, 400.0)
        spin.setDecimals(2)
        spin.setSuffix(" BPM")
        spin.setToolTip("Tempo in beats per minute: higher is faster")
        spin.setValue(float(bpm))
        table.setCellWidget(row, 1, spin)

    def _add_metre_row(self, bar: int | None = None, beats: int | None = None,
                       value: int | None = None) -> None:
        table = self.metre
        if bar is None:
            bar = self._next_bar(table)
        if beats is None:
            beats = table.cellWidget(table.rowCount() - 1, 1).value() if table.rowCount() else 4
        if value is None:
            value = table.cellWidget(table.rowCount() - 1, 2).currentData() if table.rowCount() else 4
        spin_bar = self._bar_spin(table, bar)
        row = table.rowCount()
        table.insertRow(row)
        table.setCellWidget(row, 0, spin_bar)
        count = QSpinBox()
        count.setRange(1, 32)
        count.setValue(int(beats))
        count.setToolTip("How many beats in each bar: the top number of the time signature")
        table.setCellWidget(row, 1, count)
        unit = QComboBox()
        for denominator in (2, 4, 8, 16):
            unit.addItem(str(denominator), denominator)
        unit.setCurrentIndex(max(0, unit.findData(int(value))))
        unit.setToolTip(
            "Which note gets one beat: the bottom number of the time signature. "
            "4 is a quarter note (crotchet), 8 an eighth note (quaver)"
        )
        table.setCellWidget(row, 2, unit)

    def tempo_rows(self) -> list[tuple[int, float]]:
        """(bar counted from 0, bpm); a later row for the same bar wins."""
        rows = {}
        for r in range(self.tempo.rowCount()):
            rows[self.tempo.cellWidget(r, 0).value() - 1] = self.tempo.cellWidget(r, 1).value()
        return sorted(rows.items())

    def metre_rows(self) -> list[tuple[int, int, int]]:
        rows = {}
        for r in range(self.metre.rowCount()):
            rows[self.metre.cellWidget(r, 0).value() - 1] = (
                self.metre.cellWidget(r, 1).value(),
                self.metre.cellWidget(r, 2).currentData(),
            )
        return [(bar, num, den) for bar, (num, den) in sorted(rows.items())]

    def _detect_key(self) -> None:
        """Fill the key in from the recordings, without saving anything.

        Deliberately not calling ``set_key``: this dialog's whole contract is
        that nothing is written until OK, so detecting has to be as cancellable
        as typing -- and must never quietly overwrite a key just chosen by hand.
        """
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            found = self.studio.detect_key()
        finally:
            self.unsetCursor()

        if found is None:
            self.key_note.setText(
                "Not enough sung material to tell — set it by hand."
            )
            return
        self.key_root.setCurrentIndex(found.root % 12)
        self.key_mode.setCurrentIndex(1 if found.mode == "minor" else 0)
        self.key_note.setText(
            f"Heard {KEY_NAMES[found.root % 12]} "
            f"{'minor' if found.mode == 'minor' else 'major'} — "
            f"press OK to keep it."
        )

    def _apply(self) -> None:
        """The one place this dialog writes anything. One click, one Ctrl+Z.

        ``set_song_settings`` sets the origin before the tempo map, because the
        rows are bar numbers and which beat a bar starts on depends on it.
        """
        tempos, metres = self.tempo_rows(), self.metre_rows()
        edited = (tempos, metres) != (self._tempo_as_loaded, self._metre_as_loaded)
        with self.studio.one_undo_step("song settings"):
            if self._pending_lead_in is not None:
                # First: it moves the song and puts bar 1 back at beat 0, which
                # is what the spin box has been showing since it was chosen.
                lead, add_silence = self._pending_lead_in
                self.studio.set_song_start(lead, add_silence=add_silence)
            self.studio.set_song_settings(
                bar_origin=self.bar_origin.value(),
                # Left out unless a table really changed -- see _tempo_as_loaded.
                tempos=tempos if edited else None,
                signatures=metres if edited else None,
                key=(self.key_root.currentIndex(), self.key_mode.currentData()),
            )
        self.accept()



# ==========================================================================
# Where the song starts
# ==========================================================================
class SongStartDialog(QDialog):
    """A lead-in before the first downbeat, and how to count it.

    Two honest answers to "the song starts with two beats before ONE": add
    silence in front so bar 1 is a whole bar with the lead-in at its end, or
    leave the music where it is and let bar 1 begin at the downbeat.

    ``apply_now`` False makes it a pure chooser: OK reads back through
    :meth:`lead_beats`, :meth:`add_silence` and :meth:`resulting_bar_origin`
    and nothing is written. Song settings opens it that way, because its own
    Cancel has to be able to say no to the whole thing.
    """

    def __init__(self, studio: Studio, parent: QWidget | None = None, *,
                 apply_now: bool = True) -> None:
        super().__init__(parent)
        self.studio = studio
        self._apply_now = apply_now
        self.setWindowTitle("Where the song starts")
        self.setMinimumWidth(520)
        tm = studio.project.score.tempo_map
        signature = tm.signature_at_bar(0)
        self._per_bar = max(1, int(signature.numerator))
        self._unit = 4.0 / max(1, int(signature.denominator))

        root = QVBoxLayout(self)
        root.setSpacing(10)
        intro = QLabel(
            "Does the singing start before the first strong beat? A pickup like "
            "\u201cand | ONE\u201d is a lead-in. Say how many beats come before the "
            "first downbeat, and the bars will count from the real ONE."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        row = QHBoxLayout()
        row.addWidget(QLabel("The song starts with"))
        self.lead = QSpinBox()
        self.lead.setRange(0, self._per_bar * 2)
        self.lead.setSuffix(" beats")
        self.lead.setToolTip("How many beats are sung or played before the first ONE")
        first = studio.first_music_beat()
        if tm.bar_origin_beat > first + 1e-6:
            self.lead.setValue(int(round((tm.bar_origin_beat - first) / self._unit)))
        row.addWidget(self.lead)
        row.addWidget(QLabel("before the first downbeat"))
        row.addStretch(1)
        root.addLayout(row)

        self.pad = QRadioButton("Add silence in front, so bar 1 is a whole bar")
        self.pad.setToolTip(
            "Everything -- notes, recordings, sections, drums -- moves later together, "
            "so the lead-in lands on the last beats of bar 1. Best when you will "
            "record from the top with a count-in."
        )
        self.keep = QRadioButton("Leave the song where it is: the lead-in is bar 0, as printed (recommended)")
        self.keep.setToolTip(
            "Nothing moves. Bar 1 starts at the downbeat, and the lead-in is the "
            "end of the bar before it."
        )
        # Nothing is ever before bar 1 (Ben, Dec 2026: "the first bar is the first bar"), so a lead-in
        # always ends a whole bar 1. "Leave the song where it is" put it in a bar 0 in front of the song;
        # it stays as an object for old callers but is no longer offered.
        self.pad.setChecked(True)
        self.keep.hide()
        root.addWidget(self.keep)
        root.addWidget(self.pad)

        self.preview = QLabel("")
        self.preview.setFont(theme.mono_font(11))
        self.preview.setStyleSheet(
            f"background:{theme.BG_DEEP}; border:1px solid {theme.LINE};"
            f"border-radius:4px; padding:8px;"
        )
        self.preview.setToolTip("How the beats will be counted")
        root.addWidget(self.preview)

        for widget in (self.pad, self.keep):
            widget.toggled.connect(lambda _on: self._update_preview())
        self.lead.valueChanged.connect(lambda _v: self._update_preview())
        self._update_preview()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setToolTip(
            "Apply this lead-in to the song" if apply_now
            else "Fill this lead-in in on the Song settings window"
        )
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip(
            "Close without changing anything"
        )
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def counting(self) -> str:
        """The count, as it will be heard: "·  ·  3  4 | 1  2  3  4"."""
        per, lead = self._per_bar, self.lead.value()
        numbers = [str((per - lead + i) % per + 1) for i in range(lead)]
        if self.pad.isChecked():
            silence = ["·"] * ((-lead) % per)
            first = "  ".join(silence + numbers) if lead else "  ".join(
                str(i + 1) for i in range(per))
            return (f"bar 1:  {first}   |   bar 2:  "
                    + "  ".join(str(i + 1) for i in range(per)))
        whole = "  ".join(str(i + 1) for i in range(per))
        if not lead:
            return f"bar 1:  {whole}"
        return f"lead-in:  {'  '.join(numbers)}   |   bar 1:  {whole}"

    def _update_preview(self) -> None:
        self.preview.setText(self.counting())

    # ------------------------------------------------------------------
    def lead_beats(self) -> float:
        """The lead-in in beats, as ``set_song_start`` takes it."""
        return self.lead.value() * self._unit

    def add_silence(self) -> bool:
        return self.pad.isChecked()

    def resulting_bar_origin(self) -> float:
        """Where bar 1 would begin once this choice is applied.

        The two answers ``set_song_start`` gives: with silence added the song
        moves instead and bar 1 goes back to beat 0; without it nothing moves and
        bar 1 begins at the first music plus the lead-in.
        """
        if self.add_silence():
            return 0.0
        return max(0.0, self.studio.first_music_beat() + self.lead_beats())

    def _apply(self) -> None:
        if self._apply_now:
            self.studio.set_song_start(
                self.lead_beats(), add_silence=self.add_silence()
            )
        self.accept()
