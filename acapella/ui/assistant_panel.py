"""The Claude panel: a chat at the side of the window, typed or spoken, kept as threads.

The conversation runs on a worker thread (core/assistant.py); the tools it calls are run on the GUI thread
through :class:`MainCaller`. Speaking uses the app's own open input (the Yeti or the interface: no second
stream on a device that may be held exclusively) or, when no audio is open, the system's default input; the
words are recognised offline by the AI engine's Whisper model (ai/core/speech_cli.py), kept running after
the first use so later requests come back in about a second.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..core import assistant as A
from . import theme

MODELS = [("Claude Opus 5.5 (recommended)", "claude-opus-5-5"), ("Claude Sonnet 5.5 (faster)", "claude-sonnet-5-5"),
          ("Claude Haiku 5.5 (fastest, cheapest)", "claude-haiku-5-5"), ("Claude Fable 5.2 (most capable)",
                                                                          "claude-fable-5-2")]
EFFORT_HELP = {"low": "quick", "medium": "balanced", "high": "thorough", "xhigh": "very thorough",
               "max": "maximum"}


# ============================================================================ GUI-thread calls
class MainCaller(QObject):
    """Run a function on the GUI thread from a worker and wait for its result."""

    _request = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._request.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, job) -> None:
        try:
            job["result"] = job["fn"]()
        except BaseException as exc:  # noqa: BLE001 - handed back to the worker
            job["error"] = exc
        job["done"].set()

    def __call__(self, fn):
        job = {"fn": fn, "done": threading.Event()}
        self._request.emit(job)
        job["done"].wait()
        if "error" in job:
            raise job["error"]
        return job["result"]


# ============================================================================ speech
class SpeechServer:
    """The AI engine's Whisper, kept running (ai/core/speech_cli.py)."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()

    def problem(self) -> str | None:
        from ..core.from_recording import AI_DIR, engine_python

        if not engine_python().exists():
            return "Speaking needs the AI features: choose AI > Set up AI features."
        if not (AI_DIR / "core" / "speech_cli.py").exists():
            return "The speech recogniser is missing from the AI engine."
        return None

    def _start(self) -> None:
        from ..core.from_recording import AI_DIR, engine_python

        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(
            [str(engine_python()), "-m", "core.speech_cli"], cwd=str(AI_DIR), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            if line.strip() == "READY":
                return
        raise RuntimeError("The speech recogniser stopped while loading.")

    def warm(self) -> None:
        """Load the model in the background now, so the first spoken request does not wait for it."""
        if self.problem() is not None:
            return

        def go():
            with self.lock:
                if self.proc is None or self.proc.poll() is not None:
                    try:
                        self._start()
                    except Exception:  # noqa: BLE001 - transcribe() will try again and say why
                        self.proc = None

        threading.Thread(target=go, daemon=True, name="speech-warm").start()

    def transcribe(self, wav: Path) -> str:
        """Blocking: call from a worker thread."""
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(str(wav) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            self.proc = None
            raise RuntimeError("The speech recogniser stopped.")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply.get("text", "")

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.close()  # type: ignore[union-attr]
                self.proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self.proc = None


class MicRecorder:
    """Records from the app's open input if there is one, else from the system's default input."""

    def __init__(self, engine) -> None:
        self.engine = engine
        self.chunks: list = []
        self.rate = 16000
        self._sd_stream = None

    def start(self) -> None:
        self.chunks = []
        engine = self.engine
        if engine is not None and getattr(engine, "is_open", False) and getattr(engine, "_in_channels", 0) > 0:
            self.rate = int(engine.sample_rate)
            engine.input_tap = self.chunks
            return
        import sounddevice as sd

        self.rate = 16000
        self._sd_stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                                         callback=lambda indata, *a: self.chunks.append(indata[:, 0].copy()))
        self._sd_stream.start()

    def stop(self) -> Path | None:
        if self.engine is not None and getattr(self.engine, "input_tap", None) is self.chunks:
            self.engine.input_tap = None
        if self._sd_stream is not None:
            self._sd_stream.stop()
            self._sd_stream.close()
            self._sd_stream = None
        if not self.chunks:
            return None
        audio = np.concatenate(self.chunks).astype(np.float32)
        if len(audio) < self.rate * 0.3:
            return None
        path = Path(tempfile.gettempdir()) / f"acapella-claude-{int(time.time() * 1000)}.wav"
        sf.write(str(path), audio, self.rate)
        return path


# ============================================================================ settings
class _Found(QObject):
    found = Signal(object)


class AssistantSettingsDialog(QDialog):
    def __init__(self, prefs, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.prefs = prefs
        self._finding = False
        self._found = _Found()
        self._found.found.connect(self._claude_code_found)
        self.setWindowTitle("Claude settings")
        self.setMinimumWidth(560)
        root = QVBoxLayout(self)
        intro = QLabel(
            "Ask Claude for anything in your song, typed or spoken, and it makes the change. Ctrl+Z undoes "
            "any of it.\n\n"
            "Subscription: uses your Claude Pro or Max plan through Claude Code, which you sign in to "
            "yourself (run  claude  once in a terminal).\n"
            "API key: billed by use (console.anthropic.com > API keys), kept in "
            + ("Windows Credential Manager" if os.name == "nt" else "the system keychain") + ".")
        intro.setWordWrap(True)
        root.addWidget(intro)
        form = QFormLayout()
        self.enabled = QCheckBox("Turn on the Claude assistant")
        self.enabled.setToolTip('Turn the Claude assistant on or off. On, the Claude panel can answer questions about the song and make changes you ask for')
        self.enabled.setChecked(prefs.claude_enabled)
        form.addRow(self.enabled)
        self.backend = QComboBox()
        self.backend.setToolTip('How Acapella Studio reaches Claude: through your Claude subscription (via Claude Code) or with an Anthropic API key that is billed by use')
        self.backend.addItem("My Claude subscription (Pro / Max, through Claude Code)", "subscription")
        self.backend.addItem("Anthropic API key (billed by use)", "api")
        self.backend.setCurrentIndex(max(0, self.backend.findData(prefs.claude_backend)))
        self.backend.currentIndexChanged.connect(lambda _i: self._backend_changed())
        form.addRow("Connect with", self.backend)
        keyrow = QHBoxLayout()
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        have = bool(A.get_api_key())
        self.key.setPlaceholderText("Key saved (type a new one to replace it)" if have else "sk-ant-...")
        self.clear_key = QPushButton("Remove key")
        self.clear_key.setToolTip("Delete the saved API key from this computer's credential store")
        self.clear_key.setEnabled(have)
        self.clear_key.clicked.connect(self._remove_key)
        keyrow.addWidget(self.key, 1)
        keyrow.addWidget(self.clear_key)
        self.key_label = QLabel("API key")
        form.addRow(self.key_label, keyrow)
        self.model = QComboBox()
        self.model.setToolTip('Which Claude model answers: the larger ones are more capable, the smaller ones faster')
        for label, mid in MODELS:
            self.model.addItem(label, mid)
        i = self.model.findData(prefs.claude_model)
        self.model.setCurrentIndex(max(0, i))
        form.addRow("Model", self.model)
        self.effort = QComboBox()
        for e in A.EFFORTS:
            self.effort.addItem(f"{e} ({EFFORT_HELP[e]})", e)
        self.effort.setCurrentIndex(max(0, self.effort.findData(prefs.claude_effort)))
        self.effort.setToolTip("How hard Claude thinks before acting. Higher is slower and costs more; "
                               "'medium' suits most studio requests, 'high' big changes or new features.")
        form.addRow("Effort", self.effort)
        self.confirm = QCheckBox("Ask me before Claude changes anything")
        self.confirm.setChecked(prefs.claude_confirm_code)
        self.confirm.setToolTip("Off: Claude acts on what you ask (each change can be undone with Ctrl+Z).")
        form.addRow(self.confirm)
        root.addLayout(form)
        row = QHBoxLayout()
        test = QPushButton("Test the connection")
        test.setToolTip('Send a short test message to check that Acapella Studio can reach Claude with these settings')
        test.clicked.connect(self._test)
        folder = QPushButton("Open the extensions folder")
        folder.setToolTip('Open the folder where the features Claude has added to Acapella Studio are kept')
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(A.extensions_dir()))))
        row.addWidget(test)
        row.addWidget(folder)
        row.addStretch(1)
        root.addLayout(row)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setToolTip('Save these settings and close')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without changing anything')
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._backend_changed()

    def _backend_changed(self) -> None:
        api = self.backend.currentData() == "api"
        for w in (self.key, self.clear_key, self.key_label):
            w.setEnabled(api)
        if api:
            self.clear_key.setEnabled(bool(A.get_api_key()))
            self.status.setText(A.sdk_problem() or "")
        else:
            # find() runs Claude Code's --version and auth status, each allowed 30-40 s; on the GUI
            # thread that froze the window every time this dialog opened. It answers from a worker.
            self.status.setText("Checking for Claude Code...")
            if not self._finding:
                self._finding = True
                found = self._found

                def work() -> None:
                    from ..core import claude_code as CC

                    try:
                        result = CC.find()
                    except Exception as exc:  # noqa: BLE001
                        result = {"problem": f"Could not check for Claude Code ({exc}). Try again in a moment."}
                    found.found.emit(result)

                threading.Thread(target=work, daemon=True, name="claude-code-find").start()

    def _claude_code_found(self, found: dict) -> None:
        from ..core import claude_code as CC

        self._finding = False
        if self.backend.currentData() == "subscription":     # not switched to the API meanwhile
            self.status.setText(CC.describe(found) + "  Press Test the connection to check it answers.")

    def _remove_key(self) -> None:
        A.set_api_key("")
        self.key.setPlaceholderText("sk-ant-...")
        self.clear_key.setEnabled(False)
        self.status.setText("Key removed.")

    def _store_key(self) -> bool:
        key = self.key.text().strip()
        if not key:
            return True
        try:
            A.set_api_key(key)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not save the key", f"The system credential store refused it:\n{exc}")
            return False
        self.key.clear()
        self.key.setPlaceholderText("Key saved (type a new one to replace it)")
        self.clear_key.setEnabled(True)
        return True

    def _test(self) -> None:
        if self.backend.currentData() == "subscription":
            from ..core import claude_code as CC

            self.status.setText("Asking Claude Code for a one-word answer (uses a tiny bit of your plan)...")
            self.status.repaint()
            QApplication.processEvents()
            self.status.setText(CC.check(self.model.currentData()))
            return
        if not self._store_key():
            return
        self.status.setText("Checking...")
        self.status.repaint()
        try:
            client = A.make_client()
            names = [m.id for m in client.models.list(limit=50)]
            model = self.model.currentData()
            ok = model in names
            self.status.setText("Connected." + ("" if ok else f" (This key cannot see {model}; pick another model.)"))
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"Could not connect: {exc}")

    def _save(self) -> None:
        if not self._store_key():
            return
        p = self.prefs
        p.claude_enabled = self.enabled.isChecked()
        p.claude_backend = self.backend.currentData()
        p.claude_model = self.model.currentData()
        p.claude_effort = self.effort.currentData()
        p.claude_confirm_code = self.confirm.isChecked()
        p.save()
        self.accept()


# ============================================================================ the panel
class _Events(QObject):
    event = Signal(str, str)
    heard = Signal(str)
    heard_failed = Signal(str)


class AssistantPanel(QWidget):
    changed_song = Signal()

    def __init__(self, studio, window=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.window_ref = window
        self.prefs = studio.prefs
        self.caller = MainCaller()
        self.window_for_tools = window
        self.assistant = self._make_assistant()
        self.speech = SpeechServer()
        self.mic = MicRecorder(getattr(studio, "engine", None))
        self.thread: A.Thread | None = None
        self._busy = False
        self._cancel = threading.Event()
        self._live = ""          # the reply being streamed
        self._pending = ""       # what was just sent, until the worker has put it in the thread
        self._activity: list[str] = []
        self._ev = _Events()
        self._ev.event.connect(self._on_event)
        self._ev.heard.connect(self._on_heard)
        self._ev.heard_failed.connect(self._on_heard_failed)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(60)
        self._render_timer.timeout.connect(self._render)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        from .ai_notes import badge_row

        root.addLayout(badge_row("claude", self))
        top = QHBoxLayout()
        self.threads = QComboBox()
        # a long conversation title must not widen the dock (and squeeze the arrangement)
        self.threads.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.threads.setMinimumContentsLength(6)
        self.threads.setToolTip("Your conversations with Claude. Pick one to carry on where you left off.")
        self.threads.currentIndexChanged.connect(self._pick_thread)
        new = QPushButton("New")
        new.setToolTip("Start a new conversation")
        new.clicked.connect(self.new_thread)
        delete = QPushButton("Delete")
        delete.setToolTip('Delete the selected conversation with Claude')
        delete.clicked.connect(self._delete_thread)
        settings = QPushButton("Settings")
        settings.setToolTip('Claude assistant settings: turn it on, choose how to connect and which model to use')
        settings.clicked.connect(self.open_settings)
        # The conversation on a row of its own: beside three buttons, in a sidebar 340 px wide, the box
        # showed "New convers" and "please mute I".
        root.addWidget(self.threads)
        top.addWidget(new)
        top.addWidget(delete)
        top.addStretch(1)
        top.addWidget(settings)
        root.addLayout(top)

        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        root.addWidget(self.view, 1)
        self.activity = QLabel("")
        self.activity.setWordWrap(True)
        self.activity.setStyleSheet(f"color:{theme.TEXT_DIM};")
        root.addWidget(self.activity)

        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Ask Claude... e.g. \"pan the altos a little left and add some reverb "
                                      "in the chorus\" (Enter sends, Shift+Enter for a new line)")
        self.input.setFixedHeight(76)
        self.input.installEventFilter(self)
        root.addWidget(self.input)
        row = QHBoxLayout()
        self.talk = QPushButton("Hold to talk")
        self.talk.setToolTip("Hold the button (or Ctrl+Space in the panel) and speak; let go to send")
        self.talk.pressed.connect(self._talk_start)
        self.talk.released.connect(self._talk_stop)
        self.send_button = QPushButton("Send")
        self.send_button.setToolTip('Send your message to Claude')
        self.send_button.clicked.connect(self.send)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("Stop Claude's reply part-way")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.talk)
        row.addStretch(1)
        row.addWidget(self.stop_button)
        row.addWidget(self.send_button)
        root.addLayout(row)
        QShortcut(QKeySequence("Ctrl+Space"), self, self._toggle_talk)
        self._talking = False
        self.refresh_threads()
        self._update_state()
        if self.prefs.claude_enabled and not os.environ.get("ACAPELLA_NO_SPEECH_WARMUP")                 and "pytest" not in sys.modules:
            self.speech.warm()

    # ---------------------------------------------------------------- settings
    def _settings(self) -> A.Settings:
        p = self.prefs
        return A.Settings(model=p.claude_model or A.MODEL, effort=p.claude_effort or "medium",
                          confirm_code=p.claude_confirm_code)

    def _make_assistant(self):
        """Your subscription through Claude Code, or the API with a key: the same panel, tools and threads."""
        if self.prefs.claude_backend == "api":
            return A.Assistant(self.studio, self.window_for_tools, self._settings(), call_main=self.caller,
                               confirm=self._confirm)
        from ..core.claude_code import ClaudeCodeAssistant

        return ClaudeCodeAssistant(self.studio, self.window_for_tools, self._settings(), call_main=self.caller,
                                   confirm=self._confirm)

    def open_settings(self) -> None:
        if AssistantSettingsDialog(self.prefs, self).exec():
            if self._busy:
                self._rebuild_after_reply = True       # the reply under way keeps its assistant
            else:
                self.assistant = self._make_assistant()
            self._update_state()

    def _problem(self) -> str | None:
        if not self.prefs.claude_enabled:
            return ("Claude is off. Press Settings to turn it on: it can use your Claude Pro / Max plan "
                    "(through Claude Code) or an Anthropic API key.")
        if self.prefs.claude_backend == "api":
            return A.sdk_problem()
        return None     # Claude Code's own problems (not installed, not signed in) are said when a request runs

    def _update_state(self) -> None:
        problem = self._problem()
        on = problem is None
        for w in (self.input, self.send_button, self.talk):
            w.setEnabled(on and not self._busy)
        self.stop_button.setEnabled(self._busy)
        if not on:
            self.activity.setText(problem)
        elif not self._busy and not self._activity:
            self.activity.setText("")

    def _confirm(self, title: str, detail: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Question, title, title, parent=self)
        box.setInformativeText(detail.split("\n\n")[0])
        box.setDetailedText(detail)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes

    # ---------------------------------------------------------------- threads
    def refresh_threads(self, select: str = "") -> None:
        self.threads.blockSignals(True)
        self.threads.clear()
        self._all = A.list_threads()
        for t in self._all:
            self.threads.addItem(f"{t.title}  ·  {t.created[5:16].replace('T', ' ')}", t.id)
        self.threads.blockSignals(False)
        if select:
            i = self.threads.findData(select)
            self.threads.setCurrentIndex(i)
        if self.threads.count() and self.thread is None:
            self.threads.setCurrentIndex(0)
            self._pick_thread(0)
        elif not self.threads.count():
            self.new_thread()

    def _pick_thread(self, index: int) -> None:
        if self._busy or index < 0:
            return
        tid = self.threads.itemData(index)
        self.thread = next((t for t in self._all if t.id == tid), None)
        self._live = ""
        self._render()

    def new_thread(self) -> None:
        if self._busy:
            return
        self.thread = A.Thread(project=str(self.studio.session.folder or ""))
        self.threads.blockSignals(True)
        self.threads.insertItem(0, "New conversation", self.thread.id)
        self.threads.setCurrentIndex(0)
        self.threads.blockSignals(False)
        self._live = ""
        self._render()
        self.input.setFocus()

    def _delete_thread(self) -> None:
        if self._busy or self.thread is None:
            return
        if QMessageBox.question(self, "Delete conversation", f"Delete \"{self.thread.title}\"?") != \
                QMessageBox.StandardButton.Yes:
            return
        A.delete_thread(self.thread)
        self.thread = None
        self.refresh_threads()

    # ---------------------------------------------------------------- sending
    def eventFilter(self, obj, event) -> bool:
        from PySide6.QtCore import QEvent

        if obj is self.input and event.type() == QEvent.Type.KeyPress and \
                event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and \
                not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.send()
            return True
        return super().eventFilter(obj, event)

    def send(self, text: str | None = None) -> None:
        text = (text if isinstance(text, str) else self.input.toPlainText()).strip()
        if not text or self._busy or not self.prefs.claude_enabled:
            return
        if self.thread is None:
            self.new_thread()
        self.input.clear()
        self._busy = True
        self._cancel = threading.Event()
        self._live = ""
        self._activity = []
        self._update_state()
        thread, cancel = self.thread, self._cancel
        self._pending = text          # shown at once; the worker adds it to the thread for good
        self._render()
        emit = self._ev.event.emit
        threading.Thread(target=lambda: self.assistant.send(thread, text, emit, cancel), daemon=True,
                         name="claude").start()

    def stop(self) -> None:
        self._cancel.set()
        self.activity.setText("Stopping...")

    def _on_event(self, kind: str, value: str) -> None:
        if kind == "text":
            self._live += value
            if not self._render_timer.isActive():   # a steady stream still shows every 60 ms
                self._render_timer.start()
        elif kind == "thinking":
            self.activity.setText("Thinking...")
        elif kind == "tool":
            self._activity.append(value)
            self.activity.setText("Working: " + value)
            if self._live and not self._live.endswith("\n"):
                self._live += "\n\n"
            self._live += f"*{value}...*\n\n"
            if not self._render_timer.isActive():   # a steady stream still shows every 60 ms
                self._render_timer.start()
        elif kind == "tool_done":
            if "changed the song" in value:
                self.changed_song.emit()
        elif kind == "error":
            self._live += f"\n\n**{value}**"
            if self.thread is not None:
                self.thread.transcript.append({"who": "note", "text": value})
            self._render()
        elif kind == "done":
            self._busy = False
            if getattr(self, "_rebuild_after_reply", False):
                # Settings saved while that reply ran: the next one uses the new model and backend.
                self._rebuild_after_reply = False
                self.assistant = self._make_assistant()
            self._live = ""
            self._pending = ""
            self._activity = []
            self.activity.setText("")
            self._update_state()
            if self.thread is not None:
                self.refresh_threads(select=self.thread.id)
            self._render()
            self.input.setFocus()

    def _render(self) -> None:
        parts = []
        thread = self.thread
        for m in (thread.transcript if thread else []):
            who = {"you": "**You**", "claude": "**Claude**", "note": "**Note**"}.get(m["who"], m["who"])
            parts.append(f"{who}\n\n{m['text']}")
        if self._pending and not any(m["who"] == "you" and m["text"] == self._pending
                                     for m in (thread.transcript[-3:] if thread else [])):
            parts.append(f"**You**\n\n{self._pending}")
        if self._live:
            parts.append(f"**Claude**\n\n{self._live}")
        if not parts:
            parts.append("Ask for anything in this song - \"make the bass warmer\", \"label bars 9-16 as the "
                         "chorus\", \"add a soft shaker on the beat track\", \"double the lead an octave up\". "
                         "Claude makes the change; Ctrl+Z undoes it.")
        self.view.setMarkdown("\n\n---\n\n".join(parts))
        self.view.moveCursor(QTextCursor.MoveOperation.End)

    # ---------------------------------------------------------------- talking
    def _toggle_talk(self) -> None:
        if self._talking:
            self._talk_stop()
        else:
            self._talk_start()

    def _talk_start(self) -> None:
        if self._busy or not self.prefs.claude_enabled or self._talking:
            return
        problem = self.speech.problem()
        if problem:
            self.activity.setText(problem)
            return
        try:
            self.mic.start()
        except Exception as exc:  # noqa: BLE001
            self.activity.setText(f"Could not open a microphone: {exc}")
            return
        self._talking = True
        self.talk.setText("Listening... (let go to send)")
        self.activity.setText("Listening...")

    def _talk_stop(self) -> None:
        if not self._talking:
            return
        self._talking = False
        self.talk.setText("Hold to talk")
        wav = self.mic.stop()
        if wav is None:
            self.activity.setText("Didn't catch that - hold the button while you speak.")
            return
        self.activity.setText("Understanding what you said..." if self.speech.proc else
                              "Understanding what you said (the first time loads the speech model)...")
        self.talk.setEnabled(False)

        def work():
            try:
                self._ev.heard.emit(self.speech.transcribe(wav))
            except Exception as exc:  # noqa: BLE001
                self._ev.heard_failed.emit(str(exc))
            finally:
                try:
                    wav.unlink()
                except OSError:
                    pass

        threading.Thread(target=work, daemon=True, name="speech").start()

    def _on_heard(self, text: str) -> None:
        self.talk.setEnabled(not self._busy and self.prefs.claude_enabled)
        if not text.strip():
            self.activity.setText("Didn't catch any words.")
            return
        self.activity.setText("")
        self.send(text)

    def _on_heard_failed(self, message: str) -> None:
        self.talk.setEnabled(True)
        self.activity.setText(f"Speech recognition failed: {message}")

    def shutdown(self) -> None:
        self._cancel.set()
        self.speech.close()
        if self.mic.engine is not None and getattr(self.mic.engine, "input_tap", None) is not None:
            self.mic.engine.input_tap = None
