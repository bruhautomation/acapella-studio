"""Drive the real Acapella Studio window with the real audio engine, the way a singer would.

Unit tests talk to the model; this talks to the window. It builds the real MainWindow
(on screen, not offscreen), lets it start the real-time engine on the user's own audio
device, and then works the app through its widgets: buttons are clicked with QTest,
menus are triggered as actions, keys are typed. What the speakers get is checked by
asking the engine to record its own output (the server's ``capture`` command), so a
test can say "the bass line is audible and at the right pitch", not only "the model
changed".

Nothing here touches the user's settings or songs: every run gets a temporary settings
folder (a copy of the user's audio preferences, so the same device is used) and works
on temporary copies of songs.

Use it from ``tools/e2e/smoke.py`` (the suite) or from a scratch script::

    with StudioApp() as app:
        app.new_song()
        ...
"""
from __future__ import annotations

import faulthandler
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
#: The Acapella Studio source to test. Defaults to this checkout; ``ACAPELLA_E2E_CODE`` points it at another
#: copy (a clean ``git archive HEAD`` export while other work is uncommitted here).
CODE = Path(os.environ.get("ACAPELLA_E2E_CODE", ROOT))
#: Songs and sung WAVs to test with (not in git: projects/ holds personal material).
SONGS = Path(os.environ.get("ACAPELLA_E2E_SONGS", ROOT / "projects"))


@dataclass
class Sound:
    """A stretch of what the engine sent to the device (stereo float, ``rate`` Hz)."""

    data: np.ndarray
    rate: int

    @property
    def mono(self) -> np.ndarray:
        return self.data.mean(axis=1) if self.data.ndim == 2 else self.data

    @property
    def seconds(self) -> float:
        return len(self.data) / float(self.rate or 1)

    def rms_db(self, start: float = 0.0, end: float | None = None) -> float:
        x = self.mono[int(start * self.rate): None if end is None else int(end * self.rate)]
        if x.size == 0:
            return -200.0
        return 20.0 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-10))

    def peak_db(self) -> float:
        return 20.0 * np.log10(max(float(np.max(np.abs(self.mono))) if self.mono.size else 0.0, 1e-10))

    def audible(self, floor_db: float = -50.0) -> bool:
        return self.rms_db() > floor_db

    def windows_db(self, win: float = 0.1) -> np.ndarray:
        """RMS level of every ``win``-second window, in dB."""
        n = max(1, int(win * self.rate))
        x = self.mono[: len(self.mono) // n * n].astype(np.float64).reshape(-1, n)
        return 20.0 * np.log10(np.maximum(np.sqrt(np.mean(x ** 2, axis=1)), 1e-10))

    def onsets(self, win: float = 0.01, jump_db: float = 12.0, floor_db: float = -45.0) -> list[float]:
        """Times (s) where the level jumps by ``jump_db`` within a window: clicks, drum hits."""
        lv = self.windows_db(win)
        out: list[float] = []
        for i in range(1, len(lv)):
            if lv[i] > floor_db and lv[i] - lv[i - 1] > jump_db:
                if not out or i * win - out[-1] > 0.08:
                    out.append(i * win)
        return out

    def pitch_hz(self, start: float = 0.0, end: float | None = None) -> float:
        """The strongest fundamental in a stretch (autocorrelation), 0 if unvoiced."""
        x = self.mono[int(start * self.rate): None if end is None else int(end * self.rate)].astype(np.float64)
        if x.size < 2048:
            return 0.0
        x = x[: 1 << int(np.log2(min(x.size, 1 << 15)))]
        x = x - x.mean()
        spec = np.fft.rfft(x * np.hanning(x.size), 2 * x.size)
        ac = np.fft.irfft(np.abs(spec) ** 2)[: x.size]
        lo, hi = int(self.rate / 1200), int(self.rate / 50)
        if ac[0] <= 0 or hi >= ac.size:
            return 0.0
        seg = ac[lo:hi]
        best = float(np.max(seg))
        if best / ac[0] < 0.3:
            return 0.0
        # The shortest lag whose peak is nearly as strong as the strongest: a steady tone has
        # peaks at every multiple of its period, and the longest one wins by a hair.
        peaks = [i for i in range(1, seg.size - 1)
                 if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.9 * best]
        lag = lo + (peaks[0] if peaks else int(np.argmax(seg)))
        return self.rate / lag

    def centroid_hz(self, start: float = 0.0, end: float | None = None) -> float:
        """Spectral centre of gravity: a brighter sound has a higher one."""
        x = self.mono[int(start * self.rate): None if end is None else int(end * self.rate)].astype(np.float64)
        if x.size < 256:
            return 0.0
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
        f = np.fft.rfftfreq(x.size, 1.0 / self.rate)
        return float((spec * f).sum() / max(spec.sum(), 1e-12))

    def save(self, path: Path) -> None:
        import soundfile as sf

        sf.write(str(path), self.data, self.rate)


@dataclass
class Finding:
    workflow: str
    title: str
    detail: str
    severity: str = "bug"          # bug | usability | note
    shot: str | None = None


@dataclass
class StepResult:
    workflow: str
    name: str
    ok: bool
    detail: str = ""
    seconds: float = 0.0


class StudioApp:
    """The real Acapella Studio window, started fresh in a sandbox."""

    def __init__(self, out_dir: Path | None = None, audio: bool = True, size=(1600, 950),
                 timeout_s: float = float(os.environ.get("E2E_TIMEOUT", 1800))) -> None:
        self.out = Path(out_dir or ROOT / "tools" / "e2e" / "results" / time.strftime("%Y%m%d-%H%M%S"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.audio = audio
        self.size = size
        self.timeout_s = timeout_s
        self.errors: list[str] = []          # uncaught exceptions while the app ran
        self.dialogs: list[str] = []         # modal dialogs that popped up unasked
        self.steps: list[StepResult] = []
        self.findings: list[Finding] = []
        self._shot_n = 0
        self.app = None
        self.w = None

    # ---------------------------------------------------------------- lifecycle
    def __enter__(self) -> "StudioApp":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> None:
        faulthandler.enable()
        faulthandler.dump_traceback_later(self.timeout_s, exit=True)
        cfg = Path(tempfile.mkdtemp(prefix="acapella_e2e_cfg_"))
        self.cfg = cfg
        (cfg / "Acapella Studio").mkdir(parents=True, exist_ok=True)
        real = Path(os.environ.get("APPDATA", "")) / "Acapella Studio" / "preferences.json"
        prefs = json.loads(real.read_text(encoding="utf-8")) if real.is_file() else {}
        keep = {k: prefs[k] for k in (
            "input_device", "output_device", "sample_rate", "block_size", "exclusive_mode",
            "latency_mode", "audio_engine", "input_latency_samples", "output_latency_samples",
            "latency_samples_rate", "ai_engine_dir") if k in prefs}
        keep.update(tour_seen=True, audio_configured=True, start_card=False, recent_projects=[],
                    claude_enabled=False, ask_keep_take=False)
        (cfg / "Acapella Studio" / "preferences.json").write_text(json.dumps(keep), encoding="utf-8")
        self.work = Path(tempfile.mkdtemp(prefix="acapella_e2e_songs_"))
        os.environ["ACAPELLA_CONFIG_DIR"] = str(cfg)
        os.environ["ACAPELLA_SONGS_DIR"] = str(self.work)
        if self.audio:
            os.environ.pop("ACAPELLA_NO_AUDIO", None)
        else:
            os.environ["ACAPELLA_NO_AUDIO"] = "1"
        if (ROOT / "ai").is_dir():
            os.environ.setdefault("ACAPELLA_AI_DIR", str(ROOT / "ai"))
        sys.path.insert(0, str(CODE))
        from PySide6.QtWidgets import QApplication, QMessageBox

        from acapella.ui.app import build_app

        def hook(etype, value, tb):
            text = "".join(traceback.format_exception(etype, value, tb))
            self.errors.append(text)
            sys.__stderr__.write("\n[e2e] UNCAUGHT: " + text)

        sys.excepthook = hook
        import threading

        threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)
        self.app, self.w = build_app(["acapella-studio"])
        self.QApplication = QApplication
        self.w.resize(*self.size)
        self.w.move(40, 40)
        self.w.show()
        self.w.raise_()
        self.w.activateWindow()
        self.studio = self.w.studio
        # Also inside dialogs' own event loops, where pump() is not running.
        from PySide6.QtCore import QTimer

        self._watch = QTimer()
        self._watch.timeout.connect(self._dismiss_surprise_dialogs)
        self._watch.start(250)
        self.pump(2.0)
        if self.audio:
            self.wait_until(lambda: self.studio.realtime, 20, "the real-time engine to start")

    def close(self) -> None:
        if self.w is None:
            return
        try:
            self.studio.stop()
        except Exception:  # noqa: BLE001
            pass
        self.w._confirm_discard = lambda: True
        try:
            self.w.close()
            self.pump(1.0)
            self.studio.shutdown()
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"closing: {exc!r}")
        faulthandler.cancel_dump_traceback_later()
        self.w = None

    # ---------------------------------------------------------------- driving
    def pump(self, seconds: float = 0.05) -> None:
        """Let the window run for a while (events, timers, the engine's status pushes)."""
        end = time.perf_counter() + seconds
        while True:
            self.app.processEvents()
            self._dismiss_surprise_dialogs()
            if time.perf_counter() >= end:
                break
            time.sleep(0.005)

    def wait_until(self, pred: Callable[[], bool], timeout: float, what: str) -> bool:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            try:
                if pred():
                    return True
            except Exception:  # noqa: BLE001 - not ready yet
                pass
            self.pump(0.05)
        raise TimeoutError(f"waited {timeout:.0f} s for {what}")

    def click(self, widget, pos=None, button=None) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        assert widget is not None, "nothing to click"
        assert widget.isVisible(), f"{widget.objectName() or type(widget).__name__} is not visible"
        assert widget.isEnabled(), f"{getattr(widget, 'text', lambda: '')() or type(widget).__name__} is disabled"
        if pos is None:
            QTest.mouseClick(widget, button or Qt.MouseButton.LeftButton)
        else:
            QTest.mouseClick(widget, button or Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
        self.pump(0.15)

    def key(self, key, modifiers=None, widget=None) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        QTest.keyClick(widget or self.app.focusWidget() or self.w, key,
                       modifiers or Qt.KeyboardModifier.NoModifier)
        self.pump(0.1)

    def action(self, path: str):
        """The menu action at "Menu > Item" (as the shortcut list names commands)."""
        cmds = getattr(self.w, "_commands", {})
        if path in cmds:
            return cmds[path][0]
        menu_name, _, item = path.partition(" > ")
        for a in self.w.menuBar().actions():
            if a.text().replace("&", "") == menu_name and a.menu() is not None:
                found = self._find_in_menu(a.menu(), item)
                if found is not None:
                    return found
        raise KeyError(path)

    def _find_in_menu(self, menu, item):
        head, _, rest = item.partition(" > ")
        for a in menu.actions():
            t = a.text().replace("&", "").split("\t")[0]
            if rest and a.menu() is not None and t == head:
                return self._find_in_menu(a.menu(), rest)
            if not rest and t == head:
                return a
        return None

    def trigger(self, path: str) -> None:
        a = self.action(path)
        assert a.isEnabled(), f"menu item {path} is disabled"
        a.trigger()
        self.pump(0.3)

    def find(self, cls=None, text: str | None = None, name: str | None = None, parent=None,
             visible: bool = True):
        """The first widget of a class / with this text / object name."""
        from PySide6.QtWidgets import QWidget

        root = parent or self.w
        found = []
        for wd in root.findChildren(cls or QWidget):
            if visible and not wd.isVisible():
                continue
            if name is not None and wd.objectName() != name:
                continue
            if text is not None:
                t = wd.text() if hasattr(wd, "text") and callable(wd.text) else ""
                if text.lower() not in (t or "").replace("&", "").lower():
                    continue
            found.append(wd)
        return found[0] if found else None

    def modal(self, timeout: float = 5.0):
        """The modal dialog that is open now (waits for one to appear)."""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            d = self.QApplication.activeModalWidget()
            if d is not None:
                return d
            self.app.processEvents()
            time.sleep(0.01)
        return None

    def with_modal(self, open_it: Callable[[], None], *handlers: Callable[[object], None],
                   timeout: float = 20.0) -> None:
        """Open something that shows modal dialogs, and work each one while it is open: the first
        dialog goes to the first handler, the next one (opened by the first) to the second..."""
        from PySide6.QtCore import QTimer

        state = {"i": 0, "error": None, "returned": False, "seen": set()}

        def poll():
            if state["returned"]:
                return
            d = self.QApplication.activeModalWidget()
            if d is not None and id(d) not in state["seen"] and d.isVisible():
                state["seen"].add(id(d))
                i = state["i"]
                state["i"] += 1
                try:
                    if i >= len(handlers):
                        raise AssertionError(f"an unexpected dialog: {d.windowTitle()!r}")
                    handlers[i](d)
                except Exception as exc:  # noqa: BLE001
                    state["error"] = state["error"] or exc
                    self.shot("dialog_failed", d)
                    try:
                        d.reject()
                    except Exception:  # noqa: BLE001
                        pass
            QTimer.singleShot(40, poll)

        QTimer.singleShot(40, poll)
        self._expect_modal = True
        t0 = time.perf_counter()
        try:
            open_it()
        finally:
            state["returned"] = True
            self._expect_modal = False
        self.pump(0.1)
        if state["error"] is not None:
            raise state["error"]
        if state["i"] < len(handlers):
            raise AssertionError(f"expected {len(handlers)} dialog(s), saw {state['i']} "
                                 f"({time.perf_counter() - t0:.1f} s)")

    _expect_modal = False

    def _dismiss_surprise_dialogs(self) -> None:
        # Message boxes that open by themselves (errors, warnings) block a real user too:
        # note them, screenshot them, and close them so the run goes on.
        if self._expect_modal:
            return
        from PySide6.QtWidgets import QMessageBox

        d = self.QApplication.activeModalWidget()
        if isinstance(d, QMessageBox) and d.isVisible():
            text = f"{d.windowTitle()}: {d.text()}"
            self.dialogs.append(text)
            self.shot("surprise_dialog", d)
            sys.__stderr__.write(f"\n[e2e] DIALOG: {text}\n")
            d.reject() if d.escapeButton() is None else d.escapeButton().click()

    # ---------------------------------------------------------------- seeing and hearing
    def shot(self, name: str, widget=None) -> Path:
        self.app.processEvents()
        self._shot_n += 1
        p = self.out / f"{self._shot_n:02d}_{name}.png"
        (widget or self.w).grab().save(str(p))
        return p

    def screen_shot(self, name: str) -> Path:
        """What is really on the monitor around the window (plug-in windows, popups)."""
        self.app.processEvents()
        self._shot_n += 1
        p = self.out / f"{self._shot_n:02d}_{name}.png"
        screen = self.w.screen()
        screen.grabWindow(0).save(str(p))
        return p

    def os_click(self, x: int, y: int) -> None:
        """A real mouse click at screen pixel (x, y): for windows that are not Qt's own
        (a plug-in's editor lives in the audio server's process)."""
        import ctypes

        user32 = ctypes.windll.user32
        user32.SetCursorPos(int(x), int(y))
        time.sleep(0.05)
        user32.mouse_event(0x0002, 0, 0, 0, 0)   # left down
        time.sleep(0.05)
        user32.mouse_event(0x0004, 0, 0, 0, 0)   # left up
        self.pump(0.3)

    def os_key(self, vk: int, down: bool) -> None:
        """A real key press or release (Windows virtual-key code), to whatever has focus."""
        import ctypes

        ctypes.windll.user32.keybd_event(vk, 0, 0 if down else 0x0002, 0)
        self.pump(0.05)

    def os_focus_main(self) -> None:
        """Click Acapella Studio's own window (its status bar) for real, as a user does to come back to it."""
        g = self.w.statusBar()
        p = g.mapToGlobal(g.rect().center())
        ratio = self.w.devicePixelRatioF()
        self.os_click(int(p.x() * ratio), int(p.y() * ratio))

    @staticmethod
    def window_rect(hwnd: int) -> tuple[int, int, int, int]:
        import ctypes
        from ctypes import wintypes

        r = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(r))
        return r.left, r.top, r.right, r.bottom

    @property
    def engine(self):
        return self.studio.engine

    def capture(self, seconds: float, name: str | None = None) -> Sound:
        """Record what the engine sends to the device for the next ``seconds``, while the
        window keeps running."""
        import soundfile as sf

        assert self.studio.realtime, "the real-time engine is not running"
        self.engine.call("capture", seconds=seconds + 0.5)
        self.pump(seconds)
        path = self.out / f"audio_{name or int(time.time() * 1000)}.wav"
        self.engine.call("capture_save", file=str(path))
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        if name is None:
            path.unlink(missing_ok=True)
        return Sound(data, rate)

    # ---------------------------------------------------------------- bookkeeping
    def step(self, workflow: str, name: str):
        return _Step(self, workflow, name)

    def finding(self, workflow: str, title: str, detail: str, severity: str = "bug",
                shot: Path | None = None) -> None:
        self.findings.append(Finding(workflow, title, detail, severity, shot.name if shot else None))
        sys.__stderr__.write(f"\n[e2e] FINDING ({severity}) {workflow}: {title} - {detail}\n")

    def findings_once(self, workflow: str, title: str, detail: str, severity: str = "bug") -> None:
        if not any(f.title == title for f in self.findings):
            self.finding(workflow, title, detail, severity)

    def report_json(self) -> Path:
        p = self.out / "report.json"
        p.write_text(json.dumps({
            "steps": [s.__dict__ for s in self.steps],
            "findings": [f.__dict__ for f in self.findings],
            "errors": self.errors,
            "dialogs": self.dialogs,
        }, indent=2), encoding="utf-8")
        return p


class _Step:
    def __init__(self, app: StudioApp, workflow: str, name: str) -> None:
        self.app, self.workflow, self.name = app, workflow, name

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.errors_before = len(self.app.errors)
        sys.__stderr__.write(f"[e2e] {self.workflow}: {self.name} ...\n")
        return self

    def __exit__(self, etype, value, tb):
        dt = time.perf_counter() - self.t0
        new_errors = self.app.errors[self.errors_before:]
        ok = etype is None and not new_errors
        detail = ""
        if etype is not None:
            detail = f"{etype.__name__}: {value}"
            self.app.errors.append("".join(traceback.format_exception(etype, value, tb)))
        elif new_errors:
            detail = "uncaught error: " + new_errors[-1].strip().splitlines()[-1]
        self.app.steps.append(StepResult(self.workflow, self.name, ok, detail, round(dt, 2)))
        sys.__stderr__.write(f"[e2e]   {'ok' if ok else 'FAILED'} ({dt:.1f} s) {detail}\n")
        try:
            self.app.studio.stop()
        except Exception:  # noqa: BLE001
            pass
        return etype is not None and not issubclass(etype, KeyboardInterrupt)
