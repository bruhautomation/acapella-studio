"""Diagnostics: log files, crash and freeze capture, and bug reports.

Acapella Studio runs without a console (pythonw, or the windowed packaged exe), so anything printed or
logged to stderr reaches nobody. Everything that goes wrong is kept here instead:

``<settings>/logs/`` (``%APPDATA%\\Acapella Studio\\logs`` on Windows)
    ``acapella.log``      the app's log, rotated (2 MB x 5): uncaught errors on every thread, Qt
                        warnings, logged warnings, the user's recent actions, engine stops
    ``engine.log``      everything the real-time engine prints, rotated the same way
    ``crash-native.log``  Python stacks of every thread when the process dies hard (faulthandler)
    ``freeze-*.txt``    what every thread was doing when the window stopped responding
    ``engine-dumps/``   minidumps the engine writes when it crashes (engine/server/CrashDump.cpp)
    ``running-<pid>.json``  present while Acapella Studio runs; one left behind means it did not close cleanly

Nothing here imports Qt, so it is all testable without a window. ``ui/diagnostics_ui.py`` adds
the Qt parts (message handler, heartbeat, crash dialog). A bug report (``build_report``) is a zip
of the above plus versions and the preferences, with secrets and the user's name removed.
"""
from __future__ import annotations

import collections
import datetime as dt
import faulthandler
import json
import logging
import logging.handlers
import os
import platform
import re
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path
from typing import Callable, Iterable

LOGGER_NAME = "strata"
ENGINE_LOGGER_NAME = "strata.engine"
LOG_BYTES = 2_000_000
LOG_BACKUPS = 5
#: The window is "frozen" once its heartbeat is older than this.
FREEZE_SECONDS = 5.0
#: Backstop for a freeze that holds the GIL (stuck inside C code), where the Python watchdog
#: cannot run: faulthandler's own C thread dumps every stack after this long.
HARD_FREEZE_SECONDS = 20.0
#: Keep this many freeze reports and engine dumps; older ones are deleted.
KEEP_REPORT_FILES = 10
BREADCRUMBS = 200

log = logging.getLogger(LOGGER_NAME)

_lock = threading.RLock()
_breadcrumbs: collections.deque = collections.deque(maxlen=BREADCRUMBS)
_error_listeners: list[Callable[[str, str], None]] = []
_state: dict = {}


# -- where things go ------------------------------------------------------------------------------
def logs_dir() -> Path:
    """``<settings>/logs``. ``ACAPELLA_LOGS_DIR`` overrides it (tests)."""
    override = os.environ.get("ACAPELLA_LOGS_DIR")
    if override:
        return Path(override)
    from .prefs import settings_dir

    return settings_dir() / "logs"


def engine_dump_dir() -> Path:
    return logs_dir() / "engine-dumps"


def _ensure_dir() -> Path | None:
    try:
        folder = logs_dir()
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    except OSError:
        return None


# -- versions -------------------------------------------------------------------------------------
def versions() -> dict[str, str]:
    """What a bug report needs to know about this copy of Acapella Studio and the machine it runs on."""
    from ..version import __version__

    info = {
        "strata": __version__,
        "packaged": "yes" if getattr(sys, "frozen", False) else "no (source)",
        "python": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import PySide6

        info["pyside6"] = PySide6.__version__
        from PySide6.QtCore import qVersion

        info["qt"] = qVersion()
    except Exception:  # noqa: BLE001 - optional in tests
        pass
    for name in ("numpy", "scipy", "soundfile", "mido"):
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None)
        if version:
            info[name] = str(version)
    return info


# -- logging --------------------------------------------------------------------------------------
class _Formatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s.%(msecs)03d %(levelname)-7s [%(threadName)s] %(name)s: %(message)s",
                         "%Y-%m-%d %H:%M:%S")


def setup_logging(level: int = logging.INFO) -> Path | None:
    """Send the app's logging to ``acapella.log`` and the engine's to ``engine.log``. Idempotent.

    The root logger gets the file handler, so the warnings modules already log (plug-in installs,
    imports, loudness...) are kept too; before this they went to a stderr that does not exist.
    """
    with _lock:
        if _state.get("log_path"):
            return _state["log_path"]
        folder = _ensure_dir()
        if folder is None:
            return None
        try:
            handler = logging.handlers.RotatingFileHandler(
                folder / "acapella.log", maxBytes=LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8",
                delay=False)
            engine_handler = logging.handlers.RotatingFileHandler(
                folder / "engine.log", maxBytes=LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8")
        except OSError:
            return None
        handler.setFormatter(_Formatter())
        engine_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        root = logging.getLogger()
        root.addHandler(handler)
        if root.level == logging.NOTSET or root.level > level:
            root.setLevel(level)
        engine = logging.getLogger(ENGINE_LOGGER_NAME)
        engine.addHandler(engine_handler)
        engine.propagate = False              # chatty: its own file, not the app's
        engine.setLevel(logging.INFO)
        logging.captureWarnings(True)
        _state.update(log_path=folder / "acapella.log", handlers=[(root, handler), (engine, engine_handler)])
        bar = "=" * 72
        log.info(bar)
        log.info("Acapella Studio started, pid %d", os.getpid())
        for key, value in versions().items():
            log.info("  %-8s %s", key, value)
        return _state["log_path"]


def engine_line(line: str) -> None:
    """One line the engine printed."""
    logging.getLogger(ENGINE_LOGGER_NAME).info(line)


# -- breadcrumbs ----------------------------------------------------------------------------------
def breadcrumb(text: str, *, log_it: bool = True) -> None:
    """Remember something the user did (a menu command, a play, a record). The newest 200 go in
    every bug report; they are also logged, so a hard crash still leaves them in acapella.log."""
    stamp = dt.datetime.now().strftime("%H:%M:%S")
    _breadcrumbs.append(f"{stamp} {text}")
    if log_it:
        log.info("action: %s", text)


def recent_actions() -> list[str]:
    return list(_breadcrumbs)


# -- uncaught errors ------------------------------------------------------------------------------
def on_error(listener: Callable[[str, str], None]) -> None:
    """Call ``listener(summary, details)`` after any uncaught error is logged (on the thread it
    happened on: a UI listener must hand it to the main thread itself)."""
    _error_listeners.append(listener)


def report_exception(kind, value, trace, where: str = "") -> None:
    """Log an uncaught error and tell the listeners."""
    details = "".join(traceback.format_exception(kind, value, trace))
    summary = f"{kind.__name__}: {value}" if kind is not None else str(value)
    log.error("Uncaught error%s\n%s", f" in {where}" if where else "", details.rstrip())
    for listener in list(_error_listeners):
        try:
            listener(summary, details)
        except Exception:  # noqa: BLE001 - a broken listener must not hide the error
            log.exception("error listener failed")


def install_hooks() -> None:
    """Catch errors nobody caught on every thread, and hard crashes. Idempotent."""
    with _lock:
        if _state.get("hooks"):
            return
        _state["hooks"] = True
    previous = sys.excepthook

    def excepthook(kind, value, trace) -> None:
        if issubclass(kind, KeyboardInterrupt):
            previous(kind, value, trace)
            return
        report_exception(kind, value, trace, "the main thread")
        if sys.stderr is not None:                       # None under pythonw / the windowed exe
            previous(kind, value, trace)

    def thread_hook(args) -> None:
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread is not None else "a thread"
        report_exception(args.exc_type, args.exc_value, args.exc_traceback, f"thread {name}")

    def unraisable_hook(unraisable) -> None:
        # __del__ and friends: logged, never shown (they are rarely the user's problem)
        details = "".join(traceback.format_exception(
            unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback))
        log.warning("Ignored error %s: %s", unraisable.err_msg or "", details.rstrip())

    sys.excepthook = excepthook
    threading.excepthook = thread_hook
    sys.unraisablehook = unraisable_hook
    _enable_faulthandler()


def _enable_faulthandler() -> None:
    folder = _ensure_dir()
    if folder is None:
        return
    try:
        handle = open(folder / "crash-native.log", "a", encoding="utf-8")  # noqa: SIM115 - kept open
        handle.write(f"\n=== Acapella Studio {os.getpid()} started {dt.datetime.now().isoformat(timespec='seconds')} ===\n")
        handle.flush()
        faulthandler.enable(handle, all_threads=True)
        _state["fault_file"] = handle
    except (OSError, RuntimeError, ValueError):
        pass


# -- clean shutdown, and noticing an unclean one --------------------------------------------------
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259               # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def mark_running() -> list[dict]:
    """Note that this Acapella Studio is running, and return the sessions that ended without saying so
    (a crash, a kill from Task Manager, a power cut). Their markers are removed."""
    folder = _ensure_dir()
    if folder is None:
        return []
    unclean: list[dict] = []
    for marker in folder.glob("running-*.json"):
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        pid = int(info.get("pid", 0) or 0)
        if pid == os.getpid() or _pid_alive(pid):
            continue
        unclean.append(info)
        try:
            marker.unlink()
        except OSError:
            pass
    mine = folder / f"running-{os.getpid()}.json"
    try:
        from ..version import __version__

        mine.write_text(json.dumps({"pid": os.getpid(), "version": __version__,
                                    "started": dt.datetime.now().isoformat(timespec="seconds")}),
                        encoding="utf-8")
        _state["marker"] = mine
    except OSError:
        pass
    for info in unclean:
        log.warning("The previous Acapella Studio (pid %s, started %s) did not close cleanly",
                    info.get("pid", "?"), info.get("started", "?"))
    return unclean


def mark_clean_exit() -> None:
    """Acapella Studio is closing normally."""
    marker = _state.pop("marker", None)
    log.info("Acapella Studio closed normally")
    stop_watchdog()
    if marker is not None:
        try:
            marker.unlink()
        except OSError:
            pass


# -- freeze watchdog ------------------------------------------------------------------------------
def heartbeat() -> None:
    """The UI thread calls this a few times a second (ui/diagnostics_ui.py)."""
    _state["beat"] = time.monotonic()
    if _state.get("hard_freeze_armed"):
        try:
            faulthandler.dump_traceback_later(HARD_FREEZE_SECONDS, repeat=False,
                                              file=_state["hard_freeze_file"], exit=False)
        except (RuntimeError, ValueError, OSError):
            _state["hard_freeze_armed"] = False


def thread_stacks() -> str:
    """Every Python thread's stack, by name."""
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    out = []
    for ident, frame in sys._current_frames().items():  # noqa: SLF001 - this is what it is for
        out.append(f"--- thread {names.get(ident, '?')} ({ident}) ---")
        out.append("".join(traceback.format_stack(frame)).rstrip())
    return "\n".join(out)


def _prune(folder: Path, pattern: str, keep: int = KEEP_REPORT_FILES) -> None:
    files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime if p.exists() else 0)
    for old in files[:-keep] if keep else files:
        try:
            old.unlink()
        except OSError:
            pass


def write_freeze_report(seconds: float) -> Path | None:
    folder = _ensure_dir()
    if folder is None:
        return None
    path = folder / f"freeze-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.txt"
    text = (f"The window did not respond for {seconds:.1f} s.\n\nRecent actions:\n"
            + "\n".join(recent_actions()[-30:]) + "\n\n" + thread_stacks() + "\n")
    try:
        path.write_text(text, encoding="utf-8")
    except OSError:
        return None
    _prune(folder, "freeze-*.txt")
    return path


def start_watchdog(freeze_seconds: float = FREEZE_SECONDS,
                   on_freeze: Callable[[float, Path | None], None] | None = None) -> None:
    """Watch the heartbeat; when it stops for ``freeze_seconds``, save every thread's stack once
    per freeze, and log how long the freeze lasted when it ends."""
    if _state.get("watchdog"):
        return
    heartbeat()
    stop = threading.Event()
    folder = _ensure_dir()
    if folder is not None:
        try:
            _state["hard_freeze_file"] = open(folder / "freeze-hard.log", "a", encoding="utf-8")  # noqa: SIM115
            _state["hard_freeze_armed"] = True
            heartbeat()
        except OSError:
            pass

    def watch() -> None:
        frozen_since = None
        while not stop.wait(0.5):
            age = time.monotonic() - _state.get("beat", time.monotonic())
            if age >= freeze_seconds and frozen_since is None:
                frozen_since = time.monotonic() - age
                path = write_freeze_report(age)
                log.error("The window has not responded for %.1f s; stacks saved to %s", age, path)
                if on_freeze is not None:
                    try:
                        on_freeze(age, path)
                    except Exception:  # noqa: BLE001
                        pass
            elif age < freeze_seconds and frozen_since is not None:
                log.warning("The window responded again after %.1f s", time.monotonic() - frozen_since)
                frozen_since = None

    thread = threading.Thread(target=watch, name="acapella-freeze-watchdog", daemon=True)
    _state["watchdog"] = (thread, stop)
    thread.start()


def stop_watchdog() -> None:
    entry = _state.pop("watchdog", None)
    if entry is not None:
        entry[1].set()
    if _state.pop("hard_freeze_armed", False):
        try:
            faulthandler.cancel_dump_traceback_later()
        except RuntimeError:
            pass


# -- engine dumps ---------------------------------------------------------------------------------
def prepare_engine_dumps() -> Path | None:
    """The folder the engine writes crash dumps to (passed as ``--dump-dir``), old dumps pruned:
    each is tens of MB."""
    folder = engine_dump_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    _prune(folder, "*.dmp", keep=3)
    return folder


def describe_exit_code(code: int | None) -> str:
    """An engine exit code in words: Windows crashes are NTSTATUS values (0xC0000005...)."""
    if code is None:
        return "still running"
    unsigned = code & 0xFFFFFFFF
    known = {
        0: "exited normally",
        0xC0000005: "crashed: access violation",
        0xC0000374: "crashed: heap corruption",
        0xC00000FD: "crashed: stack overflow",
        0xC0000409: "crashed: stack buffer overrun / fail-fast",
        0xC000001D: "crashed: illegal instruction",
        0xC0000094: "crashed: divide by zero",
        0x80000003: "crashed: breakpoint",
        3: "aborted (abort or unhandled C++ exception)",
        1: "exited with error 1",
    }
    words = known.get(unsigned)
    if words is None and code < 0 and sys.platform != "win32":
        words = f"killed by signal {-code}"
    hexed = f"0x{unsigned:08X}" if unsigned > 0xFFFF else str(code)
    return f"{words or 'exited'} (code {hexed})"


# -- bug reports ----------------------------------------------------------------------------------
_SECRET_KEY_NAME = re.compile(r"(api[_-]?key|token|secret|passw|auth|cookie|credential)", re.I)
_SECRET_VALUE = re.compile(
    r"(sk-ant-[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{20,}|xi-[A-Za-z0-9]{16,}|"
    r"(?i:bearer)\s+[A-Za-z0-9._\-]{12,})")
REMOVED = "<removed>"


def _known_secrets() -> list[str]:
    found = []
    try:
        from .assistant import get_api_key

        key = get_api_key()
        if key:
            found.append(key)
    except Exception:  # noqa: BLE001 - no keyring, no key: nothing to hide
        pass
    for name in ("ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY", "XI_API_KEY"):
        value = os.environ.get(name)
        if value:
            found.append(value)
    return [s for s in found if len(s) >= 8]


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Remove secrets and the user's name from text going into a report."""
    for secret in secrets:
        text = text.replace(secret, REMOVED)
    text = _SECRET_VALUE.sub(REMOVED, text)
    home = str(Path.home())
    if len(home) > 3:
        text = text.replace(home, "~").replace(home.replace("\\", "/"), "~")
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if len(user) >= 3:
        text = re.sub(rf"(?i)(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "<user>", text)
    return text


def redact_settings(value, secrets: Iterable[str] = ()):
    """Preferences, with any value under a secret-looking name removed."""
    secrets = list(secrets)
    if isinstance(value, dict):
        return {key: (REMOVED if _SECRET_KEY_NAME.search(str(key)) and value_ not in ("", None, False)
                      else redact_settings(value_, secrets))
                for key, value_ in value.items()}
    if isinstance(value, list):
        return [redact_settings(item, secrets) for item in value]
    if isinstance(value, str):
        return redact_text(value, secrets)
    return value


def _tail(path: Path, max_bytes: int) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def summary_text(problem: str = "", details: str = "", extra: dict | None = None,
                 secrets: Iterable[str] | None = None) -> str:
    """The short, pasteable report: what happened, versions, recent actions, the log's tail."""
    secrets = list(_known_secrets() if secrets is None else secrets)
    lines = ["Acapella Studio bug report", f"Made: {dt.datetime.now().isoformat(timespec='seconds')}", ""]
    if problem:
        lines += ["What happened:", problem, ""]
    lines += ["Versions:"] + [f"  {k}: {v}" for k, v in versions().items()]
    for key, value in (extra or {}).items():
        lines.append(f"  {key}: {value}")
    if details:
        lines += ["", "Details:", details.rstrip()]
    lines += ["", "Recent actions:"] + [f"  {a}" for a in recent_actions()[-40:]]
    tail = _tail(logs_dir() / "acapella.log", 12_000)
    if tail:
        lines += ["", "End of acapella.log:", tail.rstrip()]
    return redact_text("\n".join(lines) + "\n", secrets)


def build_report(destination: Path, problem: str = "", details: str = "",
                 extra: dict | None = None) -> Path:
    """Write a bug-report zip: the summary, every log, freeze and crash file, the newest engine
    dump, and the preferences, all with secrets and the user's name removed."""
    secrets = _known_secrets()
    folder = logs_dir()
    for _, handler in _state.get("handlers", []):
        try:
            handler.flush()
        except Exception:  # noqa: BLE001
            pass
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.txt", summary_text(problem, details, extra, secrets))
        zf.writestr("recent-actions.txt", "\n".join(recent_actions()) + "\n")
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and (path.suffix in (".log", ".txt") or ".log." in path.name):
                    text = path.read_text(encoding="utf-8", errors="replace")
                    zf.writestr(f"logs/{path.name}", redact_text(text, secrets))
            dumps = sorted(engine_dump_dir().glob("*.dmp"), key=lambda p: p.stat().st_mtime) \
                if engine_dump_dir().is_dir() else []
            if dumps:
                zf.write(dumps[-1], f"engine-dumps/{dumps[-1].name}")
        try:
            from .prefs import settings_path

            prefs = json.loads(settings_path().read_text(encoding="utf-8"))
            zf.writestr("preferences.json", json.dumps(redact_settings(prefs, secrets), indent=2))
        except (OSError, ValueError, ImportError):
            pass
    log.info("Bug report saved to %s", destination)
    return destination


def default_report_name() -> str:
    return f"AcapellaStudio-bug-report-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.zip"


def start(level: int = logging.INFO) -> list[dict]:
    """Everything at once, as early as possible: logs, hooks, the running marker. Returns the
    earlier sessions that did not close cleanly."""
    setup_logging(level)
    install_hooks()
    return mark_running()


def _reset_for_tests() -> None:
    """Undo setup (tests only)."""
    stop_watchdog()
    for logger, handler in _state.get("handlers", []):
        logger.removeHandler(handler)
        handler.close()
    fault = _state.get("fault_file")
    if fault is not None:
        try:
            faulthandler.disable()
            fault.close()
        except Exception:  # noqa: BLE001
            pass
    hard = _state.get("hard_freeze_file")
    if hard is not None:
        hard.close()
    _state.clear()
    _breadcrumbs.clear()
    _error_listeners.clear()
    sys.excepthook = sys.__excepthook__
    threading.excepthook = threading.__excepthook__
    sys.unraisablehook = sys.__unraisablehook__
