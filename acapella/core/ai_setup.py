"""Set up AI features: put the AI engine on this computer, with no questions and nothing to install by hand.

The installers carry the engine's code (ai/core, ai/thirdparty) and ``uv``, a small program that fetches Python
and Python packages. The rest is too big for a GitHub release file (2 GB at most), so :func:`run` downloads it
into :func:`from_recording.setup_dir`:

  1. the engine's code, copied out of the app
  2. a Python of its own, and the libraries in ai/requirements-app.txt at the versions in
     ai/constraints-app.txt (PyTorch for the graphics card when there is an NVIDIA one, else the smaller build)
  3. the models listed in ai/setup_files.json, each from its author's public page, pinned to one version and
     checked against its SHA-256
  4. a check that it all runs (ai/core/check.py)

No account is needed for any of it. It can be stopped, or cut off, at any point: what was downloaded is kept
and the next run carries on. Nothing here needs Qt.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from ..version import __version__
from . import from_recording as FR

log = logging.getLogger("strata.ai_setup")
Progress = Callable[[float, str], None]

#: Room needed on the disk (bytes), beyond the models: the libraries, and the space installing them takes.
LIBRARIES_CPU = 3 * 10**9
LIBRARIES_GPU = 9 * 10**9
#: PyTorch for NVIDIA cards. cu126 (CUDA 12), not cu130: faster-whisper borrows its CUDA 12 libraries.
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
PYTHON_VERSION = "3.12"
STAMP = "installed.json"
STOPPED = "stopped"
RETRIES = 5


class SetupError(Exception):
    pass


class Cancelled(SetupError):
    def __init__(self) -> None:
        super().__init__("Cancelled")


def source_dir() -> Path:
    """The engine's code that came with this copy of the app."""
    return FR.APP_DIR / "ai"


def uv_program() -> Path | None:
    name = "uv.exe" if sys.platform == "win32" else "uv"
    bundled = FR.APP_DIR / "uv" / name
    if bundled.exists():
        return bundled
    found = shutil.which("uv")
    return Path(found) if found else None


def available() -> bool:
    """Whether this copy of the app can set the engine up."""
    return (source_dir() / "setup_files.json").exists() and uv_program() is not None


def files() -> list[dict]:
    return json.loads((source_dir() / "setup_files.json").read_text(encoding="utf-8"))["files"]


def recipe() -> str:
    """Changes when an app update needs different libraries or models."""
    h = hashlib.sha256()
    for name in ("requirements-app.txt", "constraints-app.txt", "setup_files.json"):
        h.update((source_dir() / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def _stamp(root: Path) -> dict:
    try:
        data = json.loads((root / STAMP).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def installed(root: Path | None = None) -> bool:
    return bool(_stamp(root or FR.setup_dir()).get("recipe"))


def unfinished(root: Path | None = None) -> bool:
    """A set-up that was started here and has not finished (the app was closed, the network went)."""
    return ((root or FR.setup_dir()) / FR.SETTING_UP).exists()


def stop_for_now(root: Path | None = None) -> None:
    """The user stopped the set-up: it does not carry on by itself at the next start."""
    root = root or FR.setup_dir()
    try:
        (root / FR.SETTING_UP).write_text(STOPPED, encoding="utf-8")
    except OSError:
        pass


def wants_to_carry_on(root: Path | None = None) -> bool:
    try:
        return ((root or FR.setup_dir()) / FR.SETTING_UP).read_text(encoding="utf-8") != STOPPED
    except OSError:
        return False


def outdated(root: Path | None = None) -> bool:
    """The engine was set up by an earlier version of the app that used other libraries or models."""
    root = root or FR.setup_dir()
    return installed(root) and available() and _stamp(root)["recipe"] != recipe()


def nvidia() -> bool:
    """An NVIDIA card with a working driver (Windows and Linux)."""
    if sys.platform == "darwin":
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


def supported() -> str | None:
    """Why this computer cannot run the engine, or None."""
    if sys.platform == "darwin":
        import platform

        release = platform.mac_ver()[0]
        if release and int(release.split(".")[0]) < 14:
            return f"The AI features need macOS 14 (Sonoma) or later. This Mac has macOS {release}."
    return None


def _have(path: Path, entry: dict) -> bool:
    """The file is there. The big ones got their name only after their checksum matched, so their size is
    enough; small ones are read, so that an update which changes one is noticed."""
    try:
        if path.stat().st_size != entry["size"]:
            return False
        return entry["size"] > 5 * 10**7 or hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    except OSError:
        return False


def download_size(gpu: bool, root: Path | None = None) -> int:
    """Bytes still to download, about."""
    root = root or FR.setup_dir()
    models = sum(f["size"] for f in files() if not _have(root / f["path"], f))
    return models + (0 if FR.is_engine_folder(root) else (3 * 10**9 if gpu else 5 * 10**8))


def space_needed(gpu: bool, root: Path | None = None) -> int:
    root = root or FR.setup_dir()
    models = sum(f["size"] for f in files() if not _have(root / f["path"], f))
    return models + (LIBRARIES_GPU if gpu else LIBRARIES_CPU)


def _free(folder: Path) -> int:
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free


# ----------------------------------------------------------------------------------- the steps
def copy_code(root: Path) -> None:
    """The engine's code from this copy of the app, replacing an older one. Voices, models and anything the
    user has in the folder are not touched."""
    for name in ("core", "thirdparty"):
        new = root / f"{name}.new"
        shutil.rmtree(new, ignore_errors=True)
        shutil.copytree(source_dir() / name, new, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.rmtree(root / name, ignore_errors=True)
        new.replace(root / name)


def refresh_code() -> bool:
    """After an app update: give the engine this version's code. Quick, so it runs at every start."""
    root = FR.setup_dir()
    if not installed(root) or unfinished(root) or not available():
        return False
    stamp = _stamp(root)
    if stamp.get("app") == __version__:
        return False
    copy_code(root)
    stamp["app"] = __version__
    (root / STAMP).write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    return True


def _environment(root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("_PYI", "_MEI", "UV_", "PIP_", "CONDA")) and k not in
           ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "LD_LIBRARY_PATH")}
    env.update(UV_PYTHON_INSTALL_DIR=str(root / "python"), UV_CACHE_DIR=str(root / "download-cache"),
               UV_NO_CONFIG="1", UV_NO_PROGRESS="1", UV_HTTP_TIMEOUT="120", PYTHONIOENCODING="utf-8",
               PYTHONUNBUFFERED="1")
    return env


def _call(command: list[str], root: Path, cancel: threading.Event, tick: Callable[[], None] = lambda: None,
          fail: str = "") -> str:
    """Run a command to its end (killed when ``cancel`` is set). Returns its output."""
    log.info("running %s", " ".join(command))
    lines: list[str] = []
    try:
        proc = subprocess.Popen(command, cwd=str(root), env=_environment(root), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        raise SetupError(f"{fail or 'A program could not be started'}: {exc}") from exc
    assert proc.stdout is not None
    reader = threading.Thread(target=lambda: lines.extend(line.rstrip() for line in proc.stdout), daemon=True)
    reader.start()
    while proc.poll() is None:
        if cancel.wait(0.5):
            proc.kill()
            proc.wait()
            raise Cancelled()
        tick()
    reader.join(5)
    text = "\n".join(lines)
    if proc.returncode != 0:
        log.error("failed (%s): %s", proc.returncode, text[-4000:])
        raise SetupError(f"{fail or 'A step failed'}: " + (" ".join(lines[-3:])[-400:] or f"code {proc.returncode}"))
    return text


def engine_python(root: Path) -> Path:
    venv = root / ".venv"
    return venv / "Scripts" / "python.exe" if sys.platform == "win32" else venv / "bin" / "python"


def install_libraries(root: Path, gpu: bool, cancel: threading.Event, tick: Callable[[], None]) -> None:
    uv = str(uv_program())
    if not engine_python(root).exists():
        # ACAPELLA_AI_PYTHON: use this Python rather than fetching one (developers, tests)
        python = os.environ.get("ACAPELLA_AI_PYTHON") or PYTHON_VERSION
        managed = [] if os.environ.get("ACAPELLA_AI_PYTHON") else ["--managed-python"]
        _call([uv, "venv", "--clear", *managed, "--python", python, str(root / ".venv")], root, cancel, tick,
              "Python could not be downloaded")
    command = [uv, "pip", "install", "--python", str(engine_python(root)), "-r",
               str(source_dir() / "requirements-app.txt"), "-c", str(source_dir() / "constraints-app.txt")]
    if gpu:
        command += ["--index-url", CUDA_INDEX, "--extra-index-url", "https://pypi.org/simple",
                    "--index-strategy", "unsafe-best-match"]
    else:
        # Also swaps out a graphics-card PyTorch that turned out not to work here.
        if sys.platform != "darwin":
            command += ["--index-url", "https://download.pytorch.org/whl/cpu", "--extra-index-url",
                        "https://pypi.org/simple", "--index-strategy", "unsafe-best-match"]
            if _torch_is_cuda(root):
                command += ["--reinstall-package", "torch"]
    for attempt in range(RETRIES):
        try:
            _call(command, root, cancel, tick, "The AI libraries could not be installed")
            return
        except Cancelled:
            raise
        except SetupError:
            if attempt == RETRIES - 1:
                raise
            _pause(cancel, attempt)            # what was downloaded is in the cache: the next try is shorter


def _torch_is_cuda(root: Path) -> bool:
    return any("+cu" in p.name for p in (root / ".venv").rglob("torch-*.dist-info"))


def _pause(cancel: threading.Event, attempt: int) -> None:
    if cancel.wait(min(60, 3 * 2 ** attempt)):
        raise Cancelled()


def fetch(entry: dict, root: Path, cancel: threading.Event, on_bytes: Callable[[int], None],
          opener=None) -> None:
    """Download one file, carrying on from where an earlier try stopped, and check its SHA-256. Only a file
    that matches gets its real name."""
    target = root / entry["path"]
    if _have(target, entry):
        on_bytes(entry["size"])
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    problem = ""
    for attempt in range(RETRIES):
        have = part.stat().st_size if part.exists() else 0
        if have > entry["size"]:
            part.unlink()
            have = 0
        try:
            if have < entry["size"]:
                headers = {"User-Agent": f"AcapellaStudio/{__version__}"}
                if have:
                    headers["Range"] = f"bytes={have}-"
                request = urllib.request.Request(entry["url"], headers=headers)
                with (opener or urllib.request.urlopen)(request, timeout=60) as response:
                    if have and getattr(response, "status", 200) != 206:
                        have = 0                                     # the server starts over
                    with open(part, "ab" if have else "wb") as out:
                        while chunk := response.read(1 << 18):
                            out.write(chunk)
                            have += len(chunk)
                            on_bytes(have)
                            if cancel.is_set():
                                raise Cancelled()
            if have < entry["size"]:
                raise OSError("the connection closed early")
            digest = hashlib.sha256()
            with open(part, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    digest.update(chunk)
                    if cancel.is_set():
                        raise Cancelled()
            if digest.hexdigest() != entry["sha256"]:
                part.unlink()
                raise OSError("the file was damaged on the way")
            part.replace(target)
            return
        except urllib.error.HTTPError as exc:
            problem = f"the server answered {exc.code}"
            if exc.code == 416:
                part.unlink(missing_ok=True)
        except OSError as exc:
            problem = str(exc)
        log.warning("%s: %s (try %d)", entry["path"], problem, attempt + 1)
        if attempt < RETRIES - 1:
            _pause(cancel, attempt)
    raise SetupError(f"{Path(entry['path']).name} could not be downloaded ({problem}). Check the internet "
                     "connection and try again: it carries on from here.")


def _self_check(root: Path, cancel: threading.Event, tick: Callable[[], None]) -> str:
    out = _call([str(engine_python(root)), "-m", "core.check", "--models"], root, cancel, tick,
                "The AI engine was installed but does not run")
    for line in reversed(out.splitlines()):
        if line.startswith("{"):
            return str(json.loads(line).get("device", ""))
    raise SetupError("The AI engine was installed but gave no answer")


def run(on_progress: Progress = lambda f, m: None, cancel: threading.Event | None = None,
        root: Path | None = None) -> Path:
    """Do all of it (blocking: call from a worker thread). Returns the engine's folder, already in use."""
    cancel = cancel or threading.Event()
    root = root or FR.setup_dir()
    if not available():
        raise SetupError("This copy of Acapella Studio cannot set up the AI features. Download the newest version.")
    if (why := supported()):
        raise SetupError(why)
    on_progress(0.0, "Getting ready")
    gpu = nvidia()
    need, free = space_needed(gpu, root), _free(root)
    if free < need:
        raise SetupError(f"There is not enough room on the disk: about {need / 1e9:.0f} GB is needed and "
                         f"{free / 1e9:.0f} GB is free. Free some space and try again.")
    root.mkdir(parents=True, exist_ok=True)
    (root / FR.SETTING_UP).write_text(__version__, encoding="utf-8")
    copy_code(root)

    share = 0.45 if gpu else 0.2                      # of the bar, for the libraries
    start = time.time()

    def creeping(a: float, b: float, seconds: float, message: str) -> Callable[[], None]:
        """uv says little about how far it is, so the bar moves by the time it usually takes."""
        t0 = time.time()
        return lambda: on_progress(b - (b - a) * 0.5 ** ((time.time() - t0) / seconds), message)

    install_libraries(root, gpu, cancel, creeping(0.0, share, 240 if gpu else 90, "Installing the AI libraries"))

    todo = files()
    total, done = sum(f["size"] for f in todo), 0
    for entry in todo:
        base, seen = done, [0.0]

        def on_bytes(n: int, base=base, seen=seen) -> None:
            now = time.time()
            if now - seen[0] > 0.2:
                seen[0] = now
                on_progress(share + (0.97 - share) * (base + n) / total,
                            f"Downloading the AI models: {(base + n) / 1e9:.1f} of {total / 1e9:.1f} GB")

        fetch(entry, root, cancel, on_bytes)
        done += entry["size"]

    tick = creeping(0.97, 0.995, 20, "Checking that everything works")
    try:
        device = _self_check(root, cancel, tick)
    except Cancelled:
        raise
    except SetupError:
        if not gpu:
            raise
        log.warning("the engine does not run on this graphics card: using the processor instead")
        install_libraries(root, False, cancel, tick)
        device = _self_check(root, cancel, tick)
    shutil.rmtree(root / "download-cache", ignore_errors=True)
    (root / STAMP).write_text(json.dumps({"recipe": recipe(), "app": __version__, "device": device}, indent=1),
                              encoding="utf-8")
    (root / FR.SETTING_UP).unlink(missing_ok=True)
    FR.use_ai_dir(root)
    log.info("AI features ready on %s after %.0f s", device, time.time() - start)
    on_progress(1.0, "Ready")
    return root
