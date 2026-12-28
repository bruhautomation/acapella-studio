"""Build Acapella Studio for Windows: a one-folder app in dist/AcapellaStudio, then (if Inno Setup is installed) an installer
in dist/installer.

Run with the project's environment, from anywhere:

    .venv\\Scripts\\python packaging\\build_windows.py            # app + installer
    .venv\\Scripts\\python packaging\\build_windows.py --console  # app with a console window, for debugging
    .venv\\Scripts\\python packaging\\build_windows.py --no-installer

Needs: pip install -r packaging/requirements-build.txt, and the real-time engine built
(engine/build/strata_audio_server_artefacts/Release/strata_audio_server.exe, see engine/README.md).
The installer needs Inno Setup 6 (https://jrsoftware.org/isinfo.php); without it only the app is built.
Your songs (projects/, imports/) are never copied into the build.
The engine's debug symbols (.pdb) and a copy of its exe are kept in dist/symbols/<version>-<git hash>/,
outside the app and the installer, so that release's engine crash dumps can be read later.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "acapella_studio.spec"
ISS = ROOT / "packaging" / "acapella_studio.iss"
DIST = ROOT / "dist"
WORK = ROOT / "build" / "pyinstaller"
ENGINE_DIR = ROOT / "engine" / "build" / "strata_audio_server_artefacts" / "Release"


def version() -> str:
    text = (ROOT / "acapella" / "version.py").read_text(encoding="utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def find_iscc() -> Path | None:
    found = shutil.which("ISCC")
    if found:
        return Path(found)
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        if base:
            candidate = Path(base) / "Inno Setup 6" / "ISCC.exe"
            if candidate.exists():
                return candidate
    return None


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def build_app(console: bool) -> Path:
    env = dict(os.environ, ACAPELLA_CONSOLE="1" if console else "0")
    cmd = [sys.executable, "-m", "PyInstaller", str(SPEC), "--noconfirm", "--clean",
           "--distpath", str(DIST), "--workpath", str(WORK)]
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    app = DIST / "AcapellaStudio"
    for leftover in ("projects", "imports"):          # personal material never ships
        if (app / leftover).exists() or (app / "_internal" / leftover).exists():
            raise SystemExit(f"{leftover}/ ended up in the build: check the spec")
    sys.path.insert(0, str(ROOT / "packaging"))
    import extras

    extras.add(app / "_internal")                     # reading scanned music, and the AI set-up's helper
    # The ai/ engine's PyTorch and models (too big for a GitHub release) are not bundled: the app sets them up
    # with one button (acapella/core/ai_setup.py). Record where this source
    # tree's copy is, so the app installed on this machine finds it (core/from_recording.py ai_candidates);
    # on any other machine that path is simply not there and the app offers Locate the AI engine.
    # Not in GitHub's builds: installing one must not replace the location a local build recorded.
    if (ROOT / "ai" / "core").is_dir() and not os.environ.get("GITHUB_ACTIONS"):
        (app / "_internal" / "ai_location.txt").write_text(str(ROOT / "ai"), encoding="utf-8")
    print(f"App: {app} ({folder_size(app) / 2**20:.0f} MB)")
    return app


def git_short_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                             capture_output=True, text=True, check=True)
        return out.stdout.strip() or "nogit"
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def save_symbols() -> Path | None:
    """Keep the engine's .pdb (and the exe it matches) outside the app, to read crash dumps from this release."""
    pdb = ENGINE_DIR / "strata_audio_server.pdb"
    if not pdb.exists():
        print(f"No engine symbols at {pdb}, so none were saved.")
        return None
    dest = DIST / "symbols" / f"{version()}-{git_short_hash()}"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdb, dest / pdb.name)
    shutil.copy2(ENGINE_DIR / "strata_audio_server.exe", dest / "strata_audio_server.exe")
    print(f"Engine symbols: {dest}")
    return dest


def build_installer() -> Path | None:
    iscc = find_iscc()
    if iscc is None:
        print("Inno Setup 6 (ISCC.exe) is not installed, so no installer was made. "
              "Install it from https://jrsoftware.org/isinfo.php and run this again.")
        return None
    cmd = [str(iscc), f"/DAppVersion={version()}", str(ISS)]
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    out = DIST / "installer" / f"AcapellaStudio-{version()}-setup.exe"
    print(f"Installer: {out}")
    write_checksums(out.parent)
    return out


def write_checksums(folder: Path) -> Path:
    """SHA256SUMS.txt beside the installers, as sha256sum writes it. Attach it to the GitHub release with
    the installer: the in-app updater (acapella/core/updates.py) refuses an installer it cannot check."""
    import hashlib

    lines = []
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.suffix.lower() in (".exe", ".dmg", ".zip"):
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            lines.append(f"{h.hexdigest()}  {f.name}")
    out = folder / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Checksums: {out}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--console", action="store_true", help="show a console window (tracebacks)")
    parser.add_argument("--no-installer", action="store_true", help="build the app only")
    args = parser.parse_args()
    build_app(args.console)
    save_symbols()
    if not args.no_installer:
        build_installer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
