"""Programs that ship inside the app, so nobody has to install or link them later:

  * Audiveris (with its own Java) and Tesseract's English data: reading scans and photos of sheet music.
  * uv: fetches Python and its packages for "Set up AI features" (acapella/core/ai_setup.py).

They are added to the finished app (``add``), not through PyInstaller, which would take apart the programs it
finds and change them. Downloads are kept in build/extras. Used by build_windows.py and build_macos.py.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build" / "extras"
AUDIVERIS = "https://github.com/Audiveris/audiveris/releases/download/5.11.0/"
#: Per platform: the release file and its SHA-256.
AUDIVERIS_FILES = {
    "win32": ("Audiveris-5.11.0-windows-x86_64.msi",
              "ac221b0d39a90e32b7f43dbf9f5d5a45ff8b5424076af21b65278955688dac71"),
    "darwin": ("Audiveris-5.11.0-macosx-arm64.dmg",
               "17491af8b6d40153b031dd1f0815e37213f0999ef23f10586af46706e59b2eb6"),
}
TESSDATA = ("https://raw.githubusercontent.com/tesseract-ocr/tessdata/4.1.0/eng.traineddata",
            "daa0c97d651c19fba3b25e81317cd697e9908c8208090c94c3905381c23fc047")


def fetch(url: str, sha256: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        print("Downloading", url, flush=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out)
        part.replace(path)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha256:
        raise SystemExit(f"{path.name} has SHA-256 {got}, not the expected {sha256 or '(none recorded)'}")
    return path


def _audiveris(dest: Path) -> None:
    name, sha = AUDIVERIS_FILES[sys.platform]
    package = fetch(AUDIVERIS + name, sha)
    if sys.platform == "win32":
        out = CACHE / "audiveris-msi"
        shutil.rmtree(out, ignore_errors=True)
        # /a unpacks the installer without installing it
        subprocess.run(f'msiexec /a "{package}" /qn TARGETDIR="{out}"', check=True, shell=True)
        exe = next(out.rglob("Audiveris.exe"))
        shutil.copytree(exe.parent, dest / "Audiveris")
        return
    mount = CACHE / "audiveris-dmg"
    mount.mkdir(exist_ok=True)
    # "Y": some disk images show a licence to agree to first (Audiveris is AGPL-3.0)
    subprocess.run(["hdiutil", "attach", str(package), "-nobrowse", "-readonly", "-mountpoint", str(mount)],
                   check=True, input=b"Y\n", stdout=subprocess.DEVNULL)
    try:
        subprocess.run(["ditto", str(next(mount.glob("*.app"))), str(dest / "Audiveris.app")], check=True)
    finally:
        subprocess.run(["hdiutil", "detach", str(mount), "-force"], check=False)


def add(folder: Path) -> None:
    """Put the programs into ``folder``: _internal on Windows, Contents/Resources on a Mac."""
    dest = folder / "audiveris"
    shutil.rmtree(dest, ignore_errors=True)
    (dest / "tessdata").mkdir(parents=True)
    _audiveris(dest)
    shutil.copy2(fetch(*TESSDATA), dest / "tessdata" / "eng.traineddata")

    from uv import find_uv_bin

    uv = Path(find_uv_bin())
    shutil.rmtree(folder / "uv", ignore_errors=True)
    (folder / "uv").mkdir()
    shutil.copy2(uv, folder / "uv" / uv.name)
    os.chmod(folder / "uv" / uv.name, 0o755)
    print(f"Added Audiveris, Tesseract data and uv to {folder}")
