"""Build Acapella Studio for macOS: dist/Acapella Studio.app, then dist/installer/AcapellaStudio-<version>.dmg.

UNTESTED: written on Windows and not yet run on a Mac. It is what .github/workflows/release.yml runs on
GitHub's macOS machines; expect to fix things on the first run there (see packaging/README.md).

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r packaging/requirements-build.txt
    cmake -S engine/server -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build engine/build --target strata_audio_server
    .venv/bin/python packaging/build_macos.py

The app is not signed or notarised: the first time, right-click it and choose Open (or allow it in System
Settings > Privacy & Security). Signing needs an Apple Developer ID.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
from build_windows import DIST, SPEC, WORK, version, write_checksums  # noqa: E402


def main() -> int:
    if sys.platform != "darwin":
        raise SystemExit("Run this on a Mac (packaging/build_windows.py builds the Windows app).")
    subprocess.run([sys.executable, "-m", "PyInstaller", str(SPEC), "--noconfirm", "--clean",
                    "--distpath", str(DIST), "--workpath", str(WORK)], check=True, cwd=str(ROOT))
    app = DIST / "Acapella Studio.app"
    if not app.is_dir():
        raise SystemExit(f"PyInstaller did not make {app}")
    out_dir = DIST / "installer"
    out_dir.mkdir(parents=True, exist_ok=True)
    dmg = out_dir / f"AcapellaStudio-{version()}.dmg"
    dmg.unlink(missing_ok=True)
    subprocess.run(["hdiutil", "create", "-volname", "Acapella Studio", "-srcfolder", str(app),
                    "-ov", "-format", "UDZO", str(dmg)], check=True)
    print(f"Disk image: {dmg}")
    write_checksums(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
