"""Build Acapella Studio for macOS: dist/Acapella Studio.app, then dist/installer/AcapellaStudio-<version>.dmg.

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r packaging/requirements-build.txt
    cmake -S engine/server -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build engine/build --target strata_audio_server
    .venv/bin/python packaging/build_macos.py

The disk image opens as a window with the app, an arrow and the Applications folder.

Signing: the app has no paid Apple Developer ID, so macOS asks once before opening it (packaging/README.md). It is
signed "ad hoc", with a fixed identity: macOS remembers the microphone permission by that identity. Without it
the identity would be the build itself, and every update would ask for the microphone again.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
import extras  # noqa: E402
from build_windows import DIST, SPEC, WORK, version, write_checksums  # noqa: E402

BUNDLE_ID = "io.github.bruhautomation.acapellastudio"


def add_extras(app: Path) -> None:
    resources, frameworks = app / "Contents" / "Resources", app / "Contents" / "Frameworks"
    extras.add(resources)
    for name in ("audiveris", "uv"):          # the app looks in Frameworks, where PyInstaller puts everything
        link = frameworks / name
        link.unlink(missing_ok=True)
        os.symlink(f"../Resources/{name}", link)


def sign(app: Path) -> None:
    subprocess.run(["codesign", "--force", "--sign", "-", "--identifier", BUNDLE_ID,
                    "--requirements", f'=designated => identifier "{BUNDLE_ID}"', str(app)], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--verbose=2", str(app)], check=True)
    subprocess.run(["codesign", "--display", "--requirements", "-", str(app)], check=True)


def make_dmg(app: Path, dmg: Path) -> None:
    import dmgbuild

    dmg.unlink(missing_ok=True)
    dmgbuild.build_dmg(str(dmg), "Acapella Studio", settings={
        "files": [str(app)],
        "symlinks": {"Applications": "/Applications"},
        "icon_locations": {app.name: (170, 190), "Applications": (490, 190)},
        "background": str(ROOT / "packaging" / "dmg_background.png"),      # and dmg_background@2x.png
        "window_rect": ((200, 160), (660, 500)),
        "default_view": "icon-view",
        "icon_size": 112,
        "text_size": 13,
        "format": "UDZO",
    })


def main() -> int:
    if sys.platform != "darwin":
        raise SystemExit("Run this on a Mac (packaging/build_windows.py builds the Windows app).")
    subprocess.run([sys.executable, "-m", "PyInstaller", str(SPEC), "--noconfirm", "--clean",
                    "--distpath", str(DIST), "--workpath", str(WORK)], check=True, cwd=str(ROOT))
    app = DIST / "Acapella Studio.app"
    if not app.is_dir():
        raise SystemExit(f"PyInstaller did not make {app}")
    add_extras(app)
    sign(app)
    out_dir = DIST / "installer"
    out_dir.mkdir(parents=True, exist_ok=True)
    dmg = out_dir / f"AcapellaStudio-{version()}.dmg"
    make_dmg(app, dmg)
    print(f"Disk image: {dmg} ({dmg.stat().st_size / 2**20:.0f} MB)")
    write_checksums(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
