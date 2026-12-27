"""Print the GitHub release notes for the version in acapella/version.py: its section of CHANGELOG.md, then
the downloads. .github/workflows/release.yml publishes them, and the in-app updater shows them.

Exits with an error when CHANGELOG.md has no section for the version, so a release never goes out without notes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.updates import changes_for      # noqa: E402
from acapella.version import __version__           # noqa: E402

DOWNLOADS = """**Download:**
- **Windows 10 and 11:** `AcapellaStudio-{v}-setup.exe`. It is not code-signed yet, so Windows SmartScreen may warn: choose More info > Run anyway.
- **Mac with Apple silicon (M1 or later):** `AcapellaStudio-{v}.dmg`. Open it and drag Acapella Studio onto Applications. It is not signed by Apple, so the first time, choose Done, then System Settings > Privacy & Security > Open Anyway.

If you already have Acapella Studio, it updates itself. The AI features are set up from inside the app, with one button."""


def unwrap(text: str) -> str:
    """Join wrapped lines: GitHub shows every line break in release notes."""
    out: list[str] = []
    for line in text.splitlines():
        starts_block = not line.strip() or line.startswith(("- ", "#"))
        if starts_block or not out or not out[-1]:
            out.append(line.rstrip())
        else:
            out[-1] += " " + line.strip()
    return "\n".join(out)


def notes(version: str = __version__, changelog: str | None = None) -> str:
    section = changes_for(version, changelog).partition("\n")[2].strip()       # without its "## " heading
    if not section:
        raise SystemExit(f"CHANGELOG.md has no section for {version}")
    return unwrap(section) + "\n\n" + DOWNLOADS.format(v=version) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(notes(), end="")
