"""Updates: is there a newer Acapella Studio on GitHub Releases, what changed, and getting it.

The source of truth is the GitHub repository's releases (``REPO``; ``ACAPELLA_UPDATE_REPO`` overrides it,
for a fork or a test). A release is tagged ``v<version>`` (``v0.2.0``), its notes are the changelog shown in
the app, and its assets are the installers plus ``SHA256SUMS.txt`` (``<sha256>  <file name>`` per line,
as ``sha256sum`` writes it; packaging/build_windows.py writes it beside the installer).

What happens with a newer release:
  * Windows, installed copy: the installer is downloaded, checked against SHA256SUMS.txt (refused when it
    does not match, or when there is no checksum), and run with ``/SILENT /UPDATE=1`` once the app has
    closed normally -- the usual "save changes?" question first, so no work is lost. The installer
    keeps the install folder and starts the new version (packaging/acapella_studio.iss).
  * Anywhere else (a Mac, Linux, running from source): the app says what is new and opens the release
    page; from source, ``git pull`` does it.

Nothing is sent but an anonymous request for the latest release; prefs.check_updates turns the automatic
check off (Help > Check for updates still works).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..version import __version__

#: The GitHub repository releases come from: "owner/name".
REPO = "bruhautomation/acapella-studio"
USER_AGENT = f"AcapellaStudio/{__version__} (update check)"
TIMEOUT = 15
CHECKSUMS = "SHA256SUMS.txt"
#: How often the automatic check runs at most (seconds).
CHECK_EVERY = 20 * 3600


class UpdateError(Exception):
    pass


def repo() -> str:
    return os.environ.get("ACAPELLA_UPDATE_REPO", "").strip() or REPO


def version_tuple(text: str) -> tuple[int, ...]:
    """"v0.10.2" -> (0, 10, 2); a pre-release suffix ("-beta.1") sorts before the release itself."""
    text = (text or "").strip().lstrip("vV")
    main, _, pre = text.partition("-")
    nums = [int(x) for x in re.findall(r"\d+", main)][:4]
    nums += [0] * (3 - len(nums))
    return tuple(nums) + ((0,) if pre else (1,))


def is_newer(tag: str, current: str = __version__) -> bool:
    return version_tuple(tag) > version_tuple(current)


@dataclass
class Asset:
    name: str
    url: str
    size: int = 0


@dataclass
class Release:
    tag: str
    name: str
    notes: str                      # the changelog for this release (Markdown)
    page: str                       # the release's web page
    assets: list[Asset] = field(default_factory=list)
    prerelease: bool = False

    @property
    def version(self) -> str:
        return self.tag.lstrip("vV")

    def asset(self, predicate: Callable[[str], bool]) -> Asset | None:
        return next((a for a in self.assets if predicate(a.name)), None)

    def installer(self, platform: str = sys.platform) -> Asset | None:
        """The asset that installs this release on ``platform``."""
        if platform == "win32":
            return self.asset(lambda n: n.lower().endswith("-setup.exe"))
        if platform == "darwin":
            return self.asset(lambda n: n.lower().endswith(".dmg"))
        return None


def _get(url: str, timeout: float = TIMEOUT) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:      # noqa: S310 - https only
        return response.read()


def parse_release(data: dict) -> Release:
    assets = [Asset(a.get("name", ""), a.get("browser_download_url", ""), int(a.get("size", 0) or 0))
              for a in data.get("assets", []) if a.get("browser_download_url", "").startswith("https://")]
    return Release(tag=str(data.get("tag_name", "")), name=str(data.get("name") or data.get("tag_name", "")),
                   notes=str(data.get("body") or ""), page=str(data.get("html_url", "")), assets=assets,
                   prerelease=bool(data.get("prerelease")))


def latest_release(fetch: Callable[[str], bytes] = _get) -> Release | None:
    """The newest published (non-draft, non-pre-release) release, or None when the repository has none
    yet. Raises UpdateError when GitHub cannot be reached."""
    url = f"https://api.github.com/repos/{repo()}/releases/latest"
    try:
        data = json.loads(fetch(url).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None                   # no release yet (or no such repository)
        raise UpdateError(f"GitHub answered {exc.code}") from exc
    except (OSError, ValueError) as exc:
        raise UpdateError(f"Could not reach GitHub ({exc})") from exc
    if not isinstance(data, dict) or not data.get("tag_name"):
        return None
    return parse_release(data)


def check(fetch: Callable[[str], bytes] = _get) -> Release | None:
    """The latest release when it is newer than this copy, else None."""
    release = latest_release(fetch)
    return release if release is not None and is_newer(release.tag) else None


def can_install_itself() -> bool:
    """Whether this copy can update itself: an installed Windows build (a source checkout updates with git,
    and the Mac build has not been tested installing over itself)."""
    return sys.platform == "win32" and bool(getattr(sys, "frozen", False))


def expected_sha256(release: Release, asset: Asset, fetch: Callable[[str], bytes] = _get) -> str:
    sums = release.asset(lambda n: n == CHECKSUMS)
    if sums is None:
        raise UpdateError("This release has no checksum file, so its installer cannot be checked.")
    for line in fetch(sums.url).decode("utf-8", "replace").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == asset.name and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            return parts[0].lower()
    raise UpdateError(f"{asset.name} is not in the release's checksum file.")


def download(release: Release, asset: Asset, dest_dir: Path | None = None,
             on_progress: Callable[[int, int], None] | None = None,
             cancel: threading.Event | None = None, fetch: Callable[[str], bytes] = _get) -> Path:
    """Download ``asset`` and check it against the release's SHA256SUMS.txt. Returns the file. A file that
    does not match is deleted and UpdateError raised: it is never run."""
    want = expected_sha256(release, asset, fetch)
    dest_dir = Path(dest_dir or tempfile.mkdtemp(prefix="acapella-update-"))
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / Path(asset.name).name
    digest = hashlib.sha256()
    request = urllib.request.Request(asset.url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(path, "wb") as out:  # noqa: S310
            total = int(response.headers.get("Content-Length") or asset.size or 0)
            done = 0
            while True:
                if cancel is not None and cancel.is_set():
                    raise UpdateError("Cancelled")
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if on_progress is not None:
                    on_progress(done, total)
    except UpdateError:
        path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        path.unlink(missing_ok=True)
        raise UpdateError(f"The download failed ({exc})") from exc
    if digest.hexdigest() != want:
        path.unlink(missing_ok=True)
        raise UpdateError("The downloaded installer does not match its checksum, so it was deleted.")
    return path


def installer_command(installer: Path) -> list[str]:
    """How the downloaded Windows installer is run: with a progress window but no questions, keeping the
    install folder, and starting the new version when it is done (/UPDATE=1, see acapella_studio.iss)."""
    return [str(installer), "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/UPDATE=1"]


def launch_installer(installer: Path) -> None:
    """Start the installer, detached, so it carries on after this app has closed."""
    import subprocess

    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP   # type: ignore[attr-defined]
    subprocess.Popen(installer_command(installer), close_fds=True, creationflags=flags)  # noqa: S603


# -- the changelog shipped with the app -----------------------------------------------------------
def changelog_file() -> Path:
    return Path(__file__).resolve().parents[2] / "CHANGELOG.md"


def changelog_text() -> str:
    try:
        return changelog_file().read_text(encoding="utf-8")
    except OSError:
        return ""


def changes_for(version: str, text: str | None = None) -> str:
    """The section of CHANGELOG.md for ``version`` ("## 0.2.0 ..." up to the next "## "), or ""."""
    text = changelog_text() if text is None else text
    out, keep = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            if keep:
                break
            keep = version_tuple(line[3:].split()[0] if line[3:].split() else "") == version_tuple(version) \
                and bool(re.search(r"\d", line))
        if keep:
            out.append(line)
    return "\n".join(out).strip()
