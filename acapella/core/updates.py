"""Updates: is there a newer Acapella Studio on GitHub Releases, what changed, and getting it.

The source of truth is the GitHub repository's releases (``REPO``; ``ACAPELLA_UPDATE_REPO`` overrides it,
for a fork or a test). A release is tagged ``v<version>`` (``v0.2.0``), its notes are the changelog shown in
the app, and its assets are the installers plus ``SHA256SUMS.txt`` (``<sha256>  <file name>`` per line,
as ``sha256sum`` writes it; packaging/build_windows.py writes it beside the installer).

What happens with a newer release:
  * An installed copy downloads it (:func:`prepare`), checks it against SHA256SUMS.txt (refused when it does
    not match, or when there is no checksum) and installs it once the app has closed normally -- the usual
    "save changes?" question first, so no work is lost (:func:`install`). By default that happens by itself:
    the download in the background, the installing when the app is next closed (ui/updates_ui.py).
      - Windows: the installer runs silently, keeping the install folder (packaging/acapella_studio.iss).
      - Mac: the new app is copied out of the disk image beside the old one while the app still runs, and a
        small script swaps the two when it has closed. What the app downloads itself is not quarantined, so
        macOS does not ask for "Open Anyway" again.
  * Anywhere else (Linux, running from source, a Mac app outside a folder it can write to): the app says what
    is new and opens the download; from source, ``git pull`` does it.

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


def mac_bundle() -> Path | None:
    """The .app this copy runs from (None when it is not a Mac app)."""
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return None
    return next((p for p in Path(sys.executable).resolve().parents if p.suffix == ".app"), None)


def mac_needs_moving(bundle: Path | None = None) -> bool:
    """The app was opened from the disk image, or macOS runs it from a read-only copy because it was never
    moved out of Downloads: it is not installed, and cannot be updated, where it is."""
    bundle = bundle or mac_bundle()
    return bundle is not None and ("/AppTranslocation/" in str(bundle) or str(bundle).startswith("/Volumes/"))


def can_install_itself() -> bool:
    """Whether this copy can update itself: an installed Windows build, or a Mac app in a folder this user can
    write to (a source checkout updates with git)."""
    if not getattr(sys, "frozen", False):
        return False
    if sys.platform == "win32":
        return True
    bundle = mac_bundle()
    return bundle is not None and not mac_needs_moving(bundle) and os.access(bundle.parent, os.W_OK) \
        and os.access(bundle, os.W_OK)


def can_install_quietly() -> bool:
    """Whether it can do so without Windows asking for an administrator (a copy installed for all users)."""
    if not can_install_itself():
        return False
    return sys.platform != "win32" or _writable(Path(sys.executable).resolve().parent)


def _writable(folder: Path) -> bool:
    # os.access says yes to Program Files on Windows, so try
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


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
    if path.exists() and _sha256(path) == want:
        return path                       # downloaded earlier, but the app was not closed since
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def updates_dir() -> Path:
    from .prefs import settings_dir

    return settings_dir() / "updates"


def tidy_downloads(keep: str = "") -> None:
    """Delete installers of updates that are done with (all but the file named ``keep``)."""
    try:
        for f in updates_dir().iterdir():
            if f.is_file() and f.name != keep:
                f.unlink()
    except OSError:
        pass


@dataclass
class Prepared:
    """An update that is downloaded and checked, and only waits for the app to close."""
    version: str
    installer: Path                       # the Windows installer, or the Mac disk image
    app: Path | None = None               # Mac: the new app, beside the one it will replace


def prepare(release: Release, on_progress: Callable[[int, int], None] | None = None,
            cancel: threading.Event | None = None) -> Prepared:
    """Download and check the update; on a Mac, also unpack it (blocking: call from a worker thread)."""
    asset = release.installer()
    if asset is None:
        raise UpdateError("This release has nothing to install on this computer.")
    tidy_downloads(keep=asset.name)
    path = download(release, asset, updates_dir(), on_progress, cancel)
    bundle = mac_bundle()
    return Prepared(release.version, path, stage_mac_app(path, bundle, release.version) if bundle else None)


def install(prepared: Prepared, reopen: bool = True) -> None:
    """Install a prepared update. Call it when the app is closing: a separate process does the work once this
    one has ended, and opens the new version when ``reopen``."""
    import subprocess

    bundle = mac_bundle()
    if bundle is not None and prepared.app is not None:
        subprocess.Popen(mac_swap_command(prepared.app, bundle, reopen), close_fds=True,  # noqa: S603
                         start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        return
    launch_installer(prepared.installer, reopen)


def installer_command(installer: Path, reopen: bool = True) -> list[str]:
    """How the downloaded Windows installer is run: no questions, keeping the install folder. With ``reopen`` a
    progress window shows and the new version starts when it is done (/UPDATE=1, see acapella_studio.iss);
    without, the user has closed the app and sees nothing."""
    quiet = ["/SILENT"] if reopen else ["/VERYSILENT"]
    return [str(installer), *quiet, "/SUPPRESSMSGBOXES", "/NORESTART", f"/UPDATE={int(reopen)}"]


def launch_installer(installer: Path, reopen: bool = True) -> None:
    """Start the installer, detached, so it carries on after this app has closed."""
    import subprocess

    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP   # type: ignore[attr-defined]
    subprocess.Popen(installer_command(installer, reopen), close_fds=True, creationflags=flags)  # noqa: S603


# -- the Mac ---------------------------------------------------------------------------------------
BUNDLE_ID = "io.github.bruhautomation.acapellastudio"


def _tool(*command: str) -> bytes:
    import subprocess

    done = subprocess.run(command, capture_output=True, timeout=600)  # noqa: S603
    if done.returncode != 0:
        raise UpdateError(f"{Path(command[0]).name} failed: {done.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return done.stdout


def stage_mac_app(dmg: Path, bundle: Path, version: str) -> Path:
    """Copy the app out of ``dmg`` to a hidden folder beside ``bundle`` (the same disk, so the swap is two
    renames), and check that it is this app, that version, and intact."""
    import plistlib
    import shutil

    staged = bundle.parent / f".{bundle.stem} {version}.app"
    mount = Path(tempfile.mkdtemp(prefix="acapella-dmg-"))
    _tool("/usr/bin/hdiutil", "attach", str(dmg), "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", str(mount))
    try:
        new = next(iter(sorted(mount.glob("*.app"))), None)
        if new is None:
            raise UpdateError("The downloaded disk image holds no app.")
        shutil.rmtree(staged, ignore_errors=True)
        _tool("/usr/bin/ditto", str(new), str(staged))
    finally:
        try:
            _tool("/usr/bin/hdiutil", "detach", str(mount), "-force")
            mount.rmdir()
        except (UpdateError, OSError):
            pass
    try:
        info = plistlib.loads((staged / "Contents" / "Info.plist").read_bytes())
        if info.get("CFBundleIdentifier") != BUNDLE_ID or info.get("CFBundleShortVersionString") != version:
            raise UpdateError("The downloaded app is not the expected version.")
        _tool("/usr/bin/codesign", "--verify", "--deep", str(staged))
    except (UpdateError, OSError, ValueError):
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return staged


#: $1 this process, $2 the new app, $3 the installed app, $4 "1" to open it. The old app is put back if the new
#: one cannot take its place.
MAC_SWAP = """
i=0
while kill -0 "$1" 2>/dev/null; do i=$((i+1)); [ $i -gt 600 ] && exit 1; sleep 0.2; done
old="$3.old"
rm -rf "$old"
mv "$3" "$old" || exit 1
if mv "$2" "$3"; then rm -rf "$old"; else mv "$old" "$3"; fi
[ "$4" = 1 ] && /usr/bin/open "$3"
exit 0
"""


def mac_swap_command(staged: Path, bundle: Path, reopen: bool, pid: int | None = None) -> list[str]:
    return ["/bin/sh", "-c", MAC_SWAP, "acapella-update", str(pid or os.getpid()), str(staged), str(bundle),
            str(int(reopen))]


def move_to_applications(bundle: Path | None = None) -> Path:
    """Copy this app into Applications (the user's own when they may not write to the shared one) and return
    where it went. --noqtn: the user has already told macOS to open this app, so the copy does not ask again."""
    import shutil

    bundle = bundle or mac_bundle()
    if bundle is None:
        raise UpdateError("This is not a Mac app.")
    folder = Path("/Applications")
    if not os.access(folder, os.W_OK):
        folder = Path.home() / "Applications"
        folder.mkdir(exist_ok=True)
    target, new = folder / "Acapella Studio.app", folder / ".Acapella Studio.new.app"
    shutil.rmtree(new, ignore_errors=True)
    _tool("/usr/bin/ditto", "--noqtn", str(bundle), str(new))
    if target.exists():
        shutil.rmtree(target)
    new.replace(target)
    return target


def open_mac_app(app: Path) -> None:
    """Open ``app`` once this copy has closed."""
    import subprocess

    script = 'while kill -0 "$1" 2>/dev/null; do sleep 0.2; done; /usr/bin/open "$2"'
    subprocess.Popen(["/bin/sh", "-c", script, "acapella-open", str(os.getpid()), str(app)],  # noqa: S603
                     start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)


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
