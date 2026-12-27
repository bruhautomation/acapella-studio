"""Preferences that belong to this machine rather than to a song.

Which interface you use, at what rate and buffer, and how late it records are
facts about the studio, not about the piece of music -- so they live here and
follow you from project to project instead of being rediscovered every time a
song is opened.

Stored as JSON under the user's app-data folder. A missing or damaged file is
never fatal: the defaults simply apply.
"""
from __future__ import annotations

import json
import logging
import os
import typing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_NAME = "Acapella Studio"
#: Names this app had before, newest first. Their settings are copied over once, on first run, and
#: Documents/Strata (where songs went while the app was called Strata) is renamed.
PREVIOUS_APP_NAMES = ("Strata", "AcapellaStudio")
#: The folder in Documents that held Songs and Imports while the app was called Strata.
PREVIOUS_DOCUMENTS_NAME = "Strata"
#: A keyboard scheme named after the app ("Strata") is the app's own scheme under its new name.
PREVIOUS_SCHEME_NAMES = ("Strata",)
FILE_NAME = "preferences.json"
MAX_RECENT = 12


def _settings_base() -> Path:
    base = os.environ.get("ACAPELLA_CONFIG_DIR") or os.environ.get("APPDATA")
    if not base:
        import sys

        # macOS keeps app settings in ~/Library/Application Support; Linux in ~/.config
        base = str(Path.home() / ("Library/Application Support" if sys.platform == "darwin" else ".config"))
    return Path(base)


def settings_dir() -> Path:
    """The app's settings folder. The first time, everything an earlier name of the app kept --
    preferences, Claude conversations, extensions, the demo song -- is copied in from the newest one
    there is (copied, not moved: an older copy of the app still finds its own)."""
    here = _settings_base() / APP_NAME
    if not here.exists():
        for name in PREVIOUS_APP_NAMES:
            legacy = _settings_base() / name
            if legacy.is_dir():
                import shutil

                try:
                    shutil.copytree(legacy, here)
                except OSError:
                    pass
                _rename_in_settings(here, {}, scheme=True)
                break
    return here


def _rename_in_settings(folder: Path, moves: dict[str, str], scheme: bool = False) -> None:
    """Rewrite the stored preferences after a rename: paths under an old folder (``moves``: old -> new)
    point into the new one, and with ``scheme`` the keyboard scheme named after the old app becomes
    the app's own. Best effort: a file that cannot be read or written is left as it is."""
    path = folder / FILE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return

    def fix(value):
        if isinstance(value, str):
            for old, new in moves.items():
                if value == old or value.startswith(old + os.sep) or value.startswith(old + "/"):
                    return new + value[len(old):]
            return value
        if isinstance(value, list):
            return [fix(v) for v in value]
        if isinstance(value, dict):
            return {k: fix(v) for k, v in value.items()}
        return value

    fixed = fix(data)
    if scheme and fixed.get("shortcut_scheme") in PREVIOUS_SCHEME_NAMES:
        fixed["shortcut_scheme"] = APP_NAME
    if fixed != data:
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(fixed, indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass


def _documents_base() -> Path:
    documents = Path.home() / "Documents"
    return documents if documents.is_dir() else Path.home()


def migrate_documents() -> Path | None:
    """Rename ``Documents/Strata`` (songs and imports kept while the app was called Strata) to
    ``Documents/Acapella Studio``, once, and point the recent-songs list and other stored paths at the
    new folder. Nothing happens when the new folder already exists, the old one does not, or
    ``ACAPELLA_SONGS_DIR`` is set. If the rename fails (a file in it is open elsewhere), the old
    folder stays in use (see :func:`documents_dir`) and the next start tries again. Returns the new
    folder when it moved something."""
    if os.environ.get("ACAPELLA_SONGS_DIR"):
        return None
    new = _documents_base() / APP_NAME
    old = _documents_base() / PREVIOUS_DOCUMENTS_NAME
    if new.exists() or not old.is_dir():
        return None
    try:
        old.rename(new)
    except OSError as exc:
        logging.getLogger("strata").warning(
            "Could not rename %s to %s (%s); still using the old folder, will try again next start", old, new, exc)
        return None
    logging.getLogger("strata").info("Moved %s to %s", old, new)
    _rename_in_settings(settings_dir(), {str(old): str(new)})
    return new


def settings_path() -> Path:
    return settings_dir() / FILE_NAME


def documents_dir() -> Path:
    """The app's own folder in Documents (``Documents/Acapella Studio``), which holds ``Songs`` and ``Imports``:
    never the app's own folder, which an installed copy cannot write to (Program Files, or a signed Mac
    app bundle), and never the root of Documents. ``ACAPELLA_SONGS_DIR`` overrides it (tests, portable
    setups)."""
    override = os.environ.get("ACAPELLA_SONGS_DIR")
    if override:
        return Path(override)
    here = _documents_base() / APP_NAME
    if not here.exists():
        old = _documents_base() / PREVIOUS_DOCUMENTS_NAME
        if old.is_dir():
            return old                     # not renamed yet (see migrate_documents): keep using it
    return here


def songs_dir(create: bool = False) -> Path:
    """Where Save As and the importers suggest new songs: ``Documents/Acapella Studio/Songs``. ``create`` makes it
    (a file dialog opened on a folder that does not exist starts somewhere else)."""
    path = documents_dir() / "Songs"
    if create:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass                           # the dialog still opens; the user picks a folder
    return path


def imports_dir() -> Path:
    """Where File > Import from sheet music writes its working folders (one per source file)."""
    return documents_dir() / "Imports"


def _coerce(kind, value):
    """``value`` as the type the field is declared with, or raise.

    A stored value of the wrong type is as damaging as a damaged file and used
    to be accepted unchecked -- a sample_rate of "48000" reached the device
    code as a string, and recent_projects could come back as one long str that
    every caller then iterated character by character. Raising here means the
    caller falls back to that one field's default instead of the whole file's.
    """
    if kind is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        raise TypeError(f"{value!r} is not a bool")
    if kind is int:
        if isinstance(value, bool):
            raise TypeError("a bool is not a number here")
        return int(value)                  # "48000" and 48000.0 both land
    if kind is float:
        if isinstance(value, bool):
            raise TypeError("a bool is not a number here")
        return float(value)
    if kind is str:
        if not isinstance(value, str):
            raise TypeError(f"{value!r} is not a string")
        return value
    if typing.get_origin(kind) is list:
        if not isinstance(value, list):
            raise TypeError(f"{value!r} is not a list")
        args = typing.get_args(kind)
        return [_coerce(args[0], v) for v in value] if args else list(value)
    if kind is dict or typing.get_origin(kind) is dict:
        if not isinstance(value, dict):
            raise TypeError(f"{value!r} is not a mapping")
        return dict(value)
    return value


@dataclass
class Preferences:
    # -- audio device -----------------------------------------------------
    input_device: str = ""
    output_device: str = ""
    sample_rate: int = 48000
    block_size: int = 256
    exclusive_mode: bool = True
    latency_mode: str = "auto"
    #: "auto" (the real-time engine when it is built), "realtime" or "classic".
    audio_engine: str = "auto"
    #: Plug-in folders the user added, and single .vst3 files linked by hand.
    vst_folders: list[str] = field(default_factory=list)
    vst_files: list[str] = field(default_factory=list)
    #: Plug-in paths known to be instruments (learned on the first load).
    vst_instruments: list[str] = field(default_factory=list)
    #: MIDI learn: "channel:cc" -> target ("track:<id>:gain", "track:<id>:pan",
    #: "bus:<id>:gain", "master:gain"). Controllers belong to the machine, not the song.
    midi_map: dict[str, str] = field(default_factory=dict)
    #: The MIDI keyboard instrument tracks play from by default ("" = any connected one).
    midi_input: str = ""
    #: The tutorial has been shown (Help > Tutorial shows it again).
    tour_seen: bool = False
    #: The hands-on lessons finished (ui/lessons.py keys), ticked on the Learn page.
    lessons_done: list[str] = field(default_factory=list)
    #: First-use hints already used or closed (ui/hints.py); Help > Reset hints empties it.
    hints_seen: list[str] = field(default_factory=list)
    #: Notes editor: show the other parts' notes faintly behind the selected one (off unless chosen).
    notes_show_others: bool = False
    #: Notes editor: clicking or dragging a note plays it, unless this is on (the ⋯ menu).
    notes_mute_preview: bool = False
    #: The "Start your song" card on a new, empty song. Off: a new song opens with one empty singing track.
    start_card: bool = True
    #: Where each plug-in window was last (instance id -> [x, y, w, h]), to reopen it there.
    plugin_windows: dict = field(default_factory=dict)
    #: How each MIDI device is read (device name -> acapella.midi.mpe.DeviceMapping dict):
    #: MPE or single channel, bend range, velocity curve, what each message controls.
    midi_mappings: dict = field(default_factory=dict)
    #: Keyboard: a scheme ("Acapella Studio", "FL Studio", "Ableton Live") plus the user's
    #: own changes on top of it, command -> keys ("" = no key).
    shortcut_scheme: str = "Acapella Studio"
    shortcuts: dict[str, str] = field(default_factory=dict)
    #: Folder of the user's own song templates (empty: the default under the config dir).
    templates_dir: str = ""
    input_latency_samples: int = 0
    output_latency_samples: int = 0
    #: The rate the two latencies above were measured at (0 = unknown), so a
    #: song at another rate rescales them instead of using them as they are.
    latency_samples_rate: int = 0
    #: The input used everywhere unless a part is broken out, 0-based.
    default_input_channel: int = 0
    #: Ask whether to keep each take when recording stops.
    ask_keep_take: bool = True
    #: Set once the user has chosen a device, so first-run help only shows once.
    audio_configured: bool = False

    # -- monitoring and practice defaults ---------------------------------
    click_enabled: bool = False
    click_gain_db: float = -8.0
    count_in_bars: int = 2
    count_in_enabled: bool = True
    monitor_enabled: bool = False
    #: 1: the click and Monitor start off. An older preferences file holds the old default (on): load()
    #: switches both off once, and after that they are remembered as you leave them.
    hearing_defaults: int = 1
    monitor_gain_db: float = 0.0
    guide_tones_enabled: bool = True
    guide_gain_db: float = -12.0

    # -- window and workflow ----------------------------------------------
    #: The header's Simple | Advanced switch. Simple leaves out what a first song does not need
    #: (time signature changes, automation, record modes...); nothing in the song changes.
    advanced_mode: bool = False
    window_geometry: str = ""
    window_state: str = ""
    recent_projects: list[str] = field(default_factory=list)
    last_tab: int = 0

    # -- Claude assistant (the API key itself is in the OS credential store) ------------------------
    claude_enabled: bool = False
    #: "subscription": your Claude Pro / Max plan, through your own Claude Code (core/claude_code.py);
    #: "api": an Anthropic API key, billed by use (core/assistant.py).
    claude_backend: str = "subscription"
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"
    claude_confirm_code: bool = False

    # -- AI engine ------------------------------------------------------------------------------------
    #: The ai/ engine's folder, chosen with Locate the AI engine ("" = look in the usual places:
    #: core/from_recording.py ai_candidates).
    ai_engine_dir: str = ""
    #: Look for a newer Acapella Studio on GitHub Releases at start-up (core/updates.py), at most daily.
    check_updates: bool = True
    #: When the automatic check last ran (seconds since the epoch), and a version the user chose to skip.
    last_update_check: float = 0.0
    skipped_version: str = ""
    #: The version an automatic update last tried to install: when it did not take, the update is offered in a
    #: window rather than tried again at every close.
    update_tried: str = ""
    #: "Set up AI features" was offered on the first start (ui/ai_setup_ui.py).
    ai_setup_offered: bool = False
    #: The version that last ran: a newer one shows its changelog once ("What's new").
    last_run_version: str = ""

    #: Audio fields, copied into and out of a project's settings.
    AUDIO_KEYS = (
        "input_device", "output_device", "sample_rate", "block_size",
        "exclusive_mode", "latency_mode", "input_latency_samples",
        "output_latency_samples", "latency_samples_rate", "default_input_channel",
    )
    #: Monitoring defaults for a brand new project.
    SESSION_KEYS = (
        "click_enabled", "click_gain_db", "count_in_bars", "count_in_enabled",
        "monitor_enabled", "monitor_gain_db",
        "guide_tones_enabled", "guide_gain_db",
    )

    # -- persistence -------------------------------------------------------
    @classmethod
    def load(cls) -> "Preferences":
        path = settings_path()
        prefs = cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return prefs
        if not isinstance(data, dict):
            # Valid JSON, but a list or a scalar: a partly recovered file or a
            # hand edit. .items() raised AttributeError straight out of Studio
            # construction, so the app could not be started again without
            # finding and deleting the file by hand.
            return prefs
        hints = typing.get_type_hints(cls)
        for key, value in data.items():
            if key not in hints:
                continue
            try:
                setattr(prefs, key, _coerce(hints[key], value))
            except Exception:  # noqa: BLE001 - a bad value falls back
                continue
        if "hearing_defaults" not in data:
            prefs.click_enabled = prefs.monitor_enabled = False
        return prefs

    def save(self) -> bool:
        """Best effort: failing to save preferences must never break the app."""
        path = settings_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {f.name: getattr(self, f.name) for f in fields(self)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(path)
            return True
        except OSError:
            return False

    # -- moving values to and from a project -------------------------------
    def apply_to(self, settings, audio_only: bool = False) -> None:
        """Push remembered values onto a project's settings."""
        keys = self.AUDIO_KEYS if audio_only else self.AUDIO_KEYS + self.SESSION_KEYS
        for key in keys:
            if hasattr(settings, key):
                setattr(settings, key, getattr(self, key))

    def remember_from(self, settings) -> None:
        """Take the values a project ended up using and keep them."""
        for key in self.AUDIO_KEYS + self.SESSION_KEYS:
            if hasattr(settings, key):
                setattr(self, key, getattr(settings, key))

    # -- recent projects ---------------------------------------------------
    def note_project(self, folder: str | Path | None) -> None:
        if not folder:
            return
        text = str(folder)
        self.recent_projects = [text] + [
            p for p in self.recent_projects if p != text
        ]
        del self.recent_projects[MAX_RECENT:]

    def existing_recent(self) -> list[str]:
        return [p for p in self.recent_projects if Path(p).exists()]

    def to_dict(self) -> dict:
        return asdict(self)
