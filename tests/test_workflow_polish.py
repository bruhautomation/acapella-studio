"""Stage 5: keyboard shortcut schemes, song templates, crash recovery."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.core import recovery, templates  # noqa: E402
from acapella.core.model import Note, Project  # noqa: E402
from acapella.core.prefs import Preferences  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402


@pytest.fixture(scope="module")
def window():
    from PySide6.QtWidgets import QApplication

    from acapella.ui.main_window import MainWindow

    QApplication.instance() or QApplication(["test"])
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    w = MainWindow(Studio())
    yield w
    w.studio.shutdown()


# ----------------------------------------------------------------------------
# Shortcuts
# ----------------------------------------------------------------------------
def test_every_scheme_is_free_of_clashes(window):
    from acapella.ui import shortcuts

    defaults = window.shortcut_defaults()
    for scheme, table in shortcuts.SCHEMES.items():
        unknown = set(table) - set(defaults)
        assert not unknown, f"{scheme} names commands the menus do not have: {unknown}"
        keys = shortcuts.resolve(defaults, scheme, {})
        assert shortcuts.conflicts(keys) == {}, scheme


def test_choosing_a_scheme_moves_the_keys(window):
    action = window._commands["Transport > Record"][0]
    window.studio.prefs.shortcut_scheme = "Ableton Live"
    window.studio.prefs.shortcuts = {}
    window.apply_shortcuts()
    assert action.shortcut().toString() == "F9"
    window.studio.prefs.shortcut_scheme = "FL Studio"
    window.apply_shortcuts()
    assert window._commands["Tracks > Edit this track's notes"][0].shortcut().toString() == "F7"
    window.studio.prefs.shortcut_scheme = "Acapella Studio"
    window.apply_shortcuts()
    assert action.shortcut().toString() == "R"
    undo = window._commands["Edit > Undo"][0]
    assert len(undo.shortcuts()) >= 1                    # the platform's keys kept
    assert window.duplicate_shortcuts() == {}


def test_own_keys_sit_on_top_and_clashes_are_refused(window):
    from acapella.ui import shortcuts

    defaults = window.shortcut_defaults()
    dialog = shortcuts.ShortcutsDialog(defaults, "Acapella Studio", {})
    # A key nothing uses -- found, not assumed, so a new command taking one never breaks this test.
    taken = {str(k).replace(" ", "").lower() for k in defaults.values()}
    free = next(k for k in ("Ctrl+Alt+Shift+F7", "Ctrl+Alt+Shift+F8", "Ctrl+Alt+Shift+F9", "Ctrl+Alt+Shift+J")
                if k.lower() not in taken)
    dialog.set_key("Transport > Metronome", free)
    assert dialog.overrides == {"Transport > Metronome": free}
    ok = dialog.findChild(shortcuts.QDialogButtonBox).button(shortcuts.QDialogButtonBox.StandardButton.Ok)
    assert ok.isEnabled()
    dialog.set_key("Transport > Metronome", "Space")       # Play / pause already has it
    assert "Space" in dialog.warning.text() and not ok.isEnabled()
    dialog.set_key("Transport > Metronome", "C")            # back to the scheme's own key
    assert "Transport > Metronome" not in dialog.overrides and ok.isEnabled()
    dialog.scheme.setCurrentText("Ableton Live")
    assert dialog.editors["Transport > Record"].keySequence().toString() == "F9"


def test_shortcut_preferences_survive_a_restart(tmp_path, monkeypatch):
    prefs = Preferences(shortcut_scheme="FL Studio", shortcuts={"View > Mixer": "F10"})
    back = from_jsonable(Preferences, json.loads(json.dumps(to_jsonable(prefs))))
    assert back.shortcut_scheme == "FL Studio" and back.shortcuts == {"View > Mixer": "F10"}


# ----------------------------------------------------------------------------
# Templates
# ----------------------------------------------------------------------------
def test_each_built_in_template_makes_a_working_song():
    for name in templates.BUILTIN:
        project = templates.build(name)
        assert project.tracks and all(project.score.part_by_id(t.part_id) for t in project.tracks)
        bus_ids = {b.id for b in project.buses}
        for t in project.tracks:
            assert t.output == "master" or t.output in bus_ids
            assert all(s.target in bus_ids for s in t.sends)
    pop = templates.build("5-part pop a cappella")
    lead = next(t for t in pop.tracks if t.name == "Lead")
    backing = next(b for b in pop.buses if b.name == "Backing")
    assert backing.fx.slots[-1].params["sidechain"] == lead.id
    assert [t.name for t in templates.build("SATB choir").tracks] == ["Soprano", "Alto", "Tenor", "Bass"]


def test_a_song_saved_as_a_template_keeps_its_layout_not_its_content(tmp_path):
    prefs = Preferences(templates_dir=str(tmp_path / "tpl"))
    project = templates.build("5-part pop a cappella")
    lead = project.tracks[0]
    project.score.part_by_id(lead.part_id).notes = [Note(start_beat=0, end_beat=1, pitch=60)]
    lead.gain_db = -3.5
    path = templates.save(project, "My: pop/setup", prefs)
    assert path.name == "My- pop-setup" + templates.SUFFIX
    assert "My- pop-setup" in templates.names(prefs)
    made = templates.build("My- pop-setup", prefs, "New one")
    assert made.name == "New one"
    assert [t.name for t in made.tracks] == [t.name for t in project.tracks]
    assert made.tracks[0].gain_db == -3.5
    assert all(not p.notes for p in made.score.parts) and not made.clips and not made.takes
    # Fresh ids, with every reference rewritten.
    assert {t.id for t in made.tracks}.isdisjoint({t.id for t in project.tracks})
    new_lead = made.tracks[0]
    backing = next(b for b in made.buses if b.name == "Backing")
    assert backing.fx.slots[-1].params["sidechain"] == new_lead.id
    bus_ids = {b.id for b in made.buses}
    assert all(s.target in bus_ids for t in made.tracks for s in t.sends)
    assert all(made.score.part_by_id(t.part_id) for t in made.tracks)


def test_the_studio_starts_a_song_from_a_template(tmp_path):
    studio = Studio(Session.new("x"))
    studio.new_from_template("Vocal band")
    assert [t.name for t in studio.project.tracks][:2] == ["Lead", "Tenor"]
    assert studio.session.folder is None
    studio.prefs.templates_dir = str(tmp_path / "tpl")
    assert studio.save_as_template("Band").exists()


# ----------------------------------------------------------------------------
# Crash recovery
# ----------------------------------------------------------------------------
def test_a_clean_exit_leaves_nothing_to_recover(tmp_path):
    guard = recovery.Guard(tmp_path)
    guard.start()
    guard.note(Project(name="Song"), tmp_path / "Song.acapproj")
    assert recovery.leftovers(tmp_path) == []            # this process is alive
    guard.stop()
    assert not list(tmp_path.glob("*.json"))


def test_a_crash_offers_the_song_back(tmp_path):
    guard = recovery.Guard(tmp_path)
    guard.pid = 999_999_9                                # a process that is not running
    guard.marker = tmp_path / "running-9999999.json"
    guard.snapshot = tmp_path / "unsaved-9999999.json"
    project = Project(name="Never saved")
    guard.start()
    guard.snapshot_unsaved(project)
    left = recovery.leftovers(tmp_path)
    assert len(left) == 1 and left[0].snapshot is not None and left[0].name == "Never saved"
    assert recovery.load_snapshot(left[0]).name == "Never saved"
    studio = Studio(Session.new("x"))
    studio.recover(left[0])
    assert studio.project.name == "Never saved" and studio.session.dirty
    assert recovery.leftovers(tmp_path) == []


def test_a_saved_song_is_reopened_from_its_folder(tmp_path):
    studio = Studio(Session.new("Saved"))
    studio.save_project(tmp_path / "Saved")
    guard = recovery.Guard(tmp_path / "rec")
    guard.pid, guard.marker = 9999998, tmp_path / "rec" / "running-9999998.json"
    guard.snapshot = tmp_path / "rec" / "unsaved-9999998.json"
    guard.start()
    guard.note(studio.project, studio.session.folder)
    left = recovery.leftovers(tmp_path / "rec")
    assert len(left) == 1 and left[0].snapshot is None and left[0].song
    other = Studio(Session.new("x"))
    other.recover(left[0])
    assert other.project.name == "Saved" and other.session.folder is not None


def test_an_unsaved_song_is_snapshotted_on_the_autosave_schedule(tmp_path):
    studio = Studio(Session.new("Draft"))
    guard = recovery.Guard(tmp_path)
    guard.start()
    studio.recovery = guard
    studio.add_track("Lead")
    assert studio._autosave_due is not None
    assert studio.autosave_if_due(force=True) is False       # nothing saved to a folder...
    assert guard.snapshot.exists()                            # ...but a recovery copy kept
    assert json.loads(guard.snapshot.read_text())["name"] == "Draft"
    studio.save_project(tmp_path / "Draft")
    assert not guard.snapshot.exists()                        # saved now: no copy needed
    guard.stop()


def test_an_empty_marker_is_cleared_silently(tmp_path):
    (tmp_path / "running-9999997.json").write_text(json.dumps({"pid": 9999997, "song": "", "snapshot": ""}))
    assert recovery.leftovers(tmp_path) == []
    assert not (tmp_path / "running-9999997.json").exists()
