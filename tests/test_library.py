"""The built-in song library (library/, File > Song library...): every piece is credited and licensed, and
comes in through Acapella Studio's own import path (the tracks the import screen proposes, acapella.midi.grouping)
as one monophonic track per voice, with its words, the right number of tracks and no silent bars inside the
music. No network: everything checked is in the library folder."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import library  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.midi import grouping  # noqa: E402
from acapella.midi.importer import load_midi, sounding_groups  # noqa: E402

PIECES = library.load()
pytestmark = pytest.mark.skipif(not PIECES, reason="song library not installed")

VOICE_LETTERS = set("SATB")
#: Every piece is checked in the slow run (`pytest -m slow`, about 2 minutes); the default run checks every
#: edition from Mutopia and every 15th hymnal hymn (the hymns all come in by one route, tools/openhymnal.py).
HYMNAL = [p for p in PIECES if p.id.startswith("oh-")]
SAMPLE = {p.id for p in PIECES if not p.id.startswith("oh-")} | {p.id for p in HYMNAL[::15]}


def test_the_library_is_varied_credited_and_licensed():
    assert len(PIECES) >= 300
    assert len({p.id for p in PIECES}) == len(PIECES) and len({p.title for p in PIECES}) == len(PIECES)
    assert {"SATB", "TTBB", "SSA"} <= {p.voicing for p in PIECES}
    assert any(p.parts >= 5 for p in PIECES) and any(p.parts >= 8 for p in PIECES)
    assert len({p.style for p in PIECES}) >= 5
    assert {p.difficulty for p in PIECES} == set(library.DIFFICULTIES)
    for p in PIECES:
        assert p.title and p.composer and p.editor and p.source_url.startswith("https://"), p.id
        assert set(p.voicing) <= VOICE_LETTERS and len(p.voicing) == p.parts == len(p.part_names), p.id
        assert (library.LIBRARY_DIR / "LICENSES" / p.licence_file).is_file(), p.id
        assert p.midi_path.is_file() and p.score_path and p.score_path.is_file(), p.id
        assert p.licence in ("Public domain", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 3.0", "CC BY-SA 4.0"), p.id


def test_the_library_has_the_christmas_classics_and_the_great_hymns():
    titles = {p.title for p in PIECES}
    for carol in ("Silent Night", "O Come, All Ye Faithful", "Joy to the World", "Hark! The Herald Angels Sing",
                  "The First Noel", "God Rest Ye Merry Gentlemen", "O Little Town of Bethlehem",
                  "What Child Is This?", "Angels We Have Heard On High", "It Came Upon A Midnight Clear"):
        assert carol in titles, carol
    christmas = [p for p in PIECES if "christmas" in p.haystack()]
    assert len(christmas) >= 30 and all(p.style in ("Carol", "Chorale") for p in christmas if p.id.startswith("oh-"))
    assert sum(1 for p in PIECES if p.style == "Hymn") >= 250
    for hymn in ("Amazing Grace", "A Mighty Fortress Is Our God", "Holy, Holy, Holy"):
        assert any(t.startswith(hymn) for t in titles), hymn


@pytest.mark.parametrize("piece", [p if p.id in SAMPLE else pytest.param(p, marks=pytest.mark.slow)
                                   for p in PIECES], ids=[p.id for p in PIECES])
def test_each_piece_imports_cleanly_into_one_line_per_voice(piece):
    imported = load_midi(piece.midi_path)
    rows = grouping.propose(imported)      # what the import screen offers before anything is changed
    assert [r.include for r in rows] == [True] * piece.parts
    assert all(len(r.sources) == 1 and r.sources[0][1] == 1 for r in rows), \
        "every voice is already one track: nothing split, nothing merged"
    studio = Studio(Session.new("Library"))
    studio.import_midi(piece.midi_path, rows, apply_presets=False)
    parts = studio.project.score.parts
    assert [p.name for p in parts] == piece.part_names
    notes = []
    for part in parts:
        assert part.notes, part.name
        assert not sounding_groups(sorted(part.notes, key=lambda n: n.start_beat)), f"{part.name} has chords"
        # long melismas (a syllable over many notes) are common in madrigals and motets: a fifth is the floor
        assert sum(1 for n in part.notes if n.lyric) >= 0.2 * len(part.notes), f"{part.name} lost its words"
        notes += part.notes
    # no stretch of a whole bar (4 beats or more) where nobody sings, from the first note to the last
    spans = sorted((n.start_beat, n.end_beat) for n in notes)
    reach = spans[0][0]
    for start, end in spans:
        assert start - reach < 4.0 - 1e-6, f"{start - reach:g} silent beats at beat {reach:g}"
        reach = max(reach, end)


def test_the_library_window_filters_and_searches():
    from PySide6.QtWidgets import QApplication

    from acapella.ui.song_library import SongLibraryDialog

    QApplication.instance() or QApplication([])
    dlg = SongLibraryDialog(pieces=PIECES)
    assert len(dlg.visible_titles()) == len(PIECES)
    dlg.set_filter("voicing", "TTBB")
    ttbb = dlg.visible_titles()
    assert ttbb and all(p.voicing == "TTBB" for p in PIECES if p.title in ttbb)
    dlg.set_filter("voicing", "")
    dlg.set_filter("difficulty", "Easy")
    easy = dlg.visible_titles()
    assert easy and len(easy) < len(PIECES)
    dlg.set_filter("difficulty", "")
    first = PIECES[0]
    dlg.search.setText(first.composer.split()[-1].lower())
    assert first.title in dlg.visible_titles()
    dlg.search.setText("no such piece anywhere")
    assert dlg.visible_titles() == [] and not dlg.open_button.isEnabled()
    dlg.search.clear()
    dlg.select(first.title)
    dlg.open_button.click()
    assert dlg.chosen is first


def _type(app, widget, text: str) -> None:
    """Key events as a keyboard sends them (QTest.keyClicks aborts on characters outside ASCII)."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    for ch in text:
        key, typed = (Qt.Key.Key_Backspace, "") if ch == "\b" else (ord(ch.upper()) if ord(ch) < 0x7f else 0, ch)
        for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            app.sendEvent(widget, QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier, typed))
        app.processEvents()


def test_typing_in_the_library_search_stays_quick_and_never_fails():
    """The user's crash: each letter refilled a 360-row table under the style sheet (9 s a letter), so
    typing a word froze the window until Windows closed it."""
    import time

    from PySide6.QtWidgets import QApplication

    from acapella.ui import theme
    from acapella.ui.song_library import SongLibraryDialog

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    dlg = SongLibraryDialog(pieces=PIECES)
    dlg.show()
    start = time.perf_counter()
    for query in ("c", "christmas", "zz", "é", "Noël", "&", "<b>", "'", '"', "%", "\\", "(", "[", "*", "  ",
                  "silent night", "hymn\b\b\b\b", "bach"):
        dlg.search.clear()
        _type(app, dlg.search, query)
        shown = dlg.visible_titles()
        expected = [p.title for p in PIECES if library.matches(p, dlg.search.text())]
        assert sorted(shown) == sorted(expected), query
        assert dlg.open_button.isEnabled() == bool(shown)
        if dlg.search.text().strip():
            assert dlg.count.text() == f"{len(shown)} of {len(PIECES)} pieces"
    assert time.perf_counter() - start < 10, "typing in the search is slow again"
    dlg.close()


def test_a_header_click_sorts_and_a_second_click_reverses_with_the_arrow_shown():
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from acapella.ui.song_library import SongLibraryDialog

    app = QApplication.instance() or QApplication([])
    dlg = SongLibraryDialog(pieces=PIECES)
    dlg.resize(1000, 600)
    dlg.show()
    header = dlg.table.horizontalHeader()
    assert header.isSortIndicatorShown() and header.sectionsClickable()
    assert dlg.visible_titles() == [p.title for p in PIECES]          # the manifest's order to begin with

    def click(col):
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton,
                         pos=QPoint(header.sectionViewportPosition(col) + 8, header.height() // 2))
        app.processEvents()

    levels = {"Easy": 0, "Medium": 1, "Hard": 2}
    click(4)
    assert header.sortIndicatorSection() == 4
    shown = [levels[p.difficulty] for p in dlg._shown]
    assert shown == sorted(shown)
    click(4)
    assert header.sortIndicatorOrder() == Qt.SortOrder.DescendingOrder
    shown = [levels[p.difficulty] for p in dlg._shown]
    assert shown == sorted(shown, reverse=True)

    click(0)                                            # titles A to Z, accents and quotes not in the way
    titles = dlg.visible_titles()
    assert titles[0][0].upper() == "A" and titles[-1].lstrip("'\"")[0].upper() in "WXYZ"
    click(2)
    voices = [sum(c in "SATB" for c in p.voicing) for p in dlg._shown]
    assert voices == sorted(voices)

    # sorting, filtering and search together; the count follows
    dlg.set_filter("style", "Hymn")
    dlg.search.setText("lord")
    shown = dlg._shown
    assert shown and all(p.style == "Hymn" and "lord" in p.haystack() for p in shown)
    counts = [sum(c in "SATB" for c in p.voicing) for p in shown]
    assert counts == sorted(counts)
    assert dlg.count.text() == f"{len(shown)} of {len(PIECES)} pieces" and dlg.clear_button.isEnabled()
    dlg.clear_filters()
    assert len(dlg.visible_titles()) == len(PIECES) and dlg.count.text() == f"{len(PIECES)} pieces"
    assert not dlg.clear_button.isEnabled()
    dlg.close()


def test_a_manifest_entry_with_missing_fields_does_not_break_the_window():
    from PySide6.QtWidgets import QApplication

    from acapella.ui.song_library import SongLibraryDialog

    QApplication.instance() or QApplication([])
    odd = library.Piece(id="odd", title="Odd one", composer=None, voicing="SATB", style=None,
                        difficulty="Easy", parts=4, licence="Public domain", licence_file="", source_url="",
                        midi="x.mid", part_names=None, notes=None)
    dlg = SongLibraryDialog(pieces=[odd, *PIECES[:5]])
    for text in ("odd", "o", ""):
        dlg.search.setText(text)
    dlg.select("Odd one")
    assert "Odd one" in dlg.details.text()
    dlg.sort_by(1)
    dlg.sort_by(3)
    assert len(dlg.visible_titles()) == 6
    dlg.close()


def test_opening_a_piece_makes_a_new_song_through_the_import_screen(monkeypatch):
    from acapella.ui.app import build_app
    from acapella.ui.import_tracks import MidiImportDialog

    app, w = build_app(["test"])
    try:
        monkeypatch.setattr(w, "_confirm_discard", lambda: True)
        # the import screen comes up as for any import: accept what it proposes
        monkeypatch.setattr(MidiImportDialog, "exec", lambda self: MidiImportDialog.DialogCode.Accepted)
        piece = next(p for p in PIECES if p.voicing == "SATB")
        assert w._open_from_library(piece.title)
        assert w.studio.project.name == piece.title
        assert [p.name for p in w.studio.project.score.parts] == piece.part_names
        assert w.studio.project.score.source_file == str(piece.score_path)
    finally:
        w.close()


def test_file_menu_has_the_song_library_with_its_own_shortcut(monkeypatch):
    from acapella.ui.app import build_app

    app, w = build_app(["test"])
    try:
        file_menu = next(m.menu() for m in w.menuBar().actions() if m.text() == "&File")
        item = next(a for a in file_menu.actions() if a.text() == "Song &library...")
        assert item.shortcut().toString() == "Ctrl+Alt+L"
        clashes = [a.text() for m in w.menuBar().actions() if m.menu() for a in m.menu().actions()
                   if a is not item and a.shortcut().toString() == "Ctrl+Alt+L"]
        assert clashes == []
    finally:
        w.close()
