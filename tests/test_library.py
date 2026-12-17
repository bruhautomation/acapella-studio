"""The built-in song library (library/, File > Song library...): only very simple songs, every one in
four-part harmony (Soprano, Alto, Tenor, Bass). Every piece is credited and in the public domain, and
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

#: Ben's brief: very simple songs to start singing harmony with, each in four parts and short.
SIMPLE = ("Happy Birthday to You", "Twinkle, Twinkle, Little Star", "Row, Row, Row Your Boat (a round)",
          "Jingle Bells", "We Wish You a Merry Christmas", "Silent Night", "Amazing Grace")


def test_the_library_is_simple_four_part_songs_credited_and_public_domain():
    assert 10 <= len(PIECES) <= 30
    assert len({p.id for p in PIECES}) == len(PIECES) and len({p.title for p in PIECES}) == len(PIECES)
    titles = [p.title for p in PIECES]
    for song in SIMPLE:
        assert song in titles, song
    assert titles[0] == "Happy Birthday to You"
    for p in PIECES:
        assert p.voicing == "SATB" and p.parts == 4, p.id
        assert p.part_names == ["Soprano", "Alto", "Tenor", "Bass"], p.id
        assert p.difficulty in ("Easy", "Medium") and p.bars <= 32, p.id
        assert p.title and p.composer and p.editor and p.source_url.startswith("https://"), p.id
        assert p.licence == "Public domain" and (library.LIBRARY_DIR / "LICENSES" / p.licence_file).is_file(), p.id
        assert p.midi_path.is_file(), p.id
        assert p.score_path is None or p.score_path.is_file(), p.id
    listed = {p.id for p in PIECES}
    on_disk = {d.name for d in (library.LIBRARY_DIR / "pieces").iterdir() if d.is_dir()}
    assert on_disk == listed, "pieces left in library/pieces that the library no longer lists"


@pytest.mark.parametrize("piece", PIECES, ids=[p.id for p in PIECES])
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
        assert sum(1 for n in part.notes if n.lyric) >= 0.5 * len(part.notes), f"{part.name} lost its words"
        notes += part.notes
    # no stretch of a whole bar (4 beats or more) where nobody sings, from the first note to the last
    spans = sorted((n.start_beat, n.end_beat) for n in notes)
    reach = spans[0][0]
    for start, end in spans:
        assert start - reach < 4.0 - 1e-6, f"{start - reach:g} silent beats at beat {reach:g}"
        reach = max(reach, end)


def test_the_arranged_songs_are_singable_harmony():
    """The songs arranged here (tools/simple_songs.py): each lower voice in its range, below the voice above
    it, singing the tune's words with it; the round's voices come in one after another."""
    import mido

    ranges = {"Soprano": (60, 79), "Alto": (55, 72), "Tenor": (48, 67), "Bass": (40, 62)}
    for p in (p for p in PIECES if p.editor == "Acapella Studio"):
        lines = {}
        for track in mido.MidiFile(str(p.midi_path)).tracks[1:]:
            name, tick, on = track[0].name, 0, {}
            for msg in track:
                tick += msg.time
                if msg.type == "note_on" and msg.velocity:
                    on[tick] = msg.note
            lines[name] = on
        for name, (lo, hi) in ranges.items():
            notes = lines[name].values()
            assert lo <= min(notes) and max(notes) <= hi, (p.id, name, min(notes), max(notes))
        starts = [min(lines[n]) for n in ("Soprano", "Alto", "Tenor", "Bass")]
        if p.style == "Round":
            assert starts == sorted(starts) and len(set(starts)) == 4, p.id
            continue
        assert len(set(starts)) == 1, p.id
        for tick in lines["Soprano"]:
            sound = []
            for name in ("Soprano", "Alto", "Tenor", "Bass"):
                before = [t for t in lines[name] if t <= tick]
                sound.append(lines[name][max(before)])
            assert sound == sorted(sound, reverse=True), (p.id, tick, sound)


def test_every_piece_has_one_meter_a_singable_tempo_and_whole_bars():
    """Ben's check: each song's time signature and metronome are right. One time signature from the start
    (3/4, 4/4, 2/4 or 6/8), one tempo a beginner can sing to, a pickup that fills out bar 1, and the music
    ending on a bar line (a hymn's last bar may be short by its pickup)."""
    import mido

    for p in PIECES:
        midi = mido.MidiFile(str(p.midi_path))
        sigs, tempos, end = [], [], 0
        for track in midi.tracks:
            tick = 0
            for msg in track:
                tick += msg.time
                if msg.type == "time_signature":
                    sigs.append((tick, msg.numerator, msg.denominator))
                elif msg.type == "set_tempo":
                    tempos.append(mido.tempo2bpm(msg.tempo))
                elif msg.type == "note_off" or (msg.type == "note_on" and not msg.velocity):
                    end = max(end, tick)
        assert len(sigs) == 1 and sigs[0][0] == 0, (p.id, sigs)
        _, num, den = sigs[0]
        assert (num, den) in {(3, 4), (4, 4), (2, 4), (6, 8)}, (p.id, num, den)
        assert len(tempos) == 1 and 70 <= tempos[0] <= 135, (p.id, tempos)
        bar = num * 4 / den
        assert p.bar_one_beat in (0.0, bar), (p.id, p.bar_one_beat)
        beats = end / midi.ticks_per_beat
        short = beats % bar
        assert short < 1e-6 or bar - short < 1e-6 or (p.bar_one_beat and short >= bar / 3 - 1e-6), \
            (p.id, beats, bar)


def test_the_library_window_filters_and_searches():
    from PySide6.QtWidgets import QApplication

    from acapella.ui.song_library import SongLibraryDialog

    QApplication.instance() or QApplication([])
    dlg = SongLibraryDialog(pieces=PIECES)
    assert len(dlg.visible_titles()) == len(PIECES)
    dlg.set_filter("style", "Carol")
    carols = dlg.visible_titles()
    assert carols and all(p.style == "Carol" for p in PIECES if p.title in carols)
    dlg.set_filter("style", "")
    dlg.set_filter("difficulty", "Easy")
    easy = dlg.visible_titles()
    assert easy and len(easy) < len(PIECES)
    dlg.set_filter("difficulty", "")
    first = PIECES[0]
    dlg.search.setText("birthday")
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
    dlg.search.clear()
    assert "4-part" in dlg.windowTitle() and "4-part" in (dlg.table.model().index(0, 2).data() or "")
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
    assert titles == sorted(titles, key=lambda t: t.lstrip("'\"").casefold())
    assert titles[0][0].upper() == "A" and titles[-1].lstrip("'\"")[0].upper() in "WXYZ"

    # sorting, filtering and search together; the count follows
    dlg.set_filter("style", "Carol")
    dlg.search.setText("christmas")
    shown = dlg._shown
    assert shown and all(p.style == "Carol" and "christmas" in p.haystack() for p in shown)
    assert [p.title for p in shown] == sorted(p.title for p in shown)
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
        piece = next(p for p in PIECES if p.score)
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
