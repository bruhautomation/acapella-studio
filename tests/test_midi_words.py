"""The words of a MIDI song on its tune: karaoke lyrics read whatever track they are on, and words lent
by another version of the song, lined up by pitch."""
from __future__ import annotations

import sys
from pathlib import Path

import mido

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from acapella.core.model import Note, PartRole  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.midi import grouping, words  # noqa: E402
from acapella.midi.build import apply_import  # noqa: E402
from acapella.midi.importer import load_midi  # noqa: E402
from test_band_import import BARS, TPB, band_song  # noqa: E402

#: Soft Karaoke style: a space or slash *before* a syllable starts a word.
KARAOKE = ["\\Jin", "gle", " bells,", " jin", "gle", " bells,", "/jin", "gle", " all", " the", " way"]


def _events(texts, step=1.0):
    return [(i * step, t) for i, t in enumerate(texts)]


def test_karaoke_text_events_become_score_syllables():
    evs = _events(["@KMIDI KARAOKE FILE", "@TJingle Bells"] + KARAOKE * 3)
    got = [s for _, s in words.song_words([([], evs)])]
    assert got[:11] == ["Jin-", "gle", "bells,", "jin-", "gle", "bells,", "jin-", "gle", "all", "the", "way"]
    assert len(got) == 33


def test_a_space_after_a_syllable_ends_the_word_too():
    evs = _events(["I'll ", "have ", "a ", "blue ", "Christ", "mas ", "with", "out ", "you; "] * 3)
    got = [s for _, s in words.song_words([(evs, [])])]
    assert got[:9] == ["I'll", "have", "a", "blue", "Christ-", "mas", "with-", "out", "you;"]


def test_chord_names_and_tab_numbers_are_not_words():
    chords = _events(["Am ", "G ", "F ", "E ", "C ", "Dm ", "G7 ", "F#m7 ", "C/E "] * 4)
    tabs = _events(["8", "9\n", "-6\n", "7\n", "-5\n"] * 6)
    assert words.song_words([(chords, []), (tabs, [])]) == []


def _karaoke_band_song(path: Path) -> Path:
    """The band song with its words as karaoke text events on a track of their own, a syllable per tune
    note (the tune plays one note a beat)."""
    band_song(path)
    mid = mido.MidiFile(str(path))
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("text", text="@KMIDI KARAOKE FILE", time=0))
    syl = (KARAOKE * 4)[: BARS * 4]
    for i, s in enumerate(syl):
        tr.append(mido.MetaMessage("text", text=s, time=0 if i == 0 else TPB))
    mid.tracks.append(tr)
    mid.save(str(path))
    return path


def test_a_band_songs_words_go_on_the_lead_only(tmp_path):
    imported = load_midi(_karaoke_band_song(tmp_path / "song.kar"))
    assert len(imported.words) == BARS * 4
    project = apply_import(Session.new(), imported, grouping.propose(imported))
    parts = {p.name: p for p in project.score.parts}
    lead = sorted(next(p for p in parts.values() if p.role == PartRole.LEAD).notes, key=lambda n: n.start_beat)
    assert [n.lyric for n in lead[:6]] == ["Jin-", "gle", "bells,", "jin-", "gle", "bells,"]
    assert sum(1 for n in lead if n.lyric) == BARS * 4
    others = [n for p in project.score.parts if p.role != PartRole.LEAD for n in p.notes]
    assert others and not any(n.lyric for n in others)


def _line(pitches, start=0.0, lyrics=None):
    out = []
    for i, p in enumerate(pitches):
        out.append(Note(start + i, start + i + 0.9, p, 90, lyric=(lyrics[i] if lyrics else "")))
    return out


TUNE = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60, 67, 67, 65, 65, 64, 64, 62, 67, 67, 65,
        65, 64, 64, 62]
SYL = ["Twin-", "kle", "twin-", "kle", "lit-", "tle", "star", "how", "I", "won-", "der", "what", "you", "are",
       "Up", "a-", "bove", "the", "world", "so", "high", "like", "a", "dia-", "mond", "in", "the", "sky"]


def test_another_versions_words_line_up_with_this_tune_in_any_key_and_every_pass():
    donor = _line(TUNE, lyrics=SYL)
    intro = [50, 55, 57, 59, 52, 54]                  # an instrumental intro, nothing to sing
    played = [p + 5 for p in TUNE]                    # a fourth higher
    target = _line(intro) + _line(played, start=6) + _line(played, start=6 + len(TUNE))
    placed = words.borrow(target, donor, min_score=10)
    assert placed == 2 * len(SYL)
    assert not any(n.lyric for n in target[:6])
    assert [n.lyric for n in target[6:6 + len(SYL)]] == SYL
    assert [n.lyric for n in target[6 + len(SYL):]] == SYL
