"""Section detection on real scores with known forms (core/form.py).

The expected forms were written down from the printed scores before the detector
was run on them. Bars are the imported file's own bar numbers (1-based). Songs
whose files are not on this machine are skipped.

Known misses, left visible on purpose rather than tuned away:
- Mary Did You Know: the outro ("Mary, did you know?" from bar 77) is not cut off
  from verse 3.
- God Rest Ye: the groove after verse 3 (bar 37) and the beatbox break (bar 54)
  are found 3 bars off / not at all.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.core import form  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMPORTS = ROOT / "imports"
DOWNLOADS = Path.home() / "Downloads"


def _detect(path: Path):
    if not path.exists():
        pytest.skip(f"{path.name} is not on this machine")
    from acapella.midi.importer import load_midi
    from acapella.midi.parts import build_parts, plan_for

    imported = load_midi(path)
    parts = build_parts(imported, plan_for(imported))
    end = max(imported.end_beat(), max((p.end_beat() for p in parts), default=0.0))
    tm = imported.tempo_map
    found = form.detect(parts, tm, end, list(imported.markers))
    return [(s.name, tm.beat_to_bar(s.start_beat)[0] + 1, s.why) for s in found]


def test_gia_silent_night_is_four_verses_and_a_tag():
    # Printed: rehearsal marks B (bar 25), C (49), D (73); verse 4 has verse 1's words;
    # bars 93-96 (MIDI 94-97: the 6/4 bar 92 is two 3/4 bars in the file) repeat
    # "Sleep in heavenly peace" without the basses.
    got = _detect(IMPORTS / "gia-ww1893 (2)" / "parts.mid")
    assert [(n, b) for n, b, _ in got] == [
        ("Verse 1", 1), ("Verse 2", 25), ("Verse 3", 49), ("Verse 4", 73), ("Tag", 94)]
    why = {n: w for n, _, w in got}
    assert "new words" in why["Verse 2"]
    assert "same tune and words as bars 1" in why["Verse 4"]          # a reprise, not a chorus
    assert "Sleep in heavenly peace" in why["Tag"]


def test_mary_did_you_know_intro_verses_hook_and_bridge():
    got = _detect(IMPORTS / "1227_Mary_Did_You_Kn (4)" / "parts.mid")
    names = [(n, b) for n, b, _ in got]
    assert names[:6] == [("Intro", 1), ("Verse 1", 10), ("Verse 2", 26), ("Chorus", 42),
                         ("Bridge", 50), ("Verse 3", 60)]
    assert "Mary did you know" in got[3][2] or "ry did you know" in got[3][2]


def test_god_rest_ye_verses_with_grooves_between():
    got = _detect(IMPORTS / "God-Rest-Ye-Merry-Gentlemen (4)" / "parts.mid")
    starts = {b: n for n, b, _ in got}
    # Verses and the wordless grooves between them, each within a bar of the score.
    for bar, kind in ((1, "Verse"), (11, "Interlude"), (15, "Verse"), (25, "Interlude"),
                      (29, "Verse"), (63, "Verse"), (72, "Outro")):
        near = [starts[b] for b in starts if abs(b - bar) <= 1]
        assert near and near[0].startswith(kind), (bar, kind, got)
    # Every verse ends on "O tidings of comfort and joy": that is a refrain line inside
    # the verse, not a chorus.
    assert not any(n.startswith("Chorus") for n, _, _ in got)


def test_we_three_kings_single_stanza_is_lettered_not_called_verses():
    got = _detect(DOWNLOADS / "WeThreeKingsOfOrientAre.mid")
    assert [b for _, b, _ in got] == [1, 5, 20]
    assert got[0][0] == "Intro"
    # One stanza: nothing repeats, so there is no evidence for "verse" vs "chorus".
    assert all(n.startswith("Section") for n, _, _ in got[1:])


@pytest.mark.parametrize("path", [
    DOWNLOADS / "SilentNightHolyNight.mid",
    IMPORTS / "ThereCameThreeKings (2)" / "parts.mid",
])
def test_a_single_short_verse_is_one_section(path):
    got = _detect(path)
    assert [(n, b) for n, b, _ in got] == [("Verse", 1)]
