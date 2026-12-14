"""The co-writer for drum patterns: variants, fills, build-ups, break-downs and
the bar that leads from one pattern into the next.

Grooves are written out as step strings so each test reads like a drum chart:
``"X..."`` is a hit on the beat and three empty sixteenths.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.compose import drum_cowriter as D  # noqa: E402
from acapella.core.model import DrumHit, DrumLane, Pattern  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


def groove(bars: int = 2, **rows: str) -> Pattern:
    """A pattern from step strings, one character a sixteenth (spaces ignored):
    X loud, x medium, o ghost."""
    pattern = Pattern(name="Verse", bars=bars)
    for lane, steps in rows.items():
        steps = steps.replace(" ", "")
        for i, c in enumerate(steps):
            if c in "Xxo":
                pattern.hits.append(DrumHit(beat=i / 4.0, lane=lane,
                                            velocity={"X": 0.95, "x": 0.7, "o": 0.3}[c]))
    return pattern


def rock(bars: int = 2) -> Pattern:
    return groove(bars, kick="X... .... X... ...." * bars, snare=".... X... .... X..." * bars,
                  hat="x.x. x.x. x.x. x.x." * bars)


def on(pattern: Pattern, lane: str) -> list[float]:
    return sorted(round(h.beat, 3) for h in pattern.hits if h.lane == lane)


def drums(pattern: Pattern) -> list[DrumHit]:
    line = D.kit_of(pattern).line
    return [h for h in pattern.hits if h.lane != line]


# --------------------------------------------------------------------------
# Reading a kit
# --------------------------------------------------------------------------
def test_the_kit_is_read_from_what_each_row_does():
    pattern = groove(1, kick="X...X...", snare="....X...", clap="....X.......X...", hat="x.x.x.x.")
    pattern.lanes = [DrumLane(id=l, name=l, category=l) for l in ("kick", "snare", "clap", "hat")]
    kit = D.kit_of(pattern)
    assert (kit.kick, kit.back, kit.colour, kit.time) == ("kick", "clap", "snare", "hat")


def test_a_kit_with_no_hat_keeps_time_on_what_it_has():
    pattern = groove(1, kick="X.......", snare="....X...")
    pattern.lanes = [DrumLane(id="kick", category="kick"), DrumLane(id="snare", category="snare")]
    assert D.kit_of(pattern).time == "snare"


# --------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------
def test_a_variant_keeps_the_bones_and_changes_the_details():
    source = rock()
    idea = D.variant(source, seed=1)
    assert idea.id != source.id and idea.name == "Verse · variant"
    assert D.variant(idea, 2).name == "Verse · variant", "named from the original, not stacked"
    assert 0.0 in on(idea, "kick") and 4.0 in on(idea, "kick"), "every downbeat keeps its kick"
    assert set(on(source, "snare")) <= set(on(idea, "snare")), "the backbeat stays"
    assert [(h.beat, h.lane) for h in idea.hits] != [(h.beat, h.lane) for h in source.hits]
    assert on(source, "kick") == [0.0, 2.0, 4.0, 6.0], "the source is left alone"


def test_asking_again_gives_another_idea_and_the_same_ask_the_same_one():
    source = rock()
    shape = lambda p: sorted((round(h.beat, 3), h.lane) for h in p.hits)  # noqa: E731
    assert shape(D.variant(source, 1)) == shape(D.variant(source, 1))
    assert len({tuple(shape(D.variant(source, seed))) for seed in range(6)}) > 2


def test_busier_adds_and_sparser_takes_away():
    source = rock()
    assert len(D.variant(source, 0, "busier").hits) > len(source.hits) + 8
    sparse = D.variant(source, 0, "sparser")
    assert len(sparse.hits) < len(source.hits)
    assert on(sparse, "snare") == on(source, "snare")


def test_half_time_moves_the_backbeat_to_three():
    idea = D.variant(rock(), 0, "halftime")
    assert on(idea, "snare") == [2.0, 6.0]
    assert on(idea, "kick")[0] == 0.0


def test_a_hummed_line_is_never_touched_by_a_variant():
    source = rock()
    source.lanes = [DrumLane(id=l, category=l) for l in ("kick", "snare", "hat")] + [
        DrumLane(id="bass", category="bass", pitched=True)]
    source.hits += [DrumHit(beat=b, lane="bass", pitch=p, length=0.9) for b, p in ((0, 0), (1, 3), (2, 5))]
    for how in ("variant", "busier", "sparser", "halftime"):
        idea = D.variant(source, 2, how)
        assert [(h.beat, h.pitch) for h in idea.hits if h.lane == "bass"] == [(0, 0), (1, 3), (2, 5)]


# --------------------------------------------------------------------------
# Fills
# --------------------------------------------------------------------------
@pytest.mark.parametrize("figure", D.FIGURES)
def test_a_fill_takes_over_the_last_beat_and_gets_louder(figure):
    source = rock(1)
    idea = D.fill(source, beats=1, figure=figure)
    before = sorted((h.beat, h.lane) for h in source.hits if h.beat < 3.0)
    assert sorted((h.beat, h.lane) for h in idea.hits if h.beat < 2.95) == before
    tail = sorted((h for h in idea.hits if h.beat >= 2.95 and h.lane != "hat"), key=lambda h: h.beat)
    assert len(tail) >= 3
    assert not any(h.lane == "hat" and h.beat >= 2.95 for h in idea.hits), "the fill has the space"
    snares = [h.velocity for h in tail if h.lane == "snare"]
    assert snares[-1] > snares[0], "it grows into the next downbeat"


def test_a_triplet_fill_and_a_roll_bring_their_own_grids():
    assert D.fill(rock(1), beats=2, figure="triplets").beat_grids == {2: 3, 3: 6}
    assert D.fill(rock(1), beats=1, figure="roll").beat_grids == {3: 8}


def test_a_fill_on_a_long_pattern_is_at_its_very_end():
    idea = D.fill(rock(4), beats=1, figure="run")
    assert on(idea, "snare")[-4:] == [15.0, 15.25, 15.5, 15.75]


# --------------------------------------------------------------------------
# Build-ups, break-downs, transitions
# --------------------------------------------------------------------------
def test_a_build_up_gets_busier_and_louder_and_breathes_before_the_drop():
    idea = D.buildup(rock(), bars=2)
    per_beat = np.histogram([h.beat for h in idea.hits if h.lane == "snare"], bins=8, range=(0, 8))[0]
    assert per_beat[0] < per_beat[3] < per_beat[6]
    assert idea.beat_grids.get(7) == 8, "32nds at the top of it"
    assert not any(h.beat >= 7.5 for h in idea.hits), "a breath before the drop"
    first = np.mean([h.velocity for h in idea.hits if h.beat < 2])
    last = np.mean([h.velocity for h in idea.hits if h.beat >= 6])
    assert last > first


def test_a_break_down_is_sparse():
    idea = D.breakdown(rock())
    assert D.density(idea) < 0.75 * D.density(rock())
    assert on(idea, "snare") == [2.0, 6.0]


def test_into_something_busier_the_transition_builds_up():
    source = rock(1)
    _idea, why = D.transition(source, D.variant(source, 0, "busier"))
    assert why == "builds up into it"


def test_into_something_sparser_the_transition_thins_out():
    source = D.variant(rock(1), 0, "busier")
    idea, why = D.transition(source, D.breakdown(rock(1)))
    assert why == "thins out into it"
    assert not any(h.beat > 2.1 for h in idea.hits), "then space"


def test_into_something_alike_it_fills_on_the_next_patterns_backbeat_sound():
    source = groove(1, kick="X.......X.......", snare="....X.......X...", clap="", hat="x.x.x.x.x.x.x.x.")
    source.lanes = [DrumLane(id=l, category=l) for l in ("kick", "snare", "clap", "hat")]
    target = groove(1, kick="X.......X.......", clap="....X.......X...", hat="x.x.x.x.x.x.x.x.")
    target.lanes = source.lanes
    idea, why = D.transition(source, target, seed=0)
    assert why == "fills into it"
    assert any(h.lane == "clap" and h.beat >= 3.0 for h in idea.hits)
    assert idea.bars == 1


# --------------------------------------------------------------------------
# In the studio
# --------------------------------------------------------------------------
@pytest.fixture
def studio(tmp_path):
    studio = make(tmp_path)
    yield studio
    studio.engine.close()


def made(studio, bars: int = 2) -> Pattern:
    pattern = studio.create_pattern("Verse", bars=bars)
    pattern.hits = rock(bars).hits
    return pattern


def test_an_idea_is_a_new_pattern_in_one_undo_step(studio):
    source = made(studio)
    depth = len(studio.session._undo)
    idea = studio.cowrite_pattern(source.id, "fill", seed=3)
    assert idea is not None and studio.project.pattern_by_id(idea.id) is idea
    assert len(studio.session._undo) == depth + 1
    again = studio.cowrite_pattern(source.id, "fill", seed=4)
    assert again.name == f"{idea.name} 2", "names stay apart"
    assert studio.cowrite_pattern(source.id, "nonsense") is None


def test_a_variant_goes_right_after_its_block(studio):
    source = made(studio)
    track = studio.add_beat_track()
    block = studio.paint_pattern(track.id, source.id, 0.0, 8.0)
    idea, placed = studio.cowrite_after_clip(block.id, "variant", seed=1)
    assert placed.start_beat == 8.0 and placed.length_beats == idea.length_beats
    assert placed.track_id == track.id


def test_a_fill_takes_over_the_last_bar_of_its_block(studio):
    source = made(studio)
    track = studio.add_beat_track()
    block = studio.paint_pattern(track.id, source.id, 0.0, 16.0)          # the pattern twice
    depth = len(studio.session._undo)
    idea, placed = studio.cowrite_after_clip(block.id, "fill", seed=0)
    assert block.length_beats == 12.0
    assert (placed.start_beat, placed.length_beats) == (12.0, 4.0)
    assert idea.bars == 1
    assert len(studio.session._undo) == depth + 1, "one gesture, one undo step"
    studio.undo()
    restored = studio.project.pattern_clip_by_id(block.id)
    assert restored.length_beats == 16.0
    assert len(studio.project.pattern_clips) == 1


def test_a_transition_fills_the_gap_before_the_next_block(studio):
    source = made(studio)
    other = studio.cowrite_pattern(source.id, "busier")
    track = studio.add_beat_track()
    block = studio.paint_pattern(track.id, source.id, 0.0, 8.0)
    studio.paint_pattern(track.id, other.id, 16.0, 8.0)
    idea, placed = studio.cowrite_after_clip(block.id, "transition", seed=0)
    assert (placed.start_beat, placed.length_beats) == (8.0, 8.0)
    assert idea.bars == 2


def test_a_transition_between_touching_blocks_takes_this_ones_last_bar(studio):
    source = made(studio)
    other = studio.cowrite_pattern(source.id, "halftime")
    track = studio.add_beat_track()
    block = studio.paint_pattern(track.id, source.id, 0.0, 8.0)
    studio.paint_pattern(track.id, other.id, 8.0, 8.0)
    _idea, placed = studio.cowrite_after_clip(block.id, "transition", seed=0)
    assert block.length_beats == 4.0
    assert (placed.start_beat, placed.length_beats) == (4.0, 4.0)


def test_with_no_room_the_idea_is_made_but_not_placed(studio):
    source = made(studio)
    track = studio.add_beat_track()
    block = studio.paint_pattern(track.id, source.id, 0.0, 8.0)
    studio.paint_pattern(track.id, source.id, 8.0, 8.0)
    idea, placed = studio.cowrite_after_clip(block.id, "buildup", seed=0)
    assert placed is None
    assert studio.project.pattern_by_id(idea.id) is not None


# --------------------------------------------------------------------------
# The Beat Box tab
# --------------------------------------------------------------------------
def test_the_beat_box_co_writer_shows_its_idea_and_asks_again_differently(qt_app, studio):
    from acapella.ui.beatbox_editor import BeatBoxEditor

    source = made(studio)
    other = studio.create_pattern("Chorus", bars=1)
    editor = BeatBoxEditor(studio)
    editor.refresh()
    editor.set_pattern(source.id)
    editor._fill_cowriter_menu()
    labels = [a.text() for a in editor.cowriter_menu.actions()]
    assert "Variant" in labels and "Lead into" in labels
    first = editor.cowrite("variant")
    assert editor.current_pattern_id() == first
    editor.set_pattern(source.id)
    second = editor.cowrite("variant")
    assert first != second
    shape = lambda pid: sorted((h.beat, h.lane) for h in studio.project.pattern_by_id(pid).hits)  # noqa: E731
    assert shape(first) != shape(second), "the second ask is another idea"
    editor.set_pattern(source.id)
    lead = editor.cowrite("transition", into=other.id)
    assert "Chorus" in studio.project.pattern_by_id(lead).name


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication

    from acapella.ui import theme

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app
