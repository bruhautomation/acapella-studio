"""Performance budgets.

Tripwires for regressions, not service levels. Every number here was measured
on the development machine at 48 kHz and then given roughly three times the
headroom, so a slower machine still passes while a change that doubles the cost
of an edit does not.

Excluded from the default run (`-m "not bench"` in pytest.ini) because they are
slow and machine-dependent::

    pytest -m bench

Why they exist: four separate performance theories about this renderer turned
out to be wrong when measured -- PSOLA, the note blobs, the master FX chain,
and a "fix" that made edits twice as slow and had to be reverted. Nothing in
the suite would have caught that regression. These would.

The measured figures, 2026-09-13, 48 kHz, four parts, ~14 s of song:

===================================  ========  ========
operation                            measured   budget
===================================  ========  ========
whole-song render, everything cached    32 ms    120 ms
one pitch nudge, committed              13 ms     60 ms
level-out macro                          2 ms     30 ms
pitch editor redraw, 48 notes+ghosts    13 ms     60 ms
===================================  ========  ========

Ben runs at 192 kHz, where everything costs about four times this.

Added 2026-09-23, on a fixture with the shipped chains actually installed --
every budget above is measured on a project whose chains have been *cleared*,
which is why none of them could see the bus and master chains being re-run over
the whole song on every render. See the `mixed` fixture.

===================================  ========  ========
operation                            measured   budget
===================================  ========  ========
re-render with real chains, no edit      4 ms     50 ms
master fader with real chains            4 ms     50 ms
===================================  ========  ========
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from acapella.fx import presets  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402

pytestmark = pytest.mark.bench

BENCH_SR = 48000
PARTS = 4
NOTES = 24
SCALE = (60, 62, 64, 65, 67, 69, 71, 72)


def phrase(count: int, sr: int) -> np.ndarray:
    return np.concatenate([
        voice_like(float(midi_to_hz(SCALE[i % len(SCALE)])), 0.4, sr=sr)
        for i in range(count)
    ])


def median_ms(fn, repeats: int = 5) -> float:
    """Median rather than best-of: one scheduling hiccup should not decide."""
    runs = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(runs)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    """A song with four sung parts, rendered once so the caches are warm."""
    folder = tmp_path_factory.mktemp("bench")
    studio = make(folder)
    studio.project.settings.sample_rate = BENCH_SR

    first = None
    for part in range(PARTS):
        _take, clip = add_audio(studio, phrase(NOTES, BENCH_SR), track_index=part)
        first = first or clip

    renderer = Renderer(studio.session)
    renderer.render(RenderRequest())          # warm every part buffer
    yield studio, first, renderer
    studio.engine.close()


# --------------------------------------------------------------------------
def test_a_cached_whole_song_render_stays_quick(loaded):
    """The cost paid after every single edit."""
    _studio, _clip, renderer = loaded
    elapsed = median_ms(lambda: renderer.render(RenderRequest()))
    assert elapsed < 120.0, f"a cached re-render took {elapsed:.0f} ms"


def test_a_pitch_nudge_stays_quick(loaded):
    """What an arrow key costs, not counting the render it queues."""
    studio, clip, renderer = loaded
    analysis = renderer.analyse(clip)
    key = note_key_for(analysis, analysis.notes[len(analysis.notes) // 2])
    step = {"n": 0}

    def nudge():
        step["n"] += 1
        clip.note_edit(key).pitch = float(step["n"] % 3) - 1.0
        clip.prune_note_edits()

    elapsed = median_ms(nudge)
    assert elapsed < 60.0, f"one nudge took {elapsed:.0f} ms"


def test_the_levelling_macro_stays_quick(loaded):
    studio, clip, _renderer = loaded

    def level():
        studio.level_notes(clip.id)
        clip.note_edits.clear()

    elapsed = median_ms(level)
    assert elapsed < 30.0, f"levelling took {elapsed:.0f} ms"


def test_a_pitch_editor_redraw_stays_quick(loaded):
    """A drag redraws on every mouse-move, so this is felt directly."""
    from PySide6.QtWidgets import QApplication

    from acapella.ui.pitch_editor import PitchEditor

    studio, clip, renderer = loaded
    QApplication.instance() or QApplication([])

    editor = PitchEditor(studio)

    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.resize(1200, 500)
    editor.clip_id = clip.id
    editor._compute(renderer.analyse(clip))
    assert editor.analysis.notes, "the fixture needs notes to draw"

    elapsed = median_ms(editor._redraw, repeats=9)
    assert elapsed < 60.0, f"a redraw took {elapsed:.0f} ms"


def test_clip_audio_is_cached_not_recomputed(loaded):
    """A second ask for unchanged audio must be a lookup, not a render."""
    _studio, clip, renderer = loaded
    renderer.clip_audio(clip)
    elapsed = median_ms(lambda: renderer.clip_audio(clip), repeats=9)
    assert elapsed < 5.0, f"a cached clip took {elapsed:.1f} ms to hand back"


# --------------------------------------------------------------------------
# With the shipped chains actually installed
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """The same song with real chains: clean vocal per part, choir bus, master.

    ``loaded`` above goes through ``test_clip_edit.make``, which clears every
    chain in the project -- which is why no budget here could ever see the cost
    of the bus and master chains, and why ARCHITECTURE.md records "the master FX
    chain (0 ms)" among the four theories that measured wrong. Both chains were
    in fact re-run over the whole song on every render, with no key and nothing
    reused, because gain, pan, source blend, automation and ``others_level`` are
    all applied after the cached track stage.

    One notch of a fader drag with every part buffer already cached. On this
    fixture (48 kHz, ~10 s of song), and on the shape Ben actually works at:

    ==========================================  ==============  ==============
    clean vocal x4 + choir bus + master          48 kHz, 10 s   192 kHz, 60 s
    ==========================================  ==============  ==============
    render again, nothing changed                155 -> 4 ms    3166 -> 23 ms
    master fader                                 151 -> 4 ms    3096 -> 42 ms
    fader on a part straight to master           150 -> 53 ms   2906 -> 1014 ms
    fader on a part that feeds the choir bus      151 -> 150 ms  3015 -> 2941 ms
    ==========================================  ==============  ==============

    The last row is unchanged on purpose: that bus's input really did change, so
    its chain and the master's both have to run. Narrowing the authoritative
    render for a post-cache parameter change is a separate job.

    Only the first two rows get a budget here. The third separates too little
    from what it guards against to survive a slower machine, so the property it
    stands for -- that a fader on a part feeding no changed bus does not re-run
    that bus's chain -- is asserted exactly instead, by counting
    `ChainRuntime.process` calls in `test_fixes_render.py`.
    """
    folder = tmp_path_factory.mktemp("bench-mixed")
    studio = make(folder)
    studio.project.settings.sample_rate = BENCH_SR

    for part in range(PARTS):
        add_audio(studio, phrase(NOTES, BENCH_SR), track_index=part)

    bus = studio.project.buses[0]
    for i, track in enumerate(studio.project.tracks[:PARTS]):
        track.fx = presets.clean_vocal()
        track.output = bus.id if i < PARTS - 1 else "master"
    bus.fx = presets.choir_bus()
    studio.project.master.fx = presets.master_transparent()

    renderer = Renderer(studio.session)
    renderer.render(RenderRequest())          # warm every part buffer and stage
    renderer.render(RenderRequest())
    yield studio, renderer
    studio.engine.close()


def drag(renderer, setter) -> float:
    """A fader *drag*: a value nothing has rendered before on every notch.

    Toggling between two values would ask for a key the previous notch stored
    and report a cache hit as a fader move.
    """
    state = {"db": 0.0}

    def notch():
        state["db"] -= 0.01
        setter(state["db"])
        renderer.render(RenderRequest())

    return median_ms(notch)


#: Budget for the two rows above that get one. Twelve times the 4 ms measured
#: rather than this file's usual three, because 3x of 4 ms would trip on
#: scheduling noise -- and it still sits well under the 155 ms these guard
#: against, which is the whole job of a tripwire.
MIXER_BUDGET_MS = 50.0


def test_a_render_with_real_chains_and_nothing_changed_stays_quick(mixed):
    """4 ms measured; 155 ms before the summing stages were cached."""
    _studio, renderer = mixed
    elapsed = median_ms(lambda: renderer.render(RenderRequest()))
    assert elapsed < MIXER_BUDGET_MS, f"an unchanged re-render took {elapsed:.0f} ms"


def test_a_master_fader_move_with_real_chains_stays_quick(mixed):
    """The one no budget here could see. 4 ms measured; 151 ms before."""
    studio, renderer = mixed
    elapsed = drag(renderer, lambda db: setattr(studio.project.master, "gain_db", db))
    assert elapsed < MIXER_BUDGET_MS, f"one master fader notch took {elapsed:.0f} ms"
