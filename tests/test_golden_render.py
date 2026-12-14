"""Does the mix still sound the way it did?

Unit tests check that each stage does its job. Nothing checks that the whole
thing, assembled, still produces the same record -- and most of the changes that
would alter it (a filter coefficient, a fade shape, a summing order, a default)
pass every existing test while quietly changing what comes out of the speakers.

So: build a fixed song from synthesised singing, render it, and compare a
fingerprint against a committed one. The fingerprint is per-block loudness plus
the share of each block's energy in five frequency bands -- small, diffable, and
immune to last-bit differences between numpy builds, while still moving if the
mix gets louder, duller, or rearranged.

Those bands replaced a spectral centroid, which was *measured* to be almost
inert: low-passing the whole mix at 2 kHz -- which sounds like singing through a
wall -- moved the centroid by 146 Hz against a 220 Hz tolerance, and the
loudness by 0.026 against 0.08, so both checks passed it. A synthesised voice
keeps its energy in the low formants, which pins the centroid however much of
the top is removed. A golden test that cannot fail is worse than none.

`voice_like` is entirely deterministic (no RNG anywhere in it), which is what
makes this possible at all.

To re-bless the fingerprint after an intentional change::

    ACAPELLA_REGEN_GOLDEN=1 pytest tests/test_golden_render.py

Read the diff before committing it. A change here is either something you meant
or a regression, and the whole value is in being made to look.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

GOLDEN = Path(__file__).parent / "golden" / "mix_fingerprint.json"

#: One value per this many seconds of mix.
BLOCK_SECONDS = 0.1
#: Loudness may drift this far, as a fraction of the mix's loudest block.
#: An unchanged render reproduces exactly, so this is headroom for library
#: versions rather than for real change.
LOUDNESS_TOLERANCE = 0.03
#: Lower edges of the bands the mix's colour is described in. The last band
#: runs from 6 kHz to Nyquist.
BAND_EDGES_HZ = (0.0, 250.0, 1000.0, 2000.0, 6000.0)
#: How far any one band's share of a block may drift.
BAND_TOLERANCE = 0.02

#: A fixed little arrangement: a triad walking up and back down, over a bass.
#:
#: The *spread* matters as much as the tune, and this was measured rather than
#: assumed. A version pitched entirely between 250 Hz and 1 kHz put 88% of the
#: mix into a single band and left the bottom and top bands at exactly zero --
#: so low-passing the whole mix at 3 kHz changed nothing the fingerprint could
#: see. A reference can only notice a change in a range that has energy in it.
#: The consonants fill the top. The bottom needed more than a bass part -- see
#: :func:`sung_note` -- because the synthesis strips the very fundamentals a
#: low voice is supposed to supply.
PARTS = (
    (43, 45, 47, 48, 50, 48, 47, 45, 43, 43),
    (60, 62, 64, 65, 67, 65, 64, 62, 60, 60),
    (67, 69, 71, 72, 74, 72, 71, 69, 67, 67),
)
#: Every note is preceded by a short bright consonant, as sung words are.
NOTE_SECONDS = 0.34
CONSONANT_SECONDS = 0.06


def consonant(seed: int) -> np.ndarray:
    """A short unvoiced burst -- the "s" or "t" at the front of a word.

    Given its own seeded generator rather than drawing from a shared one: a
    golden reference must not depend on how many random numbers some other test
    happened to take first.
    """
    n = int(CONSONANT_SECONDS * SR)
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spectrum[freqs < 3000.0] *= 0.05
    out = np.fft.irfft(spectrum, n)
    return (out / (np.max(np.abs(out)) + 1e-9) * 0.3).astype(np.float32)


def sung_note(midi: float) -> np.ndarray:
    """A note with its fundamental in it, not only its formants.

    ``voice_like`` runs a sawtooth through band-passes at 730, 1090 and
    2440 Hz, which leaves nothing at the note's own pitch. Measured: with a
    bass part singing at 98 Hz, the mix's 0-250 Hz band was still exactly
    0.0000, and a high-pass over the whole mix changed nothing the fingerprint
    could see. A real voice has a strong first partial, so adding one is both
    truer to the material and what gives the bottom band something to notice.

    Done here rather than in ``voice_like``, which around a hundred other tests
    depend on the exact output of.
    """
    hz = float(midi_to_hz(midi))
    tone = voice_like(hz, NOTE_SECONDS, sr=SR)
    t = np.arange(len(tone)) / SR
    # The same short taper voice_like applies, so the sum cannot click.
    env = np.minimum(1.0, np.minimum(t, NOTE_SECONDS - t) * 40)
    return (tone + 0.45 * np.sin(2.0 * np.pi * hz * t) * env).astype(np.float32)


def part_audio(pitches, part_index: int) -> np.ndarray:
    pieces: list[np.ndarray] = []
    for i, pitch in enumerate(pitches):
        pieces.append(consonant(1000 * part_index + i))
        pieces.append(sung_note(pitch))
    return np.concatenate(pieces)


def build(tmp_path):
    studio = make(tmp_path)
    for index, pitches in enumerate(PARTS):
        add_audio(studio, part_audio(pitches, index), track_index=index)
    return studio


def fingerprint(audio: np.ndarray, sample_rate: int) -> dict:
    """Per-block loudness, and how each block's energy is spread across bands.

    The band shares are normalised within their own block, so level and colour
    are described separately: a gain change moves ``loudness`` and leaves
    ``bands`` alone, while a filter change does the reverse. That separation is
    what makes a failure legible instead of merely red.
    """
    mono = audio.mean(axis=1) if audio.ndim > 1 else np.asarray(audio)
    step = max(1, int(BLOCK_SECONDS * sample_rate))
    blocks = len(mono) // step
    loudness, bands = [], []

    freqs = np.fft.rfftfreq(step, 1.0 / sample_rate)
    edges = list(BAND_EDGES_HZ) + [float(sample_rate) / 2.0 + 1.0]
    masks = [
        (freqs >= edges[i]) & (freqs < edges[i + 1]) for i in range(len(edges) - 1)
    ]
    window = np.hanning(step)

    for i in range(blocks):
        block = mono[i * step:(i + 1) * step]
        loudness.append(float(np.sqrt(np.mean(np.square(block)))))

        power = np.square(np.abs(np.fft.rfft(block * window)))
        total = float(np.sum(power))
        if total <= 1e-12:
            bands.append([0.0] * len(masks))
            continue
        bands.append([float(np.sum(power[m]) / total) for m in masks])

    return {
        "sample_rate": int(sample_rate),
        "block_seconds": BLOCK_SECONDS,
        "band_edges_hz": list(BAND_EDGES_HZ),
        "blocks": blocks,
        "loudness": [round(v, 6) for v in loudness],
        "bands": [[round(v, 5) for v in row] for row in bands],
    }


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    studio = build(tmp_path_factory.mktemp("golden"))
    result = Renderer(studio.session).render(RenderRequest(tail_seconds=0.25))
    yield fingerprint(result.audio, result.sample_rate)
    studio.engine.close()


# --------------------------------------------------------------------------
def test_the_mix_still_sounds_the_same(rendered):
    if os.environ.get("ACAPELLA_REGEN_GOLDEN") or not GOLDEN.exists():
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(rendered, indent=1), encoding="utf-8")
        pytest.skip(f"wrote a fresh fingerprint to {GOLDEN.name} -- read the diff")

    stored = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert stored["sample_rate"] == rendered["sample_rate"]
    assert stored["blocks"] == rendered["blocks"], "the mix changed length"

    was = np.asarray(stored["loudness"], dtype=float)
    now = np.asarray(rendered["loudness"], dtype=float)
    scale = max(float(np.max(was)), 1e-9)
    drift = np.abs(now - was) / scale
    worst = int(np.argmax(drift))
    assert drift[worst] < LOUDNESS_TOLERANCE, (
        f"the mix got louder or quieter around "
        f"{worst * BLOCK_SECONDS:.1f}s: {was[worst]:.4f} -> {now[worst]:.4f}"
    )


def test_the_mix_still_has_the_same_colour(rendered):
    if not GOLDEN.exists():
        pytest.skip("no fingerprint committed yet")
    stored = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert stored.get("band_edges_hz") == list(BAND_EDGES_HZ), (
        "the fingerprint was written with different bands; regenerate it"
    )

    was = np.asarray(stored["bands"], dtype=float)
    now = np.asarray(rendered["bands"], dtype=float)
    size = min(len(was), len(now))
    # Only where there is actually sound: a silent block has no colour.
    loud = np.asarray(stored["loudness"], dtype=float)[:size]
    audible = loud > float(np.max(loud)) * 0.05
    if not np.any(audible):
        pytest.skip("nothing audible to compare")

    drift = np.abs(now[:size] - was[:size])[audible]
    worst = float(np.max(drift))
    where = int(np.argmax(np.max(drift, axis=1)))
    band = int(np.argmax(drift[where]))
    assert worst < BAND_TOLERANCE, (
        f"the mix changed colour: band {band} "
        f"({BAND_EDGES_HZ[band]:.0f} Hz and up) moved by {worst:.3f} of the "
        f"block's energy around {where * BLOCK_SECONDS:.1f}s -- something in "
        f"the chain is filtering differently"
    )


def test_the_fingerprint_is_not_trivially_empty(rendered):
    """A golden test that matches silence against silence proves nothing.

    The first version of this only asked whether *some* block had sound in it,
    and happily blessed a reference that was 69% zeros -- the fixture sang for
    1.6 s into a song four seconds long. Most of it has to be signal, or the
    comparison is only watching the quiet part.
    """
    loudness = np.asarray(rendered["loudness"], dtype=float)
    assert rendered["blocks"] > 20
    assert float(np.max(loudness)) > 0.01

    audible = float(np.mean(loudness > np.max(loudness) * 0.05))
    assert audible > 0.6, (
        f"only {audible:.0%} of the reference has any sound in it, so the rest "
        f"cannot notice a change"
    )
