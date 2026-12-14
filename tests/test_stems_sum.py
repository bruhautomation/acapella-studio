"""Exported stems add up to the exported mix: a stem per track that goes to the master,
one per bus and return (the reverb return's wet sound included), instrument tracks
that make sound; tracks routed into a bus are kept aside ("Inside buses") so nothing
is counted twice; master effects that change the sound get a difference stem."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from tests.test_clip_edit import make  # noqa: E402


def song(tmp_path):
    studio = make(tmp_path)
    master = studio.project.master
    master.normalise_on_export = False
    master.fx.slots.clear()
    master.gain_db = -3.0
    keys = studio.add_instrument_track("Keys", preset="organ")          # no take, makes sound
    part = studio.project.part_for_track(keys)
    studio.replace_score_span(part.id, 0, 8, [(0, 2, 60, 100), (2, 4, 64, 100)])
    pad = studio.add_instrument_track("Pad", preset="pad")
    studio.replace_score_span(studio.project.part_for_track(pad).id, 0, 8, [(0, 4, 55, 90)])
    verb = studio.add_return("Reverb")
    studio.set_send(keys.id, verb.id, level_db=-3.0)                    # its wet sound: the return's stem
    choir = studio.add_bus("Choir")
    pad.output = choir.id                                                # inside the Choir bus
    return studio, verb, choir, keys, [keys, pad]


def files(folder):
    top = {p.stem: p for p in Path(folder).glob("*.wav")}
    inside = {p.stem: p for p in (Path(folder) / "Inside buses").glob("*.wav")}
    return top, inside


def peak_db(x):
    return 20 * np.log10(max(1e-12, float(np.max(np.abs(x)))))


def test_the_stems_sum_to_the_mix(tmp_path):
    studio, verb, choir, keys, voices = song(tmp_path)
    mix_path = tmp_path / "mix.wav"
    studio.export_mix(mix_path, subtype="FLOAT")
    mix, sr = sf.read(str(mix_path), dtype="float32", always_2d=True)
    out = tmp_path / "stems"
    studio.export_stems(out, subtype="FLOAT")
    top, inside = files(out)
    assert verb.name in top and np.any(sf.read(str(top[verb.name]), dtype="float32")[0])     # the reverb return
    assert choir.name in top and "Keys" in top                          # the bus, the instrument
    assert voices[1].name in inside and voices[1].name not in top       # aside, not counted twice
    assert "Master effects" not in top                                  # nothing left over
    total = np.zeros_like(mix)
    for path in top.values():
        audio, _ = sf.read(str(path), dtype="float32", always_2d=True)
        n = min(len(total), len(audio))
        total[:n] += audio[:n]
    assert peak_db(total - mix) - peak_db(mix) < -60.0
    studio.shutdown()


def test_master_effects_get_a_difference_stem(tmp_path):
    from acapella.core.model import FxSlot

    studio, verb, choir, keys, voices = song(tmp_path)
    studio.project.master.fx.slots.append(
        FxSlot(kind="builtin", name="compressor", params={"threshold_db": -30.0, "ratio": 8.0}))
    studio.renderer.invalidate()
    mix_path = tmp_path / "mix.wav"
    studio.export_mix(mix_path, subtype="FLOAT")
    mix, _ = sf.read(str(mix_path), dtype="float32", always_2d=True)
    out = tmp_path / "stems"
    studio.export_stems(out, subtype="FLOAT")
    top, _inside = files(out)
    assert "Master effects" in top
    total = sum(sf.read(str(p), dtype="float32", always_2d=True)[0][:len(mix)] for p in top.values())
    assert peak_db(total - mix) - peak_db(mix) < -60.0
    studio.shutdown()
