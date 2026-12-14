"""The new built-in effects (voxfx), the knob rack, and the sampler's window and hooks."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.core.model import FxChain, FxSlot  # noqa: E402
from acapella.fx import builtins as bi  # noqa: E402
from acapella.fx.chain import apply_chain  # noqa: E402

SR = 48000
NEW = ("ensemble", "flanger", "saturator", "harmonizer", "vocoder", "space_reverb")


def _voice(seconds=1.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 196 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t))).astype(np.float32)


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


def test_new_effects_are_registered_in_their_type():
    cats = {k: bi.get(k).category for k in NEW}
    assert cats == {"ensemble": "Modulation", "flanger": "Modulation", "saturator": "Colour",
                    "harmonizer": "Pitch", "vocoder": "Pitch", "space_reverb": "Space"}
    grouped = bi.by_category()
    for key, cat in cats.items():
        assert key in [s.key for s in grouped[cat]]
    assert bi.get("vocoder").accepts_sidechain


@pytest.mark.parametrize("key", NEW)
def test_each_effect_sounds_is_finite_and_blocks_agree(key):
    x = _voice()
    spec = bi.get(key)
    proc = spec.factory(spec.sanitise({}))
    whole = np.asarray(proc.process(x, SR))
    assert whole.shape == x.shape and np.isfinite(whole).all()
    assert np.sqrt(np.mean(whole ** 2)) > 0.01
    assert not np.allclose(whole, x, atol=1e-4)             # it does something
    # Automation with flat curves is the same as no automation (state carried per block).
    flat = {p.key: ([0.0, 10.0], [float(p.default)] * 2) for p in spec.params if not p.choices}
    np.testing.assert_allclose(proc.process_automated(x, SR, flat, 0.0), whole, atol=1e-6)


def test_automation_moves_a_parameter():
    x = _voice(2.0)
    spec = bi.get("saturator")
    proc = spec.factory(spec.sanitise({"drive_db": 0.0}))
    still = np.asarray(proc.process(x, SR))
    moving = np.asarray(proc.process_automated(x, SR, {"drive_db": ([0.0, 1.0, 1.5], [0.0, 0.0, 36.0])}, 0.0))
    early, late = slice(0, SR // 4), slice(-SR // 4, None)
    assert np.allclose(moving[early], still[early], atol=1e-3)
    assert not np.allclose(moving[late], still[late], atol=1e-2)


def test_the_vocoder_follows_its_keying_track():
    x = _voice()
    chain = FxChain(slots=[FxSlot(kind="builtin", name="vocoder", params={"sidechain": "synth"})])
    t = np.arange(x.size) / SR
    a = np.sign(np.sin(2 * np.pi * 110 * t)).astype(np.float32) * 0.3
    b = np.sign(np.sin(2 * np.pi * 330 * t)).astype(np.float32) * 0.3
    ya = apply_chain(x, SR, chain, sidechain={"synth": a[:, None]})
    yb = apply_chain(x, SR, chain, sidechain={"synth": b[:, None]})
    assert np.sqrt(np.mean(np.square(ya))) > 0.005
    assert not np.allclose(ya, yb, atol=1e-3)


def test_reverb_presets_differ_and_set_their_knobs():
    x = np.zeros(SR * 3, np.float32)
    x[100] = 1.0
    tails = {}
    for preset in ("Room", "Hall", "Plate"):
        params = {"preset": preset, **bi.preset_values("space_reverb", "preset", preset), "mix": 1.0}
        y = np.asarray(bi.get("space_reverb").factory(bi.get("space_reverb").sanitise(params)).process(x, SR))
        e = np.cumsum(y[::-1] ** 2)[::-1]
        tails[preset] = np.argmax(e < e[0] * 1e-3) / SR          # -30 dB decay time
    assert tails["Room"] < tails["Plate"] < tails["Hall"]
    assert bi.preset_values("space_reverb", "preset", "Room")["decay_s"] == pytest.approx(0.7)


def test_the_rack_shows_knobs_choices_and_a_picture(qt_app):
    from acapella.ui.fx_rack import SlotWidget
    from acapella.ui.knobs import ChoiceStrip, EffectPicture, Knob

    slot = FxSlot(kind="builtin", name="space_reverb")
    w = SlotWidget(slot)
    assert isinstance(w.controls["decay_s"], Knob) and isinstance(w.choices["preset"], ChoiceStrip)
    assert isinstance(w.picture, EffectPicture)
    changed = []
    w.changed.connect(lambda: changed.append(1))
    w.choices["preset"].buttons["Room"].click()
    assert slot.params["preset"] == "Room" and slot.params["decay_s"] == pytest.approx(0.7)
    assert w.controls["decay_s"].value() == pytest.approx(0.7) and changed
    w.controls["mix"]._change(0.5)
    assert slot.params["mix"] == pytest.approx(0.5)
    w.grab()                                               # paints without error
    for key in ("compressor", "saturator", "ensemble", "vocoder", "harmonizer", "delay"):
        SlotWidget(FxSlot(kind="builtin", name=key)).grab()


def test_knob_keeps_the_slider_api(qt_app):
    from acapella.ui.knobs import Knob

    k = Knob("Freq", 20, 20000, 1000, "Hz", 0, log=True)
    seen = []
    k.valueChanged.connect(seen.append)
    assert k.value() == pytest.approx(1000) and k.text() == "1 kHz"
    k.set_value(50000)
    assert k.value() == 20000 and not seen
    k.mouseDoubleClickEvent(None)
    assert k.value() == pytest.approx(1000) and seen


def test_the_sampler_window_edits_and_opens_from_the_track(tmp_path, qt_app):
    from acapella.ui.sampler_editor import SamplerEditor
    from tests.test_clip_edit import add_audio, make
    from tests.test_sampler_instrument import _chops

    studio = make(tmp_path)
    _take, clip = add_audio(studio, _chops(), track_index=0)
    track = studio.send_to_sampler(clip.id, mode="slice")
    opened = []
    studio.sampler_editor_opener = opened.append
    assert studio.open_plugin_window(track.id) == "" and opened == [track.id]
    ed = SamplerEditor(studio, track.id)
    assert ed.view.audio.size > 0 and len(ed.view.settings.slices) == 4
    assert ed.pads[0].isEnabled() and "Slice 1" in ed.pads[0].text() and not ed.pads[4].isEnabled()
    ed._select_slice(1)
    ed.reverse.setChecked(True)
    st = studio.project.track_by_id(track.id).instrument.sampler
    assert st.slices[1].reverse
    before = st.slices[1].start
    ed._move_cut(1, before + 0.02)
    st = studio.project.track_by_id(track.id).instrument.sampler
    assert st.slices[1].start == pytest.approx(before + 0.02) and st.slices[0].end == pytest.approx(before + 0.02)
    ed._knob("release", "env", 0.4)
    ed._commit()
    assert studio.project.track_by_id(track.id).instrument.sampler.release == pytest.approx(0.4)
    ed.mode.buttons["classic"].click()
    assert studio.project.track_by_id(track.id).instrument.sampler.mode == "classic"
    assert ed.classic_row.isVisibleTo(ed) and "C4" in ed.pads[0].text()
    ed.grab()
    ed.close()
    studio.shutdown()


def test_picker_loads_a_sound_file_into_a_sampler(tmp_path, qt_app):
    import soundfile as sf

    from acapella.ui.instrument_picker import InstrumentPicker
    from tests.test_clip_edit import make
    from tests.test_sampler_instrument import _chops

    studio = make(tmp_path)
    wav = tmp_path / "chop.wav"
    sf.write(str(wav), _chops(), SR)
    picker = InstrumentPicker(studio, None)
    picker.sampler_path = str(wav)
    picker.sampler.setChecked(True)
    picker.sampler_mode.setCurrentIndex(picker.sampler_mode.findData("slice"))
    picker._accept()
    assert picker.track_id and studio.is_sampler(picker.track_id)
    assert len(studio.sampler_pads(picker.track_id)) == 4
    studio.shutdown()


def test_sampler_pads_page_select_and_show_the_mode(tmp_path, qt_app):
    """25 slices: banks reach all of them; a pad click selects its slice (outlined)."""
    from acapella.core.model import SamplerSlice
    from acapella.ui.sampler_editor import SamplerEditor
    from tests.test_clip_edit import add_audio, make
    from tests.test_sampler_instrument import _chops

    studio = make(tmp_path)
    _take, clip = add_audio(studio, _chops(), track_index=0)
    track = studio.send_to_sampler(clip.id, mode="slice")
    st = studio.project.track_by_id(track.id).instrument.sampler
    st.slices = [SamplerSlice(i * 0.05, i * 0.05 + 0.05) for i in range(25)]
    ed = SamplerEditor(studio, track.id)
    assert ed.bank.isVisibleTo(ed) and ed.bank.buttons["17-32"].isVisibleTo(ed)
    assert not ed.bank.buttons["33-48"].isVisibleTo(ed)
    ed.bank.buttons["17-32"].click()
    assert "Slice 17" in ed.pads[0].text() and "Slice 25" in ed.pads[8].text() and not ed.pads[9].isEnabled()
    ed._pad(8)
    assert ed.view.selected == 24 and "ACCENT" not in ed.pads[8].styleSheet()
    assert "2px" in ed.pads[8].styleSheet() and "2px" not in ed.pads[7].styleSheet()
    assert ed.mode.buttons["slice"].isChecked() and not ed.mode.buttons["classic"].isChecked()
    assert "checked" in ed.mode.buttons["slice"].styleSheet()
    ed.close()
    studio.shutdown()


def test_slices_start_on_the_first_sound_not_the_silence_before_it():
    from acapella.dsp import sampler
    from tests.test_sampler_instrument import _chops

    audio = np.concatenate([np.zeros(SR, np.float32), _chops()])
    spans = sampler.slices_on_onsets(audio, SR)
    assert spans[0][0] == pytest.approx(1.05, abs=0.03) and len(spans) == 4
