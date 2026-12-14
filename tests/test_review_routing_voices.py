"""Bus-to-bus routing in the classic renderer and the mixer, and parts that share a
name on their way through the AI voice."""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.model import Note  # noqa: E402
from acapella.dsp.render import RenderRequest  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _db(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _studio_with_a_part(tmp_path):
    """Every voice part muted and one synth part playing: a known, audible source."""
    studio = make(tmp_path)
    for t in studio.project.tracks:
        t.mute = True
    track = studio.add_instrument_track("Keys", preset="organ")
    studio.project.part_for_track(track).notes = [Note(start_beat=0.0, end_beat=2.0, pitch=60, velocity=100)]
    studio.project.settings.guide_tones_enabled = False
    studio.renderer.invalidate()
    return studio, track


def _render(studio):
    return studio.renderer.render(RenderRequest())


# ---------------------------------------------------------------- the renderer
def test_a_bus_into_a_bus_into_the_master_sums_like_direct_routing(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    dry = _render(studio).audio
    assert np.max(np.abs(dry)) > 0.01
    a, b = studio.add_bus("A"), studio.add_bus("B")
    a.gain_db, b.gain_db = -6.0, -3.0
    track.output, a.output = a.id, b.id
    result = _render(studio)
    np.testing.assert_allclose(result.audio, dry * _db(-9.0), atol=1e-6)
    assert not result.warnings
    # The same as the part straight into B with A's gain on B.
    track.output, b.gain_db = b.id, -9.0
    np.testing.assert_allclose(_render(studio).audio, result.audio, atol=1e-6)


def test_bus_order_does_not_depend_on_the_list(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    dry = _render(studio).audio
    b, a = studio.add_bus("B"), studio.add_bus("A")         # the target listed first
    a.gain_db = -6.0
    track.output, a.output = a.id, b.id
    np.testing.assert_allclose(_render(studio).audio, dry * _db(-6.0), atol=1e-6)


def test_a_send_into_a_bus_that_feeds_a_bus(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    dry = _render(studio).audio
    ret, b = studio.add_return("Empty"), studio.add_bus("B")
    b.gain_db = -6.0
    ret.output = b.id
    studio.set_send(track.id, ret.id, level_db=0.0)
    np.testing.assert_allclose(_render(studio).audio, dry * (1.0 + _db(-6.0)), atol=1e-6)


def test_a_loop_plays_to_the_master_with_a_warning(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    dry = _render(studio).audio
    a, b = studio.add_bus("Choir A"), studio.add_bus("Choir B")
    a.gain_db = -6.0
    track.output, a.output, b.output = a.id, b.id, a.id
    result = _render(studio)
    np.testing.assert_allclose(result.audio, dry * _db(-6.0), atol=1e-6)
    loops = [w for w in result.warnings if "loop" in w]
    assert len(loops) == 1 and "Choir A" in loops[0] and "Choir B" in loops[0]


def test_a_bus_into_itself_plays_to_the_master_with_a_warning(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    dry = _render(studio).audio
    a = studio.add_bus("Self")
    track.output, a.output = a.id, a.id
    result = _render(studio)
    np.testing.assert_allclose(result.audio, dry, atol=1e-6)
    assert any("loop" in w and "Self" in w for w in result.warnings)


def test_changing_a_route_or_an_upstream_bus_renders_again(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    dry = _render(studio).audio
    a, b = studio.add_bus("A"), studio.add_bus("B")
    b.gain_db = -12.0
    track.output = a.id
    np.testing.assert_allclose(_render(studio).audio, dry, atol=1e-6)
    # No invalidate between renders: the stage keys alone must see each change.
    a.output = b.id
    np.testing.assert_allclose(_render(studio).audio, dry * _db(-12.0), atol=1e-6)
    a.gain_db = -6.0
    np.testing.assert_allclose(_render(studio).audio, dry * _db(-18.0), atol=1e-6)
    a.output = "master"
    np.testing.assert_allclose(_render(studio).audio, dry * _db(-6.0), atol=1e-6)


def test_a_bus_feeding_a_bus_is_a_stem_inside(tmp_path):
    studio, track = _studio_with_a_part(tmp_path)
    a, b = studio.add_bus("A"), studio.add_bus("B")
    track.output, a.output = a.id, b.id
    groups = studio.renderer.render(RenderRequest(for_export=True)).stem_groups
    assert groups["A"] == "inside" and groups["B"] == "bus"


# ---------------------------------------------------------------- the mixer
@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(["test"])


@pytest.fixture()
def studio(qapp):
    from acapella.core.studio import Studio

    return Studio()


def _choices(strip) -> list:
    return [strip.output.itemData(i) for i in range(strip.output.count())]


def test_bus_strips_offer_only_outputs_without_a_loop(studio, qapp):
    from acapella.ui.mixer import ChannelStrip

    a, b, c = studio.add_bus("A"), studio.add_bus("B"), studio.add_bus("C")
    b.output = a.id                                     # B -> A
    strip = ChannelStrip(studio, "bus", a.id)
    assert not strip.output.isHidden()
    assert _choices(strip) == ["master", c.id]          # not itself, not B (B leads back here)
    assert _choices(ChannelStrip(studio, "bus", b.id)) == ["master", a.id, c.id]


def test_set_output_refuses_a_loop(studio, qapp):
    from acapella.ui.mixer import ChannelStrip

    a, b = studio.add_bus("A"), studio.add_bus("B")
    strip = ChannelStrip(studio, "bus", a.id)
    b.output = a.id                                     # changed after the list was made
    strip._loading = True
    strip.output.addItem("B", b.id)
    strip.output.setCurrentIndex(strip.output.count() - 1)
    strip._loading = False
    strip._set_output(strip.output.currentIndex())
    assert a.output == "master"
    # A route without a loop is still taken.
    c = studio.add_bus("C")
    strip.refresh()
    strip.output.setCurrentIndex(strip.output.findData(c.id))
    assert a.output == c.id


# ---------------------------------------------------------------- AI voice
def _voice_cli_function(name: str):
    """One function from ai/core/voice_cli.py, without importing the AI side."""
    source = (ROOT / "ai" / "core" / "voice_cli.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace: dict = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "voice_cli", "exec"), namespace)
    return namespace[name]


def test_two_parts_with_one_name_get_their_own_files():
    name = _voice_cli_function("part_wav_name")
    safe = lambda s: "".join(c if c.isalnum() or c in " -_()" else "_" for c in s).strip()  # noqa: E731
    files = [name(k, "Tenor", safe) for k in range(2)]
    assert files == ["01 Tenor.wav", "02 Tenor.wav"]
    assert name(0, "", safe) == "01 part.wav"


def test_two_sung_parts_with_one_name_land_on_their_own_tracks(tmp_path):
    from acapella.core.ai_voice import apply_sung
    from acapella.core.from_recording import EngineRun
    from acapella.core.model import PartRole
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    studio = Studio(Session.new("Sing"))
    studio.save_project(tmp_path / "Sing")
    first = studio.add_track("Tenor", PartRole.TENOR)
    second = studio.add_track("Tenor", PartRole.TENOR)
    assert first.part_id != second.part_id
    out = tmp_path / "out"
    out.mkdir()
    sf.write(str(out / "01 Tenor.wav"), np.zeros(4800, dtype=np.float32), 48000)
    sf.write(str(out / "02 Tenor.wav"), np.zeros(9600, dtype=np.float32), 48000)
    job = {"voice": "v", "parts": [{"name": "Tenor", "part_id": first.part_id, "notes": []},
                                   {"name": "Tenor", "part_id": second.part_id, "notes": []}]}
    # Results in the opposite order: only the part id can put them right.
    result = {"job": job, "parts": [
        {"name": "Tenor", "file": "02 Tenor.wav", "part_id": second.part_id},
        {"name": "Tenor", "file": "01 Tenor.wav", "part_id": first.part_id},
    ]}
    apply_sung(studio, EngineRun(result, out, []))
    length = {t.track_id: round(t.duration, 2) for t in studio.project.takes}
    assert length == {first.id: 0.1, second.id: 0.2}


def test_pronunciations_are_kept_per_part_id(monkeypatch):
    from acapella.core import ai_voice as AV
    from acapella.core import claude_tasks as CT

    answers = iter([{"phonemes": {"0": "M EH1"}}, {"phonemes": {"0": "L AA1"}}])
    monkeypatch.setattr(CT, "phoneme_set", lambda: ["M", "EH1", "L", "AA1"])
    monkeypatch.setattr(CT, "ask", lambda *a, **k: json.dumps(next(answers)))
    sounds = CT.lyric_phonemes([{"part_id": "a", "name": "Tenor", "syllables": ["may"]},
                                {"part_id": "b", "name": "Tenor", "syllables": ["la"]}], prefs=None)
    assert sounds == {"a": {0: "M EH1"}, "b": {0: "L AA1"}}
    job = {"parts": [{"name": "Tenor", "part_id": "a", "notes": [[0.0, 1.0, 60, "may"]]},
                     {"name": "Tenor", "part_id": "b", "notes": [[0.0, 1.0, 62, "la"]]}]}
    AV.apply_phonemes(job, sounds)
    assert [p["notes"][0][4] for p in job["parts"]] == ["M EH1", "L AA1"]
    # An answer keyed by name, the old way, still lands.
    old = {"parts": [{"name": "Lead", "part_id": "x", "notes": [[0.0, 1.0, 60, "la"]]}]}
    AV.apply_phonemes(old, {"Lead": {0: "L AA1"}})
    assert old["parts"][0]["notes"][0][4] == "L AA1"
