"""Vocal tools: align a take to another, one-click doubles, breaths found and turned down.
(Measured on real choir recordings in engine/vocal_tools_eval; these are the fast checks.)"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from tests.test_clip_edit import SR, add_audio, make  # noqa: E402
from tests.test_render import sing_part  # noqa: E402


def first_onset(audio, threshold=0.02):
    hits = np.flatnonzero(np.abs(audio) > threshold)
    return hits[0] / SR if hits.size else None


def two_takes(tmp_path, delay=0.08):
    studio = make(tmp_path)
    sung = sing_part(0, 0.0)
    _t, lead = add_audio(studio, sung, track_index=0, name="Lead")
    late = np.concatenate([np.zeros(int(SR * delay), np.float32), sung])
    _t2, double = add_audio(studio, late, track_index=1, name="Late")
    return studio, lead, double


def test_a_late_take_is_aligned_to_the_reference(tmp_path):
    studio, lead, late = two_takes(tmp_path)
    before = first_onset(studio.renderer.clip_audio(late)) - first_onset(studio.renderer.clip_audio(lead))
    assert abs(before - 0.08) < 0.01
    assert studio.align_clips([late.id], lead.id) == 1
    late = studio.project.clip_by_id(late.id)
    assert late.align_anchors and late.align_reference == lead.id
    after = first_onset(studio.renderer.clip_audio(late)) - first_onset(studio.renderer.clip_audio(lead))
    assert abs(after) < 0.02, after                      # onsets land together
    # Half strength: half way.
    studio.set_align_strength(late.id, 0.5)
    half = first_onset(studio.renderer.clip_audio(studio.project.clip_by_id(late.id))) \
        - first_onset(studio.renderer.clip_audio(lead))
    assert 0.02 < half < 0.06, half
    assert studio.session.undo() and studio.session.undo()     # one undo step each
    assert not studio.project.clip_by_id(late.id).align_anchors
    studio.shutdown()


def test_one_click_doubles(tmp_path):
    studio, lead, _late = two_takes(tmp_path)
    track = studio.project.track_by_id(lead.track_id)
    before = len(studio.project.tracks)
    double = studio.add_double(track.id)
    assert double is not None and double.name == f"{track.name} double"
    twins = studio.project.clips_on(double.id)
    assert len(twins) == len(studio.project.clips_on(track.id))
    twin = twins[0]
    tm = studio.project.score.tempo_map
    delay = tm.beat_to_time(twin.start_beat) - tm.beat_to_time(lead.start_beat)
    assert abs(delay - 0.022) < 1e-6
    assert twin.correction.formant_shift > 0.1
    detunes = {round(e.pitch, 3) for e in twin.note_edits.values()}
    assert detunes and all(abs(abs(d) - 0.07) < 1e-6 for d in detunes)
    assert double.pan != track.pan and double.gain_db == track.gain_db - 3.0
    assert studio.renderer.clip_audio(twin).size > 0
    assert studio.session.undo() and len(studio.project.tracks) == before   # one step
    # From another take of the part, aligned to this one.
    other, _c = add_audio(studio, np.concatenate([np.zeros(int(SR * 0.06), np.float32), sing_part(0, 0.0)]),
                          track_index=0, clip=False, name="Take 2")
    double = studio.add_double(track.id, mode="take", take_id=other.id, clip_ids=[lead.id])
    twin = studio.project.clips_on(double.id)[0]
    assert twin.take_id == other.id and twin.align_anchors and twin.align_reference == lead.id
    gap = first_onset(studio.renderer.clip_audio(twin)) - first_onset(studio.renderer.clip_audio(lead))
    assert abs(gap) < 0.02
    studio.shutdown()


def breathy_take():
    """Two sung notes with an in-breath (band-limited noise, ~35 dB down) between."""
    sung = sing_part(0, 0.0)
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1, int(SR * 0.35)).astype(np.float32)
    import scipy.signal as ss

    b, a = ss.butter(4, [1500 / (SR / 2), 7000 / (SR / 2)], btype="band")
    breath = ss.lfilter(b, a, noise).astype(np.float32)
    breath *= np.hanning(breath.size).astype(np.float32)
    breath *= 0.4 * float(np.max(np.abs(sung))) * 10 ** (-30 / 20) / float(np.max(np.abs(breath)))
    gap = np.zeros(int(SR * 0.1), np.float32)
    take = np.concatenate([sung[: int(SR * 1.0)], gap, breath, gap[:int(SR * 0.05)], sung[int(SR * 1.0):]])
    # A real take has a room under it (a breath is judged against that floor).
    take += rng.normal(0, 10 ** (-70 / 20), take.size).astype(np.float32)
    return take, 1.1


def test_breaths_are_found_and_turned_down(tmp_path):
    studio = make(tmp_path)
    audio, at = breathy_take()
    _t, clip = add_audio(studio, audio, track_index=0)
    found = studio.find_breaths(clip.id)
    assert len(found) == 1 and abs(found[0].start - at) < 0.1 and found[0].end - found[0].start > 0.15
    mid = slice(int((at + 0.12) * SR), int((at + 0.22) * SR))
    loud = float(np.max(np.abs(studio.renderer.clip_audio(clip)[mid])))
    assert studio.set_breath_gain(clip.id, -100.0) == 1                  # removed
    gone = float(np.max(np.abs(studio.renderer.clip_audio(studio.project.clip_by_id(clip.id))[mid])))
    assert loud > 1e-4 and gone < loud * 1e-3
    studio.set_breath_gain(clip.id, -8.0)                                 # "breaths -8 dB"
    down = float(np.max(np.abs(studio.renderer.clip_audio(studio.project.clip_by_id(clip.id))[mid])))
    assert abs(20 * np.log10(down / loud) + 8.0) < 0.5
    studio.set_breath_gain(clip.id, 0.0)                                  # back as recorded
    assert not studio.project.clip_by_id(clip.id).breath_edits
    assert studio.session.undo()
    assert studio.project.clip_by_id(clip.id).breath_edits                # undoable
    studio.shutdown()


def test_the_vocal_tools_menu(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMenu

    from acapella.ui.arrangement import ArrangementView

    QApplication.instance() or QApplication(["test"])
    studio, lead, late = two_takes(tmp_path)
    view = ArrangementView(studio)
    lanes = view.lanes
    menu = QMenu()
    lanes._vocal_tools_menu(menu, late, [late.id])
    tools = menu.actions()[0].menu()
    titles = [a.text() for a in tools.actions() if a.text()]
    assert "Align to" in titles and "Double (ADT)" in titles and any(t.startswith("Breaths") for t in titles)
    align = next(a.menu() for a in tools.actions() if a.text() == "Align to")
    targets = [a.text() for a in align.actions()]
    assert any(lead.name in t for t in targets)                   # the overlapping take is offered
    lanes._align([late.id], lead.id)
    assert studio.project.clip_by_id(late.id).align_anchors
    lanes._breaths(late.id, None)                                  # find: markers can be drawn
    view.resize(1200, 600)
    view.show()
    view.grab()
    view.close()
    studio.shutdown()
