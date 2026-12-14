"""The 2026-09-23 review: the controller's share.

Every test here failed before its fix. Two shapes recur and both are the kind
this codebase keeps producing, so each is asserted on the thing itself rather
than on "something happened":

* **A message nobody ever reads.** A warning written into a list that the next
  background render replaces is not a warning. These tests drive the render and
  then look.
* **An undo step that leaves a state the gesture cannot produce.** Counting
  steps is not enough -- the tests press Ctrl+Z and look at what comes back.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.devices import DeviceInfo  # noqa: E402
from acapella.core.model import (  # noqa: E402
    Marker, PitchMode, QuantizeMode, WorkStatus,
)
from acapella.core.session import UNDO_LIMIT  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp.render import RenderRequest  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_beat_studio import SR as BEAT_SR, beatboxed, record_into  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import SR, sing_part  # noqa: E402
from tests.test_review_fixes import capture, context_for, result_for  # noqa: E402


@pytest.fixture
def studio(tmp_path):
    made = make(tmp_path)
    yield made
    made.engine.close()


def steps(studio) -> int:
    return len(studio.session._undo)


def mutes(studio, track_id) -> list:
    return [(c.name, c.mute) for c in studio.project.clips_on(track_id)]


# ==========================================================================
# F2 / F26  A warning from the recording path is wiped by the render that
#           finishing a take always queues
# ==========================================================================
def finish_a_take(studio, track, *, level=0.3, section=None, seconds=2.0):
    """Hand the studio a finished capture through finish_recording, as Stop does."""
    frames = int(SR * seconds)
    path = capture(studio, np.full(frames, level, np.float32))
    context = context_for(
        [track], path,
        section_id=section.id if section is not None else "",
        record_beat=section.start_beat if section is not None else 0.0,
        start_beat=section.start_beat if section is not None else 0.0,
        previous_status=(
            {(section.id, track.id): studio.project.status_of(section.id, track.id).status}
            if section is not None else {}
        ),
    )
    studio._recording_context = context
    studio.engine.stop_record = lambda: result_for(path, frames)
    return studio.finish_recording()


def test_a_take_off_the_wrong_input_still_says_so_after_the_render(studio):
    """The render that finish_recording queues used to replace the whole list."""
    track = studio.project.tracks[0]
    studio.set_track_input(track.id, 3)          # an input the capture has not got
    heard = []
    studio.subscribe(lambda event: heard.append(event))

    finish_a_take(studio, track, section=studio.project.ordered_sections()[0])
    said = [m for m in studio.messages if "input 4" in m]
    assert said, f"the clamp should be reported; messages={studio.messages}"
    assert "warning" in heard, "the window needs telling without waiting for a render"

    studio.wait_for_render()
    assert said[0] in studio.render_state.warnings, (
        "the background render replaced the warning the take had just raised"
    )


def test_a_message_is_dropped_once_something_has_shown_it(studio):
    studio.note_message("autosave failed: disk full")
    assert studio.take_messages() == ["autosave failed: disk full"]
    assert studio.take_messages() == [], "asked once, not again"
    assert studio.render_state.warnings == [], "and off the status label too"


def test_an_autosave_failure_survives_the_next_render(studio):
    studio.session.save = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
    studio._autosave_due = 0.0
    studio.session._dirty = True
    assert studio.autosave_if_due(force=True) is False
    studio.request_render("after the failure")
    studio.wait_for_render()
    assert any("disk full" in w for w in studio.render_state.warnings)


# ==========================================================================
# F3  Changing a part's input never reopened the stream
# ==========================================================================
def scarlett(inputs: int = 2) -> DeviceInfo:
    return DeviceInfo(index=0, name="Scarlett 2i2 USB", host_api="ASIO",
                      max_input_channels=inputs, max_output_channels=2,
                      default_samplerate=48000.0, low_input_latency=0.003,
                      low_output_latency=0.003)


def running_stream(studio, channels: int) -> list:
    """Pretend the stream is open with ``channels`` inputs; record reopen requests."""
    studio.engine.configure(scarlett(), scarlett(), sample_rate=SR, block_size=256,
                            exclusive=False, in_channels=channels)
    studio.audio.ready = True
    reopened: list = []
    studio.apply_audio_settings = lambda: reopened.append(studio.engine._in_channels)
    return reopened


def channels_apply_audio_settings_would_open(studio, device) -> int:
    """Verbatim from apply_audio_settings, so the reopen's effect is checked too."""
    wanted = max(1, max(
        (studio.input_channel_for(t) for t in studio.project.tracks),
        default=studio.project.settings.default_input_channel,
    ) + 1, studio.project.settings.default_input_channel + 1)
    return min(wanted, device.max_input_channels)


def test_breaking_a_part_out_beyond_the_open_channels_reopens_the_stream(studio):
    device = scarlett()
    reopened = running_stream(studio, 1)         # what a defaults-only song opens
    assert channels_apply_audio_settings_would_open(studio, device) == 1

    assert studio.set_track_input(studio.project.tracks[0].id, 1)

    assert reopened, "In 2 was asked for while only In 1 was being captured"
    assert channels_apply_audio_settings_would_open(studio, device) == 2, (
        "and the reopen has to be with a channel count that carries In 2"
    )


def test_a_part_input_change_never_interrupts_a_take(studio):
    reopened = running_stream(studio, 1)
    studio._recording_context = {"tracks": [], "record_beat": 0.0}
    try:
        assert studio.set_track_input(studio.project.tracks[0].id, 1)
    finally:
        studio._recording_context = None
    assert reopened == [], "reopening the stream mid-take would destroy the capture"


def test_breaking_a_part_out_within_the_open_channels_leaves_the_stream_alone(studio):
    reopened = running_stream(studio, 2)
    assert studio.set_track_input(studio.project.tracks[0].id, 1)
    assert reopened == [], "no reason to interrupt a stream that carries In 2"


def test_the_default_input_reopens_the_stream_when_it_has_to(studio):
    reopened = running_stream(studio, 1)
    studio.set_default_input(1)
    assert reopened, "every part follows the default, so the capture must carry it"


def test_choosing_an_input_does_not_start_audio_that_was_never_started(studio):
    studio.engine.configure(None, None, sample_rate=SR, block_size=256,
                            exclusive=False, in_channels=0)
    studio.audio.ready = False
    reopened: list = []
    studio.apply_audio_settings = lambda: reopened.append(True)
    assert studio.set_track_input(studio.project.tracks[0].id, 1)
    assert reopened == [], "opening a song must not seize the interface"


# ==========================================================================
# F23  The MIDI/SUNG blend slider was one undo step per pixel
# ==========================================================================
def test_one_blend_drag_is_one_undo_step(studio):
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    depth = steps(studio)
    for value in range(100, -1, -1):             # valueChanged, once per pixel
        studio.set_source_blend(value / 100.0)
    assert steps(studio) - depth == 1
    assert studio.average_source_blend() == pytest.approx(0.0)
    studio.undo()
    assert studio.average_source_blend() == pytest.approx(1.0), (
        "one Ctrl+Z should undo the drag, not one percent of it"
    )


def test_a_blend_on_one_part_does_not_fold_into_the_whole_arrangement(studio):
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    first = studio.project.tracks[0]
    depth = steps(studio)
    studio.set_source_blend(0.5, first.id)
    studio.set_source_blend(0.2)
    assert steps(studio) - depth == 2, "two different controls, two steps"


# ==========================================================================
# F24  The focused pass on the first render is computed and thrown away
# ==========================================================================
def test_no_focused_pass_before_there_is_a_mix_to_patch(studio):
    for section, (a, b) in zip(studio.project.ordered_sections(), [(0.0, 48.0), (48.0, 96.0)]):
        section.start_beat, section.end_beat = a, b
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    studio.wait_for_render()
    studio.set_focus_range(0.0, 8.0)

    spans = []
    inner = studio.renderer.render
    studio.renderer.render = lambda request, progress=None: (
        spans.append((request.start_beat, request.end_beat)) or inner(request, progress)
    )
    studio.engine.set_mix(np.zeros((0, 2), np.float32))
    studio.request_render("first render of the session")
    studio.wait_for_render()

    assert (0.0, 8.0) not in spans, "the focused pass cannot be patched in, so skip it"
    assert (0.0, None) in spans, "the whole-song render still has to happen"


def test_the_focused_pass_still_runs_once_there_is_a_mix(studio):
    for section, (a, b) in zip(studio.project.ordered_sections(), [(0.0, 48.0), (48.0, 96.0)]):
        section.start_beat, section.end_beat = a, b
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    studio.wait_for_render()
    assert studio.engine.mix_frames > 0
    studio.set_focus_range(0.0, 8.0)

    spans = []
    inner = studio.renderer.render
    studio.renderer.render = lambda request, progress=None: (
        spans.append((request.start_beat, request.end_beat)) or inner(request, progress)
    )
    studio.request_render("an edit while listening")
    studio.wait_for_render()
    assert (0.0, 8.0) in spans, "the whole point of the focused pass"


# ==========================================================================
# F27  Discarding a take left the take it had muted muted
# ==========================================================================
def test_discarding_a_take_puts_the_one_it_replaced_back(studio):
    """The fallback branch: an edit after the record step, so undo cannot be used."""
    verse = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]
    finish_a_take(studio, track, level=0.2, section=verse)
    finish_a_take(studio, track, level=0.6, section=verse)
    assert mutes(studio, track.id) == [("Take 1", True), ("Take 2", False)]

    studio.rename_section(verse.id, "Verse A")   # anything at all, before answering
    assert studio.discard_last_take()

    assert mutes(studio, track.id) == [("Take 1", False)], (
        "the take the discarded one muted is the take that should sound again"
    )
    assert studio.project.status_of(verse.id, track.id).status is WorkStatus.RECORDED, (
        "Take 1 is still recorded; only Take 2 went"
    )
    assert studio.project.section_by_id(verse.id).name == "Verse A", (
        "the edit made after the take must survive the discard"
    )


def test_discarding_the_first_take_of_a_section_puts_the_board_back(studio):
    verse = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]
    assert studio.project.status_of(verse.id, track.id).status is WorkStatus.NOT_STARTED
    finish_a_take(studio, track, section=verse)
    studio.rename_section(verse.id, "Verse A")
    assert studio.discard_last_take()
    assert studio.project.status_of(verse.id, track.id).status is WorkStatus.NOT_STARTED
    assert studio.project.clips_on(track.id) == []


def test_a_saturated_undo_stack_does_not_hide_the_record_step(studio):
    """`len(_undo) > before` is always False at the limit -- the stack cannot grow."""
    verse = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]
    finish_a_take(studio, track, level=0.2, section=verse)
    studio.session._undo = [studio.session.snapshot()] * UNDO_LIMIT
    finish_a_take(studio, track, level=0.6, section=verse)

    assert studio.last_take["made_step"] is True
    assert steps(studio) == UNDO_LIMIT
    assert studio.discard_last_take()
    assert mutes(studio, track.id) == [("Take 1", False)]
    assert any(not c.mute for c in studio.project.clips_on(track.id))


# ==========================================================================
# F29  Beatboxing past bar 16 was dropped and the recording muted
# ==========================================================================
@pytest.fixture
def beat_studio(tmp_path):
    made = make(tmp_path)
    made.project.settings.sample_rate = BEAT_SR
    track = made.add_beat_track()
    yield made, track
    made.engine.close()


def hits_kept(studio) -> list:
    """Every hit of every placement, in song beats."""
    found = []
    for placement in studio.project.pattern_clips:
        pattern = studio.project.pattern_by_id(placement.pattern_id)
        found += [placement.start_beat + hit.beat for hit in pattern.hits]
    return sorted(found)


def test_a_beatbox_take_longer_than_a_pattern_keeps_every_hit(beat_studio):
    studio, track = beat_studio
    groove = [(float(b), "kick" if b % 2 == 0 else "hat") for b in range(80)]
    record_into(studio, track, beatboxed(studio, groove))
    clip = studio.project.clips[-1]
    depth = steps(studio)

    assert studio.convert_clip_to_beatbox(clip.id) is not None
    assert steps(studio) - depth == 1, "one gesture, one undo step, however many blocks"

    kept = hits_kept(studio)
    lost = [b for b, _lane in groove if not any(abs(b - k) < 0.06 for k in kept)]
    assert lost == [], f"beatboxing past bar 16 was dropped: {lost}"
    assert len(kept) == len(groove), "and no hit is played twice at the seam"
    assert all(p.bars <= studio.MAX_PATTERN_BARS for p in studio.project.patterns)


def test_the_blocks_of_a_long_take_are_laid_end_to_end(beat_studio):
    studio, track = beat_studio
    groove = [(float(b), "kick") for b in range(0, 80, 2)]
    record_into(studio, track, beatboxed(studio, groove))
    studio.convert_clip_to_beatbox(studio.project.clips[-1].id)

    placed = sorted(studio.project.pattern_clips, key=lambda p: p.start_beat)
    assert len(placed) == 2
    assert placed[0].start_beat == pytest.approx(0.0)
    assert placed[1].start_beat == pytest.approx(placed[0].end_beat), "no gap, no overlap"
    assert not any(p.mute for p in placed), "every block has to sound"


def test_every_block_of_a_long_take_gets_the_singers_own_kit(beat_studio):
    studio, track = beat_studio
    groove = [(float(b), "kick" if b % 2 == 0 else "hat") for b in range(80)]
    record_into(studio, track, beatboxed(studio, groove))
    studio.convert_clip_to_beatbox(studio.project.clips[-1].id)

    kits = [len(p.sounds) for p in studio.project.patterns]
    assert len(kits) == 2 and all(n > 0 for n in kits), "the later bars need sounds too"
    records = [s for p in studio.project.patterns for s in p.sounds]
    assert len({id(s) for s in records}) == len(records), (
        "two patterns sharing one mutable sound would be edited together"
    )


def test_a_take_that_fits_is_still_exactly_one_pattern(beat_studio):
    studio, track = beat_studio
    groove = [(float(b), "kick" if b % 2 == 0 else "hat") for b in range(8)]
    record_into(studio, track, beatboxed(studio, groove))
    studio.convert_clip_to_beatbox(studio.project.clips[-1].id)
    assert len(studio.project.patterns) == 1
    assert len(studio.project.pattern_clips) == 1


# ==========================================================================
# F30  Moving the song back clamped markers, tempo and automation onto beat 0
# ==========================================================================
def song_starting_late(studio):
    """A score whose notes begin in bar 3, the ordinary late MIDI export."""
    project = studio.project
    for part in project.score.parts:
        for note in part.notes:
            note.start_beat += 8.0
            note.end_beat += 8.0
    add_audio(studio, sing_part(0, 0.0), track_index=0, start_beat=8.0)
    for section, (a, b) in zip(project.ordered_sections(), [(0.0, 12.0), (12.0, 16.0)]):
        section.start_beat, section.end_beat = a, b
    return project


def test_moving_the_song_back_keeps_the_automation_value_it_was_at(studio):
    project = song_starting_late(studio)
    track = project.tracks[0]
    studio.add_automation_point(track.id, "volume", 4.0, -24.0)
    studio.add_automation_point(track.id, "volume", 10.0, 0.0)
    under_the_first_note = studio.automation_value_at(track.id, "volume", 8.0)
    assert under_the_first_note == pytest.approx(-8.0)

    assert studio.set_song_start(0.0, add_silence=True)

    track = studio.project.track_by_id(track.id)
    assert studio.automation_value_at(track.id, "volume", 0.0) == pytest.approx(
        under_the_first_note
    ), "the ride must sound the same under the note it was written under"
    assert [(p.beat, p.value) for p in track.automation["volume"]] == [
        (0.0, pytest.approx(-8.0)), (2.0, pytest.approx(0.0)),
    ]


def test_moving_the_song_back_drops_the_markers_that_fall_off_the_front(studio):
    project = song_starting_late(studio)
    project.score.markers = [Marker(beat=0.0, name="Intro"),
                             Marker(beat=4.0, name="Lead-in"),
                             Marker(beat=8.0, name="Verse")]
    assert studio.set_song_start(0.0, add_silence=True)
    assert [(m.name, m.beat) for m in studio.project.score.markers] == [("Verse", 0.0)], (
        "three markers stacked on beat 0 is worse than two fewer markers"
    )


def test_moving_the_song_back_leaves_one_tempo_at_the_new_start(studio):
    from acapella.core.timebase import TempoEvent

    project = song_starting_late(studio)
    tm = project.score.tempo_map
    tm.events = [TempoEvent(0.0, 60.0), TempoEvent(4.0, 90.0), TempoEvent(12.0, 120.0)]

    assert studio.set_song_start(0.0, add_silence=True)

    tm = studio.project.score.tempo_map
    beats = [e.beat for e in tm.events]
    assert len(beats) == len(set(beats)), f"duplicate tempo events at {beats}"
    assert tm.bpm_at(0.0) == pytest.approx(90.0), (
        "90 was playing where the song now starts"
    )
    assert tm.bpm_at(4.0) == pytest.approx(120.0)


def test_adding_silence_in_front_still_moves_everything_forward(studio):
    """The positive-shift path is untouched: bar 1's tempo stays on beat 0."""
    from acapella.core.timebase import TempoEvent

    project = studio.project
    tm = project.score.tempo_map
    tm.events = [TempoEvent(0.0, 60.0), TempoEvent(4.0, 90.0)]
    project.score.markers = [Marker(beat=0.0, name="Verse")]
    track = project.tracks[0]
    studio.add_automation_point(track.id, "volume", 0.0, -6.0)
    studio.add_automation_point(track.id, "volume", 4.0, 0.0)

    studio._shift_song(2.0)

    assert [(e.beat, e.bpm) for e in tm.events] == [(0.0, 60.0), (6.0, 90.0)]
    assert [(m.name, m.beat) for m in project.score.markers] == [("Verse", 2.0)]
    assert [(p.beat, p.value) for p in project.tracks[0].automation["volume"]] == [
        (2.0, -6.0), (6.0, 0.0),
    ]


# ==========================================================================
# F32  Clip and note-separation edits never released what they superseded
# ==========================================================================
def clip_entries(studio, clip_id) -> int:
    return sum(1 for key in studio.renderer._clips if key.startswith(clip_id))


def analysis_entries(studio, clip_id) -> int:
    return sum(1 for key in studio.renderer._analysis if key.startswith(clip_id))


def test_trimming_a_clip_releases_the_audio_it_superseded(studio):
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    studio.renderer.render(request)
    assert clip_entries(studio, clip.id) == 1

    for i in range(10):
        studio.trim_clip(clip.id, "end", 3.0 - i * 0.05)
        studio.renderer.render(request)

    assert clip_entries(studio, clip.id) == 1, (
        "ten drags of one clip's end left ten copies of its processed audio"
    )


def test_a_note_split_releases_the_audio_and_the_analysis_it_superseded(studio):
    take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.05)
    studio.renderer.render(request)
    studio.renderer.analyse(clip)
    settled = (clip_entries(studio, clip.id), analysis_entries(studio, clip.id))

    for i in range(10):
        studio.split_note(take.id, 0.4 + i * 0.07)
        studio.renderer.render(request)
        studio.renderer.analyse(clip)

    assert (clip_entries(studio, clip.id), analysis_entries(studio, clip.id)) == settled


def test_muting_a_clip_keeps_its_cached_audio(studio):
    """Mute is not in the clip's key, so dropping the entry would be waste."""
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    studio.renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.05))
    assert clip_entries(studio, clip.id) == 1
    studio.set_clips_mute([clip.id], True)
    assert clip_entries(studio, clip.id) == 1


# ==========================================================================
# F33 / F87  One click, one undo step -- and the board hears about it
# ==========================================================================
def two_takes_in_the_verse(studio):
    verse = studio.project.ordered_sections()[0]
    _t1, first = add_audio(studio, sing_part(0, 0.0), track_index=0, name="Take 1")
    _t2, second = add_audio(studio, sing_part(0, 5.0), track_index=0, name="Take 2")
    first.section_id = second.section_id = verse.id
    first.mute, second.mute = True, False
    return verse, first, second


def test_picking_a_take_and_its_status_is_one_undo_step(studio):
    verse, first, _second = two_takes_in_the_verse(studio)
    track = studio.project.tracks[0]
    depth = steps(studio)
    heard = []
    studio.subscribe(heard.append)

    assert studio.choose_take(first.id, WorkStatus.COMPED)

    assert steps(studio) - depth == 1
    assert "clips" in heard, "the lanes and the board both follow this event"
    assert studio.project.status_of(verse.id, track.id).status is WorkStatus.COMPED
    assert mutes(studio, track.id) == [("Take 1", False), ("Take 2", True)]

    studio.undo()
    assert studio.project.status_of(verse.id, track.id).status is WorkStatus.NOT_STARTED
    assert mutes(studio, track.id) == [("Take 1", True), ("Take 2", False)], (
        "one Ctrl+Z used to put the label back and leave the take chosen"
    )


def test_setting_a_status_tells_the_views(studio):
    verse, _first, _second = two_takes_in_the_verse(studio)
    heard = []
    studio.subscribe(heard.append)
    studio.set_status(verse.id, studio.project.tracks[0].id, WorkStatus.TUNED)
    assert heard == ["automation"], "the workflow board is a view of the status"


def test_a_tuning_preset_is_one_undo_step(studio):
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    depth = steps(studio)

    assert studio.apply_tune_preset(
        clip.id,
        {"enabled": True, "mode": PitchMode.MIDI, "strength": 0.9},
        {"enabled": True, "mode": QuantizeMode.MIDI, "strength": 0.5},
    )
    assert steps(studio) - depth == 1
    clip = studio.project.clip_by_id(clip.id)
    assert clip.correction.enabled and clip.quantize.enabled

    studio.undo()
    clip = studio.project.clip_by_id(clip.id)
    assert not clip.correction.enabled and not clip.quantize.enabled, (
        "correction on with quantize off is a state no single click can produce"
    )


def test_song_settings_are_one_undo_step(studio):
    tm = studio.project.score.tempo_map
    before = (tm.bar_origin_beat, tm.bpm_at(0.0), studio.project.score.key_root)
    depth = steps(studio)

    assert studio.set_song_settings(bar_origin=1.0, tempos=[(0, 132.0)],
                                   signatures=[(0, 4, 4)], key=(7, "major"))
    assert steps(studio) - depth == 1

    studio.undo()
    tm = studio.project.score.tempo_map
    assert (tm.bar_origin_beat, tm.bpm_at(0.0), studio.project.score.key_root) == (
        pytest.approx(before[0]), pytest.approx(before[1]), before[2]
    ), "one Ctrl+Z used to put only the key back"


def test_a_group_that_changes_nothing_is_not_an_undo_step(studio):
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    studio.apply_tune_preset(clip.id, {"enabled": True}, {"enabled": True})
    depth = steps(studio)
    studio.apply_tune_preset(clip.id, {"enabled": True}, {"enabled": True})
    assert steps(studio) == depth, "asking for what is already set changes nothing"


def test_a_group_that_raises_leaves_its_half_made_change_undoable(studio):
    """A command that blew up half way is exactly what Ctrl+Z is for.

    ``one_undo_step`` is ``session.group``, which closes its step even when the
    body raised. Cancelling instead would discard the snapshot while leaving the
    half-applied change in the project -- an edit the user can see and cannot
    undo. So a raising group pushes one step, and no snapshot is left pending.
    """
    depth, pending = steps(studio), len(studio.session._pending)
    with pytest.raises(ValueError):
        with studio.one_undo_step("half an edit"):
            studio.project.name = "changed"
            raise ValueError("the dialog blew up")
    assert steps(studio) == depth + 1
    assert len(studio.session._pending) == pending
    studio.undo()
    assert studio.project.name != "changed", "the half-made change undid cleanly"


# ==========================================================================
# F34  A refused section gesture left its snapshot pending
# ==========================================================================
def test_a_refused_section_edit_drops_its_snapshot(studio):
    pending = len(studio.session._pending)
    for _ in range(25):
        studio.split_section("no-such-section", 4.0)
    assert len(studio.session._pending) == pending, (
        "clicking a boundary without moving it is the commonest ruler gesture"
    )


def test_a_section_edit_that_works_is_still_one_undo_step(studio):
    verse = studio.project.ordered_sections()[0]
    depth = steps(studio)
    assert studio.split_section(verse.id, 2.0, snap=False)
    assert steps(studio) - depth == 1
    assert len(studio.session._pending) == 0


# ==========================================================================
# F31  Moving bar 1 has to reach the audio
# ==========================================================================
def test_moving_bar_one_asks_for_a_render(studio):
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    asked = []
    studio.request_render = lambda reason="": asked.append(reason)
    assert studio.set_bar_origin(1.6)
    assert asked, "beatbox tightening quantizes against the bar grid this moves"


# ==========================================================================
# F50 / F51  One gesture on several clips
# ==========================================================================
def test_copying_a_clip_onto_another_part_is_one_undo_step(studio):
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    soprano, tenor = studio.project.tracks[0], studio.project.tracks[3]
    depth = steps(studio)

    copies = studio.duplicate_clips([clip.id], at_beat=4.0, to_track_id=tenor.id)

    assert len(copies) == 1 and copies[0].track_id == tenor.id
    assert copies[0].start_beat == pytest.approx(4.0)
    assert steps(studio) - depth == 1

    studio.undo()
    on_screen = [(c.track_id, c.start_beat) for c in studio.project.clips]
    assert on_screen == [(soprano.id, pytest.approx(0.0))], (
        "one Ctrl+Z used to leave the copy behind on the part it came from"
    )


def test_copying_a_clip_without_a_target_part_still_stays_put(studio):
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    copies = studio.duplicate_clips([clip.id], at_beat=4.0)
    assert copies[0].track_id == clip.track_id


def test_fading_several_clips_is_one_undo_step(studio):
    _t1, first = add_audio(studio, sing_part(0, 0.0), track_index=0)
    _t2, second = add_audio(studio, sing_part(1, 0.0), track_index=1)
    first.fade_in = second.fade_in = 0.005
    depth = steps(studio)

    assert studio.set_clips_fades([first.id, second.id], fade_in=0.05) == 2
    assert steps(studio) - depth == 1
    assert [c.fade_in for c in (first, second)] == [pytest.approx(0.05)] * 2

    studio.undo()
    fades = [studio.project.clip_by_id(c.id).fade_in for c in (first, second)]
    assert fades == [pytest.approx(0.005)] * 2, (
        "half-applied fades are a state the menu cannot produce"
    )


def test_fades_that_change_nothing_cost_nothing(studio):
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    studio.set_clips_fades([clip.id], fade_in=0.05)
    depth, pending = steps(studio), len(studio.session._pending)
    assert studio.set_clips_fades([clip.id], fade_in=0.05) == 0
    assert steps(studio) == depth
    assert len(studio.session._pending) == pending, "not even a snapshot"


def test_one_clips_fades_still_work_through_the_old_call(studio):
    _take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    assert studio.set_clip_fades(clip.id, fade_in=0.04) is True
    assert studio.project.clip_by_id(clip.id).fade_in == pytest.approx(0.04)
    assert studio.set_clip_fades(clip.id, fade_in=0.04) is False


# ==========================================================================
# F65  Tightening re-ran the onset detection it could not have invalidated
# ==========================================================================
def test_tightening_keeps_the_hits_it_cannot_have_moved(beat_studio):
    studio, track = beat_studio
    groove = [(b * 0.5, "kick" if b % 2 == 0 else "hat") for b in range(8)]
    record_into(studio, track, beatboxed(studio, groove))
    clip = studio.project.clips[-1]
    before = studio.renderer.beat_hits(clip)
    assert before, "there is beatboxing to detect"

    from acapella.dsp import beatbox

    detections = []
    real = beatbox.detect_hits
    beatbox.detect_hits = lambda audio, sr, **kw: (
        detections.append(len(audio)) or real(audio, sr, **kw)
    )
    try:
        for notch in range(1, 11):
            studio.set_beat_grid(clip.id, quantize=notch / 10.0)
        again = studio.renderer.beat_hits(studio.project.clip_by_id(clip.id))
    finally:
        beatbox.detect_hits = real

    assert detections == [], (
        "a grid change cannot move an onset, so it must not re-run the detector"
    )
    assert [round(h.time, 6) for h in again] == [round(h.time, 6) for h in before]


def test_tightening_still_changes_the_audio_that_is_rendered(beat_studio):
    """The entry that a grid change *does* supersede has to go."""
    studio, track = beat_studio
    groove = [(0.37, "kick"), (1.12, "hat"), (1.88, "kick"), (2.63, "hat")]
    record_into(studio, track, beatboxed(studio, groove))
    clip = studio.project.clips[-1]
    loose = studio.renderer.clip_audio(studio.project.clip_by_id(clip.id))

    studio.set_beat_grid(clip.id, quantize=1.0, division=16)
    tight = studio.renderer.clip_audio(studio.project.clip_by_id(clip.id))

    assert loose.size and tight.size
    n = min(loose.size, tight.size)
    assert float(np.max(np.abs(loose[:n] - tight[:n]))) > 1e-3, (
        "tightening has to be heard, not merely stored"
    )


# ==========================================================================
# F79  "Create sections from markers" had nowhere to go
# ==========================================================================
def test_an_import_can_be_told_not_to_make_sections(tmp_path):
    studio = Studio()
    try:
        studio.import_midi(satb_multitrack(tmp_path / "satb.mid"), make_sections=False)
        assert studio.project.sections == [], (
            "the layout the user set up by hand must survive a re-import"
        )
        assert studio.project.tracks, "the parts still come in"
    finally:
        studio.engine.close()


def test_an_import_makes_sections_by_default(tmp_path):
    studio = Studio()
    try:
        studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
        assert [s.name for s in studio.project.ordered_sections()] == ["Verse", "Chorus"]
    finally:
        studio.engine.close()


# ==========================================================================
# The transport's own settings: dirty, and remembered for the next song
# ==========================================================================
def test_a_monitoring_setting_is_saved_and_remembered(studio):
    studio.session.save()
    assert not studio.session.dirty

    assert studio.set_session_setting("count_in_bars", 1)

    assert studio.project.settings.count_in_bars == 1
    assert studio.session.dirty, "an autosave that never fires never writes it"
    assert studio.prefs.count_in_bars == 1, "the microphone setup carries to the next song"
    assert studio.autosave_if_due(force=True), "and it reaches the file"
    reopened = type(studio.session).open(studio.session.folder)
    assert reopened.project.settings.count_in_bars == 1


def test_a_monitoring_setting_is_not_an_undo_step(studio):
    depth = steps(studio)
    assert studio.set_session_setting("click_enabled", False)
    assert steps(studio) == depth, "it changes what you hear working, not the song"
    assert studio.engine.click_gain == 0.0, "and it reaches the click at once"


def test_setting_a_monitoring_value_to_what_it_is_changes_nothing(studio):
    studio.set_session_setting("click_gain_db", -12.0)
    studio.session.save()
    assert studio.set_session_setting("click_gain_db", -12.0) is False
    assert not studio.session.dirty


def test_only_the_transports_own_settings_go_through_it(studio):
    with pytest.raises(ValueError):
        studio.set_session_setting("sample_rate", 192000)
