"""Learn Acapella Studio: hands-on lessons for someone who has never used a recording program.

The quick tour (ui/tour.py) names the main controls in ten stops. The lessons go further: each one walks
through a real job on the real window, one small step at a time, and waits for you to do it. A step that
asks you to do something ("Try it") moves on by itself once Acapella Studio sees it done; any step can be skipped,
and many have a "Show me" button that does it for you.

- The lesson list is the **Learn** page in the left sidebar (Help > Learn Acapella Studio, F1). Each lesson says how
  long it takes and gets a tick when finished (prefs.lessons_done).
- A lesson that needs a song opens a fresh copy of the demo song (Harmony Road, acapella/demo_song.py) in
  Acapella Studio's own lessons folder, so nothing you made is touched and every lesson starts the same way.
- While a lesson runs, a ring marks the control the step is about and a card beside it says what to do.
  Neither blocks the window: everything still works, which is the point.

The words follow a choir singer who has never recorded: every word a recording program takes for granted
(track, take, clip, comp, playhead, punch-in, fader, pan, effect, export) is said in plain words the first
time it comes up.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme

Target = Callable[[object], object]          # window -> QWidget, QRect (window coordinates) or None


@dataclass
class LessonStep:
    title: str
    text: str                                 # what this is, in plain words (two or three sentences)
    task: str = ""                            # "Try it: ..." -- what to do now ("" = just read, then Next)
    target: Target | None = None
    prepare: Callable[[object], None] | None = None
    #: The step is done once this returns something different from what it returned when the step began
    #: (a fingerprint of the song: the Lead's clips, the takes' stars...).
    watch: Callable[[object], object] | None = None
    #: ... or once this is true (an absolute condition: the Pitch tab is open).
    done: Callable[[object], bool] | None = None
    show_me: Callable[[object], None] | None = None
    show_me_label: str = "Show me"


@dataclass
class Lesson:
    key: str
    title: str
    blurb: str
    minutes: int
    steps: list[LessonStep] = field(default_factory=list)
    #: Opens a fresh copy of the demo song first.
    demo: bool = True
    #: Gives the tracks the room first (the editors folded): for lessons about the timeline.
    timeline: bool = False


# ------------------------------------------------------------------------------------------- helpers
def _rect(window, widget) -> QRect:
    if widget is None or not isinstance(widget, QWidget) or not widget.isVisible():
        return QRect()
    return QRect(widget.mapTo(window, QPoint(0, 0)), QSize(widget.width(), widget.height()))


def _project(window):
    return window.studio.project


def lead_track(window):
    """The track the lessons are about: the first one with takes (the demo's Lead), else the selected one."""
    project = _project(window)
    for track in project.tracks:
        if any(t.track_id == track.id for t in project.takes):
            return track
    selected = window.arrangement.selected_track_id()
    return project.track_by_id(selected) if selected else (project.tracks[0] if project.tracks else None)


def select_lead(window) -> None:
    track = lead_track(window)
    if track is not None:
        window.arrangement._select_track(track.id)
        window.arrangement.reveal_track(track.id)


def _header(window, track=None):
    track = track or lead_track(window)
    if track is None:
        return None
    return window.arrangement.headers.headers.get(track.id)


def _header_part(window, name: str, track=None):
    header = _header(window, track)
    part = getattr(header, name, None)
    return part if part is not None and part.isVisible() else header


def _tab(window, page):
    switch = getattr(window, "section_switch", None)
    if switch is None:
        return None
    button = switch.buttons.get(page)
    if button is None and page is getattr(window, "mixer", None):
        button = getattr(switch, "mixer", None)
    return button


def _current_page(window):
    tabs = getattr(window, "tabs", None)
    return tabs.currentWidget() if tabs is not None else None


def _open_page(window, page) -> None:
    window._expand_bottom()
    if page is window.note_editor:
        window._show_notes()
    else:
        window.tabs.setCurrentWidget(page)


def _page_shown(window, page) -> bool:
    return _current_page(window) is page and page.isVisible()


def _menu_rect(window, title: str) -> QRect:
    bar = window.menuBar()
    for action in bar.actions():
        if action.text().replace("&", "") == title:
            r = bar.actionGeometry(action)
            return QRect(bar.mapTo(window, r.topLeft()), r.size())
    return QRect()


def _viewport_rect(window) -> QRect:
    view = window.arrangement.scroll.viewport()
    return _rect(window, view)


def _lanes_rect(window, beat_from: float, beat_to: float, top: int, height: int) -> QRect:
    """A stretch of the lanes (beats, lane-canvas y), in window coordinates, clipped to what is on screen."""
    lanes = window.arrangement.lanes
    x0, x1 = lanes.x_of(beat_from), lanes.x_of(beat_to)
    rect = QRect(lanes.mapTo(window, QPoint(x0, top)), QSize(max(8, x1 - x0), height))
    shown = _viewport_rect(window)
    return rect.intersected(shown) if not shown.isNull() else rect


def timeline_room(window) -> None:
    """Fold the editors so the tracks get the height (a laptop showed one track and a half)."""
    if not getattr(window, "_bottom_collapsed", True):
        window._toggle_bottom_fold()


def _open_cowriter(window) -> None:
    _open_page(window, window.note_editor)
    panel = getattr(window.note_editor, "cowriter", None)
    if panel is None or not panel.isVisible():
        drawer = getattr(window.note_editor, "drawer", None)
        if drawer is not None:
            drawer.open("cowriter")


def _open_pitch_tools(window) -> None:
    _open_page(window, window.pitch_editor)
    drawer = getattr(window.pitch_editor, "drawer", None)
    if drawer is not None and (drawer.folded or drawer.current_key() != "tools"):
        drawer.open("tools")


def _pitch_tools_target(window):
    """The "Correct all notes" switch when Pitch tools is open, else the drawer's own button."""
    toggle = getattr(getattr(window.pitch_editor, "correction_panel", None), "pitch_on", None)
    if isinstance(toggle, QWidget) and toggle.isVisible():
        return toggle
    drawer = getattr(window.pitch_editor, "drawer", None)
    return drawer.buttons.get("tools") if drawer is not None else None


def _playing(window) -> bool:
    from ..audio.engine import TransportState

    engine = getattr(window.studio, "engine", None)
    return engine is not None and getattr(engine, "state", TransportState.STOPPED) is not TransportState.STOPPED


def _recording(window) -> bool:
    return getattr(window.studio, "_recording_context", None) is not None


def _audio_ready(window) -> bool:
    audio = getattr(window.studio, "audio", None)
    return bool(getattr(audio, "ready", False))


def _position(window) -> float:
    return round(float(getattr(window.studio, "position_beat", 0.0)), 1)


def _clips_of(window, track) -> tuple:
    if track is None:
        return ()
    return tuple(sorted((c.take_id, round(c.start_beat, 2), round(c.source_start, 3), round(c.source_end, 3),
                         c.mute) for c in _project(window).clips if c.track_id == track.id))


def _lead_comp(window) -> tuple:
    return _clips_of(window, lead_track(window))


def _lead_stars(window) -> tuple:
    track = lead_track(window)
    if track is None:
        return ()
    return tuple((t.id, t.rating, t.flagged) for t in _project(window).takes if t.track_id == track.id)


def _take_count(window) -> int:
    return len(_project(window).takes)


def _track_count(window) -> int:
    return len(_project(window).tracks)


def _solos(window) -> tuple:
    return tuple(t.solo for t in _project(window).tracks)


def _any_solo(window) -> bool:
    return any(t.solo for t in _project(window).tracks)


def _levels(window) -> tuple:
    return tuple((round(t.gain_db, 1), round(t.pan, 2), t.mute) for t in _project(window).tracks)


def _effects(window) -> tuple:
    project = _project(window)
    out = [(t.id, len(t.fx.slots), tuple(getattr(s, "bypassed", False) for s in t.fx.slots),
            tuple((getattr(s, "bus_id", ""), round(getattr(s, "level_db", 0.0), 1)) for s in t.sends))
           for t in project.tracks]
    out += [(b.id, len(b.fx.slots)) for b in getattr(project, "buses", [])]
    return tuple(out)


def _note_edits(window) -> tuple:
    track = lead_track(window)
    if track is None:
        return ()
    return tuple(sorted((c.id, repr(sorted((k, repr(v)) for k, v in c.note_edits.items())))
                        for c in _project(window).clips if c.track_id == track.id))


def _tuning(window) -> tuple:
    track = lead_track(window)
    if track is None:
        return ()
    return tuple(sorted((c.id, repr(c.correction)) for c in _project(window).clips if c.track_id == track.id))


def _written(window) -> tuple:
    project = _project(window)
    parts = getattr(project.score, "parts", []) if getattr(project, "score", None) is not None else []
    return (len(project.tracks),) + tuple((p.id, len(p.notes), round(sum(n.pitch for n in p.notes), 0))
                                          for p in parts)


def _punch(window) -> tuple:
    s = _project(window).settings
    return (bool(getattr(s, "punch_enabled", False)), round(getattr(s, "punch_in_beat", 0.0), 2),
            round(getattr(s, "punch_out_beat", 0.0), 2))


def _punch_on(window) -> bool:
    return bool(getattr(_project(window).settings, "punch_enabled", False))


def _section(window, name: str):
    for section in _project(window).ordered_sections():
        if section.name.lower().startswith(name.lower()):
            return section
    return None


def _section_start(window, name: str, default: float = 0.0) -> float:
    section = _section(window, name)
    return float(section.start_beat) if section is not None else default


def _verse_bars(window) -> tuple[float, float]:
    """The first half of the Verse (bars 5 to 8 in the demo), in beats."""
    verse = _section(window, "Verse")
    if verse is None:
        return 16.0, 32.0
    per_bar = _project(window).score.tempo_map.beats_per_bar(verse.start_beat)
    return float(verse.start_beat), float(verse.start_beat + 4 * per_bar)


def _take_lane(window, index: int = 1) -> tuple | None:
    """(track, take, top) of the lead's take lane ``index`` (0 = the first), or None."""
    track = lead_track(window)
    lanes = [row for row in window.arrangement.lanes.take_lanes() if track is not None and row[0].id == track.id]
    if not lanes:
        return None
    return lanes[min(index, len(lanes) - 1)]


def _take_lane_rect(window, index: int = 1, stretch: tuple[float, float] | None = None) -> QRect:
    row = _take_lane(window, index)
    if row is None:
        return QRect()
    track, _take, top = row
    from .arrangement import take_lane_height

    a, b = stretch or _verse_bars(window)
    return _lanes_rect(window, a, b, top, take_lane_height(track))


def _take_headers(window):
    """The take rows' own headers (colour, name, stars, flag, ▶, ✕) under the Lead's header, if open."""
    header = _header(window)
    part = getattr(header, "lane_headers", None) if header is not None else None
    return part if isinstance(part, QWidget) and part.isVisible() and part.height() > 4 else None


def _lead_lanes_shown(window) -> bool:
    """The Lead selected: its take rows open by themselves (they slide in over a moment)."""
    track = lead_track(window)
    return track is not None and window.arrangement.selected_track_id() == track.id


def _select_other_than_lead(window) -> None:
    """Another track selected and the Lead's takes unpinned, so they are folded away."""
    _show_takes(window, False)
    lead = lead_track(window)
    other = next((t for t in _project(window).tracks if lead is None or t.id != lead.id), None)
    if other is not None:
        window.arrangement._select_track(other.id)


def _show_takes(window, on: bool = True) -> None:
    track = lead_track(window)
    if track is None:
        return
    header = _header(window, track)
    pill = getattr(header, "takes_pill", None)
    if pill is not None:
        pill.setChecked(on)
    else:
        track.show_takes = on


def _takes_open(window) -> bool:
    track = lead_track(window)
    return bool(track is not None and track.show_takes)


def _play_from(window, beat: float) -> None:
    window.studio.seek_beat(beat)
    if _audio_ready(window) and not _playing(window):
        window.studio.play()


def _comp_stretch(window) -> None:
    """Show me: use Lead 3 (or the last take) in the first half of the Verse."""
    track = lead_track(window)
    if track is None:
        return
    takes = [t for t in _project(window).takes if t.track_id == track.id]
    if not takes:
        return
    take = takes[min(2, len(takes) - 1)]
    a, b = _verse_bars(window)
    window.studio.comp_take(track.id, take.id, a, b)


# ------------------------------------------------------------------------------------------- lessons
def lessons() -> list[Lesson]:
    return [
        Lesson("basics", "1. Find your way around",
               "What is on the screen, how to play the song and how to hear one voice alone.", 3, [
                   LessonStep(
                       "A studio on your computer",
                       "Acapella Studio is a recording studio for one singer who sings every part. You record one "
                       "voice at a time, and Acapella Studio stacks them into a choir. This lesson uses a short demo "
                       "song, Harmony Road, so there is something to listen to. It is your own copy: change "
                       "anything you like."),
                   LessonStep(
                       "Sound first",
                       "Acapella Studio needs to know where to play the sound: your headphones or speakers (and, for "
                       "recording later, your microphone). Until then the song stays silent. You only do "
                       "this once.",
                       task="Click Set up audio at the bottom right and pick your headphones.",
                       target=lambda w: (w.setup_audio_badge if getattr(w, "setup_audio_badge", None)
                                         is not None and w.setup_audio_badge.isVisible()
                                         else _menu_rect(w, "Audio")),
                       done=_audio_ready,
                       show_me=lambda w: w._setup_audio_wizard(), show_me_label="Open audio setup"),
                   LessonStep(
                       "Tracks: one row per voice",
                       "Each row is a track: one voice of the song (Lead, harmonies, bass). The coloured "
                       "blocks to its right are recordings, called clips. The name on the left says which "
                       "voice the row is.",
                       target=lambda w: w.arrangement.headers),
                   LessonStep(
                       "Time runs left to right",
                       "The numbers along the top are bars (a few beats each). The orange line is the "
                       "playhead: it shows where you are in the song, and playing starts from it.",
                       task="Click the number 13 on the ruler (the start of the Chorus).",
                       target=lambda w: w.arrangement.ruler,
                       prepare=lambda w: w.studio.seek_beat(0.0),
                       done=lambda w: abs(_position(w) - _section_start(w, "Chorus", 48.0)) <= 2.0,
                       show_me=lambda w: w.studio.seek_beat(_section_start(w, "Chorus", 48.0))),
                   LessonStep(
                       "Play and stop",
                       "▶ plays from the playhead and ■ stops. The Space bar does both, which is quicker.",
                       task="Press ▶ (or Space) and listen for a few seconds.",
                       target=lambda w: w.transport.play,
                       done=_playing,
                       show_me=lambda w: _play_from(w, _section_start(w, "Chorus", 48.0)),
                       show_me_label="Play it"),
                   LessonStep(
                       "Stop",
                       "Stopping leaves the playhead where you stopped, so the next Play carries on from "
                       "there.",
                       task="Press ■ (or Space) to stop.",
                       target=lambda w: w.transport.stop,
                       done=lambda w: not _playing(w),
                       show_me=lambda w: w.studio.stop(), show_me_label="Stop it"),
                   LessonStep(
                       "Hear one voice alone",
                       "Every track has an M and an S button. S (solo) plays that track alone, which is "
                       "how you check one voice. M (mute) silences it. Neither changes the recording.",
                       task="Click S on the Lead, then play the song again.",
                       target=lambda w: _header_part(w, "solo"),
                       prepare=select_lead,
                       watch=_solos,
                       show_me=lambda w: _header_part(w, "solo").click()),
                   LessonStep(
                       "Back to everyone",
                       "While any track is soloed you hear only the soloed ones, so remember to turn solo "
                       "off again.",
                       task="Click S on the Lead again so every voice plays.",
                       target=lambda w: _header_part(w, "solo"),
                       done=lambda w: not _any_solo(w),
                       show_me=lambda w: _header_part(w, "solo").click()),
                   LessonStep(
                       "Parts of the song",
                       "The coloured strip above the tracks names the parts of the song: Intro, Verse, "
                       "Chorus. They are called sections. The Sections page in the left sidebar lists them: "
                       "click one to jump there, and press P to play just the section you are in.",
                       target=lambda w: w.arrangement.ruler),
                   LessonStep(
                       "The editors",
                       "Below the tracks are the editors, one tab each: Notes (the written music, as a "
                       "piano roll), Pitch (what you actually sang, note by note) and Mixer (how loud each "
                       "voice is, and effects such as reverb). They always show the track you selected. "
                       "Drag the dotted bar between the tracks and the editors to share the room.",
                       target=lambda w: getattr(w, "section_switch", None),
                       prepare=lambda w: w._expand_bottom()),
                   LessonStep(
                       "You can't break anything",
                       "Ctrl+Z undoes any change, as often as you like, and the Undo history page in the "
                       "left sidebar lists every step you can go back to. Next: record your own voice.",
                       target=lambda w: w.left_panel.buttons.get("history")),
               ], demo=True, timeline=True),

        Lesson("record", "2. Record your voice",
               "Set up your microphone, add a track and sing your first take.", 4, [
                   LessonStep(
                       "Headphones on",
                       "Wear headphones while you record. The microphone should hear only you: if it hears "
                       "the song from speakers too, that ends up in your recording."),
                   LessonStep(
                       "Tell Acapella Studio which microphone to use",
                       "You do this once. Pick your microphone (or audio interface) as the input and your "
                       "headphones as the output. Acapella Studio remembers them.",
                       task="Click Set up audio (bottom right), or Audio > Audio settings.",
                       target=lambda w: (getattr(w, "setup_audio_badge", None)
                                         if getattr(w, "setup_audio_badge", None) is not None
                                         and w.setup_audio_badge.isVisible() else _menu_rect(w, "Audio")),
                       done=_audio_ready,
                       show_me=lambda w: w._setup_audio_wizard(), show_me_label="Open audio setup"),
                   LessonStep(
                       "A new track for your voice",
                       "Each voice gets its own track. Add one, choose Singing, then type a name for it "
                       "(Tenor, say) and press Enter.",
                       task="Click + Add track and choose Singing.",
                       target=lambda w: w.arrangement.add_part_button,
                       watch=_track_count,
                       show_me=lambda w: w._add_part()),
                   LessonStep(
                       "Keeping time",
                       "Click is a metronome: a tick on every beat, in your headphones only. Count-in plays "
                       "a bar or two of ticks before recording starts, so you know when to come in.",
                       target=lambda w: getattr(w.transport, "click", None)),
                   LessonStep(
                       "Where to start",
                       "Recording starts at the playhead, on the selected track (it is highlighted). Click "
                       "the ruler where you want to begin; the start of a section is a good place.",
                       target=lambda w: w.arrangement.ruler),
                   LessonStep(
                       "Record",
                       "Press ● (or R). Acapella Studio counts you in, then records while the song plays, so you "
                       "can sing along with the other voices. Press ■ or Space when you are done.",
                       task="Record a few bars, then stop.",
                       target=lambda w: w.transport.record,
                       watch=_take_count),
                   LessonStep(
                       "Your first take",
                       "Each recording is called a take, and it appears as a clip on your track. Press Play "
                       "to hear it with the song. Not happy? Ctrl+Z removes it. Or just record again: "
                       "Acapella Studio keeps every take, and the next lesson shows how to keep the best bits of "
                       "each.",
                       target=lambda w: _viewport_rect(w)),
               ], demo=False),

        Lesson("comp", "3. Keep the best bits (comping)",
               "Sing a line a few times, then pick the best stretch of each try. The heart of recording.", 5, [
                   LessonStep(
                       "What comping is",
                       "Nobody sings a whole song perfectly in one go. So you sing a section a few times; "
                       "each try is a take, and Acapella Studio keeps them all. Then you pick the best stretch of "
                       "each take and Acapella Studio joins them into one performance. That is comping (short for "
                       "compiling). The demo's Lead was sung three times, plus a short fix.",
                       prepare=lambda w: (select_lead(w), _show_takes(w, False))),
                   LessonStep(
                       "Show the takes",
                       "Select a track by clicking its name, and its takes appear underneath it, one row "
                       "each.",
                       task="Click the name Lead.",
                       target=lambda w: _header_part(w, "name"),
                       prepare=_select_other_than_lead,
                       done=_lead_lanes_shown,
                       show_me=select_lead),
                   LessonStep(
                       "Keep them open",
                       "The take rows fold away when you select another track. The layers button on the "
                       "Lead pins them open, which is handy while you comp.",
                       task="Click the layers button on the Lead.",
                       target=lambda w: _header_part(w, "takes_pill"),
                       prepare=select_lead,
                       done=_takes_open,
                       show_me=lambda w: _show_takes(w, True)),
                   LessonStep(
                       "One row per take",
                       "Each row under the Lead is one take, named Lead 1, Lead 2 and so on. The bright "
                       "parts are what the song plays now; the dim parts are waiting in reserve. The Lead's "
                       "own row, on top, is the result: the comp.",
                       target=lambda w: _take_lane_rect(w, 0, (0.0, 10_000.0)) or _viewport_rect(w),
                       prepare=lambda w: _show_takes(w, True)),
                   LessonStep(
                       "Listen to one take",
                       "▶ on a take's row plays that take alone, from the playhead, so you can compare "
                       "them. Space stops it.",
                       task="Put the playhead at the Verse and click ▶ on Lead 2.",
                       target=lambda w: _take_headers(w),
                       prepare=lambda w: w.studio.seek_beat(_section_start(w, "Verse", 16.0))),
                   LessonStep(
                       "Rate as you listen",
                       "Give each take stars, so you remember which was best. They are only for you; the "
                       "Show filter on the first row can hide takes below a rating.",
                       task="Click a star on any take.",
                       target=lambda w: _take_headers(w),
                       watch=_lead_stars),
                   LessonStep(
                       "Pick the best stretch",
                       "Drag across a take's row to use that stretch of it. What played there before is "
                       "trimmed back, and the joins are blended so you do not hear them. (A single click on "
                       "a row swaps in that take for just the piece you clicked.)",
                       task="Drag across Lead 3's row over bars 5 to 8.",
                       target=lambda w: _take_lane_rect(w, 2),
                       watch=_lead_comp,
                       show_me=_comp_stretch),
                   LessonStep(
                       "Hear the result",
                       "Play those bars. The Lead's own row shows which take plays where, each take in its "
                       "own colour.",
                       task="Press Play from the Verse.",
                       target=lambda w: w.transport.play,
                       prepare=lambda w: w.studio.seek_beat(_verse_bars(w)[0]),
                       done=_playing,
                       show_me=lambda w: _play_from(w, _verse_bars(w)[0]), show_me_label="Play it"),
                   LessonStep(
                       "A whole take at once",
                       "Double-click a take's row to use all of that take for the section you clicked in. "
                       "Quick when one take is simply the best.",
                       task="Double-click Lead 1's row in the Chorus.",
                       target=lambda w: _take_lane_rect(w, 0, (_section_start(w, "Chorus", 48.0),
                                                                _section_start(w, "Chorus", 48.0) + 32.0)),
                       watch=_lead_comp),
                   LessonStep(
                       "Changed your mind?",
                       "Ctrl+Z undoes the last choice. Nothing you record is ever deleted by comping: every "
                       "take stays in its row, ready to use again.",
                       target=lambda w: w.left_panel.buttons.get("history")),
                   LessonStep(
                       "Try each take in one spot",
                       "Put the playhead on a line you are unsure about and press Ctrl+Up or Ctrl+Down: the "
                       "take under the playhead swaps for the next one, so you can hear each take in "
                       "exactly that place.",
                       target=lambda w: _viewport_rect(w)),
                   LessonStep(
                       "Hide the takes",
                       "When you are happy, unpin the take rows to make room; the comp stays as it is. "
                       "(If you like, right-click a take row and choose Merge the whole comp into one clip "
                       "to join the pieces into one recording, but you never have to.)",
                       task="Click the layers button on the Lead again.",
                       target=lambda w: _header_part(w, "takes_pill"),
                       done=lambda w: not _takes_open(w),
                       show_me=lambda w: _show_takes(w, False)),
               ], timeline=True),

        Lesson("punch", "4. Fix one line (punch-in)",
               "Record again over just a few bars, without singing the whole section.", 2, [
                   LessonStep(
                       "Fixing one line",
                       "One wrong note does not mean singing the whole verse again. Punch-in records only "
                       "between two markers: the song plays, you sing along, and only that stretch is "
                       "recorded. The new take joins the others, ready to comp."),
                   LessonStep(
                       "Turn on Punch",
                       "Punch shows two red markers on the ruler: punch in and punch out. Shift+P turns "
                       "it on and off.",
                       task="Click Punch.",
                       target=lambda w: w.transport.shown(w.transport.punch),
                       prepare=select_lead,
                       done=_punch_on,
                       show_me=lambda w: w.transport.punch.click()),
                   LessonStep(
                       "Put the markers round the line",
                       "Drag along the bar numbers, across just the line to fix, with a little room either side. "
                       "The red markers move there. You can also drag either marker on its own.",
                       task="Drag along the bar numbers at the top.",
                       target=lambda w: w.arrangement.ruler,
                       watch=_punch),
                   LessonStep(
                       "Record the fix",
                       "Press ●. Acapella Studio plays from a bar or two before the markers so you can find the "
                       "pitch, records only between them, and stops by itself. No microphone yet? Skip this "
                       "step.",
                       task="Press ● and sing the line.",
                       target=lambda w: w.transport.record,
                       watch=_take_count),
                   LessonStep(
                       "Punch off",
                       "Turn Punch off again, or the next recording will only record between the markers "
                       "too.",
                       task="Click Punch again.",
                       target=lambda w: w.transport.shown(w.transport.punch),
                       done=lambda w: not _punch_on(w),
                       show_me=lambda w: w.transport.punch.click()),
               ], timeline=True),

        Lesson("pitch", "5. Tune a note",
               "See every note you sang, move a flat one, or tune a whole section.", 3, [
                   LessonStep(
                       "The Pitch editor",
                       "Pitch shows what you actually sang on the selected track, note by note.",
                       task="Click the Pitch tab.",
                       target=lambda w: _tab(w, w.pitch_editor),
                       prepare=select_lead,
                       done=lambda w: _page_shown(w, w.pitch_editor),
                       show_me=lambda w: _open_page(w, w.pitch_editor)),
                   LessonStep(
                       "Blobs are notes",
                       "Each blob is one note you sang, at its height on the piano keys. The thin line "
                       "through it is your exact pitch, wobbles and all. The outlined bars behind are the "
                       "written notes: where each note should be.",
                       target=lambda w: w.pitch_editor,
                       prepare=lambda w: _open_page(w, w.pitch_editor)),
                   LessonStep(
                       "Move a note",
                       "Drag a blob up or down to move that note to another pitch; it snaps to the nearest "
                       "note. Hold Alt while dragging for small steps. Only that note changes.",
                       task="Drag one blob up or down.",
                       target=lambda w: w.pitch_editor,
                       prepare=lambda w: _open_page(w, w.pitch_editor),
                       watch=_note_edits),
                   LessonStep(
                       "Compare",
                       "Play the bars you changed. Ctrl+Z puts the note back, so you can hear before and "
                       "after."),
                   LessonStep(
                       "Tune a whole section",
                       "Auto-tune pulls every note of a take towards the written notes (or the nearest "
                       "note in the key), keeping your vibrato. It lives in Pitch tools, the drawer at the "
                       "right edge of the editor: tick Correct all notes, or pick a preset (Gentle sounds "
                       "natural, Hard sounds robotic). Tune > Tune this section (Ctrl+T) tunes every voice "
                       "in the section at once.",
                       task="Tick Correct all notes, or press Ctrl+T.",
                       prepare=_open_pitch_tools,
                       target=_pitch_tools_target,
                       watch=_tuning,
                       show_me=lambda w: w._tune_section(), show_me_label="Tune this section"),
               ]),

        Lesson("harmony", "6. Write a harmony",
               "Read the written parts and let the Co-writer suggest a harmony you can sing.", 3, [
                   LessonStep(
                       "The written music",
                       "Notes shows the written part of the selected track as a piano roll: each block is a "
                       "note, higher is higher, longer is longer, with the words underneath. It is what you "
                       "sing against.",
                       task="Click the Notes tab.",
                       target=lambda w: _tab(w, w.note_editor),
                       prepare=select_lead,
                       done=lambda w: _page_shown(w, w.note_editor),
                       show_me=lambda w: _open_page(w, w.note_editor)),
                   LessonStep(
                       "Change the notes",
                       "Drag a note up or down to change its pitch, or sideways to move it. Double-click an "
                       "empty spot to add a note, and right-click a note to delete it. Press D for the "
                       "pencil if you want to write a lot of notes, V to go back. Ctrl+Z undoes anything.",
                       prepare=lambda w: _open_page(w, w.note_editor),
                       target=lambda w: getattr(w.note_editor, "canvas", None)),
                   LessonStep(
                       "Ask the Co-writer",
                       "The Co-writer suggests notes: a harmony above or below the tune, a bass line, an "
                       "ending. The switch at its top says what it works on: Selected notes or the Whole "
                       "section.",
                       task="Open the Co-writer, the strip at the right edge of the Notes editor.",
                       prepare=lambda w: _open_page(w, w.note_editor),
                       target=lambda w: (getattr(w.note_editor, "drawer", None).buttons.get("cowriter")
                                         if getattr(w.note_editor, "drawer", None) is not None else None),
                       done=lambda w: getattr(getattr(w.note_editor, "cowriter", None), "isVisible",
                                              lambda: False)(),
                       show_me=lambda w: w.note_editor.drawer.open("cowriter")
                       if hasattr(w.note_editor.drawer, "open") else None),
                   LessonStep(
                       "Three ideas",
                       "Click Harmonize. Three ideas arrive, A, B and C, shown as see-through notes in the "
                       "roll. Nothing in your song has changed yet. Play one to hear it with the song, and "
                       "click another card to compare.",
                       target=lambda w: getattr(w.note_editor, "cowriter", None),
                       prepare=_open_cowriter),
                   LessonStep(
                       "Keep one",
                       "Accept writes the idea into the song (the line above Accept says where: often a new "
                       "track). Reject clears the ideas. Then record yourself singing the new part, as in "
                       "lesson 2.",
                       task="Accept an idea you like.",
                       prepare=_open_cowriter,
                       target=lambda w: getattr(getattr(w.note_editor, "cowriter", None), "accept_button",
                                                None) or getattr(w.note_editor, "cowriter", None),
                       watch=_written),
                   LessonStep(
                       "A whole arrangement",
                       "Have only a tune? Song > Arrange my melody writes every other voice for it, in a "
                       "style you choose (pop, barbershop, gospel and more).",
                       target=lambda w: _menu_rect(w, "Song")),
               ]),

        Lesson("mix", "7. Mix the voices",
               "Balance the voices, place them left and right, add reverb.", 3, [
                   LessonStep(
                       "The Mixer",
                       "Mixing is setting how loud each voice is and where it sits, so they blend.",
                       task="Click the Mixer tab.",
                       target=lambda w: _tab(w, w.mixer),
                       done=lambda w: _page_shown(w, w.mixer),
                       show_me=lambda w: _open_page(w, w.mixer)),
                   LessonStep(
                       "Faders",
                       "Each column (a channel strip) is one track. Its slider, the fader, sets the "
                       "volume: drag it down to make that voice quieter. Double-click a fader to put it "
                       "back to 0 dB (unchanged).",
                       task="Drag one fader down a little while the song plays.",
                       target=lambda w: w.mixer,
                       prepare=lambda w: _open_page(w, w.mixer),
                       watch=_levels),
                   LessonStep(
                       "Left and right",
                       "Pan places a voice from left to right in the headphones. Spreading the harmonies a "
                       "little apart makes each one easier to hear; keep the Lead and bass in the middle.",
                       target=lambda w: w.mixer,
                       prepare=lambda w: _open_page(w, w.mixer)),
                   LessonStep(
                       "Effects",
                       "Effects change a sound. The two everyone uses: reverb (the sound of a room or hall) "
                       "and EQ (more or less bass and treble). Click FX on a strip to see that track's "
                       "effects and add one. The demo already sends every voice to a Hall reverb.",
                       target=lambda w: w.mixer,
                       prepare=lambda w: _open_page(w, w.mixer),
                       watch=_effects),
                   LessonStep(
                       "Changes over time",
                       "To make something change during the song (the keys fade in for the chorus, say), "
                       "use automation: the automation button on a track draws a line for its volume, pan "
                       "or any effect knob. It is one of the extras that Advanced, at the top right, shows.",
                       target=lambda w: (_header_part(w, "automation") if w.transport.advanced
                                         else w.transport.view_switch)),
               ]),

        Lesson("share", "8. Save and share",
               "Keep your song safe and make an audio file to send.", 2, [
                   LessonStep(
                       "Save",
                       "Ctrl+S saves the song: a folder with every take in it. Acapella Studio also keeps a backup "
                       "every few minutes, and offers it back if the computer crashes.",
                       target=lambda w: _menu_rect(w, "File")),
                   LessonStep(
                       "Export",
                       "File > Export (Ctrl+E) mixes the whole song into one audio file, WAV or MP3, ready "
                       "to send to anyone or put online. It is the song as you hear it, with your mix and "
                       "effects.",
                       target=lambda w: _menu_rect(w, "File")),
                   LessonStep(
                       "Where next",
                       "That is the whole journey: record, comp, tune, harmonize, mix, export. When you "
                       "are stuck, Ctrl+K finds any command by name, hovering a button says what it does, "
                       "and Help > Glossary explains every word. Have fun singing!",
                       target=lambda w: _menu_rect(w, "Help")),
               ], demo=False),
    ]


# ------------------------------------------------------------------------------------- the lesson song
def lessons_folder() -> Path:
    from .. import demo_song

    return demo_song.demo_folder() / "Lessons"


def lesson_song(progress=None) -> Path:
    """A fresh copy of the demo song for a lesson, in the lessons folder. Older lesson copies are removed
    when nothing holds them (the one open now may be held; it goes next time)."""
    import uuid

    from .. import demo_song

    src = demo_song.ensure_demo(progress)
    folder = lessons_folder()
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.acapproj"):
        shutil.rmtree(old, ignore_errors=True)
    dst = folder / f"{demo_song.TITLE} lesson {uuid.uuid4().hex[:6]}.acapproj"
    tmp = folder / f".{uuid.uuid4().hex[:8]}.tmp"
    try:
        shutil.copytree(src, tmp)
        tmp.rename(dst)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dst


def is_lesson_song(window) -> bool:
    folder = getattr(window.studio.session, "folder", None)
    try:
        return folder is not None and Path(folder).resolve().parent == lessons_folder().resolve()
    except OSError:
        return False


# -------------------------------------------------------------------------------------- on the window
class Ring(QWidget):
    """A ring round the control a step is about. Clicks go straight through to the window."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.hole = QRect()
        self.phase = 0

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        if self.hole.isNull():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        glow = 70 + 50 * abs((self.phase % 20) - 10) // 10
        p.setPen(QPen(theme.c(theme.WARM, glow), 9))
        p.drawRoundedRect(self.hole, 8, 8)
        p.setPen(QPen(theme.c(theme.WARM), 3))
        p.drawRoundedRect(self.hole, 8, 8)
        p.end()


class CoachCard(QFrame):
    """The card that says what to do now: the step, a "Try it" line, Show me, Back / Skip / Next."""

    def __init__(self, window, coach: "Coach") -> None:
        super().__init__(window)
        self.coach = coach
        self.setObjectName("lessonCard")
        self.setStyleSheet(
            f"#lessonCard{{background:{theme.BG_RAISED};border:2px solid {theme.WARM};"
            f"border-radius:{theme.RADIUS_PANEL}px;}}")
        box = QVBoxLayout(self)
        box.setContentsMargins(theme.SPACE_L, theme.SPACE_M, theme.SPACE_L, theme.SPACE_M)
        box.setSpacing(theme.SPACE_S)
        head = QHBoxLayout()
        self.lesson = QLabel("")
        self.lesson.setProperty("role", "caption")
        head.addWidget(self.lesson, 1)
        from . import icons

        self.close_button = QPushButton()
        self.close_button.setIcon(icons.icon("close", theme.TEXT_DIM))
        self.close_button.setProperty("role", "ghost")
        self.close_button.setFixedSize(28, 24)
        self.close_button.setAccessibleName("Stop the lesson")
        self.close_button.setToolTip("Stop this lesson (the Learn page starts it again)")
        self.close_button.clicked.connect(coach.stop)
        head.addWidget(self.close_button)
        box.addLayout(head)
        self.title = QLabel("")
        self.title.setProperty("role", "title")
        self.title.setWordWrap(True)
        box.addWidget(self.title)
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.text.setFixedWidth(380)
        box.addWidget(self.text)
        self.task = QLabel("")
        self.task.setWordWrap(True)
        self.task.setFixedWidth(380)
        self.task.setStyleSheet(f"color:{theme.WARM};font-weight:600;")
        box.addWidget(self.task)
        row = QHBoxLayout()
        self.show_me = QPushButton("Show me")
        self.show_me.setProperty("role", "ghost")
        self.show_me.setToolTip("Do this step for me")
        self.show_me.clicked.connect(coach.show_me)
        row.addWidget(self.show_me)
        row.addStretch(1)
        self.back = QPushButton("Back")
        self.back.setToolTip("Go back to the previous step")
        self.back.clicked.connect(lambda: coach.go(coach.index - 1))
        self.next = QPushButton("Next")
        self.next.setToolTip("Go on to the next step")
        self.next.setProperty("role", "primary")
        self.next.clicked.connect(lambda: coach.go(coach.index + 1))
        row.addWidget(self.back)
        row.addWidget(self.next)
        box.addLayout(row)
        # Dragged by its body, out of the way of whatever it covers.
        self._drag: QPoint | None = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag the card anywhere")
        self.moved = False

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._drag is not None:
            self.move(self.mapToParent(event.position().toPoint() - self._drag))
            self.moved = True

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        self._drag = None


class Coach:
    """Runs one lesson on the window: the ring, the card, and the check that moves on when a step is done."""

    POLL_MS = 250
    #: How long "Done!" shows before the next step.
    CHEER_MS = 900

    def __init__(self, window, lesson: Lesson, on_finish: Callable[[Lesson, bool], None] | None = None) -> None:
        self.window = window
        self.lesson = lesson
        self.on_finish = on_finish
        self.index = 0
        self._baseline = None
        self._cheering = False
        self.finished = False
        self.ring = Ring(window)
        self.card = CoachCard(window, self)
        self.timer = QTimer(self.card)
        self.timer.setInterval(self.POLL_MS)
        self.timer.timeout.connect(self.tick)
        self.ring.setGeometry(window.rect())
        self.ring.show()
        self.card.show()
        self.go(0)
        self.timer.start()

    # -- steps
    @property
    def step(self) -> LessonStep:
        return self.lesson.steps[self.index]

    def go(self, index: int) -> None:
        if self.finished:
            return
        if index >= len(self.lesson.steps):
            self.stop(completed=True)
            return
        self.index = max(0, index)
        self._cheering = False
        step = self.step
        if step.prepare is not None:
            try:
                step.prepare(self.window)
            except Exception:  # noqa: BLE001 - a lesson never breaks the window
                pass
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        self._baseline = self._watch()
        card = self.card
        card.lesson.setText(f"{self.lesson.title}  ·  step {self.index + 1} of {len(self.lesson.steps)}")
        card.title.setText(step.title)
        card.text.setText(step.text)
        card.task.setText(f"Try it: {step.task}" if step.task else "")
        for label in (card.text, card.task):
            # A wrapped label's own size hint can be a line short inside the card: ask for its real height.
            label.setMinimumHeight(label.heightForWidth(label.width()) if label.text() else 0)
        card.task.setVisible(bool(step.task))
        card.task.setStyleSheet(f"color:{theme.WARM};font-weight:600;")
        card.show_me.setVisible(step.show_me is not None)
        card.show_me.setText(step.show_me_label)
        card.back.setEnabled(self.index > 0)
        last = self.index == len(self.lesson.steps) - 1
        card.next.setText("Finish" if last else ("Skip" if step.task else "Next"))
        card.next.setToolTip("Finish this lesson" if last else
                             ("Go on without doing this step" if step.task else "Go on to the next step"))
        card.moved = False
        # A condition that already holds (audio set up before the lesson) is not a reason to wait.
        if step.done is not None and self._is_done():
            card.task.setText(f"✓ Already done. {step.task}")
            card.task.setStyleSheet(f"color:{theme.PLAY};font-weight:600;")
            card.next.setText("Finish" if last else "Next")
        self.refit()

    def _watch(self):
        watch = self.step.watch
        if watch is None:
            return None
        try:
            return watch(self.window)
        except Exception:  # noqa: BLE001
            return None

    def _is_done(self) -> bool:
        step = self.step
        try:
            if step.done is not None:
                return bool(step.done(self.window))
            if step.watch is not None:
                return self._watch() != self._baseline
        except Exception:  # noqa: BLE001
            return False
        return False

    def tick(self) -> None:
        if self.finished:
            return
        self.ring.phase += 1
        self.refit()
        step = self.step
        if self._cheering or not step.task or (step.done is None and step.watch is None):
            return
        if self.card.task.text().startswith("✓"):
            return                                  # done before it began: wait for Next
        if self._is_done():
            self._cheering = True
            self.card.task.setText("✓ Nice, that's it.")
            self.card.task.setStyleSheet(f"color:{theme.PLAY};font-weight:600;")
            index = self.index
            QTimer.singleShot(self.CHEER_MS, lambda: self.index == index and self._cheering and
                              self.go(index + 1))

    def show_me(self) -> None:
        step = self.step
        if step.show_me is None:
            return
        try:
            step.show_me(self.window)
        except Exception:  # noqa: BLE001
            pass

    # -- placing
    def target_rect(self) -> QRect:
        target = None
        if self.step.target is not None:
            try:
                target = self.step.target(self.window)
            except Exception:  # noqa: BLE001 - a missing control: the card sits in the middle
                target = None
        if isinstance(target, QRect):
            rect = target
        elif isinstance(target, QWidget):
            rect = _rect(self.window, target)
        else:
            rect = QRect()
        return rect.adjusted(-5, -5, 5, 5) if not rect.isNull() else QRect()

    def refit(self) -> None:
        if self.finished:
            return
        window = self.window
        if self.ring.geometry() != window.rect():
            self.ring.setGeometry(window.rect())
        hole = self.target_rect()
        self.ring.hole = hole
        self.ring.raise_()
        self.ring.update()
        card = self.card
        card.adjustSize()
        card.raise_()
        if card.moved:
            return
        size = card.sizeHint()
        w, h = window.width(), window.height()
        if hole.isNull():
            x, y = w - size.width() - 24, 70
        else:
            # Beside the target where there is room (right, then left), else below or above it.
            x, y = hole.right() + 16, hole.top()
            if x + size.width() > w - 10:
                x = hole.left() - size.width() - 16
            if x < 10:
                x = min(max(10, hole.left()), w - size.width() - 10)
                y = hole.bottom() + 14
                if y + size.height() > h - 10:
                    y = hole.top() - size.height() - 14
            if hole.height() > h // 2 or hole.width() > w // 2:
                # A big area (the lanes, an editor): the card in its top-right corner, inside it.
                x = min(hole.right(), w) - size.width() - 20
                y = max(hole.top(), 60) + 20
        x = max(10, min(x, w - size.width() - 10))
        y = max(10, min(y, h - size.height() - 10))
        card.setGeometry(x, y, size.width(), size.height())

    def stop(self, completed: bool = False) -> None:
        if self.finished:
            return
        self.finished = True
        self.timer.stop()
        self.ring.hide()
        self.card.hide()
        self.ring.deleteLater()
        self.card.deleteLater()
        if self.on_finish is not None:
            self.on_finish(self.lesson, completed)


# --------------------------------------------------------------------------------- the Learn page
class LessonRow(QFrame):
    startRequested = Signal(str)

    def __init__(self, lesson: Lesson, done: bool) -> None:
        super().__init__()
        self.lesson = lesson
        self.setObjectName("lessonRow")
        self.setStyleSheet(f"#lessonRow{{background:{theme.BG_RAISED};border:1px solid {theme.LINE};"
                           f"border-radius:{theme.RADIUS_PANEL}px;}}")
        box = QVBoxLayout(self)
        box.setContentsMargins(theme.SPACE_M, theme.SPACE_S, theme.SPACE_M, theme.SPACE_S)
        box.setSpacing(2)
        top = QHBoxLayout()
        self.title = QLabel(lesson.title)
        self.title.setStyleSheet("font-weight:600;")
        self.title.setWordWrap(True)
        top.addWidget(self.title, 1)
        self.tick = QLabel("✓" if done else "")
        self.tick.setStyleSheet(f"color:{theme.PLAY};font-weight:700;")
        self.tick.setToolTip("You finished this lesson")
        top.addWidget(self.tick)
        box.addLayout(top)
        blurb = QLabel(lesson.blurb)
        blurb.setWordWrap(True)
        blurb.setProperty("role", "caption")
        box.addWidget(blurb)
        bottom = QHBoxLayout()
        minutes = QLabel(f"About {lesson.minutes} minutes")
        minutes.setProperty("role", "caption")
        bottom.addWidget(minutes, 1)
        self.start = QPushButton("Again" if done else "Start")
        self.start.setProperty("role", "ghost" if done else "primary")
        self.start.setToolTip(("Starts on a fresh copy of the demo song: your own songs are not touched"
                               if lesson.demo else "Works on the song you have open"))
        self.start.clicked.connect(lambda: self.startRequested.emit(lesson.key))
        bottom.addWidget(self.start)
        box.addLayout(bottom)


class LearnPage(QWidget):
    """The Learn page of the left sidebar: every lesson, a tick on the finished ones, and the quick tour."""

    startRequested = Signal(str)
    tourRequested = Signal()
    glossaryRequested = Signal()

    def __init__(self, done: list[str] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        self.box = QVBoxLayout(body)
        self.box.setContentsMargins(theme.SPACE_S, theme.SPACE_S, theme.SPACE_S, theme.SPACE_S)
        self.box.setSpacing(theme.SPACE_S)
        intro = QLabel("New to recording? Start with lesson 1. Each lesson walks you through the real thing, "
                       "step by step, and waits while you try it. Lessons use a copy of the demo song, so "
                       "your own songs are never changed.")
        intro.setWordWrap(True)
        self.box.addWidget(intro)
        links = QHBoxLayout()
        tour = QPushButton("Quick tour")
        tour.setProperty("role", "ghost")
        tour.setToolTip("One minute: what each main control is for (no clicking needed)")
        tour.clicked.connect(self.tourRequested.emit)
        glossary = QPushButton("Glossary")
        glossary.setProperty("role", "ghost")
        glossary.setToolTip("Every word Acapella Studio uses, explained (Help > Glossary)")
        glossary.clicked.connect(self.glossaryRequested.emit)
        links.addWidget(tour)
        links.addWidget(glossary)
        links.addStretch(1)
        self.box.addLayout(links)
        self.rows: dict[str, LessonRow] = {}
        self._rows_at = self.box.count()
        self.set_done(done or [])
        self.box.addStretch(1)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

    def set_done(self, done: list[str]) -> None:
        for row in self.rows.values():
            self.box.removeWidget(row)
            row.deleteLater()
        self.rows.clear()
        for i, lesson in enumerate(lessons()):
            row = LessonRow(lesson, lesson.key in done)
            row.startRequested.connect(self.startRequested.emit)
            self.box.insertWidget(self._rows_at + i, row)
            self.rows[lesson.key] = row

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(320, 600)


def lesson_by_key(key: str) -> Lesson | None:
    return next((lesson for lesson in lessons() if lesson.key == key), None)


def start(window, key: str) -> Coach | None:
    """Start lesson ``key`` on the window: a fresh demo copy first if it needs one. None if it could not."""
    lesson = lesson_by_key(key)
    if lesson is None:
        return None
    current = getattr(window, "_coach", None)
    if current is not None:
        current.stop()
    tour = getattr(window, "_tour", None)
    if tour is not None:
        tour.finish()
    if lesson.demo and not _open_lesson_song(window):
        return None

    def finished(done_lesson: Lesson, completed: bool) -> None:
        if getattr(window, "_coach", None) is coach:
            window._coach = None
        if completed:
            prefs = window.studio.prefs
            done = list(getattr(prefs, "lessons_done", []) or [])
            if done_lesson.key not in done:
                done.append(done_lesson.key)
                prefs.lessons_done = done
                prefs.save()
            page = getattr(window, "learn_page", None)
            if page is not None:
                page.set_done(done)
                window.left_panel.open("learn")          # the tick, and the next lesson
            window.statusBar().showMessage(f"Lesson finished: {done_lesson.title}. Well done!", 6000)

    if lesson.timeline:
        timeline_room(window)
    if window.width() < 1600 and not window.left_panel.folded:
        window.left_panel.fold()              # the card says it all; the tracks need the width
    coach = Coach(window, lesson, finished)
    window._coach = coach
    return coach


def _open_lesson_song(window) -> bool:
    """Open a fresh copy of the demo for a lesson. A lesson copy on screen is replaced without asking."""
    from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

    if is_lesson_song(window):
        window.studio.session.mark_clean()          # a lesson copy is scratch paper
    elif not window._confirm_discard():
        return False
    dialog = QProgressDialog("Getting the lesson song ready...", "", 0, 0, window)
    dialog.setWindowTitle("Learn Acapella Studio")
    dialog.setCancelButton(None)
    dialog.setMinimumDuration(400)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    QApplication.processEvents()
    try:
        path = lesson_song()
        window.studio.open_project(path)
    except Exception as exc:  # noqa: BLE001
        dialog.close()
        QMessageBox.warning(window, "Learn Acapella Studio",
                            f"Acapella Studio could not open the lesson song.\n\n{exc}")
        return False
    dialog.close()
    QApplication.processEvents()
    return True
