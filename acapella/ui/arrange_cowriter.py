"""The co-writer docked beside the arrangement: the same panel as beside the Notes roll,
working on a stretch of the song across tracks instead of a selection of notes.

The stretch is, in order: the loop brace if one is set, the selected section, the
section under the playhead, else the four bars from the playhead's bar. The tune the
ideas are built on is the selected track's part if it sings in that stretch, else the
highest-sounding part that does (the melody, usually). Harmonize, Bassline and the rest
then write onto the other tracks -- or new ones -- exactly as they do from the roll, and
their ghost notes are drawn in the arrangement on the track each idea would land on.

:class:`ArrangeHost` stands in for the Notes editor the panel was built against: it
answers ``canvas.part``, ``canvas.selected`` and ``canvas.set_ghost_lanes`` from the
arrangement, so the panel itself is unchanged.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..compose import coassist as CA


class ArrangeHost(QObject):
    """The arrangement, as the co-writer panel sees an editor."""

    changed = Signal()
    empty_hint = "Select a section, or a track with notes there."

    def __init__(self, studio, arrangement, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.arrangement = arrangement

    # the panel reads ``editor.canvas``; the host is its own canvas
    @property
    def canvas(self):
        return self

    pattern = None

    # -- the stretch of song -----------------------------------------------------------
    def span(self) -> tuple[float, float, str]:
        """(start beat, end beat, what it is) the ideas are for."""
        project = self.studio.project
        playback = getattr(self.studio, "playback", None)
        rng = getattr(playback, "loop_range", None)
        if rng is not None and rng[1] > rng[0]:
            return float(rng[0]), float(rng[1]), "the loop"
        lanes = self.arrangement.lanes
        section = project.section_by_id(lanes.selected_section) if lanes.selected_section else None
        if section is None:
            section = project.section_at(float(self.studio.position_beat))
        if section is not None:
            return float(section.start_beat), float(section.end_beat), section.name
        tm = project.score.tempo_map
        bar, _beat = tm.beat_to_bar(float(self.studio.position_beat))
        return float(tm.bar_to_beat(bar)), float(tm.bar_to_beat(bar + 4)), f"bars {bar + 1}–{bar + 4}"

    def _notes_in(self, part, a: float, b: float):
        return [n for n in part.notes if n.end_beat > a + 1e-6 and n.start_beat < b - 1e-6]

    @property
    def part(self):
        """The tune: the selected track's part if it has notes in the stretch, else the
        part with the highest median pitch there."""
        project = self.studio.project
        a, b, _what = self.span()
        chosen = project.track_by_id(self.arrangement.lanes.selected_track or "")
        if chosen is not None:
            part = project.part_for_track(chosen)
            if part is not None and self._notes_in(part, a, b):
                return part
        best, height = None, -1.0
        for track in project.tracks:
            part = project.part_for_track(track)
            notes = self._notes_in(part, a, b) if part is not None else []
            if not notes:
                continue
            pitches = sorted(n.pitch for n in notes)
            median = pitches[len(pitches) // 2]
            if median > height:
                best, height = part, median
        return best

    @property
    def selected(self) -> set[str]:
        part = self.part
        if part is None:
            return set()
        a, b, _what = self.span()
        return {n.id for n in self._notes_in(part, a, b)}

    def span_text(self) -> str:
        a, b, what = self.span()
        part = self.part
        track = self.studio.track_for_part(part.id) if part is not None else None
        others = sum(1 for t in self.studio.project.tracks if t is not track)
        tune = track.name if track else "the tune"
        more = "" if not others else f" + {others} other track{'s' if others != 1 else ''}"
        return f"{what} · {CA._bar_span(self.studio.project, a, b)} · {tune}{more}"

    # -- ghosts in the arrangement --------------------------------------------------------
    def set_ghost(self, _ghosts) -> None:
        self.arrangement.lanes.set_ghost([])

    def set_ghost_lanes(self, suggestion, colours) -> None:
        lanes = self.arrangement.lanes
        if suggestion is None:
            lanes.set_ghost([])
            return
        project = self.studio.project
        part = self.part
        home = self.studio.track_for_part(part.id) if part is not None else None
        panel = getattr(self, "panel", None)
        dest = panel.destination_key() if panel is not None else "new"
        items = []
        for k, lane in enumerate(suggestion.lanes):
            target = project.track_by_id(lane.target_track_id) if lane.target_track_id else None
            if dest == "new" or target is None:
                # A new track does not exist yet: the idea is drawn over the tune, named.
                on, label = home, f"{lane.name} (new track)"
            else:
                on, label = target, ("" if target is home else f"{lane.name} (idea)")
            if on is None:
                continue
            items.append({"track_id": on.id, "label": label, "colour": colours[k % len(colours)],
                          "notes": [(a, b, p) for a, b, p, *_x in lane.notes]})
        lanes.set_ghost(items)
        if items:
            # Where the ideas are drawn has to be on screen, or comparing them shows nothing.
            hbar = self.arrangement.scroll.horizontalScrollBar()
            x = lanes.x_of(suggestion.start)
            if not hbar.value() <= x < hbar.value() + self.arrangement.scroll.viewport().width() - 40:
                self.arrangement.scroll_to_beat(suggestion.start)   # only when it is off screen
            vbar = self.arrangement.scroll.verticalScrollBar()
            first = lanes.lane_of(items[0]["track_id"])
            if first is not None and not (vbar.value() <= first[0] < vbar.value()
                                          + self.arrangement.scroll.viewport().height() - 20):
                vbar.setValue(max(0, first[0] - 10))

    def ideas_note(self, suggestion, dest: str) -> str:
        """What the panel says after the ideas arrive: where to see them, what Accept does."""
        part = self.part
        home = self.studio.track_for_part(part.id) if part is not None else None
        lanes = len(suggestion.lanes) if suggestion is not None else 0
        if dest == "new" and lanes:
            on = f" over {home.name}" if home is not None else ""
            adds = f"{lanes} new track{'s' if lanes != 1 else ''}"
            return f"Drawn{on} in the song. Space to hear; Accept adds {adds}."
        return "Drawn on their tracks in the song. Space to hear, ← → to compare."

    def refresh(self) -> None:
        self.arrangement.refresh()


class ScopeHost(QObject):
    """The one Co-writer's two scopes behind a single editor face.

    ``"notes"``: the selected notes of the track open in the Notes tab (ghosts drawn in the roll).
    ``"section"``: the selected section or loop, across every track (ghosts drawn in the arrangement).
    The panel only ever talks to this host; everything it asks is answered by the scope in use.
    """

    changed = Signal()

    def __init__(self, studio, arrangement, note_editor=None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.song = ArrangeHost(studio, arrangement, self)
        self.song.changed.connect(self.changed)
        self.notes = note_editor
        if note_editor is not None and hasattr(note_editor, "changed"):
            note_editor.changed.connect(self.changed)
        self.scope = "section" if note_editor is None else "notes"

    @property
    def panel(self):
        return getattr(self.song, "panel", None)

    @panel.setter
    def panel(self, value) -> None:
        self.song.panel = value

    @property
    def target(self):
        return self.notes if (self.scope == "notes" and self.notes is not None) else self.song

    def set_scope(self, scope: str) -> None:
        self.scope = "notes" if (scope == "notes" and self.notes is not None) else "section"

    @property
    def canvas(self):
        return self.target.canvas

    @property
    def empty_hint(self) -> str:
        if self.target is self.notes:
            return "Select some notes in the Notes tab (or leave the playhead in a section)."
        return self.song.empty_hint

    def __getattr__(self, name):
        # span_text / ideas_note belong to the section scope only: the panel asks with getattr(..., None).
        if name in ("span_text", "ideas_note"):
            return getattr(self.target, name, None)
        raise AttributeError(name)

    def refresh(self) -> None:
        target = self.target
        if hasattr(target, "refresh"):
            target.refresh()


def make_panel(studio, arrangement, note_editor=None):
    """The one Co-writer panel: on the selected notes (Notes tab) or the selected section (across tracks)."""
    from .cowriter_panel import CowriterPanel

    host = ScopeHost(studio, arrangement, note_editor)
    panel = CowriterPanel(studio, host)
    panel.host = host
    host.panel = panel
    return panel
