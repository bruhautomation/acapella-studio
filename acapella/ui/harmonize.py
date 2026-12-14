"""Harmonize a selection straight into new tracks (the engine call, no dialog).

The Harmonize button and menu entry now open the co-writer panel (ui/cowriter_panel.py), which offers three
harmonies as ghost notes to hear before anything is written; the old dialog is retired. :func:`harmonize`
stays for scripts and tests: the arranging engine (compose/theory) on the chosen notes, each voice a new
track named "... (harmony)", one undo step. Nothing is sent to Claude.
"""
from __future__ import annotations

from ..compose import arranger as A
from ..compose.theory import engine as EN
from ..compose.theory import grid as G


def harmonize(studio, part_id: str, note_ids: set[str] | None, style: str, voices: int, complexity: str = "medium",
              syllables: str | None = None) -> tuple[list[str], EN.Result]:
    """Harmonize the chosen notes of a part: new tracks under it, one undo step. Returns (track ids, result)."""
    project = studio.project
    part = project.score.part_by_id(part_id)
    if part is None:
        raise A.ArrangeError("No part to harmonize.")
    notes = sorted((n for n in part.notes if not note_ids or n.id in note_ids), key=lambda n: n.start_beat)
    if len(notes) < 2:
        raise A.ArrangeError("Select at least two notes (or none, for the whole part).")
    score = project.score
    root, mode = score.key_root, score.key_mode
    if not any(n.pitch % 12 == root for n in notes):              # the song's key does not fit: read it here
        root, mode, _r = G.detect_key([n.pitch for n in notes], [n.duration for n in notes], notes[-1].pitch)
    song = A.Song(notes, score.tempo_map, root, mode, [], project.name)
    spec = A.Spec.for_style(style)
    spec.voices, spec.complexity, spec.perc = voices, complexity, False
    if syllables:
        spec.syllables = syllables
    import statistics

    spec.melody_from_top = A.default_melody_voice(spec, statistics.median(n.pitch for n in notes))
    res = EN.arrange(song, spec)
    for v in res.arrangement.voices:                               # tracks named for what they are
        if not v.plan.melody:
            v.plan.name = f"{v.plan.name} (harmony)"
    made = A.apply_arrangement(studio, res.arrangement, song)
    return made, res
