"""Claude as the director, not the composer: it chooses among what the engine offers and sets the knobs.

The engine has already arranged the song (in milliseconds). The director gets a compact brief -- the style, the
key, the sections, and for each section the engine's best progressions as roman numerals -- and answers in a
few hundred tokens of JSON: which progression per section, the energy of each section, how busy the harmony
should be, the texture, and a one-line reason. :func:`knobs_from` turns that into engine :class:`Knobs`; the
engine solves again and the result is offered as *Claude's take* beside the engine's own. Claude never writes
notes and is never a step the user has to wait for.

Streamed on a fast model at low effort (claude_tasks.ask_stream); tests pass ``ask``.
"""
from __future__ import annotations

import json
import threading
from typing import Callable

from .. import arranger as A
from .engine import Knobs, Result

MODEL = "claude-sonnet-5-5"
EFFORT = "low"


def brief(song: A.Song, spec: A.Spec, result: Result, voices: list[str]) -> str:
    style = A.STYLE_BY_KEY.get(spec.style, A.STYLES[0])
    tm = song.tempo_map
    sig = tm.signature_at_bar(tm.beat_to_bar(song.start)[0])
    from .chords import NAMES

    lines = [f"STYLE: {style.name}. {style.how}",
             f"KEY: {NAMES[result.tonic]} {result.mode}; {sig.numerator}/{sig.denominator}; "
             f"complexity {spec.complexity}; feel {spec.feel}.",
             f"VOICES (top to bottom): {', '.join(voices)}.", "", "SECTIONS and the engine's progressions "
             "(roman numerals, one per chord; option 0 is the engine's choice):"]
    for name, alts in result.alternatives.items():
        lines.append(f"- {name}:")
        for i, s in enumerate(alts):
            lines.append(f"    {i}: {s[:180]}")
    if spec.notes.strip():
        lines.append(f"\nTHE USER ASKS: {spec.notes.strip()}")
    lines.append("""
You are the arranger directing a music engine. Do not write notes. Choose, per section, the progression that
best serves the style and the song's shape (contrast between sections, a lift into the chorus, a satisfying
cadence), the section's energy (0 quiet .. 1 full), whether harmony should move slower or faster
(harmonic_rhythm 0.6..1.5), and which voices should sing more simply where.
Answer with JSON only, no prose:
{"sections": [{"name": "<section>", "progression": <option number>, "energy": <0..1>}],
 "harmonic_rhythm": <0.6..1.5>, "texture": "<'' | pads | homophonic>",
 "simpler": [{"voice": "<voice>", "section": "<section or *>"}],
 "why": "<one sentence>"}""")
    return "\n".join(lines)


def knobs_from(data: dict, result: Result, voices: list[str], base: Knobs | None = None) -> tuple[Knobs, str]:
    """Claude's JSON -> engine knobs, keeping only what makes sense (unknown names and out-of-range values are
    dropped or clamped)."""
    k = (base or Knobs()).copy()
    for sec in data.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        name = str(sec.get("name", ""))
        if name not in result.alternatives:
            continue
        try:
            idx = int(sec.get("progression", 0))
        except (TypeError, ValueError):
            idx = 0
        k.progression[name] = max(0, min(idx, len(result.alternatives[name]) - 1))
        if "energy" in sec:
            try:
                k.energy[name] = max(0.0, min(1.0, float(sec["energy"])))
            except (TypeError, ValueError):
                pass
    try:
        k.harmonic_rhythm = max(0.6, min(1.5, float(data.get("harmonic_rhythm", 1.0))))
    except (TypeError, ValueError):
        pass
    tex = str(data.get("texture") or "")
    if tex in ("pads", "homophonic"):
        k.texture = tex
    for s in data.get("simpler") or []:
        if isinstance(s, dict) and s.get("voice") in voices:
            sec = str(s.get("section") or "*")
            k.simpler.setdefault(s["voice"], set()).add(sec if sec in result.alternatives or sec == "*" else "*")
    why = str(data.get("why") or "").strip()[:240]
    k.log.append("Claude: " + (why or "directed the engine"))
    return k, why


def direct(song: A.Song, spec: A.Spec, result: Result, prefs, voices: list[str],
           cancel: threading.Event | None = None, ask: Callable | None = None,
           on_text: Callable[[str], None] | None = None, base: Knobs | None = None) -> tuple[Knobs, str]:
    """Ask Claude for its direction (blocking: run off the GUI thread). Raises A.ArrangeError on trouble."""
    from ...core import claude_tasks

    prompt = brief(song, spec, result, voices)
    try:
        if ask is not None:
            text = ask(prompt, prefs, cancel=cancel, timeout=120, effort=EFFORT)
        else:
            text = claude_tasks.ask_stream(prompt, prefs, on_text=on_text, cancel=cancel, timeout=120,
                                           effort=EFFORT, model=MODEL)
    except claude_tasks.ClaudeTaskError as exc:
        raise A.ArrangeError(str(exc)) from exc
    try:
        data = A._json_object(text)
    except A.ArrangeError:
        raise A.ArrangeError("Claude's direction was not the JSON asked for.")
    return knobs_from(data, result, voices, base)
