"""The arrange screen's command box: "make the altos simpler in the chorus" -> structured engine edits.

Parsed here, in code (no Claude call): who (a voice name, "altos", "the bass", "pads", "everyone"), where (a
section name, "chorus", "verse", "the end", or everywhere), and what -- simpler / busier, higher / lower,
more or less energy, more or fewer chord changes, different chords, pads or moving together with the melody.
The engine then solves again in milliseconds. A command it cannot read returns None, and the screen says so.
"""
from __future__ import annotations

import re

from .engine import Knobs

#: A verb that moves a voice, then up to three words, before "up" / "down".
MOVE = r"(?:move|sing|bring|take|shift|put|transpose)\w*\s+(?:\w+\s+){0,3}"
#: Phrases about the chords, not the voices: "simpler chords" must not also make
#: every voice simpler.
CHORD_PHRASES = r"\b(?:simpler|fewer|more|different|other) (?:chord\w*|changes|harmon\w*)\b"

VERBS = [
    ("simpler", r"\b(simpl\w*|easier|less busy|calmer|sparser|plainer|hold|sustain\w*|fewer notes)\b"),
    ("busier", r"\b(busier|more (?:movement|rhythm|motion|notes)|livelier|groovier|more active|walk\w*)\b"),
    ("octave_up", r"\b(an? octave (?:up|higher)|up an octave)\b"),
    ("octave_down", r"\b(an? octave (?:down|lower)|down an octave)\b"),
    # A bare "up"/"down" is not a register move ("build up the chorus", "calm down
    # the tenor"): only "move / sing / bring ... up" is.
    ("higher", r"\b(higher|brighter|" + MOVE + r"up)\b"),
    ("lower", r"\b(lower|darker|deeper|" + MOVE + r"down)\b"),
    ("more_energy", r"\b(more energy|bigger|build|louder|fuller|lift)\b"),
    ("less_energy", r"\b(less energy|softer|quieter|gentler|smaller|calm)\b"),
    ("more_chords", r"\b(more chords|more (?:chord )?changes|change chords more|faster harmon\w*)\b"),
    ("fewer_chords", r"\b(fewer chords|fewer (?:chord )?changes|slower harmon\w*|simpler chords|fewer changes)\b"),
    ("new_chords", r"\b(different chords|reharmon\w*|other chords|another progression|change the chords)\b"),
    ("pads", r"\b(pads?|oohs?|aahs?)\b(?! .*\b(?:simpler|busier)\b)"),
    ("homophonic", r"\b(sing (?:the )?words|together with the melody|homophonic|hymn-like|block chords)\b"),
    ("no_drone", r"\b(no drone|without (?:a |the )?drone|moving bass|bass (?:that )?moves)\b"),
    ("drone", r"\b(drone|pedal|bagpipes?)\b"),
]
GROUPS = {"everyone": "*", "everybody": "*", "all": "*", "all voices": "*", "the backing": "*", "backing": "*",
          "harmonies": "*", "harmony": "*"}


def _voice(text: str, voices: list[str]) -> str | None:
    t = text.lower()
    for v in sorted(voices, key=len, reverse=True):
        stem = v.lower()
        if re.search(rf"\b{re.escape(stem)}s?\b", t):
            return v
        first = stem.split()[0]
        if len(first) > 3 and re.search(rf"\b{re.escape(first)}s?\b", t) and first not in ("harmony",):
            return v
    for word, target in GROUPS.items():
        if re.search(rf"\b{word}\b", t):
            return target
    return None


def _section(text: str, sections: list[str]) -> str:
    t = text.lower()
    for s in sorted(sections, key=len, reverse=True):
        if s.lower() in t:
            return s
    for word in ("chorus", "verse", "bridge", "intro", "outro", "first half", "second half"):
        if word in t:
            hit = next((s for s in sections if word in s.lower()), None)
            if hit:
                return hit
    if re.search(r"\b(the end|ending|last)\b", t) and sections:
        return sections[-1]
    if re.search(r"\b(the start|beginning|opening|first)\b", t) and sections:
        return sections[0]
    return "*"


def apply(text: str, knobs: Knobs, voices: list[str], sections: list[str],
          progressions: dict[str, int] | None = None) -> tuple[Knobs, str] | None:
    """New knobs for a command, and what was understood in words; None if nothing was understood."""
    t = text.lower().strip()
    if not t:
        return None
    k = knobs.copy()
    who = _voice(t, voices)
    where = _section(t, sections)
    secs = sections if where == "*" else [where]
    done = []
    octave = False
    plain = re.sub(CHORD_PHRASES, " ", t)       # what is said about the voices
    for verb, pattern in VERBS:
        if not re.search(pattern, t if verb in ("more_chords", "fewer_chords", "new_chords") else plain):
            continue
        if verb in ("simpler", "busier"):
            target = who or ("Bass" if verb == "busier" and "bass" in t else "*")
            table = k.simpler if verb == "simpler" else k.busier
            other = k.busier if verb == "simpler" else k.simpler
            table.setdefault(target, set()).add(where)
            other.get(target, set()).discard(where)
            done.append(f"{'simpler' if verb == 'simpler' else 'busier'}: {target if target != '*' else 'every voice'}"
                        f" in {where if where != '*' else 'the whole song'}")
        elif verb in ("octave_up", "octave_down", "higher", "lower"):
            # "an octave higher" is one move, not an octave plus a step: once an
            # octave is read the plain higher/lower is skipped, but the rest of
            # the command ("and more energy") still is read.
            if octave and verb in ("higher", "lower"):
                continue
            step = {"octave_up": 12, "octave_down": -12, "higher": 4, "lower": -4}[verb]
            targets = voices if who in (None, "*") else [who]
            for v in targets:
                k.register[v] = k.register.get(v, 0) + step
            done.append(f"{'+' if step > 0 else ''}{step} semitones: {', '.join(targets)}")
            octave = octave or verb.startswith("octave")
        elif verb in ("more_energy", "less_energy"):
            for s in secs:
                k.energy[s] = max(0.0, min(1.0, k.energy.get(s, 0.5) + (0.25 if verb == "more_energy" else -0.25)))
            done.append(f"{'more' if verb == 'more_energy' else 'less'} energy in "
                        f"{where if where != '*' else 'every section'}")
        elif verb in ("more_chords", "fewer_chords"):
            k.harmonic_rhythm = max(0.5, min(1.6, k.harmonic_rhythm * (1.3 if verb == "more_chords" else 0.75)))
            done.append(f"harmony moves {'faster' if verb == 'more_chords' else 'slower'} "
                        f"(x{k.harmonic_rhythm:.2f})")
        elif verb == "new_chords":
            for s in secs:
                k.progression[s] = (progressions or k.progression).get(s, 0) + 1
            done.append(f"different chords in {where if where != '*' else 'every section'}")
        elif verb == "pads" and not any(x.startswith(("simpler", "busier")) for x in done):
            k.texture = "pads"
            done.append("pads under the melody")
        elif verb == "homophonic":
            k.texture = "homophonic"
            done.append("voices move with the melody")
        elif verb == "no_drone":
            k.drone = False
            done.append("the bass moves")
            break
        elif verb == "drone":
            k.drone = True
            done.append("the bass holds a drone")
    if not done:
        return None
    k.log.append(text.strip())
    return k, "; ".join(done)
