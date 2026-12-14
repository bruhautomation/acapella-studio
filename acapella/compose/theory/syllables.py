"""What each voice sings: the melody's own syllable ("=", filled in from the melody when it has words), or a
neutral syllable from the style's table by the note's role and length. Never words of a song."""
from __future__ import annotations

from .styles import StyleTheory

OPEN = ("oo", "ah", "oh", "mm")


def for_note(th: StyleTheory, mode: str, role: str, length: float, index: int = 0) -> str:
    """``mode``: "words", "doo/bah" or "oo/ah"; ``role``: "homophonic", "pad" or "bass"."""
    table = th.syllables or {}
    if role == "homophonic":
        if mode == "words":
            return "="
        if mode == "oo/ah":
            return OPEN[(index // 4) % 2]
        return "doo" if length < 1.0 else "dah"
    if role == "bass":
        if mode == "oo/ah":
            return "mm" if length >= 1.0 else "dm"
        return table.get("bass_long", "bm") if length >= 2.0 else table.get("bass", "dm")
    if mode == "oo/ah":
        return "oo" if length >= 1.5 else "ah"
    if mode == "words":
        return "oo" if length >= 1.5 else "doo"
    if length >= 1.75:
        return table.get("pad_long", "oo")
    if length <= 0.75:
        return table.get("pad_short", "dn")
    return table.get("pad_pulse", "doo")
