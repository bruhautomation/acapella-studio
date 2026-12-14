"""Rhythm for the voices that do not follow the melody's syllables: pads and the bass.

Templates (:data:`styles.PAD_RHYTHMS`, :data:`styles.BASS_RHYTHMS`) are chosen by the section's energy (few
hits when it is quiet, more when it builds) and rotated every two bars, offset per voice so the texture
interlocks -- so no voice loops one bar for longer than the complexity allows. A section's last bar breathes
(pads hold, the bass plays a fill into the next section).
"""
from __future__ import annotations

from .styles import BASS_RHYTHMS, PAD_RHYTHMS


def _hits(table: dict, name: str, beats_per_bar) -> list:
    """A template's hits in this meter: 4, 3 or "6/8" (two dotted beats; 3/4's set if it has none)."""
    t = table[name]
    if beats_per_bar == "6/8":
        return t.get("6/8") or t.get(3)
    return t.get(beats_per_bar) or t.get(4 if beats_per_bar >= 4 else 3)


def by_energy(names: tuple[str, ...], table: dict, energy: float, beats_per_bar: int) -> list[str]:
    """The templates for this energy: sorted by how many hits they have, a window around the energy."""
    # one template per distinct rhythm in this meter (two can coincide in 3/4), fewest hits first
    seen, ranked = set(), []
    for n in sorted(names, key=lambda n: len(_hits(table, n, beats_per_bar))):
        rh = tuple((h[0], h[1]) for h in _hits(table, n, beats_per_bar))
        if rh not in seen:
            seen.add(rh)
            ranked.append(n)
    if len(ranked) < 2:                         # something to rotate with
        extra = "drive" if table is BASS_RHYTHMS else "syncopated"
        if extra not in ranked:
            ranked.append(extra)
    if len(ranked) <= 2:
        return ranked
    centre = energy * (len(ranked) - 1)
    lo = max(0, min(len(ranked) - 2, int(round(centre - 1))))
    return ranked[lo:lo + 3]


def pad_plan(bars: list[tuple[int, float, float, float, bool]], names: tuple[str, ...], voice_index: int,
             beats_per_bar: int, seed: int = 0, every: int = 2) -> dict[int, list[tuple[float, float]]]:
    """{bar: [(onset beat, length)]} for one pad voice. ``bars``: (bar, start beat, end beat, energy,
    last bar of a section)."""
    out = {}
    for k, (bar, start, end, energy, last) in enumerate(bars):
        if last:
            out[bar] = [(0.0, end - start)]
            continue
        pool = by_energy(names, PAD_RHYTHMS, energy, beats_per_bar)
        # One groove for the backing: every rhythmic pad sings the same pattern (block "doo"s, the a cappella
        # norm), changing every two rotations -- a phrase -- not every two bars; the top pad holds the calmest
        # pattern over it ("oo" over "jen jen"). Each voice on its own rotating pattern made the backing sound
        # random (the audit: backing voices attacked together 53-62 % of the time, Bach 76 %).
        period = min(4, 2 * every)
        turn = (k // period) + seed
        if voice_index == 0 and len(pool) > 1:
            pick = pool[turn % 2]                     # the calmest two, in turn
        else:
            pick = pool[turn % len(pool)]
        hits = [(o, ln) for o, ln in _hits(PAD_RHYTHMS, pick, beats_per_bar) if o < end - start - 1e-6]
        # never more than four bars of one rhythm in a row (the arranger's "static" check): take the next
        # pattern in the pool -- the same choice for every voice that shares this pool, so they stay together
        run = 0
        for j in range(k - 1, -1, -1):
            if out.get(bars[j][0]) == hits:
                run += 1
            else:
                break
        if run >= 4 and len(pool) > 1:
            for alt in pool[pool.index(pick) + 1:] + pool[:pool.index(pick)]:
                h2 = [(o, ln) for o, ln in _hits(PAD_RHYTHMS, alt, beats_per_bar) if o < end - start - 1e-6]
                if h2 != hits:
                    hits = h2
                    break
        out[bar] = hits
    return out


def bass_plan(bars, names: tuple[str, ...], beats_per_bar: int, seed: int = 0, every: int = 2) -> dict:
    """{bar: [(onset, length, member)]} for the bass; member is "R", "3", "5", "8" or "A" (approach)."""
    out = {}
    for k, (bar, start, end, energy, last) in enumerate(bars):
        if last:
            name = "drive" if "drive" in BASS_RHYTHMS and energy > 0.5 else "root_fifth"
        else:
            pool = by_energy(names, BASS_RHYTHMS, energy, beats_per_bar)
            name = pool[((k // every) + seed) % len(pool)]
        out[bar] = [(o, ln, m) for o, ln, m in _hits(BASS_RHYTHMS, name, beats_per_bar) if o < end - start - 1e-6]
    return out


def energies(sections: list[tuple[str, float, float]], overrides: dict[str, float] | None = None) -> dict[str, float]:
    """A section's energy (0 quiet .. 1 full): from its name, else rising through the song."""
    out = {}
    n = len(sections)
    for i, (name, _a, _b) in enumerate(sections):
        low = name.lower()
        e = (0.8 if "chorus" in low or "refrain" in low else 0.4 if "verse" in low else
             0.6 if "bridge" in low else 0.25 if ("intro" in low or "outro" in low or "tag" in low) else
             0.4 + 0.4 * (i / max(1, n - 1)))
        out[name] = e
    for k, v in (overrides or {}).items():
        out[k] = max(0.0, min(1.0, v))
    return out
