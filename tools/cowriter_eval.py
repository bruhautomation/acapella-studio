"""Are the co-writer's ideas good? Its top suggestion against what the composer actually wrote.

    python tools/cowriter_eval.py              # all of it (about a minute)
    python tools/cowriter_eval.py --quick      # 12 pieces of each kind

* **Harmonize** -- the 64 held-out Bach chorales (never trained or tuned on): the soprano goes in, the top
  harmony comes out, and the evaluator (coassist._evaluate_harmony: chord tones, parallels, dissonance,
  melody non-chord tones on the beat, stepwise inner voices, leaps, range) scores it and Bach's own alto,
  tenor and bass the same way. Reported: how often the top idea scores at least as well as Bach, and the
  sanity numbers that need no ears (parallels per bar, notes out of range).
* **Continue** -- the same chorales' sopranos and 60 Essen folk tunes: bars 1-2 are the motif, the top idea
  for bars 3-4 is scored by the phrase evaluator (theory/phrases.score: chord tones on strong beats, steps,
  leaps turned back, range, key, the join, the motif's rhythm) against the tune's real bars 3-4.

The evaluator is also what ranks the candidates, so "beats the reference" says the ranking does its job on
the evaluator's terms, not that the idea is better music than Bach's; the sanity counts are the hard floor.
Needs tools/.cache (tools/learn_chord_tables.py and tools/export_folk.py make it).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from acapella.compose import coassist as CA  # noqa: E402
from acapella.compose.theory import phrases as PH  # noqa: E402
from acapella.core.model import Note, PartRole  # noqa: E402
from acapella.core.timebase import TempoEvent, TempoMap, TimeSignatureEvent  # noqa: E402

CACHE = ROOT / "tools" / ".cache"


@dataclass
class _Part:
    id: str
    name: str
    role: PartRole
    notes: list = field(default_factory=list)


class _Score:
    def __init__(self, tm, tonic, mode, parts):
        self.tempo_map, self.key_root, self.key_mode, self.parts = tm, tonic, mode, parts

    def part_by_id(self, pid):
        return next((p for p in self.parts if p.id == pid), None)


class _Project:
    """Just what coassist reads: a score, no tracks."""

    def __init__(self, score):
        self.score, self.tracks, self.name = score, [], "eval"

    def track_by_id(self, _tid):
        return None

    def section_at(self, _beat):
        return None


def _tm(num: int, origin: float) -> TempoMap:
    tm = TempoMap()
    tm.events = [TempoEvent(0.0, 90.0)]
    tm.signatures = [TimeSignatureEvent(0, num, 4)]
    tm.bar_origin_beat = origin
    return tm


def _project(melody, num, origin, tonic, mode):
    part = _Part("mel", "Melody", PartRole.SOPRANO, [Note(s, e, p) for s, e, p in melody])
    return _Project(_Score(_tm(num, origin), tonic, mode, [part])), part


def harmonize_eval(limit: int = 0) -> dict:
    sys.path.insert(0, str(ROOT / "tools"))
    import learn_chord_tables as L

    chorales = json.loads((CACHE / "bach_chorales.json").read_text(encoding="utf-8"))
    _tr, held = L.split(chorales)
    held = sorted(held, key=lambda c: c["name"])[: limit or None]
    rows = []
    for c in held:
        num, origin = c["num"], (c["num"] - c["padding"]) % c["num"]
        sop = [tuple(n) for n in c["parts"][0]]
        project, part = _project(sop, num, origin, c["tonic"], c["mode"])
        end = max(e for _s, e, _p in sop)
        req = CA.Request("harmonize", "mel", 0.0, float(end), sop)
        t0 = time.perf_counter()
        top = CA.suggest(project, req)[0]
        ms = (time.perf_counter() - t0) * 1000
        bach = [CA.Lane(n, r, [(s, e, p, 96, "") for s, e, p in c["parts"][k]])
                for k, (n, r) in enumerate((("Alto", PartRole.ALTO), ("Tenor", PartRole.TENOR),
                                            ("Bass", PartRole.BASS)), start=1)]
        melody = sorted(part.notes, key=lambda n: n.start_beat)
        b_score, b_m = CA._evaluate_harmony(melody, bach, num)
        rows.append({"name": c["name"], "top": top.label, "top_score": top.score, "bach_score": b_score,
                     "parallels": top.metrics["parallels_per_bar"], "bach_parallels": b_m["parallels_per_bar"],
                     "out_of_range": top.metrics["out_of_range"], "chord_tones": top.metrics["chord_tone_share"],
                     "bach_chord_tones": b_m["chord_tone_share"], "ms": round(ms)})
    n = len(rows)
    return {"pieces": n,
            "top_at_least_bach": sum(r["top_score"] >= r["bach_score"] for r in rows),
            "mean_top_score": round(float(np.mean([r["top_score"] for r in rows])), 3),
            "mean_bach_score": round(float(np.mean([r["bach_score"] for r in rows])), 3),
            "top_with_parallels": sum(r["parallels"] > 0 for r in rows),
            "mean_parallels_per_bar": round(float(np.mean([r["parallels"] for r in rows])), 3),
            "bach_mean_parallels_per_bar": round(float(np.mean([r["bach_parallels"] for r in rows])), 3),
            "notes_out_of_range": sum(r["out_of_range"] for r in rows),
            "mean_chord_tones": round(float(np.mean([r["chord_tones"] for r in rows])), 3),
            "bach_mean_chord_tones": round(float(np.mean([r["bach_chord_tones"] for r in rows])), 3),
            "styles_chosen": {s: sum(r["top"] == s for r in rows) for s in sorted({r["top"] for r in rows})},
            "ms_max": max(r["ms"] for r in rows) if rows else 0, "rows": rows}


def _tunes(limit: int = 0):
    sys.path.insert(0, str(ROOT / "tools"))
    import learn_chord_tables as L

    chorales = json.loads((CACHE / "bach_chorales.json").read_text(encoding="utf-8"))
    _tr, held = L.split(chorales)
    held = sorted(held, key=lambda c: c["name"])[: limit or None]
    out = [("bach " + c["name"], [tuple(n) for n in c["parts"][0]], c["num"], c["padding"], c["tonic"], c["mode"])
           for c in held]
    folk_file = CACHE / "folk_tunes.json"
    if folk_file.exists():
        folk = json.loads(folk_file.read_text(encoding="utf-8"))[: limit or None]
        for t in folk:
            num = 4 if t["num"] == 2 else t["num"]
            out.append(("folk " + t["name"], [tuple(n) for n in t["melody"]], num, t["padding"] % num, t["tonic"],
                        t["mode"]))
    return out


def continue_eval(limit: int = 0) -> dict:
    rows = []
    for name, mel, num, padding, tonic, mode in _tunes(limit):
        origin = (num - padding) % num
        project, part = _project(mel, num, origin, tonic, mode)
        tm = project.score.tempo_map
        b1 = tm.bar_to_beat(1)
        motif = [n for n in mel if b1 - 1e-6 <= n[0] < tm.bar_to_beat(3) - 1e-6]
        span_a, span_b = tm.bar_to_beat(3), tm.bar_to_beat(5)
        ref = [(max(s, span_a), min(e, span_b), p) for s, e, p in mel if s < span_b - 1e-6 and e > span_a + 1e-6]
        if len(motif) < 3 or len(ref) < 2:
            continue
        # the tune with bars 3-4 hidden: the co-writer only knows what came before
        part.notes = [Note(s, e, p) for s, e, p in mel if e <= span_a + 1e-6]
        req = CA.Request("continue", "mel", float(span_a), float(span_b), motif)
        ideas = CA.suggest(project, req)
        if not ideas:
            continue
        top = ideas[0]
        ctx = CA._phrase_context(project, req, CA.Wish())
        chord_at = PH._bar_chords(ctx, "continue")
        ref_score, ref_m = PH.score(ref, ctx, "continue", chord_at)
        notes = [(a, b, p) for a, b, p, _v in top.all_notes()]
        same_onset = {round(s * 4): p % 12 for s, _e, p in ref}
        hits = sum(same_onset.get(round(s * 4)) == p % 12 for s, _e, p in notes)
        rows.append({"name": name, "top": top.label, "top_score": top.score, "ref_score": ref_score,
                     "octave_leaps": top.metrics.get("octave_plus_leaps", 0),
                     "out_of_range": top.metrics.get("out_of_range", 0),
                     "out_of_key": top.metrics.get("out_of_key", 0),
                     "pitch_hits": hits / max(1, len(ref))})
    bach = [r for r in rows if r["name"].startswith("bach")]
    folk = [r for r in rows if r["name"].startswith("folk")]

    def summary(rs):
        return {"tunes": len(rs), "top_at_least_reference": sum(r["top_score"] >= r["ref_score"] for r in rs),
                "mean_top_score": round(float(np.mean([r["top_score"] for r in rs])), 3) if rs else 0,
                "mean_reference_score": round(float(np.mean([r["ref_score"] for r in rs])), 3) if rs else 0,
                "same_note_as_the_tune": round(float(np.mean([r["pitch_hits"] for r in rs])), 3) if rs else 0,
                "octave_plus_leaps": sum(r["octave_leaps"] for r in rs),
                "notes_out_of_range": sum(r["out_of_range"] for r in rs),
                "notes_out_of_key": sum(r["out_of_key"] for r in rs)}
    return {"bach": summary(bach), "folk": summary(folk), "rows": rows}


def main(argv: list[str]) -> int:
    limit = 12 if "--quick" in argv else 0
    t0 = time.time()
    h = harmonize_eval(limit)
    c = continue_eval(limit)
    out = {"harmonize": {k: v for k, v in h.items() if k != "rows"},
           "continue": {k: v for k, v in c.items() if k != "rows"}, "seconds": round(time.time() - t0)}
    print(json.dumps(out, indent=1))
    if "--save" in argv:
        Path(argv[argv.index("--save") + 1]).write_text(json.dumps({"harmonize": h, "continue": c}, indent=1),
                                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
