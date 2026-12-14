"""Meter on sung takes: the grid's guess (grid.fit_result, the wizard's path) against the known meter.

    python tools/meter_eval.py            # real takes (tests/data/sung_takes.json) + the synthetic tuning set
    python tools/meter_eval.py --old      # the same with the round-3 method (one bar phase for the whole take)

* **Real** (the test set, never tuned on): Ben's five voice-session songs (Amazing Grace 3/4, Silent Night
  3/4 or 6/8, Joy to the World, Twinkle, God Rest Ye), four Dagstuhl ChoirSet single-singer mics of Bruckner's
  Locus iste (transcribed by ai/core/melody), and the Dagstuhl note annotations of three quartet takes (Locus
  iste, Tebe poem; human-annotated timing). The "melody" subset is the tunes (sopranos); the rest are the
  inner voices of the same takes.
* **Synthetic** (the tuning set): 72 Bach sopranos, 36 in 3/4 and 36 in 4/4, performed like a sung take --
  the tempo drifting +-12 %, phrase ends (fermatas) held 0.3-1.5 beats longer with a breath after, onset
  jitter, 12 % of notes split by a scoop, a tempo hint that is sometimes half or double. Needs the chorale
  cache from tools/learn_chord_tables.py.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.compose.theory import grid as G  # noqa: E402

REAL = ROOT / "tests" / "data" / "sung_takes.json"
CACHE = ROOT / "tools" / ".cache" / "bach_chorales.json"


def real_cases() -> list[dict]:
    return json.loads(REAL.read_text(encoding="utf-8"))


def perform(notes, fermatas, seed: int) -> dict:
    """A written melody [(start, end, pitch)] in beats, sung: an ai/core/melody-style result."""
    rng = np.random.default_rng(seed)
    bpm = rng.uniform(70, 120)
    ferm = {round(f, 3) for f in fermatas}
    out, t, prev_end = [], 0.4, notes[0][0]
    phase = rng.uniform(0, 6)
    for s, e, p in notes:
        k = 60 / bpm * (1 + 0.12 * math.sin(s / 6 + phase))
        t += max(0.0, s - prev_end) * k
        dur = (e - s) * k * rng.uniform(0.85, 1.15)
        hold = rng.uniform(0.3, 1.5) * 60 / bpm if round(s, 3) in ferm else 0.0
        dur += hold
        on = t + rng.normal(0, 0.025)
        end = on + dur - (rng.uniform(0.15, 0.35) if hold else rng.uniform(0.02, 0.08))
        if rng.random() < 0.12 and dur > 0.35:
            mid = on + dur * rng.uniform(0.3, 0.6)
            out += [[on, mid, p - 1, 0.6, p - 1], [mid, end, p, 0.7, p]]
        else:
            out.append([on, end, p, 0.7, p])
        t += dur + (rng.uniform(0.1, 0.4) if hold else 0.0)
        prev_end = e
    return {"notes": out, "tempo_bpm": float(bpm * rng.choice([1.0, 1.0, 0.5, 2.0, 1.5]))}


def synthetic_cases(n_each: int = 36) -> list[dict]:
    if not CACHE.exists():
        return []
    d = json.loads(CACHE.read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    three = [x for x in d if x["num"] == 3][:n_each]
    fours = [x for x in d if x["num"] == 4]
    four = [fours[i] for i in rng.choice(len(fours), n_each, replace=False)]
    return [{"name": x["name"], "meters": [x["num"]], "result": perform(x["parts"][0], x["fermatas"], k)}
            for k, x in enumerate(three + four)]


def guess(result: dict, old: bool = False) -> tuple[int, float]:
    if old:
        saved = G.sung_meter
        G.sung_meter = lambda notes: (None, None)          # the round-3 path: fit_meter's single bar phase
        try:
            g, _q = G.fit_result(result)
        finally:
            G.sung_meter = saved
    else:
        g, _q = G.fit_result(result)
    return int(g.beats_per_bar), float(g.meter_margin)


def evaluate(old: bool = False, synthetic: bool = True) -> dict:
    out = {}
    real = real_cases()
    rows = []
    for c in real:
        m, margin = guess({"notes": c["notes"], "tempo_bpm": c["tempo_bpm"]}, old)
        rows.append((c["name"], c["melody"], m in c["meters"], m, margin))
    out["real"] = {"right": sum(r[2] for r in rows), "of": len(rows),
                   "melodies_right": sum(r[2] for r in rows if r[1]), "melodies": sum(r[1] for r in rows),
                   "ben_right": sum(r[2] for r in rows if r[0].startswith("ben")),
                   "sure_right": sum(r[2] for r in rows if r[4] > 0.15), "sure": sum(r[4] > 0.15 for r in rows),
                   "cases": [{"name": n, "right": ok, "meter": m, "margin": mg} for n, _mel, ok, m, mg in rows]}
    if synthetic:
        syn = synthetic_cases()
        res = [(guess(c["result"], old), c["meters"]) for c in syn]
        out["synthetic"] = {"right": sum(m in t for (m, _mg), t in res), "of": len(res),
                            "sure_right": sum(m in t for (m, mg), t in res if mg > 0.15),
                            "sure": sum(mg > 0.15 for (_m, mg), _t in res)}
    return out


def main(argv: list[str]) -> int:
    r = evaluate(old="--old" in argv)
    for c in r["real"]["cases"]:
        print(f"{'OK' if c['right'] else 'XX'}  {c['name']:34s} {c['meter']}  margin {c['margin']}")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cases"} for k, v in r.items()}, default=int))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
