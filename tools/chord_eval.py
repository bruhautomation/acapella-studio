"""How often does the engine pick Bach's chord? Beat-by-beat triad agreement on chorales it never learned from.

    python tools/chord_eval.py            # the 64 held-out chorales (tests/data/bach_heldout.json)
    python tools/chord_eval.py --train N  # N training chorales from the cache (for tuning; never the held-out)

Each chorale's soprano goes through :func:`chords.solve` in the choral style -- the engine's real path,
cadences and all -- and the best progression is compared with the chord Bach wrote on every beat (labelled
by :func:`evaluate.label_chords`). "triad" = same root and triad (sevenths ignored), the headline number;
"function" also counts vii° for V and the like (a chord sharing the same dominant/tonic/predominant role).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.compose.theory import chords as C  # noqa: E402
from acapella.compose.theory import evaluate as E  # noqa: E402
from acapella.compose.theory import styles as S  # noqa: E402
from acapella.compose.theory.threads import one_thread  # noqa: E402
from acapella.core.timebase import TempoEvent, TempoMap, TimeSignatureEvent  # noqa: E402

FIXTURE = ROOT / "tests" / "data" / "bach_heldout.json"
CACHE = ROOT / "tools" / ".cache" / "bach_chorales.json"
#: functional families, key-relative root + triad base: tonic, predominant, dominant
FUNCTION = {"0:": "T", "0:m": "T", "9:m": "T", "3:": "T", "4:m": "T", "8:": "T",
            "5:": "P", "5:m": "P", "2:m": "P", "2:dim": "P", "2:": "P",
            "7:": "D", "7:m": "D", "11:dim": "D"}


def tm_for(num: int, origin: float) -> TempoMap:
    tm = TempoMap()
    tm.events = [TempoEvent(0.0, 90.0)]
    tm.signatures = [TimeSignatureEvent(0, num, 4)]
    tm.bar_origin_beat = origin
    return tm


def cases(train: int = 0) -> list[dict]:
    if not train:
        return json.loads(FIXTURE.read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "tools"))
    import learn_chord_tables as L

    chorales = [L.prepare(c) for c in json.loads(CACHE.read_text(encoding="utf-8"))]
    tr, _held = L.split(chorales)
    tr = sorted(tr, key=lambda c: c["name"])[::max(1, len(tr) // train)][:train]
    return [{"name": c["name"], "num": c["num"], "tonic": c["tonic"], "mode": c["mode"], "origin": c["origin"],
             "melody": c["parts"][0], "truth": c["truth"]} for c in tr]


def _func(label):
    b = E._root_and_base(label)
    return FUNCTION.get(f"{b[0]}:{b[1]}") if b else None


def evaluate(data: list[dict], style: str = "choral") -> dict:
    th = S.THEORY[style]
    tri, fun, ms, rates = [], [], [], []
    for d in data:
        mel = [tuple(n) for n in d["melody"]]
        truth = d["truth"]
        end = float(len(truth))
        tm = tm_for(d["num"], d["origin"])
        t0, c0 = time.perf_counter(), time.process_time()
        with one_thread():
            prog = C.solve(mel, tm, 0.0, end, d["tonic"], d["mode"], th, k=12)[0]
        ms.append(min(time.perf_counter() - t0, time.process_time() - c0) * 1000)   # CPU when the machine is busy
        ours = [(prog.at(b + 0.0).label if prog.at(b + 0.0) else None) for b in range(len(truth))]
        tri.append(E.chord_agreement(ours, truth)["triad"])
        pairs = [(a, b) for a, b in zip(ours, truth) if b and _func(b)]
        fun.append(sum(_func(a) == _func(b) for a, b in pairs) / max(1, len(pairs)))
        bars = len(truth) / d["num"]
        rates.append((sum(x != y for x, y in zip(ours, ours[1:])) - sum(
            x != y for x, y in zip(truth, truth[1:]) if x and y)) / bars)
    return {"pieces": len(data), "triad": round(float(np.mean(tri)), 4), "function": round(float(np.mean(fun)), 4),
            "worst": round(float(np.min(tri)), 3), "best": round(float(np.max(tri)), 3),
            "ms_mean": round(float(np.mean(ms)), 1), "ms_max": round(float(np.max(ms)), 1),
            "changes_per_bar_vs_bach": round(float(np.mean(rates)), 2), "per_piece": dict(zip(
                [d["name"] for d in data], [round(x, 3) for x in tri]))}


def main(argv: list[str]) -> int:
    train = int(argv[argv.index("--train") + 1]) if "--train" in argv else 0
    r = evaluate(cases(train))
    print(json.dumps({k: v for k, v in r.items() if k != "per_piece"}))
    if "--pieces" in argv:
        print(json.dumps(r["per_piece"], indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
