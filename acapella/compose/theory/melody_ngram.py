"""How natural a melodic line sounds: an n-gram model of real tunes (Bach chorale sopranos, Essen folk songs).

Each note is a symbol (interval from the previous note, duration class, scale degree). :func:`bits` is the
mean surprise of a line in bits per note given the notes before it -- low for lines like the ones people
write, high for random walks. The co-writer uses it to choose and rank its melodic ideas
(:mod:`.phrases`). Learned offline by tools/learn_melody_table.py into tables/melody.json.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

ORDERS = (1, 2)
DUR_CLASSES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
VOCAB = 25 * len(DUR_CLASSES) * 12


def symbol(prev: int | None, pitch: int, dur: float, tonic: int) -> str:
    iv = 0 if prev is None else max(-12, min(12, pitch - prev))
    dc = min(range(len(DUR_CLASSES)), key=lambda i: abs(DUR_CLASSES[i] - dur))
    return f"{iv},{dc},{(pitch - tonic) % 12}"


def symbols(notes, tonic: int) -> list[str]:
    out, prev = [], None
    for s, e, p in notes:
        out.append(symbol(prev, p, e - s, tonic))
        prev = p
    return out


@lru_cache(maxsize=1)
def table() -> dict | None:
    f = Path(__file__).with_name("tables") / "melody.json"
    if not f.exists():
        return None
    t = json.loads(f.read_text(encoding="utf-8"))
    t["_total"] = sum(t["uni"].values())
    t["_ctx_n"] = {k: {c: sum(v.values()) for c, v in d.items()} for k, d in t["ctx"].items()}
    return t


def prob(history: list[str], sym: str) -> float:
    """P(sym | the symbols before it), interpolated from unigram up to order 2."""
    t = table()
    if t is None:
        return 1.0 / VOCAB
    p = (t["uni"].get(sym, 0) + 0.5) / (t["_total"] + 0.5 * VOCAB)
    for k in ORDERS:
        if len(history) >= k:
            key = "|".join(history[-k:])
            c = t["ctx"][str(k)].get(key)
            if c:
                n = t["_ctx_n"][str(k)][key]
                lam = n / (n + 2.0)
                p = lam * (c.get(sym, 0) / n) + (1 - lam) * p
    return p


def bits(notes, tonic: int, before=None) -> float:
    """Mean information content (bits per note) of ``notes`` after the context ``before``."""
    ctx = symbols(list(before or []) + list(notes), tonic)
    n0 = len(before or [])
    out = [-math.log2(max(prob(ctx[:i], ctx[i]), 1e-12)) for i in range(n0, len(ctx))]
    return sum(out) / len(out) if out else float("nan")


def available() -> bool:
    return table() is not None
