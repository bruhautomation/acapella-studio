"""Learn the co-writer's melody model (acapella/compose/theory/tables/melody.json) from real tunes.

    python tools/learn_melody_table.py

What a line sounds like to a listener who knows this music: counts of each note -- (interval from the last
note, duration class, scale degree) -- after the one or two notes before it, in

* the *first half* of the training chorales (tools/learn_chord_tables.split; the held-out ones never), and
* the first five Essen folk-song collections bundled with music21 (tools/musicality_audit/cache, made by
  tools/musicality_audit/build_folk_corpus.py; public-domain melodies).

The other half of the chorales and the other Essen collections are kept for the musicality audit's own judge
(tools/musicality_audit), so the app is never graded by the model it was built on. The test tunes of both
(tools/.cache/folk_tunes.json, the held-out chorales) are removed from training by their interval pattern.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from acapella.compose.theory import melody_ngram as MN  # noqa: E402

OUT = ROOT / "acapella" / "compose" / "theory" / "tables" / "melody.json"
ESSEN = ROOT / "tools" / "musicality_audit" / "cache" / "essen_train.json"
APP_ESSEN = ("altdeu10", "altdeu20", "ballad10", "ballad20", "ballad30")


def _sig(mel):
    return tuple(b[2] - a[2] for a, b in zip(mel[:13], mel[1:13]))


def tunes_for(side: str):
    """side "app" or "audit": the training tunes each model may use (disjoint)."""
    import learn_chord_tables as L

    chorales = json.loads((ROOT / "tools" / ".cache" / "bach_chorales.json").read_text(encoding="utf-8"))
    train, held = L.split(chorales)
    folk_test = json.loads((ROOT / "tools" / ".cache" / "folk_tunes.json").read_text(encoding="utf-8"))
    exclude = {_sig([tuple(n) for n in c["parts"][0]]) for c in held} | \
        {_sig([tuple(n) for n in t["melody"]]) for t in folk_test}
    out = []
    for i, c in enumerate(sorted(train, key=lambda c: c["name"])):
        if (i % 2 == 0) == (side == "app"):
            mel = [tuple(n) for n in c["parts"][0]]
            if _sig(mel) not in exclude:
                out.append((mel, c["tonic"], c["mode"]))
    if ESSEN.exists():
        for t in json.loads(ESSEN.read_text()):
            mine = t["name"].split(":")[0] in APP_ESSEN
            if mine == (side == "app"):
                mel = [tuple(n) for n in t["melody"]]
                if _sig(mel) not in exclude:
                    out.append((mel, t["tonic"], t["mode"]))
    return out


def main() -> int:
    tunes = tunes_for("app")
    uni: Counter = Counter()
    ctx = {k: defaultdict(Counter) for k in MN.ORDERS}
    for mel, tonic, mode in tunes:
        sy = MN.symbols(mel, tonic)
        for i, x in enumerate(sy):
            uni[x] += 1
            for k in MN.ORDERS:
                if i >= k:
                    ctx[k]["|".join(sy[i - k:i])][x] += 1
    table = {"tunes": len(tunes), "uni": dict(uni),
             "ctx": {str(k): {c: dict(v) for c, v in d.items()} for k, d in ctx.items()}}
    OUT.write_text(json.dumps(table, separators=(",", ":")), encoding="utf-8")
    print(f"{len(tunes)} tunes, {sum(uni.values())} notes -> {OUT} ({OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
