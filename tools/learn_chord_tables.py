"""Learn the theory engine's chord statistics from the Bach chorales (offline; music21 is NOT shipped).

Step 1 (once) reads the music21 corpus, so run it with the ai/ engine's interpreter, which has music21 (BSD):

    ai\\.venv\\Scripts\\python.exe tools\\learn_chord_tables.py

It caches the chorales as plain JSON (tools/.cache/bach_chorales.json); later runs only need numpy.

**The split.** The chorales are sorted by name; every sixth one (index % 6 == 3) plus the three leave-one-out
test cases (ai/testdata/pdfcorpus 01, 02, 03 = bwv66.6, bwv269, bwv347) are HELD OUT: nothing below is
learned or tuned on them. They are written, melody and Bach's own chord on every beat, to
tests/data/bach_heldout.json for the tests and tools/chord_eval.py.

Writes, from the training chorales only:
  * acapella/compose/theory/tables/bach.json -- for major and minor keys:
      ``trans``   {prev label: {next label: count}} -- chord changes only (a held chord is not a transition)
      ``unigram`` {label: beats}
      ``change``  {"3": [P(change) on beat 1, 2, 3], "4": [...]}  -- harmonic rhythm by metric position
      ``changes_per_bar`` mean chord changes per bar
      ``emit``    the soprano's pitch class above the root, per chord quality, on and off the beat
    Labels are key-relative: "<semitones above the tonic>:<quality>", e.g. "7:7" is V7, "9:m" is vi.
  * acapella/compose/theory/tables/bach_mlp.npz -- the melody-window chord network (melody_model.py): an
    ensemble of small numpy MLPs, float16, with the held-out names.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.compose.theory import evaluate as E  # noqa: E402
from acapella.compose.theory import melody_model as MM  # noqa: E402

LOO = {"bwv66.6", "bwv269", "bwv347"}
CACHE = ROOT / "tools" / ".cache" / "bach_chorales.json"
TABLES = ROOT / "acapella" / "compose" / "theory" / "tables"
HELDOUT_FIXTURE = ROOT / "tests" / "data" / "bach_heldout.json"
QUALITIES = ("", "m", "dim", "aug", "7", "maj7", "m7", "m7b5", "dim7", "sus4")
#: the networks: (seed, hidden units, dropout)
ENSEMBLE = ((0, 256, 0.4), (1, 384, 0.5), (2, 256, 0.4))
EPOCHS = 40


def export() -> list[dict]:
    """Every four-part Bach chorale in 3/4 or 4/4 from the music21 corpus, as plain lists."""
    from music21 import corpus, expressions

    out, seen = [], set()
    for path in corpus.getComposer("bach"):
        name = path.stem.lower()
        if path.suffix not in (".mxl", ".xml", ".krn") or not name.startswith("bwv") or name in seen:
            continue
        seen.add(name)
        try:
            s = corpus.parse(str(path))
        except Exception:  # noqa: BLE001
            continue
        if len(s.parts) != 4:
            continue
        ts = s.recurse().getElementsByClass("TimeSignature")
        num = ts[0].numerator if ts else 4
        if num not in (3, 4) or (ts and ts[0].denominator != 4):
            continue
        k = s.analyze("key")
        if k.mode not in ("major", "minor"):
            continue
        m = s.parts[-1].getElementsByClass("Measure")
        padding = float(m[0].paddingLeft) if m and m[0].paddingLeft else 0.0
        parts = [[(float(x.offset), float(x.offset + x.quarterLength), x.pitch.midi)
                  for x in p.flatten().notes if hasattr(x, "pitch")] for p in s.parts]
        ferm = [float(x.offset) for x in s.parts[0].flatten().notes
                if any(isinstance(e, expressions.Fermata) for e in x.expressions)]
        out.append({"name": name, "num": num, "tonic": k.tonic.pitchClass, "mode": k.mode,
                    # music21's paddingLeft is the empty part of bar 1, so beat 0 sits at this place in its bar
                    "padding": padding, "parts": parts, "fermatas": ferm})
    return out


def split(chorales: list[dict]) -> tuple[list[dict], list[dict]]:
    names = sorted(c["name"] for c in chorales)
    held = LOO | {n for i, n in enumerate(names) if i % 6 == 3}
    return [c for c in chorales if c["name"] not in held], [c for c in chorales if c["name"] in held]


def prepare(c: dict) -> dict:
    parts = [[tuple(n) for n in p] for p in c["parts"]]
    end = max(e for p in parts for _s, e, _p in p)
    truth = E.label_chords(parts, c["tonic"], 0, end)
    num = c["num"]
    positions = [(b + c["padding"]) % num for b in range(len(truth))]
    return {**c, "parts": parts, "end": end, "truth": truth, "positions": positions,
            "origin": (num - c["padding"]) % num}


def learn_tables(train: list[dict]) -> dict:
    data = {m: {"trans": defaultdict(Counter), "unigram": Counter(),
                "change": {"3": [[0, 0] for _ in range(3)], "4": [[0, 0] for _ in range(4)]},
                "bars": 0.0, "changes": 0, "pieces": 0,
                "emit": {q: {"on": [0.0] * 12, "off": [0.0] * 12} for q in QUALITIES}} for m in ("major", "minor")}
    for c in train:
        d = data[c["mode"]]
        num, tonic, sop = c["num"], c["tonic"], c["parts"][0]
        prev = None
        for b, lab in enumerate(c["truth"]):
            if lab is None:
                continue
            root = (tonic + int(lab.split(":")[0])) % 12
            q = lab.split(":")[1]
            for s0, e0, p in sop:
                ov = min(e0, b + 1) - max(s0, b)
                if ov > 0:
                    d["emit"][q]["on" if abs(s0 - b) < 0.26 else "off"][(p - root) % 12] += ov
            d["unigram"][lab] += 1
            pos = int(round(c["positions"][b])) % num
            if prev is not None:
                d["change"][str(num)][pos][1] += 1
                if lab != prev:
                    d["change"][str(num)][pos][0] += 1
                    d["trans"][prev][lab] += 1
                    d["changes"] += 1
            prev = lab
        d["bars"] += len(c["truth"]) / num
        d["pieces"] += 1
    out = {}
    for m, d in data.items():
        out[m] = {"trans": {a: dict(b) for a, b in d["trans"].items()}, "unigram": dict(d["unigram"]),
                  "change": {k: [round(c / max(1, n), 4) for c, n in v] for k, v in d["change"].items()},
                  "changes_per_bar": round(d["changes"] / max(1.0, d["bars"]), 3), "pieces": d["pieces"],
                  "emit": {q: {k: [round(x, 2) for x in v] for k, v in e.items()} for q, e in d["emit"].items()}}
    return out


# --------------------------------------------------------------------------- the network (numpy, Adam)
def train_mlp(X, Y, hidden=256, epochs=EPOCHS, lr=3e-3, l2=1e-4, seed=0, drop=0.4, bs=256) -> dict:
    rng = np.random.default_rng(seed)
    din = X.shape[1]
    P = {"W1": rng.normal(0, math.sqrt(2 / din), (din, hidden)), "b1": np.zeros(hidden),
         "W2": rng.normal(0, math.sqrt(1 / hidden), (hidden, 48)), "b2": np.zeros(48)}
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    t = 0
    for _ep in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            j = order[i:i + bs]
            x, y = X[j], Y[j]
            A = x @ P["W1"] + P["b1"]
            H = np.maximum(0, A)
            mask = (rng.random(H.shape) > drop) / (1 - drop)
            Hd = H * mask
            Z = Hd @ P["W2"] + P["b2"]
            Z -= Z.max(1, keepdims=True)
            Pr = np.exp(Z)
            Pr /= Pr.sum(1, keepdims=True)
            G = Pr
            G[np.arange(len(y)), y] -= 1
            G /= len(y)
            g = {"W2": Hd.T @ G + l2 * P["W2"], "b2": G.sum(0)}
            dH = (G @ P["W2"].T) * mask * (A > 0)
            g["W1"] = x.T @ dH + l2 * P["W1"]
            g["b1"] = dH.sum(0)
            t += 1
            for k in P:
                M[k] = 0.9 * M[k] + 0.1 * g[k]
                V[k] = 0.999 * V[k] + 0.001 * g[k] ** 2
                P[k] -= lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
    return P


def dataset(chorales: list[dict]):
    X, Y = [], []
    for c in chorales:
        F = MM.features(c["parts"][0], c["tonic"], c["mode"], c["num"], c["positions"], len(c["truth"]))
        X.append(F)
        Y.append([MM.class_of(t) for t in c["truth"]])
    X, Y = np.vstack(X), np.concatenate(Y)
    keep = Y >= 0
    return X[keep], Y[keep]


def main() -> int:
    t0 = time.time()
    if CACHE.exists():
        chorales = json.loads(CACHE.read_text(encoding="utf-8"))
    else:
        chorales = export()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(chorales), encoding="utf-8")
    train, held = split([prepare(c) for c in chorales])
    print(f"{len(chorales)} chorales: {len(train)} to learn from, {len(held)} held out ({time.time() - t0:.0f} s)")
    out = learn_tables(train)
    out["source"] = (f"music21 corpus, Bach chorales ({len(train)} pieces; {len(held)} held out, see "
                     f"tools/learn_chord_tables.py); built {time.strftime('%Y-%m-%d')}")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "bach.json").write_text(json.dumps(out, indent=0), encoding="utf-8")
    X, Y = dataset(train)
    Xh, Yh = dataset(held)
    arrays = {"count": np.array(len(ENSEMBLE)), "held_out": np.array(sorted(c["name"] for c in held))}
    logps = []
    for i, (seed, hidden, drop) in enumerate(ENSEMBLE):
        P = train_mlp(X, Y, hidden=hidden, drop=drop, seed=seed)
        for k, v in P.items():
            arrays[f"{k}_{i}"] = v.astype(np.float16)
        logps.append(MM.forward({k: v.astype(np.float16).astype(np.float64) for k, v in P.items()}, Xh))
        acc = (np.mean(logps, 0).argmax(1) == Yh).mean()
        print(f"network {i}: {hidden} units; held-out beat accuracy of the ensemble so far {acc:.3f} "
              f"({time.time() - t0:.0f} s)")
    np.savez_compressed(TABLES / "bach_mlp.npz", **arrays)
    fixture = [{"name": c["name"], "num": c["num"], "tonic": c["tonic"], "mode": c["mode"], "origin": c["origin"],
                "melody": c["parts"][0], "truth": c["truth"]} for c in sorted(held, key=lambda c: c["name"])]
    HELDOUT_FIXTURE.write_text(json.dumps(fixture, separators=(",", ":")), encoding="utf-8")
    print(f"wrote bach.json, bach_mlp.npz and {HELDOUT_FIXTURE.name} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
