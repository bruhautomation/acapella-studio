"""Tune the note-making rules on saved pitch curves (no re-separation). Tune on two takes, check the third.
Usage: python tests/sweep_voicing.py"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_dcs as B  # noqa: E402
import numpy as np  # noqa: E402

from core.ensemble import PARTS, Voicing, load_curves, notes_from_curves  # noqa: E402

TUNE = ["DCS_LI_QuartetA_Take01", "DCS_TP_QuartetA_Take01"]
HOLD = ["DCS_LI_QuartetB_Take02"]
cache = {t: load_curves(B.OUT / "new" / t) for t in TUNE + HOLD}


def score(P: Voicing, takes) -> np.ndarray:
    rows = []
    for t in takes:
        raw, mix_db = cache[t]
        found, _ = notes_from_curves({k: tuple(np.copy(x) for x in v) for k, v in raw.items()}, mix_db, P)
        names = dict(PARTS)
        est = {names[k]: np.array([[n.start, n.end, n.pitch] for n in notes]).reshape(-1, 3)
               for k, (notes, act) in found.items() if len(notes) >= 8 and act >= 0.04}
        rows += [r[2:] for r in B.evaluate_est(t, est)]
    return np.array(rows).mean(0)


base = Voicing()
print("current      ", score(base, TUNE).round(3), "held-out", score(base, HOLD).round(3))
grid = dict(gap_frames=[4, 8, 15, 25], merge_gap=[0.03, 0.15, 0.3], split_min=[0.1, 0.3, None], min_dur=[0.1, 0.15, 0.25])
results = []
for vals in itertools.product(*grid.values()):
    P = Voicing(**dict(zip(grid, vals)))
    s = score(P, TUNE)
    results.append((s[0] + s[2], s, P))
results.sort(key=lambda r: -r[0])
for _, s, P in results[:6]:
    print(f"exact {s[0]:.3f} chroma {s[1]:.3f} F1 {s[2]:.3f}  {P}")
best = results[0][2]
print("best on held-out take:", score(best, HOLD).round(3), " (current rules:", score(base, HOLD).round(3), ")")
