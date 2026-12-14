"""Benchmark transcription against real a cappella quartets with known notes.

Data: Dagstuhl ChoirSet (Rosenzweig et al., TISMIR 2020, CC BY 4.0) - quartets, one singer per part, recorded
with a stereo room mic, and the score's notes for S/A/T/B time-aligned to that recording.
Put the files in testdata/dcs/ (see README). Usage:
    python tests/benchmark_dcs.py [--old] [--force]

Per reference part (matched to the best output part):
  exact   share of the part's sung time where the transcription has exactly the right note
  chroma  same, but an octave error counts as right
  note F1 notes with the right pitch starting within 150 ms (mir_eval, offsets ignored)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import paths  # noqa: E402,F401

import mir_eval  # noqa: E402
import numpy as np  # noqa: E402
import pretty_midi  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

DATA = ROOT / "testdata" / "dcs"
OUT = ROOT / "testdata" / "dcs_out"
TAKES = ["DCS_LI_QuartetA_Take01", "DCS_LI_QuartetB_Take02", "DCS_TP_QuartetA_Take01"]
HOP = 0.01


def ref_parts(take: str) -> dict[str, np.ndarray]:
    out = {}
    for v in "SATB":
        a = np.loadtxt(DATA / f"{take}_Stereo_STM_{v}.csv", delimiter=",", ndmin=2)
        out[v] = a  # start, end, midi
    return out


def est_parts(mid: Path) -> dict[str, np.ndarray]:
    pm = pretty_midi.PrettyMIDI(str(mid))
    return {i.name: np.array([[n.start, n.end, n.pitch] for n in i.notes]) for i in pm.instruments
            if not i.is_drum and i.notes}


def roll(notes: np.ndarray, n: int) -> np.ndarray:
    r = np.zeros(n)
    for s, e, p in notes:
        r[int(s / HOP):int(e / HOP)] = p
    return r


def scores(ref: np.ndarray, est: np.ndarray, n: int) -> tuple[float, float, float]:
    rr, er = roll(ref, n), roll(est, n)
    on = rr > 0
    exact = float(np.mean(er[on] == rr[on])) if on.any() else 0.0
    chroma = float(np.mean((er[on] > 0) & ((er[on] - rr[on]) % 12 == 0))) if on.any() else 0.0
    if len(est) == 0:
        return exact, chroma, 0.0
    _, _, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref[:, :2], mir_eval.util.midi_to_hz(ref[:, 2]), est[:, :2], mir_eval.util.midi_to_hz(est[:, 2]),
        onset_tolerance=0.15, pitch_tolerance=50, offset_ratio=None)
    return exact, chroma, float(f1)


def run_new(take: str, force: bool) -> Path:
    from core import ensemble

    d = OUT / "new" / take
    if force or not (d / "parts.mid").exists():
        ensemble.run(str(DATA / f"{take}_Stereo_STM.wav"), d, log=lambda *a: None)
    # the engine delays notes to align beats; undo that for scoring against the recording
    import json

    off = json.loads((d / "result.json").read_text()).get("audio_offset_s", 0.0)
    return d / "parts.mid", off


def run_old(take: str, force: bool) -> Path:
    from core import transcribe as T

    d = OUT / "old" / take
    mids = list(d.glob("* - all parts.mid"))
    if force or not mids:
        T.main([str(DATA / f"{take}_Stereo_STM.wav"), "-o", str(d), "--no-perc"])
        mids = list(d.glob("* - all parts.mid"))
    return mids[0], 0.0


def evaluate(take: str, mid: Path, offset: float) -> list[tuple]:
    est = est_parts(mid)
    for k in est:
        est[k] = est[k] - np.array([offset, offset, 0])
    return evaluate_est(take, est)


def evaluate_est(take: str, est: dict[str, np.ndarray]) -> list[tuple]:
    ref = ref_parts(take)
    est = {k: v for k, v in est.items() if len(v)}
    n = int(max(max(r[:, 1].max() for r in ref.values()),
                max((e[:, 1].max() for e in est.values()), default=0)) / HOP) + 10
    names = list(est)
    M = np.zeros((4, max(1, len(names))))
    cache = {}
    for i, v in enumerate("SATB"):
        for j, nm in enumerate(names):
            cache[(v, nm)] = scores(ref[v], est[nm], n)
            M[i, j] = cache[(v, nm)][0] + cache[(v, nm)][2]
    ri, ci = linear_sum_assignment(-M)
    rows = []
    for i, j in zip(ri, ci):
        v = "SATB"[i]
        nm = names[j] if names else "-"
        rows.append((v, nm) + (cache[(v, nm)] if names else (0, 0, 0)))
    for v in "SATB":
        if v not in [r[0] for r in rows]:
            rows.append((v, "(none)", 0.0, 0.0, 0.0))
    return sorted(rows, key=lambda r: "SATB".index(r[0]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true", help="also run the previous engine for comparison")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    engines = [("new", run_new)] + ([("old", run_old)] if a.old else [])
    totals: dict[str, list] = {e: [] for e, _ in engines}
    for take in TAKES:
        print(f"\n== {take}")
        for eng, fn in engines:
            mid, off = fn(take, a.force)
            for v, nm, ex, ch, f1 in evaluate(take, mid, off):
                totals[eng].append((ex, ch, f1))
                print(f"  {eng:3s} {v} <- {nm[:22]:22s} exact {ex:6.1%}  chroma {ch:6.1%}  note F1 {f1:6.1%}")
    print("\n== average over all parts")
    for eng, t in totals.items():
        t = np.array(t)
        print(f"  {eng:3s} exact {t[:, 0].mean():6.1%}  chroma {t[:, 1].mean():6.1%}  note F1 {t[:, 2].mean():6.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
