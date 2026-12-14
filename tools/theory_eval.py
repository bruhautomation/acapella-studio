"""Measure the arranging engine: the audit's metrics, the style bands, chord agreement and time.

    .venv\\Scripts\\python.exe tools\\theory_eval.py [amazing_grace_result.json] [out.json]

Leave-one-out: each reference arrangement's melody is re-arranged in its own style and compared with the
original (tests/theory_cases.py). Amazing Grace (the user's sung take, through the grid) is arranged in every
style, as detected and with its meter set to 3/4.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from acapella.compose import arranger as A  # noqa: E402
from acapella.compose.theory import engine as EN  # noqa: E402
from acapella.compose.theory import evaluate as E  # noqa: E402
import theory_cases as TC  # noqa: E402


def spec_for(style: str, voices: int = 4, melody_top: bool = True) -> A.Spec:
    spec = A.Spec.for_style(style)
    spec.voices = voices
    spec.complexity = "medium"
    if melody_top and style != "barbershop":
        spec.melody_from_top = 0
    return spec


def run_case(case, style: str, voices: int = 4, melody_top: bool = True) -> dict:
    spec = spec_for(style, voices, melody_top)
    if not melody_top:
        import statistics
        spec.melody_from_top = A.default_melody_voice(spec, statistics.median(n.pitch for n in case.song.melody))
    t0 = time.perf_counter()
    res = EN.arrange(case.song, spec)
    ms = (time.perf_counter() - t0) * 1000
    arr = res.arrangement
    parts = [(v.plan.name, [(n[0], n[1], n[2]) for n in v.notes]) for v in arr.voices if v.notes]
    mel = next(v.plan.name for v in arr.voices if v.plan.melody)
    bass = next((v.plan.name for v in arr.voices if v.plan.bass), None)
    m = E.analyse(parts, mel, case.num)
    out = {k: v for k, v in m.items() if k not in ("voices", "chords_seen", "slices")}
    harm = [v for n, v in m["voices"].items() if n != mel]
    inner = [v for n, v in m["voices"].items() if n not in (mel, bass)]
    out.update(ms=round(ms, 1), engine_ms=res.ms, band=E.check_band(m, style, mel, bass, case.num),
               checks=arr.problems,
               harm_pitches=min((v["pcs"] for v in harm), default=0),
               inner_step=round(min((v["step"] for v in inner), default=1.0), 2),
               harm_mean_iv=round(sum(v["mean_iv"] for v in harm) / max(1, len(harm)), 2),
               longest_loop=max((v["longest_rhythm_loop"] for v in harm), default=0),
               progression=res.progression.summary(res.mode)[:160])
    if len(case.original) > 1:
        top = min(n[0] for n in case.original[0])
        end = max(n[1] for n in case.original[0])
        truth = E.label_chords(case.original, case.song.key_root, top, end)
        ours = E.label_chords([p for _n, p in parts], case.song.key_root, top, end)
        out["agreement"] = E.chord_agreement(ours, truth)
        ref = E.analyse([(f"v{i}", p) for i, p in enumerate(case.original)], "v0", case.num)
        out["reference"] = {k: ref[k] for k in ("chord_changes_per_bar", "parallels_per_bar", "chord_tone_share")}
    return out


def main(argv) -> int:
    report: dict = {"leave_one_out": {}, "amazing_grace": {}}
    for case in TC.leave_one_out():
        report["leave_one_out"][case.name] = run_case(case, case.style)
        r = report["leave_one_out"][case.name]
        print(f"{case.name[:28]:28s} {case.style:8s} {r['ms']:6.1f} ms  changes/bar {r['chord_changes_per_bar']:4.2f} "
              f"(ref {r.get('reference', {}).get('chord_changes_per_bar', '-')})  par/bar {r['parallels_per_bar']:4.2f}  "
              f"triad agree {r.get('agreement', {}).get('triad', '-')}  band {r['band'] or 'ok'}")
    if len(argv) > 1:
        for meter in (None, 3):
            case, grid = TC.sung_case(Path(argv[1]), meter, "Amazing Grace")
            label = f"meter {grid.beats_per_bar}/4" + (" (detected)" if meter is None else " (set by the user)")
            report["amazing_grace"][label] = {}
            for style in [s.key for s in A.STYLES]:
                r = run_case(case, style, 5 if style in ("pop", "collegiate", "gospel", "contemporary",
                                                          "closeharmony") else 4, melody_top=False)
                report["amazing_grace"][label][style] = r
                print(f"AG {label:24s} {style:13s} {r['ms']:6.1f} ms changes/bar {r['chord_changes_per_bar']:4.2f} "
                      f"par/bar {r['parallels_per_bar']:4.2f} pitches>= {r['harm_pitches']:2d} loop {r['longest_loop']} "
                      f"band {r['band'] or 'ok'}")
    if len(argv) > 2:
        Path(argv[2]).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
