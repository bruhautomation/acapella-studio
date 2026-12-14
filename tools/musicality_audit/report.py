"""Turns results.json into report.md: per-style tables against the references and the naive control."""
from __future__ import annotations

import collections
import statistics

import numpy as np

import metrics as M

COLS = [  # key, header, better ("low" / "high" / "ref" = close to the reference)
    ("chord_changes_per_bar", "chords/bar", "ref"),
    ("root_motion_js", "root-motion dist.", "low"),
    ("harsh_beat_share", "harsh beats", "low"),
    ("melody_semitone_clash", "melody clashes", "low"),
    ("parallels_per_bar", "par. 5/8 per bar", "low"),
    ("crossings_per_bar", "crossings/bar", "low"),
    ("inner_leaps", "inner leaps >5", "low"),
    ("backing_onsets_together", "backing together", "high"),
    ("backing_restrike_share", "pad restrikes", "low"),
    ("bass_above_share", "bass not lowest", "low"),
    ("bass_root_share", "bass on root", "high"),
    ("b9_over_bass", "b9 over bass", "low"),
    ("final_bass_tonic", "last note: bass on tonic", "high"),
    ("engine_chords_per_bar", "engine chords/bar", "ref"),
]


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return round(float(np.mean(xs)), 3) if xs else None


def _row_values(row, ref_motion):
    m = row["metrics"]
    inner = [v for n, v in m["voices"].items() if n not in ("Melody", "Bass") and not n.lower().startswith("bass")]
    return {
        "chord_changes_per_bar": m["chord_changes_per_bar"],
        "root_motion_js": M.js_distance(m["root_motion"], ref_motion) if sum(m["root_motion"]) else None,
        "harsh_beat_share": m["harsh_beat_share"],
        "melody_semitone_clash": m["melody_semitone_clash"],
        "parallels_per_bar": m["parallels_per_bar"],
        "crossings_per_bar": m["crossings_per_bar"],
        "inner_leaps": _mean([v["leap_gt5"] for v in inner]),
        "backing_onsets_together": m["backing_onsets_together"],
        "backing_restrike_share": m["backing_restrike_share"],
        "bass_above_share": m["bass_above_share"],
        "bass_root_share": m["bass_root_share"],
        "b9_over_bass": m["b9_over_bass"],
        "final_bass_tonic": 1.0 if m["final_bass_tonic"] else 0.0,
        "engine_chords_per_bar": (round(len(row["chords"]) / m["bars"], 2) if row.get("chords") else None),
    }


def build(results) -> str:
    out = ["# Strata musicality audit", ""]
    # reference root-motion profile: every reference texture pooled
    ref_rm = np.zeros(11)
    for e in results["harmony"]:
        for r in e["rows"]:
            if r["kind"] == "reference" and "Bach" in e["name"]:
                ref_rm += np.asarray(r["metrics"]["root_motion"]) * r["metrics"]["bars"]
    ref_rm = (ref_rm / max(1e-9, ref_rm.sum())).tolist()

    table = collections.defaultdict(list)
    for e in results["harmony"]:
        for r in e["rows"]:
            if "error" in r:
                table[r["kind"]].append({"error": r["error"]})
                continue
            table[r["kind"]].append(_row_values(r, ref_rm))
    kinds = ["reference", "reference-acappella", "baseline"] + sorted(k for k in table if k.startswith("cowriter:")) + \
        sorted(k for k in table if k.startswith("wizard:")) + sorted(k for k in table if k.startswith("restyled:"))
    out += ["## Harmony: every style vs the real harmonisations and a naive control", "",
            "Averages over the test melodies. *reference* = the composer's own harmony (Bach; the God Rest Ye "
            "arrangement), *baseline* = a deliberately naive I-IV-V-vi block-chord harmoniser. *restyled* = the "
            "wizard rewriting the whole song into the style's feel (meter, swing, pushes), measured in its new "
            "meter.", "",
            "| kind | " + " | ".join(h for _k, h, _b in COLS) + " | errors |",
            "|---|" + "---|" * (len(COLS) + 1)]
    for k in kinds:
        rows = [r for r in table[k] if "error" not in r]
        errs = sum(1 for r in table[k] if "error" in r)
        vals = [(_mean([r[c] for r in rows])) for c, _h, _b in COLS]
        out.append(f"| {k} | " + " | ".join("" if v is None else f"{v:g}" for v in vals) + f" | {errs} |")
    out.append("")

    out += ["## What the co-writer recommends (Harmonize, no words typed)", ""]
    for r in results["recommend"]:
        if "error" in r:
            out.append(f"- {r['name']}: ERROR {r['error']}")
        else:
            out.append(f"- {r['name']}: " + "; ".join(f"{lab} ({sc:+.2f})" for lab, _st, sc in r["cards"]))
    out.append("")

    mel = results["melody"]
    if mel:
        out += ["## Melody: Continue (bars 3-4 from bars 1-2)", "",
                f"Melody model trained on {results.get('melody_model_tunes')} tunes (Essen folk songs + training "
                "chorales; the test tunes excluded). IC = information content in bits per note: how surprising "
                "the line is to a listener who knows this music. Lower is more idiomatic.", "",
                "| line | IC bits/note | steps | leaps >7th | unrecovered leaps | turns/note | ends on chord-ish tonic | motif rhythm kept | out of key |",
                "|---|---|---|---|---|---|---|---|---|"]
        for key in ("real", "top", "random"):
            ms = [r[key + "_m"] for r in mel]
            out.append(f"| {key} | {_mean([r[key + '_ic'] for r in mel])} | {_mean([m['step_share'] for m in ms])} | "
                       f"{_mean([m['leap_gt7'] for m in ms])} | {_mean([m['unrecovered_leaps'] for m in ms])} | "
                       f"{_mean([m['turns_per_note'] for m in ms])} | {_mean([m['ends_on_tonic'] for m in ms])} | "
                       f"{_mean([m.get('motif_rhythm_overlap') for m in ms])} | {_mean([m['out_of_key'] for m in ms])} |")
        for grp in ("folk", "bach"):
            g = [r for r in mel if r["name"].startswith(grp)]
            if g:
                out.append(f"| {grp} tunes only: real / top / random | {_mean([r['real_ic'] for r in g])} / "
                           f"{_mean([r['top_ic'] for r in g])} / {_mean([r['random_ic'] for r in g])} | | | | | | | |")
        better = sum(r["top_ic"] < r["real_ic"] for r in mel)
        beats_rand = sum(r["top_ic"] < r["random_ic"] for r in mel)
        out += ["", f"Top idea more idiomatic than the real tune: {better}/{len(mel)}; than a random walk: "
                    f"{beats_rand}/{len(mel)}.", ""]
        best_of = sum(min(r["ideas_ic"]) < r["real_ic"] for r in mel)
        rank_ok = sum(r["ideas_ic"][0] == min(r["ideas_ic"]) for r in mel)
        out += [f"Best of the 3 shown ideas beats the real tune: {best_of}/{len(mel)}. The card ranked first is "
                f"also the most idiomatic of the three: {rank_ok}/{len(mel)} (chance = 1/3).", ""]
    if mel:
        by = collections.defaultdict(list)
        for r in mel:
            for i, ic in zip(r["ideas"], r["ideas_ic"]):
                by[i["label"].split(",")[0]].append((ic - r["real_ic"], i["score"]))
        # within each request (scores of different tunes are not on one scale): demean per request
        xs, ys = [], []
        for r in mel:
            sc = np.array([i["score"] for i in r["ideas"]], float)
            ic = np.array(r["ideas_ic"], float)
            if len(sc) > 1:
                xs += list(sc - sc.mean())
                ys += list(ic - ic.mean())
        out += ["### The co-writer's own ranking vs idiomaticity", "",
                "| strategy | ideas shown | bits/note worse than the real tune | the app's own score |", "|---|---|---|---|"]
        for k, v in sorted(by.items(), key=lambda kv: np.mean([a for a, _b in kv[1]])):
            out.append(f"| {k} | {len(v)} | {np.mean([a for a, _b in v]):.2f} | {np.mean([b for _a, b in v]):.2f} |")
        out += ["", f"Correlation between the app's score and how idiomatic an idea is, among the ideas shown for "
                    f"one request: {-np.corrcoef(xs, ys)[0, 1]:.2f} (1 = the ranking agrees with real music, "
                    f"0 = unrelated).", ""]
        pools = [r for r in mel if r.get("pool_ic")]
        if pools:
            share = np.mean([np.mean(np.array(r["pool_ic"]) > r["ideas_ic"][0]) for r in pools])
            out += [f"Of all the candidates the co-writer weighed, the card it ranks first is more idiomatic "
                    f"than {share:.0%} of them (50% = a random pick).", ""]
    return "\n".join(out)
