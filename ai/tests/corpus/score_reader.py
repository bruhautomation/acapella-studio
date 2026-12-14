"""Score the vector PDF reader against the engraved corpus (testdata/pdfcorpus/*/truth.json).

For every case and engraver: parts found, measures, and per part
  notes  = F1 of (onset, pitch) pairs,
  dur    = share of matched notes whose duration is right,
  lyric  = share of truth syllables found on the right note.
Usage:  python tests/corpus/score_reader.py [--only PREFIX] [--engraver musescore|lilypond] [-v]
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
AI = HERE.parents[2]
sys.path.insert(0, str(AI))
CORPUS = AI / "testdata" / "pdfcorpus"


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def score_case(case: Path, engraver: str, verbose: bool = False) -> dict:
    from core.vecscore.score import read_pdf

    truth = json.loads((case / "truth.json").read_text(encoding="utf-8"))
    pdf = case / f"{engraver}.pdf"
    t0 = time.time()
    r = read_pdf(str(pdf), log=lambda *a: None)
    secs = time.time() - t0
    shift = (r.bar_one - truth["pickup_quarters"]) if r.bar_one else 0.0
    out = {"case": case.name, "engraver": engraver, "secs": secs, "parts_truth": truth["num_parts"],
           "parts_read": len(r.parts), "measures_truth": truth["num_measures"], "measures_read": r.measures,
           "names_read": [p["name"] for p in r.parts], "per_part": [], "issues": r.issues}
    # parts: truth parts in order; a two-voice staff in truth is one part with voices -> compare merged sets
    read_parts = r.parts
    tp = truth["parts"]
    if len(read_parts) != len(tp):
        # merge reader's "(upper)/(lower)" splits back per staff name for a fair note comparison
        merged: dict[str, list] = {}
        for p in read_parts:
            base = p["name"].replace(" (upper)", "").replace(" (lower)", "")
            merged.setdefault(base, []).extend(zip(p["notes"], p.get("verses") or [{}] * len(p["notes"])))
        read_parts = []
        for k, v in merged.items():
            v.sort(key=lambda nv: nv[0])
            read_parts.append({"name": k, "notes": [n for n, _ in v], "verses": [vv for _, vv in v]})
    for i, t in enumerate(tp):
        tn = [(round(s, 3), d, m, ly) for s, d, m, ly in t["notes"]]
        rn = [(round(s - shift, 3), d, m, ly) for s, d, m, ly in (read_parts[i]["notes"] if i < len(read_parts) else [])]
        tkey = {}
        for s, d, m, ly in tn:
            tkey.setdefault((round(s, 2), m), (d, ly))
        rkey = {}
        for s, d, m, ly in rn:
            rkey.setdefault((round(s, 2), m), (d, ly))
        both = set(tkey) & set(rkey)
        prec = len(both) / max(1, len(rkey))
        rec = len(both) / max(1, len(tkey))
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        dur_ok = sum(1 for k in both if abs(tkey[k][0] - rkey[k][0]) < 0.02) / max(1, len(both))
        syl = [k for k in tkey if tkey[k][1]]
        lyr_ok = sum(1 for k in syl if k in rkey and _norm(rkey[k][1]) == _norm(tkey[k][1])) / max(1, len(syl)) \
            if syl else None
        # later verses (2, 3, ...): the syllable printed under each note in that verse's line
        rp = read_parts[i] if i < len(read_parts) else {"notes": [], "verses": []}
        rverse = {}
        for (s0, d, m, ly), vv in zip(rp["notes"], rp.get("verses") or [{}] * len(rp["notes"])):
            rverse.setdefault((round(s0 - shift, 2), m), {str(k): v for k, v in vv.items()})
        tv = [(k, num, txt) for (s0, d, m, ly), vv in zip(t["notes"], t.get("lyrics_all_verses") or [])
              for k in [(round(s0, 2), m)] for num, txt in vv.items() if num != "1" and txt]
        # Compared as the words on each note in verse order: which number a line carries where it is the
        # only one printed is the engraver's layout (MuseScore keeps a lone verse 2 at verse 2's height,
        # LilyPond moves it up to line 1); the words, and their order on the note, are what is sung.
        tall = {(round(s0, 2), m): [vv[k] for k in sorted(vv, key=int) if vv[k]]
                for (s0, d, m, ly), vv in zip(t["notes"], t.get("lyrics_all_verses") or [])}
        multi = {k for k, ws in tall.items() if any(num != "1" for (kk, num, _t) in tv if kk == k)}
        said = lambda k: [_norm(rverse.get(k, {})[n]) for n in sorted(rverse.get(k, {}), key=int)  # noqa: E731
                          if rverse.get(k, {})[n]]
        verse_ok = (sum(1 for k in multi if said(k) == [_norm(w) for w in tall[k]]) / len(multi)
                    if multi else None)
        row = {"name": t["name"], "f1": f1, "dur": dur_ok, "lyric": lyr_ok, "verses": verse_ok,
               "n_truth": len(tkey), "n_read": len(rkey)}
        if verbose and tv:
            row["bad_verses"] = [(k, tall[k], rverse.get(k, {})) for k in sorted(multi)
                                 if said(k) != [_norm(w) for w in tall[k]]][:8]
        if verbose:
            miss = sorted(set(tkey) - set(rkey))[:8]
            extra = sorted(set(rkey) - set(tkey))[:8]
            badd = sorted((k, tkey[k][0], rkey[k][0]) for k in both if abs(tkey[k][0] - rkey[k][0]) >= 0.02)[:6]
            badl = sorted((k, tkey[k][1], rkey.get(k, ("", "-"))[1]) for k in syl
                          if not (k in rkey and _norm(rkey[k][1]) == _norm(tkey[k][1])))[:6]
            row.update(missing=miss, extra=extra, bad_dur=badd, bad_lyric=badl)
        out["per_part"].append(row)
    return out


def score_sung(case: Path, engraver: str) -> dict | None:
    """The score written out as sung (repeats expanded), against the truth's own sung order: the bar order,
    then every note (onset, pitch, duration) and its words on each pass. None when the case has no
    sung_order in its truth."""
    from core.vecscore.score import expand_repeats, read_pdf

    truth = json.loads((case / "truth.json").read_text(encoding="utf-8"))
    order = truth.get("sung_order")
    if not order:
        return None
    x = expand_repeats(read_pdf(str(case / f"{engraver}.pdf"), log=lambda *a: None))
    got_order = [b + 1 for b, _p in x.sung_order]
    bar = 4.0 * int(truth["time_signatures"][0][1].split("/")[0]) / int(truth["time_signatures"][0][1].split("/")[1])
    passes, seen = [], {}
    for b in order:
        seen[b] = seen.get(b, 0) + 1
        passes.append(seen[b])
    times = {b: order.count(b) for b in order}
    notes_ok = words_ok = total = 0
    for i, tp in enumerate(truth["parts"]):
        verses = tp.get("lyrics_all_verses") or [{"1": n[3]} if n[3] else {} for n in tp["notes"]]
        by_bar: dict[int, list] = {}
        for n, vv in zip(tp["notes"], verses):
            by_bar.setdefault(int(n[0] // bar) + 1, []).append((n, vv))
        want = []
        for k, (b, p) in enumerate(zip(order, passes)):
            lines = {num for _n, vv in by_bar.get(b, []) for num in vv}
            for (s0, d, m, _ly), vv in by_bar.get(b, []):
                if times[b] == 1:
                    text = vv[min(vv, key=int)] if vv else ""
                elif str(p) in vv:
                    text = vv[str(p)]
                elif vv and len(lines) == 1:
                    text = vv[min(vv, key=int)]
                else:
                    text = ""
                want.append((round(k * bar + s0 - (b - 1) * bar, 2), m, d, _norm(text)))
        got = {(round(s0, 2), m): (d, _norm(ly)) for s0, d, m, ly in (x.parts[i]["notes"] if i < len(x.parts) else [])}
        for s0, m, d, text in want:
            total += 1
            g = got.get((s0, m))
            if g and abs(g[0] - d) < 0.02:
                notes_ok += 1
                words_ok += g[1] == text
    return {"order_ok": got_order == order, "order": got_order, "notes": notes_ok / max(1, total),
            "words": words_ok / max(1, total), "bars": x.measures, "bars_truth": len(order)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--engraver", default="")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    faulthandler.dump_traceback_later(170, exit=True)
    rows = []
    for case in sorted(CORPUS.iterdir()):
        if not (case / "truth.json").exists() or not case.name.startswith(a.only):
            continue
        for eng in ("musescore", "lilypond"):
            if a.engraver and eng != a.engraver or not (case / f"{eng}.pdf").exists():
                continue
            try:
                res = score_case(case, eng, a.v)
            except Exception as exc:  # noqa: BLE001
                import traceback
                res = {"case": case.name, "engraver": eng, "error": f"{type(exc).__name__}: {exc}",
                       "trace": traceback.format_exc(limit=4)}
            rows.append(res)
            if "error" in res:
                print(f"{case.name:28s} {eng:9s} ERROR {res['error']}")
                if a.v:
                    print(res["trace"])
                continue
            pp = res["per_part"]
            f1 = sum(p["f1"] for p in pp) / max(1, len(pp))
            du = sum(p["dur"] for p in pp) / max(1, len(pp))
            ly = [p["lyric"] for p in pp if p["lyric"] is not None]
            print(f"{case.name:28s} {eng:9s} parts {res['parts_read']}/{res['parts_truth']} "
                  f"bars {res['measures_read']}/{res['measures_truth']}  notes {f1:6.1%}  dur {du:6.1%}  "
                  f"lyric {(sum(ly) / len(ly)) if ly else float('nan'):6.1%}"
                  + (f"  verses {sum(vs) / len(vs):6.1%}" if (vs := [p["verses"] for p in pp if p.get("verses") is not None]) else "")
                  + f"  {res['secs']:.1f}s")
            if a.v:
                print("     names:", res["names_read"])
                for p in pp:
                    if p["f1"] < 0.999 or p["dur"] < 0.999 or (p["lyric"] is not None and p["lyric"] < 0.999)                             or (p.get("verses") is not None and p["verses"] < 0.999):
                        print(f"     {p['name']}: f1 {p['f1']:.2f} dur {p['dur']:.2f} lyric {p['lyric']} "
                              f"n {p['n_read']}/{p['n_truth']}")
                        for k in ("missing", "extra", "bad_dur", "bad_lyric", "bad_verses"):
                            if p.get(k):
                                print(f"        {k}: {p[k]}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
