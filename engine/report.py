"""Print the side-by-side tables in README.md from engine/results/*.json.

    .venv\\Scripts\\python.exe engine\\report.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def load(name: str) -> dict | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ms(v, nd=0):
    return "–" if v is None else f"{v:,.{nd}f}"


def per_kind(r: dict, kind: str, field: str):
    vals = []
    for e in r["events"]:
        if e["name"] != kind:
            continue
        if field == "heard":
            v = e["heard_ms"]
        else:
            v = e["t_applied"] - e["t_cmd"]
            if v != v:          # NaN: render never landed in the run
                v = None
        if v is not None:
            vals.append(v)
    return vals


def cell(vals, nd=0):
    if not vals:
        return "–"
    med = statistics.median(vals)
    return f"{med:,.{nd}f}" + (f" (max {max(vals):,.{nd}f})" if len(vals) > 1 else "")


def run_row(label: str, r: dict | None) -> str:
    if r is None:
        return f"| {label} | not run |" + " |" * 8
    old = r["engine"] == "strata-current"
    lat = "–" if old else ms(r.get("device_output_latency_ms"), 1)
    d = r["device"]
    mode = ("exclusive" if ("exclusive=True" in d or "Exclusive" in d)
            else "shared low-latency" if "Low Latency" in d else "shared")
    return (f"| {label} | {mode} "
            f"| {r['block']} | {r['callbacks']:,} | {ms(r['mean_callback_ms'], 3)} | {ms(r['slowest_callback_ms'], 2)} "
            f"| {ms(r['max_gap_ms'], 1)} | {r['gaps_over_2x']} | {r['xruns'] if r['xruns'] is not None else '–'} "
            f"| {ms(r['cpu_percent_one_core'], 1)} | {lat} |")


def change_row(label: str, r: dict | None) -> str:
    if r is None:
        return f"| {label} | not run |" + " |" * 5
    old = r["engine"] == "strata-current"
    parts = []
    for kind in ("fader_down", "fader_up", "mute_on", "mute_off"):
        parts.append(cell(per_kind(r, kind, "heard"), 0 if old else 1))
    field = "heard" if r["engine"] == "tracktion-app" else "applied"
    fx = per_kind(r, "fx_on", field) + per_kind(r, "fx_off", field)
    parts.append(cell(fx, 0 if old else 1))
    return f"| {label} | " + " | ".join(parts) + " |"


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    runs = [
        ("current", "old_{}"),
        ("Tracktion", "poc_{}"),
        ("Tracktion", "poc_lowlat_{}"),
        ("current", "old_shared_{}"),
        ("Tracktion", "poc_shared_{}"),
        ("Tracktion in the app, real FX", "rt_app_{}"),
    ]
    print("| engine | mode | block | callbacks | mean cb ms | slowest cb ms | max gap ms | gaps > 2x | xruns | CPU % of 1 core | out latency ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for label, pat in runs:
        for b in (128, 256, 512):
            r = load(pat.format(b))
            if r is not None:
                print(run_row(label, r))
    print()
    print("Change -> heard at the output, ms (median, max). Effects: change -> applied "
          "(server: made on the message thread; current: re-rendered mix swapped in).")
    print()
    print("| engine / block | fader -40 dB | fader back | mute | unmute | EQ on/off applied |")
    print("|---|---|---|---|---|---|")
    for label, pat in runs:
        for b in (128, 256, 512):
            r = load(pat.format(b))
            if r is not None:
                d = r["device"]
                mode = ("excl" if ("exclusive=True" in d or "Exclusive" in d) else "shared LL" if "Low Latency" in d else "shared")
                print(change_row(f"{label}, {mode}, {r['block']}", r))
    rtts = [e["rtt_ms"] for b in (128, 256, 512) for pat in ("poc_{}", "poc_shared_{}", "poc_lowlat_{}")
            if (r := load(pat.format(b))) for e in r["events"]]
    if rtts:
        print(f"\nTracktion command round trip: median {statistics.median(rtts):.2f} ms, max {max(rtts):.2f} ms "
              f"over {len(rtts)} commands")


if __name__ == "__main__":
    main()
