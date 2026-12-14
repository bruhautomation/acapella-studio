"""Strata musicality audit: does the co-writer / arranger write music, judged against real music?

    python tools/musicality_audit/run_audit.py [--quick] [--no-audio]

Writes tools/musicality_audit/out/: report.md, results.json, and audio/ (MIDI + MP3 rendered with a GM choir
soundfont) so the numbers can be checked by ear, side by side with the reference for the same melody.

Nothing in here imports the app's evaluator (theory/evaluate.py, phrases.score): see metrics.py for why.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))

import metrics as M  # noqa: E402
from acapella.compose import arranger as A  # noqa: E402
from acapella.compose import coassist as CA  # noqa: E402
from acapella.compose.theory import engine as EN  # noqa: E402
from acapella.core.model import Note, PartRole  # noqa: E402
from acapella.core.timebase import TempoEvent, TempoMap, TimeSignatureEvent  # noqa: E402

OUT = HERE / "out"
CACHE = ROOT / "tools" / ".cache"
STYLES = list(CA.HARMONY_STYLES)


# =========================================================================== tiny project stand-ins
class _Part:
    def __init__(self, pid, name, role, notes):
        self.id, self.name, self.role, self.notes = pid, name, role, notes


class _Score:
    def __init__(self, tm, tonic, mode, parts):
        self.tempo_map, self.key_root, self.key_mode, self.parts = tm, tonic, mode, parts

    def part_by_id(self, pid):
        return next((p for p in self.parts if p.id == pid), None)


class _Project:
    def __init__(self, score):
        self.score, self.tracks, self.name = score, [], "audit"

    def track_by_id(self, _t):
        return None

    def section_at(self, _b):
        return None


def tempo_map(num, origin, bpm=90.0):
    tm = TempoMap()
    tm.events = [TempoEvent(0.0, bpm)]
    tm.signatures = [TimeSignatureEvent(0, num, 4)]
    tm.bar_origin_beat = origin
    return tm


def project_for(melody, num, origin, tonic, mode, bpm=90.0):
    part = _Part("mel", "Melody", PartRole.SOPRANO, [Note(s, e, p) for s, e, p in melody])
    return _Project(_Score(tempo_map(num, origin, bpm), tonic, mode, [part]))


# =========================================================================== test material
def _n(seq, start=0.0):
    """[(midi, beats)] -> notes; midi None = rest."""
    out, t = [], start
    for p, d in seq:
        if p is not None:
            out.append((t, t + d, p))
        t += d
    return out


C4, D4, E4, F4, G4, A4, B4, C5 = 60, 62, 64, 65, 67, 69, 71, 72
TWINKLE = _n([(C4, 1), (C4, 1), (G4, 1), (G4, 1), (A4, 1), (A4, 1), (G4, 2), (F4, 1), (F4, 1), (E4, 1), (E4, 1),
              (D4, 1), (D4, 1), (C4, 2), (G4, 1), (G4, 1), (F4, 1), (F4, 1), (E4, 1), (E4, 1), (D4, 2),
              (G4, 1), (G4, 1), (F4, 1), (F4, 1), (E4, 1), (E4, 1), (D4, 2),
              (C4, 1), (C4, 1), (G4, 1), (G4, 1), (A4, 1), (A4, 1), (G4, 2), (F4, 1), (F4, 1), (E4, 1), (E4, 1),
              (D4, 1), (D4, 1), (C4, 2)])
Fs4, D5, E5 = 66, 74, 76
ODE = _n([(Fs4, 1), (Fs4, 1), (G4, 1), (A4, 1), (A4, 1), (G4, 1), (Fs4, 1), (E4, 1), (D4, 1), (D4, 1), (E4, 1),
          (Fs4, 1), (Fs4, 1.5), (E4, 0.5), (E4, 2),
          (Fs4, 1), (Fs4, 1), (G4, 1), (A4, 1), (A4, 1), (G4, 1), (Fs4, 1), (E4, 1), (D4, 1), (D4, 1), (E4, 1),
          (Fs4, 1), (E4, 1.5), (D4, 0.5), (D4, 2)])


def harmonize_tests(quick=False):
    """(name, melody, num, origin, tonic, mode, reference voices [(name, notes)] or None)."""
    tests = [("Twinkle Twinkle (C major)", TWINKLE, 4, 0.0, 0, "major", None),
             ("Ode to Joy (D major)", ODE, 4, 0.0, 2, "major", None)]
    # A local arrangement of God Rest Ye, not published with the code (its source is unknown): used when present.
    godrest = ROOT / "tools" / "musicality_audit" / "refs" / "godrest.acap"
    if godrest.exists():
        gr = json.loads(godrest.read_text())["score"]
        sel = lambda k, lo=0, hi=64, sh=0: [(n["start_beat"], n["end_beat"], n["pitch"] + sh)  # noqa: E731
                                            for n in gr["parts"][k]["notes"] if lo <= n["start_beat"] < hi]
        # the file's tenor is written an octave up (treble clef): sung an octave lower
        tests.append(("God Rest Ye (bars 1-16)", sel(0), 4, 0.0, 1, "minor",
                      [("Soprano", sel(0)), ("Alto", sel(1)), ("Tenor", sel(2, sh=-12)), ("Bass", sel(3))]))
    import learn_chord_tables as L
    chorales = json.loads((CACHE / "bach_chorales.json").read_text(encoding="utf-8"))
    _tr, held = L.split(chorales)
    held = sorted(held, key=lambda c: c["name"])
    held = [c for c in held if 24 <= max(e for _s, e, _p in c["parts"][0]) <= 48][: 3 if quick else 10]
    for c in held:
        num = c["num"]
        origin = (num - c["padding"]) % num
        parts = [[tuple(n) for n in p] for p in c["parts"]]
        tests.append((f"Bach chorale {c['name']}", parts[0], num, origin, c["tonic"], c["mode"],
                      list(zip(("Soprano", "Alto", "Tenor", "Bass"), parts))))
    return tests


# =========================================================================== a naive control harmoniser
def baseline_harmony(melody, num, origin, tonic, mode):
    """What a first-year theory student would write: primary chords (I IV V vi ii), one per half bar in 4/4
    (per bar in 3/4), the best fit to the melody, block chords voiced S-A-T-B with the smallest motion and
    no parallel 5ths/8ves. A control: if the engine loses to this, the engine has a problem."""
    sc = M.MINOR_NAT if mode.startswith("min") else M.MAJOR
    degs = [0, 3, 4, 5, 1] if not mode.startswith("min") else [0, 3, 4, 5, 2]
    def triad(d):
        root = (tonic + sc[d]) % 12
        pcs = [(tonic + sc[(d + k) % 7]) % 12 for k in (0, 2, 4)]
        if mode.startswith("min") and d == 4:                  # harmonic minor V
            pcs[1] = (pcs[1] + 1) % 12
        return root, pcs
    span = 2.0 if num == 4 else float(num)
    start = math.floor((melody[0][0] - origin) / span) * span + origin
    end = melody[-1][1]
    slots = []
    t = start
    while t < end - 1e-6:
        slots.append((t, min(end, t + span)))
        t += span
    # chord per slot: fit + simple grammar, Viterbi
    def fit(slot, d):
        _r, pcs = triad(d)
        s0, s1 = slot
        f = 0.0
        for s, e, p in melody:
            ov = min(e, s1) - max(s, s0)
            if ov > 0:
                w = ov * (1.5 if abs(s - s0) < 1e-6 else 1.0)
                f += w if p % 12 in pcs else -1.2 * w
        return f
    good = {(0, 3), (0, 4), (0, 5), (3, 4), (3, 0), (4, 0), (5, 3), (5, 1), (1, 4), (3, 1), (4, 5), (0, 1), (5, 4), (2, 3), (2, 5)}
    n = len(slots)
    best = [{d: (fit(slots[0], d) + (1.0 if d == 0 else 0), [d]) for d in degs}]
    for k in range(1, n):
        row = {}
        for d in degs:
            f = fit(slots[k], d)
            if k == n - 1:
                f += 3.0 if d == 0 else 0
            if k == n - 2:
                f += 1.5 if d == 4 else 0
            cands = []
            for pd, (sc_, path) in best[-1].items():
                tr = 0.0 if pd == d else (0.6 if (pd, d) in good else -0.6)
                cands.append((sc_ + f + tr, path + [d]))
            row[d] = max(cands)
        best.append(row)
    chords = max(best[-1].values())[1]
    # voicing: S is the melody; ATB per slot, smooth, no parallels
    import itertools
    rngs = {"A": (55, 72), "T": (48, 67), "B": (40, 60)}
    prev = None
    voices = {"Alto": [], "Tenor": [], "Bass": []}
    for (s0, s1), d in zip(slots, chords):
        root, pcs = triad(d)
        sop = M.sounding(melody, s0) or next((p for s, e, p in melody if s >= s0), 72)
        opts = []
        for a, t_, b in itertools.product(range(*rngs["A"]), range(*rngs["T"]), range(*rngs["B"])):
            if b % 12 != root or a % 12 not in pcs or t_ % 12 not in pcs or not (b < t_ < a < sop + 1):
                continue
            if a - t_ > 12 or sop - a > 12:
                continue
            have = {sop % 12, a % 12, t_ % 12, b % 12}
            if not set(pcs) <= have and len(have) < 3:
                continue
            cost = 0.0 if set(pcs) <= have else 2.0
            if prev:
                pa, pt, pb, ps = prev
                cost += abs(a - pa) + abs(t_ - pt) + 0.5 * abs(b - pb)
                for x0, x1, y0, y1 in ((ps, sop, pa, a), (ps, sop, pt, t_), (ps, sop, pb, b), (pa, a, pt, t_),
                                       (pa, a, pb, b), (pt, t_, pb, b)):
                    if x0 != x1 and y0 != y1 and abs(x0 - y0) % 12 in (0, 7) and abs(x1 - y1) % 12 == abs(x0 - y0) % 12:
                        cost += 50
            else:
                cost += abs(a - 64) * 0.2 + abs(t_ - 57) * 0.2
            opts.append((cost, a, t_, b))
        _c, a, t_, b = min(opts)
        prev = (a, t_, b, sop)
        for nm, p in (("Alto", a), ("Tenor", t_), ("Bass", b)):
            v = voices[nm]
            if v and v[-1][2] == p and abs(v[-1][1] - s0) < 1e-6:
                v[-1] = (v[-1][0], s1, p)
            else:
                v.append((s0, s1, p))
    return [("Melody", list(melody))] + [(k, v) for k, v in voices.items()]


# =========================================================================== running the app's code
def engine_voices(melody, num, origin, tonic, mode, style, version=0):
    """What a co-writer 'Harmonize' card in ``style`` writes (coassist._arranged, as the panel does)."""
    project = project_for(melody, num, origin, tonic, mode)
    end = max(e for _s, e, _p in melody)
    req = CA.Request("harmonize", "mel", 0.0 if origin == 0 else min(0.0, melody[0][0]), float(end), list(melody))
    req.start = min(req.start, melody[0][0])
    res, lanes, _m = CA._arranged(project, req, style, CA.Wish(), version)
    lanes = CA._clip_lanes(lanes, req.start, req.end)
    voices = []
    for v in res.arrangement.voices:
        if v.plan.melody:
            voices.append(("Melody", list(melody)))
        else:
            lane = next((l for l in lanes if l.name == v.plan.name), None)
            if lane is not None:
                voices.append((lane.name, [(s, e, p) for s, e, p, *_x in lane.notes]))
    chords = [(round(s, 2), name) for s, _e, name in res.chord_names()]
    return voices, chords


def recommended(melody, num, origin, tonic, mode):
    """The three cards the co-writer shows for Harmonize with no words typed: label, its score, style."""
    project = project_for(melody, num, origin, tonic, mode)
    end = max(e for _s, e, _p in melody)
    req = CA.Request("harmonize", "mel", min(0.0, melody[0][0]), float(end), list(melody))
    return [(s.label, s.style, s.score) for s in CA.suggest(project, req)]


def wizard_voices(melody, num, origin, tonic, mode, style):
    """The Arrange wizard's default for a style (its own voice count, pads + bass groove where the style
    has them)."""
    tm = tempo_map(num, origin)
    song = A.Song([Note(s, e, p) for s, e, p in melody], tm, tonic, mode, [], "audit")
    spec = A.Spec.for_style(style)
    spec.perc = False
    spec.melody_from_top = A.default_melody_voice(spec, statistics.median(p for *_x, p in melody))
    res = EN.arrange(song, spec)
    out = []
    for v in res.arrangement.voices:
        out.append(("Melody" if v.plan.melody else v.plan.name, [(s, e, p) for s, e, p, *_x in v.notes]))
    return out, [(round(s, 2), n) for s, _e, n in res.chord_names()]


def restyled_voices(melody, num, origin, tonic, mode, style):
    """The wizard with "Rewrite my melody in this feel": the whole song in the style's meter, swing and
    pushes (theory/feel.py). Returns voices, chords, the new beats per bar and the tempo."""
    tm = tempo_map(num, origin)
    song = A.Song([Note(s, e, p) for s, e, p in melody], tm, tonic, mode, [], "audit")
    spec = A.Spec.for_style(style)
    spec.perc, spec.restyle = False, True
    spec.melody_from_top = A.default_melody_voice(spec, statistics.median(p for *_x, p in melody))
    res = EN.arrange(song, spec)
    sig = res.song.tempo_map.signatures[0]
    out = [("Melody" if v.plan.melody else v.plan.name, [(s, e, p) for s, e, p, *_x in v.notes])
           for v in res.arrangement.voices]
    return (out, [(round(s, 2), n) for s, _e, n in res.chord_names()], sig.numerator * 4 / sig.denominator,
            res.song.tempo_map.bar_origin_beat, res.song.tempo_map.bpm_at(0), res.feel)


def order_voices(voices):
    """Top to bottom by mean pitch, the bass last (metrics expect it)."""
    return sorted(voices, key=lambda nv: -statistics.mean(p for *_x, p in nv[1]) if nv[1] else 0)


# =========================================================================== melody suite
def melody_tests(quick=False):
    out = []
    folk = json.loads((CACHE / "folk_tunes.json").read_text(encoding="utf-8"))
    for t in folk[: 12 if quick else 40]:
        num = 4 if t["num"] == 2 else t["num"]
        out.append(("folk " + t["name"], [tuple(n) for n in t["melody"]], num, (num - t["padding"] % num) % num,
                    t["tonic"], t["mode"]))
    import learn_chord_tables as L
    chorales = json.loads((CACHE / "bach_chorales.json").read_text(encoding="utf-8"))
    _tr, held = L.split(chorales)
    for c in sorted(held, key=lambda c: c["name"])[: 8 if quick else 25]:
        out.append(("bach " + c["name"], [tuple(n) for n in c["parts"][0]], c["num"], (c["num"] - c["padding"]) % c["num"],
                    c["tonic"], c["mode"]))
    return out


def train_melody_model(exclude: list[list]):
    """The audit's judge: trained on the half of the training chorales and the Essen collections that the
    app's own melody model (tools/learn_melody_table.py) never saw, test tunes removed -- so the co-writer is
    not graded by the model it ranks its ideas with."""
    import learn_melody_table as LM
    model = M.MelodyModel()
    sig = lambda mel: tuple(b[2] - a[2] for a, b in zip(mel[:13], mel[1:13]))
    ex = {sig(m) for m in exclude}
    tunes = [(mel, tonic) for mel, tonic, _mode in LM.tunes_for("audit") if sig(mel) not in ex]
    model.train(tunes)
    return model, len(tunes)


def random_line(rhythm, start_pitch, tonic, mode, lo, hi, rng):
    """The floor: a random walk on the key's scale over the same rhythm (steps and leaps equally likely)."""
    sc = sorted(M.scale_of(tonic, mode) - ({(tonic + 9) % 12, (tonic + 11) % 12} if mode.startswith("min") else set()))
    ladder = [p for p in range(lo, hi + 1) if p % 12 in sc]
    p = min(ladder, key=lambda x: abs(x - start_pitch))
    out = []
    for a, b in rhythm:
        i = ladder.index(p) + rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        p = ladder[max(0, min(len(ladder) - 1, i))]
        out.append((a, b, p))
    return out


def run_melody(model, quick=False):
    rows = []
    rng = random.Random(7)
    for name, mel, num, origin, tonic, mode in melody_tests(quick):
        project = project_for(mel, num, origin, tonic, mode)
        tm = project.score.tempo_map
        b1 = tm.bar_to_beat(1)
        a, b = tm.bar_to_beat(3), tm.bar_to_beat(5)
        motif = [n for n in mel if b1 - 1e-6 <= n[0] < a - 1e-6]
        real = [(max(s, a), min(e, b), p) for s, e, p in mel if s < b - 1e-6 and e > a + 1e-6]
        before = [n for n in mel if n[1] <= a + 1e-6]
        if len(motif) < 3 or len(real) < 3:
            continue
        project.score.parts[0].notes = [Note(s, e, p) for s, e, p in before]
        for intent in ("continue",):
            req = CA.Request(intent, "mel", float(a), float(b), motif)
            ideas = CA.suggest(project, req)
            if not ideas:
                continue
            lo = min(p for *_x, p in mel) - 2
            hi = max(p for *_x, p in mel) + 2
            rand = random_line([(s, e) for s, e, _p in real], before[-1][2], tonic, mode, lo, hi, rng)
            row = {"name": name, "intent": intent, "num": num, "origin": origin, "tonic": tonic, "mode": mode,
                   "motif": motif, "before": before, "real": real, "random": rand,
                   "ideas": [{"label": i.label, "score": i.score,
                              "notes": [(s, e, p) for s, e, p, _v in i.all_notes()]} for i in ideas]}
            for key, notes in (("real", real), ("random", rand), ("top", row["ideas"][0]["notes"])):
                row[key + "_ic"] = round(model.ic(notes, tonic, before[-12:]), 3)
                row[key + "_m"] = M.melody_metrics(notes, tonic, mode, num, origin, before, motif)
            row["ideas_ic"] = [round(model.ic(i["notes"], tonic, before[-12:]), 3) for i in row["ideas"]]
            # every candidate the co-writer weighed (not only the 3 it showed): is its first card near the top?
            from acapella.compose.theory import phrases as PH
            ctx = CA._phrase_context(project, req, CA.read_text(""))
            pool = [round(model.ic(l.notes, tonic, before[-12:]), 3) for l in PH.candidates(intent, ctx, 0)]
            row["pool_ic"] = pool
            rows.append(row)
    return rows


# =========================================================================== audio
SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"


def write_midi(path: Path, voices, bpm=80.0, melody_name="Melody", prefix=None, piano=False):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    spb = 60.0 / bpm
    t0 = min(min(s for s, *_x in v) for _n, v in voices if v)
    t0 = min(t0, *(min(s for s, *_x in v) for _n, v in (prefix or []) if v)) if prefix else t0
    pans = np.linspace(30, 98, max(1, len(voices)))
    for k, (name, notes) in enumerate(voices):
        mel = name == melody_name
        # piano: one sound for every voice, the melody too, at one level -- to hear how the voices blend
        inst = pretty_midi.Instrument(program=0 if piano else (52 if not mel else 53), name=name)
        vel = 80 if piano else (100 if mel else 70)
        for s, e, p in notes:
            inst.notes.append(pretty_midi.Note(vel, int(p), (s - t0) * spb, max((s - t0) * spb + 0.05, (e - t0) * spb - 0.02)))
        inst.control_changes.append(pretty_midi.ControlChange(10, 64 if mel else int(pans[k]), 0.0))
        pm.instruments.append(inst)
    pm.write(str(path))


def render(mid: Path) -> Path | None:
    if not shutil.which("fluidsynth") or not Path(SF2).exists():
        return None
    wav = mid.with_suffix(".wav")
    subprocess.run(["fluidsynth", "-ni", "-g", "0.6", "-r", "44100", "-F", str(wav), SF2, str(mid)],
                   check=True, capture_output=True)
    mp3 = mid.with_suffix(".mp3")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-af", "loudnorm=I=-18",
                        "-b:a", "160k", str(mp3)], check=True)
        wav.unlink()
        return mp3
    return wav


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_").lower()[:48]


# =========================================================================== main
def main(argv):
    quick = "--quick" in argv
    audio = "--no-audio" not in argv
    OUT.mkdir(exist_ok=True)
    (OUT / "audio").mkdir(exist_ok=True)
    t0 = time.time()
    results = {"harmony": [], "wizard": [], "recommend": [], "melody": []}

    # ---------------- harmony
    for name, mel, num, origin, tonic, mode, ref in harmonize_tests(quick):
        entry = {"name": name, "num": num, "tonic": tonic, "mode": mode, "rows": []}
        def add(kind, voices, chords=None, meter=None, **extra):
            voices = order_voices([(n, v) for n, v in voices if v])
            mname = "Melody" if any(n == "Melody" for n, _ in voices) else "Soprano"
            n_, o_ = meter or (num, origin)
            m = M.harmony_metrics(voices, mname, tonic, mode, n_, o_)
            entry["rows"].append({"kind": kind, "metrics": m, "chords": chords, "voices": voices, **extra})
        if ref:
            add("reference", [("Melody" if n == "Soprano" else n, v) for n, v in ref])
        add("baseline", baseline_harmony(mel, num, origin, tonic, mode))
        for st in STYLES:
            try:
                v, ch = engine_voices(mel, num, origin, tonic, mode, st)
                add("cowriter:" + st, v, ch)
            except Exception as exc:                                   # noqa: BLE001
                entry["rows"].append({"kind": "cowriter:" + st, "error": repr(exc)})
            try:
                v, ch = wizard_voices(mel, num, origin, tonic, mode, st)
                add("wizard:" + st, v, ch)
            except Exception as exc:                                   # noqa: BLE001
                entry["rows"].append({"kind": "wizard:" + st, "error": repr(exc)})
            try:
                v, ch, bpb, org, bpm, feel = restyled_voices(mel, num, origin, tonic, mode, st)
                add("restyled:" + st, v, ch, meter=(int(round(bpb)), org), bpm=bpm, feel=feel)
            except Exception as exc:                                   # noqa: BLE001
                entry["rows"].append({"kind": "restyled:" + st, "error": repr(exc)})
        try:
            results["recommend"].append({"name": name, "cards": recommended(mel, num, origin, tonic, mode)})
        except Exception as exc:                                       # noqa: BLE001
            results["recommend"].append({"name": name, "error": repr(exc)})
        results["harmony"].append(entry)
        print("harmony", name, f"{time.time() - t0:.0f}s", flush=True)

    # ---------------- a real contemporary a cappella texture (the sheet-music Mary Did You Know, bars 10-25):
    # no melody-in-the-top-voice harmonisation to compare with, but its texture numbers are a reference
    try:
        d = json.loads((HERE / "refs" / "mdyk_sheet.acap").read_text())["score"]
        vs = [(p["name"], [(n["start_beat"], n["end_beat"], n["pitch"]) for n in p["notes"] if 38 <= n["start_beat"] < 102])
              for p in d["parts"]]
        vs = order_voices([(("Melody" if n == "Soprano" else n), v) for n, v in vs if v])
        m = M.harmony_metrics(vs, "Melody", 11, "minor", 4, 4.0)
        results["harmony"].append({"name": "MDYK sheet arrangement (texture only)", "num": 4, "tonic": 11,
                                   "mode": "minor", "rows": [{"kind": "reference-acappella", "metrics": m,
                                                              "chords": None, "voices": vs}]})
    except Exception as exc:                                           # noqa: BLE001
        print("mdyk", exc)

    # ---------------- melody
    tests = melody_tests(quick)
    model, n_train = train_melody_model([m for _n, m, *_x in tests])
    results["melody_model_tunes"] = n_train
    results["melody"] = run_melody(model, quick)
    print("melody", len(results["melody"]), f"{time.time() - t0:.0f}s", flush=True)

    # ---------------- audio
    if audio:
        make_audio(results)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=str))
    import report
    (OUT / "report.md").write_text(report.build(results), encoding="utf-8")
    print("done", f"{time.time() - t0:.0f}s", OUT)


AUDIO_STYLES = ("choral", "pop", "barbershop", "jazz", "contemporary", "gospel", "doowop", "carol", "folk")


def make_audio(results):
    ad = OUT / "audio"
    picks = [e for e in results["harmony"] if e["name"].startswith(("Twinkle", "God Rest", "Ode"))]
    picks += [e for e in results["harmony"] if e["name"].startswith("Bach")][:2]
    for e in picks:
        for row in e["rows"]:
            k = row["kind"]
            if "error" in row:
                continue
            if not (k in ("reference", "baseline") or k.split(":")[1] in AUDIO_STYLES):
                continue
            if k.startswith("wizard:") and k.split(":")[1] not in ("pop", "barbershop", "contemporary"):
                continue
            if k.startswith("restyled:"):
                if not e["name"].startswith(("Twinkle", "Ode")):
                    continue
                for piano in (True, False):
                    mid = ad / f"harm_{slug(e['name'])}__{slug(k)}{'_piano' if piano else ''}.mid"
                    write_midi(mid, [(n, [tuple(x) for x in v]) for n, v in row["voices"]], bpm=row.get("bpm", 90),
                               piano=piano)
                    render(mid)
                continue
            mid = ad / f"harm_{slug(e['name'])}__{slug(k)}.mid"
            mname = "Melody"
            write_midi(mid, [(n, [tuple(x) for x in v]) for n, v in row["voices"]], melody_name=mname)
            render(mid)
    # melody: motif + (real | top idea | random), 6 tunes
    for row in results["melody"][:4] + [r for r in results["melody"] if r["name"].startswith("bach")][:2]:
        for key, notes in (("real", row["real"]), ("cowriter", row["ideas"][0]["notes"]), ("random", row["random"])):
            mid = ad / f"mel_{slug(row['name'])}__{key}.mid"
            line = [tuple(n) for n in row["before"]] + [tuple(n) for n in notes]
            write_midi(mid, [("Melody", line)], bpm=96)
            render(mid)


if __name__ == "__main__":
    main(sys.argv[1:])
