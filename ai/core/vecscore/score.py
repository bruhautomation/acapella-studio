"""Join the systems of every page into parts, with exact pitches, ties and lyrics, in time.

Output matches core/omr.py's: [{"name", "notes": [(start_q, dur_q, midi, lyric)]}] plus the tempo, key,
time signature and where bar 1 starts (a pickup is bar 0, placed at the end of its bar).
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import reader as R
from .extract import extract
from .glyphs import GlyphBook


@dataclass
class ScoreRead:
    parts: list[dict]
    tempo_bpm: float
    time_sig: tuple[int, int]
    key_fifths: int
    bar_one: float
    pages: int
    systems: int
    measures: int
    issues: list = field(default_factory=list)
    vector: bool = True        # False: no music fonts / staves found -> not a born-digital score
    #: pages whose music was drawn as outlines (no fonts) and read from the outline shapes; their text --
    #: lyrics, part names -- is outlines too and is not read
    outlined_pages: int = 0
    # bars as printed: where each starts (quarters, in the same time as the notes) and how long it is
    bar_starts: list = field(default_factory=list)
    bar_lengths: list = field(default_factory=list)
    repeat_start: set = field(default_factory=set)   # bars (0-based, as printed) a repeat starts at
    repeat_end: set = field(default_factory=set)     # bars a repeat ends after
    endings: dict = field(default_factory=dict)      # bar -> (1,) / (2,) ...: 1st / 2nd-time bars
    sung_order: list = field(default_factory=list)   # after expand_repeats: [(printed bar, pass)]
    # navigation marks: "segno", "coda" (where the coda starts), "to_coda", "fine", "dc", "ds" (the bar the
    # D.C. / D.S. is written at; "al Coda" / "al Fine" need no flag of their own: the To Coda / Fine marks
    # say where to leave) -> set of bars
    jumps: dict = field(default_factory=dict)



def _norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _label_cost(label: str, name: str) -> float:
    a, b = _norm_label(label), _norm_label(name)
    if not a or not b:
        return 0.4
    if a == b:
        return 0.0
    if b.startswith(a) or a.startswith(b):
        return 0.1 + 0.02 * abs(len(b) - len(a))
    a1 = a.split()[0]
    return 0.2 if b.startswith(a1[:1]) and a1[:1] else 1.0


#: Staff names that mean an accompaniment, not a voice.
ACCOMPANIMENT = re.compile(r"piano|\bpno\b|keyboard|\bkbd\b|organ|accomp|reduction|rehearsal", re.IGNORECASE)


def _staff_labels(staves: list[R.Staff], words: list) -> None:
    for st in staves:
        cands = [w for w in words if w.x1 < st.x0 + 0.6 * st.sp and abs(w.cy - st.mid) < 3.0 * st.sp
                 and not re.fullmatch(r"\d+", w.text)]
        if cands:
            row = sorted(cands, key=lambda w: (abs(w.cy - st.mid), -w.x1))
            line = [w for w in cands if abs(w.cy - row[0].cy) < 0.6 * row[0].size]
            st.label = " ".join(w.text for w in sorted(line, key=lambda w: w.x0))


def _tempo(words: list, default: float | None = 100.0) -> float | None:
    """The metronome mark: "= 88", "= c. 88", "= ca 160". The words after the "=" on its line are read
    with it: the mark comes as separate words ("=", "c.", "88)"), and "c." stopped the old pattern."""
    for w in words:
        if "=" not in w.text:
            continue
        line = sorted((o for o in words if abs(o.cy - w.cy) < 0.5 * max(w.size, 1.0)
                       and w.x0 - 1.0 <= o.x0 < w.x1 + 6 * max(w.size, 1.0)), key=lambda o: o.x0)
        text = " ".join(o.text for o in line)
        m = re.search(r"=\s*(?:(?:c|ca|circa)\.?\s*|~\s*)?(\d{2,3})", text, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return default


#: Bar length in quarters -> the time signature it is written as, for a score that prints none.
METER_FOR = {1.0: (1, 4), 1.5: (3, 8), 2.0: (2, 4), 2.5: (5, 8), 3.0: (3, 4), 3.5: (7, 8), 4.0: (4, 4),
             4.5: (9, 8), 5.0: (5, 4), 6.0: (6, 4), 7.0: (7, 4), 8.0: (4, 2)}


def _starting_meter(systems: list) -> tuple[int, int]:
    """The time signature in force at the start.

    The one printed at the start of the first line when there is one. When there is none (a lead sheet, a
    hymn, a Musicnotes arrangement marked only "Steady 4"), the bars themselves say it: the commonest bar
    length before any time signature appears, counting each bar's fullest voice and leaving out the first
    bar (often a pickup) and the last. It used to take the first time signature printed anywhere -- a 6/8
    section pages later would have timed the whole opening -- or 4/4."""
    first = systems[0] if systems else None
    if first is not None and first.time_sigs and first.measures:
        x, n, d = min(first.time_sigs)
        if x < first.measures[0][1]:
            return (n, d)
    lengths: list[float] = []
    for si, sysr in enumerate(systems):
        if sysr.time_sigs:
            break
        for m in range(len(sysr.measures)):
            fullest = 0.0
            for st in sysr.staves:
                per_voice: dict[int, list] = {}
                for e in sysr.events[id(st)]:
                    if e.measure == m:
                        per_voice.setdefault(e.voice, []).append(e)
                for evs in per_voice.values():
                    if len(evs) == 1 and evs[0].is_rest and evs[0].base >= 4.0:
                        continue        # a whole-bar rest is a whole rest in any meter: it says nothing
                    fullest = max(fullest, sum(e.duration for e in evs))
            if fullest > 0:
                lengths.append(round(fullest * 2) / 2)
    inner = lengths[1:-1] if len(lengths) > 3 else lengths
    if inner:
        from collections import Counter

        common = Counter(inner).most_common(1)[0][0]
        if common in METER_FOR:
            return METER_FOR[common]
    return next(((n, d) for s in systems for _, n, d in s.time_sigs), (4, 4))


def read_pdf(path: str, log=print) -> ScoreRead:
    import pymupdf

    doc = pymupdf.open(path)
    book = GlyphBook(doc)
    systems: list[R.SystemRead] = []
    all_words = []
    page_words: list[list] = []          # per page: a tempo mark is read from one page's words
    n_music_glyphs = 0
    outlined = 0
    for pi in range(len(doc)):
        page = extract(doc, pi, book)
        n_music_glyphs += sum(1 for g in page.glyphs if g.name)
        outlined += any(g.font == "(outline)" for g in page.glyphs)
        staves = R.find_staves(page)
        if not staves:
            continue
        sp = float(np.median([s.sp for s in staves]))
        if abs(sp - (page.glyphs[0].size / 4.0 if page.glyphs else sp)) > 0.5 * sp:
            page = extract(doc, pi, book, spacing_hint=sp)       # re-classify with the measured spacing
        all_words += page.words
        page_words.append(page.words)
        groups = R.group_systems(page, staves, len(systems))
        for g in groups:
            _staff_labels(g, page.words)
            systems.append(R.read_system(page, g, page.words, staves))
    if not systems or n_music_glyphs < 10:
        return ScoreRead([], 100.0, (4, 4), 0, 0.0, len(doc), 0, 0, ["no born-digital music found"], vector=False)

    # ---- the parts: the system with the most staves, named by its labels ------------------------------
    ref = max(systems, key=lambda s: (len(s.staves), -systems.index(s)))
    names = [st.label or f"Part {i + 1}" for i, st in enumerate(ref.staves)]
    full = list(names)
    for s in systems:      # prefer full names where any system prints them
        if len(s.staves) == len(ref.staves):
            for i, st in enumerate(s.staves):
                if st.label and len(_norm_label(st.label)) > len(_norm_label(full[i])):
                    full[i] = st.label
    ref_clef = [st.clef_events[0][1] for st in ref.staves]

    def align(sysr: R.SystemRead) -> list[int]:
        m, n = len(sysr.staves), len(full)
        if m == n:
            return list(range(n))
        INF = 1e9
        D = np.full((m + 1, n + 1), INF)
        D[0, :] = 0
        cost = np.zeros((m, n))
        for a, st in enumerate(sysr.staves):
            for b in range(n):
                cost[a, b] = _label_cost(st.label, full[b]) + (0 if abs(st.clef_events[0][1] - ref_clef[b]) < 4 else 2)
        for a in range(1, m + 1):
            for b in range(a, n + 1):
                D[a, b] = min(D[a, b - 1], D[a - 1, b - 1] + cost[a - 1, b - 1])
        out = [0] * m
        a, b = m, n
        while a > 0:
            if b > a and D[a, b] == D[a, b - 1]:
                b -= 1
            else:
                out[a - 1] = b - 1
                a, b = a - 1, b - 1
        return out

    # ---- time: measures, signatures, onsets ------------------------------------------------------------
    ts = _starting_meter(systems)
    first_ts = ts
    key_now: dict[int, int] = defaultdict(int)       # part index -> fifths
    first_key = None
    t_sys = 0.0
    voices_seen: dict[tuple[int, int], bool] = {}
    notes: dict[tuple[int, int], list] = defaultdict(list)   # (part, voice) -> [[start, dur, midi, lyric, verses]]
    pending_tie: dict[tuple[int, int, int], list] = {}      # (part, voice, midi) -> note
    issues: list[str] = []
    issue_part: list = []            # parallel to issues: the part each is about, or None
    pickup = 0.0
    total_measures = 0
    bar_starts: list[float] = []
    bar_lengths: list[float] = []
    rep_start: set[int] = set()
    rep_end: set[int] = set()
    endings: dict[int, tuple] = {}
    jumps: dict[str, set] = {}
    for si, sysr in enumerate(systems):
        mapping = align(sysr)
        lengths = R.time_system(sysr, ts, first_measure_of_piece=(si == 0))
        if sysr.time_sigs:
            ts = (sysr.time_sigs[-1][1], sysr.time_sigs[-1][2])      # in force at the end of the line
        if si == 0 and lengths and lengths[0] < R.measure_length(ts) - 1e-6:
            pickup = R.measure_length(ts) - lengths[0]
        starts = np.concatenate([[0.0], np.cumsum(lengths)])[:-1] + t_sys
        # A multi-measure rest is one printed bar standing for N: N bars in the count, the bar list and the
        # bar numbers. gidx: printed bar on this line -> bar index in the piece.
        gidx, at = [], total_measures
        for m, (b0, ln) in enumerate(zip(starts, lengths)):
            gidx.append(at)
            n = sysr.multirest.get(m, 1)
            bar_starts += [float(b0 + k * ln / n) for k in range(n)]
            bar_lengths += [float(ln / n)] * n
            at += n
        line_offset = total_measures
        rep_start |= {gidx[m] for m in sysr.repeat_start if m < len(lengths)}
        rep_end |= {gidx[m] for m in sysr.repeat_end if m < len(lengths)}
        endings.update({gidx[m]: nums for m, nums in sysr.endings.items() if m < len(lengths)})
        for kind, m in sysr.jumps:
            if m < len(lengths):
                jumps.setdefault(kind, set()).add(gidx[m])
        total_measures = at
        for st, part in zip(sysr.staves, mapping):
            keys = sorted(sysr.key_sigs.get(id(st), []))
            if keys and keys[0][0] < sysr.measures[0][0] + 12 * st.sp:
                key_now[part] = keys[0][1]
            elif keys == [] and si > 0:
                pass
            if first_key is None:
                first_key = key_now[part]
            bar_alters: dict[int, dict] = defaultdict(dict)
            for e in sorted(sysr.events[id(st)], key=lambda e: (e.measure, e.onset, e.x)):
                voices_seen[(part, e.voice)] = True
                if e.is_rest:
                    continue
                start = float(starts[e.measure] + e.onset)
                dur = float(lengths[e.measure] if e.full_measure_rest else e.duration)
                # clef and key in force at this point of the staff
                clef = st.clef_events[0][1]
                for cx, b in st.clef_events:
                    if cx <= e.x:
                        clef = b
                kf = key_now[part]
                for kx, f in keys:
                    if kx <= e.x:
                        kf = f
                for j, h in enumerate(sorted(e.heads, key=lambda h: -h.pos)):
                    midi = R.pitch_of(h, kf, bar_alters[e.measure], clef)
                    lyric = e.lyric if j == 0 else ""
                    verses = dict(e.verses) if j == 0 else {}
                    key = (part, e.voice, midi)
                    prev = pending_tie.pop(key, None)
                    if h.tied_from_prev and prev is not None and abs(prev[0] + prev[1] - start) < 0.05:
                        prev[1] += dur
                        if h.tied_to_next:
                            pending_tie[key] = prev
                        continue
                    n = [start, dur, midi, lyric, verses]
                    notes[(part, e.voice)].append(n)
                    if h.tied_to_next:
                        pending_tie[key] = n
            if keys:
                key_now[part] = keys[-1][1]
        t_sys += float(sum(lengths))
        for issue in sysr.issues:
            # which part it is about ([s=staff on this line]), so a left-out accompaniment's issues go too
            sm = re.search(r" \[s=(\d+)\]$", issue)
            part_of = None
            if sm:
                k = int(sm.group(1))
                part_of = mapping[k] if k < len(mapping) else None
                issue = issue[:sm.start()]
            # the bar number as printed: a pickup is bar 0, so the first full bar is 1
            m = re.search(r" \[m=(\d+)\]$", issue)
            if m:
                k = int(m.group(1))
                bar = (gidx[k] if k < len(gidx) else line_offset + k) + (0 if pickup else 1)
                issue = issue[:m.start()].replace("a bar's rhythm", f"bar {bar}'s rhythm")
            issues.append(issue)
            issue_part.append(part_of)

    # ---- verse numbers ------------------------------------------------------------------------------
    # Where a staff prints two or more lines of lyrics, they are verses 1, 2, ... from the top. A staff with
    # one line may still be printing verse 2 (MuseScore keeps a passage that has only verse 2 words at verse
    # 2's height; LilyPond moves it up): it takes the verse whose usual depth is nearest.
    by_line: dict[int, list] = defaultdict(list)
    for ns in notes.values():
        for n in ns:
            for depth, line, lines in n[4]:
                if lines > 1:
                    by_line[line].append(depth)
    usual = {line: float(np.median(ds)) for line, ds in by_line.items()}

    def verse_no(key: tuple) -> int:
        depth, line, lines = key
        if lines > 1 or not usual:
            return line
        return min(usual, key=lambda k: (abs(usual[k] - depth), k))

    for ns in notes.values():
        for n in ns:
            n[4] = {verse_no(k): t for k, t in n[4].items()}

    # ---- parts out ------------------------------------------------------------------------------------
    # "Soprano2" -> "Soprano 2"
    full = [re.sub(r"(?<=[A-Za-z])(?=\d+$)", " ", nm.strip()) for nm in full]
    # A piano reduction ("Piano (for rehearsal only)") is not a singer: its staff and the unlabelled lower
    # staff under it are left out, so an a cappella import gives just the voices.
    accomp = set()
    for i, nm in enumerate(full):
        if ACCOMPANIMENT.search(nm):
            accomp.add(i)
            if i + 1 < len(full) and re.fullmatch(r"Part \d+", full[i + 1]):
                accomp.add(i + 1)
    if accomp and len(accomp) < len(full):
        keep = [k for k, pp in enumerate(issue_part[:len(issues)]) if pp not in accomp]
        issues[:] = [issues[k] for k in keep] + issues[len(issue_part):]
        issue_part[:] = [issue_part[k] for k in keep]
        issues.append(f"left out the accompaniment ({', '.join(full[i] for i in sorted(accomp))}): only the "
                      "voices are imported")
    # the same printed name on two staves (two "Alto" lines) -> "Alto 1", "Alto 2"
    seen_names: dict[str, int] = defaultdict(int)
    for nm in full:
        seen_names[_norm_label(nm)] += 1
    counters: dict[str, int] = defaultdict(int)
    for i, nm in enumerate(full):
        if seen_names[_norm_label(nm)] > 1:
            counters[_norm_label(nm)] += 1
            full[i] = f"{nm} {counters[_norm_label(nm)]}"
    _share_lyrics(notes, voices_seen, accomp)
    # Later verses printed as a poem under the music ("2. Silent night! Holy night! / Shepherds quake..."):
    # they belong to no note, so say so rather than drop them silently.
    block: set[int] = set()
    for pi, ws in enumerate(page_words):
        staves_here = [st for sysr in systems if sysr.page == pi for st in sysr.staves]
        if not staves_here:
            continue
        low = max(st.bottom for st in staves_here) + 6 * staves_here[-1].sp
        block |= {int(w.text.strip()[:-1]) for w in ws if w.cy > low and re.fullmatch(r"\d{1,2}\.", w.text.strip())}
    if block and min(block) >= 2:
        nums = sorted(block)
        issues.append(f"verses {nums[0]}-{nums[-1]} are printed as text under the music, not under the notes: "
                      "only verse 1 is sung" if len(nums) > 1 else
                      f"verse {nums[0]} is printed as text under the music, not under the notes: only verse 1 "
                      "is sung")
    parts = []
    for p, name in enumerate(full):
        if p in accomp and len(accomp) < len(full):
            continue
        vs = sorted(v for (pp, v) in voices_seen if pp == p)
        # A second voice is its own part only when it really sings: a stray note or two (a stem-down
        # "foot stomp" X in a beatbox line, a divisi note or two) stays in the part instead of becoming a
        # near-empty one.
        n2 = len(notes.get((p, 2), []))
        if len(vs) > 1 and 0 < n2 and (n2 <= 3 or n2 < 0.08 * len(notes.get((p, 1), []))):
            notes[(p, 1)] = sorted(notes.get((p, 1), []) + notes.pop((p, 2)), key=lambda x: (x[0], x[2]))
            vs = [v for v in vs if v != 2]
        two = len(vs) > 1 and len(notes.get((p, 2), [])) > 0
        for v in vs:
            ns = sorted(notes.get((p, v), []), key=lambda x: (x[0], x[2]))
            if not ns:
                continue
            label = name if not two else f"{name} ({'upper' if v == 1 else 'lower'})"
            # notes stay (start, dur, midi, lyric) as everywhere else; every verse's syllable, parallel to
            # them, in "verses" ({} for a note with none)
            parts.append({"name": label.strip(),
                          "notes": [(s + pickup, d, m, ly) for s, d, m, ly, _v in ns],
                          "verses": [vv for *_x, vv in ns]})
    _name_by_range(parts)
    tempo = next((t for t in (_tempo(ws, None) for ws in page_words) if t), 100.0)
    return ScoreRead(parts, tempo, first_ts, first_key or 0, R.measure_length(first_ts) if pickup else 0.0,
                     len(doc), len(systems), total_measures, issues,
                     bar_starts=[b + pickup for b in bar_starts], bar_lengths=bar_lengths,
                     repeat_start=rep_start, repeat_end=rep_end, endings=_number_endings(endings),
                     outlined_pages=outlined, jumps=jumps)


def _share_lyrics(notes: dict, voices_seen: dict, skip: set) -> None:
    """Words printed once for voices that sing them together.

    Two voices on one staff (soprano and alto on a hymn's treble) print one line of words, which the reader
    puts on the upper voice: the lower voice sings the same syllable on its note at the same moment. A staff
    with no words of its own (the bass under a hymn) takes them from the staff that has them when it moves
    with it -- a note starting with at least 80% of the syllables. Notes [start, dur, midi, lyric, verses]."""
    def has_words(n) -> bool:
        return bool(n[3]) or bool(n[4])

    for (p, v), ns in notes.items():
        if v == 1 or p in skip or any(has_words(n) for n in ns):
            continue
        upper = {round(n[0], 3): n for n in notes.get((p, 1), []) if has_words(n)}
        for n in ns:
            src = upper.get(round(n[0], 3))
            if src is not None:
                n[3], n[4] = src[3], dict(src[4])
    worded = {p for (p, v), ns in notes.items() if p not in skip and any(has_words(n) for n in ns)}
    if not worded:
        return
    source = max(worded, key=lambda p: sum(has_words(n) for n in notes.get((p, 1), [])))
    syl = [n for n in notes.get((source, 1), []) if has_words(n)]
    for p in sorted({pp for pp, _ in voices_seen} - worded - skip):
        for v in sorted(v for pp, v in voices_seen if pp == p):
            ns = notes.get((p, v), [])
            starts = {}
            for n in ns:
                starts.setdefault(round(n[0], 3), n)
            if not syl or sum(round(s[0], 3) in starts for s in syl) < 0.8 * len(syl):
                continue
            for s in syl:
                n = starts.get(round(s[0], 3))
                if n is not None:
                    n[3], n[4] = s[3], dict(s[4])


#: Typical middle pitch (MIDI) of each choir voice, top down.
VOICE_MIDDLE = [("Soprano", 69), ("Alto", 63), ("Tenor", 57), ("Bass", 50)]


def _name_by_range(parts: list[dict]) -> None:
    """Staves printed without names ("Part 1 (upper)", "Part 1 (lower)", "Part 2"): two to four voices are
    named Soprano / Alto / Tenor / Bass by where they sing, keeping their order top down."""
    if not 2 <= len(parts) <= 4 or not all(re.fullmatch(r"Part \d+( \((upper|lower)\))?", p["name"])
                                          for p in parts):
        return
    mids = [float(np.median([n[2] for n in p["notes"]])) if p["notes"] else 60.0 for p in parts]
    if any(a < b for a, b in zip(mids, mids[1:])):
        return                                   # not top down: leave the names alone
    from itertools import combinations

    best = min(combinations(range(len(VOICE_MIDDLE)), len(parts)),
               key=lambda c: sum(abs(mids[i] - VOICE_MIDDLE[k][1]) for i, k in enumerate(c)))
    for p, k in zip(parts, best):
        p["name"] = VOICE_MIDDLE[k][0]


def _number_endings(endings: dict) -> dict:
    """Give an ending whose number could not be read (0) the number after the ending just before it:
    the bracket that follows a 1st ending is the 2nd."""
    out: dict[int, tuple] = {}
    for bar in sorted(endings):
        nums = endings[bar]
        if 0 in nums:
            before = out.get(bar - 1)
            if before is not None and endings.get(bar - 1) == nums:
                nums = before                         # the same unreadable bracket, carried on
            elif before is not None:
                nums = (max(before) + 1,)             # right after another ending
            else:
                nums = (1,)
        out[bar] = nums
    return out


def _last_ending(i: int, endings: dict) -> bool:
    """Whether bar i belongs to the last ending of its group of 1st / 2nd ... endings."""
    a = b = i
    while a - 1 in endings:
        a -= 1
    while b + 1 in endings:
        b += 1
    top = max(max(endings[k]) for k in range(a, b + 1))
    return top in endings[i]


def sung_order(n: int, starts: set, ends: set, endings: dict,
               jumps: dict | None = None) -> list[tuple[int, int]]:
    """The bars in the order they are sung, each with its pass (1 = first time through): [(bar, pass)].

    A repeat goes back to its start-repeat sign, or to the bar after the previous end-repeat, or to the top.
    A section with endings is sung as many times as its highest ending number (at least twice); a 1st / 2nd
    ending bar is sung only on its passes. Once past the endings, the next section starts on pass 1.

    Jumps (``jumps``: see ScoreRead.jumps): after the bar marked D.C. (back to the top) or D.S. (back to the
    segno) has been sung its last time, the song goes back once. On the way through again repeats are not
    taken and only the last ending of each group is sung (the usual reading); the bar marked "To Coda" leads
    on to the coda, and the bar marked "Fine" ends the song. A bar's pass then counts how many times it has
    been sung, so a third printed verse is sung the third time."""
    jumps = jumps or {}
    back_at = sorted(jumps.get("dc", set()) | jumps.get("ds", set()))
    segno = min(jumps["segno"]) if jumps.get("segno") else 0
    out: list[tuple[int, int]] = []
    sung: dict[int, int] = defaultdict(int)
    i, section, p = 0, 0, 1
    in_endings = False
    jumped = False
    guard = 0
    while i < n and guard < 20 * max(1, n):
        guard += 1
        nums = endings.get(i)
        if jumped:
            if nums and not _last_ending(i, endings):
                i += 1
                continue
            sung[i] += 1
            out.append((i, sung[i]))
            if i in jumps.get("fine", set()):
                break
            if i in jumps.get("to_coda", set()):
                later = [c for c in jumps.get("coda", set()) if c > i]
                if later:
                    i = min(later)
                    continue
                break                              # "To Coda" with no coda found: the song ends here
            i += 1
            continue
        if nums and p not in nums:
            in_endings = True
            i += 1
            continue
        if not nums and in_endings:          # out of the endings: a new section, first time through
            in_endings, p, section = False, 1, i
        if i in starts and p == 1:
            section = i
        if nums:
            in_endings = True
        sung[i] += 1
        out.append((i, p))
        if i in ends:
            # how many times this section is sung: its highest ending number, at least twice
            total, k = 2, section
            while k < n:
                if k in endings:
                    total = max(total, *endings[k])
                elif k > i and (k - 1) not in endings:
                    break
                k += 1
            if p < total:
                p += 1
                i, in_endings = section, False
                continue
            p, section, in_endings = 1, i + 1, False   # the last time through: carry on after it
        if back_at and i == back_at[0]:
            jumped = True
            i = segno if i in jumps.get("ds", set()) else 0
            continue
        i += 1
    return out


def expand_repeats(read: ScoreRead) -> ScoreRead:
    """The score as it is sung: repeats written out, each pass with its own verse.

    A bar sung more than once takes verse p's words on pass p; where that bar of a part prints only one line
    of words, every pass sings it. A bar sung once takes whatever words are printed under it."""
    import bisect
    import copy

    n = len(read.bar_starts)
    jumps = {k: set(v) for k, v in (read.jumps or {}).items()}
    signs = sorted(jumps.pop("sign?", set()))     # over-the-staff signs nothing matched well (see reader._jumps)
    back = sorted(jumps.get("dc", set()) | jumps.get("ds", set()))
    if jumps.get("ds") and not jumps.get("segno"):
        before = [b for b in signs if b <= min(jumps["ds"])]
        if before:
            jumps["segno"] = {before[-1]}           # the nearest unread sign before the D.S. is its segno
    if back and jumps.get("to_coda") and not jumps.get("coda"):
        after = [b for b in signs if b > back[0]]
        if after:
            jumps["coda"] = {after[0]}              # the first unread sign after the jump starts the coda
    if jumps.get("ds") and not jumps.get("segno"):
        jumps.pop("ds")                   # a D.S. whose segno was not found: no way to know where to go back to
        read.issues.append("D.S. found but no segno sign: the D.S. was not followed")
    goes_back = jumps.get("dc") or jumps.get("ds")
    if not n or not (read.repeat_end or goes_back):   # nothing that goes back: nothing to write out
        return read
    order = sung_order(n, read.repeat_start, read.repeat_end, read.endings, jumps if goes_back else None)
    times: dict[int, int] = defaultdict(int)
    for b, _p in order:
        times[b] += 1
    if len(order) == n and all(t == 1 for t in times.values()):
        return read
    starts = read.bar_starts

    def bar_of(t: float) -> int:
        return max(0, bisect.bisect_right(starts, t + 1e-6) - 1)

    parts = []
    for part in read.parts:
        verses = part.get("verses") or [{}] * len(part["notes"])
        in_bar: dict[int, list] = defaultdict(list)
        for note, vv in zip(part["notes"], verses):
            in_bar[bar_of(note[0])].append((note, vv))
        notes_out, verses_out = [], []
        t = starts[0]
        for b, p in order:
            lines = {k for _n, vv in in_bar[b] for k in vv}
            for (s0, d, m, ly), vv in in_bar[b]:
                if times[b] == 1:
                    text = vv[min(vv)] if vv else ly
                elif p in vv:
                    text = vv[p]
                elif vv and len(lines) == 1:
                    text = vv[min(vv)]            # one printed line under a repeated bar: sung every time
                elif lines and p > max(lines):
                    text = vv.get(max(lines), "")  # back again after a D.S. / D.C., past the printed verses:
                                                  # the last verse's words
                else:
                    text = ""
                notes_out.append((t + (s0 - starts[b]), d, m, text))
                verses_out.append({p: text} if text else {})
            t += read.bar_lengths[b]
        parts.append({**part, "notes": notes_out, "verses": verses_out})
    out = copy.copy(read)
    out.parts = parts
    out.measures = len(order)
    out.sung_order = order
    out.bar_starts, out.bar_lengths = [], []
    acc = starts[0]
    for b, _p in order:
        out.bar_starts.append(acc)
        out.bar_lengths.append(read.bar_lengths[b])
        acc += read.bar_lengths[b]
    out.repeat_start, out.repeat_end, out.endings = set(), set(), {}
    return out

