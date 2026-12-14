"""Build the ground-truth sheet-music PDF corpus.

For every case this writes into  ai/testdata/pdfcorpus/<case>/ :
    truth.musicxml   - the score (written by music21; the single source of truth)
    truth.json       - per-part note lists + metadata (see README.md)
    musescore.pdf    - engraved by MuseScore Studio 4 (font PDF, Leland/Edwin)
    lilypond.ly/.pdf - musicxml2ly + LilyPond (font PDF, Emmentaler/C059)

Idempotent: existing outputs are skipped unless --force.  Every external
engraver call runs under a hard timeout and its whole process tree is killed
if it overruns (engravers can hang on a dialog).

Usage:
    .venv\\Scripts\\python.exe tests\\corpus\\build_corpus.py [--force] [--only CASE ...]
        [--no-musescore] [--no-lilypond] [--previews]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from music21 import (chord, clef, converter, corpus, duration, instrument, key,
                     metadata, meter, note, stream)

AI_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = AI_ROOT / "testdata" / "pdfcorpus"
ENGRAVERS = AI_ROOT / "vendor" / "engravers"
MUSESCORE = Path(os.environ.get(
    "MUSESCORE_EXE", ENGRAVERS / "musescore4" / "MuseScore 4" / "bin" / "MuseScore4.exe"))
LILY_BIN = Path(os.environ.get(
    "LILYPOND_BIN", ENGRAVERS / "lilypond" / "lilypond-2.24.4" / "bin"))
TIMEOUT_S = 110  # hard cap per external call (user rule: never > ~2 min)


# --------------------------------------------------------------------------
# process helper with hard timeout + tree kill
# --------------------------------------------------------------------------
def run_hard(cmd, timeout=TIMEOUT_S, env=None, cwd=None):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=env, cwd=cwd,
                         creationflags=flags)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                           capture_output=True, timeout=30)
        else:
            p.kill()
        try:
            out, _ = p.communicate(timeout=10)
        except Exception:
            out = b""
        return -999, "TIMEOUT after %ss\n" % timeout + out.decode("utf-8", "replace")


# --------------------------------------------------------------------------
# score-building helpers
# --------------------------------------------------------------------------
# All note strings below use LilyPond ABSOLUTE pitch convention
# (c' = middle C = C4, c'' = C5, c = C3, c, = C2), accidental right after the
# letter (#, ##, -, --, n), then octave marks, then tinyNotation duration /
# tie (~) / lyric (_syl, with LilyPond-style hyphens "Al-" "-le-" "-ia").
# '|' is only a visual bar separator.  to_tiny() converts to tinyNotation.
_PITCH_RE = re.compile(r"^(trip\{)?([a-g])(##|--|#|-|n)?([',]*)(.*)$")


def to_tiny(src: str) -> str:
    out = []
    for tok in src.replace("|", " ").split():
        m = _PITCH_RE.match(tok)
        if not m:
            out.append(tok)  # rests, time signatures, trip{r8 ...
            continue
        trip, letter, acc, marks, rest = m.groups()
        octave = 3 + marks.count("'") - marks.count(",")
        if octave >= 4:
            p = letter + "'" * (octave - 4)
        else:
            p = letter.upper() * (4 - octave)
        out.append((trip or "") + p + (acc or "") + rest)
    return " ".join(out)


def tn_part(src: str, name: str, abbr: str = "", clef_obj=None, keys=None,
            clef_changes=None, full_rests=True) -> stream.Part:
    """Build a Part from tinyNotation ('|' are ignored, for readability).

    keys: {measure_number: sharps}; clef_changes: {(measure_number, offset): Clef}
    """
    p = converter.parse("tinyNotation: " + to_tiny(src))
    part = stream.Part()
    part.id = re.sub(r"\W", "", name) or "P"
    part.partName = name
    part.partAbbreviation = abbr or name[:1] + "."
    for m in p.getElementsByClass(stream.Measure):
        part.append(m)
    measures = list(part.getElementsByClass(stream.Measure))
    if clef_obj is not None:
        for c in list(measures[0].getElementsByClass(clef.Clef)):
            measures[0].remove(c)
        measures[0].insert(0, clef_obj)
    for mnum, sharps in (keys or {}).items():
        m = measures[mnum - 1]
        for k in list(m.getElementsByClass(key.KeySignature)):
            m.remove(k)
        m.insert(0, key.KeySignature(sharps))
    for (mnum, off), c in (clef_changes or {}).items():
        m = measures[mnum - 1]
        for old in [x for x in m.getElementsByClass(clef.Clef) if x.offset == off]:
            m.remove(old)
        m.insert(off, c)
    if full_rests:
        mark_full_measure_rests(part)
    part.makeAccidentals(inPlace=True, overrideStatus=True)
    return part


def mark_full_measure_rests(part):
    for m in part.getElementsByClass(stream.Measure):
        notes_and_rests = list(m.notesAndRests)
        if len(notes_and_rests) == 1 and isinstance(notes_and_rests[0], note.Rest) \
                and not m.voices:
            r = notes_and_rests[0]
            ts = m.getContextByClass(meter.TimeSignature)
            if ts is not None and r.duration.quarterLength == ts.barDuration.quarterLength:
                r.fullMeasure = True


def tn_notes(src: str):
    """Parse one bar of tinyNotation and return its notes/rests (copies)."""
    p = converter.parse("tinyNotation: " + to_tiny(src))
    return [copy.deepcopy(n) for n in p.flatten().notesAndRests]


def make_score(title, parts) -> stream.Score:
    sc = stream.Score()
    sc.metadata = metadata.Metadata()
    sc.metadata.title = title
    sc.metadata.composer = "AcapellaStudio test corpus"
    for p in parts:
        sc.insert(0, p)
    return sc


# ---------------------------- synthetic cases ------------------------------
def case_ties_dots():
    s = ("4/4 c'4. d'8 e'4 f'4~ | f'2 g'4.. a'16 | b'2.~ b'8 a'8 | g'1~ | "
         "g'2 e'4.~ e'16 d'16 | c'8. d'16 e'8. f'16 g'2~ | g'4 f'4 e'4 d'4 | c'1")
    return make_score("Ties and dotted rhythms", [tn_part(s, "Voice", "V.", clef.TrebleClef())])


def case_beams_flags_rests():
    s = ("4/4 c'8 d' e' f' g'16 a' b' c'' d''8 r8 | r1 | e'2 r4 r8 g'8 | "
         "a'16 r16 b'8 r8. c''16 d''4 r4 | r2 r4 r16 g'16 a'8 | "
         "r32 c''32 d''16 e''8 f''4 r2 | c'8 r8 e'8 r8 g'4 c''4 | "
         "3/4 r2. | e'8 f'16 g' a'4 r4 | 4/4 r1 | c''1")
    return make_score("Beams, flags and rests", [tn_part(s, "Voice", "V.", clef.TrebleClef())])


def case_accidentals_keys():
    s = ("4/4 g'4 f#'4 e'4 f'4 | c#''4 d''4 c#''4 cn''4 | f'4 f#'4 f'4 g'4 | g'1 | "
         "b-'4 a'4 bn'4 c''4 | e'4 e'4 e-'4 d'4 | f#'4 g'4 a'4 b-'4 | b-'1 | "
         "e'4 f#'4 g#'4 a'4 | b'4 c#''4 dn''4 d#''4 | f##'4 g#'4 a'4 g#'4 | e'1 | "
         "a-'4 b-'4 c''4 d-''4 | d''4 d''4 d-''4 c''4 | b--'4 a-'4 g'4 f'4 | a-'1 | "
         "c'4 e'4 g'4 c''4 | c''1")
    keys = {1: 1, 5: -2, 9: 4, 13: -4, 17: 0}
    return make_score("Accidentals and key signatures",
                      [tn_part(s, "Voice", "V.", clef.TrebleClef(), keys=keys)])


def case_clefs():
    keys = {1: 2}
    top = ("4/4 d'4 e' f#' g' | a'2 f#'2 | b'4 a' g' f#' | e'1 | "
           "d'4 a g f# | e2 d2 | c#'4 d' e' f#' | d'1")
    ten = ("4/4 f#4 g a b | a2 f#2 | d'4 c#' b a | g1 | "
           "f#4 e d c# | d2 a2 | a4 b c#' d' | d'1")
    bas = ("4/4 d4 e f# g | a2 d2 | g4 a b c#' | a1 | "
           "d'4 e' f#' g' | a'2 f#'2 | d4 e f# a | d1")
    p1 = tn_part(top, "Treble", "Tr.", clef.TrebleClef(), keys=keys,
                 clef_changes={(5, 1.0): clef.BassClef(), (7, 0.0): clef.TrebleClef()})
    p2 = tn_part(ten, "Tenor", "T.", clef.Treble8vbClef(), keys=keys)
    p3 = tn_part(bas, "Bass", "B.", clef.BassClef(), keys=keys,
                 clef_changes={(5, 0.0): clef.Treble8vbClef(), (7, 0.0): clef.BassClef()})
    return make_score("Clefs and clef changes", [p1, p2, p3])


def case_triplets():
    s = ("4/4 trip{c'8 d' e'} f'4 trip{g'8 a' b'} c''4 | trip{c''4 b' a'} g'2 | "
         "trip{e'8 r e'} trip{f'16 g' a'} b'8 c''2 | trip{d''4 c'' b'} trip{a'4 g' f'} | "
         "e'8. f'16 trip{g'8 a' g'} f'2 | c'1")
    return make_score("Triplets", [tn_part(s, "Voice", "V.", clef.TrebleClef())])


def case_key_time_changes():
    sop = ("4/4 f'4 g' a' b-' | c''2 a'2 | 3/4 a'4 b' c#'' | d''2. | "
           "6/8 e-''4 d''8 c''4 b-'8 | g'4. e-'4. | 2/4 a'8 b' c#'' d'' | e''2 | "
           "2/2 c''2 b'2 | c''1")
    bas = ("4/4 f4 e d c | f2 f,2 | 3/4 d4 e f# | d2. | "
           "6/8 e-4 f8 g4 a-8 | b-4. e-4. | 2/4 a8 g# f# e | a2 | "
           "2/2 c2 g2 | c1")
    keys = {1: -1, 3: 2, 5: -3, 7: 3, 9: 0}
    return make_score("Key and time signature changes", [
        tn_part(sop, "Soprano", "S.", clef.TrebleClef(), keys=keys),
        tn_part(bas, "Bass", "B.", clef.BassClef(), keys=keys)])


def case_pickup_lyrics():
    """3/4 hymn tune with a one-beat pickup and a two-beat final bar."""
    bars = ["d'4_O",
            "g'2_come g'4_and", "b'4_sing a'4_a g'4_new", "a'2._song",
            "r4 b'4_to- c''4_-day",
            "d''2_we d''4_lift", "e''4_our d''4_glad b'4_hearts",
            "a'2_a- b'8_-bove a'8", "g'2_all"]
    part = stream.Part()
    part.id = "Melody"
    part.partName = "Melody"
    part.partAbbreviation = "M."
    for i, b in enumerate(bars):
        m = stream.Measure(number=i)
        if i == 0:
            m.insert(0, clef.TrebleClef())
            m.insert(0, key.KeySignature(1))
            m.insert(0, meter.TimeSignature("3/4"))
            m.paddingLeft = 2.0
        for n in tn_notes(b):
            m.append(n)
        if i == len(bars) - 1:
            m.paddingRight = 1.0
        part.append(m)
    part.makeAccidentals(inPlace=True, overrideStatus=True)
    return make_score("Pickup bar", [part])


def case_closed_satb():
    """Closed score: S+A on one treble staff (voices 1/2, stems up/down),
    T+B on one bass staff.  Lyrics under the soprano."""
    S = ["f'4_Praise f'4_the g'4_Lord a'4_with", "b-'2_glad- a'4_-ness r4",
         "c''4_all d''8_the c''8 b-'4_earth a'4_and", "g'2_sing r2",
         "a'4_hea- b-'4_-ven c''4_and d''4_sea", "c''4_now b-'4_and a'4_ev- g'4_-er",
         "f'4_sing g'8_al- a'8_-le- g'4_-lu- e'4_-ia", "f'1_Amen"]
    A = ["d'4 c'4 e'4 f'4", "f'2 f'4 r4",
         "f'4 f'4 g'8 f'8 f'4", "e'2 r2",
         "f'4 f'4 f'4 f'4", "f'4 d'4 c'4 e'4",
         "d'4 c'4 d'4 c'4", "c'1"]
    T = ["b-4 a4 c'4 c'4", "d'2 c'4 r4",
         "a4 b-4 c'4 c'4", "c'2 r2",
         "c'4 d'4 c'4 b-4", "a4 b-8 a8 g4 c'4",
         "b-4 a4 b-4 g4", "a1"]
    B = ["b-4 f4 c4 f4", "b-,2 f4 r4",
         "f4 b-4 e4 f4", "c2 r2",
         "f4 d4 a4 b-4", "f4 g4 c4 c4",
         "d4 f4 g4 c4", "f1"]

    def staff(name, abbr, cl, up, down):
        part = stream.Part()
        part.id = re.sub(r"\W", "", name)
        part.partName = name
        part.partAbbreviation = abbr
        for i, (u, d) in enumerate(zip(up, down)):
            m = stream.Measure(number=i + 1)
            if i == 0:
                m.insert(0, cl)
                m.insert(0, key.KeySignature(-1))
                m.insert(0, meter.TimeSignature("4/4"))
            v1, v2 = stream.Voice(id="1"), stream.Voice(id="2")
            for n in tn_notes(u):
                if isinstance(n, note.Note):
                    n.stemDirection = "up"
                v1.append(n)
            for n in tn_notes(d):
                if isinstance(n, note.Note):
                    n.stemDirection = "down"
                v2.append(n)
            m.insert(0, v1)
            m.insert(0, v2)
            part.append(m)
        part.makeAccidentals(inPlace=True, overrideStatus=True)
        return part

    return make_score("Closed score SATB", [
        staff("Soprano Alto", "S.A.", clef.TrebleClef(), S, A),
        staff("Tenor Bass", "T.B.", clef.BassClef(), T, B)])


def case_five_part():
    S = ("4/4 c''4_Sing c''_we d''_now c''_with | d''4_joy- e''_-ful d''_voi- c''_-ces | "
         "c''4_Al- c''_-le- a'_-lu- g'_-ia | a'8_sing b-' c'' a' g'2_on | "
         "d''8_Glo- c'' b-' a' a'4_-ri- g'4_-a | c''4_ev- d''_-er- e''2_-more | "
         "c''1_A- | a'1_-men")
    A = ("4/4 a'4_Sing a'_we b-'_now a'_with | a'4_joy- g'_-ful f'_voi- e'_-ces | "
         "a'4_Al- g'_-le- f'_-lu- e'_-ia | f'2_sing e'2_on | "
         "f'2_Glo- f'4_-ri- e'4_-a | a'4_ev- a'_-er- g'4_-more e'4 | "
         "a'1_A- | f'1_-men")
    T = ("4/4 f'4_Sing f'_we f'_now f'_with | f'4_joy- e'_-ful f'_voi- g'_-ces | "
         "f'4_Al- e'_-le- d'_-lu- c'_-ia | c'2_sing c'2_on | "
         "d'2_Glo- c'4_-ri- c'4_-a | f'4_ev- f'_-er- e'2_-more | "
         "c'4_A- d' e' f' | c'1_-men")
    Br = ("4/4 c'4_Sing c'_we b-_now c'_with | a4_joy- g_-ful f_voi- g_-ces | "
          "c'4_Al- g_-le- a_-lu- g_-ia | a2_sing g2_on | "
          "b-2_Glo- a4_-ri- g4_-a | c'4_ev- d'_-er- c'2_-more | "
          "c'1_A- | a1_-men")
    B = ("4/4 f4_Sing f_we b-,_now f_with | d4_joy- c_-ful b-,_voi- c_-ces | "
         "f4_Al- e_-le- d_-lu- c_-ia | f2_sing c2_on | "
         "b-,2_Glo- f4_-ri- c4_-a | f4_ev- d_-er- c2_-more | "
         "f1_A- | f,1_-men")
    k = {1: -1}
    return make_score("Five-part a cappella", [
        tn_part(S, "Soprano", "S.", clef.TrebleClef(), keys=k),
        tn_part(A, "Alto", "A.", clef.TrebleClef(), keys=k),
        tn_part(T, "Tenor", "T.", clef.Treble8vbClef(), keys=k),
        tn_part(Br, "Baritone", "Bar.", clef.BassClef(), keys=k),
        tn_part(B, "Bass", "B.", clef.BassClef(), keys=k)])


# ---- generated chorale-style material (long score / hidden staves) ----
_G_SCALE = [7, 9, 11, 0, 2, 4, 6]  # G major pitch classes for degrees 1..7
_PROG = [1, 4, 5, 1, 6, 2, 5, 1, 1, 6, 4, 5, 3, 6, 2, 5]
_RANGES = {"S": (62, 79), "A": (55, 72), "T": (48, 67), "Bar": (43, 62), "B": (40, 60)}
_START = {"S": 71, "A": 67, "T": 59, "Bar": 55, "B": 43}
_RHYTHMS = [[2.0], [1.0, 1.0], [1.5, 0.5], [0.5, 0.5, 1.0], [1.0, 0.5, 0.5]]
_TEXT = ("Now the day is o- -ver, night is draw- -ing nigh; sha- -dows of the "
         "eve- -ning steal a- -cross the sky. Stars be- -gin to twin- -kle, "
         "birds and beasts and flow- -ers soon will be a- -sleep.").split()


def _chord_pcs(deg):
    return {_G_SCALE[(deg - 1 + i) % 7] for i in (0, 2, 4)}


def _nearest(prev, pcs, lo, hi, bass_root=None):
    cands = [p for p in range(lo, hi + 1) if p % 12 in pcs]
    if bass_root is not None:
        cands = [p for p in cands if p % 12 == bass_root] or cands
    return min(cands, key=lambda p: (abs(p - prev), p))


def generated_part(name, abbr, voice, nbars, cl, active=lambda b: True, seed=0):
    part = stream.Part()
    part.id = re.sub(r"\W", "", name)
    part.partName = name
    part.partAbbreviation = abbr
    lo, hi = _RANGES[voice]
    prev = _START[voice]
    syl = 0
    last_lyric = None
    for b in range(nbars):
        m = stream.Measure(number=b + 1)
        if b == 0:
            m.insert(0, cl)
            m.insert(0, key.KeySignature(1))
            m.insert(0, meter.TimeSignature("4/4"))
        if not active(b):
            # close an unfinished word before the tacet and restart at a word start
            if last_lyric is not None and last_lyric.syllabic in ("begin", "middle"):
                last_lyric.syllabic = "single" if last_lyric.syllabic == "begin" else "end"
            last_lyric = None
            while _TEXT[syl % len(_TEXT)].startswith("-"):
                syl += 1
            r = note.Rest(quarterLength=4.0)
            r.fullMeasure = True
            m.append(r)
            part.append(m)
            continue
        for half in range(2):
            idx = b * 2 + half
            deg = _PROG[idx % len(_PROG)]
            pcs = _chord_pcs(deg)
            last = (b == nbars - 1)
            if last:
                rh = [2.0]
            elif voice == "B":
                rh = [2.0] if (idx % 3 == 0) else [1.0, 1.0]
            else:
                rh = _RHYTHMS[(idx * (3 + seed) + seed) % len(_RHYTHMS)]
            for j, ql in enumerate(rh):
                root = _G_SCALE[deg - 1] if voice == "B" and j == 0 else None
                prev = _nearest(prev, pcs, lo, hi, root)
                n = note.Note(prev, quarterLength=ql)
                if n.pitch.accidental is not None and n.pitch.accidental.name == "natural":
                    n.pitch.accidental = None  # midi-built pitches carry explicit naturals
                if j == 0 or ql >= 1.0:
                    n.addLyric(_TEXT[syl % len(_TEXT)])
                    last_lyric = n.lyrics[-1]
                    syl += 1
                m.append(n)
        part.append(m)
    part.makeAccidentals(inPlace=True, overrideStatus=True)
    return part


def case_long_satb():
    n = 72
    return make_score("Long SATB (multi-page)", [
        generated_part("Soprano", "S.", "S", n, clef.TrebleClef(), seed=0),
        generated_part("Alto", "A.", "A", n, clef.TrebleClef(), seed=1),
        generated_part("Tenor", "T.", "T", n, clef.Treble8vbClef(), seed=2),
        generated_part("Bass", "B.", "B", n, clef.BassClef(), seed=3)])


def case_hidden_staves():
    # sections (0-based bars): 0-3 tutti | 4-15 S solo | 16-23 tutti |
    # 24-35 T+Bar+B | 36-47 S+A | 48-55 tutti
    n = 56
    tutti = lambda b: b < 4 or 16 <= b < 24 or b >= 48
    return make_score("Hidden empty staves", [
        generated_part("Soprano", "S.", "S", n, clef.TrebleClef(),
                       active=lambda b: tutti(b) or 4 <= b < 16 or 36 <= b < 48, seed=0),
        generated_part("Alto", "A.", "A", n, clef.TrebleClef(),
                       active=lambda b: tutti(b) or 36 <= b < 48, seed=1),
        generated_part("Tenor", "T.", "T", n, clef.Treble8vbClef(),
                       active=lambda b: tutti(b) or 24 <= b < 36, seed=2),
        generated_part("Baritone", "Bar.", "Bar", n, clef.BassClef(),
                       active=lambda b: tutti(b) or 24 <= b < 36, seed=4),
        generated_part("Bass", "B.", "B", n, clef.BassClef(),
                       active=lambda b: tutti(b) or 24 <= b < 36, seed=3)])


def _melody(name, bars, ts="4/4", key_sharps=0, clef_obj=None):
    """A one-staff part from tinyNotation bars; each bar may be a list of notes already built."""
    part = stream.Part()
    part.id = name
    part.partName = name
    part.partAbbreviation = name[0] + "."
    for i, b in enumerate(bars, 1):
        m = stream.Measure(number=i)
        if i == 1:
            m.insert(0, clef_obj or clef.TrebleClef())
            m.insert(0, key.KeySignature(key_sharps))
            m.insert(0, meter.TimeSignature(ts))
        for n in (tn_notes(b) if isinstance(b, str) else b):
            m.append(n)
        part.append(m)
    mark_full_measure_rests(part)
    part.makeAccidentals(inPlace=True, overrideStatus=True)
    return part


def case_grace_notes():
    """Grace notes -- slashed acciaccaturas and unslashed appoggiaturas, single and in pairs -- which take
    no time in the bar."""
    def bar(*spec):
        out = []
        for item in spec:
            if isinstance(item, tuple):          # (grace pitch(es), slash, main tinyNotation)
                graces, slash, main = item
                for gp in graces:
                    name = gp.rstrip("'").upper() + str(3 + gp.count("'"))   # d' -> D4, as to_tiny
                    g = note.Note(name, type="eighth" if slash else "16th")
                    out.append(g.getGrace(appoggiatura=not slash))
                out += tn_notes(main)
            else:
                out += tn_notes(item)
        return out
    bars = [bar("c'4", (["d'"], True, "e'4"), "f'4", "g'4"),
            bar((["b'"], False, "a'2"), "g'2"),
            bar((["c'", "d'"], True, "e'4"), "f'4", (["a'"], True, "g'2")),
            bar("f'4", (["f'"], False, "e'4"), "d'4", "c'4"),
            bar((["d''"], True, "c''1"))]
    return make_score("Grace notes", [_melody("Melody", bars)])


def case_multirest():
    """A part that rests for eight bars and for three, printed as multi-measure rests (a thick bar with the
    count over it), between bars of music."""
    rests = ["r1"] * 8
    bars = ["c'4 d'4 e'4 f'4", "g'2 g'2"] + rests + ["a'4 g'4 f'4 e'4", "d'1"] + ["r1"] * 3 + ["c'1"]
    return make_score("Multi-measure rests", [_melody("Melody", bars)])


def case_fermata_staccato():
    """Fermatas (over notes, a dotted note and a rest) and staccato dots, which must not lengthen notes the
    way an augmentation dot does; real dotted notes beside them."""
    from music21 import articulations, expressions

    def art(src, *marks):
        ns = tn_notes(src)
        for n in ns:
            for mk in marks:
                if mk == "stacc":
                    n.articulations.append(articulations.Staccato())
                elif mk == "ferm":
                    n.expressions.append(expressions.Fermata())
                elif mk == "ten":
                    n.articulations.append(articulations.Tenuto())
        return ns
    bars = [art("c'4", "stacc") + art("d'4", "stacc") + art("e'4", "stacc") + art("f'4", "stacc"),
            art("g'2.", "ferm") + art("a'4"),
            art("b'4.", "stacc") + art("a'8") + art("g'4", "ferm") + art("r4", "ferm"),
            art("f'8", "stacc") + art("e'8", "stacc") + art("d'4", "ten") + art("e'2", "ferm"),
            art("c'1", "ferm")]
    return make_score("Fermatas and staccatos", [_melody("Melody", bars)])


def case_repeats_verses():
    """A melody and a bass with an intro bar, a repeat that starts at bar 2, 1st and 2nd endings, two
    verses inside the repeat and one line of words outside it. Sung: bars 1 2 3 4 2 3 5 6 7 8."""
    from music21 import bar, spanner

    # (melody bar, [verse-1 syllables], [verse-2 syllables]) -- one syllable per note, "" for none
    mel = [("c'4 d'4 e'4 f'4", ["Come", "and", "sing", "now"], []),
           ("g'2 e'2", ["Hear", "the"], ["See", "the"]),
           ("f'4 e'4 d'2", ["bells", "a-", "ring"], ["stars", "a-", "bove"]),
           ("c'1", ["out"], []),
           ("c'2 g'2", [], ["shine", "so"]),
           ("a'4 g'4 f'4 e'4", ["bright", "and", "clear", "to-"], []),
           ("d'2 e'4 d'4", ["night", "we", "sing", "a-"], []),
           ("c'1", ["gain"], [])]
    bass = ["C2 C2", "C2 C2", "G,2 G,2", "C1", "C2 E2", "F2 C2", "G,2 G,2", "C1"]

    def build(rows, name, clef_obj, lyrics):
        part = stream.Part()
        part.id = name
        part.partName = name
        part.partAbbreviation = name[0] + "."
        ms = []
        for i, row in enumerate(rows, 1):
            m = stream.Measure(number=i)
            if i == 1:
                m.insert(0, clef_obj)
                m.insert(0, key.KeySignature(0))
                m.insert(0, meter.TimeSignature("4/4"))
            src = row[0] if lyrics else row
            ns = tn_notes(src)
            if lyrics:
                for k, n in enumerate(ns):
                    for number, verse in ((1, row[1]), (2, row[2])):
                        if k < len(verse) and verse[k]:
                            n.addLyric(verse[k].rstrip("-"), lyricNumber=number, applyRaw=True)
                            if verse[k].endswith("-"):
                                n.lyrics[-1].syllabic = "begin"
                            elif k and verse[k - 1].endswith("-"):
                                n.lyrics[-1].syllabic = "end"
            for n in ns:
                m.append(n)
            ms.append(m)
            part.append(m)
        ms[1].leftBarline = bar.Repeat(direction="start")
        ms[3].rightBarline = bar.Repeat(direction="end")
        part.insert(0, spanner.RepeatBracket(ms[3], number=1))
        part.insert(0, spanner.RepeatBracket(ms[4], number=2))
        part.makeAccidentals(inPlace=True, overrideStatus=True)
        return part

    return make_score("Repeats and verses", [build(mel, "Melody", clef.TrebleClef(), True),
                                             build(bass, "Bass", clef.BassClef(), False)])


def _jump_score(title, mel, bass, marks):
    """A melody (one lyric line) and a bass; ``marks`` = {bar number: [(music21 repeat mark, at_end)]}."""
    def build(rows, name, clef_obj, words):
        part = stream.Part()
        part.id = name
        part.partName = name
        part.partAbbreviation = name[0] + "."
        for i, row in enumerate(rows, 1):
            m = stream.Measure(number=i)
            if i == 1:
                m.insert(0, clef_obj)
                m.insert(0, key.KeySignature(0))
                m.insert(0, meter.TimeSignature("4/4"))
            src, syl = (row if words else (row, []))
            ns = tn_notes(src)
            for k, n in enumerate(ns):
                if k < len(syl) and syl[k]:
                    n.addLyric(syl[k].rstrip("-"), applyRaw=True)
            for n in ns:
                m.append(n)
            if words:                       # the marks go on the top staff only, as engravers print them
                for mark, at_end in marks.get(i, []):
                    m.insert(m.barDuration.quarterLength if at_end else 0, mark)
            part.append(m)
        return part

    return make_score(title, [build(mel, "Melody", clef.TrebleClef(), True),
                              build(bass, "Bass", clef.BassClef(), False)])


def case_ds_al_coda():
    """Segno at bar 2, "To Coda" at the end of bar 4, "D.S. al Coda" at the end of bar 6, the Coda at bar 7.
    (Bars that end with a mark hold two notes: LilyPond hangs a mark placed at a bar's end on its last note,
    which in a one-note bar would sit at the bar's start.)
    Sung: 1 2 3 4 5 6, back to the segno: 2 3 4, on to the Coda: 7 8."""
    from music21 import repeat

    mel = [("c'4 d'4 e'4 f'4", ["Sing", "a", "song", "now"]), ("g'2 e'2", ["of", "the"]),
           ("f'4 e'4 d'2", ["morn", "ing", "light"]), ("c'2 e'2", ["shine", "on"]),
           ("e'2 g'2", ["bright", "and"]), ("a'2 g'2", ["clear", "now"]),
           ("e'2 d'2", ["al", "ways"]), ("c'1", ["home"])]
    bass = ["C2 C2", "C2 C2", "G,2 G,2", "C2 C2", "C2 E2", "F2 C2", "G,2 G,2", "C1"]
    return _jump_score("D.S. al Coda", mel, bass, {
        2: [(repeat.Segno(), False)], 4: [(repeat.Coda("To Coda"), True)],
        6: [(repeat.DalSegnoAlCoda(), True)], 7: [(repeat.Coda(), False)]})


def case_dc_al_fine():
    """"Fine" at the end of bar 4, "D.C. al Fine" at the end of bar 6. Sung: 1 2 3 4 5 6 1 2 3 4."""
    from music21 import repeat

    mel = [("c'4 d'4 e'4 f'4", ["Sing", "a", "song", "now"]), ("g'2 e'2", ["of", "the"]),
           ("f'4 e'4 d'2", ["morn", "ing", "light"]), ("c'2 e'2", ["shine", "on"]),
           ("e'2 g'2", ["bright", "and"]), ("a'2 g'2", ["clear", "now"])]
    bass = ["C2 C2", "C2 C2", "G,2 G,2", "C2 C2", "C2 E2", "F2 C2"]
    return _jump_score("D.C. al Fine", mel, bass, {
        4: [(repeat.Fine(), True)], 6: [(repeat.DaCapoAlFine(), True)]})


SUNG_ORDER = {"15_repeats_endings_verses": [1, 2, 3, 4, 2, 3, 5, 6, 7, 8],
              "25_ds_al_coda": [1, 2, 3, 4, 5, 6, 2, 3, 4, 7, 8],
              "26_dc_al_fine": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4]}



def corpus_case(name):
    def build():
        return corpus.parse(name)
    return build


# --------------------------------------------------------------------------
CASES = {
    "01_bach_bwv66_6_pickup": dict(
        build=corpus_case("bach/bwv66.6"), source="music21 corpus bach/bwv66.6",
        features=["SATB open score (4 staves)", "pickup bar (1 beat)", "f# minor (3 sharps)",
                  "eighth notes / beams", "fermatas", "no lyrics"]),
    "02_bach_bwv269_lyrics": dict(
        build=corpus_case("bach/bwv269"), source="music21 corpus bach/bwv269",
        features=["SATB open score", "3/4", "G major", "pickup bar", "lyrics, 2 verses",
                  "hyphenated words"]),
    "03_bach_bwv347_lyrics": dict(
        build=corpus_case("bach/bwv347"), source="music21 corpus bach/bwv347",
        features=["SATB open score", "A major (3 sharps)", "pickup bar", "lyrics, 2 verses"]),
    "04_ties_dots": dict(
        build=case_ties_dots, source="synthetic",
        features=["ties across barlines", "ties within bar", "dotted & double-dotted notes",
                  "dotted-8th + 16th rhythms"]),
    "05_beams_flags_rests": dict(
        build=case_beams_flags_rests, source="synthetic",
        features=["beamed 8ths/16ths/32nds", "isolated flagged 8ths/16ths",
                  "whole/half/quarter/8th/16th/32nd/dotted rests",
                  "whole-bar rests in 4/4 and 3/4", "time change 4/4->3/4->4/4"]),
    "06_accidentals_keysigs": dict(
        build=case_accidentals_keys, source="synthetic",
        features=["key sigs G(1#), Bb(2b), E(4#), Ab(4b), C (cancellation naturals)",
                  "accidentals carried through bar", "naturals cancelling",
                  "double sharp / double flat"]),
    "07_clefs": dict(
        build=case_clefs, source="synthetic",
        features=["treble, treble-8vb (tenor) and bass clefs", "D major",
                  "mid-bar clef change treble->bass (bar 5 beat 2) and back (bar 7)",
                  "bass->treble-8vb at bar 5 and back at bar 7"]),
    "08_triplets": dict(
        build=case_triplets, source="synthetic",
        features=["8th, quarter and 16th triplets", "triplet containing a rest",
                  "dotted 8th + 16th"]),
    "09_key_time_changes": dict(
        build=case_key_time_changes, source="synthetic",
        features=["time sigs 4/4, 3/4, 6/8, 2/4, 2/2", "key changes F, D, Eb, A, C",
                  "two staves (treble + bass)"]),
    "10_pickup_lyrics": dict(
        build=case_pickup_lyrics, source="synthetic",
        features=["1-beat pickup in 3/4", "short final bar", "lyrics with hyphens",
                  "rest inside bar"]),
    "11_closed_satb": dict(
        build=case_closed_satb, source="synthetic",
        features=["closed score: S+A on one staff, T+B on one staff",
                  "two voices per staff, stems up/down", "shared rests", "F major (1 flat)",
                  "lyrics under soprano with hyphens"]),
    "12_five_part_lyrics": dict(
        build=case_five_part, source="synthetic",
        features=["5-part a cappella S A T Bar B (5 staves)", "treble-8vb tenor",
                  "lyrics on every part", "hyphenated multi-syllable words",
                  "melismas with hyphen (Glo-, A-)",
                  "melismas with extender line (sing, more)"]),
    "13_long_satb_multipage": dict(
        build=case_long_satb, source="synthetic (generated)",
        features=["72 bars SATB open score -> 3+ pages", "lyrics on every part",
                  "mixed quarter/half/dotted/eighth rhythms", "G major"]),
    "14_hidden_empty_staves": dict(
        build=case_hidden_staves, source="synthetic (generated)", hide_empty=True,
        features=["5 parts, long stretches of whole-bar rests",
                  "empty staves hidden on some systems (MuseScore hideEmptyStaves, "
                  "LilyPond RemoveEmptyStaves)", "first system shows all staves"]),
    "15_repeats_endings_verses": dict(
        build=case_repeats_verses, source="synthetic",
        features=["intro bar, then a repeat starting at bar 2", "1st and 2nd endings",
                  "two verses inside the repeat, one line outside it", "melody + bass"]),
    "16_grace_notes": dict(
        build=case_grace_notes, source="synthetic",
        features=["slashed and unslashed grace notes, single and paired, taking no time"]),
    "17_multirest": dict(
        build=case_multirest, source="synthetic", multirest=True,
        features=["8-bar and 3-bar rests printed as multi-measure rests"]),
    "18_fermata_staccato": dict(
        build=case_fermata_staccato, source="synthetic",
        features=["fermatas over notes, a dotted note and a rest", "staccato dots, tenuto",
                  "real dotted notes beside staccatos"]),
    "25_ds_al_coda": dict(
        build=case_ds_al_coda, source="synthetic",
        features=["segno", "To Coda", "D.S. al Coda", "coda section", "melody + bass"]),
    "26_dc_al_fine": dict(
        build=case_dc_al_fine, source="synthetic",
        features=["Fine", "D.C. al Fine", "melody + bass"]),
}

EXTEND_CASES = {"12_five_part_lyrics"}


# --------------------------------------------------------------------------
# MusicXML post-processing: lyric extender lines for end-of-word melismas
# --------------------------------------------------------------------------
def add_extenders(path: Path):
    tree = ET.parse(path)
    root = tree.getroot()
    for part in root.findall("part"):
        seq = {}  # voice -> list of note elements (no chord members / no grace)
        for meas in part.findall("measure"):
            for n in meas.findall("note"):
                if n.find("chord") is not None or n.find("grace") is not None:
                    continue
                v = n.findtext("voice", "1")
                seq.setdefault(v, []).append(n)
        for notes in seq.values():
            for i, n in enumerate(notes):
                lyr = n.find("lyric")
                if lyr is None or lyr.findtext("syllabic") not in ("single", "end"):
                    continue
                # notes following without a lyric (and not rests) = melisma
                j = i + 1
                melisma = []
                while j < len(notes) and notes[j].find("rest") is None \
                        and notes[j].find("lyric") is None:
                    melisma.append(notes[j])
                    j += 1
                if not melisma:
                    continue
                ext = ET.Element("extend", {"type": "start"})
                # MusicXML order: syllabic, text, (elision...), extend, ...
                kids = list(lyr)
                pos = max(k for k, e in enumerate(kids) if e.tag == "text") + 1
                lyr.insert(pos, ext)
                stop = ET.Element("lyric", lyr.attrib)
                ET.SubElement(stop, "extend", {"type": "stop"})
                last = melisma[-1]
                # lyric goes after notations/stem etc.; append at end is schema-valid
                # except before <play>/<listen>, which music21 does not write.
                last.append(stop)
    xml = ET.tostring(root, encoding="unicode")
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n' + xml, encoding="utf-8")


# --------------------------------------------------------------------------
# ground truth extraction
# --------------------------------------------------------------------------
def q(x) -> float:
    return round(float(Fraction(x).limit_denominator(10000)), 6)


def lyric_info(n):
    v1 = [l for l in n.lyrics if (l.number or 1) == 1 and (l.text or "")]
    text = v1[0].text if v1 else ""
    syl = v1[0].syllabic if v1 else None
    verses = {str(l.number): l.text for l in n.lyrics if l.text}
    return text, syl, verses


def extract_truth(xml_path: Path):
    sc = converter.parse(str(xml_path))
    parts_out = []
    for part in sc.parts:
        st = part.stripTies(matchByPitch=True)
        entries = []
        for n in st.recurse().notes:
            if n.duration.isGrace:
                continue
            off = n.getOffsetInHierarchy(st)
            act = n.activeSite
            voice = str(act.id) if isinstance(act, stream.Voice) else "1"
            text, syl, verses = lyric_info(n)
            pitches = n.pitches if isinstance(n, chord.Chord) else [n.pitch]
            for p in pitches:
                entries.append((q(off), q(n.duration.quarterLength), int(p.midi),
                                text, voice, syl, verses))
        entries.sort(key=lambda e: (e[0], e[4], -e[2]))
        clefs = [[q(c.getOffsetInHierarchy(part)), c.sign + str(c.line or ""),
                  int(c.octaveChange or 0)]
                 for c in part.recurse().getElementsByClass(clef.Clef)]
        multi_verse = any(len(e[6]) > 1 for e in entries)
        pout = {
            "name": part.partName,
            "id": part.id,
            "clefs": clefs,
            "notes": [[e[0], e[1], e[2], e[3]] for e in entries],
            "voices": [e[4] for e in entries],
            "syllabic": [e[5] for e in entries],
        }
        if multi_verse:
            pout["lyrics_all_verses"] = [e[6] for e in entries]
        parts_out.append(pout)
    p0 = sc.parts[0]
    ts = []
    for t in p0.recurse().getElementsByClass(meter.TimeSignature):
        e = [q(t.getOffsetInHierarchy(p0)), t.ratioString]
        if not ts or ts[-1][1] != e[1]:
            ts.append(e)
    ks = []
    for k in p0.recurse().getElementsByClass(key.KeySignature):
        name = k.name if isinstance(k, key.Key) else k.asKey("major").name
        e = [q(k.getOffsetInHierarchy(p0)), int(k.sharps), name]
        if not ks or ks[-1][1:] != e[1:]:
            ks.append(e)
    meas = list(p0.getElementsByClass(stream.Measure))
    pickup = 0.0
    if meas and meas[0].paddingLeft:
        pickup = q(meas[0].duration.quarterLength)
    return {
        "num_parts": len(sc.parts),
        "part_names": [p.partName for p in sc.parts],
        "num_measures": len(meas),
        "pickup_quarters": pickup,
        "total_quarters": q(p0.duration.quarterLength),
        "key_signatures": ks,
        "time_signatures": ts,
        "parts": parts_out,
    }


# --------------------------------------------------------------------------
# engravers
# --------------------------------------------------------------------------
MMREST_MSS = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Style>
    <createMultiMeasureRests>1</createMultiMeasureRests>
    <minEmptyMeasures>2</minEmptyMeasures>
  </Style>
</museScore>
"""

HIDE_MSS = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.70">
  <Style>
    <hideEmptyStaves>1</hideEmptyStaves>
    <dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>
  </Style>
</museScore>
"""


def engrave_musescore(case_dir: Path, hide_empty: bool, multirest: bool = False):
    pdf = case_dir / "musescore.pdf"
    cmd = [MUSESCORE, "-o", pdf]
    if hide_empty or multirest:
        mss = case_dir / "musescore_style.mss"
        mss.write_text(HIDE_MSS if hide_empty else MMREST_MSS, encoding="utf-8")
        cmd += ["-S", mss]
    cmd.append(case_dir / "truth.musicxml")
    rc, out = run_hard(cmd)
    if not pdf.exists():
        raise RuntimeError("MuseScore failed rc=%s\n%s" % (rc, out[-2000:]))


def engrave_lilypond(case_dir: Path, hide_empty: bool, multirest: bool = False):
    env = dict(os.environ)
    env["PATH"] = str(LILY_BIN) + os.pathsep + env.get("PATH", "")
    ly = case_dir / "lilypond.ly"
    rc, out = run_hard([LILY_BIN / "python.exe", LILY_BIN / "musicxml2ly.py",
                        "-o", ly, case_dir / "truth.musicxml"], env=env)
    if not ly.exists():
        raise RuntimeError("musicxml2ly failed rc=%s\n%s" % (rc, out[-2000:]))
    txt = ly.read_text(encoding="utf-8")
    # music21 writes work-title and movement-title -> drop the duplicate subtitle
    txt = re.sub(r'(title =\s*"([^"]*)"\s*\n)\s*subtitle =\s*"\2"\s*\n', r"\1", txt, count=1)
    if hide_empty and "RemoveEmptyStaves" not in txt:
        # must go into the top-level \layout that precedes the \score block
        txt = txt.replace("\\layout {",
                          "\\layout {\n    \\context { \\Staff \\RemoveEmptyStaves }", 1)
    if multirest:
        # print runs of whole-bar rests as one multi-measure rest with its count
        # musicxml2ly uses each voice as { \PartPOneVoiceOne } inside the score: compress it there
        txt = re.sub(r"\{\s*\\(Part\w*Voice\w*)\s*\}", r"{ \\compressMMRests \\\1 }", txt)
    ly.write_text(txt, encoding="utf-8")
    rc, out = run_hard([LILY_BIN / "lilypond.exe", "--pdf", "-o",
                        case_dir / "lilypond", ly], env=env, cwd=str(case_dir))
    if not (case_dir / "lilypond.pdf").exists():
        raise RuntimeError("lilypond failed rc=%s\n%s" % (rc, out[-3000:]))


GHOSTSCRIPT = LILY_BIN.parent / "libexec" / "gs.exe"


def redistill(case_dir: Path, force: bool = False) -> None:
    """Each engraving re-saved by Ghostscript (pdfwrite) as "<engraver>.redistilled.pdf": what a "print to
    PDF" driver or a download site does to a score -- fonts renamed and subset, text calls merged into one
    run per line, ligature codes mangled. tests/test_vecscore.py reads these as strictly as the originals."""
    if not GHOSTSCRIPT.exists():
        return
    for eng in ("musescore", "lilypond"):
        src, dst = case_dir / f"{eng}.pdf", case_dir / f"{eng}.redistilled.pdf"
        if src.exists() and (force or not dst.exists()):
            run_hard([GHOSTSCRIPT, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
                      f"-sOutputFile={dst}", src])


def pdf_info(pdf: Path):
    import pymupdf
    d = pymupdf.open(str(pdf))
    fonts = set()
    for pg in d:
        for f in pg.get_fonts(full=True):
            fonts.add(re.sub(r"^[A-Z]{6}\+", "", f[3]))
    info = {"pages": d.page_count, "fonts": sorted(fonts)}
    d.close()
    return info


def render_previews(names):
    import pymupdf
    pv = OUT_ROOT / "_previews"
    pv.mkdir(parents=True, exist_ok=True)
    for case, eng, page in names:
        pdf = OUT_ROOT / case / (eng + ".pdf")
        if not pdf.exists():
            continue
        d = pymupdf.open(str(pdf))
        pix = d[page].get_pixmap(dpi=110)
        out = pv / f"{case}__{eng}_p{page + 1}.png"
        pix.save(str(out))
        print("  preview", out)


# --------------------------------------------------------------------------
def build_case(name, spec, args):
    cdir = OUT_ROOT / name
    cdir.mkdir(parents=True, exist_ok=True)
    xml = cdir / "truth.musicxml"
    log = []
    if args.force or not xml.exists():
        sc = spec["build"]()
        sc.write("musicxml", fp=str(xml))
        if name in EXTEND_CASES:
            add_extenders(xml)
        log.append("truth.musicxml")
    hide = bool(spec.get("hide_empty"))
    errors = {}
    if not args.no_musescore:
        if args.force or not (cdir / "musescore.pdf").exists():
            try:
                engrave_musescore(cdir, hide, bool(spec.get("multirest")))
                log.append("musescore.pdf")
            except Exception as e:  # keep going
                errors["musescore"] = str(e)[:1500]
    if not args.no_lilypond:
        if args.force or not (cdir / "lilypond.pdf").exists():
            try:
                engrave_lilypond(cdir, hide, bool(spec.get("multirest")))
                log.append("lilypond.pdf")
            except Exception as e:
                errors["lilypond"] = str(e)[:1500]
    redistill(cdir, args.force)
    tj = cdir / "truth.json"
    if args.force or log or not tj.exists():
        truth = {"case": name, "source": spec["source"], "features": spec["features"],
                 "note_format": ["start_quarter", "duration_quarter", "midi_pitch",
                                 "lyric_verse1_or_empty"]}
        truth.update(extract_truth(xml))
        truth["pdfs"] = {p.name: pdf_info(p) for p in sorted(cdir.glob("*.pdf"))}
        if name in SUNG_ORDER:
            truth["sung_order"] = SUNG_ORDER[name]
        if errors:
            truth["engrave_errors"] = errors
        # put parts last for readability
        parts = truth.pop("parts")
        truth["parts"] = parts
        tj.write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
        log.append("truth.json")
    pdfs = json.loads(tj.read_text(encoding="utf-8"))["pdfs"]
    print(f"{name}: wrote {log or 'nothing (up to date)'}; pages "
          + ", ".join(f"{k}={v['pages']}" for k, v in pdfs.items())
          + (f"; ERRORS {list(errors)}" if errors else ""))
    for k, v in errors.items():
        print("   ", k, v.splitlines()[-5:])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild existing outputs")
    ap.add_argument("--only", nargs="*", help="case names (or prefixes) to build")
    ap.add_argument("--no-musescore", action="store_true")
    ap.add_argument("--no-lilypond", action="store_true")
    ap.add_argument("--previews", action="store_true",
                    help="render preview PNGs into _previews/")
    args = ap.parse_args()
    if not MUSESCORE.exists():
        print("MuseScore not found at", MUSESCORE, "- skipping it")
        args.no_musescore = True
    if not (LILY_BIN / "lilypond.exe").exists():
        print("LilyPond not found at", LILY_BIN, "- skipping it")
        args.no_lilypond = True
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, spec in CASES.items():
        if args.only and not any(name.startswith(o) or name == o for o in args.only):
            continue
        build_case(name, spec, args)
    if args.previews:
        render_previews([("12_five_part_lyrics", "musescore", 0),
                         ("11_closed_satb", "lilypond", 0),
                         ("14_hidden_empty_staves", "musescore", 1),
                         ("13_long_satb_multipage", "musescore", 2)])


if __name__ == "__main__":
    main()
