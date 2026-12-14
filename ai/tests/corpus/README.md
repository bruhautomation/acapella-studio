# Sheet-music PDF ground-truth corpus

Born-digital PDFs of known scores, engraved by real engravers, for testing the
optical/vector music-reading engine. Everything lives in
`ai/testdata/pdfcorpus/<case>/`:

| file | what |
|---|---|
| `truth.musicxml` | the score (written by music21; the single source of truth) |
| `truth.json` | ground truth extracted from `truth.musicxml` (format below) |
| `musescore.pdf` | engraved by MuseScore Studio 4.7.7 (`MuseScore4.exe -o`) |
| `lilypond.pdf` (+ `lilypond.ly`) | `musicxml2ly` + LilyPond 2.24.4 |
| `musescore_hide_empty.mss` | style override used for case 14 only |

`_previews/` holds a few rendered PNG pages for eyeballing.

## Cases

| case | parts | pages MuseScore / LilyPond | what it tests |
|---|---|---|---|
| `01_bach_bwv66_6_pickup` | S A T B | 1 / 1 | music21 corpus chorale; 4-staff open score, 1-beat pickup, F# minor, eighth beams, fermatas, no lyrics |
| `02_bach_bwv269_lyrics` | S A T B | 2 / 2 | corpus chorale; 3/4, G major, pickup, two verses of lyrics, hyphenated words |
| `03_bach_bwv347_lyrics` | S A T B | 2 / 2 | corpus chorale; A major, pickup, two verses of lyrics |
| `04_ties_dots` | 1 | 1 / 1 | ties across barlines and within bars, dotted and double-dotted notes, dotted-8th+16th |
| `05_beams_flags_rests` | 1 | 1 / 1 | beamed 8ths/16ths/32nds, isolated flags, whole/half/quarter/8th/16th/32nd/dotted rests, whole-bar rests in 4/4 and 3/4 |
| `06_accidentals_keysigs` | 1 | 1 / 1 | key sigs G, Bb, E, Ab, C (cancellation naturals); accidentals carried through the bar, cancelled by naturals; double sharp/flat |
| `07_clefs` | Treble, Tenor, Bass | 1 / 1 | treble, treble-8vb and bass clefs; mid-bar clef change (bar 5 beat 2) and clef changes at barlines |
| `08_triplets` | 1 | 1 / 1 | 8th, quarter and 16th triplets, triplet with a rest |
| `09_key_time_changes` | S, B | 1 / 1 | time sigs 4/4 3/4 6/8 2/4 2/2 and key changes F D Eb A C on two staves |
| `10_pickup_lyrics` | Melody | 1 / 1 | 3/4 with 1-beat pickup and short final bar, lyrics |
| `11_closed_satb` | "Soprano Alto", "Tenor Bass" | 1 / 1 | closed score: two voices per staff with stems up/down, lyrics under soprano |
| `12_five_part_lyrics` | S A T Bar B | 1 / 1 | 5-part a cappella, lyrics on all parts, hyphenated words, melismas with hyphens and with extender lines |
| `13_long_satb_multipage` | S A T B | 6 / 4 | 72 bars, lyrics on all parts, multi-page |
| `14_hidden_empty_staves` | S A T Bar B | 4 / 3 | long tacet stretches; empty staves hidden on some systems (MuseScore `hideEmptyStaves`, LilyPond `\RemoveEmptyStaves`; first system always full) |

Page counts are recorded per PDF in `truth.json` (`pdfs.<file>.pages`).

## truth.json

```jsonc
{
  "case": "...", "source": "...", "features": [...],
  "note_format": ["start_quarter", "duration_quarter", "midi_pitch", "lyric_verse1_or_empty"],
  "num_parts": 5, "part_names": [...], "num_measures": 8,
  "pickup_quarters": 1.0,          // length of the pickup bar, 0 if none
  "total_quarters": 32.0,
  "key_signatures": [[offset_q, sharps, "F major"], ...],   // from part 1
  "time_signatures": [[offset_q, "4/4"], ...],
  "pdfs": {"musescore.pdf": {"pages": 1, "fonts": [...]}, ...},
  "parts": [                       // in score order
    {"name": "Soprano", "id": "...",
     "clefs": [[offset_q, "G2", octave_change], ...],
     "notes": [[start_q, dur_q, midi, "syl"], ...],
     "voices": ["1", ...],         // voice of each note (closed score has "1"/"2")
     "syllabic": ["begin", ...],   // MusicXML syllabic of each lyric or null
     "lyrics_all_verses": [{"1": "Aus", "2": "in"}, ...]  // only if >1 verse
    }]
}
```

Rules: ties are merged into one note (`part.stripTies()`), grace notes are
excluded, offsets are quarter notes from the start of the piece (a pickup bar
counts its real length, so its first note starts at 0), chords give one entry per
pitch, entries are sorted by (start, voice, pitch descending). Lyric text is the
verse-1 syllable without hyphens; notes continuing a melisma have `""`.
Triplet values are rounded to 6 decimals.

## Rebuild

```powershell
cd ai
.venv\Scripts\python.exe tests\corpus\build_corpus.py               # only missing outputs
.venv\Scripts\python.exe tests\corpus\build_corpus.py --force       # everything
.venv\Scripts\python.exe tests\corpus\build_corpus.py --force --only 12 14 --previews
```

Options: `--no-musescore`, `--no-lilypond`, `--previews` (writes PNGs to
`_previews/`). Engraver paths default to `ai/vendor/engravers/...` and can be
overridden with the `MUSESCORE_EXE` and `LILYPOND_BIN` environment variables.
Every engraver call has a hard 110 s timeout and the process tree is killed if it
overruns. A whole `--force` build takes about 1–2 minutes.

Engravers (portable, under `ai/vendor/engravers/`):
* MuseScore Studio 4.7.7: `musescore4/MuseScore 4/bin/MuseScore4.exe` (MSI from
  GitHub releases unpacked with `msiexec /a ... TARGETDIR=...`)
* LilyPond 2.24.4: `lilypond/lilypond-2.24.4/bin/` (`lilypond.exe`, bundled
  `python.exe` + `musicxml2ly.py`)

## Inspecting PDFs

```powershell
.venv\Scripts\python.exe tests\corpus\inspect_pdf.py testdata\pdfcorpus\12_five_part_lyrics\*.pdf
```

This prints each embedded font, whether it has a ToUnicode CMap or glyph names
(`/Differences`), how many glyphs were drawn with it and its top code points, the
number of vector path drawings, and a verdict: FONT PDF (music symbols are font
glyphs) or PATH PDF.

* MuseScore: `Leland` (music, Type0/Identity-H TrueType with ToUnicode → SMuFL
  code points U+E000–U+F8FF, e.g. U+E0A4 black notehead), `Edwin-Roman/Italic`
  (text).
* LilyPond: `Emmentaler-20` (music, Type1/CFF, **no ToUnicode**; glyphs identified
  by glyph names in `/Encoding /Differences`, e.g. `noteheads.s2`, `clefs.G`,
  `accidentals.sharp`; time-signature digits map to ASCII), `C059-*` (text).
* Both draw staff lines, stems, barlines, beams, ties/slurs, hyphens and extender
  lines as vector paths, not glyphs.
