"""Vector score reader: born-digital sheet-music PDFs read from their own drawing instructions.

A PDF exported by MuseScore, Finale, Sibelius, Dorico or LilyPond is not a picture: every notehead, rest,
clef and accidental is a character in a music font at an exact position, staff lines / stems / beams /
barlines are exact vector strokes, and lyrics and part names are real text. Optical recognition
(Audiveris) renders all that to pixels and guesses it back -- which is where misread syllables and
rhythms come from. This package reads the instructions themselves:

    extract   page -> glyphs (with their font outlines), words, line segments, filled shapes, curves
    glyphs    which music symbol each glyph is, by *shape* (works for any font, even stripped subsets)
    layout    staves, systems, barlines -> measures
    notation  notes, chords, rests, durations, pitches, ties, voices, lyrics
    score     parts in time, written out as MusicXML / MIDI for the rest of the app

Scanned PDFs (no fonts or vectors) still go to Audiveris; see core/omr.py.
"""
