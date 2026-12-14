# Song library

The pieces behind **File > Song library...**: a cappella music that is out of copyright, in free
editions from the [Mutopia Project](https://www.mutopiaproject.org) and hymns from the
[Open Hymnal Project](https://openhymnal.org).

- `manifest.json` lists each piece: title, composer, arranger, the edition's editor, voicing, style,
  difficulty, the source page, the edition's licence, and how its parts were made and checked.
  Christmas, Advent and Epiphany pieces say so in their notes, so a search for the season finds them;
  Christmas hymns have the style "Carol".
- `pieces/<id>/parts.mid` is what the app imports: one track per voice, with the words on the notes,
  and repeats written out as sung.
  `score.pdf` is the edition's engraved score, and the `.ly` (Mutopia) or `.abc` (Open Hymnal) file is
  its source.
- `LICENSES/` holds the licence texts. Each edition is either in the public domain, or under Creative
  Commons Attribution (CC BY 3.0 / 4.0) or Attribution-ShareAlike (CC BY-SA 3.0 / 4.0).
  The `parts.mid` made from an edition is shared under the same licence as that edition.
  Attribution for CC editions: the editor named in the manifest, the Mutopia Project, and the source
  page.
- The Open Hymnal hymns (ids starting `oh-`) are only those the hymnal marks as public domain in all
  their parts (tune, setting, words and translation), under United States copyright law. Elsewhere,
  check a hymn's status before relying on it.

`tools/build_library.py` rebuilds this folder. It downloads each edition and makes the parts:

- Mutopia, from the LilyPond source, with a MIDI track per voice and the syllables kept;
- Mutopia editions with repeats, with the app's sheet-music reader, so that each verse lands on its pass;
- Open Hymnal hymns, from their ABC source (`tools/openhymnal.py`): four voices, verse 1's words on the
  soprano line, which the other voices sing where they move with it. The score has every verse.

It then imports the result the way the app does, and drops any piece that does not come in cleanly:
one melody line per voice, the expected parts, words on the notes, and no silent bars.
As a check, it also compares the notes with the edition's own MIDI file (for hymns: each voice's notes
in order, since the hymnal's MIDI plays an introduction and every verse, and its voices must agree bar
by bar). `tests/test_library.py` repeats the import checks offline (every piece with `pytest -m slow`).
