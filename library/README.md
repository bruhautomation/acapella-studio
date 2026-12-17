# Song library

The pieces behind **File > Song library...**: a short list of very simple songs, every one in
four-part harmony (Soprano, Alto, Tenor, Bass), so anyone can open one and start singing harmony.
Just the first verse (and chorus or refrain where there is one).

- Songs arranged for Acapella Studio by `tools/simple_songs.py`: Happy Birthday, Twinkle Twinkle,
  Row, Row, Row Your Boat (a four-voice round), Jingle Bells, We Wish You a Merry Christmas, Deck the
  Halls, O Christmas Tree, Up on the Housetop, Jolly Old Saint Nicholas, We Three Kings, Go Tell It on
  the Mountain, The Holly and the Ivy and I Saw Three Ships. The later tunes are read from
  public-domain lead sheets (OpenEWLD, the Nottingham Music Database, and a 1927 song book).
  The tunes are in the public domain, and so are these arrangements. The script holds each song as its
  tune, words and chords, and works out the alto, tenor and bass from the chords: they sing the words with
  the tune, move as little as they can, and stay in their ranges.
- Classic carols and hymns in plain four-part settings that are in the public domain: from the
  [Open Hymnal Project](https://openhymnal.org) (ids starting `oh-`; public domain in all their parts
  under United States copyright law) and from the [Mutopia Project](https://www.mutopiaproject.org)
  (Good King Wenceslas). Their folders also hold the engraved `score.pdf` and the edition's source.

`manifest.json` lists each piece: title, composer, arranger, editor, voicing, style, level, the source
and the licence. `pieces/<id>/parts.mid` is what the app imports: one track per voice, with the words on
the notes. Run `tools/simple_songs.py` after changing a song; `tests/test_library.py` checks every piece
imports cleanly as four voices.
