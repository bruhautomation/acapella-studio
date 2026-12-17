"""Build library/ (File > Song library) from free editions: the Mutopia Project and the Open Hymnal Project.

No longer how the shipped library is made: since December 2026 it holds only simple four-part songs, written by
tools/simple_songs.py (which keeps ten carols and hymns this script once fetched). Running this brings back the
old catalogue of some 360 pieces; use it only to fetch an edition, then list it in simple_songs.KEEP.

    .venv\\Scripts\\python.exe tools\\build_library.py [--cache DIR] [--only ID ...]

For each piece in CATALOGUE: download the edition (LilyPond source, engraved PDF, MIDI) from
mutopiaproject.org (cached in --cache), make its parts.mid, check it the way tests/test_library.py does,
and copy what passes into library/pieces/<id>/. manifest.json is rewritten from the pieces that pass; the
ones that do not are listed and left out.

Mutopia's own MIDI files do not import well as they are: LilyPond writes a track per staff (soprano and
alto together when they share one), keeps the words on separate tracks, and drops the hyphens. So parts.mid
is made one of two ways:

* "ly" (most pieces): the source engraved again by the bundled LilyPond with a MIDI track per voice and the
  hyphens kept, then each verse's syllables put on the notes of its voice (a voice printed without words
  sings the nearer voice's syllables where they start a note together);
* "pdf" / "pdf-reengrave" (pieces with repeats): the sheet-music reader (ai/core/omr.py) on the engraved
  score, which writes the repeats out as sung with each verse on its pass.

Either way the result is checked against the edition's own MIDI: the same notes at the same moments.

The Open Hymnal Project (openhymnal.org) adds its hymns -- every one that is in the public domain in all its
parts (tune, setting, words, translation) and written for four voices. Each is read from its ABC source by
tools/openhymnal.py (four voices, verse 1's words on the soprano line, which the others sing where they move
with it), and checked twice: its notes, in order, against the hymnal's own MIDI file (which plays an
introduction and every verse, holding fermatas, so the order is compared, not the timing), and its rhythm,
voice against voice (every voice ends together and draws its bar lines at the same moments).
Needs the network, LilyPond (ai/vendor/engravers, or LILYPOND_BIN) and the ai/ engine; the app does not.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="build-library-"))
os.environ["ACAPELLA_NO_AUDIO"] = "1"

import mido  # noqa: E402

from acapella.core.from_recording import AI_DIR, engine_python  # noqa: E402
from acapella.core.library import LIBRARY_DIR  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.midi.importer import load_midi, sounding_groups  # noqa: E402
from acapella.midi import grouping  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openhymnal  # noqa: E402

FTP = "https://www.mutopiaproject.org/ftp/"
OPENHYMNAL = "https://openhymnal.org/"
OPENHYMNAL_EDITOR = "Brian J. Dumont (Open Hymnal Project)"
#: The hymnal's seasons and topics -> the library's style (Christmas hymns are carols; the season is also in
#: the notes, so a search for "Christmas", "Advent" or "Epiphany" finds them).
SEASONS = {"CHRISTMAS": "Christmas", "ADVENT": "Advent", "EPIPHANY": "Epiphany", "EASTER": "Easter",
           "LENT": "Lent", "PALM SUNDAY": "Palm Sunday", "GOOD FRIDAY": "Good Friday",
           "GOOD THURSDAY": "Maundy Thursday", "PENTECOST": "Pentecost", "ASCENSION": "Ascension",
           "THANKSGIVING": "Thanksgiving", "REFORMATION": "Reformation", "TRANSFIGURATION": "Transfiguration",
           "TRINITY": "Trinity Sunday"}

LICENCES = {
    "Public domain": "PUBLIC-DOMAIN.txt",
    "CC BY 3.0": "CC-BY-3.0.txt",
    "CC BY 4.0": "CC-BY-4.0.txt",
    "CC BY-SA 3.0": "CC-BY-SA-3.0.txt",
    "CC BY-SA 4.0": "CC-BY-SA-4.0.txt",
}

#: path: the piece's folder under Mutopia's ftp area; stem: its files' common name (stem-a4.pdf, stem.ly,
#: stem.mid). Titles, composers and editors as the edition credits them.
SATB = ["Soprano", "Alto", "Tenor", "Bass"]
TTBB = ["Tenor 1", "Tenor 2", "Bass 1", "Bass 2"]
RETTINGHAUS = "Klaus Rettinghaus (Mutopia Project)"

#: route "ly" (default): the edition's LilyPond source -> a MIDI track per voice with its words.
#: route "pdf" / "pdf-reengrave": the sheet-music reader on the engraved score -- for editions with repeats,
#: which the reader writes out as sung with each verse on its pass (LilyPond's MIDI plays them once).
CATALOGUE: list[dict] = [
    # --- chorales and hymns
    dict(id="christ-lag-in-todesbanden", path="BachJS/BWV277/Bach_ChristLag", stem="Bach_ChristLag", route="pdf",
         title="Christ lag in Todesbanden (BWV 277)", composer="Johann Sebastian Bach", arranger="",
         editor="Tim Schellenberg (Mutopia Project)", names=SATB, voicing="SATB", style="Chorale",
         difficulty="Easy", language="German", licence="CC BY-SA 4.0"),
    dict(id="brich-an", path="BachJS/BWV248/Bach_BrichAn", stem="Bach_BrichAn", route="pdf",
         title="Brich an, o schönes Morgenlicht (Christmas Oratorio)", composer="Johann Sebastian Bach",
         editor="Joram Berger (Mutopia Project)", names=SATB, voicing="SATB", style="Chorale",
         difficulty="Easy", language="German", licence="CC BY-SA 4.0", notes="For Christmas."),
    dict(id="wise-thief", path="JohnsonD/wise-thief", stem="wise-thief", route="pdf-reengrave",
         title="The Wise Thief", composer="Daniel Johnson", arranger="",
         editor="Daniel Johnson (Mutopia Project)", names=["Soprano 1", "Soprano 2", "Alto"], voicing="SSA",
         style="Hymn", difficulty="Easy", language="English", licence="Public domain",
         notes="An Orthodox Holy Week hymn (traditional Slavonic text in English); the alto shares the "
               "upper voices' words."),
    # --- carols
    dict(id="es-ist-ein-ros", path="Anonymous/es_ist_ein_ros_entsprungen", stem="es_ist_ein_ros_entsprungen",
         title="Es ist ein Ros' entsprungen", composer="Michael Praetorius (harmonisation, 1609)",
         editor="Thomas Scharkowski (Mutopia Project)", names=SATB, voicing="SATB", style="Carol",
         difficulty="Easy", language="German", licence="Public domain", notes="For Christmas."),
    dict(id="good-king-wenceslas", path="Anonymous/GoodKingWenceslas", stem="GoodKingWenceslas", order=[1, 0, 2, 3],
         title="Good King Wenceslas", composer="Traditional (Piae Cantiones, 1582)",
         arranger="", editor="James Kilfiger (Mutopia Project)", names=SATB, voicing="SATB", style="Carol",
         difficulty="Easy", language="English", licence="Public domain",
         notes="For Christmas. Words by John Mason Neale; verse 1 of the carol."),
    dict(id="wiegenlied-der-hirten", path="BruchM/Wiegenlied", stem="Wiegenlied",
         title="Wiegenlied der Hirten", composer="Folk tune from Glatz (1842)", arranger="Max Bruch",
         editor=RETTINGHAUS, names=SATB, voicing="SATB", style="Carol", difficulty="Easy", language="German",
         licence="CC BY 4.0", notes="For Christmas."),
    dict(id="adeste-fideles", path="WadeJF/adeste", stem="adeste", title="Adeste Fideles",
         composer="John Francis Wade", editor="Matt Corks (Mutopia Project)", names=SATB, voicing="SATB",
         style="Carol", difficulty="Easy", language="Latin", licence="Public domain",
         notes="For Christmas. \"O Come, All Ye Faithful\" in its Latin words."),
    dict(id="vom-himmel-hoch-schreck", path="SchreckG/VomHimmelhoch", stem="VomHimmelhoch",
         title="Vom Himmel hoch, da komm ich her", composer="Martin Luther", arranger="Gustav Schreck",
         editor=RETTINGHAUS, names=SATB, voicing="SATB", style="Carol", difficulty="Easy", language="German",
         licence="CC BY 4.0", notes="For Christmas. \"From Heaven Above to Earth I Come\"."),
    dict(id="uxbridge", path="ArneT/Uxbridge", stem="Uxbridge", route="pdf-reengrave",
         title="Hymn of Eve (Uxbridge)", composer="Thomas Arne", editor="Peter Chubb (Mutopia Project)",
         names=SATB, voicing="SATB", style="Hymn", difficulty="Easy", language="English",
         licence="Public domain"),
    dict(id="ive-found-a-friend", path="SullivanA/Constance_28_2", stem="Constance_28_2",
         title="I've Found a Friend (Constance)", composer="Arthur Sullivan", editor="Ian Matthews (Mutopia Project)",
         names=SATB, voicing="SATB", style="Hymn", difficulty="Easy", language="English",
         licence="Public domain"),
    # --- spiritual
    dict(id="its-me-oh-lord", path="Traditional/its_me_oh_Lord", stem="its_me_oh_Lord",
         title="It's Me, O Lord (Standin' in the Need of Prayer)", composer="Traditional spiritual",
         arranger="Simone Brun", editor="Simone Brun (Mutopia Project)", names=SATB, voicing="SATB",
         style="Spiritual", difficulty="Easy", language="English", licence="Public domain"),
    # --- madrigals and lute songs
    dict(id="come-again", path="DowlandJ/ALS17/ComeAgain", stem="ComeAgain", route="pdf-reengrave",
         title="Come Again, Sweet Love Doth Now Invite", composer="John Dowland",
         editor="Peter Chubb (Mutopia Project)", names=SATB, voicing="SATB", style="Madrigal",
         difficulty="Medium", language="English", licence="Public domain"),
    # Dropped on every build so far: the reader misreads its second page (silent bars, notes that do not
    # match the edition's MIDI). Kept here so it comes in as soon as the reader handles it.
    dict(id="unquiet-thoughts", path="DowlandJ/ALS1/UnquietThoughts", stem="UnquietThoughts",
         route="pdf-reengrave", title="Unquiet Thoughts", composer="John Dowland",
         editor="Peter Chubb (Mutopia Project)", names=SATB, voicing="SATB", style="Madrigal",
         difficulty="Medium", language="English", licence="Public domain", min_agreement=0.95),
    dict(id="silver-swan", path="GibbonsO/SilverSwan", stem="SilverSwan", title="The Silver Swan",
         composer="Orlando Gibbons", editor="Peter Chubb (Mutopia Project)",
         names=["Soprano", "Alto 1", "Alto 2", "Tenor", "Bass"], voicing="SAATB", style="Madrigal",
         difficulty="Medium", language="English", licence="Public domain"),
    dict(id="al-mormorar", path="GastoldiG/Al_mormorar", stem="Al_mormorar",
         title="Al mormorar de' liquidi cristalli", composer="Giovanni Giacomo Gastoldi",
         editor="Björn Sothmann (Mutopia Project)",
         names=["Soprano 1", "Soprano 2", "Alto 1", "Alto 2", "Tenor", "Bass"], voicing="SSAATB",
         style="Madrigal", difficulty="Hard", language="Italian", licence="CC BY-SA 3.0"),
    dict(id="dolcissima-mia-vita", path="GesualdoC/Dolcissima_mia_vita", stem="Dolcissima_mia_vita",
         title="Dolcissima mia vita", composer="Carlo Gesualdo", editor="Björn Sothmann (Mutopia Project)",
         names=["Soprano 1", "Soprano 2", "Alto", "Tenor", "Bass"], voicing="SSATB", style="Madrigal",
         difficulty="Hard", language="Italian", licence="CC BY-SA 3.0"),
    dict(id="solo-e-pensoso", path="MarenzioL/Solo_e_pensoso", stem="Solo_e_pensoso", title="Solo e pensoso",
         composer="Luca Marenzio", editor="Björn Sothmann (Mutopia Project)",
         names=["Soprano", "Alto", "Tenor 1", "Tenor 2", "Bass"], voicing="SATTB", style="Madrigal",
         difficulty="Hard", language="Italian", licence="CC BY-SA 3.0"),
    dict(id="chant-des-oyseaux", path="JanequinC/Oyseaux-Endfassung", stem="Oyseaux-Endfassung",
         title="Le Chant des Oyseaux", composer="Clément Janequin", editor="Till Rettig (Mutopia Project)",
         names=SATB, voicing="SATB", style="Chanson", difficulty="Hard", language="French",
         licence="Public domain", notes="A long, fast patter piece full of birdsong syllables."),
    dict(id="fairest-isle", path="PurcellH/FairestIsle", stem="FairestIsle", title="Fairest Isle (King Arthur)",
         composer="Henry Purcell", arranger="S.W.", editor="Sebastian Brosig (Mutopia Project)",
         names=SATB, voicing="SATB", style="Part-song", difficulty="Easy", language="English",
         licence="Public domain"),
    # --- motets
    dict(id="o-nata-lux", path="TallisT/tallis", zip="tallis-lys.zip", ly="tallis.ly",
         pdf="tallis-a4-pdfs.zip/tallis-a4.pdf", mid="tallis-mids.zip/tallis.mid",
         title="O nata lux de lumine", composer="Thomas Tallis", editor="David Wake (Mutopia Project)",
         names=["Soprano", "Alto", "Tenor 1", "Tenor 2", "Bass"], voicing="SATTB", style="Motet",
         difficulty="Medium", language="Latin", licence="Public domain"),
    dict(id="caligaverunt", path="NaujalisJ/O7/naujalis-caligaverunt", stem="naujalis-caligaverunt",
         title="Caligaverunt oculi mei", composer="Juozas Naujalis", editor="Daniel Johnson (Mutopia Project)",
         names=SATB, voicing="SATB", style="Motet", difficulty="Medium", language="Latin",
         licence="Public domain"),
    dict(id="popule-meus", path="NaujalisJ/O7/naujalis-popule-meus", stem="naujalis-popule-meus",
         title="Popule meus", composer="Juozas Naujalis", editor="Daniel Johnson (Mutopia Project)",
         names=SATB, voicing="SATB", style="Motet", difficulty="Medium", language="Latin",
         licence="Public domain"),
    dict(id="spiritus-domini", path="BachJS/BWV878/spiritus_domini_bach", stem="spiritus_domini_bach",
         title="Spiritus Domini (fugue, BWV 878)", composer="Johann Sebastian Bach",
         arranger="Adolphe F. Wouters; SATB by Kris Van Bruwaene", editor="Kris Van Bruwaene (Mutopia Project)",
         names=SATB, voicing="SATB", style="Motet", difficulty="Hard", language="Latin",
         licence="CC BY-SA 3.0", notes="A keyboard fugue from the Well-Tempered Clavier set to words."),
    dict(id="ave-verum-corpus-ttbb", path="MozartWA/AveverumM", stem="AveverumM", title="Ave verum corpus",
         composer="Wolfgang Amadeus Mozart", arranger="Carl Reinecke (for men's choir)", editor=RETTINGHAUS,
         names=TTBB, voicing="TTBB", style="Motet", difficulty="Medium", language="Latin", licence="CC BY 4.0"),
    # --- part-songs
    dict(id="there-is-sweet-music", path="ElgarE/there-is-sweet-music", zip="there-is-sweet-music-lys.zip",
         ly="Elgar-skupna-glasba.ly",
         part_files=[f"Elgar-{p}.ly" for p in ("S1", "S2", "A1", "A2", "T1", "T2", "B1", "B2")],
         pdf="there-is-sweet-music-a4-pdfs.zip/Elgar-skupna-glasba-a4.pdf",
         mid="there-is-sweet-music-mids.zip/Elgar-skupna-glasba.mid", one_line={"7": "lower"},
         title="There Is Sweet Music (Op. 53 No. 1)", composer="Edward Elgar",
         editor="Mojca Bozic (Mutopia Project)",
         names=["Soprano 1", "Soprano 2", "Alto 1", "Alto 2", "Tenor 1", "Tenor 2", "Bass 1", "Bass 2"],
         voicing="SSAATTBB", style="Part-song", difficulty="Hard", language="English", licence="Public domain",
         notes="Words by Tennyson. Women's and men's choirs sing in different keys. Bass 2 sings the lower "
               "note where it doubles itself at the octave."),
    dict(id="grablied", path="CorneliusP/O9/GrabliedM", stem="GrabliedM", title="Grablied",
         composer="Peter Cornelius", arranger="after Schubert's \"Der Tod und das Mädchen\"", editor=RETTINGHAUS,
         names=TTBB, voicing="TTBB", style="Part-song", difficulty="Medium", language="German",
         licence="CC BY 4.0"),
    dict(id="ich-halte-ihr-die-augen-zu", path="VolkmannR/O30/AugenhaltenM", stem="AugenhaltenM",
         title="Ich halte ihr die Augen zu", composer="Robert Volkmann", editor=RETTINGHAUS, names=TTBB,
         voicing="TTBB", style="Part-song", difficulty="Medium", language="German", licence="CC BY 4.0",
         notes="Words by Heinrich Heine."),
    # --- folk songs
    dict(id="heidenroeslein", path="WernerH/Heidenroeslein", stem="Heidenroeslein", title="Heidenröslein",
         composer="Heinrich Werner", arranger="Engelbert Humperdinck", editor=RETTINGHAUS, names=SATB,
         voicing="SATB", style="Folk song", difficulty="Easy", language="German", licence="CC BY 4.0",
         notes="Words by Goethe."),
    dict(id="sandmaennchen", path="RudorffE/SandmannM", stem="SandmannM", title="Sandmännchen",
         composer="Folk tune (Zuccalmaglio, 1840)", arranger="Ernst Rudorff", editor=RETTINGHAUS, names=TTBB,
         voicing="TTBB", style="Folk song", difficulty="Easy", language="German", licence="CC BY 4.0"),
    dict(id="aennchen-von-tharau", path="SilcherF/Tharau", stem="Tharau", title="Ännchen von Tharau",
         composer="Friedrich Silcher", arranger="Ernst Eduard Taubert", editor=RETTINGHAUS, names=SATB,
         voicing="SATB", style="Folk song", difficulty="Easy", language="German", licence="CC BY 4.0"),
    dict(id="der-gute-kamerad", path="SuterH/DerguteKamerad", stem="DerguteKamerad", title="Der gute Kamerad",
         composer="Folk tune (Friedrich Silcher)", arranger="Hermann Suter", editor=RETTINGHAUS, names=SATB,
         voicing="SATB", style="Folk song", difficulty="Easy", language="German", licence="CC BY 4.0",
         notes="Words by Ludwig Uhland."),
    dict(id="last-rose-of-summer", path="NeithardtA/O141/03-TheLastRoseOfSummer", stem="03-TheLastRoseOfSummer",
         title="Des Sommers letzte Rose (The Last Rose of Summer)", composer="Irish air",
         arranger="August Neithardt", editor=RETTINGHAUS, names=SATB, voicing="SATB", style="Folk song",
         difficulty="Easy", language="German", licence="Public domain", notes="Words after Thomas Moore."),
    dict(id="rule-britannia", path="NeithardtA/O141/04-RuleBritannia", stem="04-RuleBritannia",
         title="Rule, Britannia!", composer="Thomas Arne", arranger="August Neithardt", editor=RETTINGHAUS,
         names=SATB, voicing="SATB", style="Folk song", difficulty="Easy", language="German",
         licence="Public domain", notes="Sung in German, after James Thomson's words."),
]

ROLE_LETTER = {"SOPRANO": "S", "ALTO": "A", "TENOR": "T", "BARITONE": "B", "BASS": "B", "LEAD": "T"}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(url, timeout=60).read()
        dest.write_bytes(data)
    return dest


def fetch_file(base: str, name: str, dest: Path) -> Path:
    """A file of the edition; "archive.zip/member" takes one file out of a zipped set (Mutopia zips the
    files of multi-file editions)."""
    if ".zip/" not in name:
        return fetch(base + name, dest)
    archive, member = name.split(".zip/", 1)
    zipped = fetch(base + archive + ".zip", dest.parent / (archive + ".zip"))
    if not dest.exists():
        import zipfile
        with zipfile.ZipFile(zipped) as z:
            inner = next(n for n in z.namelist() if n.endswith("/" + member) or n == member)
            dest.write_bytes(z.read(inner))
    return dest


def read_pdf(pdf: Path, out: Path, printed: bool = False) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if printed:
        env["ACAPELLA_REPEATS"] = "printed"
    run = subprocess.run([str(engine_python()), "-m", "core.omr", str(pdf), "-o", str(out)], cwd=str(AI_DIR),
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env)
    if run.returncode != 0:
        raise RuntimeError(run.stdout[-800:] + run.stderr[-800:])
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


def note_events(path: Path) -> set[tuple[float, int]]:
    """Every (beat, pitch) a note starts on, counted from the first note: tracks merged, so two voices on one
    pitch count once (an edition's own MIDI puts voices that share a staff on one track, where a unison is a
    single note)."""
    m = mido.MidiFile(str(path))
    starts = [(tick, msg.note) for t in m.tracks for tick, msg in _abs(t)
              if msg.type == "note_on" and msg.velocity > 0]
    if not starts:
        return set()
    first = min(tick for tick, _ in starts)
    return {(round((tick - first) / m.ticks_per_beat * 48) / 48, p) for tick, p in starts}


def agreement(ours: Path, ref_mid: Path) -> float:
    """How far our notes agree with the edition's own MIDI, in pitch and in time: the share of note starts
    the two have in common. 1.0 = the same notes at the same moments."""
    a, b = note_events(ours), note_events(ref_mid)
    return len(a & b) / max(len(a), len(b), 1)


LILY_BIN = Path(os.environ.get("LILYPOND_BIN", AI_DIR / "vendor" / "engravers" / "lilypond" / "lilypond-2.24.4" / "bin"))
BS = "\\"
#: Added to the edition's \midi block: a MIDI track per Voice (LilyPond's default is one per Staff, which
#: puts soprano and alto in one track whenever they share a staff).
VOICE_TRACKS = (BS + 'context { ' + BS + 'Staff ' + BS + 'remove "Staff_performer" } ' + BS + 'context { '
                + BS + 'Voice ' + BS + 'consists "Staff_performer" } ')
#: LilyPond's MIDI leaves out the hyphens between syllables; this puts a trailing "-" on every syllable that
#: continues its word (the app's convention, so the AI singer can rebuild the words).
HYPHENS = r"""
#(define (acap-hyphenate m)
   (if (and (eq? (ly:music-property m 'name) 'LyricEvent)
            (string? (ly:music-property m 'text))
            (any (lambda (a) (eq? (ly:music-property a 'name) 'HyphenEvent))
                 (ly:music-property m 'articulations)))
       (ly:music-set-property! m 'text (string-append (ly:music-property m 'text) "-")))
   m)
#(set! toplevel-music-functions
       (cons (lambda (music . rest) (music-map acap-hyphenate music)) toplevel-music-functions))
"""


def run_lilypond(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    exe = LILY_BIN / ("lilypond.exe" if sys.platform == "win32" else "lilypond")
    return subprocess.run([str(exe), *args], cwd=str(cwd), capture_output=True, timeout=110)


def engrave_voices(ly: Path, work: Path) -> Path:
    """The edition's source -> MIDI with a track per voice and its syllables (hyphens kept), by the bundled
    LilyPond (after convert-ly brings an old source up to date)."""
    work.mkdir(parents=True, exist_ok=True)
    for f in list(ly.parent.glob("*.ly")) + list(ly.parent.glob("*.ily")):
        shutil.copy2(f, work / f.name)
    py = LILY_BIN / ("python.exe" if sys.platform == "win32" else "python3")
    for f in list(work.glob("*.ly")) + list(work.glob("*.ily")):
        if not f.name.startswith("_"):
            subprocess.run([str(py), str(LILY_BIN / "convert-ly.py"), "-e", f.name], cwd=str(work),
                           capture_output=True, timeout=60)
    text = (work / ly.name).read_text(encoding="utf-8", errors="replace")
    for opener in (BS + "midi {", BS + "midi{"):
        if opener in text:
            text = text.replace(opener, BS + "midi { " + VOICE_TRACKS, 1)
            break
    else:
        raise RuntimeError("the source has no \\midi block")
    (work / "_voices.ly").write_text(HYPHENS + text, encoding="utf-8")
    out = work / "_voices.mid"
    out.unlink(missing_ok=True)
    run = run_lilypond(["-dno-print-pages", "-o", "_voices", "_voices.ly"], work)
    if not out.exists():
        raise RuntimeError("LilyPond failed: " + run.stderr.decode("utf-8", "replace")[-400:])
    return out


def engrave_part_files(lys: list[Path], work: Path) -> Path:
    """An edition whose full score carries no words but whose part files do (Elgar): engrave each part and
    put their tracks together in one MIDI, in score order."""
    merged = None
    for i, ly in enumerate(lys):
        mid = mido.MidiFile(str(engrave_voices(ly, work / f"part{i + 1}")))
        if merged is None:
            merged = mido.MidiFile(type=1, ticks_per_beat=mid.ticks_per_beat)
        if mid.ticks_per_beat != merged.ticks_per_beat:
            raise RuntimeError("the part files differ in resolution")
        merged.tracks.extend(mid.tracks)
    out = work / "_parts.mid"
    merged.save(str(out))
    return out


def _abs(track) -> list[tuple[int, object]]:
    tick, out = 0, []
    for msg in track:
        tick += msg.time
        out.append((tick, msg))
    return out


def _one_line(notes: list, keep: str) -> list:
    """Octave doublings in one voice (Elgar's second basses: <des, des'>) -> the lower (or upper) note, so the
    part stays one sung line. Only for voices the catalogue names."""
    starts: dict[int, list[int]] = {}
    for tk, x in notes:
        if x.type == "note_on" and x.velocity:
            starts.setdefault(tk, []).append(x.note)
    drop = {(tk, p) for tk, ps in starts.items() if len(ps) > 1
            for p in ps if p != (min(ps) if keep == "lower" else max(ps))}
    out, sounding = [], set()
    for tk, x in notes:
        if x.type == "note_on" and x.velocity:
            if (tk, x.note) in drop:
                sounding.add(x.note)
                continue
        elif x.note in sounding:          # the note_off of a dropped note
            sounding.discard(x.note)
            continue
        out.append((tk, x))
    return out


#: Typographic marks a MIDI lyric cannot carry in Latin-1, the encoding the app reads MIDI text in.
PLAIN = str.maketrans({"„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'",
                       "’": "'", "–": "-", "—": "-", "…": "...", " ": " ",
                       "‿": " "})


def syllable(text: str) -> str:
    """A MIDI lyric as the app reads it. LilyPond writes UTF-8 bytes (which mido hands over as Latin-1
    characters: "RÃ¶s-"); the app and its sheet-music reader use Latin-1 ("Rös-")."""
    try:
        text = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass                      # already Latin-1 text
    text = text.translate(PLAIN).strip()
    return "".join(c for c in text if ord(c) < 256)


def voices_to_parts(src: Path, dest: Path, names: list[str], pickup_beats: float,
                    one_line: dict[int, str] | None = None, own_track: bool = False,
                    order: list[int] | None = None) -> None:
    """LilyPond's per-voice MIDI -> the parts.mid the app imports: one named track per voice, each note
    carrying its syllable. A verse's lyric track goes to the voice whose notes it falls on (verse 1 only:
    the library writes strophic songs out once); a voice printed without words (alto/tenor/bass under a
    hymn's soprano line) sings the syllable of the voice above it wherever they start a note together.
    A pickup is padded to a full bar 0, as the sheet-music reader does, so bar 1 starts on a barline."""
    m = mido.MidiFile(str(src))
    tpb = m.ticks_per_beat
    meta, voices, lyric_tracks = [], [], []
    for t in m.tracks:
        ev = _abs(t)
        notes = [(tk, x) for tk, x in ev if x.type in ("note_on", "note_off")]
        lyrics = [(tk, syllable(x.text)) for tk, x in ev
                  if x.type == "lyrics" and x.text.strip() not in ("", "_")]
        if not voices:      # tempo, metre and key from the first file only (parts engraved apart repeat them)
            meta += [(tk, x) for tk, x in ev
                     if x.is_meta and x.type in ("set_tempo", "time_signature", "key_signature")]
        elif not any(x.type == "note_on" for _, x in notes) and not lyrics:
            continue
        if any(x.type == "note_on" and x.velocity for _, x in notes):
            voices.append(notes)
            if lyrics:      # words already on the voice's own track (the sheet-music reader's parts.mid)
                lyric_tracks.append((len(voices) - 1, lyrics))
        elif lyrics:
            lyric_tracks.append((len(voices) - 1, lyrics))   # with the voice it follows in the file
    if len(voices) != len(names):
        raise RuntimeError(f"{len(voices)} voices in the MIDI, expected {len(names)}")
    if order:           # the source declares its voices in another order than top to bottom
        pos = {old: new for new, old in enumerate(order)}
        voices = [voices[i] for i in order]
        lyric_tracks = [(pos.get(after, after), lyr) for after, lyr in lyric_tracks]
    for i, keep in (one_line or {}).items():
        voices[i] = _one_line(voices[i], keep)
    onsets =[{tk for tk, x in v if x.type == "note_on" and x.velocity} for v in voices]
    words: list[dict[int, str] | None] = [None] * len(voices)
    for after, lyr in lyric_tracks:
        if own_track and words[after] is None:
            words[after] = dict(lyr)
            continue
        hits = [sum(1 for tk, _ in lyr if tk in o) for o in onsets]
        # the voice it falls on; among equals (voices in the same rhythm), the one it is printed after. A
        # later verse of a voice that has its words already is left out (verse 1 only).
        best = max(range(len(voices)), key=lambda i: (hits[i], i == after, -i))
        if hits[best] >= 0.8 * len(lyr) and words[best] is None:
            words[best] = dict(lyr)
    owners = [i for i, w in enumerate(words) if w]
    if not owners:
        raise RuntimeError("no words in the source")
    for i in range(len(voices)):
        own = dict(words[i] or {})
        span = (min(own), max(own)) if own else None
        for donor in sorted((j for j in owners if j != i), key=lambda j: (abs(j - i), j)):
            for tk, s in words[donor].items():
                # outside the stretch where this voice has words of its own, it sings the nearer voice's
                if tk in onsets[i] and tk not in own and not (span and span[0] <= tk <= span[1]):
                    own[tk] = s
        words[i] = own
    sig = next((x for _, x in sorted(meta, key=lambda e: e[0]) if x.type == "time_signature"), None)
    bar = (sig.numerator * 4 / sig.denominator) if sig else 4.0
    pad = int(round((bar - pickup_beats) * tpb)) if pickup_beats > 0 else 0
    out = mido.MidiFile(type=1, ticks_per_beat=tpb)

    def track(events, name=None):
        t = mido.MidiTrack()
        if name:
            t.append(mido.MetaMessage("track_name", name=name, time=0))
        last = 0
        for tk, msg, _order in sorted(events, key=lambda e: (e[0], e[2])):
            t.append(msg.copy(time=tk - last))
            last = tk
        out.tracks.append(t)

    track([(tk + (pad if tk else 0), x, 0) for tk, x in meta], "Conductor")
    for i, (v, name) in enumerate(zip(voices, names)):
        ch = i if i < 9 else i + 1
        evs = []
        for tk, x in v:
            order = 0 if x.type == "note_off" or not x.velocity else 2
            evs.append((tk + pad, x.copy(channel=ch), order))
        for tk, s in words[i].items():
            evs.append((tk + pad, mido.MetaMessage("lyrics", text=s), 1))
        track(evs, name)
    out.save(str(dest))


def pickup_of(ly_text: str) -> float:
    """The pickup's length in quarter-note beats, from the first \\partial in the source (0 without one)."""
    import re
    m = re.search(r"\\partial\s+(\d+)(\.*)(?:\s*\*\s*(\d+)(?:/(\d+))?)?", ly_text)
    if not m:
        return 0.0
    beats = 4.0 / int(m.group(1))
    beats *= 2 - 0.5 ** len(m.group(2))
    if m.group(3):
        beats *= int(m.group(3)) / int(m.group(4) or 1)
    return beats


def check(midi: Path, parts: int) -> tuple[list[str], str, int, list[str]]:
    """Import as the app does (the tracks the import screen proposes); return (problems, voicing, bars, part
    names)."""
    problems: list[str] = []
    imported = load_midi(midi)
    plans = grouping.propose(imported)
    if len(plans) != parts:
        problems.append(f"{len(plans)} tracks, expected {parts} parts")
    if any(len(pl.sources) != 1 or pl.sources[0][1] != 1 for pl in plans):
        problems.append("the import would split or merge a voice")
    studio = Studio(Session.new("Library"))
    studio.import_midi(midi, plans, apply_presets=False)
    score = studio.project.score
    notes, letters, names = [], [], []
    for part in score.parts:
        ns = sorted(part.notes, key=lambda n: n.start_beat)
        names.append(part.name)
        letters.append(ROLE_LETTER.get(part.role.name, "?") if part.role else "?")
        if not ns:
            problems.append(f"{part.name} is empty")
            continue
        if sounding_groups(ns):
            problems.append(f"{part.name} has chords")
        if sum(1 for n in ns if n.lyric) < 0.2 * len(ns):
            problems.append(f"{part.name} has few words")
        notes += ns
    spans = sorted((n.start_beat, n.end_beat) for n in notes)
    reach = spans[0][0] if spans else 0.0
    for start, end in spans:
        if start - reach >= 4.0 - 1e-6:
            problems.append(f"{start - reach:g} silent beats at beat {reach:g}")
        reach = max(reach, end)
    bars = len(score.tempo_map.bars_between(0.0, reach)) if hasattr(score.tempo_map, "bars_between") else 0
    return problems, "".join(letters), bars, names


def bars_of(midi: Path) -> int:
    """Bars from the start to the last note's end, following the time-signature changes."""
    m = mido.MidiFile(str(midi))
    sigs, end = [], 0
    for t in m.tracks:
        for tk, x in _abs(t):
            if x.type == "time_signature":
                sigs.append((tk, x.numerator * 4 / x.denominator * m.ticks_per_beat))
            elif x.type == "note_off" or (x.type == "note_on" and not x.velocity):
                end = max(end, tk)
    sigs = sorted(sigs) or [(0, 4.0 * m.ticks_per_beat)]
    bars, tick, i = 0, 0.0, 0
    while tick < end - 1:
        while i + 1 < len(sigs) and sigs[i + 1][0] <= tick + 1:
            i += 1
        tick += sigs[i][1]
        bars += 1
    return bars


def prepare(item: dict, work: Path) -> tuple[Path, Path, dict]:
    """Download the edition and make its parts.mid. Returns (parts.mid, the MIDI to compare with Mutopia's,
    facts for the manifest)."""
    if item.get("source") == "openhymnal":
        return prepare_openhymnal(item, work)
    base = FTP + item["path"].rstrip("/") + "/"
    src_dir = work / "src"
    if item.get("zip"):
        archive = fetch(base + item["zip"], work / item["zip"])
        if not src_dir.exists():
            shutil.unpack_archive(str(archive), str(src_dir))
    else:
        fetch(base + item["stem"] + ".ly", src_dir / (item["stem"] + ".ly"))
    ly = next(src_dir.rglob(item.get("ly") or item["stem"] + ".ly"))
    route = item.get("route", "ly")
    names = item["names"]
    facts: dict = {"edition_source": ly}
    if route == "ly":
        if item.get("part_files"):
            voices = engrave_part_files([next(src_dir.rglob(f)) for f in item["part_files"]], work / "ly")
        else:
            voices = engrave_voices(ly, work / "ly")
        pickup = pickup_of(ly.read_text(encoding="utf-8", errors="replace"))
        parts = work / "parts.mid"
        voices_to_parts(voices, parts, names, pickup, order=item.get("order"),
                        one_line={int(k): v for k, v in item.get("one_line", {}).items()})
        sig = 4.0
        for t in mido.MidiFile(str(parts)).tracks:
            for x in t:
                if x.type == "time_signature":
                    sig = x.numerator * 4 / x.denominator
                    break
        facts.update(bars=bars_of(parts) - (1 if pickup else 0), bar_one_beat=sig if pickup else 0.0, sung="")
        return parts, parts, facts
    # route "pdf": the sheet-music reader on the engraved score (repeats written out as sung, a verse per
    # pass), from Mutopia's PDF or ("pdf-reengrave") from the source engraved again by the bundled LilyPond
    if route == "pdf-reengrave":
        eng = work / "engraved"
        eng.mkdir(parents=True, exist_ok=True)
        for f in list(ly.parent.glob("*.ly")) + list(ly.parent.glob("*.ily")):
            shutil.copy2(f, eng / f.name)
        py = LILY_BIN / ("python.exe" if sys.platform == "win32" else "python3")
        for f in eng.glob("*.ly"):
            subprocess.run([str(py), str(LILY_BIN / "convert-ly.py"), "-e", f.name], cwd=str(eng),
                           capture_output=True, timeout=60)
        run_lilypond(["-o", "engraved", ly.name], eng)
        pdf = eng / "engraved.pdf"
    else:
        pdf = work / "score.pdf"
    result = read_pdf(pdf, work / "read")
    printed = read_pdf(pdf, work / "read_printed", printed=True)
    parts = work / "parts.mid"
    voices_to_parts(work / "read" / result["midi"], parts, names, 0.0, own_track=True)
    facts.update(bars=int(result.get("measures") or 0), bar_one_beat=float(result.get("bar_one_beat") or 0.0),
                 sung=" ".join(w for w in result.get("warnings") or [] if "written out as sung" in w))
    return parts, work / "read_printed" / printed["midi"], facts


def openhymnal_catalogue(cache: Path) -> list[dict]:
    """Every hymn of the Open Hymnal's current edition that is in the public domain in all its parts and
    written for four voices, as catalogue entries (the voices are checked when each is built)."""
    import re
    import zipfile
    index = urllib.request.urlopen(OPENHYMNAL, timeout=60).read().decode("latin-1")
    name = re.search(r'href="(OpenHymnal[\d.]+-abc\.zip)"', index).group(1)
    archive = fetch(OPENHYMNAL + name, cache / "openhymnal" / name)
    items: list[dict] = []
    titles: dict[str, int] = {}
    with zipfile.ZipFile(archive) as z:
        for member in sorted(n for n in z.namelist() if n.endswith(".abc")):
            text = z.read(member).decode("latin-1")
            stem = Path(member).name[:-4]
            file = re.sub(r"^\d+\.", "", stem)
            meta = {k: v.strip() for k, v in re.findall(r"^%OH([A-Z]+) (.*)$", text, re.M)}
            credits = " ".join(re.findall(r"^C:(.*)$", text, re.M))
            if "public domain" not in credits.lower() or re.search(r"used by permission|all rights|©",
                                                                   credits, re.I):
                continue
            if len(re.findall(r"^V:\s*\S+", text, re.M)) != 4:
                continue
            title = re.search(r"^T:\s*(.*)$", text, re.M).group(1).strip()
            titles[title] = titles.get(title, 0) + 1
            category = meta.get("CATEGORY", "").upper()
            season = SEASONS.get(category, "")
            words = _person(meta.get("AUTHOR", ""))
            translator = _person(meta.get("TRANSLATOR", ""))
            tune = file.split("-")[1].replace("_", " ") if "-" in file else ""
            notes = " ".join(x for x in (
                f"For {season}." if season else (f"{category.title()}." if category else ""),
                f"Words: {words}." if words else "", f"Translated by {translator}." if translator else "",
                f"Tune: {tune}." if tune else "", "Verse 1 of the hymn; the score has every verse.") if x)
            complexity = int(re.sub(r"\D", "", meta.get("COMPLEXITY", "1")) or 1)
            items.append(dict(
                source="openhymnal", file=file, abc=member, archive=str(archive),
                id="oh-" + re.sub(r"[^a-z0-9]+", "-", file.lower()).strip("-")[:60],
                title=title, tune=tune, composer=_composer(meta.get("COMPOSER", "")),
                arranger=_person(meta.get("ARRANGER", "")), editor=OPENHYMNAL_EDITOR, names=SATB,
                voicing="SATB", style="Carol" if category == "CHRISTMAS" else "Hymn",
                difficulty={1: "Easy", 2: "Medium"}.get(complexity, "Hard"), language="English",
                licence="Public domain", notes=notes, min_agreement=0.95))
    ids: dict[str, int] = {}
    for item in items:                  # one hymn text set to two tunes: the tune tells them apart
        if titles[item["title"]] > 1 and item["tune"]:
            item["title"] = f"{item['title']} ({item['tune']})"
        ids[item["id"]] = ids.get(item["id"], 0) + 1
        if ids[item["id"]] > 1:         # two long file names alike in their first 60 characters
            item["id"] += f"-{ids[item['id']]}"
    seen: dict[str, int] = {}
    for item in items:                  # the same text and tune name in two settings
        seen[item["title"]] = seen.get(item["title"], 0) + 1
        if seen[item["title"]] > 1:
            item["title"] += f" (setting {seen[item['title']]})"
    return items


def _composer(text: str) -> str:
    """The hymnal names a traditional tune by where it comes from ("French"): "Traditional (French)"."""
    who = _person(text)
    if not who or who.lower() == "traditional":
        return "Traditional"
    return f"Traditional ({who})" if " " not in who else who


def _person(text: str) -> str:
    """ "Gruber, Franz Xaver  (1787-1863)" -> "Franz Xaver Gruber"; "unknown" -> "". """
    import re
    text = re.sub(r"\(.*?\)", "", text or "").strip().strip(",")
    if not text or text.lower() in ("unknown", "anonymous", "none"):
        return ""
    if "," in text:
        last, first = text.split(",", 1)
        text = f"{first.strip()} {last.strip()}"
    return re.sub(r"\s+", " ", text)


def prepare_openhymnal(item: dict, work: Path) -> tuple[Path, Path, dict]:
    """An Open Hymnal hymn: its ABC source -> parts.mid (verse 1 on the voices), and the MIDI to compare."""
    import zipfile
    work.mkdir(parents=True, exist_ok=True)
    src = work / (item["file"] + ".abc")
    if not src.exists():
        with zipfile.ZipFile(item["archive"]) as z:
            src.write_bytes(z.read(item["abc"]))
    hymn = openhymnal.parse(src.read_text(encoding="latin-1"))
    rhythm = openhymnal.rhythm_problems(hymn)
    if rhythm:
        raise RuntimeError("; ".join(rhythm[:3]))
    left = openhymnal.place_words(hymn, 0)
    if any(left.values()):
        raise RuntimeError(f"verse 1 has syllables without notes: {left}")
    voices = work / "voices.mid"
    openhymnal.to_midi(hymn, voices)
    full = work / "written.mid"                      # every note as written (chords too), for the check
    openhymnal.to_midi(hymn, full, keep_chords=True)
    parts = work / "parts.mid"
    pickup = openhymnal.pickup_beats(hymn)
    voices_to_parts(voices, parts, item["names"], pickup, own_track=True)
    num, den = openhymnal.time_signature(hymn.fields.get("M", ["C"])[0])
    bars = bars_of(parts) - (1 if pickup else 0)
    return parts, full, {"edition_source": src, "bars": bars, "bar_one_beat": num * 4 / den if pickup else 0.0,
                         "sung": ""}


def build(cache: Path, only: set[str], hymnal: bool = True) -> int:
    pieces_dir = LIBRARY_DIR / "pieces"
    manifest_path = LIBRARY_DIR / "manifest.json"
    old = {p["id"]: p for p in json.loads(manifest_path.read_text(encoding="utf-8"))["pieces"]} \
        if manifest_path.exists() else {}
    entries, dropped = [], []
    catalogue = list(CATALOGUE)
    if hymnal:
        catalogue += openhymnal_catalogue(cache)
    for item in catalogue:
        pid = item["id"]
        if only and pid not in only and not (item.get("source", "mutopia") in only):
            if pid in old:
                entries.append(old[pid])
            continue
        hymn = item.get("source") == "openhymnal"
        base = (OPENHYMNAL if hymn else FTP + item["path"].rstrip("/") + "/")
        work = cache / pid
        try:
            if hymn:
                pdf = fetch(f"{OPENHYMNAL}Pdf/{item['file']}.pdf", work / "score.pdf")
                ref = fetch(f"{OPENHYMNAL}Midi/{item['file']}.mid", work / "hymnal.mid")
            else:
                pdf = fetch_file(base, item.get("pdf", item.get("stem", "") + "-a4.pdf"), work / "score.pdf")
                ref = fetch_file(base, item.get("mid", item.get("stem", "") + ".mid"), work / "mutopia.mid")
            parts, compare_with, facts = prepare(item, work)
            problems, voicing, _bars, names = check(parts, len(item["names"]))
            if hymn:
                agree = openhymnal.voices_found_in(openhymnal.onset_chords(compare_with, per_voice=True),
                                                   openhymnal.onset_chords(ref, per_voice=True))
            else:
                # some editions' MIDI plays repeats once, others write them out (\unfoldRepeats): either matches
                agree = max(agreement(compare_with, ref), agreement(parts, ref))
        except Exception as exc:  # noqa: BLE001
            dropped.append((pid, f"{type(exc).__name__}: {exc}"[:300]))
            print(f"DROP {pid}: {exc}", flush=True)
            continue
        if agree < item.get("min_agreement", 0.97):
            problems.append(f"only {agree:.1%} of the notes agree with the edition's own MIDI")
        if voicing != item["voicing"]:
            problems.append(f"voices came in as {voicing}, expected {item['voicing']}")
        if problems:
            dropped.append((pid, "; ".join(problems)))
            print(f"DROP {pid}: {'; '.join(problems)}", flush=True)
            continue
        dest = pieces_dir / pid
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        shutil.copy2(parts, dest / "parts.mid")
        shutil.copy2(pdf, dest / "score.pdf")
        src = facts["edition_source"]
        shutil.copy2(src, dest / src.name)
        notes = " ".join(s for s in (item.get("notes", ""), "Repeats written out as sung, a verse per pass."
                                     if facts["sung"] else "") if s)
        entry = {
            "id": pid, "title": item["title"], "composer": item["composer"], "arranger": item.get("arranger", ""),
            "editor": item["editor"], "voicing": voicing, "style": item["style"],
            "difficulty": item["difficulty"], "parts": len(names), "part_names": names,
            "language": item.get("language", ""), "bars": facts["bars"], "bar_one_beat": facts["bar_one_beat"],
            "licence": item["licence"], "licence_file": LICENCES[item["licence"]],
            "source_url": f"{OPENHYMNAL}Lyrics/{item['file']}.html" if hymn else base,
            "midi": f"pieces/{pid}/parts.mid", "score": f"pieces/{pid}/score.pdf",
            "edition_source": f"pieces/{pid}/{src.name}", "notes": notes,
            "made_by": "the hymnal's ABC source (tools/openhymnal.py), verse 1 on the voices" if hymn else
                       {"ly": "the edition's LilyPond source, a MIDI track per voice with its words",
                        "pdf": "the sheet-music reader on the edition's engraved PDF",
                        "pdf-reengrave": "the sheet-music reader on the edition's source, engraved again"
                        }[item.get("route", "ly")],
            "checked": {("notes_in_order_agree_with_hymnal_midi" if hymn else "notes_agree_with_edition_midi"):
                        round(agree, 4)},
        }
        entries.append(entry)
        print(f"OK   {pid}: {voicing}, {entry['bars']} bars, {agree:.1%} agree", flush=True)
    # a partial build (--only, --no-hymnal) keeps every piece it did not set out to rebuild
    tried = {item["id"] for item in catalogue}
    for pid, entry in old.items():
        if pid not in tried and (only or (not hymnal and pid.startswith("oh-"))):
            entries.append(entry)
    manifest_path.write_text(json.dumps({
        "about": "Free a cappella scores for File > Song library: public-domain music in editions from the "
                 "Mutopia Project (mutopiaproject.org) and hymns from the Open Hymnal Project "
                 "(openhymnal.org), each under the licence given with it (texts in LICENSES/). parts.mid is "
                 "made from the edition by tools/build_library.py and is shared under the same licence as the "
                 "edition.",
        "pieces": entries,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    kept = {e["id"] for e in entries}
    for folder in (pieces_dir.iterdir() if pieces_dir.exists() else []):
        if folder.is_dir() and folder.name not in kept:     # a piece no longer in the library
            shutil.rmtree(folder)
    print(f"\n{len(entries)} pieces in the library; {len(dropped)} dropped")
    for pid, why in dropped:
        print(f"  dropped {pid}: {why}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "acapella-library-cache"))
    ap.add_argument("--only", nargs="*", default=[],
                    help="piece ids, or a source (mutopia, openhymnal) to rebuild; the rest are kept as they are")
    ap.add_argument("--no-hymnal", action="store_true", help="leave the Open Hymnal out")
    args = ap.parse_args()
    sys.exit(build(Path(args.cache), set(args.only), hymnal=not args.no_hymnal))
