# Acapella Studio
![Acapella Studio](resources/acapella_studio_wordmark.png)

*Be the whole choir.*


A DAW built for one job: turning a MIDI score of an a cappella arrangement into a
finished recording, one section and one part at a time.

You import the score, the app splits it into parts, and from then on it knows what
every part is *supposed* to sing. That is what makes the rest work — pitch correction
targets the written note rather than the nearest semitone, quantization aligns to the
written rhythm rather than a blind grid, and a progress board tracks every part in
every section so you always know what to sing next.

**Free and open source.** Copyright © 2026 BRUH Automation. Acapella Studio is free software under the
GNU General Public License, version 3 ([LICENSE](LICENSE)); the projects it is built on are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). (For a while it was called *Strata*: songs in
`Documents\Strata`, settings and a saved Claude key are carried over the first time it starts.)

## ⬇️ Download

### **[Get the latest version from Releases →](https://github.com/bruhautomation/acapella-studio/releases/latest)**

Every version is published on this repository's
[**Releases**](https://github.com/bruhautomation/acapella-studio/releases) page. Open the newest
one and download the file for your computer from its **Assets** list, at the bottom:

| Your computer | Download | Then |
|---|---|---|
| **Windows** 10 or 11, 64-bit | `AcapellaStudio-<version>-setup.exe` | Run it. Windows may say the publisher is unknown (the installer isn't code-signed yet): choose **More info → Run anyway**. |
| **Mac** with Apple silicon (M1 or later), macOS 11+ | `AcapellaStudio-<version>.dmg` | Open it and drag **Acapella Studio** into **Applications**. The first time, macOS says it can't check the app (it isn't signed by Apple yet): choose **Done**, then **System Settings → Privacy & Security → Open Anyway**. Allow the microphone when asked. New on Mac, so please [report anything odd](https://github.com/bruhautomation/acapella-studio/issues/new/choose). |

You don't need anything else: no Python, no Git. Once it's installed, **Help → Check for
updates…** finds new versions here and installs them for you (on a Mac it opens the new release for
you to download). Each release also has
`SHA256SUMS.txt`, a checksum for every file.

Step-by-step guides: [Quick Start](https://bruhautomation.com/acapella-studio/quickstart/) ·
[User Guide](https://bruhautomation.com/acapella-studio/guide/).

The rest of this README is for running Acapella Studio from source and for developers.

---

## Getting started

**The writing and AI tools** (Co-writer, Arrange my melody, AI voices, Beat Box, Practice)
have their own illustrated guide for singers: [docs/guide/writing-and-ai-tools.md](docs/guide/writing-and-ai-tools.md).

**New here? Press F1** (or choose **Help > Learn Acapella Studio**) for hands-on lessons, or
**Help > Quick tour** for a quick tour of the window, which also opens by itself the first time you
start Acapella Studio. **Help >
Glossary** explains the words the app uses (take, comp, punch in, bus...) in
plain English, with a search box.

The window's title shows the song's name, with a `*` while it has changes not
yet saved ("Harmony Road* - Acapella Studio").

**Three kinds of track.** Every track's header shows a coloured badge, even when
the track is empty:
- **🎤 VOCAL**: you sing into it.
- **🎹 INSTRUMENT**: plays notes through a synth or VST3, from the piano roll,
  painted patterns, or a MIDI keyboard.
- **🥁 BEAT**: drum patterns or beatboxing.

**+ Add track** asks which kind you want. Patterns go only on instrument tracks
(melodies) and beat tracks (drums).

**A plug-in's own window.** Press **⚙ Plugin ▸** (track header, mixer strip,
effects slot, instrument picker), or double-click the instrument's name. The
window can be moved and minimised, and resized when the plug-in allows it. It
stays above Acapella Studio without blocking it and reopens where you left it. Every
copy of a plug-in is separate: LABS on two tracks gives two windows and two
saved sounds. What you change is saved with the song. **Right-click a Plugin
button** to MIDI learn one of its knobs: move the knob in its window (or pick it
from a list), then move a controller. The link belongs to that copy of the
plug-in and is saved with the song. The same menu sets the copy's own MPE
switch, or tells it to follow its track's.

**Velocity and MPE.** Under the piano roll, the **Velocity** lane has a bar per
note: drag one, or sweep across several. **Vel** and **Velocity ▾** set, scale
or humanize the selected notes. An MPE controller such as the ROLI Lightpad
gives every note its own **Glide** (pitch bend), **Slide** (CC74), **Press**
(pressure) and **Lift** (release velocity). These are recorded with the note
and can be drawn in the lanes of the same name. Turn on **MPE** on an
instrument track for MPE instruments (the built-in synth, Surge XT, Vital).
Other instruments get plain MIDI with the glide merged in. **Audio > MIDI
keyboard...** sets up each device: MPE or a single channel, the bend range, the
velocity curve, and what each message controls. It shows a live meter per
message and a dot per finger. A Lightpad is set up as MPE automatically.

**Layering your own voice.** Right-click a clip, then **Vocal tools**:
- **Align to:** pulls this take's onsets onto another take's timing (a guide take,
  the lead). It matches the two performances with dynamic time warping and moves
  the onsets through the timing warp. **Alignment strength** chooses how far
  (100/75/50/25 %), and **Remove alignment** undoes it.
- **Double (ADT):** one click makes a "double" track: a copy a little late,
  detuned note by note, with the formants nudged.
- **Double from another take:** uses a second performance of the part, aligned
  to this one.
- **Breaths:** finds the in-breaths and marks them under the clip. Turn them
  down -8 or -16 dB, remove them, or restore them.

None of these changes the recording, and each one undoes in one step.

**Automate anything.** A track's automation menu (the **A** button, or the
**Automation** item when you right-click its lane) lists volume, pan, each
send's level, every built-in effect parameter, and any parameter of a VST3
effect on the track ("<plug-in> 1: parameter..."). On the real-time engine it
also lists the instrument plug-in's parameters ("Plug-in parameter..."). Draw
points on the lane. Both engines play the automation, and exports include it.
**Transport > Write automation** records your moves while the song plays: a
MIDI-learned fader, pan or plug-in knob writes its lane.

**Audio follows tempo.** A recording is pinned to the beat (**Follow tempo** on a
clip's right-click menu; on by default for recordings, off for one-shots under
2 s). Change the tempo, or the tempo map, and it stretches with its pitch kept
(Rubber Band), on both engines. **Warp markers** live in the strip along a
clip's bottom edge: double-click to add one, drag one to move that moment of
the audio, right-click to remove it, or *Warp markers → Place on detected
onsets*.

**Vocal sampler.** Right-click a clip → **Send to sampler**: as slices (on its
onsets or the beat grid, one pad per slice from C1, played back as sung), as a
classic sampler (play it chromatically, repitched or with its length kept) or
as a one-shot. The instrument picker also loads a sound file into it. Its
window (the track's Plugin button) edits slices by dragging, each slice's
fades, gain, reverse and choke group, the ADSR, and has 4 x 4 pads. It plays
live from a MIDI keyboard or Lightpad on the real-time engine.

**More built-in effects.** Ensemble, Flanger, Saturator (tape / tube / fuzz),
Harmonizer (two voices), Vocoder (its notes come from another track, chosen
under Sidechain) and a Reverb with Room, Hall and Plate spaces, alongside the
de-esser, gate, limiter, multiband compressor, chorus, phaser and pitch shift.
Every built-in effect now shows knobs over a drawing of what it does, and the
new ones can be automated (their settings move smoothly, block by block, on
both engines).

**Free plug-ins.** **Free plug-ins...** (in an effect slot's **+** menu, and in
the instrument picker) lists excellent free plug-ins for voices, sorted by type:
synths, samplers, EQ, dynamics, reverb, delay, pitch/vocal, modulation,
saturation and utility.
- **Install** works for the open-source ones (OB-Xf, Dexed, Dragonfly Reverb,
  Airwindows Consolidated, ZL Equalizer 2, ZL Compressor). It downloads the
  pinned release from GitHub, refuses it unless its size and SHA-256 match, and
  copies just the .vst3 bundles into your own VST3 folder
  (`%LOCALAPPDATA%\Programs\Common\VST3`). No installer runs and no
  administrator rights are needed. **Install all** does them one by one, and each
  row shows its progress or why it failed.
- **Get it** opens the maker's page for the rest: those that need an account
  (Vital, Spitfire LABS), or ask you to accept a licence (Valhalla, Melda, TDR,
  Graillon), or only come as an installer (Surge XT, sfizz, Odin 2).

Installed plug-ins are marked. The effect insert menu and the instrument list
are sorted by type too, using each plug-in's own VST3 category when it reports
one.

**What Play does.** The **PLAY MODE** switch next to Play has two settings:
- **SONG** plays the arrangement from the playhead to the end.
- **LOOP** repeats the section chosen in SECTION, shaded orange on the timeline.

The line under the switch always says which ("Repeats Chorus 1 (bars 13–20)").
Press L to switch.

**MIDI keyboard.** Use **Audio > MIDI keyboard...** or the MIDI page of **Audio >
Set up audio**:
- The keyboard plays the record-armed instrument track, or the selected one.
- Each instrument track's header has a **Plays from** box for picking a keyboard.
- The **MIDI** light in the transport flashes when notes arrive.

### Running from source

Most people should [download the installer](https://github.com/bruhautomation/acapella-studio/releases/latest) instead. To run the code itself on
Windows, after making `.venv` and installing `requirements.txt`:

```bash
"Acapella Studio.bat"
```

or

```bash
.venv\Scripts\python.exe main.py
```

### On a Mac

Most Mac users should [download the .dmg](https://github.com/bruhautomation/acapella-studio/releases/latest)
instead. To run from source (the app is plain Python and Qt):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
chmod +x "Acapella Studio.command"      # once; then double-click it
```

Differences from Windows:

- Audio goes through Core Audio. There's no ASIO, and you don't need it: Core
  Audio is the low-latency path.
- Settings live in `~/Library/Application Support/Acapella Studio`, VST3s are
  found in `/Library/Audio/Plug-Ins/VST3` and `~/Library/Audio/Plug-Ins/VST3`,
  and the Claude API key goes in the Keychain.
- The AI engine (`ai/`) needs its own environment, made the same way in `ai/`
  with `ai/requirements.txt`. On Apple-silicon Macs its models run on the GPU
  (`mps`). If one misbehaves there, start the app with `ACAPELLA_DEVICE=cpu`.
- PDFs exported from notation software need nothing extra. Scans and photos of
  music need Audiveris for macOS, unpacked as `ai/vendor/audiveris/Audiveris.app`.

### Running the tests

```bash
.venv\Scripts\python.exe -m pytest -n auto
```

About a minute, against four and a half serially. Worth using by default: the
first parallel run immediately caught a test that had been passing serially for
weeks by luck.

```bash
.venv\Scripts\python.exe -m pytest -m bench
```

Performance budgets — tripwires for regressions, kept out of the normal run
because they are slow and machine-dependent. They exist because four separate
theories about what made editing slow turned out to be wrong when measured, and
one "fix" made it twice as slow before being reverted.

`tests/test_golden_render.py` renders a fixed song and compares a fingerprint of
it against `tests/golden/mix_fingerprint.json`, which catches changes that alter
how the mix *sounds* without breaking any unit test. After an intentional change:

```bash
$env:ACAPELLA_REGEN_GOLDEN=1; .venv\Scripts\python.exe -m pytest tests/test_golden_render.py
```

Read the diff before committing it.

### New to recording? Start with the lessons

**Help > Learn Acapella Studio** (F1) opens the **Learn** page in the left sidebar: eight
short, hands-on lessons for someone who has never used a recording program.

1. Find your way around (play, stop, the playhead, solo and mute, sections)
2. Record your voice (audio setup, a new track, the click and count-in)
3. Keep the best bits: comping (take lanes, stars, drag across a take, double-click)
4. Fix one line: punch-in
5. Tune a note (the Pitch editor, Auto-tune)
6. Write a harmony (the Notes roll and the Co-writer)
7. Mix the voices (faders, pan, effects)
8. Save and share (Save, Export)

Each step rings the control it is about and waits while you try it; it moves on
by itself once Acapella Studio sees it done, and **Show me** does it for you. Lessons run on
a fresh copy of the demo song, so your own songs are never touched, and the
finished ones get a tick. **Help > Quick tour** is the one-minute version, and
**Help > Glossary** explains every word.

### Try it without recording anything

**File > Open demo song** opens *Harmony Road*, a short original song built from
code the first time (about half a minute): five sung voices and vocal percussion,
three lead takes comped with a punch-in, a doubled lead, reverb and echo sends and
automation. Select a track, press **Ctrl+T** (Tune this section), and listen.

### First run with your own score, in order:

1. **Audio → Audio settings** — pick the Scarlett for input and output, then
   **Apply and test**. Measure the round-trip latency while you are there (below).
2. **File → Import MIDI score** — choose the arrangement. Each row becomes a
   part, and a part is one singer. A track of real chords is split into voices
   (top voice soprano, bottom bass); a melody whose notes merely overlap —
   ordinary legato — is kept as one line rather than being torn in half. The
   **What you'll get** column shows exactly what each setting produces, so you
   can correct a wrong guess before importing.

   Drum tracks (MIDI channel 10) are listed but switched off, so a kit is never
   split into "voices" and handed to your singers, and a track carrying several
   instruments on different channels arrives as one row each. Bar 1 is set from
   where the music actually starts, so a file with a pickup lines up with the
   ruler (see *Where the song starts*).
3. **File → Save as** — a project is a folder; recording needs one.
4. Click a section on the **Sections** page of the left sidebar (or in the strip
   above the tracks), select the track you are singing and press **R** to
   record. **Space** stops.

You are counted in before every take, including the very first section — two bars
by default, clicked, running before the downbeat so there is room to breathe and
take a cue. The **count-in** box in the transport bar sets the length; zero starts
you dead on the beat. The count-in is recorded along with the take, so nothing
sung early is lost.

**One input for everything.** In **Audio settings**, **Record from** sets the
input every part uses — plug your mic into In 1 once and forget it. A part's
header shows **Mic**; pick a specific input there only to break that part out
(say, to record two singers at once on different inputs).

If an armed part is set to an input your interface doesn't have — In 4 on a
two-channel box — the take is captured from the highest input there is and the
status bar says so, naming both. It used to do that silently, which meant
discovering afterwards that a whole take came off the wrong microphone.

### Start from sheet music (PDF or MusicXML)

**Sections are found and named for you.** When a MIDI file or sheet music comes
in, Acapella Studio names its sections (Intro, Verse 1, Chorus, Pre-Chorus, Bridge,
Interlude, Outro, Tag):
- Section marks printed in the score or saved in the MIDI file ("Verse 2",
  "Chorus", "Coda") are used as written. Double and repeat barlines count as
  likely boundaries.
- Otherwise Acapella Studio finds sections from the music. It cuts where everyone rests,
  where the tune breathes and where lyric lines end, in 8- and 16-bar spans.
- Then it names them by what repeats:
  - music that returns with the **same words** is the chorus;
  - music that returns with **new words** is a verse;
  - a one-off between them is the bridge;
  - wordless parts at either end are the intro and outro.
- Rename any section by double-clicking it in the ruler.
- **Sections > Detect sections automatically** does the same for a song you
  already have. It's one undo step, and recordings stay where they are.


**File → Import sheet music (PDF or MusicXML)...** (Ctrl+Shift+P) turns sheet music
into MIDI and then opens the usual **Import MIDI score** screen, so you can check the
parts before they come in.

- **MusicXML** (`.mxl`, `.musicxml`): exported from MuseScore, Finale, Sibelius or
  Dorico, or downloaded from MuseScore.com. Converts exactly, in seconds.
- **PDF exported from notation software**: read **exactly**, in a few seconds, from
  the engraved music inside the file. MuseScore and LilyPond PDFs are tested note
  for note. Sibelius, Finale, Dorico and publisher PDFs work the same way but haven't
  been tested yet, so check the first bars against the page. This is not image
  recognition. Such a PDF still
  holds every symbol as a character of a music font at its exact position, plus the
  staff lines, stems, beams and barlines as vector strokes, plus the lyrics as real
  text. The reader (`ai/core/vecscore`) works like this:
  - **Symbols:** each distinct symbol is identified once, by drawing it from the PDF's
    own embedded font and comparing its shape with the standard Bravura/Leland music
    fonts. It also uses the glyph's code point or name when the font provides one.
  - **The music:** the reader then rebuilds pitches (clefs, key signatures,
    accidentals carried through the bar), rhythm (dots, beams, flags, tuplets, ties)
    and voices, and puts every lyric syllable on its note.
  - **Verses:** every printed line of lyrics is read, not just the first. A line in a
    different type size (a copyright notice, a footnote) is ignored.
  - **Repeats are written out as sung.** The reader finds repeat signs and 1st/2nd
    (3rd...) endings and lays the song out in the order it is sung. For example,
    bars 1 ‖: 2 3 [1. 4 :‖ [2. 5 6 come in as 1 2 3 4 2 3 5 6. Each pass gets its
    own verse: verse 1's words the first time, verse 2's on the repeat. Where a
    repeated bar prints only one line of words, every pass sings it. The import
    message says how many printed bars became how many sung ones. Set
    `ACAPELLA_REPEATS=printed` to keep the bars as printed instead.
  - **D.S., D.C., Coda and Fine are followed too.** The reader finds the segno and
    coda signs and the words "D.S. al Coda", "Dal Segno al Fine", "D.C.", "Da Capo
    al Fine", "To Coda" and "Fine" (also when cut off at the page edge). After a
    D.S. or D.C. the song goes back once; on the way through again repeats are not
    taken and only the last ending is sung, then it stops at Fine or goes from "To
    Coda" to the coda. For example, a segno at bar 2, To Coda at 4, D.S. al Coda at
    6 and the coda at 7 come in as 1 2 3 4 5 6 2 3 4 7 8. A D.S. whose segno can't
    be found is not followed, and the import says so.
  - **Words split over notes keep their hyphens:** "Ma-" "ry", "gen-" "tle-"
    "men", so the AI voice sings "Mary" as one word.
  - **Grace notes** take no time (they're recognised by their small size).
    **Multi-bar rests** (a bar with "8" over it) count as that many bars.
    Fermata and staccato dots never lengthen a note.
  - **No time signature printed** (some arrangements print only "Steady 4"): the
    meter is worked out from the bars themselves.
  - **PDFs re-saved by another program** ("print to PDF", Ghostscript, download
    sites such as Musicnotes) are read too. Renamed fonts and old-style music fonts
    (a treble clef typed as "G") are recognised by the shapes of their symbols.
    Merged text and mangled ligatures ("ﬂow") are repaired.
  - **Music drawn as outlines** (no fonts at all): the notes are read from the
    outline shapes, but text drawn as outlines (lyrics, part names) can't be read.
    The import says so.
  - **Bars that don't add up** (an error in the printed score) are timed from the
    other parts, and the import names the bars to check.
  - **Never silently:** if a PDF has to be read as a picture instead (a scan), the
    import says so and why. Pictures are less exact, so check them against the page.
  - **Tested** (`ai/tests/test_vecscore.py`, about 2½ minutes) on 35 engraved
    PDFs (MuseScore 4 and LilyPond, including grace notes, multi-bar rests,
    fermatas, D.S. al Coda and D.C. al Fine), each also re-saved through
    Ghostscript: 70 PDFs in all, checked against their source scores. Exact on all 70:
    - every bar, note, duration and pitch;
    - later verses;
    - the written-out repeats and jumps: bar order, notes, and the right verse on each pass.

    Every lyric syllable is exact on the MuseScore PDFs. Two real downloads are
    checked too when they're on disk (`Downloads\1227_Mary_Did_You_Kn.pdf` and
    `Downloads\God-Rest-Ye-Merry-Gentlemen.pdf`).
- **Scans and photos** of printed music: read note by note with Audiveris (optical
  music recognition), about 10 s per page. Check the result against the page,
  especially accidentals and dense rhythms. Parts that hide empty staves or change
  their label from page to page ("Soprano", then "S.") are put back together.

Each staff becomes a part, and a staff with two voices (soprano and alto on one
staff) becomes two; two staves with the same printed name become "Alto 1" and "Alto 2".
The conversion is kept in `imports\<name>\` as `parts.mid` (plus `score.musicxml` when
it was read from MusicXML or a scan).

### Or open a piece from the song library

**File → Song library...** (Ctrl+Alt+L) lists 28 free a cappella pieces that come with
Acapella Studio. Filter them by voicing (SATB, TTBB, SSA, and five to eight voices), by style
(chorale, carol, spiritual, madrigal, motet, part-song, folk song) and by level, or type in
the search box. **Open as a new song** brings the piece in through the usual import
screen. Each voice gets its own track with its notes and words, and repeats are written
out as sung. The status bar credits the composer, the editor and the licence.

The music is out of copyright, and the editions come from the
[Mutopia Project](https://www.mutopiaproject.org) under public-domain or Creative Commons
licences. The pieces, their manifest and the licence texts are in `library\` (see
`library\README.md`), and `tools\build_library.py` rebuilds them.

### Hear the parts in your own voice (AI Voice menu)

1. **AI → Make an AI voice...** Sing 10–20 seconds of a song you know well: your
   normal voice, clear words, no music playing. To record it here, add a part, arm it,
   press R and sing, then pick that take. You can also pick any audio file of you singing.
   - No training is needed: the singing model copies your voice from the clip.
   - Voices are saved in `ai\voices\` and work in every song. Voices made in Acapella
     Voice Lab appear here too.
2. **AI → Sing tracks in an AI voice...** (Ctrl+Shift+V) Tick the parts, and choose
   their words: the lyrics written in the score, or ooh/ah/doo/la... Choose an octave
   shift if a part sits outside your range, and a quality.
   - Each part is sung and added to its own track as a take named **AI voice (name)**.
     Solo it, mute it, or slide its SOURCE towards MIDI to compare with the notes.
   - Singing again mutes the older AI take.
   - **Draft** takes roughly a third of the song's length per part on this PC; **Best**
     is about 3× slower.

With **Import sheet music**, that gives the whole path: PDF → parts with lyrics → every
part sung in your voice.

### Start from a recording instead of a score

**File → Import from a recording...** (Ctrl+Shift+I) takes an a cappella song
(MP3, WAV, M4A, FLAC) and makes a new song from it, with no score needed. About
a minute per four minutes of music, all on this PC:

1. **The singers are separated** (SepACap): lead, soprano, alto, tenor, bass and
   vocal percussion each come out as their own audio. Parts nobody sings are left out.
2. **Each singer's pitch is followed** (RMVPE) and written down as notes. Those
   notes become the parts, so the **Notes** tab, guide tones, mute and solo all work
   on them like an imported score. Bar lines are lined up with the song's beat, and
   the key is detected.
3. **Each part's track carries that singer's own voice**, and its **SOURCE**
   slider starts half way, so you hear the real singer and the written notes
   together. A wrong note stands out against the real one. Fix it in the Notes
   tab, slide SOURCE to the notes alone to check, and solo the part to learn it.
4. **The recording itself** is on an *Original recording* track, muted until you
   want it. The **beatbox** is on a beat track.

How good is it? Tested against real quartets whose notes are known (Dagstuhl
ChoirSet): the transcription is on exactly the right note about **half the time
a singer is singing**. Even transcribing each singer's own isolated microphone
only reaches about 70% on those recordings, because singers drift and slide. The
bass is the most reliable part. Inner voices (alto, tenor) are the hardest,
because they are the hardest to pull apart. Treat the result as a first draft to
correct by ear, which is what the SOURCE slider is for.

The engine lives in `ai\` with its own Python environment and models (about
5 GB, offline). See `ai\README.md`.

### Audio setup — do this once

**The guided setup** opens on first launch, and any time from **Audio → Audio
settings → Set up audio...**. It doesn't ask what ASIO is; it asks what you sing
into, then picks the driver for you:

1. **Interface.** A plain list of the hardware the audio engine actually found,
   grouped by box. The recommended way to drive each box is already selected:
   - an audio interface's **own ASIO driver** first (e.g. *Focusrite USB ASIO*):
     lowest delay;
   - **Windows audio** for USB microphones like the Blue Yeti, which have no ASIO
     driver of their own (exclusive when Windows allows it, shared otherwise);
   - **FL Studio ASIO, ASIO4ALL and Realtek ASIO** are listed last, with a one-line
     warning. They are generic wrappers over Windows audio, not your hardware's own
     driver, so they add delay and are less reliable.
2. **Channels.** Pick the input your microphone is on and say something: the bar
   moves. Then **Play test tone** checks the speakers or headphones.
3. **Buffer size.** *Lower = less delay between singing and hearing yourself;
   higher = safer, fewer clicks.* A recommended size is preselected (128 for an
   interface's ASIO driver, 256 for exclusive Windows audio, 512 for shared).
   **Run a 10-second glitch test** plays through the device and reports any
   dropouts. If it finds some, pick the next size up.
4. **Latency.** The same calibration as below: three short sweeps, measured, so
   overdubs line up. You can skip it and do it later.
5. **Summary** of everything chosen.

When a device won't open, the wizard says why in plain words and how to fix it:

- **In use by another program.** Close FL Studio or any other music program (DAW),
  and any browser tab that's playing sound or using the microphone, then
  *Try again*. (Windows reports this as `AUDCLNT_E_DEVICE_IN_USE`.)
- **Exclusive mode is switched off in Windows.** Open *Control Panel > Sound*, find
  the device on the *Playback* tab (or *Recording* for a microphone), double-click
  it, go to *Advanced*, tick *Allow applications to take exclusive control of this
  device*, and press OK. Or choose *Windows audio, shared* instead.
- **Unplugged or gone.** Plug it back in (and switch it on), wait a few seconds,
  and press *Rescan*. An interface's ASIO driver stays listed even when the box
  isn't connected, so choosing it then says exactly this.

#### The settings behind it

**Audio → Audio settings → Test every backend.** The app opens every route to your
interface in turn (ASIO, WASAPI exclusive, WASAPI shared, WDM-KS, DirectSound),
measures each one, and offers to use the winner. Which backend is fastest is a
property of *your driver*, not something worth assuming — on the Scarlett 2i8/2i2
the answer is not the one most people would guess.

Backends are ranked by dropouts first, then by **jitter**, then by reported latency.
Jitter leads because it is measured identically everywhere and it is what stops
latency compensation from being exact.

> **On the latency figures:** ASIO drivers are required by the specification to
> report their true input and output latency. The Windows APIs are not, and in
> shared mode PortAudio's estimate leaves out the system mixer entirely — so a
> shared-mode number can look far better than it really is. Figures the app cannot
> vouch for are marked `?`.

**Latency compensation.** Recorded audio always comes back late, and overdubs only
sit in time if that delay is accounted for. By default the app reads the figure from
the driver continuously, which needs no cable and is close enough to start. For an
exact number, patch a cable from output 1 into input 1 and press **Measure with a
loopback** — that is a physical measurement, and it is the only one that cannot be
fooled. It is stored per take, so re-measuring later re-aligns old recordings rather
than stranding them.

**ASIO buffer size** belongs to the driver, not to this app. **Driver control
panel...** opens Focusrite's own window, which is where it is set.

Leave software **Monitor** off and use the Scarlett's *Direct Monitor* knob —
hardware monitoring has no latency at all, so the round-trip figure only affects
alignment, never what you hear while singing.

---

## Recording, step by step

1. Select the track to sing (click its name) and put the playhead where you
   want to start: click the ruler, or a section on the **Sections** page.
2. Press **R** (or ●). Record arms the selected track for you, you are counted
   in, and the song plays while you sing. **Space** stops.
3. Each section's progress shows as a status (Recorded, Comped, Tuned...) that
   the Sections page and the tools keep up to date.

### Keeping a take

Every take is kept. When a take stops, a notice floats over the bottom of the
window for a few seconds: *Lead Take 3 kept · Discard · Discard & go again*.
**Discard** throws it away and puts back what played there; **Discard & go
again** records the same stretch again. After the notice has gone,
**Transport > Discard last take** (Ctrl+Backspace) does the same. Discarded audio
is moved to the project's `audio/discarded` folder rather than deleted. **Offer
to discard each take** in Audio settings turns the notice off.

Recording gives you a count-in (default 2 bars) and a pre-roll: the take starts
before the section does, so you never clip the first word.

The project writes itself to disk a few seconds after you stop editing, so a
crash costs you the last few seconds rather than the last hour.

---

## Singing along with the score

The written parts play back as reference tones, so a song can be practised
before a note of it is recorded.

* **Guide** in the transport turns them on, with a level slider beside it.
* **G** on each part's header decides whether *that* part sounds. Solo a part
  and you get just your own line; leave them all on and you get the whole
  chord to tune into.
* As you record, each part's guide **falls silent wherever you have recorded
  it** — the MIDI hands over to the real voice one section at a time, which is
  the whole point. **Keep** overrides that if you want to hear both.
* The guide is monitoring only. It is never in an export, under any setting.

---

## Settings that stay put

Which interface you use, at what rate and buffer, and how late it records are
facts about your studio rather than about a song, so they live in
`%APPDATA%\Acapella Studio\preferences.json` and follow you from project to
project. A song saved on another machine does not drag its device choice along
with it. Count-in, metronome level and guide level are remembered too, and seed
each new song.

**Single-key shortcuts.** R records, P plays the section, L loops and C turns
the click on from anywhere in the window. If a stray key press is a worry, untick
**Single-key shortcuts** in **Edit > Keyboard shortcuts**: those keys then do
nothing, while Space, Return and keys with Ctrl, Alt or Shift keep working.

---

## MIDI or voice, or both

The **SOURCE** slider in the transport crossfades every part between the
written MIDI and the singing recorded over it. Full right is the recordings
alone; drag left and the score fades back in. It is an equal-power crossfade,
so the middle is not a dip.

Each mixer strip has the same control for one part, under **MIDI / SUNG** — so
one voice can be checked against its written line while the rest of the
arrangement stays as recorded. Parts with nothing recorded are unaffected
either way: their guide keeps sounding.

---

## Playing the pitch editor

The **Pitch** tab shows one take as notes, with the same piano keyboard down the
left as the Notes tab (scroll or zoom one and the other follows when you switch).
Every mark has one style, and the legend under the toolbar names each one (hover
it, or anything in the editor, for a sentence about it):

| Mark | What it is |
|---|---|
| **Teal blob** | a sung note; its thickness follows how loud it is. Selected notes are violet |
| **Bright line** | the pitch you will hear, after your edits and any auto-tune |
| **Faint dashed line** | the pitch as sung, drawn only where an edit has moved it |
| **Amber box** | the target: the written note this part should match. Put the blob in the box |
| **Grey hatch** | an "s", "t" or breath: no pitch, left alone |
| **Faint bars** | the other parts, in their own colours |

Point at a note (or drag it) and a small readout under it says how far off it is — the nearest
note and its cents, e.g. "E4  −23 ¢", green within 10 ¢, amber to 30 ¢, red beyond, plus the
written note when it is a different one and what you will hear when auto-tune changes it; the
selected note's numbers stay in the side panel's NOTE section.

### Three tools

Pick them in the toolbar or with **1**, **2**, **3** (each tool's tooltip lists its shortcuts).

* **↕ Move pitch (1)** — click a note to select it, **Shift+click** to add more, or
  **drag in empty space** to box-select. Drag the selection up or down: it snaps
  to semitones; hold **Alt** for fine steps. **Up/Down** transpose the selection a
  semitone (**Shift** an octave, **Alt** 10 cents); **Left/Right** nudge it 10 ms.
* **↔ Move time (2)** — drag a note sideways to slide it; drag its **start or end edge** to
  stretch or shorten it (that stretch of audio is time-stretched, up to 1.8x either way).
* **✂ Split (3)** — click a note where it should become two. **Double-click** splits
  in any tool. Both halves keep the note's edits.

**Ctrl+J** (or **Merge**) joins the selected notes into one; with one note
selected it joins it to the next. **Merge with previous**, in the note panel,
joins a note to the one before. Merging is never done behind your back: a click
near a note's start no longer dissolves it into the previous note.

**Delete** (or a right-click) **cuts** the selected notes: they go silent with
short fades and stay drawn dashed, labelled "cut"; Delete again brings them back.
**Q** quantizes pitch (the selected notes, or all of them, right onto their
semitones) and **Shift+Q** quantizes timing (note starts onto the beat grid set in
Pitch tools' Timing). **Ctrl+A** selects every note. Every edit is one undo step.

Grabbing a note plays it *as the render will produce it*, and dragging plays
where it is going. **A hand edit is an instruction, not a suggestion**: it goes
exactly where you put it, whatever the auto-tune settings, and moving one note
never switches correction on for the rest of the take.

### The note panel

Select notes and their sliders appear in the **NOTE** section of **Pitch tools**
(the drawer at the editor's right edge). They change every selected note:

| Slider | What it does |
|---|---|
| **Vibrato** | the note's pitch modulation: 0% dead straight, 100% as sung, 200% exaggerated |
| **Drift** | the slow slide sharp or flat while it is held: 0% flat, 100% as sung, 200% exaggerated |
| **Centre** | pitch-centre correction: how far the note's average is pulled onto the exact semitone |
| **Vowel** | formant: darker and bigger below zero, brighter and smaller above, pitch unchanged |
| **Level** | the note's own volume — the gentlest de-esser there is, on an "s" |

A slide is one undo step however far you move it. **Reset note** puts the
selected notes back as they were sung.

### Auto-tune

**Pitch tools**, the drawer on the editor's right edge, holds the automatic
correction in its **AUTO-TUNE** section: *Correct all notes*, the presets (Off,
Gentle, Standard, Tight, Hard), the target (the written part, or the nearest note
in a key), the key and scale, **Amount** (how far notes are pulled), the speed,
and under **More** note glide, how much vibrato to keep, steadiness, **Leave big
misses**, voice character and protecting unvoiced sounds. Below it are **TIMING**
(Fix timing, Align to) and **CLIP AUDIO** (gain and fades). **Tune > Tune this
section** (Ctrl+T) and **Tune the whole song** (Ctrl+Shift+T) switch it on for
every voice at once, as one undo step, keeping each clip's own choices.

A plain drag puts a note on the nearest semitone to where you drop it, whatever
auto-tune is doing; an **Alt** drag is a fine move added on top of auto-tune.

**⋯** holds what you need now and then: add a harmony, even out the loudness,
soften the "s" sounds, listen to the take again, undo every edit on the take, and
the switches for hearing notes as you drag them and showing the other parts.

Where the notes fall is the analyser's guess, and a wrong guess spoils everything
done afterwards, so split and merge first. Splits belong to the recording rather
than to a clip, so splitting, trimming or comping that clip keeps them.

**Edits are heard while the song plays, without pops.** On the real-time engine
each part plays through a stem player that crossfades to the re-rendered audio
over 20 ms. Swapping the file outright used to pop on almost every edit made
during playback: 15 clicks in a 14 s session of 11 edits before, 0 after,
measured at the device output.

**Beatbox hits** (the switch beside **Melody**) shows a beatbox take instead: see *Beat Box* below.

**Sibilants** — the "s" and "sh" sounds — are found by the analysis and kept
apart from the notes, which is what stops tuning from shifting your consonants.
They are detected by brightness rather than volume, because a quiet "s" is
often quieter than a loud breath. They appear as shaded bands behind the notes,
so a harsh consonant is easy to find.

**De-ess** takes the edge off them in one pass. Each consonant is measured
against how loud the singing around it is, so a quietly recorded take isn't
de-essed merely for being bright, and only the ones that stand out are touched
— a comfortable "s" is left exactly as sung. It only ever quietens, never
boosts, and won't move anything more than 12 dB. A note's **Level** slider still
does it by hand if you want a particular word treated differently.

**Even out the loudness** evens the phrase in one go: every note is measured and aimed at
the middle of the phrase, writing the difference as that note's own volume. It
uses the median rather than the average, so one shouted or swallowed note
doesn't drag the rest after it, and it won't move any note more than 12 dB —
this is for evening out a performance, not flattening it. With a note selected
it works on that note alone; otherwise on the whole clip. One undo step.
* **Click the background** to put the playhead there; **drag along it** to
  scrub the mix.
* The same scrub works on the **arrangement ruler**: click to move the
  playhead, drag to hear the song go past. It only sounds while stopped —
  during playback a drag just moves the playhead.
* **Space** starts the transport from the playhead, **Escape** stops it.
* The playhead follows the transport through the clip while it plays.
* **Fit** (or **F**) puts the whole take back on screen. The view stays where
  you leave it while you work — it is framed once when a clip opens and not
  touched again — and it will not let you zoom out past the music.
* The **wheel** scrolls through the take, **Shift+wheel** scrolls in pitch, and
  **Ctrl+wheel** zooms on whatever is under the pointer. Clicking or dragging
  the background moves the song's playhead too, so the arrangement follows what
  you are listening to.

**Other parts** draws what everyone else sang at that moment behind the part
you are editing, in their own colours. For a stacked arrangement that is the
question you are actually asking — not "is this note in tune" but "is it in
tune *against the chord it belongs to*". Parts that are muted or singing
elsewhere are left out.

**And you can edit them from here.** When two parts clash it is usually the
other one that is wrong, and going off to find its clip loses the comparison you
were listening to. So clicking another part's note selects it, and dragging, the
sliders, the arrow keys and the ⋯ actions then work on the part that actually sang it —
grabbing it sounds *that* part, and the edit is stored on its clip rather than
the one you are looking at. Where the two overlap your own note always wins the
click, so the part you came here for stays in front.

**⋯ → Hear notes as I drag them** turns all of that off if you would rather work
in silence.

---

## Writing with the co-writer

**The full, illustrated guide for singers is [docs/guide/writing-and-ai-tools.md](docs/guide/writing-and-ai-tools.md)**:
the Co-writer, Arrange my melody, AI voices, Beat Box, Practice and the Pitch editor, with
step-by-step recipes.

In short: select some notes in the Notes tab and press **✦ Co-writer** (Ctrl+H). The one
Co-writer panel opens in the right-hand panel; its switch chooses **Selected notes** or
**Whole section** (the selected section or loop, across tracks; Ctrl+Shift+H). Pick an idea:
**Harmonize**, **Continue**, **Variation**, **Answer**, **New chords**, **Bassline**,
**Beatbox groove**, **Fill / pickup** or **Ending**. Three ideas (A, B, C) arrive as ghost
notes; ▶ hears one in the song, ← → compares them, **Goes to** says where it will land (a new
track, replacing the selection, or merged in), and **Accept** writes it in one undo step.
Words in the box steer it ("darker", "barbershop", "fewer notes").

The notes are written by Acapella Studio's own theory engine (`acapella/compose/coassist.py`), offline
and in milliseconds. Claude never writes notes: where the box holds words the engine does not
understand, **Ask Claude** lets Claude direct the engine (your Claude plan, via Claude > Claude
settings).

## Editing the written parts

The **Notes** tab is a piano roll for the part of whichever track is selected
(Ctrl+M jumps there). The other voices are ghosted behind it for context.

Two tools sit in the toolbar. **Select** (the default, V) picks and moves notes;
a drag on empty space draws a selection box. **Draw** (D) is a pencil: click an
empty spot to write a note and keep dragging to set its length. The next note
comes out as long as the last one you touched. With either tool, double-click
empty space to add a note.

| Gesture | What it does |
|---|---|
| Click empty space (Draw) | write a note, as long as the last note you used; drag to set its length |
| Click a note | select it and make its length the one new notes get (Shift adds) |
| Drag | move in time and pitch |
| Drag the right edge | lengthen or shorten |
| Double-click empty space | add a note there (either tool) |
| Right-click a note | delete it |
| Right-drag | delete every note you sweep over (one undo step) |
| Ctrl-drag empty space | draw a selection box (or use the Select tool) |
| Delete | remove the selection |
| Click / drag the ruler above the roll | move the playhead / scrub, as in the main timeline |
| Arrow keys | nudge by the snap (a bar when Snap is Bar); Shift+Up/Down moves by an octave |
| Double-click a note | type its syllable |
| Alt+click | move the playhead |
| Esc | clear the selection |
| Ctrl+A / C / X / V | select all, copy, cut, paste at the playhead |
| Ctrl+D | duplicate the selection straight after itself |
| Ctrl+wheel | zoom, keeping the beat under the pointer where it is |

The clipboard is shared between parts, so a line can be copied from one voice
into another. A paste is one undo step however many notes it holds. The roll
always reaches 32 beats past the end of the song, so there is room to write the
next phrase.

Notes sound as you click or drag them, so the editor is audible as well as
visual (**⋯ > Mute note preview** turns this off). **Snap** sets the grid, and
**⋯ > Quantize** snaps the selection (or the whole part) to it. **Transpose ▾**
moves the selection, or every note, by −12, −1, +1 or +12 semitones. The **Vel**
box and **Velocity ▾** set how loud notes are; the lane under the roll (open it
with its chevron) draws Velocity, Glide, Slide, Press and Lift per note.

A part is one singer, so it stays strictly monophonic: overlaps are trimmed
rather than refused, and a note dragged completely over another replaces it.
Each gesture is one undo step.

Editing the score moves the target that pitch correction aims at, so any clip
already tuned to that part re-renders against the new notes automatically.

---

## Adding parts

**Tracks → Add a track** (or **+ Add track** under the track list) creates a part
with an empty score of its own. Write its notes in the Notes tab, arm it, and
record over them — the same path the imported voices took.

Right-click a part's header to duplicate it (notes copied, recordings not), move
it up or down, recolour it, change its voice, edit its notes, or delete it.
Deleting a part removes it from the song but leaves the recorded audio files in
the project folder.

Each header has two more buttons on its second row: **A** picks an automation
lane to draw (below) and **T** opens the part's take lanes for comping.

---

## Arranging clips

Everything in the arrangement is done with the mouse, and every gesture
previews while the button is down and becomes one undo step on release.

| Gesture | What it does |
|---|---|
| Drag a clip | move it; drag up or down to put it on another part |
| Ctrl-drag | copy it there instead |
| Alt while dragging | turn snapping off (the grid follows the zoom) |
| Drag a clip's left or right edge | trim it — the audio stays where it is |
| Drag the small squares on its top corners | fade in / fade out |
| Click empty space | move the playhead, and clear the selection |
| Drag across empty space | box-select clips |
| Ctrl-click / Shift-click | add to or take from the selection |
| Double-click a clip | open it in the pitch editor |
| Right-click | split here, split at the playhead, duplicate, copy, cut, paste here, mute, delete, fades, vocal tools, send to sampler, follow tempo |
| Right-click empty space on a track | paste here (at the clicked beat, on that track) |
| **Clip actions** in the Clip panel | the same menu, for the selected clip |
| ← / → | nudge the selection one grid step |

With the arrangement focused: **S** splits at the playhead (the selection, or
else the selected part, or else everything), **Ctrl+D** duplicates, **M** mutes,
**Delete** removes and **Ctrl+A** selects every clip. Those keys only work in
the arrangement, so Delete in the note editor still deletes notes.

**Copy and paste clips.** Select one or more clips and press **Ctrl+C** to copy
them, or **Ctrl+X** to cut them (cut takes them out; Ctrl+Z puts them back).
**Ctrl+V** puts them down at the playhead: clips copied from one track go onto
the selected track (click a track to choose it), and clips copied from several
tracks each go back onto their own track, keeping their places relative to each
other. Right-click a clip or an empty spot on a track for **Paste here** to put
them at that beat instead. A paste is one undo step, and the pasted clips are
selected, so you can drag or nudge them straight away. Pasted clips play: where
one lands on another clip, a short overlap becomes a crossfade (as when you drag
a clip there) and a longer one plays both. Copies keep their gain, fades, tuning
and note edits; the recording itself is shared, not copied, so pasting costs no
disk space. Ctrl+C / X / V in the note editor still copy notes, and the Beat Box
keeps its own keys.

A split sounds exactly like the clip it came from: the two halves overlap by a
few milliseconds with a linear crossfade, which sums back to the original.
Pitch and timing edits follow their note into whichever half it lands in,
because they are stored against the take rather than the clip.

---

## Comping takes

Every time you record a section, the new take goes into the song and the
previous one is kept. To build one performance out of the best bits (the
**Learn** page's lesson 3 walks through this on the demo song):

1. **Select the track** (click its name): every take appears in a row of its own
   under the track, with the stretches the song is using lit up. The rows fold
   away when you select another track; the **layers** button on the header pins
   them open. Each row's header has its colour, name, five stars to rate it, a
   flag, **▶** to hear that take alone and **×** to delete it. The first row's
   **All takes** filter shows only flagged takes, or takes with enough stars.
2. **Drag across a take** to use that stretch of it. Whatever was playing there
   is trimmed back, or split round the gap, and the seams get an equal-power
   crossfade — the right curve for two different performances, so the level
   doesn't dip at the join. A **single click** on a take swaps it in for just the
   piece you clicked.
3. **Double-click** a take to use all of it. The right-click menu also has
   **Use this take for <section>** and **Use all of this take**.
4. **Ctrl+Up / Ctrl+Down** swaps the take under the playhead (or the selected
   clip) for the next one, to hear each take in exactly that spot. **Alt-drag** a
   seam on the track's own row to set its crossfade length.

Every one of these is a single Ctrl+Z.

**Loop recording.** Turn **Loop** on and press **Record**: the section repeats
until you stop, and every pass is kept as its own take (*Take 3 (pass 1)*,
*(pass 2)*, ...), all lined up at the section start. The newest complete pass is
the one you hear; the others wait in the take lanes, which open by themselves. A
pass stopped just after the loop wrapped (under a quarter of the loop) is dropped.
One Undo removes the whole loop take. With **Punch** on as well (Shift+P, the red
markers), the loop still plays round from its start, but each pass keeps only
punch-in to punch-out, so the take lanes fill with tries of just that phrase. A
punch range outside the loop is ignored and the status bar says so (each pass
then records the whole loop); one that overlaps the loop's edge keeps only the
part inside it.

**Merge the comp.** When the comp is right, right-click a take row and choose
**Merge the whole comp into one clip** (or **Merge the comp of <section> into one
clip**). It turns its pieces, with their crossfades, into one take and one clip. The tuning settings
carry over, so it sounds the same, and the source takes stay in the lanes in case
you want to comp again. Or don't flatten: keeping the comp as pieces works just as
well. Undo puts the pieces back.

A comp keeps the tuning settings of the clip it replaces, so comping doesn't
undo your pitch work. Hand edits to individual notes belong to the take they
were made on, so they don't carry over to a different take. Comping marks the
section *Comped*.

---

## Instruments and MIDI

**Tracks → Add an instrument track...** adds a part that plays its notes through an
instrument instead of being sung: the **built-in synth** (Soft, Organ, Pluck, Pad)
or a **VST3 instrument**. Write its notes in the **Notes** tab -- the same piano
roll the sung parts use -- or play them in from a MIDI keyboard. Right-click the
part's header and choose **Instrument...** to change it later.

**Finding your plug-ins.** In the instrument window:

- **Scan for plug-ins** looks in the standard VST3 folders
  (`C:\Program Files\Common Files\VST3` and its x86 and per-user versions) and in
  the places DAWs and plug-in makers commonly install to (`VSTPlugins`, Steinberg,
  Native Instruments, Cakewalk, Image-Line...), plus any folder you added. It tells
  you what it found, what would not load (32-bit plug-ins, or ones that need a
  licence) and how many VST2 (`.dll`) plug-ins it saw: Acapella Studio can only use **VST3**,
  so install the VST3 version if the maker offers one.
- **Add plug-in...** links a `.vst3` from anywhere on disk; **Add folder...** adds a
  folder to every future scan. Both are remembered.
- **Edit sound...** opens the instrument's own window to pick a patch (LABS, for
  example, starts silent until you choose one); the settings are saved with the song.
- **Free instruments you can add** lists popular free VST3 instruments: Surge XT,
  Vital, Spitfire LABS, Decent Sampler, Dexed, Odin 2, OB-Xd, TAL-NoiseMaker,
  sforzando and Cardinal. Installed ones are ticked. **Get it** opens the maker's
  own download page; install, then **Scan for plug-ins**. (Vital and LABS ask for a
  free account. Decent Sampler, like LABS, is silent until you load a sample
  library into it with **Edit sound...**.)

**Chords.** Instrument parts and melodic patterns are polyphonic: draw, paste or
play chords and they stay chords. Only the same key twice overlapping is trimmed,
as on a keyboard. Sung parts stay one note at a time.

**Only what a part uses.**
- An instrument part's header shows its instrument (click to change it) instead
  of a microphone input. It has no guide (G) or takes (T) buttons, and the Mixer
  has no MIDI/SUNG blend for it.
- Selecting a part shows the tabs it uses:
  - instrument parts: no Pitch, Takes or Beat Box;
  - beat tracks: no Notes or Pitch;
  - sung parts: no Beat Box.
- Opening a pattern or a clip still brings up its editor.

**Playing and recording a MIDI keyboard** (real-time engine). Arm an instrument part
and play: you hear it through that part's instrument, effects, fader and pan, live.
Press Record and what you play is written into the part's notes (added to what is
there; one Undo removes the take). Arm sung parts as well and they record audio at
the same time. On the classic engine the app says that MIDI needs the real-time
engine.

**A keyboard plugged in later** is picked up within a couple of seconds, for
playing, recording and MIDI learn. You don't need to restart or re-arm.

**MIDI learn.** Right-click a channel in the **Mixer** and choose **MIDI learn:
volume** (or **pan**), then move a fader or knob on your controller: it now moves
that control. **Forget MIDI controls** undoes the link. Links belong to the computer
(not the song), so they stay when you open another song.

## Automation

Press **A** on a part's header and pick **Volume** or **Pan**. The part's lane
becomes an envelope:

* **Click** to add a point, **drag** points to move them (Shift: up and down
  only, Alt: no snapping), **right-click** a point to delete it.
* Volume is a dB offset on top of the fader (−40 to +12), so the fader still
  works as an overall trim. Pan runs from hard left to hard right.
* Between points the value ramps smoothly, and it holds flat before the first
  point and after the last.

Automation is applied after each part's effects, like the fader, so drawing it
never waits on an effects pass. Choose **Off** to get back to editing clips.

---

## Tempo, time signature and key

The **TEMPO · KEY** group in the transport is always in sight, even on a
1280 px laptop: type the tempo in the **BPM** box (or press **Tap** in time),
click the key (**C major**) to pick another note or major / minor, and click
the time signature (**4/4**, or **Song → Tempo, time signature and key**,
Ctrl+Shift+B) for the rest. Both tempo and time signature can change
part-way through: add a row for the bar where the change starts (the
signature then shows a **+**).

In a narrow window, the transport's rarely used controls step aside behind a
**More** button at its right end, in this order: guide tones, monitor, click
volume, level meters, computer keyboard, record mode, punch, tap, count-in,
click and Practice. A control you have switched on (Punch, Keys, a record mode
other than New take) steps aside only after everything else.

Clips stay on their bar when the tempo changes, and recorded audio is not
stretched, so set the tempo before recording. The key is what scale-based
tuning aims at for parts with no written notes.

### Patterns: make them, then paint them into the song (as in FL Studio)

The **PATTERNS** bar above the arrangement works like FL Studio's pattern selector.

1. Press **+ Melody** to make a melodic pattern: a riff, bass line or chord part.
   It opens in the piano roll (Notes tab). Set its length with **Bars** and draw
   or play the notes in. The shaded area after the accent line is past the
   pattern's end.
2. Press **+ Drums** to make a drum pattern. It opens in the Beat Box step editor.
3. The pattern chosen in the bar is your **brush**. Click an empty spot on a lane
   to paint it there:
   - melodic patterns go on **instrument** parts (Tracks > Add an instrument
     track…) and play through that part's instrument, so the same riff can be a
     synth bass on one lane and a pad on another;
   - drum patterns go on beat tracks.
4. Drag a block's right edge to loop the pattern for longer (dashed lines mark
   each repeat), or drag it shorter to cut it off. Drag the middle to move it.
5. **Double-click** a block (or press **Edit**) to change the pattern. Every copy
   in the song plays the change at once. **Clone** makes a copy to change on its
   own, like FL's "make unique".

A block shows its notes or hits in miniature. Painting, moving and editing are
each one undo step.

### Beat Box

Beatboxing turns into drums in two steps, and you decide when the second happens.

1. **Record it like anything else.** Press Record on any part (or **● Record
   beatbox** in the Beat Box tab, which makes a beat track if you need one). You're
   counted in, the take draws itself as it comes in, and it keeps going until you
   stop — it no longer cuts off at the end of the section. Recording a section from
   the Workflow board is the one case that still stops by itself.
2. **Convert it.** Right-click the clip — or the part's name, for everything on it —
   and choose **Convert to beatbox**. "b" becomes a kick, "k" or "pf" a snare, "t"
   or "ts" a hi-hat, a held "tss" an open hat. The drums go on the same track,
   exactly as long as what you beatboxed, and your recording is muted rather than
   deleted: undo brings it back, and you can convert it again.

**Your own sounds.** Converting also keeps the cleanest example of each drum from
your take — the one the detector was surest of, loud enough, with room to ring
before the next hit — and the drums play *those*, not a synthesised kit. The row
of **Your sounds** above the grid says where each one came from:

* **▶** plays it.
* **● Re-dub** records a new one on its own: press it, make the sound once, and it
  stops by itself after a moment and keeps the loudest thing it heard. Every hit
  on that drum now uses it; nothing else changes.
* **Built-in** goes back to the synthesised sound for that drum.

A drum you never beatboxed (say, open hat) uses the built-in sound until you
re-dub it. Sounds are cut from recordings already on disk, so they cost nothing to
keep, and each can be traced back to the take it came from.

### Two ways to beatbox

The same take can be used either way, and you can try both.

**Processed — your recording, tightened.** Double-click a beatbox take (or open
it in the Pitch tab) and it opens on **Beatbox hits**: your waveform, with every hit
found and marked. Your own mouth is what plays; this just tidies it up.

* **Tighten** pulls the hits onto the grid — 0% exactly as you performed it,
  100% dead on the beat. A hit that moves shows a dashed line where you played
  it and a solid one where it now lands.
* **Drag a hit** sideways to move it by hand, up or down to set its level.
* **Right-click** a hit to silence it — a stray breath, or a double-hit — and
  right-click again to bring it back. **Double-click** hears that hit alone.
* **As performed** puts everything back. Nothing is ever written into the take:
  the recording on disk is untouched, whatever you do here.

**Sliced — your sounds, on a step grid.** Press **Slice into a drum pattern…**
(or right-click the take and choose **Convert to beatbox**). That keeps your
cleanest kick, snare and hat as a kit and plays them from a pattern in the Beat
Box tab, where you can add extra hats, paint the loop anywhere in the song, and
re-dub any sound. See *Your own sounds* above.

Use processed when the performance is right and the timing is nearly right. Use
sliced when you want to build a beat that never existed — or repeat one bar
through a whole song.

**Drums anywhere:** right-click empty space on any track and choose **Add drums
here** — pick a pattern you already have, or start a new one, which opens in Beat
Box ready to fill in.

The grid *is* the pattern. Click a cell to add or remove a hit — extra hi-hats
are a drag along the hat lane — and click a drum's name to hear it. **Quantize** sets how
firmly hits are pulled onto the grid — 100% is exactly on it, lower lets your own
timing back in — and **Swing** pushes every other step late. Neither rewrites
what you performed: both are applied on playback, so you can change them after
the take without beatboxing it again. A thin mark in each cell shows where that
hit will actually sound.

**Moving drums around** works like FL Studio's playlist. Drag a drum block to any
track or time, and drag its right edge to loop it for longer. On a beat track you
can also just click empty space to paint the pattern chosen in Beat Box. Blocks are
*copies of the same pattern*, so editing the pattern changes every block; to vary
one on its own, right-click it and choose **Make unique**. Double-click a block to
edit its pattern; Backspace or Del removes it, M mutes it.

It isn't reliable at telling drums apart on a real voice yet — snares and hi-hats
are the pair it mixes up most, and it was tuned on synthetic sounds rather than
real mouths. The grid is there to fix what it gets wrong.

### Harmonising a line you sang once

Harmonies are new vocal tracks, written by the Co-writer: right-click the take and choose
**Harmonize → new tracks...**, hear the three ideas, and Accept puts the one you choose on new
tracks. (The pitch editor's old ⋯ → Add a harmony, which stacked voices inside the take, is
retired; ⋯ → *Take the old in-take harmonies off* still removes them from older songs.)

### The EQ

**Parametric EQ** (a strip's **FX** in the Mixer > Add effect > EQ) is six bands with a curve you
work on directly rather than a row of sliders:

* **Drag across the display** to sweep out a stretch of the spectrum. The band
  that lands there is centred on it, and how *wide* you swept sets how narrow
  the band is — a thin strip gives a surgical notch, an octave gives a broad
  tilt. Drag low to duck that region, high to lift it.
* **Drag a handle** to move a band: sideways for frequency, up and down for how
  much.
* **Wheel** over a handle to narrow or widen it.
* **Right-click** a handle to switch that band off.

Each band can be a bell, a low or high shelf, or a high- or low-pass filter. A
freshly added EQ is completely flat, so inserting one never changes the sound
until you move something. The curve is drawn from the same filter coefficients
the audio goes through, at your project's sample rate — what you see is what you
are hearing, not an artist's impression of it.

**Detect from the recordings** works the key out from what has actually been
sung, rather than from the written parts — useful when a song was learned by ear
and never written down. It only fills the boxes in; nothing is saved until you
press OK, so you can try it without losing the key you had. It weighs each note
by how long it is held and how sure the analysis was, ignores muted clips and
takes you never used, and will say it cannot tell rather than guess: two or
three notes are not a key, however long you hold them. Since the key decides
what every untuned part gets corrected towards, a confident wrong answer would
be worse than no answer.

---

## Editing sections

Sections are a contiguous run of spans, so the arrangement can never end up
with a hole in it or two sections claiming the same bar.

* **Drag the line** between two sections in the ruler to move it — both sides
  follow. It snaps to whatever the zoom can show: bars when zoomed out, then
  beats, then sixteenths as you zoom in. Hold **Alt** to drop it exactly where
  you like. The preview line shows where it will land.
* **Right-click** the ribbon to rename, split at that point, merge with the
  next one, add or delete.

### Where the song starts

Music does not always begin on a bar line. A MIDI file with a pickup, or one
exported starting part way through a bar, used to leave every bar line, section
edge and snap point out of step with what you hear.

**If the song starts with a lead-in** — say two beats of singing before the first
ONE — use **Song → Where the song starts (lead-in)…**. Say how many beats come
before the first downbeat, then pick how to count them:

- **Add silence in front, so bar 1 is a whole bar.** Everything moves later
  together — notes, recordings, sections, drums — so the count is
  `· · 3 4 | 1 2 3 4`. Bar 1 has two beats of silence and ends with the lead-in.
  This is the one to use if you'll record from the top with a count-in.
The dialog shows the count as you change it. It is one undo step.

To make a bar start at a spot you choose: **Song → Bar 1 starts at the
playhead** (Ctrl+Shift+1), the ruler's right-click **Bar 1 starts here**, or
**Song settings → Song start**. Importing a MIDI file sets it for you from where
the music actually starts.

Nothing is allowed before bar 1, so the whole song moves later with it — notes,
recordings, sections and drums together — until the playhead's spot lands on a
bar line; the status bar says how far it moved. The ruler, snapping, the position
readout and the count-in all line up afterwards.
* **Right-click a section in the Sections panel** on the left to rename it, play
  it, add one after it, merge it with the next, or delete it.
* **+ Add a section** at the bottom of the Sections panel appends one.
* Deleting a section gives its span to its neighbour rather than leaving a
  gap, and clips re-file themselves into whichever section they now sit in.

---

## Tuning

Open the clip in the Pitch tab and press **Auto-tune** (the Clip panel on the right keeps its timing and level).

**Presets** — *Off*, *Gentle*, *Standard*, *Tight*, *Hard*. Standard is the usual
choice for a stacked background part; Gentle keeps all the character; Hard is the
deliberate robot effect.

**What the controls do**

| Control | Effect |
|---|---|
| Target | the written part (MIDI) is the good one; scale mode is for parts with no score |
| Strength | how far towards the target the note centre moves |
| Retune speed | how quickly the correction arrives — low is fast and obvious |
| Keep vibrato | 1 keeps the natural wobble, 0 flattens it |
| Fix drift | how hard slow flat/sharp movement *inside* a note is pulled in |
| Max move | notes further off than this are left alone as intentional |
| Formant shift | moves the vowel character without moving the pitch |

The corrector splits your pitch track into a slow *centre* and an expressive
*residual*, moves only the centre, and adds the residual back. That is why full
strength can still sound like singing.

**Timing** works the same way: sung onsets are matched to the written notes and
nudged a fraction of the way, capped, then smoothed into a gentle warp.

**Pitch tab** — see the notes, the pitch you will hear, the written targets and
the sibilants together, and edit notes by hand (see *Playing the pitch editor*).
Per-note edits sit on top of the automatic correction.

**Tune → Tune this section** (Ctrl+T) switches correction on for everything in the
section at once and marks those cells *Tuned*.

---

## Mixing

- Each part gets a starting chain on import, chosen by its role.
- Choral parts route to a **Choir** bus for shared compression and reverb; leads go
  straight to master.
- The **Effects** tab edits whichever channel you point it at — click **FX** on a
  mixer strip.
- Built-in effects cover EQ, gate, compressor, de-esser, multiband, reverb (algorithmic
  and convolution), delay, chorus, phaser, saturation, width and limiting.
- **Any VST3 you own** can be loaded into any chain.
- **Sends and returns.** Click **+ Bus** at the end of the mixer for a *Reverb
  return*, a *Delay return* (the effect fully wet) or an empty bus. Then click
  **SEND** on a part's strip to choose how much of the part goes to each bus.
  - Sends are *post-fader* by default: after the part's effects, fader, pan and
    automation. Turn the part down and its reverb goes down with it.
  - Press **Pre** to send from before the fader instead. The part's sound after its
    effects goes in, centred, at the send's own level.
  - A muted part sends nothing.
  - Right-click a bus to remove it. Anything routed into it goes back to the
    master, and sends to it are removed. Undo brings it all back.
- **Sidechain.** The Compressor and Noise Gate can listen to another part instead of
  their own: pick the part in their **Sidechain** box. Use this to duck a pad under
  the lead, or to gate a part by the beatbox.
  - The key is the other part after its effects and before its fader, so its fader
    doesn't change the ducking.
  - A muted key part keys nothing: a keyed gate stays shut.
  - Works on parts and buses.
- **Delay compensation.** Effects that delay the sound (a limiter's lookahead, pitch
  shifting, some VST3s) are lined up across every part, bus, send and sidechain. A
  delayed part stays in time with the rest.
- Master presets: *Transparent*, *Loud*, *Warm*. Export normalises to a LUFS target
  and never exceeds the true-peak ceiling.

---

## Export

**File → Export** writes the whole song, a single section, or stems (one file per
part). WAV 16/24/32-float, FLAC, or MP3 at a constant 320 kbps. MP3 can't carry
more than 48 kHz, so a project running at a higher rate is resampled to 48 kHz
for MP3 only.

---

## Claude, your producer at the desk

**AI → Talk to Claude** (Ctrl+Shift+K; Ctrl+K is the command finder) opens a chat at the side of the window. Ask for
anything in the song in plain words: *"pan the altos a little left and put some
reverb on the chorus"*, *"label bars 9 to 16 as the bridge"*, *"bring the bass up
2 dB and make it warmer"*, *"put this WAV on a new track at bar 5"*. Claude looks
at the song, makes the change and says what it did. **Each request is one undo
step**: Ctrl+Z takes it back.

- **Talk instead of typing:** hold **Hold to talk** (or press Ctrl+Space in the
  panel) and speak; let go to send. It listens through the input the app already
  has open (your Yeti or interface), and the words are recognised offline by the
  AI engine's Whisper model.
- **Threads:** every conversation is kept. Pick one from the list to carry on,
  or press **New**.
- **It can grow the app:** when something can't be done with the app as it is,
  Claude writes a small extension (a new menu item, panel, effect...) and loads
  it at once. Extensions load again at every start. Each one is logged with its
  full code in `CHANGES-FOR-DEVELOPER.md`
  (**Claude → Open the log of features Claude added**), ready to be folded into
  the main source.
- **Setting it up:** **Claude → Claude settings...** Turn it on and choose how it
  connects:
  - **My Claude subscription (Pro / Max)**, the default. Requests run in your
    own Claude Code, which you sign in to with your Claude account (run
    `claude` in a terminal once). They count against your plan like any
    Claude Code use. The app never sees or stores your login, because
    Anthropic doesn't allow apps to. It starts your installed Claude Code
    headless, with Claude Code's own shell and file tools switched off. The
    only tools Claude gets are the app's, through a local connector
    (`acapella/core/claude_code.py`). Any `ANTHROPIC_API_KEY` is kept away from
    it, so the plan is used, not the API.
  - **Anthropic API key**, billed by use (console.anthropic.com → API keys).
    The key is kept in Windows Credential Manager (macOS: Keychain), not in a
    file.

  **Test the connection** sends a one-word request to check that it really
  answers. You can also choose the model (Opus 5.5 by default) and how hard it
  thinks, and tick **Ask me before Claude changes anything** to approve each
  change.

---

## Keyboard

| Key | Action |
|---|---|
| Space | play / pause |
| Return | stop and return to the section start |
| R | record the selected section |
| P | play the selected section |
| L | switch between Song and Loop |
| C | metronome |
| Alt+← / Alt+→ | previous / next section |
| S | split clips at the playhead (arrangement) |
| Ctrl+C / Ctrl+X / Ctrl+V | copy / cut / paste clips at the playhead (arrangement) or notes (note editor) |
| Ctrl+D | duplicate clips (arrangement) or notes (note editor) |
| M | mute / unmute clips (arrangement) |
| Delete | delete clips (arrangement) or notes (note editor) |
| Ctrl+A | select all clips (arrangement) or notes (note editor) |
| Ctrl+Shift+D | duplicate the selected part |
| Ctrl+Alt+↑ / ↓ | move the selected part up / down |
| Ctrl+Shift+B | tempo, time signature and key |
| Ctrl+T | tune this section |
| Ctrl+0 / Ctrl+9 | fit song / fit section |
| Ctrl+wheel | zoom, holding whatever is under the pointer still |
| Ctrl+Shift+1 | bar 1 starts at the playhead |
| Ctrl+Alt+M | the mixer |

### Your own keys, or FL Studio's or Ableton's

**Edit > Keyboard shortcuts...** lists every menu command with its key.
- **Scheme**: start from *Acapella Studio* (the table above), *FL Studio* or *Ableton Live*.
  - FL Studio: F7 piano roll (the Notes tab), F9 mixer, Ctrl+M metronome,
    Ctrl+R export, Ctrl+B duplicate.
  - Ableton Live: F9 record, Ctrl+L loop, O metronome, Ctrl+E split, 0 mute clips,
    Ctrl+T / Ctrl+Shift+T new part / new instrument part, Ctrl+Shift+R export.
  - Whatever a scheme takes over moves out of the way, so no key does two things.
- **Change any key**: click its box and press the new key. Your keys stay on top
  of whichever scheme you pick. **Reset my changes** forgets them.
- A key used twice is named in orange, and OK stays greyed out until it's fixed.
  Two commands on one key would make Qt trigger neither.
- Keys inside the Notes and Pitch editors (arrows, Ctrl+A/C/X/V there) aren't in
  the list; they work the same in every scheme.

### Templates

**File > New song from a template...** starts a song that is already set up:
- **SATB choir**: soprano, alto, tenor and bass into a choir bus, with a hall
  reverb return they all send to.
- **5-part pop a cappella**: lead, three harmonies, vocal bass and vocal
  percussion, with reverb and delay returns. The backing bus's compressor is keyed
  by the lead, so the backing ducks a little under it.
- **Vocal band**: lead, tenor, baritone, vocal bass and vocal percussion, with a
  room reverb.

**File > Save as template...** keeps the open song's layout as a template of your
own: its parts, buses, sends, effects, master, tempo, key and sections. Its
recordings, notes and automation are left out. Your templates appear in the same
list, in a `templates` folder in Acapella Studio's settings folder.

### Autosave and crash recovery

A saved song is written back to its folder a few seconds after every change. A
song you haven't saved yet has no folder, so Acapella Studio keeps a recovery copy of it
in its settings folder on the same schedule. If Acapella Studio closes without warning (a
crash, a power cut, a forced quit), the next launch says so and offers to
**Reopen** what you were working on. A saved song opens from its folder; an
unsaved one comes back as it was, still unsaved, so save it then. A normal exit
leaves nothing behind.

### Song or Loop

Next to the section box in the transport are **Song** and **Loop**, FL Studio's
song/pattern switch. **Song** plays from the playhead to the end. **Loop**
repeats the section you are working on, over and over, and nothing else. Space
obeys whichever is lit, and **L** flips between them.

---

## How it is built

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The short version:

- **Nothing is destructive.** Takes on disk are never modified. A clip is a
  description of how to trim, warp, retune and process a slice of a take.
- **Rendering is offline; the audio callback is thin.** A background thread renders
  the whole mix into one array; the realtime callback only slices it, adds the click
  and the input monitor, and captures. That is why a Python DAW can run at a 256-frame
  buffer without glitching.
- **Everything expensive is cached by content hash.** Pitch detection, corrected
  clip audio and each part's post-effects buffer are all cached. Level, pan and the
  MIDI/voice crossfade are applied *after* that buffer, so a fader move does not
  re-run a single effect.
- **The section you are working on renders first.** Track audio is computed once for
  the whole song and sliced, so re-rendering one section is a slice plus the master
  chain. On a six-part two-minute song: a fader move costs about 140 ms to hear in a
  four-bar section, 530 ms in a sixteen-bar one, and 1.7 s for the whole song, which
  lands a moment later. Bursts of edits are coalesced into one render.

### Diagnostics

```bash
.venv\Scripts\python.exe tools\audio_check.py --record 3
```

Lists every device, negotiates a working configuration, plays a tone, records, and
reports peak level and xruns. Run it before blaming the app.

### Tests

See **Running the tests** near the top for the commands. In short:
`pytest -n auto` for the suite, `pytest -m bench` for the performance budgets.

The suite covers the score model, the PSOLA engine (verified by measuring the pitch of
what it produces), correction and quantization, the render pipeline, the controller and
an offscreen pass over every Qt view.

On top of that sit four checks aimed at the way this app fails, which is quietly —
audio at a plausible level that is subtly wrong, rather than an exception:

- windowed renders are asserted to match full ones, by energy profile rather than
  by total level;
- a golden fingerprint of a fixed mix catches changes that alter how it sounds
  without breaking anything else;
- performance budgets guard the cost of an edit;
- and invariants nothing else states — chiefly that the engine and the project
  measure time at the same rate.

## License

Copyright © 2026 BRUH Automation.

Acapella Studio is free software: you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation, version 3. It is distributed in the
hope that it will be useful, but WITHOUT ANY WARRANTY; see [LICENSE](LICENSE) for details.

Contributions are welcome under the terms in [CONTRIBUTING.md](CONTRIBUTING.md). "Acapella Studio" is the
project's name: a modified version you distribute must use a different one ([TRADEMARKS.md](TRADEMARKS.md)).
