# Changelog

What changed in each version of Acapella Studio, newest first. The app shows a version's section in
**Help > What's new**, once after an update, and the release notes on GitHub carry the same text.

## 0.5.0 (2026-12-27)

**AI features with one button.** **AI > Set up AI features** downloads and configures everything for AI voices,
importing from a recording, Arrange my melody and speaking to the assistant. You choose nothing and need no
account. It downloads 6 to 9 GB, you can keep working meanwhile, and if it is cut off it carries on where it
stopped. Acapella Studio offers it once, the first time it starts.

**Reads sheet music right away.** PDFs, MusicXML, scans and photos of music: the readers are now part of the app.

**Updates install themselves.** Acapella Studio downloads a new version in the background and installs it when you
close the app, on Mac as well as Windows. It never interrupts a recording, and nobody needs a GitHub account. Turn
it off with Help > Check for updates automatically.

**Easier to install on a Mac.** The disk image opens as a window that shows what to do: drag Acapella Studio onto
Applications, and approve it the first time. If you open the app straight from the download, it offers to install
itself. macOS may ask for the microphone once more after this update, and then remembers.

If you have 0.4.0 on a Mac, download this version by hand one last time. After that, updates come by themselves.

## 0.4.0 (2026-12-26)

**Simple and Advanced modes.** A switch at the right end of the header. Simple, the default, shows what you
need to record, tune and mix. Advanced adds time signatures and tempo changes, tap tempo, record modes,
automation and more. Your song and your keyboard shortcuts are the same in both.

**Choose a part of the song by dragging.** Click the bar numbers to move the playhead; click and drag along
them to choose a part, then press Record this part or Loop this part. Alt+drag scrubs, as a plain drag used to.

**Buttons that look on or off.** A button that is switched on is now filled light purple. The purple outline
is gone.

**Quieter defaults.** Monitor and the metronome start off, including once in songs you already have. The
count-in still clicks.

**Only what applies.** Beatbox tools show only on vocal percussion tracks, a track's input box only when your
interface has more than one input, and the Glide, Slide, Press and Lift lanes only for instruments.

**The demo song sounds like singing.** *Harmony Road*, the song the lessons use, has new voices that sing the
words, a new hand-written four-part harmony, and vocal percussion that builds from the verse to the chorus.
If you opened the demo before, your old copy is kept, and File > Open demo song now opens the new one.

**A keyboard map.** A picture of the keyboard that shows what every key does, including the keys that play
notes. Open it with Map beside Keys, Help > Keyboard map, or F3.

**Fewer freezes.** The window no longer waits for the audio engine to start, for a long imported recording to
preview, or for a plug-in to load while you edit.

**Fixes.**
- Deleting a part no longer silences clips you copied from it onto other parts.
- An autosave that fails is tried again.
- Aligning to a silent take says there is nothing to align, instead of failing.
- The Co-writer's Play follows edits you made after it suggested its ideas.

## 0.3.0 (2026-12-21)

**A simpler song library.** File > Song library now holds 25 very simple songs, every one in four-part
harmony (Soprano, Alto, Tenor, Bass), instead of 360 longer pieces. There is Happy Birthday, Twinkle
Twinkle, Row, Row, Row Your Boat (sung as a four-voice round), Amazing Grace, and Christmas songs such as
Jingle Bells, Deck the Halls and Silent Night, each just the first verse and chorus. Songs you already
opened from the old library are yours and stay as they are.

**A take card you can't miss.** After each take, a card in the lower middle of the window offers Keep,
Discard and Go again. It stays for 15 seconds, and waits while the mouse is over it. The take is kept
unless you choose otherwise, and Ctrl+Backspace still discards it later.

**Transposing.**
- The Pitch editor has a Transpose section: up or down a semitone or an octave, for the selected notes or
  for every note.
- The Notes roll's Transpose menu lists the moves from highest to lowest.

**The Pitch editor's view.**
- It opens on the notes you sang, and always shows at least an octave.
- Zooming the timeline zooms the Pitch editor to the same scale.

**The Co-writer plays every part.** Play now sounds an idea together with everything else in the song,
written parts included. Solo plays the idea on its own.

**Safer voice files.** Imported AI voices are loaded as data only, so a voice file cannot run code. This
is in the AI engine, which is a separate download.

## 0.2.0 (2026-12-14)

The first public release: free and open source under the GNU GPL v3.

**The name is Acapella Studio again.** For a while the app was called Strata. Nothing is lost: the first
time it starts, your settings, Claude conversations and saved Claude key are carried over, and
`Documents\Strata` (your songs) becomes `Documents\Acapella Studio`. Voices exported as `.stratavoice`
still import.

**Updates from inside the app.** Help > Check for updates looks for a newer version on GitHub, shows what
changed, and on Windows downloads, checks and installs it (asking about unsaved changes first). It checks
once a day by itself; turn that off in the Help menu. Help > What's new shows this list.

**Honest notes on the tools that guess.** Arrange my melody, Import from a recording, sheet music, AI
voices, voice training, Beat Box conversion, the Co-writer and Claude each have a small "How this works"
badge: how the tool works, what to expect, and what helps. Their menu entries say "Experimental".

**Better at hearing your singing.**
- Arrange my melody (from a file or "Sing it now") now splits two syllables sung on one note
  ("twin-kle"), folds scoops and slides into the note they lead to, fixes octave slips and ignores faint
  leakage between phrases. On a real-choir test set (Dagstuhl ChoirSet) it finds 61% of the notes
  exactly, up from 48%.
- Import from a recording uses the same clean-up for each separated singer (note accuracy 25% -> 29%;
  separating a mixed recording is still the hard part, so treat the result as a draft).

**Also new:** Help > About Acapella Studio (version, licence, credits).

## 0.1.0 (2026-12-13)

The first installable build (as Strata), for testing on one PC: recording and comping, the pitch editor
and auto-tune, the mixer and effects, VST3 instruments, MIDI and sheet-music import, the Co-writer and
Arrange my melody, AI voices, Beat Box, Practice, the Claude assistant, and hands-on lessons (F1).
