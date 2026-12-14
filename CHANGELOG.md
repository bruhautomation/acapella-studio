# Changelog

What changed in each version of Acapella Studio, newest first. The app shows a version's section in
**Help > What's new**, once after an update, and the release notes on GitHub carry the same text.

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
