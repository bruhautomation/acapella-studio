# Acapella Studio
![Acapella Studio](resources/acapella_studio_wordmark.png)

*Be the whole choir.*

**📖 Full documentation: [bruhautomation.com/acapella-studio](https://www.bruhautomation.com/acapella-studio/)**

A free DAW built for one job: turning a MIDI score of an a cappella arrangement into a
finished recording, one section and one part at a time.

You import the score, the app splits it into parts, and from then on it knows what
every part is *supposed* to sing. That is what makes the rest work: pitch correction
targets the written note rather than the nearest semitone, quantization aligns to the
written rhythm rather than a blind grid, and a progress board tracks every part in
every section so you always know what to sing next.

It is for singers who arrange and record a cappella music, including people who have
never used a recording program: the app has hands-on lessons. It runs on Windows and
on Macs with Apple silicon. [Download it](#download) or read the [manual](docs/guide/manual.md).

![The Acapella Studio window: tracks and takes above, the Notes piano roll below](docs/guide/img/overview.png)

## What it does

- **Starts from a score or a recording.** Import a MIDI score, sheet music (PDF or
  MusicXML) or an a cappella recording, or open one of the simple four-part songs
  in the song library. Each part becomes a track that knows its written notes.
- **Records one section at a time.** Count-in, every take kept, comping from the
  best bits, loop and punch recording, and a Sections page that shows what is done.
- **Tunes to the written note.** The Pitch editor shows each sung note beside the
  note it should be. Auto-tune has presets, and every note can be edited by hand.
- **Helps you write.** The Co-writer offers harmonies and other ideas as ghost
  notes you can hear before you accept one (one undo step). Beat Box turns
  beatboxing into drums.
- **Plays other sounds too.** Instrument tracks use the built-in synth or a VST3
  plug-in, played from the piano roll, patterns or a MIDI keyboard.
- **Mixes and exports.** Buses, sends, sidechain, built-in effects and any VST3
  you own. Export the song, one section or stems as WAV, FLAC or MP3.
- **Has an optional producer.** Talk to Claude in plain words to change the song;
  each request is one undo step.
- **Never changes a recording.** Takes on disk are not modified, and every edit
  can be undone.

![The Pitch editor: sung notes against the written targets](docs/guide/img/pitch_editor.png)

Arrange my melody, AI voices, importing from a recording and speaking to the
assistant use AI models that run on your own computer. **AI > Set up AI features**
downloads and configures them with one button (6 to 9 GB, no account).

## Download

### **[Get the latest version from Releases →](https://github.com/bruhautomation/acapella-studio/releases/latest)**

Every version is published on this repository's
[**Releases**](https://github.com/bruhautomation/acapella-studio/releases) page. Open the newest
one and download the file for your computer from its **Assets** list, at the bottom:

| Your computer | Download | Then |
|---|---|---|
| **Windows** 10 or 11, 64-bit | `AcapellaStudio-<version>-setup.exe` | Run it. Windows may say the publisher is unknown (the installer isn't code-signed yet): choose **More info → Run anyway**. |
| **Mac** with Apple silicon (M1 or later), macOS 11+ | `AcapellaStudio-<version>.dmg` | Open it and drag **Acapella Studio** into **Applications**. The first time, macOS says it can't check the app (it isn't signed by Apple): choose **Done**, then **System Settings → Privacy & Security → Open Anyway**. Allow the microphone when asked. (Or use [one line in Terminal](#mac-one-line-in-terminal), which skips the approval.) New on Mac, so please [report anything odd](https://github.com/bruhautomation/acapella-studio/issues/new/choose). |

You don't need anything else: no Python, no Git, no GitHub account. Once it's installed,
Acapella Studio keeps itself up to date: it downloads a new version in the background and
installs it when you close the app. (**Help → Check for updates automatically** turns that
off. Version 0.4.0 on a Mac can't do this yet, so download the next version by hand once.)
Each release also has `SHA256SUMS.txt`, a checksum for every file.

### Mac: one line in Terminal

This installs the newest version into Applications and opens it. Paste it into **Terminal** and press Return:

```bash
curl -fsSL https://raw.githubusercontent.com/bruhautomation/acapella-studio/main/packaging/install-mac.sh | bash
```

## First steps

- **Press F1** (or choose **Help > Learn Acapella Studio**) for eight short, hands-on
  lessons: finding your way around, recording, comping, punch-in, tuning, writing a
  harmony, mixing, and saving and sharing. They run on a fresh copy of the demo
  song, so your own songs are never touched.
- **File > Open demo song** opens *Harmony Road*, a short original song with sung
  voices and vocal percussion. Select a track, press **Ctrl+T** (Tune this section)
  and listen.
- **Help > Quick tour** is a one-minute look at the window, and **Help > Glossary**
  explains the words the app uses.
- To start your own song, follow
  [First run with your own score](docs/guide/manual.md#first-run-with-your-own-score-in-order)
  and [Audio setup](docs/guide/manual.md#audio-setup--do-this-once) in the manual.

## Guides

- [Quick Start](https://www.bruhautomation.com/acapella-studio/quickstart/) and
  [User Guide](https://www.bruhautomation.com/acapella-studio/guide/) (step by step, online).
- [Manual](docs/guide/manual.md): every part of the app, from importing to export.
- [The writing and AI tools](docs/guide/writing-and-ai-tools.md): the Co-writer,
  Arrange my melody, AI voices, Beat Box and Practice, with recipes.
- [Development notes](docs/development.md), [architecture](docs/ARCHITECTURE.md) and
  the [changelog](CHANGELOG.md).

## Run from source

Most people should use the installer. To run the code on Windows, make a `.venv`,
install `requirements.txt`, then:

```bash
.venv\Scripts\python.exe main.py
```

and run the tests with:

```bash
.venv\Scripts\python.exe -m pytest -n auto
```

Setting up on a Mac, benchmarks, the golden render test and diagnostics are in
[docs/development.md](docs/development.md). The real-time engine is in
[engine/README.md](engine/README.md) and building installers in
[packaging/README.md](packaging/README.md).

## Contributing and security

Bug reports and ideas are welcome as GitHub issues (Help > Report a bug... collects the
log). Code contributions: [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems
privately, as [SECURITY.md](SECURITY.md) describes.

## License

Copyright © 2026 BRUH Automation.

Acapella Studio is free software: you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation, version 3. It is distributed in the
hope that it will be useful, but WITHOUT ANY WARRANTY; see [LICENSE](LICENSE) for details.

The projects it is built on are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Contributions are welcome under the terms in [CONTRIBUTING.md](CONTRIBUTING.md). "Acapella Studio" is the
project's name: a modified version you distribute must use a different one ([TRADEMARKS.md](TRADEMARKS.md)).

For a while it was called *Strata*: songs in `Documents\Strata`, settings and a saved Claude key
are carried over the first time it starts.
