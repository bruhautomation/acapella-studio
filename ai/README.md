# Acapella Studio — AI engine and Acapella Studio Voice Lab

This folder is the AI side of Acapella Studio, with its own Python environment (`.venv`, PyTorch) and models (`models\`, about 5 GB). Everything runs on this PC: nothing is downloaded or uploaded while you use it, and no accounts are needed.

**To use the AI features you don't need this page:** in Acapella Studio, choose **AI > Set up AI features**. The rest is for working on the engine.

It does two jobs:

1. **The transcription engine behind Acapella Studio's _File → Import from a recording..._** The DAW runs it as a separate process (`core\ensemble.py`). You never start it yourself.
2. **Acapella Studio Voice Lab**, a browser companion app: record your voice, then hear every part of a song sung in it. **Start:** double-click **`Acapella Studio Voice Lab.bat`**. Your browser opens at http://127.0.0.1:7860. Close the black window to quit.

## The transcription engine

`core\ensemble.py`: an a cappella recording in, one MIDI part per singer out.

1. **SepACap** (ETH Zurich, 2025) separates the singers: lead, soprano, alto, tenor, bass and vocal percussion. About 4× faster than real time on the RTX 2070 Super, using 4 GB of video memory.
2. **RMVPE** follows each singer's pitch every 10 ms.
3. The pitch curves become notes:
   - One tuning offset is applied for the whole group.
   - A note holds through vibrato and scoops, and through breaths up to 250 ms.
   - Notes split on a new syllable.
   - Short notes far outside a part's range (leaks from another singer) are dropped.
4. Beatbox hits become kick, snare and hi-hat. The tempo and key are detected, and the notes are delayed slightly so the beats sit on the bar grid.

It writes `parts.mid`, `stems\<part>.wav`, `stems\Original.wav`, `curves.npz` (the raw pitch curves) and `result.json`.

```
.venv\Scripts\python -m core.ensemble "song.mp3" -o OUTPUT_FOLDER
```

### How good it is

`tests\benchmark_dcs.py` grades the engine against real quartets whose notes are known. The data is the Dagstuhl ChoirSet: one singer per part, recorded with a room mic, with the score's notes aligned to the recording. The files go in `testdata\dcs\`; the script's header says which.

| Engine | Exact note (share of sung time) | Right note, any octave | Notes with the right start and pitch |
|---|---|---|---|
| Previous engine (Demucs + Basic Pitch + voice assignment) | 43% | 46% | 26% |
| **Current engine** (SepACap + RMVPE) | **51%** | **54%** | 25% |
| Ceiling: each singer's own isolated mic | ~72% | | ~50% |

The ceiling is below 100% because these singers drift by up to a third of a semitone, and the score alignment is approximate. The rules that turn pitch into notes were tuned on two takes and checked on a third (`tests\sweep_voicing.py`).

On Pentatonix's "Mary, Did You Know?", every part now follows one singer from start to finish. The old engine split by "highest note at each moment", so the melody jumped between parts. The bass went from 106 notes with octave jumps to 224.

Weakest spots: the alto and tenor (they are hardest to separate), and note starts. Correct these by ear in Acapella Studio with the SOURCE slider.

## The sheet-music reader

`core\omr.py`: sheet music in, one MIDI track per part out. It backs Acapella Studio's **File → Import sheet music**.

- **MusicXML / .mxl:** converted directly, exactly.
- **PDF / images:** read by **Audiveris 5.11**, which the installers include (`packaging\extras.py`); from source it lives in `vendor\audiveris`, with its own Java. Tesseract's English data in its `tessdata` folder reads lyrics and part names.
- **Clean-up after Audiveris:**
  - Pages larger than A4 are scaled down to fit, since Audiveris skips anything over 20 megapixels.
  - Parts that Audiveris split up (because of hidden staves or labels that change from page to page) are rejoined, matching each system's staves to the full layout.
  - Every bar's start comes from all the parts together, so one misread rhythm stays inside its bar.
  - Tied notes are joined, and two-voice staves are split into two parts.

```
.venv\Scripts\python -m core.omr "score.pdf" -o OUTPUT_FOLDER
.venv\Scripts\python tests\test_omr.py --pdf      # accuracy against Bach chorales with known notes
```

Last measured: MusicXML exact (100%); PDF 616/617 notes exactly right (99.8%); lyrics 62–92% of syllables.

Clarity-OMR (2026, a single-author research model) was considered. It is only tested on solo piano scores, its author reports trouble with multi-staff layouts, and it would add about 1 GB of models, so Audiveris stays.

## Acapella Studio Voice Lab

### 1 · Song → parts
Drop in an a cappella recording. The same engine runs, plus lyrics (Whisper). You get:
- `<song> - all parts.mid` and `parts\*.mid`
- the separated `stems\`
- `piano roll.png`
- a printable score with lyrics: `<song> - sheet music.html`, and `.musicxml` for MuseScore

To *see, edit, solo and practise* the parts, use Acapella Studio's **File → Import from a recording...** instead.

### 2 · My voice
Sing 10–20 seconds of something you know well, with clear words and no music. You can record in the app, record in the browser, or upload a file. The app builds a voice profile in `voices\<name>\`. No training is needed: the singing model imitates your voice from that clip.

**Microphones:** the device list puts the **Blue Yeti** and **Focusrite** (Scarlett, Clarett, Vocaster) at the top, marked ★. Click ⟳ after plugging one in.
- **Blue Yeti**: set the pattern to cardioid and sing into the front (logo side). It's a stereo USB device; the app uses both channels.
- **Focusrite**: mic in input 1, 48V on for a condenser mic. **Input = Auto** keeps the input that has your voice, so a mic on input 1 isn't halved by a silent input 2. You can also pick Input 1 or Input 2 yourself.
- Avoid "NVIDIA Broadcast"/RTX Voice as the input. Their noise removal smears singing.
- After each take the app reports the level and warns about clipping or a take that's too quiet.

### 3 · Sing it in my voice
Pick a song from step 1, or import any multi-track MIDI file, and pick your voice. For each part, choose:
- **Lyrics**: `song lyrics` (words matched to that part's notes), `ooh`/`ah`/`oh`/`mm`/`doo`/`dum`/`la`, or `custom` (type the words; one line per phrase works best).
- **Octave**: `0` keeps the real harmony. Use `-1`/`+1` to move a part into your range.

**✏️ Fix the words for a part:** shows the words matched to each part, one line per phrase. Correct misheard words and press Save. If a line keeps the same number of words, each word stays exactly on its note.

You get each part as a WAV stem, a stereo **full mix**, and a **minus-one** mix for every part (everyone except you) to practise against. Everything is saved in `projects\<song>\sung\<voice>\`.

Speed: **Draft** sings each part about 3× faster than real time. **Good** is about 1.5×. **Best** is slower again.

**Clean audio:** the singing model occasionally produces a random click. Voice Lab re-sings a phrase that comes out with a big spike, smooths any remaining spikes, fades every phrase, and runs every file through a limiter with 1 dB of headroom. `tests\audio_health.py <folder>` scans outputs for clipping, static bursts and garbled stretches.

## What's inside (all free and open source)

| Job | Model / library | License |
|---|---|---|
| Singer separation | SepACap (Lanzendörfer et al., ETH Zurich, 2025) | weights MIT; code: no license stated in the repository |
| Pitch per singer | RMVPE (Wei et al., 2023), weights from the RVC project | Apache-2.0 code / MIT weights |
| Lyrics | Whisper large-v3-turbo (OpenAI) via faster-whisper | MIT |
| Reading sheet music (PDF) | Audiveris 5.11 (bundled Java runtime) + Tesseract English data | AGPL-3.0 / Apache-2.0 |
| PDF page fitting, test PDFs | PyMuPDF | AGPL-3.0 |
| Singing in your voice | SoulX-Singer (Soul AI Lab) | Apache-2.0 |
| Sheet music | music21 + Verovio | BSD / LGPL-3.0 |
| Words → phonemes | g2p_en + CMUdict | Apache-2.0 / BSD |
| Mic recording | sounddevice / PortAudio | MIT |
| Voice Lab app | Gradio | Apache-2.0 |
| Previous engine (`core\transcribe.py`, kept only for `benchmark_dcs.py --old`) | Demucs, Basic Pitch, pYIN | MIT / Apache-2.0 / ISC |

`vendor\sepacap` is SepACap's code, unchanged. `vendor\rmvpe` is RMVPE's network code, configured for the RVC weights (128 mel bands, no timbre filter). `vendor\soulxsinger` is SoulX-Singer's inference code, with `llama.py` rewritten in plain PyTorch.

## Limits

- Transcription is a first draft: about half of the sung time is on exactly the right note on real quartets. The bass is the most reliable part; alto and tenor are the least.
- English lyrics.
- The voice copy comes from one short clip. A cleaner, longer (15–20 s) take in your natural range gives a closer match.
- Use your own voice, or voices you have permission to use.
