# Developing Acapella Studio

Notes for running Acapella Studio from source and working on it. Other developer documents:
[ARCHITECTURE.md](ARCHITECTURE.md) (how the app is designed), [../CONTRIBUTING.md](../CONTRIBUTING.md),
[../engine/README.md](../engine/README.md) (the real-time engine),
[../packaging/README.md](../packaging/README.md) (building installers and releases) and
[../ai/README.md](../ai/README.md) (the AI engine). For using the app, see the
[manual](guide/manual.md).

## Running from source

Most people should [download the installer](https://github.com/bruhautomation/acapella-studio/releases/latest) instead. To run the code itself on
Windows, after making `.venv` and installing `requirements.txt`:

```bash
"Acapella Studio.bat"
```

or

```bash
.venv\Scripts\python.exe main.py
```

## On a Mac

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
- **AI > Set up AI features** works from source too, if `uv` is installed (it is in
  `packaging/requirements-build.txt`). To work on the engine itself, give `ai/` its own
  environment, made the same way with `ai/requirements.txt`. On Apple-silicon Macs its models run on the GPU
  (`mps`). If one misbehaves there, start the app with `ACAPELLA_DEVICE=cpu`.
- PDFs exported from notation software need nothing extra. Scans and photos of
  music need Audiveris, which the installers include. From source, unpack it as
  `ai/vendor/audiveris/Audiveris.app`.

## Running the tests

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

## What the tests cover

See *Running the tests* above for the commands. In short:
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

## Diagnostics

```bash
.venv\Scripts\python.exe tools\audio_check.py --record 3
```

Lists every device, negotiates a working configuration, plays a tone, records, and
reports peak level and xruns. Run it before blaming the app.

## How it is built

See [ARCHITECTURE.md](ARCHITECTURE.md). The short version:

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
