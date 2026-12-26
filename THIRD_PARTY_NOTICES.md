# Third-party software in Acapella Studio

Acapella Studio (copyright © 2026 BRUH Automation) is free software under the GNU General Public License, version 3
(see `LICENSE`). It is built on the open-source projects below. Each keeps its own
licence; the full texts ship with each project (in its source tree, or in the
installed package's `*.dist-info` folder).

## Real-time engine (`engine/`, compiled into `strata_audio_server`)

| Project | Licence (option used by Acapella Studio) | Notes |
|---|---|---|
| [Tracktion Engine](https://github.com/Tracktion/tracktion_engine) v3.2.0 | GPLv3 or later | Git submodule at `engine/third_party/tracktion_engine` |
| [JUCE](https://juce.com) 8 (bundled with Tracktion Engine) | AGPLv3 | Its terms apply to the engine binary as a whole |
| [Steinberg ASIO SDK](https://www.steinberg.net/developers/) 2.3.4 | GPLv3 | Interface headers only; Windows only. "ASIO" is a trademark of Steinberg Media Technologies GmbH |
| [SoundTouch](https://www.surina.net/soundtouch/) (via Tracktion Engine) | LGPLv2.1 | Time-stretching |
| Airwindows and other code in Tracktion's `3rd_party` folders | MIT and others | See the licence files in those folders |

## Python app (`acapella/`)

| Package | Licence |
|---|---|
| PySide6 / Shiboken6 (Qt for Python) and Qt 6 | LGPLv3 |
| pyqtgraph | MIT |
| NumPy, SciPy | BSD-3-Clause (SciPy/NumPy bundle OpenBLAS etc., see their notices) |
| sounddevice, PortAudio | MIT |
| soundfile, libsndfile | BSD-3-Clause, LGPLv2.1 |
| librosa | ISC |
| pyloudnorm | MIT |
| pedalboard (includes JUCE and Rubber Band) | GPLv3 |
| mido | MIT |
| anthropic (Claude API SDK) | MIT |
| keyring | MIT |

## Bundled content

| Content | Licence |
|---|---|
| Icons in `acapella/ui/icons/` ([Lucide](https://lucide.dev)) | ISC, see `acapella/ui/icons/LICENSE-lucide.txt` |
| Song library in `library/` | Public domain: see `library/manifest.json` and `library/LICENSES/` |
| Demo song voices in `acapella/demo_audio/` | Original recordings made by `tools/sing_demo.py`. The voices are synthetic, from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) and [WORLD](https://github.com/mmorise/World) (modified BSD); neither ships with the app |

## Optional AI engine (`ai/`)

The AI engine is installed separately, with its own environment and models. Its
packages and model weights carry their own licences, some of them non-commercial
or research-only. They must be listed here, and checked for redistribution rights,
before the AI engine or its models are distributed.
