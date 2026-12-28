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

## Reading sheet music (ships with the app)

| Project | Licence | Notes |
|---|---|---|
| [Audiveris](https://github.com/Audiveris/audiveris) 5.11.0 | AGPLv3 | Unchanged, as its own program with its own Java runtime (OpenJDK, GPLv2 with the Classpath Exception). Source: [tag 5.11.0](https://github.com/Audiveris/audiveris/tree/5.11.0) |
| [Tesseract](https://github.com/tesseract-ocr/tessdata) English data 4.1.0 | Apache-2.0 | |
| [PyMuPDF](https://github.com/pymupdf/PyMuPDF) and MuPDF | AGPLv3 | Used unchanged from PyPI |
| [music21](https://github.com/cuthbertLab/music21) | BSD-3-Clause | Without its corpus of scores |
| [freetype-py](https://github.com/rougier/freetype-py), FreeType | BSD-3-Clause, FreeType License | |
| [Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU | |
| Bravura and Leland music fonts in `ai/core/musicfonts/` | SIL OFL 1.1 | Licence texts beside them |

## AI features

The app ships [uv](https://github.com/astral-sh/uv) (Apache-2.0 or MIT) and the model code in `ai/thirdparty/`
(see its [README](ai/thirdparty/README.md)). **AI > Set up AI features** then downloads the rest to the user's
computer, from each project's own public page. None of it is redistributed here:

| Downloaded | From | Licence stated there |
|---|---|---|
| Python and the libraries in `ai/requirements-app.txt` (PyTorch, transformers, faster-whisper and others) | python-build-standalone, PyPI, pytorch.org | Each package's own |
| SepACap code | [ETH-DISCO/SepACap](https://github.com/ETH-DISCO/SepACap) | None stated |
| SepACap weights | [Tino3141/sepacap](https://huggingface.co/Tino3141/sepacap) | MIT |
| RMVPE and RVC weights | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI) | MIT |
| ContentVec | [lengyue233/content-vec-best](https://huggingface.co/lengyue233/content-vec-best) | MIT |
| Whisper large-v3-turbo | [deepdml/faster-whisper-large-v3-turbo-ct2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) | MIT |
| SoulX-Singer weights | [Soul-AILab/SoulX-Singer](https://huggingface.co/Soul-AILab/SoulX-Singer) | Apache-2.0 |
| NLTK data (CMU dictionary, taggers) | [nltk/nltk_data](https://github.com/nltk/nltk_data) | Each data set's own |

`ai/setup_files.json` lists every model file with its address, version and SHA-256.
