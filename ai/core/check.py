"""Does the engine work on this computer? The last step of "Set up AI features" (acapella/core/ai_setup.py).

python -m core.check            imports every library, runs PyTorch on the device the models will use
python -m core.check --models   also loads the pitch and singer-separation models
Prints one JSON line: {"ok": true, "device": "cuda" | "mps" | "cpu"}; on failure "ok" is false, with "error".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import paths  # noqa: E402


def check(models: bool = False) -> str:
    import accelerate, einops, faiss, faster_whisper, imageio_ffmpeg, librosa, loguru, mido  # noqa: E401, F401
    import omegaconf, pretty_midi, soundfile, transformers, yaml  # noqa: E401, F401
    import torch
    import torchaudio  # noqa: F401

    device = paths.torch_device()
    # A graphics card PyTorch can see but has no code for (too new, too old) fails here, not in a song.
    x = torch.randn(1, 4, 256, device=device)
    float(torch.nn.Conv1d(4, 4, 3, device=device)(x).sum())
    from core import lyrics

    if not lyrics.phonemes("sing"):
        raise RuntimeError("the pronouncing dictionary did not load")
    import rvc.infer_pack.models  # noqa: F401
    from soulxsinger.models.soulxsinger import SoulXSinger  # noqa: F401

    if models:
        from core import rmvpe, separate_singers

        rmvpe.load()
        separate_singers.load_model()
    return device


if __name__ == "__main__":
    try:
        print(json.dumps({"ok": True, "device": check("--models" in sys.argv)}), flush=True)
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        raise SystemExit(1)
