"""Split an a cappella recording into one audio track per singer with SepACap (ETH Zurich, 2025; MIT weights).
Outputs (24 kHz): lead_vocal, soprano, alto, tenor, bass, vocal_percussion (+ finger_snap). Runs offline."""
from __future__ import annotations

import sys

import numpy as np

from core import paths

SR = 24000
STEMS = ["alto", "bass", "finger_snap", "lead_vocal", "soprano", "tenor", "vocal_percussion"]
_MODEL = None


def _code_dir():
    d = paths.ROOT / "vendor" / "sepacap"
    return d if d.exists() else paths.ROOT / "vendor" / "_dl" / "SepACap"


def load_model(device: str | None = None):
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import torch
    import yaml

    code = str(_code_dir())
    if code not in sys.path:
        sys.path.insert(0, code)
    from loguru import logger

    logger.remove()  # SepACap logs every module's repr at DEBUG level
    from src.model import Model  # noqa: E402  (SepACap's package is literally called `src`)

    device = device or paths.torch_device()
    cfg = yaml.safe_load((paths.MODELS / "sepacap" / "modelMusicSep.yaml").read_text())["config"]
    model = Model(**cfg["model"])
    ckpt = torch.load(str(paths.MODELS / "sepacap" / "SepACap.pth"), map_location="cpu", weights_only=True)
    state = ckpt.get("model_state", ckpt)
    state = {k.removeprefix("module."): v for k, v in state.items()}  # saved from DistributedDataParallel
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[sepacap] missing={len(missing)} {missing[:3]} unexpected={len(unexpected)} {unexpected[:3]}", flush=True)
    _MODEL = (model.to(device).eval(), device)
    return _MODEL


def unload():
    global _MODEL
    _MODEL = None
    from core.transcribe import free_gpu

    free_gpu()


def separate(y: np.ndarray, sr: int, chunk_s: float = 3.0, hop_s: float = 2.25, progress=None) -> dict[str, np.ndarray]:
    """y: mono audio. Returns {stem: mono float32 at 24 kHz}. Processes overlapping chunks with crossfades."""
    import librosa
    import torch

    model, device = load_model()
    x = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR) if sr != SR else y.astype(np.float32)
    n = len(x)
    C, H = int(chunk_s * SR), int(hop_s * SR)
    out = np.zeros((len(STEMS), n), np.float32)
    wsum = np.zeros(n, np.float32)
    starts = list(range(0, max(1, n - C) + 1, H))
    if starts[-1] + C < n:
        starts.append(n - C if n > C else 0)
    ov = C - H
    win = np.ones(C, np.float32)
    if ov > 0:
        ramp = np.linspace(0, 1, ov, dtype=np.float32)
        win[:ov], win[-ov:] = ramp, ramp[::-1]
    for k, s in enumerate(starts):
        seg = x[s:s + C]
        L = len(seg)
        if L < C:
            seg = np.pad(seg, (0, C - L))
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device == "cuda"):
            est, _ = model(torch.from_numpy(seg).to(device).reshape(1, -1))
        est = torch.stack([e.reshape(-1)[:C].float() for e in est]).cpu().numpy()
        w = win.copy()
        if s == 0:
            w[:ov] = 1
        if s + C >= n:
            w[-ov:] = 1
        out[:, s:s + L] += est[:, :L] * w[:L]
        wsum[s:s + L] += w[:L]
        if progress:
            progress((k + 1) / len(starts))
    out /= np.maximum(wsum, 1e-6)
    return {name: out[i] for i, name in enumerate(STEMS)}
