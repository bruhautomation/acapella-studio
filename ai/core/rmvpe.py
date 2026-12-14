"""RMVPE vocal pitch tracker (Wei et al., Interspeech 2023; weights from the RVC project, MIT).
Robust frame-wise f0 for one singer, even with other voices bleeding in. 16 kHz, 10 ms frames. Runs offline."""
from __future__ import annotations

import numpy as np

from core import paths

SR = 16000
HOP = 160
_MODEL = None


def _build():
    import torch
    from torch import nn

    from rmvpe.deepunet import DeepUnet0 as DeepUnet  # the variant without the timbre filter (RVC weights)
    from rmvpe.seq import BiGRU

    class E2E(nn.Module):
        def __init__(self):
            super().__init__()
            self.unet = DeepUnet((2, 2), 4, 5, 4, 1, 16)
            self.cnn = nn.Conv2d(16, 3, (3, 3), padding=(1, 1))
            self.fc = nn.Sequential(BiGRU(3 * 128, 256, 1), nn.Linear(512, 360), nn.Dropout(0.25), nn.Sigmoid())

        def forward(self, mel):  # mel: (B, 128, T)
            x = self.cnn(self.unet(mel.transpose(-1, -2).unsqueeze(1))).transpose(1, 2).flatten(-2)
            return self.fc(x)

    import librosa

    model = E2E()
    state = torch.load(str(paths.MODELS / "rmvpe" / "rmvpe.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    mel_basis = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)).float()
    return model, mel_basis


def load(device: str | None = None):
    global _MODEL
    if _MODEL is None:
        import torch

        from core import paths

        device = device or paths.torch_device()
        model, mel_basis = _build()
        _MODEL = (model.to(device).eval(), mel_basis.to(device), device)
    return _MODEL


def unload():
    global _MODEL
    _MODEL = None


_CENTS = 20 * np.arange(360) + 1997.3794084376191


def salience(y: np.ndarray, sr: int) -> np.ndarray:
    """(frames, 360) pitch salience, 20-cent bins from ~32 Hz. Frame k is at k*10 ms."""
    import librosa
    import torch

    model, mel_basis, device = load()
    x = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR) if sr != SR else y.astype(np.float32)
    out = []
    seg = SR * 30  # 30 s pieces keep memory flat; GRU context of 30 s is plenty
    for s in range(0, len(x), seg):
        piece = torch.from_numpy(x[s:s + seg]).to(device)
        win = torch.hann_window(1024, device=device)
        spec = torch.stft(piece, 1024, HOP, 1024, win, center=True, return_complex=True).abs()
        mel = torch.log(torch.clamp(mel_basis @ spec, min=1e-5))[None]
        T = mel.shape[-1]
        pad = 32 * ((T - 1) // 32 + 1) - T
        mel = torch.nn.functional.pad(mel, (0, pad), mode="constant")
        with torch.no_grad():
            h = model(mel)[0, :T]
        out.append(h.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 360), np.float32)


def f0(y: np.ndarray, sr: int, threshold: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """(f0 Hz per 10 ms frame with 0 = unvoiced, confidence 0..1)."""
    sal = salience(y, sr)
    if not len(sal):
        return np.zeros(0), np.zeros(0)
    c = np.argmax(sal, 1)
    conf = sal[np.arange(len(sal)), c]
    idx = np.clip(c[:, None] + np.arange(-4, 5)[None], 0, 359)
    w = np.take_along_axis(sal, idx, 1)
    cents = (w * _CENTS[idx]).sum(1) / np.maximum(w.sum(1), 1e-9)
    hz = 10 * 2 ** (cents / 1200)
    hz[conf <= threshold] = 0
    return hz, conf
