"""SoulX-Singer wrapper: sing a part (score metadata segments) in a voice profile's timbre. Runs offline."""
from __future__ import annotations

import json

import numpy as np

from core import paths

SR = 24000
RETRIES = 2           # extra attempts for a phrase that comes out with a click
GLITCH_THRESHOLD = 12.0  # peak / typical loudness; clean singing ~3-10 (bass plosives run high)
_SINGER = None


def _load_wav(wav_path, sample_rate):
    import librosa
    import torch

    y, _ = librosa.load(str(wav_path), sr=sample_rate, mono=True)
    return torch.from_numpy(y).float().unsqueeze(0)


class Singer:
    def __init__(self, device: str | None = None, fp16: bool = True):
        import torch

        import soulxsinger.utils.data_processor as dpm
        from soulxsinger.models.soulxsinger import SoulXSinger
        from soulxsinger.utils.file_utils import load_config

        dpm.load_wav = _load_wav
        self.device = device or paths.torch_device()
        self.fp16 = fp16 and self.device == "cuda"
        self.config = load_config(str(paths.SOULX_CONFIG))
        model = SoulXSinger(self.config)
        ckpt = torch.load(str(paths.SOULX_MODEL), weights_only=False, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        del ckpt
        model = model.to(self.device)
        if self.fp16:
            model.half()
            model.mel.float()
        model.eval()
        self.model = model
        self.dp = dpm.DataProcessor(hop_size=self.config.audio.hop_size, sample_rate=self.config.audio.sample_rate,
                                    phoneset_path=str(paths.SOULX_PHONESET), device=self.device)
        self._prompt_cache: dict[str, dict] = {}

    def prompt(self, voice: str) -> dict:
        if voice not in self._prompt_cache:
            d = paths.VOICES / voice
            meta = json.loads((d / "prompt.json").read_text(encoding="utf-8"))[0]
            self._prompt_cache[voice] = self.dp.process(meta, str(d / "prompt.wav"))
        return self._prompt_cache[voice]

    def sing(self, voice: str, segments: list[dict], total_seconds: float, pitch_shift: int = 0,
             steps: int | None = None, progress=None) -> np.ndarray:
        import torch

        from core import dsp

        out = np.zeros(int((total_seconds + 1.0) * SR), dtype=np.float32)
        pr = self.prompt(voice)
        self.retries_used = 0
        for i, seg in enumerate(segments):
            if progress:
                progress(i / max(1, len(segments)))
            tgt = self.dp.process(dict(seg), None)
            seg_len = int((seg["time"][1] - seg["time"][0]) / 1000 * SR)
            best, best_score = None, 1e9
            # The model occasionally (randomly) emits a click/spike. Detect it and sing the phrase again.
            for attempt in range(1 + RETRIES):
                with torch.no_grad():
                    audio = self.model.infer({"prompt": pr, "target": tgt}, auto_shift=False, pitch_shift=pitch_shift,
                                             n_steps=steps or self.config.infer.n_steps, cfg=self.config.infer.cfg,
                                             control="score", use_fp16=self.fp16)
                audio = np.nan_to_num(audio.squeeze().float().cpu().numpy())
                score = dsp.glitch_score(audio, SR)
                if score < best_score:
                    best, best_score = audio, score
                if score < GLITCH_THRESHOLD:
                    break
                self.retries_used += 1
            audio = dsp.fade(dsp.declick(best[:seg_len] if seg_len else best, SR), SR)
            s = int(seg["time"][0] / 1000 * SR)
            n = min(len(audio), len(out) - s)
            if n <= 0:
                continue
            out[s:s + n] += audio[:n]
        if progress:
            progress(1.0)
        return out


def unload_singer():
    global _SINGER
    _SINGER = None
    from core.transcribe import free_gpu

    free_gpu()


def get_singer() -> Singer:
    global _SINGER
    if _SINGER is None:
        _SINGER = Singer()
    return _SINGER
