"""Train and use a model of your own voice (RVC v2, 40 kHz, pitch-guided).

The singing model (SoulX-Singer) copies a voice from one 15 s clip, which only gets so
close. This learns the voice from a whole recording session instead: minutes of you
singing across your range. After the singing model sings a part, the trained model
re-voices it as you, keeping its notes and words.

  preprocess(session wavs) -> slices at 40 kHz and 16 kHz
  extract()                -> per slice: ContentVec features (what is sung), RMVPE f0 (the pitch)
  train()                  -> fine-tunes the pretrained RVC v2 generator/discriminator on those
  build_index()            -> a faiss index of your features (pulls conversions towards your timbre)
  convert()                -> any vocal -> the same vocal in your voice

Model code: vendor/rvc (RVC-Project, MIT). Weights: models/rvc (pretrained v2 40k),
models/contentvec (ContentVec, transformers format). Pitch: core.rmvpe (already used).
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np

from core import paths

SR = 40000
FEAT_SR = 16000
HOP = 400                     # 100 frames per second, the same as RMVPE's 10 ms
N_FFT = WIN = 2048
N_MELS = 125
SEGMENT = 12800               # samples per training window (0.32 s)
SLICE_SECONDS = 3.7
MODEL_ARGS = dict(
    spec_channels=N_FFT // 2 + 1, segment_size=SEGMENT // HOP, inter_channels=192,
    hidden_channels=192, filter_channels=768, n_heads=2, n_layers=6, kernel_size=3,
    p_dropout=0, resblock="1", resblock_kernel_sizes=[3, 7, 11],
    resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]], upsample_rates=[10, 10, 2, 2],
    upsample_initial_channel=512, upsample_kernel_sizes=[16, 16, 4, 4], spk_embed_dim=109,
    gin_channels=256, sr=SR,
)
RVC_MODELS = paths.ROOT / "models" / "rvc"
CONTENTVEC = paths.ROOT / "models" / "contentvec"
QUALITY_EPOCHS = {"quick": 60, "standard": 160, "thorough": 320}

Progress = Callable[[float, str], None]


def _noop(f: float, m: str) -> None:
    pass


def model_dir(voice: str) -> Path:
    return paths.VOICES / voice / "rvc"


def trained(voice: str) -> bool:
    return (model_dir(voice) / "model.pth").exists()


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- features
_CV = None


def _contentvec():
    global _CV
    if _CV is None:
        import torch
        from transformers import HubertModel

        _CV = HubertModel.from_pretrained(str(CONTENTVEC)).to(_device()).eval()
        if _device().type == "cuda":
            _CV = _CV.half()
    return _CV


def release() -> None:
    global _CV
    _CV = None
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def features(y16: np.ndarray) -> np.ndarray:
    """ContentVec (last layer, 768-d) at 100 frames/s for 16 kHz mono audio."""
    import torch

    model = _contentvec()
    x = torch.from_numpy(y16.astype(np.float32)).to(_device())[None]
    if _device().type == "cuda":
        x = x.half()
    with torch.no_grad():
        out = model(x).last_hidden_state[0].float().cpu().numpy()      # 50 fps
    return np.repeat(out, 2, axis=0)                                      # 100 fps


def pitch(y16: np.ndarray) -> np.ndarray:
    """f0 in Hz per 10 ms (0 = unvoiced), from RMVPE."""
    from core import rmvpe

    hz, _conf = rmvpe.f0(y16, FEAT_SR)
    return hz.astype(np.float32)


def coarse(f0: np.ndarray) -> np.ndarray:
    """RVC's 1..255 pitch bins (mel-spaced between 50 and 1100 Hz; 1 = unvoiced)."""
    f0_mel_min = 1127 * np.log(1 + 50 / 700)
    f0_mel_max = 1127 * np.log(1 + 1100 / 700)
    mel = 1127 * np.log(1 + f0 / 700)
    voiced = mel > 0
    mel[voiced] = (mel[voiced] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
    mel[mel <= 1] = 1
    mel[mel > 255] = 255
    return np.rint(mel).astype(np.int64)


# ----------------------------------------------------------------------------- preparation
def preprocess(sources: list[Path], work: Path, progress: Progress = _noop) -> int:
    """Cut the session into ~3.7 s slices of singing (silence dropped), normalised as RVC expects."""
    import librosa
    import soundfile as sf
    from scipy.signal import butter, sosfilt

    out40, out16 = work / "wav40", work / "wav16"
    out40.mkdir(parents=True, exist_ok=True)
    out16.mkdir(parents=True, exist_ok=True)
    hp = butter(5, 48, btype="high", fs=SR, output="sos")
    n = 0
    for i, src in enumerate(sources):
        progress(i / max(1, len(sources)), f"Preparing {src.stem}")
        y, _ = librosa.load(str(src), sr=SR, mono=True)
        y = sosfilt(hp, y).astype(np.float32)
        for a, b in librosa.effects.split(y, top_db=40, frame_length=2048, hop_length=400):
            seg = y[a:b]
            step = int(SLICE_SECONDS * SR)
            for s in range(0, len(seg), step - int(0.3 * SR)):
                piece = seg[s:s + step]
                if len(piece) < int(1.0 * SR):
                    continue
                peak = float(np.max(np.abs(piece)))
                if peak < 1e-3 or peak > 2.5:
                    continue
                piece = (piece / peak * 0.9 * 0.75 + 0.25 * piece).astype(np.float32)
                sf.write(str(out40 / f"{n:05d}.wav"), piece, SR, subtype="FLOAT")
                sf.write(str(out16 / f"{n:05d}.wav"),
                         librosa.resample(piece, orig_sr=SR, target_sr=FEAT_SR), FEAT_SR, subtype="FLOAT")
                n += 1
    return n


def extract(work: Path, progress: Progress = _noop) -> int:
    import soundfile as sf

    out = work / "feat"
    out.mkdir(exist_ok=True)
    files = sorted((work / "wav16").glob("*.wav"))
    for i, f in enumerate(files):
        if i % 10 == 0:
            progress(i / max(1, len(files)), f"Listening to slice {i + 1} of {len(files)}")
        y16, _ = sf.read(str(f), dtype="float32")
        np.save(out / f"{f.stem}_feat.npy", features(y16).astype(np.float16))
        np.save(out / f"{f.stem}_f0.npy", pitch(y16))
    return len(files)


# ----------------------------------------------------------------------------- training
class _Data:
    def __init__(self, work: Path):
        import soundfile as sf

        self.items = []
        for f in sorted((work / "wav40").glob("*.wav")):
            wav, _ = sf.read(str(f), dtype="float32")
            feat = np.load(work / "feat" / f"{f.stem}_feat.npy").astype(np.float32)
            f0 = np.load(work / "feat" / f"{f.stem}_f0.npy")
            t = min(len(feat), len(f0), len(wav) // HOP)
            if t < SEGMENT // HOP + 2:
                continue
            self.items.append((wav[: t * HOP], feat[:t], f0[:t]))

    def batches(self, size: int):
        order = list(range(len(self.items)))
        random.shuffle(order)
        for k in range(0, len(order), size):
            yield [self.items[i] for i in order[k:k + size]]


def _collate(batch, device):
    import torch

    t_max = max(len(f) for _, f, _ in batch)
    n = len(batch)
    phone = torch.zeros(n, t_max, 768)
    pitchc = torch.ones(n, t_max, dtype=torch.long)
    pitchf = torch.zeros(n, t_max)
    wave = torch.zeros(n, 1, t_max * HOP)
    lengths = torch.zeros(n, dtype=torch.long)
    for i, (w, f, p) in enumerate(batch):
        t = len(f)
        phone[i, :t] = torch.from_numpy(f)
        pitchc[i, :t] = torch.from_numpy(coarse(p.copy()))
        pitchf[i, :t] = torch.from_numpy(p)
        wave[i, 0, : t * HOP] = torch.from_numpy(w)
        lengths[i] = t
    return [x.to(device) for x in (phone, pitchc, pitchf, wave, lengths)]


def _load_models(device):
    import torch
    from rvc.infer_pack.models import MultiPeriodDiscriminatorV2, SynthesizerTrnMs768NSFsid

    g = SynthesizerTrnMs768NSFsid(**MODEL_ARGS, is_half=False).to(device)
    d = MultiPeriodDiscriminatorV2(False).to(device)
    return g, d


def train(work: Path, voice: str, epochs: int, progress: Progress = _noop,
          should_stop: Callable[[], bool] = lambda: False, batch_size: int = 6) -> dict:
    """Fine-tune the pretrained RVC v2 40k models on this voice. Resumes from the last checkpoint."""
    import torch
    from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
    from rvc.train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch, spectrogram_torch
    from rvc.infer_pack import commons

    release()                                   # the feature model is not needed while training
    torch.set_grad_enabled(True)
    device = _device()
    data = _Data(work)
    if len(data.items) < 8:
        raise RuntimeError("Not enough singing to train on: record more of the session first.")
    out = model_dir(voice)
    out.mkdir(parents=True, exist_ok=True)
    g, d = _load_models(device)
    opt_g = torch.optim.AdamW(g.parameters(), 1e-4, betas=(0.8, 0.99), eps=1e-9)
    opt_d = torch.optim.AdamW(d.parameters(), 1e-4, betas=(0.8, 0.99), eps=1e-9)
    ckpt = out / "train_state.pth"
    start = 0
    if ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=True)    # may come from an imported voice
        g.load_state_dict(st["g"]); d.load_state_dict(st["d"])
        opt_g.load_state_dict(st["opt_g"]); opt_d.load_state_dict(st["opt_d"])
        start = int(st["epoch"])
    else:
        g.load_state_dict(torch.load(RVC_MODELS / "f0G40k.pth", map_location=device, weights_only=True)["model"],
                          strict=False)
        d.load_state_dict(torch.load(RVC_MODELS / "f0D40k.pth", map_location=device, weights_only=True)["model"],
                          strict=False)
    sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, 0.999875, last_epoch=start - 1 if start else -1)
    sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, 0.999875, last_epoch=start - 1 if start else -1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sid = torch.zeros(batch_size, dtype=torch.long, device=device)
    g.train(); d.train()
    t0 = time.time()
    last = {}
    epoch = start
    for epoch in range(start + 1, epochs + 1):
        for batch in data.batches(batch_size):
            phone, pc, pf, wave, lengths = _collate(batch, device)
            spec = spectrogram_torch(wave.squeeze(1), N_FFT, SR, HOP, WIN, center=False)
            spec = spec[:, :, : phone.shape[1]]
            with torch.autocast(device.type, enabled=use_amp):
                y_hat, ids, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = g(
                    phone, lengths, pc, pf, spec, lengths, sid[: len(batch)])
                mel = spec_to_mel_torch(spec, N_FFT, N_MELS, SR, 0.0, None)
                y_mel = commons.slice_segments(mel, ids, SEGMENT // HOP)
                y_hat_mel = mel_spectrogram_torch(y_hat.float().squeeze(1), N_FFT, N_MELS, SR, HOP, WIN, 0.0, None)
                wave_seg = commons.slice_segments(wave, ids * HOP, SEGMENT)
                y_d_r, y_d_g, _, _ = d(wave_seg, y_hat.detach())
                loss_d, _, _ = discriminator_loss(y_d_r, y_d_g)
            opt_d.zero_grad()
            scaler.scale(loss_d).backward()
            scaler.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(d.parameters(), 1000)
            scaler.step(opt_d)
            with torch.autocast(device.type, enabled=use_amp):
                _, y_d_g, fmap_r, fmap_g = d(wave_seg, y_hat)
                loss_mel = torch.nn.functional.l1_loss(y_mel, y_hat_mel) * 45
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * 1.0
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen, _ = generator_loss(y_d_g)
                loss_g = loss_gen + loss_fm + loss_mel + loss_kl
            opt_g.zero_grad()
            scaler.scale(loss_g).backward()
            scaler.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1000)
            scaler.step(opt_g)
            scaler.update()
            last = {"mel": float(loss_mel), "g": float(loss_g), "d": float(loss_d)}
        sch_g.step(); sch_d.step()
        per = (time.time() - t0) / max(1, epoch - start)
        left = per * (epochs - epoch)
        progress(epoch / epochs, f"Training: round {epoch} of {epochs}, about {left / 60:.0f} min left "
                                 f"(likeness error {last.get('mel', 0):.1f})")
        stop = should_stop()
        if epoch % 10 == 0 or epoch == epochs or stop:
            torch.save({"g": g.state_dict(), "d": d.state_dict(), "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(), "epoch": epoch}, ckpt)
            _export(g, out, epoch, last)
        if stop:
            break
    return {"epochs": epoch, "slices": len(data.items), "loss": last,
            "minutes": round((time.time() - t0) / 60, 1)}


def _export(g, out: Path, epoch: int, losses: dict) -> None:
    """The small inference model (no posterior encoder), half precision."""
    import torch

    weights = {k: v.half().cpu() for k, v in g.state_dict().items() if "enc_q" not in k}
    torch.save({"weight": weights, "args": MODEL_ARGS, "epoch": epoch, "version": "v2", "f0": 1},
               out / "model.pth")
    (out / "info.json").write_text(json.dumps({"epoch": epoch, "loss": losses,
                                               "trained": time.strftime("%Y-%m-%d %H:%M")}, indent=1))


def build_index(work: Path, voice: str) -> int:
    import faiss

    feats = [np.load(f).astype(np.float32) for f in sorted((work / "feat").glob("*_feat.npy"))]
    if not feats:
        return 0
    big = np.concatenate(feats)
    if len(big) > 200_000:
        big = big[np.random.default_rng(0).choice(len(big), 200_000, replace=False)]
    n_ivf = max(1, min(int(16 * math.sqrt(len(big))), len(big) // 39))
    index = faiss.index_factory(768, f"IVF{n_ivf},Flat")
    index.train(big)
    index.add(big)
    faiss.write_index(index, str(model_dir(voice) / "features.index"))
    return len(big)


# ----------------------------------------------------------------------------- conversion
_G = {}


def _generator(voice: str):
    import torch
    from rvc.infer_pack.models import SynthesizerTrnMs768NSFsid

    path = model_dir(voice) / "model.pth"
    key = (voice, path.stat().st_mtime)
    if key not in _G:
        _G.clear()
        ck = torch.load(path, map_location="cpu", weights_only=True)     # voices can be imported (.acapvoice)
        g = SynthesizerTrnMs768NSFsid(**ck["args"], is_half=False)
        g.load_state_dict(ck["weight"], strict=False)
        g = g.to(_device()).float().eval()
        index = None
        ip = model_dir(voice) / "features.index"
        if ip.exists():
            import faiss

            index = faiss.read_index(str(ip))
            index.nprobe = 8
            faiss.extract_index_ivf(index).make_direct_map()   # lets neighbours be read back
        _G[key] = (g, index)
    return _G[key]


def convert(y: np.ndarray, sr: int, voice: str, index_rate: float = 0.5, protect: float = 0.33,
            progress: Progress = _noop) -> tuple[np.ndarray, int]:
    """Re-voice ``y`` (mono) in the trained voice. Keeps its pitch and timing. Returns (audio, 40000)."""
    import librosa
    import torch

    g, index = _generator(voice)
    y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=FEAT_SR) if sr != FEAT_SR else y
    chunk, overlap = 30 * FEAT_SR, FEAT_SR                 # 30 s pieces, 1 s crossfade
    out = np.zeros(int(len(y16) * SR / FEAT_SR) + SR, dtype=np.float32)
    weight = np.zeros_like(out)
    starts = list(range(0, max(1, len(y16)), chunk - overlap))
    for k, s in enumerate(starts):
        progress(k / len(starts), "Re-voicing")
        piece = y16[s:s + chunk]
        if len(piece) < FEAT_SR // 10:
            continue
        feat = features(piece)
        f0 = pitch(piece)
        t = min(len(feat), len(f0))
        feat, f0 = feat[:t], f0[:t]
        if index is not None and index_rate > 0:
            dist, ids = index.search(feat.astype(np.float32), 8)
            w = 1.0 / np.square(np.maximum(dist, 1e-6))
            w /= w.sum(1, keepdims=True)
            ids = np.maximum(ids, 0)
            recon = np.einsum("tk,tkd->td", w, index.reconstruct_batch(ids.ravel()).reshape(t, 8, 768))
            blended = recon * index_rate + feat * (1 - index_rate)
            unvoiced = f0 <= 0
            # Consonants and breaths keep more of the original features (clearer words).
            blended[unvoiced] = blended[unvoiced] * protect + feat[unvoiced] * (1 - protect)
            feat = blended.astype(np.float32)
        dev = _device()
        with torch.no_grad():
            audio = g.infer(torch.from_numpy(feat)[None].to(dev), torch.tensor([t], device=dev),
                            torch.from_numpy(coarse(f0.copy()))[None].to(dev),
                            torch.from_numpy(f0)[None].to(dev), torch.zeros(1, dtype=torch.long, device=dev))[0]
        audio = audio[0, 0].float().cpu().numpy()
        a = int(s * SR / FEAT_SR)
        n = min(len(audio), len(out) - a)
        ramp = np.ones(n, dtype=np.float32)
        fade = min(n, int(overlap * SR / FEAT_SR))
        if k > 0:
            ramp[:fade] = np.linspace(0, 1, fade)
        if k < len(starts) - 1:
            ramp[n - fade:] *= np.linspace(1, 0, fade)
        out[a:a + n] += audio[:n] * ramp
        weight[a:a + n] += ramp
    out = out[: int(len(y16) * SR / FEAT_SR)]
    weight = weight[: len(out)]
    out = np.where(weight > 1e-3, out / np.maximum(weight, 1e-3), 0.0).astype(np.float32)
    return out, SR
