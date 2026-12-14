"""Everything Acapella Studio needs lives inside this folder. Import this module first: it pins every
model library to the local `models/` folder and switches off all network model downloads."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
PROJECTS = ROOT / "projects"
VOICES = ROOT / "voices"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HOME"] = str(MODELS / "hf-unused")
os.environ["TORCH_HOME"] = str(MODELS / "torch")
os.environ["NLTK_DATA"] = str(MODELS / "nltk_data")
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

DEMUCS_DIR = MODELS / "demucs"
SOULX_MODEL = MODELS / "soulx-singer" / "model.pt"
SOULX_CONFIG = ROOT / "vendor" / "soulxsinger" / "config" / "soulxsinger.yaml"
SOULX_PHONESET = ROOT / "vendor" / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"
WHISPER_DIR = MODELS / "faster-whisper-large-v3-turbo"

def torch_device(allow_mps: bool = True) -> str:
    """Where the models run: an NVIDIA GPU (cuda), an Apple-silicon GPU (mps), else the CPU. ACAPELLA_DEVICE
    (cuda / mps / cpu) overrides, e.g. to fall back to the CPU if a model misbehaves on mps."""
    forced = os.environ.get("ACAPELLA_DEVICE", "").strip().lower()
    if forced in ("cuda", "mps", "cpu"):
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if allow_mps and mps is not None and mps.is_available():
        return "mps"
    return "cpu"


for p in (PROJECTS, VOICES):
    p.mkdir(exist_ok=True)

vendor = str(ROOT / "vendor")
if vendor not in sys.path:
    sys.path.insert(0, vendor)

try:
    import nltk

    nltk.data.path.insert(0, str(MODELS / "nltk_data"))
except Exception:
    pass
