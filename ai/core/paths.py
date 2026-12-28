"""Everything Acapella Studio needs lives inside this folder. Import this module first: it pins every
model library to the local `models/` folder and switches off all network model downloads."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: What the engine writes (voices, Voice Lab projects). Beside the code, except when the code is inside an
#: installed app, which must never write into itself (a Mac app that changes stops matching its signature).
DATA = Path(os.environ.get("ACAPELLA_AI_DATA") or ROOT)
MODELS = ROOT / "models"
PROJECTS = DATA / "projects"
VOICES = DATA / "voices"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HOME"] = str(MODELS / "hf-unused")
os.environ["TORCH_HOME"] = str(MODELS / "torch")
os.environ["NLTK_DATA"] = str(MODELS / "nltk_data")
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # Mac: the few steps its GPU lacks run on the CPU

DEMUCS_DIR = MODELS / "demucs"
SOULX_MODEL = MODELS / "soulx-singer" / "model.pt"
_SOULX = next((d for d in (ROOT / "vendor" / "soulxsinger", ROOT / "thirdparty" / "soulxsinger") if d.is_dir()),
              ROOT / "thirdparty" / "soulxsinger")
SOULX_CONFIG = _SOULX / "config" / "soulxsinger.yaml"
SOULX_PHONESET = _SOULX / "utils" / "phoneme" / "phone_set.json"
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
    p.mkdir(parents=True, exist_ok=True)

#: Model code: thirdparty/ ships with the app; vendor/ is what a developer (or the set-up) put there, and wins.
for folder in (ROOT / "thirdparty", ROOT / "vendor"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

try:
    import nltk

    nltk.data.path.insert(0, str(MODELS / "nltk_data"))
except Exception:
    pass
