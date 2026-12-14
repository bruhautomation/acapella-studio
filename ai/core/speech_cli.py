"""Speech to text for the Claude assistant's microphone button: a small server that stays running.

Loading Whisper takes seconds; a spoken request should come back in about one. So the app starts this once
and keeps it: it reads one WAV path per line on stdin and answers each with one JSON line on stdout,
{"text": "..."} or {"error": "..."}. "READY" is printed once the model is loaded.

    python -m core.speech_cli          (from the ai/ folder)
"""
from __future__ import annotations

import json
import sys


def main() -> int:
    import numpy as np
    import soundfile as sf

    from core import lyrics

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asr = lyrics._asr()
    print("READY", flush=True)
    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        try:
            y, sr = sf.read(path, dtype="float32", always_2d=True)
            mono = y.mean(axis=1)
            if sr != 16000:
                import librosa

                mono = librosa.resample(mono, orig_sr=sr, target_sr=16000)
            peak = float(np.max(np.abs(mono))) if mono.size else 0.0
            if peak < 1e-4:
                print(json.dumps({"text": ""}), flush=True)
                continue
            segments, _ = asr.transcribe((0.9 * mono / peak).astype(np.float32), language="en", beam_size=5,
                                         vad_filter=True, condition_on_previous_text=False, temperature=0.0)
            text = " ".join(s.text.strip() for s in segments).strip()
            print(json.dumps({"text": text}), flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad file must not end the server
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
