"""Training your AI voice: the recording session, its checks, and the training run.

The quick voice (AI > Make an AI voice) copies you from one 15 s clip. Training
learns you from a whole session -- about eight minutes of guided singing across your
range -- and the singing is then re-voiced with that model (ai/core/rvc.py).

A session lives in ``ai/voices/<name>/session/``: one WAV per step of SCRIPT
(``NN-<key>.wav``) plus ``session.json`` (per-step checks). Nothing here needs Qt.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .ai_voice import VOICES, voice_problem
from .from_recording import AI_DIR, EngineError, run_ai

TRAIN_EPOCHS = {"Quick (about 10 min)": 60, "Standard (about 30 min)": 160, "Thorough (about 1 hour)": 320}


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    how: str
    lyrics: str = ""          # what to sing, when there are words
    seconds: int = 30         # aim for about this long
    minimum: int = 10


#: The session. Public-domain songs only. Ordered so the voice warms up before the extremes.
SCRIPT: tuple[Step, ...] = (
    Step("middle", "A song in your comfortable range",
         "Sing this at an easy, natural pitch, the way you'd sing in the car.",
         "Amazing grace, how sweet the sound, that saved a wretch like me. I once was lost, "
         "but now am found, was blind, but now I see.", 35, 15),
    Step("scale-ah", "Scale on “ah”",
         "Start on your lowest comfortable note and sing up a scale, one note per second, as high "
         "as is comfortable, then back down. Keep it on “ah”.", "", 30, 15),
    Step("scale-ee", "Scale on “ee”", "The same scale, on “ee”.", "", 30, 15),
    Step("scale-oo", "Scale on “oo”", "The same scale, on “oo”.", "", 30, 15),
    Step("held", "Long notes",
         "Hold four notes for about four seconds each, low to high, on “ah”. Steady, no vibrato "
         "needed.", "", 25, 12),
    Step("glide", "Slides",
         "Slide smoothly from your lowest note to your highest and back, twice, on “ng” or "
         "“oo”, like a siren.", "", 20, 8),
    Step("low", "Your low range",
         "Sing this as low as you comfortably can (an octave down if that suits you).",
         "Silent night, holy night, all is calm, all is bright, round yon virgin mother and child, "
         "holy infant so tender and mild.", 35, 15),
    Step("high", "Your high range",
         "Now sing this up high, as high as you can while it still sounds good.",
         "Joy to the world, the Lord is come, let earth receive her King. Let every heart prepare "
         "him room.", 30, 12),
    Step("soft", "Softly",
         "Sing this quietly and gently, as if someone's asleep in the next room.",
         "Twinkle, twinkle, little star, how I wonder what you are. Up above the world so high, "
         "like a diamond in the sky.", 25, 10),
    Step("full", "Full voice",
         "Now loud and full, like the last chorus. Not shouting: your strong singing voice.",
         "God rest ye merry gentlemen, let nothing you dismay, remember Christ our Saviour was born "
         "on Christmas Day.", 25, 10),
    Step("words", "Clear words",
         "Sing this crisply: every consonant clear.",
         "Peter Piper picked a peck of pickled peppers. She sells sea shells by the sea shore. "
         "Big black bugs bleed blue black blood.", 25, 10),
    Step("own", "A song you love",
         "Any song you know well and like singing, a verse and a chorus, no music playing.", "", 60, 20),
)


@dataclass
class TakeCheck:
    seconds: float = 0.0
    peak_db: float = -120.0
    level_db: float = -120.0          # loudness of the singing
    noise_db: float = -120.0          # the room between phrases
    clipped: float = 0.0              # share of samples at full scale
    low_note: str = ""
    high_note: str = ""
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def check_take(audio: np.ndarray, sr: int, step: Step) -> TakeCheck:
    """Is this take good material to learn a voice from? Plain-words problems if not."""
    import librosa

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    c = TakeCheck(seconds=len(y) / float(sr))
    if not len(y):
        c.problems.append("Nothing was recorded.")
        return c
    peak = float(np.max(np.abs(y)))
    c.peak_db = 20 * np.log10(peak + 1e-9)
    c.clipped = float(np.mean(np.abs(y) >= 0.999))
    frame = max(1, int(0.05 * sr))
    n = len(y) // frame
    if n:
        rms = np.sqrt(np.mean(y[: n * frame].reshape(n, frame) ** 2, axis=1)) + 1e-9
        db = 20 * np.log10(rms)
        c.level_db = float(np.percentile(db, 90))
        c.noise_db = float(np.percentile(db, 10))
    if c.seconds < step.minimum:
        c.problems.append(f"A bit short: aim for about {step.seconds} s (at least {step.minimum} s).")
    if c.clipped > 0.001:
        c.problems.append("Too loud: it clipped. Turn the microphone gain down, or step back a little.")
    elif c.level_db < -38:
        c.problems.append("Very quiet: turn the microphone gain up, or sing closer to it.")
    try:
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        f0, voiced, _ = librosa.pyin(y16, fmin=65, fmax=1100, sr=16000, frame_length=1024)
        hz = f0[voiced & np.isfinite(f0)]
        # The room is judged from the pauses -- frames with no sung pitch -- so a held
        # note sung without a break is never called noisy.
        hop = 256
        frame_rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=hop)[0]
        k = min(len(frame_rms), len(voiced))
        pauses = ~voiced[:k]
        if pauses.mean() > 0.08 and voiced[:k].any():
            sing_db = 20 * np.log10(np.percentile(frame_rms[:k][voiced[:k]], 90) + 1e-9)
            room_db = 20 * np.log10(np.median(frame_rms[:k][pauses]) + 1e-9)
            c.noise_db = float(room_db)
            if sing_db - room_db < 25 and sing_db > -60:
                c.problems.append("Noisy room: the background is close to the singing. Find a quieter "
                                  "spot (no fans, music or TV).")
        if hz.size >= 10:
            c.low_note = librosa.hz_to_note(float(np.percentile(hz, 3)))
            c.high_note = librosa.hz_to_note(float(np.percentile(hz, 97)))
        elif not c.problems:
            c.problems.append("Couldn't hear clear sung notes: sing (not speak), with no music behind.")
    except Exception:  # noqa: BLE001 - the pitch check is a nicety
        pass
    return c


class Session:
    """One voice's recording session on disk."""

    def __init__(self, voice: str) -> None:
        self.voice = voice
        self.folder = VOICES / voice / "session"
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = self.folder / "session.json"
        # A damaged file (a crash mid-write) only loses the take checks, not the
        # whole training window: the recordings beside it are what matter.
        try:
            data = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        except (OSError, ValueError):
            data = {}
        self.checks: dict[str, dict] = (
            {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {})

    def path(self, step: Step) -> Path:
        return self.folder / f"{SCRIPT.index(step) + 1:02d}-{step.key}.wav"

    def has(self, step: Step) -> bool:
        return self.path(step).exists()

    def save(self, step: Step, audio: np.ndarray, sr: int) -> TakeCheck:
        import soundfile as sf

        audio = np.asarray(audio, dtype=np.float32)
        sf.write(str(self.path(step)), audio, int(sr), subtype="FLOAT")
        check = check_take(audio, sr, step)
        self.checks[step.key] = asdict(check)
        self._write()
        return check

    def remove(self, step: Step) -> None:
        self.path(step).unlink(missing_ok=True)
        self.checks.pop(step.key, None)
        self._write()

    def check(self, step: Step) -> TakeCheck | None:
        d = self.checks.get(step.key)
        try:
            return TakeCheck(**d) if d else None
        except TypeError:                    # a hand-edited or older entry
            return None

    def _write(self) -> None:
        path = self.folder / "session.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.checks, indent=1), encoding="utf-8")
        tmp.replace(path)

    @property
    def recorded_seconds(self) -> float:
        return sum(float(c.get("seconds", 0)) for k, c in self.checks.items()
                   if any(s.key == k and self.has(s) for s in SCRIPT))

    @property
    def done(self) -> list[Step]:
        return [s for s in SCRIPT if self.has(s)]

    def ready(self) -> tuple[bool, str]:
        """Enough to train on? At least 4 minutes and the range steps."""
        need = [s for s in SCRIPT if s.key in ("middle", "scale-ah", "low", "high") and not self.has(s)]
        if need:
            return False, "Record these first: " + ", ".join(s.title for s in need) + "."
        if self.recorded_seconds < 240:
            return False, (f"{self.recorded_seconds / 60:.1f} minutes so far; at least 4 minutes of "
                           "singing gives a usable model (8 is better).")
        return True, ""

    def range(self) -> tuple[str, str]:
        import librosa

        lows = [c["low_note"] for c in self.checks.values() if c.get("low_note")]
        highs = [c["high_note"] for c in self.checks.values() if c.get("high_note")]
        if not lows:
            return "", ""
        lo = min(lows, key=librosa.note_to_midi)
        hi = max(highs, key=librosa.note_to_midi)
        return lo, hi

    def best_prompt(self) -> tuple[Path, str] | None:
        """The take to rebuild the quick voice from: the comfortable-range song, with its words."""
        step = SCRIPT[0]
        return (self.path(step), step.lyrics) if self.has(step) else None


def trained_info(voice: str) -> dict:
    f = VOICES / voice / "rvc" / "info.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def train_dir(voice: str) -> Path:
    return VOICES / "_work" / f"train-{voice}"


def request_stop(voice: str) -> None:
    """Finish training early and keep the model trained so far."""
    d = train_dir(voice)
    d.mkdir(parents=True, exist_ok=True)
    (d / "STOP").write_text("stop", encoding="utf-8")


def train(voice: str, epochs: int, on_progress: Callable[[float, str], None] | None = None,
          cancel: threading.Event | None = None, rebuild_prompt: bool = True) -> dict:
    """Train the voice from its session (blocking: call from a worker thread)."""
    problem = voice_problem()
    if problem:
        raise EngineError(problem)
    for need in ("models/rvc/f0G40k.pth", "models/rvc/f0D40k.pth", "models/contentvec/pytorch_model.bin",
                 "vendor/rvc/infer_pack/models.py"):
        if not (AI_DIR / need).exists():
            raise EngineError(f"Voice training is not installed: missing {AI_DIR / need}")
    session = Session(voice)
    ok, why = session.ready()
    if not ok:
        raise EngineError(why)
    out = train_dir(voice)
    (out / "STOP").unlink(missing_ok=True)
    after = ["--name", voice, "--epochs", str(int(epochs))]
    prompt = session.best_prompt() if rebuild_prompt else None
    if prompt:
        after += ["--prompt", str(prompt[0]), "--lyrics", prompt[1]]
    run = run_ai("core.voice_cli", session.folder, out, on_progress, cancel, before=["train"], after=after)
    result = dict(run.result)
    result["finished"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return result
