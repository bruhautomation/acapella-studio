"""Round-trip latency measurement.

Recorded audio always arrives late by the output buffer plus the input buffer
plus whatever the converters add. Guessing that number puts every overdub
slightly behind the beat, so the app measures it: play a chirp, record it back,
and cross-correlate.

Two ways to run it:

* **Loopback** -- patch output 1 into input 1 with a cable. Most accurate.
* **Speaker + mic** -- works with no cable, but includes the flight time from
  speaker to microphone, so stand close and expect ~1 ms of error per foot.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from .devices import DeviceInfo, extra_settings


@dataclass
class CalibrationResult:
    round_trip_samples: int
    sample_rate: int
    confidence: float          # 0..1, normalised correlation peak
    reported_samples: int      # what PortAudio claimed, for comparison

    @property
    def milliseconds(self) -> float:
        return 1000.0 * self.round_trip_samples / float(self.sample_rate or 1)

    @property
    def trustworthy(self) -> bool:
        return self.confidence >= 0.25 and self.round_trip_samples > 0


def make_chirp(sample_rate: int, duration: float = 0.08, f0: float = 200.0,
               f1: float = 8000.0) -> np.ndarray:
    """A short exponential sweep -- sharp correlation peak, easy on the ears."""
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float64) / sample_rate
    k = (f1 / f0) ** (1.0 / duration)
    phase = 2 * np.pi * f0 * (k ** t - 1.0) / np.log(k)
    sweep = np.sin(phase)
    fade = int(sample_rate * 0.005)
    if fade > 0 and n > 2 * fade:
        ramp = np.linspace(0.0, 1.0, fade)
        sweep[:fade] *= ramp
        sweep[-fade:] *= ramp[::-1]
    return sweep.astype(np.float32)


def measure(
    input_device: DeviceInfo,
    output_device: DeviceInfo,
    sample_rate: int = 48000,
    block_size: int = 256,
    exclusive: bool = True,
    input_channel: int = 0,
    gain: float = 0.5,
    repeats: int = 3,
) -> CalibrationResult:
    """Play a chirp ``repeats`` times and return the median measured latency."""
    chirp = make_chirp(sample_rate)
    pad = int(sample_rate * 0.5)
    signal = np.zeros(len(chirp) + 2 * pad, dtype=np.float32)
    signal[pad:pad + len(chirp)] = chirp * gain

    measurements: list[tuple[int, float]] = []
    for _ in range(max(1, repeats)):
        captured = _play_and_record(
            signal, input_device, output_device, sample_rate, block_size,
            exclusive, input_channel,
        )
        delay, conf = _find_delay(captured, chirp, pad)
        if delay is not None:
            measurements.append((delay, conf))

    reported = 0
    try:
        reported = int(
            (output_device.low_output_latency + input_device.low_input_latency) * sample_rate
        )
    except Exception:  # noqa: BLE001
        pass

    if not measurements:
        return CalibrationResult(0, sample_rate, 0.0, reported)

    measurements.sort(key=lambda m: m[0])
    delay, conf = measurements[len(measurements) // 2]
    return CalibrationResult(delay, sample_rate, conf, reported)


def _play_and_record(
    signal: np.ndarray,
    input_device: DeviceInfo,
    output_device: DeviceInfo,
    sample_rate: int,
    block_size: int,
    exclusive: bool,
    input_channel: int,
) -> np.ndarray:
    n = len(signal)
    out_channels = min(2, output_device.max_output_channels)
    in_channels = min(max(1, input_channel + 1), input_device.max_input_channels)
    captured = np.zeros(n, dtype=np.float32)
    cursor = {"out": 0, "in": 0}

    def callback(indata, outdata, frames, _time, _status):
        o = cursor["out"]
        take = max(0, min(frames, n - o))
        outdata[:] = 0.0
        if take:
            outdata[:take, 0] = signal[o:o + take]
            if out_channels > 1:
                outdata[:take, 1] = signal[o:o + take]
        cursor["out"] = o + frames

        i = cursor["in"]
        keep = max(0, min(frames, n - i))
        if keep:
            captured[i:i + keep] = indata[:keep, min(input_channel, indata.shape[1] - 1)]
        cursor["in"] = i + frames
        if cursor["in"] >= n:
            raise sd.CallbackStop

    with sd.Stream(
        device=(input_device.index, output_device.index),
        channels=(in_channels, out_channels),
        samplerate=sample_rate,
        blocksize=block_size,
        dtype="float32",
        latency="low",
        extra_settings=(
            extra_settings(input_device, exclusive),
            extra_settings(output_device, exclusive),
        ),
        callback=callback,
    ) as stream:
        while stream.active:
            sd.sleep(20)
    return captured


def _find_delay(
    captured: np.ndarray, chirp: np.ndarray, emitted_at: int
) -> tuple[int | None, float]:
    """Cross-correlate and return (round-trip samples, confidence)."""
    if captured.size == 0 or float(np.max(np.abs(captured))) < 1e-5:
        return None, 0.0

    x = captured - float(np.mean(captured))
    corr = np.correlate(x, chirp, mode="valid")
    peak_index = int(np.argmax(np.abs(corr)))
    peak = float(np.abs(corr[peak_index]))
    norm = float(np.linalg.norm(x) * np.linalg.norm(chirp)) or 1.0
    confidence = min(1.0, peak / norm * 4.0)

    delay = peak_index - emitted_at
    if delay < 0:
        return None, confidence
    return delay, confidence
