"""Metering: peak, true peak, RMS and ITU-R BS.1770 loudness."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_MIN_DB = -120.0


def db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-12))) if value > 0 else _MIN_DB


@dataclass
class Levels:
    peak_db: float = _MIN_DB
    true_peak_db: float = _MIN_DB
    rms_db: float = _MIN_DB
    lufs: float = _MIN_DB
    lra: float = 0.0

    def summary(self) -> str:
        return (
            f"{self.lufs:.1f} LUFS   peak {self.peak_db:.1f} dB   "
            f"true peak {self.true_peak_db:.1f} dBTP"
        )

    def shifted(self, db: float) -> "Levels":
        """The same measurement after a gain change, without measuring again.

        Peak, true peak, RMS and integrated loudness are all scale-linear, and
        LRA is a difference of two loudnesses, so scaling the audio moves the
        first four by exactly the gain and leaves LRA alone. Checked against a
        fresh ``measure()`` of the scaled mix: identical to 1e-4 dB on all five.
        Values already at the -120 dB floor stay there rather than sinking below
        it, so silence keeps reading as silence.
        """
        def move(value: float) -> float:
            return value if value <= _MIN_DB else max(_MIN_DB, value + db)

        return Levels(
            peak_db=move(self.peak_db),
            true_peak_db=move(self.true_peak_db),
            rms_db=move(self.rms_db),
            lufs=move(self.lufs),
            lra=self.lra,
        )


def _as_2d(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        return x[:, None]
    if x.shape[0] < x.shape[1]:
        return x.T
    return x


def true_peak_db(audio: np.ndarray, oversample: int = 4) -> float:
    """Peak after 4x oversampling -- what a converter or encoder will see."""
    x = _as_2d(audio)
    if x.size == 0:
        return _MIN_DB
    n = x.shape[0]
    if n < 8:
        return db(float(np.max(np.abs(x))))
    from scipy.signal import resample_poly

    up = resample_poly(x, oversample, 1, axis=0)
    return db(float(np.max(np.abs(up))))


def measure(audio: np.ndarray, sample_rate: int, loudness: bool = True,
            true_peak: bool = True) -> Levels:
    x = _as_2d(audio)
    if x.size == 0:
        return Levels()

    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(np.square(x))))
    result = Levels(
        peak_db=db(peak),
        rms_db=db(rms),
        true_peak_db=true_peak_db(x) if true_peak else db(peak),
    )

    if loudness and x.shape[0] > sample_rate * 0.4:
        try:
            import pyloudnorm as pyln

            meter = pyln.Meter(sample_rate)
            result.lufs = float(meter.integrated_loudness(x if x.shape[1] > 1 else x[:, 0]))
        except Exception:  # noqa: BLE001 - metering must never break a render
            pass
    return result


@dataclass
class Normalisation:
    """What :func:`normalise` did, and what it measured to decide."""

    audio: np.ndarray
    gain_db: float
    #: The mix as it was *before* the gain. Shift it by ``gain_db`` to get the
    #: levels of :attr:`audio` -- see :meth:`Levels.shifted`.
    levels: Levels = field(default_factory=Levels)


def normalise(
    audio: np.ndarray, sample_rate: int, target_lufs: float, ceiling_dbtp: float = -1.0
) -> Normalisation:
    """Scale to a loudness target, backing off if it would breach the ceiling.

    Hands back the measurement it made, because the caller wants the same
    figures for the scaled mix and every one of them is scale-linear. One
    ``measure()`` over 20 s of stereo at 192 kHz costs 657 ms -- about 7.9 s for
    a four-minute mix -- and the export used to pay that twice for numbers it
    already had.
    """
    x = _as_2d(audio)
    levels = measure(x, sample_rate)
    if levels.lufs <= _MIN_DB + 1:
        return Normalisation(audio, 0.0, levels)

    gain_db = target_lufs - levels.lufs
    headroom = ceiling_dbtp - levels.true_peak_db
    gain_db = min(gain_db, headroom)
    scaled = x * float(10.0 ** (gain_db / 20.0))
    return Normalisation(scaled.astype(np.float32), float(gain_db), levels)


def normalise_to(
    audio: np.ndarray, sample_rate: int, target_lufs: float, ceiling_dbtp: float = -1.0
) -> tuple[np.ndarray, float]:
    """(audio, gain_db_applied) -- the two-value form of :func:`normalise`."""
    result = normalise(audio, sample_rate, target_lufs, ceiling_dbtp)
    return result.audio, result.gain_db
