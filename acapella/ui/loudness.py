"""Master loudness, as streaming services measure it: short-term and integrated LUFS (ITU-R BS.1770 / EBU
R128), true peak in dBTP, and the master chain's gain reduction where the engine reports it.

Measured on the rendered mix (``RenderResult.audio``) once per render, in a worker thread; the meter then
reads the value at the playhead.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QProgressBar, QWidget

from . import theme

log = logging.getLogger(__name__)

BLOCK = 0.1                 # seconds per short-term step
SHORT_TERM = 3.0            # EBU R128 short-term window
#: Common delivery targets, shown in the tooltip.
TARGETS = "Streaming targets: Spotify / YouTube about -14 LUFS, Apple Music -16; keep true peak under -1 dBTP."


class Analysis:
    """Loudness of one render: per-block K-weighted power, integrated LUFS, true peak.

    Worked through the song a few seconds at a time: copying, filtering and 4x oversampling a whole
    4-minute song at once took over a gigabyte."""

    #: Samples per piece of work (a whole number of 100 ms blocks at any rate below 480 kHz).
    CHUNK_BLOCKS = 50
    #: Input samples either side of a piece for the oversampling filter to settle (it is ~10 long).
    PAD = 64

    def __init__(self, audio: np.ndarray, sr: int, start_frame: int) -> None:
        import pyloudnorm
        from scipy.signal import lfilter, resample_poly

        self.sr, self.start_frame = int(sr), int(start_frame)
        x = np.asarray(audio)
        if x.ndim == 1:
            x = x[:, None]
        frames, channels = x.shape
        meter = pyloudnorm.Meter(self.sr)
        # The meter's own BS.1770 K-weighting filters, run piece by piece with their state carried over.
        stages = [(f.b, f.a, f.passband_gain, np.zeros((2, channels))) for f in meter._filters.values()]
        hop = max(1, int(BLOCK * self.sr))
        n = frames // hop
        power = np.zeros(n)
        peak = 0.0
        step = hop * self.CHUNK_BLOCKS
        for s in range(0, max(n * hop, frames), step):
            e = min(frames, s + step)
            chunk = np.asarray(x[s:e], dtype=np.float64)
            # True peak: 4x oversampled (BS.1770 Annex 2), with a little context either side.
            a0, b0 = max(0, s - self.PAD), min(frames, e + self.PAD)
            padded = np.asarray(x[a0:b0], dtype=np.float32)
            up = resample_poly(padded, 4, 1, axis=0)[(s - a0) * 4:(s - a0 + (e - s)) * 4]
            if up.size:
                peak = max(peak, float(np.max(np.abs(up))))
            # K-weighting, then mean square per 100 ms block (summed over channels, BS.1770 weights = 1).
            weighted = chunk
            for i, (b, a, gain, zi) in enumerate(stages):
                out, zf = lfilter(b, a, weighted, axis=0, zi=zi)
                stages[i] = (b, a, gain, zf)
                weighted = gain * out
            first, last = s // hop, min(n, e // hop)
            if last > first:
                body = weighted[: (last - first) * hop]
                power[first:last] = (body ** 2).reshape(last - first, hop, -1).mean(axis=1).sum(axis=1)
        self.block_power = power
        self.true_peak = 20 * np.log10(peak) if peak > 0 else float("-inf")
        self.integrated = self._integrated(power) if frames > int(0.4 * self.sr) else float("-inf")

    @staticmethod
    def _integrated(power: np.ndarray) -> float:
        """Gated integrated loudness (BS.1770-4): 400 ms blocks every 100 ms, an absolute gate at
        -70 LUFS and a relative one 10 LU under the mean of what passed."""
        if len(power) < 4:
            return float("-inf")
        blocks = np.convolve(power, np.ones(4) / 4.0, mode="valid")
        with np.errstate(divide="ignore"):
            loud = -0.691 + 10 * np.log10(blocks)
        kept = blocks[loud >= -70.0]
        if not kept.size:
            return float("-inf")
        relative = -0.691 + 10 * np.log10(kept.mean()) - 10.0
        kept = blocks[(loud > relative) & (loud > -70.0)]
        if not kept.size or kept.mean() <= 0:
            return float("-inf")
        return float(-0.691 + 10 * np.log10(kept.mean()))

    def short_term(self, frame: int) -> float:
        """Loudness of the 3 s before ``frame`` (a song position in samples), in LUFS."""
        i = int((frame - self.start_frame) / (BLOCK * self.sr))
        k = int(SHORT_TERM / BLOCK)
        if i <= 0 or not len(self.block_power):
            return float("-inf")
        seg = self.block_power[max(0, i - k): min(i, len(self.block_power))]
        mean = float(seg.mean()) if seg.size else 0.0
        return -0.691 + 10 * np.log10(mean) if mean > 0 else float("-inf")


#: The last render measured: (the RenderResult itself, its Analysis or None where it failed). Holding the
#: result keeps its id from being reused by a newer one (an id() key once showed a stale reading).
_cache: dict[str, tuple] = {}
_lock = threading.Lock()
#: One measuring thread at a time; a newer render waiting replaces any older one that has not started.
_worker = {"running": False, "pending": None}


def _measure(result, signals) -> None:
    """Ask for ``result`` to be measured; ``signals.ready`` is emitted when it is (or has failed)."""
    with _lock:
        _worker["pending"] = (result, signals)
        if _worker["running"]:
            return
        _worker["running"] = True
    threading.Thread(target=_run, daemon=True, name="loudness").start()


def _run() -> None:
    while True:
        with _lock:
            job = _worker["pending"]
            _worker["pending"] = None
            if job is None:
                _worker["running"] = False
                return
        result, signals = job
        try:
            a = Analysis(result.audio, result.sample_rate, result.start_frame)
        except Exception:  # noqa: BLE001 - a meter never breaks the window
            log.warning("Loudness measurement failed", exc_info=True)
            a = None
        with _lock:
            _cache.clear()                                # one render at a time is plenty
            _cache["last"] = (result, a)
        try:
            signals.ready.emit()
        except RuntimeError:                              # its panel has gone
            pass


class _Signals(QObject):
    ready = Signal()


def fmt(value: float, unit: str) -> str:
    return "–" if not np.isfinite(value) else f"{value:.1f} {unit}"


class LoudnessPanel(QFrame):
    """The master's loudness: short-term with a bar, integrated, true peak and gain reduction."""

    INTEGRATED_TIP = "Loudness of the whole song (EBU R128 integrated, gated LUFS). " + TARGETS
    GUIDE_NOTE = ("\n* Measured on what you hear, guide notes included (MIDI GUIDE is on). An export "
                  "leaves them out, so it can measure quieter.")

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setProperty("role", "card")
        self.setFixedWidth(170)
        self.setToolTip("How loud the master is, the way streaming services measure it. " + TARGETS)
        grid = QGridLayout(self)
        grid.setContentsMargins(theme.SPACE_S, theme.SPACE_S, theme.SPACE_S, theme.SPACE_S)
        grid.setVerticalSpacing(theme.SPACE_XS)
        title = QLabel("LOUDNESS")
        title.setProperty("role", "group-caption")
        title.setToolTip(self.toolTip())
        grid.addWidget(title, 0, 0, 1, 2)
        self.short = self._row(grid, 1, "Short-term", "Loudness of the last 3 seconds at the playhead "
                                                      "(EBU R128 short-term, LUFS)")
        self.bar = QProgressBar()
        self.bar.setRange(0, 60)                          # -60 .. 0 LUFS
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setToolTip("Short-term loudness: the bar's right end is 0 LUFS")
        grid.addWidget(self.bar, 2, 0, 1, 2)
        self.integrated = self._row(grid, 3, "Integrated", self.INTEGRATED_TIP)
        self.peak = self._row(grid, 4, "True peak", "The highest peak between samples (4x oversampled, dBTP). "
                                                    "Above -1 dBTP, encoding to MP3/AAC can distort.")
        self.gr = self._row(grid, 5, "Gain red.", "How much the master's effects (compressor, limiter) are "
                                                  "turning the mix down right now, in dB. 0 = untouched.")
        self.gr.setText("–")
        # Owned by the panel and connected to a bound method: a lambda kept calling a panel the
        # mixer had already rebuilt and deleted.
        self._signals = _Signals(self)
        self._signals.ready.connect(self._ready)
        self._busy = None                                 # the result asked for, while it is measured
        self._frame, self._playing = 0, False

    def _guide_heard(self, result) -> bool:
        """Did this render have guide notes in it? Worked out once per render."""
        known = getattr(self, "_guide_for", None)
        if known is not None and known[0] is result:
            return known[1]
        heard = False
        project = self.studio.project
        if getattr(project.settings, "guide_tones_enabled", False):
            try:
                tracks = [t for t in project.tracks if project.audible(t)]
                heard = bool(self.studio.renderer.guide_note_list(tracks))
            except Exception:  # noqa: BLE001 - a meter never breaks the window
                heard = False
        self._guide_for = (result, heard)
        return heard

    def _ready(self) -> None:
        self.update_at(self._frame, self._playing)

    def _row(self, grid: QGridLayout, row: int, name: str, tip: str) -> QLabel:
        label = QLabel(name)
        label.setProperty("role", "caption")
        label.setToolTip(tip)
        value = QLabel("–")
        value.setProperty("role", "readout-small")
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        value.setToolTip(tip)
        grid.addWidget(label, row, 0)
        grid.addWidget(value, row, 1)
        return value

    def _analysis(self, result) -> Analysis | None:
        with _lock:
            done = _cache.get("last")
        if done is not None and done[0] is result:
            return done[1]                                # None: it could not be measured
        if self._busy is result:
            return None
        self._busy = result
        _measure(result, self._signals)
        return None

    @staticmethod
    def gain_reduction(result, frame: int, fader_db: float) -> float | None:
        """dB the master chain takes off at ``frame``: its output over its input (the render's
        "master" and "master:pre" envelopes), less the master fader. None where it cannot be told
        (no envelopes -- the real-time engine's levels -- or near silence)."""
        envs = getattr(result, "envelopes", None) or {}
        post, pre = envs.get("master"), envs.get("master:pre")
        if post is None or pre is None or not len(post) or not len(pre):
            return None
        rate = float(getattr(result, "envelope_rate", 100.0) or 100.0)
        i = int((frame - result.start_frame) / float(result.sample_rate or 1) * rate)
        if not 0 <= i < min(len(post), len(pre)):
            return None
        a = float(np.max(np.asarray(post[i])))
        b = float(np.max(np.asarray(pre[i])))
        if b < 1e-4 or a <= 0:
            return None
        return min(0.0, 20 * np.log10(a / b) - float(fader_db))

    def update_at(self, frame: int, playing: bool) -> None:
        self._frame, self._playing = frame, playing
        result = self.studio.render_state.last_result
        if result is None or getattr(result, "audio", None) is None or not len(result.audio):
            return
        a = self._analysis(result)
        if a is None:
            return
        st = a.short_term(frame) if playing else float("-inf")
        self.short.setText(fmt(st, "LUFS"))
        self.bar.setValue(int(max(0, min(60, 60 + st))) if np.isfinite(st) else 0)
        # What plays includes the guide notes (MIDI GUIDE on), which an export never has: say so
        # rather than show a figure the exported file will not match.
        guide = self._guide_heard(result)
        self.integrated.setText(fmt(a.integrated, "LUFS") + (" *" if guide and np.isfinite(a.integrated) else ""))
        self.integrated.setToolTip(self.INTEGRATED_TIP + (self.GUIDE_NOTE if guide else ""))
        gr = self.gain_reduction(result, frame, self.studio.project.master.gain_db) if playing else None
        self.gr.setText("–" if gr is None else f"{gr:.1f} dB")
        self.peak.setText(fmt(a.true_peak, "dBTP"))
        hot = np.isfinite(a.true_peak) and a.true_peak > -1.0
        role = "bad" if hot else "readout-small"
        if self.peak.property("role") != role:
            self.peak.setProperty("role", role)
            self.peak.setStyleSheet("")
