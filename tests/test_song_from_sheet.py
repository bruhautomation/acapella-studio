"""File > New song from sheet music: a PDF in, a saved song with every part (notes + lyrics) out, then the
offer to sing it in your AI voice. Also the octave fitting that puts each part where the voice sings best
and moves it back to the written pitch.

Drives the real dialogs (sheet reading runs the ai/ engine on an engraved PDF: a few seconds)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

from acapella.core import ai_voice as AV  # noqa: E402
from acapella.core.from_recording import AI_DIR, sheet_problem  # noqa: E402

PDF = AI_DIR / "testdata" / "pdfcorpus" / "12_five_part_lyrics" / "musescore.pdf"


def test_a_part_far_from_the_voice_is_moved_one_octave_toward_it():
    assert AV.fit_octave([67, 69, 72, 64], 48) == -1      # soprano, sung by a low voice
    assert AV.fit_octave([43, 45, 50], 48) == 0           # bass already fits
    assert AV.fit_octave([40, 43], 62) == 1               # bass, sung by a high voice
    assert AV.fit_octave([60, 62], None) == 0             # voice range unknown: as written


def test_a_part_sung_an_octave_down_comes_back_at_the_written_pitch_with_the_same_vowel(tmp_path):
    from scipy.signal import lfilter

    sr = 48000
    y = np.zeros(sr * 2)
    y[:: int(sr / 110)] = 1.0                              # sung at 110 Hz (MIDI 45)
    for f, bw in ((700, 90), (1200, 110), (2600, 160)):    # an "ah"
        r, th = np.exp(-np.pi * bw / sr), 2 * np.pi * f / sr
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    wav = tmp_path / "Soprano.wav"
    sf.write(wav, (0.3 * y / np.abs(y).max()).astype(np.float32), sr)
    out = AV.written_pitch(wav, {"octave": -1, "notes": [[0.0, 2.0, 57, "ah"]]})
    z, _ = sf.read(out)

    def f0(x):
        x = x[sr // 2: sr]
        ac = np.correlate(x, x, "full")[len(x) - 1:]
        lo = sr // 600
        return sr / (lo + np.argmax(ac[lo: sr // 60]))

    def envelope_peak(x):
        from scipy.ndimage import uniform_filter1d
        spec = np.abs(np.fft.rfft(x[sr // 2: sr] * np.hanning(sr // 2)))
        fr = np.fft.rfftfreq(sr // 2, 1 / sr)
        band = (fr > 300) & (fr < 1600)
        return fr[band][np.argmax(uniform_filter1d(spec, 400)[band])]

    assert abs(f0(z) - 220) < 4                             # the written A3
    assert abs(envelope_peak(z) - envelope_peak(y)) < 120   # same vowel: formants not moved
    assert np.max(np.abs(z)) <= 0.99 and len(z) == 2 * sr
    level = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)))  # noqa: E731
    assert abs(level(z) - level(sf.read(wav)[0])) < 1.0     # as loud as it was sung


@pytest.mark.skipif(sheet_problem() is not None or not PDF.exists(), reason="ai engine or test PDF missing")
def test_new_song_from_sheet_music_gives_a_saved_song_with_every_part_and_offers_to_sing(tmp_path, monkeypatch):
    from acapella.ui.app import build_app
    from acapella.ui.sheet_import import SheetImportDialog

    app, w = build_app(["test"])
    target = tmp_path / "Five parts.acapproj"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    monkeypatch.setattr(w, "_confirm_discard", lambda: True)
    asked, sung = [], []
    monkeypatch.setattr(w, "_ask_sing_now", lambda: asked.append(1) or True)
    monkeypatch.setattr(w, "_sing_ai_voice", lambda: sung.append(1))
    started = []

    def drive():
        dlg = QApplication.activeModalWidget()
        if isinstance(dlg, SheetImportDialog):
            if not started:
                started.append(1)
                dlg.score.setText(str(PDF))
                dlg.run.click()
        elif dlg is not None and dlg.windowTitle().lower().startswith("import"):
            dlg.accept()                                    # the MIDI import screen: take the parts as read
        if not sung and not asked:
            QTimer.singleShot(150, drive)

    QTimer.singleShot(150, drive)
    try:
        assert w._song_from_sheet() is True
        project = w.studio.project
        parts = [p for p in project.score.parts if p.notes]
        assert len(parts) == 5
        assert all(any(n.lyric for n in p.notes) for p in parts)
        assert w.studio.session.folder is not None and Path(w.studio.session.folder).exists()
        if AV.voice_problem() is None:
            assert asked and sung
    finally:
        w.close()
