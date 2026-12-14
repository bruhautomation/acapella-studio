"""The metronome keeps clicking through a long take.

The Studio builds the click to the song's end plus 8 beats. On a new song --
nothing recorded yet, so it ends at beat 0 -- that was two bars: recording the
first part, the click stopped a couple of bars in. The engines now lay the click
a few minutes ahead of the playhead and extend it as it goes.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

from acapella.audio.engine import AudioEngine
from acapella.core.timebase import TempoMap

SR = 48000


def _tm() -> TempoMap:
    return TempoMap.constant(120.0, 4, 4) if hasattr(TempoMap, "constant") else TempoMap()


def _beats_between(positions: np.ndarray, a_s: float, b_s: float) -> int:
    return int(((positions >= a_s * SR) & (positions < b_s * SR)).sum())


def test_an_empty_songs_click_reaches_past_two_bars_once_playing():
    engine = AudioEngine(SR, 256)
    tm = _tm()
    engine.set_click_from_tempo(tm, 8.0)                  # refresh_click on an empty song
    assert engine._click[0].max() < 4 * SR, "the short track the bug came from"
    engine.play(0)
    positions = engine._click[0]
    beat_s = tm.beat_to_time(1.0)
    # Every beat of the next couple of minutes is there.
    assert _beats_between(positions, 0.0, 120.0) == round(120.0 / beat_s)


def test_the_click_follows_the_playhead_through_a_long_take():
    engine = AudioEngine(SR, 256)
    tm = _tm()
    engine.set_click_from_tempo(tm, 8.0, count_in_bars=1, count_in_from_beat=0.0)
    engine.play(0)
    beat_s = tm.beat_to_time(1.0)
    # Walk the playhead through 25 minutes the way the window's clock would.
    for second in range(0, 25 * 60, 5):
        engine.keep_click_ahead(second * SR)
        positions = engine._click[0]
        assert _beats_between(positions, second, second + 30.0) == round(30.0 / beat_s), second
    # The count-in is still there, once.
    assert (engine._click[0] < 0).sum() == 4


def test_a_refresh_mid_take_does_not_cut_the_click_back():
    engine = AudioEngine(SR, 256)
    tm = _tm()
    engine.set_click_from_tempo(tm, 8.0)
    engine.play(0)
    engine.keep_click_ahead(600 * SR)
    engine.set_click_from_tempo(tm, 8.0)                  # an edit while recording
    assert _beats_between(engine._click[0], 600.0, 660.0) == round(60.0 / tm.beat_to_time(1.0))


def test_the_metronome_off_stays_off():
    engine = AudioEngine(SR, 256)
    tm = _tm()
    engine.set_click_from_tempo(tm, 8.0, count_in_bars=1, song_clicks=False)
    engine.play(0)
    engine.keep_click_ahead(300 * SR)
    assert (engine._click[0] >= 0).sum() == 0


def _onsets(audio: np.ndarray) -> np.ndarray:
    hot = np.flatnonzero(np.abs(audio) > 0.05)
    if hot.size == 0:
        return hot
    return hot[np.concatenate([[True], np.diff(hot) > SR // 20])]


def test_the_realtime_click_stem_slides_along_a_long_recording(tmp_path):
    from tests.test_realtime_engine import make_client, sent

    tm = _tm()
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.click_gain = 0.5
        engine.set_click_from_tempo(tm, 8.0)
        engine.play(0)
        beat = tm.beat_to_time(1.0) * SR
        # The clock ticking through 20 minutes of playing.
        for second in range(0, 20 * 60, 2):
            engine._remote_pos = float(second)
            engine._remote_at = __import__("time").monotonic()
            engine.keep_click_ahead(second * SR)
            stems = [m for m in sent(tmp_path / "log.jsonl")
                     if m["cmd"] == "stem" and m["id"] == engine.CLICK_ID]
            last = stems[-1]
            start = float(last.get("start", 0.0))
            audio, rate = sf.read(last["file"], dtype="float32")
            assert rate == SR
            # The stem covers the playhead and the next minute, clicking on every beat.
            assert start <= second
            assert start + len(audio) / SR >= second + 60.0 - beat / SR, second
            onsets = _onsets(audio) + int(round(start * SR))
            ahead = onsets[(onsets >= second * SR) & (onsets < (second + 60) * SR)]
            assert len(ahead) == round(60 * SR / beat), second
            assert np.allclose(np.diff(ahead), beat, atol=2)
            # And stays a few minutes long, not the whole take.
            assert len(audio) / SR < 4 * 60
        windows = {float(m.get("start", 0.0)) for m in sent(tmp_path / "log.jsonl")
                   if m["cmd"] == "stem" and m["id"] == engine.CLICK_ID}
        assert 5 <= len(windows) <= 20, "slid now and then, not every tick"
    finally:
        engine.close()
