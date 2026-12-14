"""A dead transport must look dead: device health, the playhead, and Play past the end.

The bug (2026-12-01, user on FL Studio ASIO / Focusrite): Play did nothing and the
playhead "sat on the same spot going back and forth". Two causes:

* Play from at or past the end of a short (new) song stopped in the instant it
  started, and the real-time engine's playhead was drawn moving for a frame, then
  snapped back, on every press.
* The playhead was extrapolated between status pushes whenever the server said
  "playing", even when its position was not moving (a stalled or restarting
  device), so it crept forward and snapped back.

Now the server reports device health with every push (running, age of the last
callback, how often the device has (re)started, the driver's last error); the app
draws the playhead moving only while the server's position really moves, and says
"Audio device stopped: <reason>" once, stopping the transport.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio import realtime as rt  # noqa: E402
from acapella.audio.engine import TransportState  # noqa: E402
from acapella.core.model import Note  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


def _client() -> rt.EngineClient:
    c = rt.EngineClient()
    c._opened_at = time.monotonic() - 5.0
    c.last_status = "Focusrite USB ASIO (ASIO)"
    return c


def _status(**kw) -> dict:
    msg = {"event": "status", "playing": True, "position": 1.0, "device_open": True,
           "device_running": True, "callback_age_ms": 3.0, "device_starts": 1,
           "device_error": "", "device_name": "Focusrite USB ASIO"}
    msg.update(kw)
    return msg


def test_a_running_device_is_healthy_and_the_playhead_moves():
    c = _client()
    c._state = TransportState.PLAYING
    c._on_event(_status(position=1.0))
    c._on_event(_status(position=1.03))
    assert c.device_problem == ""
    time.sleep(0.05)
    assert c.position > int(1.03 * c.sample_rate)


def test_a_stalled_position_is_not_extrapolated():
    c = _client()
    c._state = TransportState.PLAYING
    c._on_event(_status(position=2.0))
    c._on_event(_status(position=2.0))          # "playing", but not moving
    time.sleep(0.08)
    assert c.position == int(round(2.0 * c.sample_rate))


def test_extrapolation_is_capped():
    c = _client()
    c._state = TransportState.PLAYING
    c._on_event(_status(position=0.0))
    c._on_event(_status(position=0.5))
    c._remote_at -= 5.0                          # pushes stopped arriving
    assert c.position <= int(round((0.5 + c.MAX_EXTRAPOLATION) * c.sample_rate))


def test_a_device_that_stops_calling_back_is_named():
    c = _client()
    c._on_event(_status(device_running=False, device_error="ASIO driver stopped"))
    assert "has stopped sending audio" in c.device_problem
    assert "ASIO driver stopped" in c.device_problem
    c._on_event(_status(callback_age_ms=2500.0))
    assert "stopped" in c.device_problem
    c._on_event(_status())
    assert c.device_problem == ""


def test_a_reopen_storm_is_named():
    c = _client()
    for n in range(1, 6):
        c._on_event(_status(device_starts=n))
    assert "keeps restarting" in c.device_problem


def test_an_older_server_without_health_fields_is_trusted():
    c = _client()
    c._on_event({"event": "status", "playing": True, "position": 1.0})
    assert c.device_problem == ""


def test_just_opened_is_not_a_stall():
    c = _client()
    c._opened_at = time.monotonic()
    c._on_event(_status(callback_age_ms=-1.0))
    assert c.device_problem == ""


def test_the_studio_says_it_once_and_stops(tmp_path):
    studio = make(tmp_path)

    class Dev:
        device_problem = ""
        stream_lost = False
        state = TransportState.PLAYING
        monitor_channel = 0
        stopped = 0

        def stop(self):
            self.stopped += 1
            self.state = TransportState.STOPPED

    dev = Dev()
    real = studio.engine
    studio.engine = dev
    try:
        dev.device_problem = "Focusrite USB ASIO keeps restarting (4 times in 10 s)"
        first = studio.service()
        assert any(m.startswith("Audio device stopped: Focusrite") for m in first)
        assert dev.stopped == 1
        assert not any("Audio device" in m for m in studio.service())     # once
        dev.device_problem = ""
        assert "The audio device is running again." in studio.service()
    finally:
        studio.engine = real


def test_play_past_the_end_of_a_short_song_plays_on(tmp_path):
    studio = make(tmp_path)
    calls = []

    class Eng:
        loop_enabled = False
        mix_frames = 0
        position = 0

        def play(self, start, stop):
            calls.append((start, stop))

    studio.engine = Eng()
    studio.audio.ready = True
    studio.project.settings.click_enabled = False        # with the metronome on, Play runs until Stop
    end_beat = studio.project.end_beat()
    studio.play(end_beat + 8.0)                          # well past the end
    start, stop = calls[-1]
    assert stop > start + studio.beat_to_frame(16 * 4 - 1) - studio.beat_to_frame(0)
    studio.play(0.0)                                     # from the top: still stops at the end
    start, stop = calls[-1]
    assert stop == studio.song_end_frame()
