"""Live check: MIC IN keeps showing the input level whether Monitor is on or off.

    .venv\Scripts\python.exe engine\meter_live_check.py

Real-time server, the Yeti's microphone in and its headphone jack out. Reads the
level the MIC IN meter shows with Monitor off, on and off again. Hard cap 60 s;
scratch config folder.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-meter-live-"))
os.environ.pop("ACAPELLA_NO_AUDIO", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    faulthandler.dump_traceback_later(60, exit=True)
    from acapella.audio import devices as dv
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    devs = dv.list_devices()
    inp = next(d for d in devs if "Yeti" in d.name and "WASAPI" in d.host_api and d.max_input_channels)
    out = next(d for d in devs if "Yeti" in d.name and "WASAPI" in d.host_api and d.max_output_channels)
    studio = Studio(Session.new("Meter live"))
    studio.prefs.audio_engine = "realtime"
    studio.engine.close()
    studio.engine = studio._make_engine()
    studio.engine.on_stop = studio._on_transport_stopped
    st = studio.project.settings
    st.input_device, st.output_device, st.exclusive_mode = inp.label("in"), out.label("out"), False
    studio.apply_audio_settings()
    if "--without-fix" in sys.argv:
        studio.engine.meter_input = None          # what the app did before: meter only while monitoring
    print("realtime:", studio.realtime, "|", studio.audio.message, "|", studio.take_messages())
    try:
        for label, on in (("monitor off", False), ("monitor on", True), ("monitor off again", False)):
            studio.set_session_setting("monitor_enabled", on)
            studio.engine.monitor_active = on
            peaks = []
            t0 = time.monotonic()
            while time.monotonic() - t0 < 2.0:
                studio.service()
                peaks.append(float(studio.engine.input_peak))
                time.sleep(0.05)
            live = [p for p in peaks[10:] if p > 0]
            print(f"{label:18s}: meter non-zero on {len(live)}/{len(peaks[10:])} reads, "
                  f"max {max(peaks):.5f} ({20 * __import__('math').log10(max(peaks) or 1e-9):.1f} dBFS)")
    finally:
        studio.engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
