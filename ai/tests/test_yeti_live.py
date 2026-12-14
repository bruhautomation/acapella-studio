"""Live check with a real Blue Yeti plugged in (skips if none). Reproduces how the web app uses the mic:
the list is built on one worker thread (devices get renumbered on every re-scan), and the recording runs on
another. Both broke the Record button before. Usage: python tests/test_yeti_live.py"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import paths  # noqa: E402,F401
from core import recorder as R  # noqa: E402

inputs = R.list_inputs()
yeti = [(label, key) for label, key in inputs if "yeti" in label.lower()]
if not yeti:
    print("SKIP  no Yeti connected")
    raise SystemExit(0)
label, key = yeti[0]
assert inputs[0][1] == key, f"the Yeti should be first in the list, got {inputs[0][0]}"
assert key.startswith("Windows WASAPI|"), key

# a re-scan on another thread (the refresh button / page load), then record on a third
t = threading.Thread(target=R.list_inputs)
t.start()
t.join()
box: dict = {}


def go():
    try:
        box["r"] = R.record(key, 1.5)
    except Exception as e:  # noqa: BLE001
        box["e"] = e


t = threading.Thread(target=go)
t.start()
t.join()
assert "r" in box, f"recording on a worker thread failed: {box.get('e')}"
y, sr, rep = box["r"]
assert "Yeti" in rep["device"], rep
print(f"PASS  recorded {len(y) / sr:.1f} s on a worker thread from {rep['device']} via {key.split('|')[0]} "
      f"at {sr} Hz, {rep['channel_used']}, level {rep['level_db']} dB")
