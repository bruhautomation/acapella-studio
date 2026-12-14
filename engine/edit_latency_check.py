"""How long from a pitch/quantise edit to the engine holding the new audio?

    .venv\\Scripts\\python.exe engine\\edit_latency_check.py

A temporary copy of the Mary song; the Lead clip with pitch correction on. Edits
are made the way the pitch editor makes them (clip.note_edit(...) then
studio.invalidate_clip), and timed until:

* real-time engine: the new dry stem has been sent to the server (no device is
  opened -- the server renders offline only);
* classic engine: the re-rendered mix has been swapped into the player.

Also checks that the audio the engine got for the edit is exactly the final render.
"""
from __future__ import annotations

import faulthandler
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"


def main() -> None:
    faulthandler.dump_traceback_later(170, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_edit_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"              # no device for either engine
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import soundfile as sf

    from acapella.audio import realtime as rt
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.dsp import correct as co

    work = Path(tempfile.mkdtemp(prefix="strata_edit_")) / SONG.name
    shutil.copytree(SONG, work)

    def lead_clip(st):
        lead = next(t for t in st.project.tracks if t.name == "Lead")
        clip = st.project.clips_on(lead.id)[0]
        return lead, clip

    # -- real-time engine ------------------------------------------------------
    st = Studio(Session.open(work))
    engine = rt.EngineClient()
    st.engine = engine
    st._bridge = rt.RealtimeBridge(st, engine)
    engine.ensure_server()
    lead, clip = lead_clip(st)
    clip.correction.enabled = True
    st.invalidate_clip(clip.id)
    t0 = time.perf_counter()
    st.wait_for_render(160)
    print(f"[real-time] first full sync with correction on: {time.perf_counter() - t0:.2f} s")
    sent: list = []
    call = st._bridge.sync.call

    def spy(cmd, **kw):
        if cmd == "stem" and kw.get("id") == lead.id:
            sent.append((time.perf_counter(), kw.get("file", "")))
        return call(cmd, **kw)

    st._bridge.sync.call = spy
    an = st.renderer.analyse(clip)
    results = []
    for i, note in enumerate(an.notes[5:10]):
        key = co.note_key_for(an, note)
        sent.clear()
        t0 = time.perf_counter()
        clip.note_edit(key).pitch = 1.0 if i % 2 == 0 else -1.0       # what dragging a note does
        st.invalidate_clip(clip.id)
        st.wait_for_render(30)
        first = sent[0][0] - t0 if sent else float("nan")
        results.append(first)
        print(f"[real-time] note {i + 1}: edit -> new stem at the engine in {first:.2f} s "
              f"(of which 0.18 s is the edit debounce); segments re-rendered "
              f"{st.renderer.segments_rendered}")
    # The stem the engine plays must be what a fresh full render produces.
    stem_file = sent[-1][1]
    engine_audio, _ = sf.read(stem_file, dtype="float32")
    from acapella.dsp.render import Renderer
    fresh = Renderer(st.session).track_dry(lead)
    n = min(len(fresh), len(engine_audio))
    print(f"[real-time] stem sent for the last edit vs a fresh full render: "
          f"max abs diff {float(np.max(np.abs(engine_audio[:n] - fresh[:n]))):.2e}")
    # Quantise: move a note in time.
    note = an.notes[12]
    sent.clear()
    t0 = time.perf_counter()
    clip.note_edit(co.note_key_for(an, note)).time = 0.05
    st.invalidate_clip(clip.id)
    st.wait_for_render(30)
    print(f"[real-time] quantise/time edit -> new stem in {sent[0][0] - t0 if sent else float('nan'):.2f} s; "
          f"segments re-rendered {st.renderer.segments_rendered}")
    st.shutdown()

    # -- classic engine ------------------------------------------------------
    st2 = Studio(Session.open(work))
    lead2, clip2 = lead_clip(st2)
    clip2.correction.enabled = True
    st2.invalidate_clip(clip2.id)
    st2.wait_for_render(160)
    an2 = st2.renderer.analyse(clip2)
    times = []
    for i, note in enumerate(an2.notes[5:8]):
        t0 = time.perf_counter()
        clip2.note_edit(co.note_key_for(an2, note)).pitch = 2.0
        st2.invalidate_clip(clip2.id)
        st2.wait_for_render(60)
        times.append(time.perf_counter() - t0)
    print("[classic] note edit -> new mix in the player: " + ", ".join(f"{t:.2f} s" for t in times))
    st2.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
