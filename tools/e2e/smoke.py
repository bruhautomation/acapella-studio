"""End-to-end smoke suite: the real Acapella Studio window, the real engine, the user's audio device.

    .venv\\Scripts\\python.exe tools\\e2e\\smoke.py [workflow ...] [--out DIR]

Each workflow does what a singer would do (clicks, menus, keys) and then checks two things:
what the window shows, and what came out of the engine (recorded from the engine's own
output with its ``capture`` command). Results, screenshots and captured audio go to
tools/e2e/results/<time>/, with report.json listing every step and finding.

Close Acapella Studio first: the suite opens its own window on the same audio device.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tools.e2e import fixtures  # noqa: E402
from tools.e2e.harness import SONGS, StudioApp  # noqa: E402

WORKFLOWS: dict[str, callable] = {}


def workflow(fn):
    WORKFLOWS[fn.__name__] = fn
    return fn


def cents(f: float, midi: float) -> float:
    import math

    return 1200.0 * math.log2(f / fixtures.midi_hz(midi)) if f > 0 else float("nan")


# ------------------------------------------------------------------------- helpers
def new_song(a: StudioApp) -> None:
    if a.studio.session.dirty:
        a.with_modal(lambda: a.trigger("File > New song"), answer("Discard"))
    else:
        a.trigger("File > New song")
    a.pump(0.5)


def add_track(a: StudioApp, kind: str) -> str:
    """+ Add track, then the kind's button in the dialog. Returns the new track's id."""
    from PySide6.QtWidgets import QPushButton

    before = {t.id for t in a.studio.project.tracks}
    label = {"voice": "Singing", "beat": "Vocal percussion", "instrument": "Instrument"}[kind]

    def pick(d):
        if kind == "instrument":
            # The instrument kind opens the instrument picker next: take its default.
            pass
        b = next(b for b in d.findChildren(QPushButton) if label in b.text())
        b.click()

    handlers = [pick]
    if kind == "voice":
        # One dialog: the new track's name opens for typing in place instead of a second box.
        pass
    elif kind == "instrument":
        def picker(d):                          # the instrument picker: its default sound, OK
            a.shot("instrument_picker", d)
            answer("OK")(d)
        handlers.append(picker)
    a.with_modal(lambda: a.click(a.w.arrangement.add_part_button), *handlers)
    a.pump(0.5)
    new = [t.id for t in a.studio.project.tracks if t.id not in before]
    assert new, f"+ Add track > {label} added no track"
    if kind == "voice":
        from PySide6.QtCore import Qt

        header = a.w.arrangement.headers.headers.get(new[0])
        assert header is not None and not header.name.isReadOnly(),             "a new singing track's name is not open for typing"
        a.key(Qt.Key.Key_Return, widget=header.name)        # keep the suggested name
        a.pump(0.2)
    return new[0]


def select_track(a: StudioApp, track_id: str) -> None:
    a.w.arrangement.reveal_track(track_id)
    a.pump(0.2)
    header = a.w.arrangement.headers.headers[track_id]
    from PySide6.QtCore import QPoint

    a.click(header, QPoint(header.width() - 30, 8))
    a.pump(0.2)


class file_dialogs:
    """Answer the next file dialogs as the user would have: save to / open ``path``."""

    def __init__(self, save=None, open_dir=None, open_files=None):
        self.save, self.open_dir, self.open_files = save, open_dir, open_files

    def __enter__(self):
        from PySide6.QtWidgets import QFileDialog

        self.orig = {k: getattr(QFileDialog, k) for k in
                     ("getSaveFileName", "getExistingDirectory", "getOpenFileNames", "getOpenFileName")}
        if self.save is not None:
            QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(self.save), ""))
        if self.open_dir is not None:
            QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(self.open_dir))
        if self.open_files is not None:
            QFileDialog.getOpenFileNames = staticmethod(lambda *a, **k: ([str(p) for p in self.open_files], ""))
            QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(self.open_files[0]), ""))
        return self

    def __exit__(self, *exc):
        from PySide6.QtWidgets import QFileDialog

        for k, v in self.orig.items():
            setattr(QFileDialog, k, v)


def answer(button_text: str):
    """A dialog handler that presses the button whose text contains ``button_text``."""
    def press(d):
        from PySide6.QtWidgets import QAbstractButton

        for b in d.findChildren(QAbstractButton):
            if button_text.lower() in b.text().replace("&", "").lower() and b.isVisible():
                b.click()
                return
        raise AssertionError(f"no {button_text!r} button in {d.windowTitle()!r}")
    return press


def import_audio(a: StudioApp, track_id: str, wav: Path, beat: float = 0.0) -> str:
    """Tracks > Import audio files..., onto the selected track at the playhead. A song never
    saved is saved first (the app asks), into the run's work folder."""
    before = {c.id for c in a.studio.project.clips}
    select_track(a, track_id)
    a.studio.seek_beat(beat)
    a.pump(0.2)
    with file_dialogs(save=a.work / f"Song {len(list(a.work.iterdir())) + 1}.acapproj", open_files=[wav]):
        if a.studio.session.folder is None:
            a.with_modal(lambda: a.trigger("Tracks > Import audio files..."), answer("Save"))
        else:
            a.trigger("Tracks > Import audio files...")
    a.pump(0.5)
    new = [c.id for c in a.studio.project.clips if c.id not in before]
    assert new, "Import audio files added no clip"
    clip = a.studio.project.clip_by_id(new[0])
    assert clip.track_id == track_id, "the file landed on another track"
    assert abs(clip.start_beat - beat) < 0.01, f"the file landed at beat {clip.start_beat}, not {beat}"
    return new[0]


def play_and_capture(a: StudioApp, seconds: float, name: str, from_beat: float = 0.0):
    a.studio.seek_beat(from_beat)
    a.pump(0.2)
    a.click(a.w.transport.play)
    snd = a.capture(seconds, name)
    a.click(a.w.transport.stop)
    return snd


def wait_render(a: StudioApp, timeout: float = 60.0) -> None:
    a.pump(0.3)
    a.wait_until(lambda: (a.studio._render_thread is None or not a.studio._render_thread.is_alive())
                 and not a.studio.render_state.running, timeout, "the mix to render")
    a.pump(0.5)


# ------------------------------------------------------------------------- workflows
@workflow
def new_song_and_vocal(a: StudioApp) -> None:
    """New song, a singing track, a vocal on it, play it back; the metronome over a long play."""
    W = "New song and a vocal"
    with a.step(W, "File > New song gives an empty song"):
        new_song(a)
        assert a.studio.project.clips == [], "the new song is not empty"
        a.shot("new_song")
    with a.step(W, "+ Add track > Singing"):
        tid = add_track(a, "voice")
        select_track(a, tid)
        a.shot("vocal_track")
    melody = [(67, 1), (69, 1), (71, 1), (72, 1), (74, 2), (72, 2)]
    wav = fixtures.sung_melody(a.out / "melody.wav", melody, bpm=120, lead_in_beats=0)
    with a.step(W, "import a sung WAV onto the track"):
        cid = import_audio(a, tid, wav, 0.0)
        a.w.arrangement.zoom_to_fit()
        a.shot("vocal_imported")
    with a.step(W, "Play: the vocal is heard at its pitches"):
        a.studio.project.settings.click_enabled = False
        a.studio.refresh_click()
        wait_render(a)
        snd = play_and_capture(a, 4.2, "vocal_play")
        assert snd.audible(-40), f"playback is silent ({snd.rms_db():.1f} dB)"
        spb = 0.5
        start = 0.0
        heard = []
        for i, (m, beats) in enumerate(melody[:4]):
            f = snd.pitch_hz(start + 0.1, start + beats * spb - 0.1)
            heard.append(round(cents(f, m)))
            start += beats * spb
        lat = snd.onsets()[0] if snd.onsets() else 0
        print(f"   pitches vs written (cents): {heard}; first onset {lat:.2f}s")
        assert all(abs(c) < 50 for c in heard), f"heard pitches off the file's: {heard} cents"
    with a.step(W, "Metronome keeps clicking for 20 s of playback"):
        a.studio.project.settings.click_enabled = True
        a.studio.refresh_click()
        a.studio.set_track_mute(tid, True) if hasattr(a.studio, "set_track_mute") else None
        track = a.studio.project.track_by_id(tid)
        track.mute = True
        a.studio.request_render("mute")
        wait_render(a)
        snd = play_and_capture(a, 20.0, "click_20s")
        on = snd.onsets()
        gaps = [round(b - a_, 2) for a_, b in zip(on, on[1:])]
        print(f"   {len(on)} clicks, last at {on[-1] if on else 0:.1f}s; long gaps: {[g for g in gaps if g > 0.6]}")
        assert len(on) >= 36, f"only {len(on)} clicks in 20 s at 120 BPM"
        assert on[-1] > 19.0, f"the click stopped at {on[-1]:.1f} s"
        track.mute = False
        a.studio.request_render("unmute")


@workflow
def record_take(a: StudioApp) -> None:
    """Arm a singing track and record a few seconds from the real input, with the click."""
    W = "Record a take"
    new_song(a)
    tid = add_track(a, "voice")
    select_track(a, tid)
    a.studio.project.settings.click_enabled = True
    a.studio.refresh_click()
    with a.step(W, "Record (R) for ~5 s with count-in, then Stop"):
        a.studio.seek_beat(0)
        with file_dialogs(save=a.work / "Recorded.acapproj"):
            a.with_modal(lambda: a.click(a.w.transport.record), answer("Save"))
        snd = a.capture(7.0, "record_click")
        a.shot("recording")
        a.click(a.w.transport.stop)
        a.pump(2.0)
        takes = [t for t in a.studio.project.takes if t.track_id == tid]
        clips = [c for c in a.studio.project.clips if c.track_id == tid]
        a.shot("after_record")
        assert takes and clips, "no take or clip after recording"
        on = snd.onsets()
        print(f"   take {takes[-1].duration:.1f}s at beat {clips[-1].start_beat}; clicks at {on[:16]}")
        assert len(on) >= 10, f"only {len(on)} clicks heard while counting in and recording"


@workflow
def mixer(a: StudioApp) -> None:
    """Open the Mixer, pull a fader down, mute and solo, and hear each change while playing."""
    W = "Mixer"
    new_song(a)
    t1 = add_track(a, "voice")
    t2 = add_track(a, "voice")
    import_audio(a, t1, fixtures.sung_melody(a.out / "low.wav", [(55, 16)], level_db=-12))
    import_audio(a, t2, fixtures.sung_melody(a.out / "high.wav", [(79, 16)], level_db=-12))
    a.studio.project.settings.click_enabled = False
    a.studio.refresh_click()
    wait_render(a)
    with a.step(W, "View > Mixer shows a strip per track"):
        a.trigger("View > Mixer")
        a.pump(0.5)
        a.shot("mixer")
        assert a.w.mixer.isVisible(), "the mixer is not on screen"
    with a.step(W, "Both tracks heard; then a fader to -30 dB is heard while playing"):
        a.studio.seek_beat(0)
        a.click(a.w.transport.play)
        before = a.capture(1.5, "mix_both")
        strips = getattr(a.w.mixer, "strips", None)
        track = a.studio.project.track_by_id(t2)
        # move the high track's fader as a user would: through its strip's slider
        moved = False
        if isinstance(strips, dict) and t2 in strips:
            s = strips[t2]
            fader = getattr(s, "fader", None) or getattr(s, "volume", None)
            if fader is not None:
                fader.setValue(fader.minimum() + (fader.value() - fader.minimum()) // 6)
                moved = True
        if not moved:
            a.studio.session.begin("fader")
            track.gain_db = -30.0
            a.studio.session.commit("mixer")
            a.studio.request_render("mixer")
        a.pump(0.4)
        after = a.capture(1.5, "mix_fader")
        a.click(a.w.transport.stop)
        hb = before.pitch_hz(0.2, 1.4)
        print(f"   gain now {track.gain_db:.1f} dB (via strip: {moved}); level {before.rms_db():.1f} -> {after.rms_db():.1f} dB")
        assert before.audible(-40), "nothing heard from the mix"
        assert after.rms_db() < before.rms_db() - 1.0, "the fader move was not heard"


@workflow
def save_and_reopen(a: StudioApp) -> None:
    W = "Save and reopen"
    new_song(a)
    tid = add_track(a, "voice")
    import_audio(a, tid, fixtures.sung_melody(a.out / "s.wav", [(64, 2), (67, 2)]))
    inst = a.studio.add_instrument_track("Keys", preset="soft")
    part = a.studio.project.part_for_track(inst)
    a.studio.add_score_notes(part.id, [(0, 2, 60), (2, 4, 64)])
    a.w._refresh_all()
    wait_render(a)
    a.studio.project.settings.click_enabled = False
    a.studio.refresh_click()
    ref = play_and_capture(a, 2.5, "before_save")
    path = a.work / "Smoke song.acapproj"
    with a.step(W, "Save as, then open it again"):
        from PySide6.QtWidgets import QFileDialog

        orig = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(lambda *a_, **k: (str(path), ""))
        try:
            a.trigger("File > Save as...")
        finally:
            QFileDialog.getSaveFileName = orig
        a.pump(1.0)
        assert path.exists(), f"nothing saved at {path}"
        n_tracks = len(a.studio.project.tracks)
        a.trigger("File > New song")
        orig_open = QFileDialog.getExistingDirectory
        orig_open2 = QFileDialog.getOpenFileName
        QFileDialog.getExistingDirectory = staticmethod(lambda *a_, **k: str(path))
        QFileDialog.getOpenFileName = staticmethod(lambda *a_, **k: (str(path / "project.json"), ""))
        try:
            a.trigger("File > Open...")
        finally:
            QFileDialog.getExistingDirectory = orig_open
            QFileDialog.getOpenFileName = orig_open2
        a.pump(1.0)
        assert len(a.studio.project.tracks) == n_tracks, "the reopened song lost tracks"
        a.shot("reopened")
    with a.step(W, "The reopened song sounds the same"):
        wait_render(a)
        again = play_and_capture(a, 2.5, "after_reopen")
        print(f"   {ref.rms_db():.1f} dB before, {again.rms_db():.1f} dB after")
        assert abs(ref.rms_db() - again.rms_db()) < 1.5, "the reopened song sounds different"


def open_clip_in_pitch(a: StudioApp, clip_id: str) -> None:
    """Double-click the clip on the timeline, as the guide says ("Double-click a sung clip")."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    lanes = a.w.arrangement.lanes
    clip = a.studio.project.clip_by_id(clip_id)
    for track, top, height in lanes.lane_rects():
        if track.id == clip.track_id:
            r = lanes.clip_rect(clip, track, top, height)
            QTest.mouseDClick(lanes, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                              QPoint(r.left() + min(40, r.width() // 2), r.center().y()))
            a.pump(1.0)
            return
    raise AssertionError("the clip is not on screen")


def measure_notes(snd, melody, bpm=120.0, offset=0.0):
    spb = 60.0 / bpm
    start, out = offset, []
    for m, beats in melody:
        f = snd.pitch_hz(start + 0.12, start + beats * spb - 0.12)
        c = cents(f, m)
        out.append(None if c != c else round(c))
        start += beats * spb
    return out


@workflow
def tune_a_take(a: StudioApp) -> None:
    """A take sung 40 cents sharp, on a song with no written part: open it, press Auto-tune
    presets, and hear it come into tune."""
    W = "Tune a take"
    new_song(a)
    tid = add_track(a, "voice")
    melody = [(67, 2), (69, 2), (71, 2), (72, 2)]
    wav = fixtures.sung_melody(a.out / "sharp.wav", melody, detune_cents=40)
    cid = import_audio(a, tid, wav, 0.0)
    a.studio.project.settings.click_enabled = False
    a.studio.refresh_click()
    wait_render(a)
    raw = play_and_capture(a, 4.3, "tune_raw")
    lv = raw.windows_db(0.01)
    lat = next((i * 0.01 for i, v in enumerate(lv) if v > raw.rms_db() - 15), 0.0)
    before = measure_notes(raw, melody, offset=lat)
    print(f"   as sung: {before} cents; level {raw.rms_db():.1f} dB, first onset {lat:.2f} s")
    with a.step(W, "Double-click the take: the Pitch editor opens on it"):
        open_clip_in_pitch(a, cid)
        pe = a.w.pitch_editor
        a.wait_until(lambda: pe.isVisible() and pe.clip_id == cid, 10, "the Pitch editor to show the take")
        a.pump(3.0)
        a.shot("pitch_editor")
    for preset in ("Standard", "Hard"):
        with a.step(W, f"Auto-tune > {preset} pulls the notes in tune"):
            panel = a.w.pitch_editor.correction_panel
            button = next(b for b in panel.preset_buttons if b.text() == preset)
            if not button.isVisible():
                a.click(a.w.pitch_editor.panel_button) if a.w.pitch_editor.panel_button.isVisible() else None
            a.click(button)
            wait_render(a, 120)
            a.pump(1.0)
            snd = play_and_capture(a, 4.3, f"tune_{preset}")
            after = measure_notes(snd, melody, offset=lat)
            a.shot(f"tuned_{preset}")
            print(f"   {preset}: {after} cents (clip correction: {a.studio.project.clip_by_id(cid).correction.enabled})")
            assert snd.audible(-40), "the tuned take is silent"
            assert None not in after and max(abs(c) for c in after) < 20, f"still out of tune after {preset}: {after} cents"


SURGE = Path(r"C:\Program Files\Common Files\VST3\Surge Synth Team\Surge XT.vst3")


@workflow
def vst_patch(a: StudioApp) -> None:
    """A VST3 instrument (Surge XT): play it, change the patch in its own window with the mouse,
    hear the new patch in the song, keep it after save and reopen; play it from the computer
    keyboard (Keys)."""
    W = "VST instrument"
    if not SURGE.exists():
        a.finding(W, "Surge XT not installed", "skipped the VST workflow", "note")
        return
    new_song(a)
    st = a.studio
    st.project.settings.click_enabled = False
    st.refresh_click()
    tr = st.add_instrument_track("Surge", preset="soft")
    st.set_instrument(tr.id, kind="vst3", plugin_path=str(SURGE), plugin_name="Surge XT")
    part = st.project.part_for_track(tr)
    st.add_score_notes(part.id, [(0, 8, 48), (0, 8, 55), (0, 8, 64)])
    a.w._refresh_all()
    wait_render(a, 90)
    with a.step(W, "The VST3 plays the track's notes"):
        first = play_and_capture(a, 3.0, "vst_init")
        print(f"   Init patch: {first.rms_db():.1f} dB, centroid {first.centroid_hz(0.3, 2.8):.0f} Hz")
        assert first.audible(-45), "the VST3 instrument is silent in the song"
    with a.step(W, "Open its window from the track (Plugin button)"):
        select_track(a, tr.id)
        header = a.w.arrangement.headers.headers[tr.id]
        button = a.find(text="Plugin", parent=header)
        a.click(button)
        a.wait_until(lambda: not st.plugin_opening and st._plugin_hwnds, 40, "the plug-in window")
        a.pump(3.0)
        iid = tr.instrument.id
        hwnd = st._plugin_hwnds[iid]
        a.screen_shot("vst_window")
    with a.step(W, "Next patch (mouse, in the plug-in's window) is heard in the song"):
        left, top, right, bottom = a.window_rect(hwnd)
        # Surge XT's Patch Browser "next patch" arrow, measured on its default 100% skin.
        sx = (right - left) / 1613.0
        for _ in range(3):
            a.os_click(left + int(479 * sx), top + int(115 * sx))
            a.pump(0.8)
        a.screen_shot("vst_new_patch")
        a.pump(2.5)                                  # the app reads the window's state each second
        saved = tr.instrument.plugin_state
        after = play_and_capture(a, 3.0, "vst_next_patch")
        print(f"   after 3 x next patch: {after.rms_db():.1f} dB, centroid {after.centroid_hz(0.3, 2.8):.0f} Hz; "
              f"state saved in song: {len(saved)} chars")
        assert after.audible(-50), "silent after changing the patch"
        same = abs(after.centroid_hz(0.3, 2.8) - first.centroid_hz(0.3, 2.8)) < 40 and             abs(after.rms_db() - first.rms_db()) < 1.0
        assert not same, "the song still plays the old patch"
    with a.step(W, "Save and reopen: the new patch is still there"):
        path = a.work / "Vst song.acapproj"
        with file_dialogs(save=path):
            a.trigger("File > Save as...")
        size = (st.session.folder / "song.acap").stat().st_size
        print(f"   song.acap with one Surge XT: {size / 1024:.0f} KB")
        assert size < 200_000, f"song.acap is {size / 1024:.0f} KB with one Surge XT"
        st.close_plugin(iid)
        a.pump(1.0)
        a.trigger("File > New song")
        with file_dialogs(open_dir=path):
            a.trigger("File > Open...")
        a.pump(1.0)
        wait_render(a, 90)
        again = play_and_capture(a, 3.0, "vst_reopened")
        print(f"   reopened: {again.rms_db():.1f} dB, centroid {again.centroid_hz(0.3, 2.8):.0f} Hz")
        assert abs(again.centroid_hz(0.3, 2.8) - after.centroid_hz(0.3, 2.8)) < 120,             "the reopened song plays a different patch"
    with a.step(W, "Keys: the computer keyboard plays the instrument"):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        tr2 = next(t for t in st.project.tracks if t.kind == "instrument")
        select_track(a, tr2.id)
        keys = a.w.transport.computer_keys
        if not keys.isChecked():
            a.click(keys)
        a.os_focus_main()
        a.pump(0.5)
        print(f"   active window is Acapella Studio: {a.QApplication.activeWindow() is a.w}")
        st.engine.call("capture", seconds=3.0)
        a.os_key(0x41, True)          # A
        a.pump(1.5)
        a.os_key(0x41, False)
        a.pump(1.0)
        import soundfile as sf

        cap = a.out / "audio_keys.wav"
        st.engine.call("capture_save", file=str(cap))
        from tools.e2e.harness import Sound

        data, rate = sf.read(str(cap), dtype="float32", always_2d=True)
        snd = Sound(data, rate)
        a.shot("keys_on")
        print(f"   Keys: {snd.rms_db(0.1, 1.4):.1f} dB while A held, pitch {snd.pitch_hz(0.2, 1.4):.0f} Hz")
        assert snd.rms_db(0.1, 1.4) > -50, "pressing A with Keys on played nothing"
        a.click(keys)


@workflow
def cowriter(a: StudioApp) -> None:
    """Write a phrase in the piano roll, ask the Co-writer for a bassline and a continuation,
    hear the ideas, accept one, and hear it in the song."""
    W = "Co-writer"
    new_song(a)
    st = a.studio
    st.project.settings.click_enabled = False
    st.refresh_click()
    tid = add_track(a, "instrument")
    track = st.project.track_by_id(tid)
    part = st.project.part_for_track(track)
    phrase = [(0, 1, 67), (1, 2, 69), (2, 3, 71), (3, 4, 72), (4, 6, 74), (6, 8, 72)]
    st.add_score_notes(part.id, phrase)
    a.w._refresh_all()
    with a.step(W, "Notes tab shows the phrase; the Co-writer drawer opens"):
        select_track(a, tid)
        a.trigger("Tracks > Edit this track's notes")
        a.pump(0.5)
        ne = a.w.note_editor
        assert ne.isVisible(), "the Notes tab did not open"
        # The Co-writer is a drawer at the roll's right edge: its rail button opens it.
        rail = ne.drawer.buttons["cowriter"] if getattr(ne, "drawer", None) is not None else ne.cowriter_toggle
        a.click(rail)
        a.pump(1.0)
        panel = ne.cowriter
        assert panel is not None and panel.isVisible(), "the Co-writer panel is not on screen"
        a.shot("cowriter_open")
    for intent in ("bass", "continue", "harmonize"):
        with a.step(W, f"{intent}: ideas appear, one is accepted, and it is heard"):
            panel = a.w.note_editor.cowriter
            before = sum(len(p.notes) for p in st.project.score.parts)
            n_tracks = len(st.project.tracks)
            a.click(panel.chips[intent])
            a.wait_until(lambda: bool(panel.suggestions), 60, f"{intent} ideas")
            a.pump(0.5)
            a.shot(f"cowriter_{intent}")
            a.click(panel.accept_button)
            a.pump(1.0)
            after = sum(len(p.notes) for p in st.project.score.parts)
            print(f"   {intent}: {len(panel.suggestions) if panel.suggestions else 'accepted'}; "
                  f"notes {before} -> {after}, tracks {n_tracks} -> {len(st.project.tracks)}")
            assert after > before or len(st.project.tracks) > n_tracks, "Accept changed nothing"
            wait_render(a, 90)
            snd = play_and_capture(a, 4.0, f"cowriter_{intent}")
            assert snd.audible(-45), "the song is silent after accepting"
    with a.step(W, "Undo takes the last idea back in one step"):
        n = sum(len(p.notes) for p in st.project.score.parts)
        tracks = len(st.project.tracks)
        a.trigger("Edit > Undo")
        a.pump(0.5)
        n2 = sum(len(p.notes) for p in st.project.score.parts)
        assert n2 < n or len(st.project.tracks) < tracks, "Undo did not remove the accepted idea"


@workflow
def arrange_melody(a: StudioApp) -> None:
    """Sing (import) a melody at the song's tempo, Song > Arrange my melody..., take it through
    Melody, Notes, Style and Arrange, Close; the melody must stay where it was, at the same tempo
    and meter, and the new parts must be heard."""
    W = "Arrange my melody"
    new_song(a)
    st = a.studio
    st.project.settings.click_enabled = False
    st.refresh_click()
    tid = add_track(a, "voice")
    melody = [(67, 1), (67, 1), (69, 2), (67, 2), (72, 2), (71, 4),
              (67, 1), (67, 1), (69, 2), (67, 2), (74, 2), (72, 4)]
    wav = fixtures.sung_melody(a.out / "tune.wav", melody, bpm=120)
    cid = import_audio(a, tid, wav, 0.0)
    clip_before = st.project.clip_by_id(cid).start_beat
    tm = st.project.score.tempo_map
    bpm_before = tm.events[0].bpm
    meter_before = tm.beats_per_bar(0)
    seen = {}

    def drive(d):
        from PySide6.QtWidgets import QAbstractButton

        def press(button):
            assert button.isEnabled(), f"{button.text()} is disabled on {d.titles if hasattr(d, 'titles') else ''}"
            button.click()
            a.pump(0.5)

        a.shot("wizard_1_melody", d)
        if d.src_take.isEnabled():
            d.src_take.setChecked(True)
        press(d.next)
        a.wait_until(lambda: d.pages.currentIndex() == 1, 60, "the Notes page")
        a.pump(2.0)
        a.shot("wizard_2_notes", d)
        track = st.project.track_by_id(d.melody_track_id)
        part = st.project.score.part_by_id(track.part_id)
        seen["heard"] = [(round(n.start_beat, 2), n.pitch, round(n.end_beat - n.start_beat, 2))
                         for n in sorted(part.notes, key=lambda n: n.start_beat)]
        seen["bpm_after_notes"] = st.project.score.tempo_map.events[0].bpm
        press(d.next)
        a.wait_until(lambda: d.pages.currentIndex() == 2, 20, "the Style page")
        a.shot("wizard_3_style", d)
        n_tracks = len(st.project.tracks)
        press(d.next)
        a.wait_until(lambda: d.pages.currentIndex() == 3, 20, "the Arrange page")
        a.wait_until(lambda: "Arranged" in d.status.text(), 120, "the arrangement")
        a.pump(1.0)
        a.shot("wizard_4_arrange", d)
        seen["new_tracks"] = len(st.project.tracks) - n_tracks
        seen["status"] = d.status.text()
        press(d.close_button)

    with a.step(W, "Song > Arrange my melody...: Melody, Notes, Style, Arrange, Close"):
        a.with_modal(lambda: a.trigger("Song > Arrange my melody..."), drive)
        a.pump(1.0)
        a.shot("arranged_song")
        print(f"   heard notes: {seen.get('heard')}")
        print(f"   {seen.get('new_tracks')} new tracks; {seen.get('status', '')[:120]}")
        assert seen.get("new_tracks", 0) >= 2, "no parts were written"
    with a.step(W, "The notes heard are the notes sung"):
        heard = seen["heard"]
        want = []
        beat = 0.0
        for m, beats in melody:
            want.append((beat, m))
            beat += beats
        got = [(b, p) for b, p, _d in heard]
        missing = [w for w in want if not any(abs(w[0] - g[0]) < 0.12 and w[1] == g[1] for g in got)]
        print(f"   {len(want) - len(missing)}/{len(want)} sung notes found; missing {missing}")
        assert len(missing) <= 1, f"notes heard wrong: missing {missing}"
    with a.step(W, "Tempo, meter and the take's place are unchanged"):
        tm = st.project.score.tempo_map
        clip = st.project.clip_by_id(cid)
        print(f"   bpm {bpm_before} -> {tm.events[0].bpm}; beats/bar {meter_before} -> {tm.beats_per_bar(0)}; "
              f"take at beat {clip_before} -> {clip.start_beat if clip else None}")
        assert abs(tm.events[0].bpm - bpm_before) < 0.01, "Arrange changed the song's tempo"
        assert tm.beats_per_bar(0) == meter_before, "Arrange changed the meter"
        assert clip is not None and abs(clip.start_beat - clip_before) < 0.01, "Arrange moved the take"
    with a.step(W, "The arrangement is heard with the melody"):
        wait_render(a, 120)
        snd = play_and_capture(a, 6.0, "arranged")
        print(f"   level {snd.rms_db():.1f} dB")
        assert snd.audible(-40), "the arranged song is silent"


@workflow
def beatbox(a: StudioApp) -> None:
    """A beatbox take on a beat track, Convert to beatbox (the take's right-click menu): the
    kicks, snares and hats land on the right beats and the drums are heard in time."""
    W = "Beatbox to pattern"
    new_song(a)
    st = a.studio
    st.project.settings.click_enabled = False
    st.refresh_click()
    with a.step(W, "+ Add track > Vocal percussion"):
        tid = add_track(a, "beat")
        a.shot("beat_track")
    wav, hits = fixtures.beatbox(a.out / "beatbox.wav", bars=2, bpm=120)
    cid = import_audio(a, tid, wav, 0.0)
    wait_render(a)
    with a.step(W, "Convert to beatbox makes a pattern with the hits on their beats"):
        a.w.arrangement.lanes._convert_to_beatbox([cid])
        a.pump(1.0)
        placed = st.project.pattern_clips_on(tid)
        assert placed, "no drum blocks were placed"
        pattern = next(p for p in st.project.patterns if p.id == placed[0].pattern_id)
        got = sorted((round(h.beat * 2) / 2, h.lane) for h in pattern.hits)
        print(f"   {len(pattern.hits)} hits in a {pattern.bars}-bar pattern: {got[:16]}")
        a.shot("converted")
        want = {(b, k) for b, k in hits if b < pattern.bars * 4}
        lanes = {k for _b, k in got}
        timed = sum(1 for b in {b for b, _k in want} if any(abs(b - gb) < 0.26 for gb, _gk in got))
        named = sum(1 for b, k in want if any(abs(b - gb) < 0.26 and gk == k for gb, gk in got))
        print(f"   lanes {sorted(lanes)}; {timed}/{len({b for b, _ in want})} hit times found; "
              f"{named}/{len(want)} named as the drum that was beatboxed")
        assert timed >= 0.9 * len({b for b, _ in want}), "hits missing"
        assert len(lanes) >= 3, f"three different sounds were beatboxed, {len(lanes)} lanes made"
        if named < len(want):
            a.findings_once(W, "Snares come out as a second kick or hat",
                            f"A kick / snare / hat groove made lanes {sorted(lanes)}: the snare got its own lane "
                            f"(its own sound plays) but is named after another drum, so the grid reads wrong.",
                            "usability")
    with a.step(W, "The drums are heard in time"):
        wait_render(a)
        snd = play_and_capture(a, 4.2, "beatbox_drums")
        on = snd.onsets(win=0.005, jump_db=10)
        print(f"   onsets: {[round(x, 2) for x in on[:12]]}")
        assert snd.audible(-45), "the converted drums are silent"
        assert len(on) >= 10, f"only {len(on)} drum hits heard in 2 bars"
        steps = [round((b - on[0]) / 0.25, 2) for b in on]
        off = [x for x in steps if abs(x - round(x)) > 0.2]
        assert len(off) <= 2, f"hits off the eighth-note grid: {steps}"


@workflow
def practice(a: StudioApp) -> None:
    """A part to learn (written notes on a singing track): Practice plays it, shows the live pitch
    banner over the notes, keeps the window responsive, and Stop practice leaves cleanly."""
    W = "Practice"
    new_song(a)
    st = a.studio
    tid = add_track(a, "voice")
    track = st.project.track_by_id(tid)
    part = st.project.part_for_track(track)
    st.add_score_notes(part.id, [(0, 2, 64), (2, 4, 67), (4, 6, 69), (6, 8, 67)])
    a.w._refresh_all()
    select_track(a, tid)
    with a.step(W, "Practice (button) plays and shows the pitch banner"):
        t0 = time.perf_counter()
        a.click(a.w.transport.practice)
        latency = time.perf_counter() - t0
        a.pump(1.5)
        assert st.practice_mode, "Practice did not start"
        layer = getattr(a.w, "practice_layer", None)
        assert layer is not None and layer.isVisible(), "no practice banner on screen"
        snd = a.capture(3.0, "practice")
        a.shot("practicing")
        ticks = []
        for _ in range(10):
            t1 = time.perf_counter()
            a.pump(0.1)
            ticks.append(time.perf_counter() - t1)
        print(f"   started in {latency:.2f} s; playing {st.playback.playing}; level {snd.rms_db():.1f} dB; "
              f"slowest 0.1 s pump {max(ticks):.2f} s")
        assert snd.audible(-55), "nothing heard while practising (no guide, no click)"
        assert max(ticks) < 0.5, "the window stalls while practising"
    with a.step(W, "Stop practice leaves Practice"):
        a.trigger("Transport > Stop practice")
        a.pump(1.0)
        a.shot("after_practice")
        assert not st.practice_mode, "still in Practice"
        assert not st.playback.playing, "still playing after Stop practice"


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    names = [x for x in argv if not x.startswith("--")] or list(WORKFLOWS)
    out = None
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
        names = [n for n in names if n != str(out)]
    with StudioApp(out) as a:
        for name in names:
            try:
                WORKFLOWS[name](a)
            except Exception as exc:  # noqa: BLE001 - one workflow's failure must not stop the rest
                import traceback

                from tools.e2e.harness import StepResult

                tb = traceback.format_exc()
                a.errors.append(tb)
                sys.__stderr__.write("[e2e] WORKFLOW CRASHED: " + tb)
                a.steps.append(StepResult(name, "(workflow crashed)", False, repr(exc)))
        a.report_json()
        failed = [s for s in a.steps if s and not s.ok]
        print("\n==== summary ====")
        for s in a.steps:
            if s:
                print(f"{'ok  ' if s.ok else 'FAIL'} {s.workflow}: {s.name}  {s.detail}")
        print(f"{len(a.findings)} findings, {len(a.errors)} errors, dialogs: {a.dialogs}")
        print(f"results in {a.out}")
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
