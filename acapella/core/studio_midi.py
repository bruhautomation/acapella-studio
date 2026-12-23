"""MIDI controllers and plug-in instruments: learning knobs, plug-in windows and their state.

Part of :class:`~acapella.core.studio.Studio`: these methods are mixed into it and
are always called on a Studio, so ``self`` here is the whole controller.
"""
from __future__ import annotations

import sys
import threading
import time

from ..audio.engine import EngineError, TransportState
from .model import AUTOMATION_PARAMS
from .studio_common import _allow_foreground


class MidiPluginMixin:
    # ------------------------------------------------------------------
    # MIDI learn: a knob or fader on a controller moves a mixer control
    # ------------------------------------------------------------------
    def midi_learn(self, target: str | None) -> None:
        """The next controller moved is mapped to ``target`` ("track:<id>:gain",
        "track:<id>:pan", "bus:<id>:gain", "bus:<id>:pan", "master:gain"); None cancels."""
        self._midi_learning = target
        self._hook_midi()

    def forget_midi(self, target: str) -> int:
        gone = [k for k, v in self.prefs.midi_map.items() if v == target]
        for k in gone:
            self.prefs.midi_map.pop(k, None)
        if gone:
            self.prefs.save()
        return len(gone)

    def _hook_midi(self) -> None:
        engine = self.engine
        listeners = getattr(engine, "midi_listeners", None)
        if listeners is not None and self._on_midi_expression not in listeners:
            listeners.append(self._on_midi_expression)      # MPE: every dimension, per device
        if listeners is not None and self._on_midi not in listeners:
            listeners.append(self._on_midi)
            if hasattr(engine, "midi_devices"):
                # Makes the server listen to every keyboard; the names go in the headers.
                self.midi_device_names = list(engine.midi_devices())

    # -- MIDI devices: how each is read, and MPE expression -------------------
    #: device name -> MpeDecoder hearing everything it plays (the mapping screen's
    #: meters and touch display, and the expression attached to recorded notes).
    _mpe_decoders: dict = {}

    def midi_mapping(self, device: str):
        """How ``device`` is read: saved, else the preset for it (an MPE controller such
        as the ROLI Lightpad gets the Lightpad preset the first time it is seen)."""
        from ..midi import mpe

        saved = (self.prefs.midi_mappings or {}).get(device)
        if saved:
            return mpe.DeviceMapping.from_dict(saved)
        return mpe.preset_for(device)

    def set_midi_mapping(self, mapping) -> None:
        self.prefs.midi_mappings = {**(self.prefs.midi_mappings or {}), mapping.device: mapping.to_dict()}
        try:
            self.prefs.save()
        except Exception:  # noqa: BLE001
            pass
        decoder = self._mpe_decoders.get(mapping.device)
        if decoder is not None:
            from ..midi import mpe

            decoder.mapping = mapping
            decoder.curve = mpe.velocity_curve(mapping.velocity_curve, mapping.curve_points)
        self.emit("midi-mapping")

    def midi_decoder(self, device: str):
        decoder = self._mpe_decoders.get(device)
        if decoder is None:
            from ..midi import mpe

            decoder = mpe.MpeDecoder(self.midi_mapping(device))
            self._mpe_decoders = {**self._mpe_decoders, device: decoder}
        return decoder

    def _on_midi_expression(self, event: dict) -> None:
        """Reader thread: every raw message, to its device's decoder."""
        raw = event.get("raw")
        if not raw:
            return
        device = str(event.get("device") or "")
        if len(raw) >= 3 and (int(raw[0]) & 0xF0) == 0xB0:
            self._plugin_cc(device, int(raw[0]) & 0x0F, int(raw[1]), int(raw[2]))
        decoder = self.midi_decoder(device)
        decoder.feed(bytes(int(b) & 0xFF for b in raw), float(event.get("t", time.monotonic())))
        if len(decoder.finished) > 20000:            # a rolling history, not a leak
            del decoder.finished[:5000]
        if len(decoder.other) > 2000:
            del decoder.other[:1000]

    # -- knobs inside plug-ins, learned to MIDI controllers ----------------------
    #: The learn in progress: {"instance", "index", "name", "cc", "seq0"}, or None.
    _plugin_learn = None
    #: (instance, parameter index, value 0..1) waiting to be sent (GUI thread sends).
    #: Guards the lists that the engine's reader thread appends to and the GUI
    #: thread drains. Each side rebinds the list, and two rebinds that overlap
    #: lose one of the updates: a plug-in window's closing state, or the news
    #: that a window finished opening (which then never opens again).
    _handoff_lock = threading.Lock()
    _plugin_cc_queue: list = []
    _plugin_learn_poll = 0.0

    def plugin_parameters(self, instance_id: str) -> list[dict]:
        """A plug-in instance's parameters: [{"index", "name", "value", "text"}]."""
        info = self.plugin_instances().get(instance_id)
        if info is None:
            return []
        obj = info["obj"]
        if not hasattr(self.engine, "call") or not self.realtime:
            return self._plugin_parameters_offline(obj)
        try:
            reply = self.engine.call("plugin_params", instance=instance_id, plugin_path=obj.plugin_path,
                                     plugin_state=obj.plugin_state or "", timeout=30.0)
        except EngineError:
            return []
        return list(reply.get("params") or [])

    @staticmethod
    def _plugin_parameters_offline(obj) -> list[dict]:
        """The same list from a private copy of the plug-in (the classic engine has no
        server to ask): its parameter numbers are the ones automation lanes use."""
        from ..fx.plugins import load_vst3, on_plugin_thread

        def read():
            plugin, _err = load_vst3(obj.plugin_path)
            if plugin is None:
                return []
            if getattr(obj, "plugin_state", ""):
                try:
                    from ..fx.plugins import set_raw_state, state_bytes
                    set_raw_state(plugin, state_bytes(obj.plugin_state))
                except Exception:  # noqa: BLE001 - stale state: list the defaults
                    pass
            out = []
            for i, p in enumerate(plugin._parameters[:4000]):
                try:
                    out.append({"index": i, "name": str(p.name), "value": float(p.raw_value),
                                "text": str(getattr(p, "string_value", "") or "")})
                except Exception:  # noqa: BLE001
                    continue
            return out

        try:
            return on_plugin_thread(read)
        except Exception:  # noqa: BLE001
            return []

    def learn_plugin_param(self, instance_id: str, index: int | None = None, name: str = "") -> str:
        """MIDI learn a knob inside a plug-in. With ``index``, that parameter; without,
        the next knob moved in the plug-in's window. Then move a controller: they are
        linked (saved with that plug-in instance only). "" or why not."""
        info = self.plugin_instances().get(instance_id)
        if info is None:
            return "That plug-in is not in the song any more."
        if not self.realtime:
            return "Learning plug-in knobs needs the real-time engine (Audio settings > Engine)."
        seq0 = 0
        if index is None:
            why = self.open_plugin(instance_id)          # the knob is moved in its window
            if why:
                return why
            try:
                seq0 = int(self.engine.call("plugin_params", instance=instance_id, list=False).get("touch_seq", 0))
            except EngineError:
                seq0 = 0
        self._plugin_learn = {"instance": instance_id, "index": index, "name": name, "cc": None, "seq0": seq0}
        what = f"“{name}”" if name else "a knob in its window"
        self.note_message(f"MIDI learn for {info['title']}: move {what}, then the controller to link it")
        self.emit("midi-learn")
        return ""

    def cancel_plugin_learn(self) -> None:
        self._plugin_learn = None
        self.emit("midi-learn")

    def plugin_learn_state(self) -> dict | None:
        return dict(self._plugin_learn) if self._plugin_learn else None

    def _plugin_cc(self, device: str, channel: int, number: int, value: int) -> None:
        """Reader thread: a controller moved. Learning: it is the controller; otherwise,
        every knob learned to it moves."""
        if number in (6, 38, 98, 99, 100, 101):            # RPN / NRPN data, never a knob
            return
        if number == 74:
            decoder = self._mpe_decoders.get(device)
            if decoder is not None and decoder.mpe:
                return                                     # Slide, a note's own expression
        key = f"{channel + 1}:{number}"
        learn = self._plugin_learn
        if learn is not None:
            if learn.get("cc") is None:
                learn["cc"] = key
            return
        targets = self._plugin_cc_map.get(key)
        if targets:
            with self._handoff_lock:
                self._plugin_cc_queue = list(self._plugin_cc_queue) + [(i, x, value / 127.0) for i, x in targets]

    #: "channel:cc" -> [(instance, parameter index)], rebuilt when the song changes.
    _plugin_cc_map: dict = {}

    def _rebuild_plugin_cc_map(self) -> None:
        table: dict = {}
        for instance, info in self.plugin_instances().items():
            for key, target in (getattr(info["obj"], "midi_params", None) or {}).items():
                table.setdefault(key, []).append((instance, int(target.get("index", -1))))
        self._plugin_cc_map = table

    def plugin_param_mappings(self) -> list[dict]:
        """Every learned plug-in knob: [{"instance", "title", "cc", "index", "name"}]."""
        out = []
        for instance, info in self.plugin_instances().items():
            for key, target in sorted((getattr(info["obj"], "midi_params", None) or {}).items()):
                out.append({"instance": instance, "title": info["title"], "cc": key,
                            "index": int(target.get("index", -1)), "name": str(target.get("name", ""))})
        return out

    def forget_plugin_param(self, instance_id: str, cc: str | None = None) -> int:
        """Unlink one controller (or all of them) from a plug-in's knobs. Returns how many."""
        info = self.plugin_instances().get(instance_id)
        if info is None:
            return 0
        current = dict(getattr(info["obj"], "midi_params", None) or {})
        gone = [k for k in current if cc is None or k == cc]
        if not gone:
            return 0
        self.session.begin("forget MIDI knob")
        info["obj"].midi_params = {k: v for k, v in current.items() if k not in gone}
        self.session.commit("instrument" if info["kind"] == "instrument" else "fx")
        self._rebuild_plugin_cc_map()
        self.emit("midi-learned")
        return len(gone)

    def _bind_plugin_param(self, instance_id: str, cc: str, index: int, name: str) -> None:
        info = self.plugin_instances().get(instance_id)
        if info is None or index < 0:
            return
        self.session.begin("MIDI learn knob")
        info["obj"].midi_params = {**(getattr(info["obj"], "midi_params", None) or {}),
                                   cc: {"index": int(index), "name": name}}
        self.session.commit("instrument" if info["kind"] == "instrument" else "fx")
        self._rebuild_plugin_cc_map()
        self.note_message(f"controller {cc} now moves {name or f'parameter {index}'} on {info['title']}")
        self.emit("midi-learned")

    def _service_plugin_knobs(self, now: float) -> None:
        learn = self._plugin_learn
        if learn is not None:
            if learn.get("index") is None and now >= self._plugin_learn_poll:
                self._plugin_learn_poll = now + 0.15
                try:
                    reply = self.engine.call("plugin_params", instance=learn["instance"], list=False)
                except EngineError:
                    reply = {}
                if int(reply.get("touch_seq", 0)) != learn["seq0"] and int(reply.get("touched", -1)) >= 0:
                    learn["index"] = int(reply["touched"])
                    names = [p for p in self.plugin_parameters(learn["instance"]) if p.get("index") == learn["index"]]
                    learn["name"] = str(names[0]["name"]) if names else ""
                    learn["cc"] = None                       # the controller comes after the knob
            if learn.get("index") is not None and learn.get("cc"):
                self._plugin_learn = None
                self._bind_plugin_param(learn["instance"], learn["cc"], learn["index"], learn.get("name", ""))
        if self._plugin_cc_queue:
            latest: dict = {}
            with self._handoff_lock:
                queue, self._plugin_cc_queue = self._plugin_cc_queue, []
            for instance, index, value in queue:
                latest[(instance, index)] = value
            for (instance, index), value in latest.items():
                try:
                    self.engine.call("plugin_param", instance=instance, index=index, value=float(value))
                except EngineError:
                    pass
                if self.write_automation_now():
                    info = self.plugin_instances().get(instance)
                    if info is not None and info.get("track") is not None:
                        self.write_automation_point(info["track"].id, f"plugin:{instance}:{index}", float(value))

    def set_track_mpe(self, track_id: str, on: bool) -> bool:
        """A track's MPE default (its instrument follows it unless set on its own)."""
        track = self.project.track_by_id(track_id)
        if track is None:
            return False
        self.session.begin("track MPE")
        track.mpe = bool(on)
        self.session.commit("tracks")
        self.emit("tracks")
        self.request_render("mpe")
        return True

    def set_plugin_mpe(self, instance_id: str, value: bool | None) -> bool:
        """One plug-in instance's MPE: True / False, or None to follow its track."""
        info = self.plugin_instances().get(instance_id)
        if info is None or info["kind"] != "instrument":
            return False
        self.session.begin("plugin MPE")
        info["obj"].mpe = value
        self.session.commit("instrument")
        self.emit("project")
        self.request_render("mpe")
        return True

    def midi_touches(self, device: str) -> list[dict]:
        """The fingers down right now on ``device``, each with all five dimensions (the
        live touch display)."""
        from ..midi import mpe

        decoder = self._mpe_decoders.get(device)
        if decoder is None:
            return []
        out = []
        for note in list(decoder.active.values()):
            out.append({"pitch": note.pitch, "channel": note.channel + 1, "strike": note.velocity,
                        "glide": mpe.value_at(note.bend, 1e9), "slide": mpe.value_at(note.slide, 1e9),
                        "press": mpe.value_at(note.press, 1e9)})
        return out

    def _song_time_to_clock(self, song_time: float) -> float | None:
        marks = getattr(self.engine, "clock_marks", None) or []
        best = None
        for clock, position, playing in reversed(marks):
            if playing and position <= song_time + 0.05:
                best = clock + (song_time - position)
                break
        return best

    def _attach_expression(self, note, pitch: int, t0: float, t1: float) -> None:
        """A note just recorded: find the same note in what the devices played and give
        it its own expression (glide, slide, press) and release velocity."""
        from ..midi import mpe

        at = self._song_time_to_clock(float(t0))
        if at is None:
            return
        best, gap = None, 0.25
        for decoder in list(self._mpe_decoders.values()):
            for played in reversed(decoder.finished[-4000:]):
                if played.pitch != int(pitch):
                    continue
                d = abs(played.start - at)
                if d < gap:
                    best, gap = played, d
        if best is None:
            return
        tm = self.project.score.tempo_map
        note.release_velocity = int(best.release_velocity)
        start_beat = note.start_beat
        expression = mpe.to_beat_curves(best, lambda s: tm.time_to_beat(float(t0) + (s - best.start)))
        # to_beat_curves measures from the played start; rebase onto the written start.
        played_start = tm.time_to_beat(float(t0))
        for name, curve in expression.items():
            for point in curve:
                point[0] = round(point[0] + played_start - start_beat, 6)
        note.expression = expression

    #: The track selected in the window: the keyboard plays it when it is an
    #: instrument track and nothing is armed (see RealtimeBridge.midi_track).
    selected_track_id = ""
    #: When the last MIDI message arrived (time.monotonic), for the activity light.
    midi_activity_at = 0.0
    #: The keyboards the server bound to the playing track, last time it was asked.
    midi_bound: list = []
    #: The MIDI keyboards connected, last time the engine was asked.
    midi_device_names: list = []

    #: Plug-in windows open in the server (instance ids), and states waiting to be saved.
    _plugin_windows: set = set()
    _plugin_states: list = []
    _plugin_poll_at: float = 0.0
    #: Acapella Studio's main window (a native handle): plug-in windows stay above it.
    plugin_window_owner: int = 0
    #: Open plug-in windows without waiting for the server on the calling (GUI)
    #: thread. The app sets it; scripts and tests keep the plain synchronous call.
    async_plugin_windows: bool = False
    #: Plug-in windows being opened right now: instance id -> plug-in name.
    plugin_opening: dict = {}
    _plugin_open_results: list = []

    # -- plug-in instances ------------------------------------------------------
    def plugin_instances(self) -> dict:
        """Every VST3 instance in the song, by its own id:
        {id: {"kind": "instrument"|"effect", "obj": InstrumentSlot|FxSlot, "track": Track|None,
              "owner": name of the track / bus / master, "slot": 1-based effect position,
              "title": the window's title}}. Two copies of a plug-in are two entries."""
        from pathlib import Path as _P

        out = {}

        def plug_name(obj):
            return getattr(obj, "plugin_name", "") or getattr(obj, "name", "") or _P(obj.plugin_path).stem

        def effects(owner_name, chain, track=None):
            for index, slot in enumerate(chain.slots, 1):
                if slot.kind == "vst3" and slot.plugin_path:
                    out[slot.id] = {"kind": "effect", "obj": slot, "track": track, "owner": owner_name,
                                    "slot": index,
                                    "title": f"{plug_name(slot)}: {owner_name}, slot {index}"}

        for track in self.project.tracks:
            inst = getattr(track, "instrument", None)
            if getattr(track, "kind", "voice") == "instrument" and inst is not None \
                    and inst.kind == "vst3" and inst.plugin_path:
                if not inst.id:
                    inst.id = f"inst-{track.id}"
                out[inst.id] = {"kind": "instrument", "obj": inst, "track": track, "owner": track.name,
                                "slot": 0, "title": f"{plug_name(inst)}: {track.name} (instrument)"}
            effects(track.name, track.fx, track)
        for bus in self.project.buses:
            effects(bus.name, bus.fx)
        master = getattr(self.project, "master", None)
        if master is not None and getattr(master, "fx", None) is not None:
            effects("Master", master.fx)
        return out

    def open_plugin_window(self, track_id: str) -> str:
        """Open a track's VST3 instrument window (see open_plugin). "" or why not."""
        track = self.project.track_by_id(track_id)
        if track is None or getattr(track, "kind", "voice") != "instrument":
            return "Choose an instrument track."
        inst = track.instrument
        if inst.kind == "sampler":
            # The built-in sampler's own window (ui/sampler_editor.py), opened by the UI.
            opener = getattr(self, "sampler_editor_opener", None)
            if opener is None:
                return "The sampler window can only be opened from the app."
            opener(track_id)
            return ""
        if inst.kind != "vst3" or not inst.plugin_path:
            return "This track plays the built-in synth: choose its sound with the instrument button."
        if not inst.id:
            inst.id = f"inst-{track.id}"
        return self.open_plugin(inst.id)

    def open_plugin(self, instance_id: str) -> str:
        """Open one plug-in instance's own window: a normal window (move it, resize it if
        the plug-in allows, minimise it) that stays above Acapella Studio without blocking it and
        reopens where it was. Each copy of a plug-in has its own window and state.

        On the real-time engine an instrument opens over its live copy (the track becomes
        the one the keyboard plays: turn a knob, hear it); an effect, or an instrument
        not being played, opens over a copy of its own, and what changes there reaches
        the song within a second. On the classic engine it is an offline copy whose
        settings are saved when the window closes. Returns "" or why it could not open."""
        info = self.plugin_instances().get(instance_id)
        if info is None:
            return "That plug-in is not in the song any more."
        obj = info["obj"]
        if self.realtime and self.audio.ready and hasattr(self.engine, "plugin_window"):
            self._hook_plugin_states()
            instrument = info["kind"] == "instrument" and info["track"] is not None
            if instrument and not self.async_plugin_windows:
                self.select_track(info["track"].id)              # loads it live, with its saved state
            # else: selected, and loaded live (a VST3 can take seconds), on the worker below --
            # selected there too, or the "plugin-opening" emit would load it on this thread.
            kw = dict(track_id=info["track"].id if info["track"] is not None else "",
                      title=info["title"], instance=instance_id, plugin_path=obj.plugin_path,
                      plugin_state=obj.plugin_state or "", owner=self.plugin_window_owner,
                      bounds=self.prefs.plugin_windows.get(instance_id))
            _allow_foreground()
            if self.async_plugin_windows:
                # Never on the GUI thread: the server's window talks to Acapella Studio's own
                # window while it opens, and a GUI thread blocked waiting for the
                # server's reply was a 30 s deadlock on every open. The window
                # shows "Opening ..." until the answer arrives (see service()).
                if instance_id in self.plugin_opening:
                    return ""
                name = getattr(obj, "plugin_name", "") or getattr(obj, "name", "") or "the plug-in"
                self.plugin_opening = {**self.plugin_opening, instance_id: name}
                self.emit("plugin-opening")

                def work() -> None:
                    error = ""
                    try:
                        if instrument:
                            self.selected_track_id = info["track"].id
                        if instrument and self._bridge is not None:
                            try:
                                self._bridge.update_midi()
                            except Exception:  # noqa: BLE001 - the window opens over a copy then
                                pass
                        reply = self.engine.plugin_window(**kw)
                        self._note_plugin_hwnd(instance_id, reply)
                    except EngineError as exc:
                        error = str(exc)
                    conn = getattr(self.engine, "conn", None)
                    lost = conn is not None and not conn.alive
                    with self._handoff_lock:
                        self._plugin_open_results = self._plugin_open_results + [(instance_id, name, error, lost)]

                threading.Thread(target=work, name="acapella-plugin-window", daemon=True).start()
                return ""
            try:
                reply = self.engine.plugin_window(**kw)
            except EngineError as exc:
                return str(exc)
            self._note_plugin_hwnd(instance_id, reply)
            self._plugin_windows = set(self._plugin_windows) | {instance_id}
            return ""
        return self._offline_plugin_window(instance_id)

    def close_plugin(self, instance_id: str) -> None:
        if hasattr(self.engine, "plugin_window") and instance_id in self._plugin_windows:
            def close() -> None:
                try:
                    self.engine.plugin_window(instance=instance_id, close=True)
                except EngineError:
                    pass

            if self.async_plugin_windows:
                threading.Thread(target=close, name="acapella-plugin-close", daemon=True).start()
            else:
                close()

    #: The server's plug-in windows by instance: native handles, to keep them above Acapella Studio.
    _plugin_hwnds: dict = {}

    def _note_plugin_hwnd(self, instance_id: str, reply) -> None:
        hwnd = int((reply or {}).get("hwnd", 0) or 0) if isinstance(reply, dict) else 0
        if hwnd:
            self._plugin_hwnds = {**self._plugin_hwnds, instance_id: hwnd}

    def raise_plugin_windows(self) -> None:
        """Put the open plug-in windows back above Acapella Studio's window (it was activated).

        They used to be *owned* by Acapella Studio's window, which kept them above it but
        tied the server's window messages to this GUI thread: any synchronous call
        from here meanwhile deadlocked for the call's whole timeout. This asks
        Windows to move them asynchronously and never waits."""
        if sys.platform != "win32" or not self._plugin_hwnds:
            return
        try:
            import ctypes

            user32 = ctypes.windll.user32
            flags = 0x0001 | 0x0002 | 0x0010 | 0x4000     # NOSIZE|NOMOVE|NOACTIVATE|ASYNCWINDOWPOS
            for instance_id, hwnd in list(self._plugin_hwnds.items()):
                if instance_id not in self._plugin_windows or not user32.IsWindow(ctypes.c_void_p(hwnd)):
                    continue
                user32.SetWindowPos(ctypes.c_void_p(hwnd), ctypes.c_void_p(0), 0, 0, 0, 0, flags)
        except Exception:  # noqa: BLE001 - never let this stop the window
            pass

    def _finish_plugin_opens(self) -> list[str]:
        """GUI thread: windows that finished opening (or failed) since the last look."""
        with self._handoff_lock:
            done, self._plugin_open_results = self._plugin_open_results, []
        said: list[str] = []
        for instance_id, name, error, lost in done:
            self.plugin_opening = {k: v for k, v in self.plugin_opening.items() if k != instance_id}
            if not error:
                self._plugin_windows = set(self._plugin_windows) | {instance_id}
            elif lost:
                said.append(f"{name} crashed the audio engine while its window opened. Acapella Studio restarts "
                            f"the engine; reload {name} on its track (or choose another plug-in).")
            else:
                said.append(f"{name}'s window did not open: {error}")
        if done:
            self.emit("plugin-opening")
        return said

    def _offline_plugin_window(self, instance_id: str) -> str:
        import base64

        from ..fx import plugins as vst

        info = self.plugin_instances().get(instance_id)
        obj = info["obj"]
        plugin, error = vst.load_vst3(obj.plugin_path)
        if plugin is None:
            return error or "it would not load"
        if obj.plugin_state:
            try:
                from ..fx.plugins import set_raw_state, state_bytes
                set_raw_state(plugin, state_bytes(obj.plugin_state))
            except Exception:  # noqa: BLE001
                pass
        try:
            plugin.show_editor()                          # returns when the window closes
        except Exception as exc:  # noqa: BLE001
            return f"its window could not be opened: {exc}"
        try:
            state = base64.b64encode(bytes(plugin.raw_state)).decode()
        except Exception:  # noqa: BLE001
            return ""
        self._store_plugin_state(instance_id, state)
        return ""

    def _store_plugin_state(self, instance_id: str, state: str, merge: bool = False) -> bool:
        """Save a plug-in instance's state into the song: one undo step (a run of them
        while a window is open folds into one). True if it changed."""
        from ..fx.plugins import plain_state

        state = plain_state(state)          # the song (and every copy) reads plain base64
        info = self.plugin_instances().get(instance_id)
        if info is None or not state or state == info["obj"].plugin_state:
            return False
        self.session.begin(f"plugin sound {instance_id}", merge=merge)
        info["obj"].plugin_state = state
        self.session.commit("instrument" if info["kind"] == "instrument" else "fx")
        self.emit("project")
        self.request_render("plugin sound")
        if info["kind"] == "instrument" and info.get("track") is not None:
            self.check_instrument(info["track"].id)        # a patch was picked: plays now?
        return True

    def _instrument_host(self):
        """The audio server's instrument renderer, when the real-time engine is open:
        VST3 instruments then sound in playback and export exactly as they do live."""
        engine = getattr(self, "engine", None)
        if not (self.realtime and self.audio.ready and hasattr(engine, "instrument_render")):
            return None

        def render(inst, notes, length, sr, events=None):
            return engine.instrument_render({"plugin_path": inst.plugin_path, "instance": inst.id,
                                             "plugin_state": inst.plugin_state or ""},
                                            notes, length, sr, events=events)
        return render

    def _hook_plugin_states(self) -> None:
        listeners = getattr(self.engine, "plugin_state_listeners", None)
        if listeners is not None and self._on_plugin_state not in listeners:
            listeners.append(self._on_plugin_state)

    def _on_plugin_state(self, event: dict) -> None:
        """Reader thread: a plug-in window closed (or a copy became the live one); save
        its state, and where the window was, on the GUI thread."""
        with self._handoff_lock:
            self._plugin_states = list(self._plugin_states) + [dict(event)]

    def _apply_plugin_states(self) -> list[str]:
        said = []
        while self._plugin_states:
            with self._handoff_lock:
                if not self._plugin_states:
                    break
                event = self._plugin_states[0]
                self._plugin_states = self._plugin_states[1:]
            instance = str(event.get("instance") or "")
            if not instance:                      # an older server: the track's instrument
                track = self.project.track_by_id(str(event.get("track", "")))
                instance = (track.instrument.id or f"inst-{track.id}") if track is not None else ""
            if event.get("closed", True):
                self._plugin_windows = set(self._plugin_windows) - {instance}
            bounds = [int(event.get(k, 0) or 0) for k in ("x", "y", "w", "h")]
            if bounds[2] > 0 and bounds[3] > 0 and self.prefs.plugin_windows.get(instance) != bounds:
                self.prefs.plugin_windows = {**self.prefs.plugin_windows, instance: bounds}
                try:
                    self.prefs.save()
                except Exception:  # noqa: BLE001
                    pass
            info = self.plugin_instances().get(instance)
            if info is not None and self._store_plugin_state(instance, str(event.get("state", ""))):
                said.append(f"{info['title']}: its settings were saved with the song")
        return said

    def _poll_plugin_windows(self, now: float) -> None:
        """While windows are open, what changes in them reaches the song (and so the
        mix) within a second, folded into one undo step per window."""
        if not self._plugin_windows or now < self._plugin_poll_at:
            return
        self._plugin_poll_at = now + 1.0
        conn = getattr(self.engine, "conn", None)
        if conn is not None and getattr(conn, "busy", False):
            return                            # loading a plug-in: asking now would hold the window up
        for instance in list(self._plugin_windows):
            info = self.engine.plugin_info(instance=instance) if hasattr(self.engine, "plugin_info") else {}
            if not info:
                continue
            if not info.get("window_open", False):
                self._plugin_windows = set(self._plugin_windows) - {instance}
                continue
            self._store_plugin_state(instance, str(info.get("state") or ""), merge=True)

    def _collect_open_plugin_states(self) -> None:
        """Before saving: settings changed in a window that is still open go in too."""
        if not hasattr(self.engine, "plugin_info"):
            return
        for instance in list(self._plugin_windows):
            state = str(self.engine.plugin_info(instance=instance).get("state") or "")
            self._store_plugin_state(instance, state)

    def select_track(self, track_id: str) -> None:
        self.selected_track_id = track_id or ""
        if self._bridge is not None:
            try:
                self._bridge.update_midi()
            except Exception:  # noqa: BLE001
                pass

    def midi_track(self):
        """The instrument track the MIDI keyboard plays right now, or None."""
        return self._bridge.midi_track() if self._bridge is not None else None

    def keyboard_track(self):
        """The instrument track the computer keyboard plays: the one a MIDI keyboard
        plays (the armed instrument track, else the selected one), or None."""
        track = self.midi_track()
        if track is None:
            selected = self.project.track_by_id(getattr(self, "selected_track_id", "") or "")
            if selected is not None and getattr(selected, "kind", "voice") == "instrument":
                track = selected
        return track

    def keyboard_note(self, pitch: int, velocity: int = 100, on: bool = True) -> str:
        """The computer keyboard playing a note (or letting it go) on the keyboard's
        instrument track. Real-time engine: straight into its live instrument, held as
        long as the key is, sent off this thread in order (a busy server never stalls
        typing). Classic engine: a short rendered note on key-down. "" or why not."""
        track = self.keyboard_track()
        if track is None:
            return "Select an instrument track to play it from the computer keyboard."
        if not self.audio.ready:
            return "Acapella Studio has no audio output: set one up in Audio settings."
        if not (self.realtime and hasattr(self.engine, "call")):
            if on:
                self.audition_notes([int(pitch)], track_id=track.id, velocity=int(velocity), seconds=0.6)
            return ""
        self._keyboard_send({"notes": [[int(pitch), int(velocity)]], "on": bool(on)})
        return ""

    def keyboard_all_off(self) -> None:
        """Let every computer-keyboard note go (the keyboard was turned off, or Acapella Studio
        lost the focus with keys still down)."""
        if self.realtime and hasattr(self.engine, "call") and self.audio.ready:
            self._keyboard_send({"notes": [], "on": False, "all_off": True})

    def _keyboard_send(self, msg: dict) -> None:
        import queue

        q = getattr(self, "_keyboard_queue", None)
        if q is None:
            q = self._keyboard_queue = queue.Queue()

            def run() -> None:
                while True:
                    item = q.get()
                    try:
                        self.engine.call("midi_note", **item)
                    except Exception:  # noqa: BLE001 - nothing loaded live: the note is lost
                        pass

            threading.Thread(target=run, name="acapella-computer-keys", daemon=True).start()
        q.put(dict(msg))

    def set_track_midi_input(self, track_id: str, device: str) -> bool:
        track = self.project.track_by_id(track_id)
        if track is None or track.midi_input == device:
            return False
        self.session.begin("midi input")
        track.midi_input = device
        self.session.commit("tracks")
        self.emit("tracks")
        return True

    def _on_midi(self, event: dict) -> None:
        """Reader thread: queue it; :meth:`service` applies it on the GUI thread."""
        self.midi_activity_at = time.monotonic()
        rec = self._pattern_take
        if rec is not None and event.get("type") in ("note_on", "note_off"):
            # Stamped on arrival here -- the status pump batches events at 30 Hz,
            # so on average half a pump late. When the server sends its exact
            # song position ("song_sec", wrapped at the loop), that wins at the
            # end of the take, and this rough time only picks the pass.
            at = time.monotonic() - rec["t0"] - self.MIDI_PUMP_DELAY
            rec["events"].append((at, dict(event)))
        if event.get("type") == "cc":
            self._midi_queue.append(event)

    def _apply_midi(self) -> None:
        while self._midi_queue:
            event = self._midi_queue.pop(0)
            key = f"{event.get('channel', 1)}:{event.get('cc', 0)}"
            learning = getattr(self, "_midi_learning", None)
            if learning:
                self.prefs.midi_map[key] = learning
                self.prefs.save()
                self._midi_learning = None
                self.note_message(f"controller {key} now moves {learning}")
                self.emit("midi-learned")
                continue
            target = self.prefs.midi_map.get(key)
            if target:
                self._midi_control(target, int(event.get("value", 0)))

    def _midi_control(self, target: str, value: int) -> None:
        bits = target.split(":")
        kind, param = bits[0], bits[-1]
        obj = None
        if kind == "track":
            obj = self.project.track_by_id(bits[1])
        elif kind == "bus":
            obj = self.project.bus_by_id(bits[1])
        elif kind == "master":
            obj = self.project.master
        if obj is None:
            return
        v = max(0, min(127, value)) / 127.0
        if kind == "track" and self.write_automation_now():
            # Writing automation: the move goes onto the track's lane at the playhead.
            if param == "gain":
                self.write_automation_point(obj.id, "volume", round(-40.0 + v * 52.0, 1))
            elif param == "pan":
                self.write_automation_point(obj.id, "pan", round(v * 2.0 - 1.0, 3))
            return
        self.session.begin(f"midi {target}", merge=True)
        if param == "gain":
            obj.gain_db = round(-60.0 + v * 72.0, 1)          # the fader's -60..+12 dB
        elif param == "pan" and hasattr(obj, "pan"):
            obj.pan = round(v * 2.0 - 1.0, 3)
        self.session.commit("mixer")
        self.request_render("mixer")
        self.emit("mixer")

    # -- writing automation while the song plays ---------------------------------
    #: "Write automation": moving a learned control while playing records its moves.
    automation_write = False
    #: Points closer than this (beats) to the last one written are merged.
    WRITE_SPACING_BEATS = 0.125

    def write_automation_now(self) -> bool:
        return bool(self.automation_write) and self.engine.state is not TransportState.STOPPED

    def set_automation_write(self, on: bool) -> None:
        self.automation_write = bool(on)
        self.emit("transport")

    def write_automation_point(self, track_id: str, param: str, value: float) -> None:
        """At the playhead, on ``track_id``'s ``param`` lane: one undo step per pass
        (successive writes fold together), replacing what was there in this stretch."""
        track = self.project.track_by_id(track_id)
        if track is None or param not in AUTOMATION_PARAMS:
            return
        beat = float(self.position_beat)
        low, high, _n = AUTOMATION_PARAMS[param]
        value = float(min(high, max(low, value)))
        from .model import AutomationPoint

        self.session.begin(f"write {track_id} {param}", merge=True)
        points = list(track.automation.get(param, []))
        # Overwrite: drop points just behind the playhead (the previous pass here).
        points = [p for p in points if not (beat - self.WRITE_SPACING_BEATS < p.beat <= beat + 1e-9)]
        points.append(AutomationPoint(beat=beat, value=value))
        points.sort(key=lambda p: p.beat)
        track.automation[param] = points
        if not track.automation_view:
            track.automation_view = param
        self.session.commit("tracks")
        self.request_render("automation")
