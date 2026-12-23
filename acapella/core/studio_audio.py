"""Audio devices and the engine: choosing them, opening them, measuring them.

Part of :class:`~acapella.core.studio.Studio`: these methods are mixed into it and
are always called on a Studio, so ``self`` here is the whole controller.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

from ..audio import devices as dv, realtime as rt
from ..audio.engine import AudioEngine, EngineError
from .studio_common import AudioStatus, WARMUP_SECONDS


class AudioSetupMixin:
    # ------------------------------------------------------------------
    # Audio setup
    # ------------------------------------------------------------------
    def available_devices(self, refresh: bool = False):
        """The devices PortAudio can see. ``refresh`` re-enumerates them.

        A refresh is ``Pa_Terminate`` followed by ``Pa_Initialize``
        (:func:`devices.list_devices`), which aborts and destroys every stream
        PortAudio owns -- including the engine's, which nothing told about it.
        The engine was left holding a freed handle that ``is_open`` still asked
        about, and any take in progress stopped being captured without
        ``stream_lost`` being set, so :meth:`service` never noticed and never
        finished it.

        So the rescan is bracketed the way every other device-releasing path in
        the Audio dialog already brackets itself -- :meth:`measure_latency`,
        :meth:`tune_buffer`, ``benchmark_backends`` and the ASIO control panel
        all close the engine and reopen it with
        :meth:`apply_audio_settings`. An open take is finished first: its audio
        is already on disk, and handing it to the project is exactly what
        :meth:`service` does when the interface disappears.
        """
        if not refresh:
            return dv.list_devices(False)
        if self._recording_context is not None:
            self.finish_recording()
        was_open = self.engine.is_open
        if was_open:
            self.engine.close()
        try:
            return dv.list_devices(True)
        finally:
            if was_open:
                self.apply_audio_settings()

    # ------------------------------------------------------------------
    # Which engine
    # ------------------------------------------------------------------
    def _make_engine(self) -> AudioEngine:
        """The real-time server when it is built and wanted, else the classic engine."""
        if rt.wants_realtime(getattr(self.prefs, "audio_engine", rt.ENGINE_AUTO)):
            engine = rt.EngineClient()
            self._bridge = rt.RealtimeBridge(self, engine)
            engine.on_lost = lambda reason: self.note_message(
                f"the real-time engine stopped ({reason}); restarting it")
            return engine
        self._bridge = None
        return AudioEngine()

    @property
    def realtime(self) -> bool:
        """Is the mix being played by the real-time engine right now?"""
        return self._bridge is not None and self._bridge.active

    def _fall_back_to_classic(self, reason: str) -> None:
        old = self.engine
        try:
            old.close()
        except Exception:  # noqa: BLE001 - it failed to start; nothing to keep
            pass
        if self._bridge is not None:
            self._bridge.close()
        self._bridge = None
        self.engine = AudioEngine(old.sample_rate, old.block_size)
        self.engine.on_stop = self._on_transport_stopped
        self.note_message(f"real-time engine unavailable ({reason}); using the classic engine")

    def start_engine_then(self, done) -> None:
        """Start the real-time engine's process on a worker, then call ``done()`` on the GUI thread.

        Starting it takes up to 15 s when the disk is busy or a virus scanner reads it first, and
        the window froze for all of that as the app opened. If it cannot start, the classic engine
        takes over before ``done``, rather than waiting for a second try. GUI thread.
        """
        engine = self.engine
        if self._bridge is None or not hasattr(engine, "ensure_server"):
            done()
            return

        def finish(error: str) -> None:
            if getattr(self, "_render_closed", False):
                return                               # the app closed meanwhile
            if error and engine is self.engine and self._bridge is not None and not engine.is_open:
                self._fall_back_to_classic(error)
            done()

        def work() -> None:
            error = ""
            try:
                engine.ensure_server()
            except Exception as exc:  # noqa: BLE001 - whatever went wrong, audio still has to open
                error = str(exc) or "it did not start"
            if getattr(self, "_render_closed", False):
                engine.close()                       # started too late for shutdown() to stop it
            self.post(finish, error)

        threading.Thread(target=work, name="acapella-engine-start", daemon=True).start()

    def set_engine_kind(self, kind: str) -> AudioStatus:
        """Switch between the real-time and classic engines (an Audio settings choice)."""
        self.prefs.audio_engine = kind
        self.prefs.save()
        was_ready = self.engine.is_open or self.audio.ready
        self.stop()
        try:
            self.engine.close()
        except Exception:  # noqa: BLE001
            pass
        if self._bridge is not None:
            self._bridge.close()
        self.engine = self._make_engine()
        self.engine.on_stop = self._on_transport_stopped
        status = self.apply_audio_settings() if was_ready else self.audio
        self.request_render("engine changed")
        return status

    def apply_audio_settings(self) -> AudioStatus:
        """Open (or reopen) the stream from the remembered preferences."""
        settings = self.project.settings
        if os.environ.get("ACAPELLA_NO_AUDIO") == "1":
            self.audio = AudioStatus(False, "audio disabled (ACAPELLA_NO_AUDIO)")
            self.emit("audio")
            return self.audio
        devices = dv.list_devices()
        inp = dv.find_by_name(settings.input_device, "in", devices)
        out = dv.find_by_name(settings.output_device, "out", devices)
        if inp is None or out is None:
            auto_in, auto_out = dv.best_pair(devices)
            inp = inp or auto_in
            out = out or auto_out

        if out is None:
            self.audio = AudioStatus(False, "no audio output device was found")
            self.emit("audio")
            return self.audio

        # PortAudio cannot run one stream across two driver types ("Illegal combination of I/O
        # devices"): a WASAPI microphone with an ASIO output always failed, and the failure meant
        # the settings were never saved. Keep the microphone and play back through the same box (or
        # the same output under the microphone's driver type), and say so.
        pair_note = ""
        if inp is not None and inp.host_api != out.host_api:
            same_api = [d for d in dv.outputs(devices) if d.host_api == inp.host_api]
            pick = (
                next((d for d in same_api if dv.same_box(d.name, inp.name)), None)
                or next((d for d in same_api if d.name == out.name), None)
                or next(iter(sorted([d for d in same_api if not dv.is_virtual(d.name)] or same_api,
                                    key=dv._score)), None)
            )
            if pick is not None:
                pair_note = (f"{out.name} ({out.host_api}) cannot run together with {inp.name} "
                             f"({inp.host_api}), so playback uses {pick.name} ({pick.host_api}).")
                out = pick

        in_channels = max(1, max(
            (self.input_channel_for(t) for t in self.project.tracks),
            default=self.project.settings.default_input_channel,
        ) + 1, self.project.settings.default_input_channel + 1)
        in_channels = min(in_channels, inp.max_input_channels if inp else 1)

        # Try the saved configuration by opening it for real first. Probing is
        # what makes a device unavailable for a moment, so the fast path skips
        # it entirely and negotiation only runs when the settings do not work.
        negotiated = dv.Negotiation(
            inp, out, settings.sample_rate, settings.block_size, settings.exclusive_mode
        )
        # One quick attempt: if the saved rate is not what the interface is set
        # to, fail fast and let negotiation find one that works.
        if not self._try_open(negotiated, in_channels, attempts=1):
            negotiated = dv.negotiate(
                inp, out, settings.sample_rate, settings.block_size,
                settings.exclusive_mode, in_channels,
            )
            if not negotiated.ok:
                self.audio = AudioStatus(False, negotiated.error)
                self.emit("audio")
                return self.audio

        # Against what the *engine* was running at, not the settings: the Audio
        # dialog writes the new rate into the settings before calling this, so
        # comparing with them always said "unchanged" and nothing re-rendered.
        rate_changed = (
            negotiated.sample_rate != settings.sample_rate
            or negotiated.sample_rate != self.engine.sample_rate
            or negotiated.sample_rate != getattr(self, "_rendered_rate", negotiated.sample_rate)
        )
        self._rendered_rate = negotiated.sample_rate
        settings.sample_rate = negotiated.sample_rate
        settings.block_size = negotiated.block_size
        settings.exclusive_mode = negotiated.exclusive
        # Store the full label so the host API survives a save/reopen.
        settings.input_device = inp.label("in") if inp else ""
        settings.output_device = out.label("out")

        if not self.engine.is_open and not self._try_open(negotiated, in_channels):
            self.audio = AudioStatus(False, self._open_error or "could not open the audio device")
            self.emit("audio")
            return self.audio

        self.engine.reset_latency_estimate()
        self.engine.latency_samples = self.effective_latency_samples
        self.engine.click_gain = (
            10.0 ** (settings.click_gain_db / 20.0) if settings.click_enabled else 0.0
        )
        self.engine.monitor_gain = (
            10.0 ** (settings.monitor_gain_db / 20.0) if settings.monitor_enabled else 0.0
        )
        self.refresh_click()

        # Both clocks come from the same negotiation, so this should never
        # fire -- but "should never" is not the same as "cannot", and the
        # symptom would be a count-in that drifts rather than an error.
        if not self.clocks_agree():
            self.render_state.warnings = list(self.render_state.warnings) + [
                f"internal: the engine is running at {self.engine.sample_rate} Hz "
                f"but the song is set to {settings.sample_rate} Hz"
            ]

        self.prefs.remember_from(settings)
        self.prefs.audio_configured = True
        self.prefs.save()

        self.audio = AudioStatus(
            ready=True,
            message=dv.describe_setup(inp, out, negotiated.exclusive)
            + ("  ·  real-time engine" if self.realtime else ""),
            warning=" ".join(w for w in (pair_note, negotiated.warning) if w),
            sample_rate=negotiated.sample_rate,
            block_size=negotiated.block_size,
            input_name=inp.name if inp else "",
            output_name=out.name,
            exclusive=negotiated.exclusive,
            trustworthy=bool(out.is_asio),
        )
        self.emit("audio")
        if rate_changed:
            self.renderer.invalidate()
        if self._bridge is not None and self._bridge.active:
            # A fresh server (or device) holds no song yet: send all of it.
            self._bridge.forget()
            self.request_render("real-time engine opened")
        elif rate_changed:
            self.request_render("sample rate changed")
        return self.audio

    def clocks_agree(self) -> bool:
        """Do the engine and the project measure time the same way?

        Click positions are computed in *engine* frames, while transport
        positions come from ``project.settings.sample_rate``, and everything
        downstream assumes those are the same number. They are -- but only
        because :meth:`open_audio` sets both from one negotiation, which is
        construction rather than enforcement. A divergence would not raise; it
        would put the count-in in the wrong place and leave every overdub
        early or late by the ratio between the two rates.
        """
        return int(self.engine.sample_rate) == int(self.project.settings.sample_rate)

    def _try_open(
        self, negotiated: "dv.Negotiation", in_channels: int, attempts: int = 4
    ) -> bool:
        """Configure and open the engine, recording why it failed if it did."""
        self._open_error = ""
        try:
            self.engine.configure(
                negotiated.input_device, negotiated.output_device,
                sample_rate=negotiated.sample_rate,
                block_size=negotiated.block_size,
                exclusive=negotiated.exclusive,
                in_channels=in_channels,
            )
            self.engine.open(attempts=attempts)
            if self.realtime:
                try:
                    self._hook_midi()          # keyboards, learned knobs and the MIDI light, from the start
                except Exception:  # noqa: BLE001 - MIDI is never a reason to fail opening audio
                    pass
            return True
        except rt.ServerUnavailable as exc:
            if self._bridge is None:
                self._open_error = str(exc)
                return False
            self._fall_back_to_classic(str(exc))
            return self._try_open(negotiated, in_channels, attempts)
        except EngineError as exc:
            self._open_error = str(exc)
            return False

    def begin_audio_probe(self, missing: str = "") -> dict:
        """Free the interface for a measurement and note what the measurement needs. GUI thread.

        The latency, buffer and backend tests open streams of their own, which
        take seconds, so the dialogs run them on a worker thread -- and a worker
        may not read the song or touch the engine. Everything they need from
        either is read here first. ``missing``, when given, is the error raised
        if the chosen input or output is not connected; without it the devices
        are not looked up. Hand the result back to :meth:`end_audio_probe`.
        """
        settings = self.project.settings
        probe = {
            "sample_rate": settings.sample_rate, "block_size": settings.block_size,
            "exclusive": settings.exclusive_mode, "input": None, "output": None,
        }
        if missing:
            devices = dv.list_devices()
            probe["input"] = dv.find_by_name(settings.input_device, "in", devices)
            probe["output"] = dv.find_by_name(settings.output_device, "out", devices)
            if probe["input"] is None or probe["output"] is None:
                raise EngineError(missing)
        probe["was_open"] = self.engine.is_open
        self.engine.close()
        return probe

    def end_audio_probe(self, probe: dict) -> None:
        """Reopen the stream :meth:`begin_audio_probe` closed. GUI thread."""
        if probe.get("was_open"):
            self.apply_audio_settings()

    @staticmethod
    def _time_round_trip(inp, out, rate: int, block: int, exclusive: bool,
                         seconds: float, cancel=None) -> dict:
        """Run silence through one duplex stream and time its round trip.

        Touches neither the song nor the engine, so it is safe on a worker
        thread. Returns ``error`` (the device refused), ``cancelled``, or the
        median round trip and jitter in ms (NaN when too few callbacks were
        usable), the dropout count and how many callbacks reported a time.
        """
        import sounddevice as sd

        deltas: list[tuple[float, float]] = []
        glitches = {"n": 0}
        started = time.monotonic()

        def callback(indata, outdata, frames, info, status):
            if status:
                glitches["n"] += 1
            outdata[:] = 0.0
            try:
                delta = float(info.outputBufferDacTime) - float(info.inputBufferAdcTime)
                if 0.0 < delta < 1.0:
                    deltas.append((time.monotonic(), delta))
            except (AttributeError, TypeError):
                pass

        try:
            with sd.Stream(
                device=(inp.index, out.index),
                channels=(min(2, inp.max_input_channels), min(2, out.max_output_channels)),
                samplerate=rate, blocksize=block,
                dtype="float32", latency="low", callback=callback,
                extra_settings=(
                    dv.extra_settings(inp, exclusive),
                    dv.extra_settings(out, exclusive),
                ),
            ):
                if cancel is None:
                    time.sleep(seconds)
                elif cancel.wait(seconds):
                    return {"error": "", "cancelled": True}
        except Exception as exc:  # noqa: BLE001 - a rate or size the device refuses
            return {"error": str(exc) or type(exc).__name__, "cancelled": False}

        # Discard the settling period: the first callbacks after a stream
        # starts report a near-zero delta and would otherwise make every
        # setting look far better than it is.
        usable = np.asarray(
            [d for ts, d in deltas if ts - started > WARMUP_SECONDS], dtype=float
        )
        if usable.size > 8:
            ms = 1000.0 * float(np.median(usable))
            jitter = 1000.0 * float(np.percentile(usable, 85) - np.percentile(usable, 15))
        else:
            ms = jitter = float("nan")
        return {"error": "", "cancelled": False, "round_trip_ms": ms, "jitter_ms": jitter,
                "xruns": glitches["n"], "callbacks": len(deltas), "usable": int(usable.size)}

    def measure_latency(self, input_channel: int = 0, repeats: int = 3, *, probe: dict | None = None):
        """Run the calibration chirp and store the result in the project.

        Called without ``probe``, it does the whole job and must run on the GUI
        thread. A worker thread passes the ``probe`` that
        :meth:`begin_audio_probe` made on the GUI thread: then only the
        measurement runs here, and the caller finishes on the GUI thread with
        :meth:`end_audio_probe` and :meth:`store_latency`.
        """
        from ..audio import calibrate

        own = probe is None
        if own:
            probe = self.begin_audio_probe("configure an input and output device first")
        try:
            result = calibrate.measure(
                probe["input"], probe["output"],
                probe["sample_rate"],
                probe["block_size"],
                probe["exclusive"],
                input_channel,
                repeats=repeats,
            )
        finally:
            if own:
                self.end_audio_probe(probe)

        if own:
            self.store_latency(result)
        return result

    def store_latency(self, result) -> None:
        """Keep a trustworthy calibration in the song. GUI thread."""
        if result.trustworthy:
            self.session.begin("calibrate latency")
            self.project.settings.latency_mode = "manual"
            self.project.settings.input_latency_samples = result.round_trip_samples
            self.project.settings.output_latency_samples = 0
            # A sample count means nothing without the rate it was counted at,
            # and the rate can change afterwards without the cable moving.
            self.project.settings.latency_samples_rate = result.sample_rate
            self.session.commit("latency")
            self.engine.latency_samples = result.round_trip_samples
            self.emit("audio")

    @property
    def manual_latency_samples(self) -> int:
        """The hand-measured round trip, in samples *at the project's rate*.

        The wizard stores a sample count, which is only meaningful at the rate it
        was measured at -- and that rate moves: ``devices.negotiate()`` exists to
        follow the interface's own control panel to a different one. Unscaled,
        528 samples measured as 11 ms at 48 kHz became 2.75 ms at 192 kHz, so
        every take was under-compensated by 8.25 ms and sat that late against the
        click. The duration in *seconds* is what was measured, so that is what is
        preserved across a rate change.
        """
        settings = self.project.settings
        manual = settings.input_latency_samples + settings.output_latency_samples
        measured_at = int(settings.latency_samples_rate)
        rate = int(settings.sample_rate)
        if manual <= 0 or measured_at <= 0 or rate <= 0 or measured_at == rate:
            return manual
        return int(round(manual * rate / float(measured_at)))

    @property
    def latency_was_rescaled(self) -> bool:
        """Is the manual figure a conversion rather than a measurement?"""
        settings = self.project.settings
        measured_at = int(settings.latency_samples_rate)
        return bool(measured_at and measured_at != int(settings.sample_rate))

    @property
    def effective_latency_samples(self) -> int:
        """How late recorded audio actually is, in samples.

        In auto mode this comes from the driver's timestamps, which the engine
        measures continuously while the stream runs. Before enough callbacks
        have gone by it is 0, so a hand-measured value is used as the fallback
        and an explicit calibration always wins.
        """
        settings = self.project.settings
        manual = self.manual_latency_samples
        if settings.latency_mode == "manual":
            return manual
        measured = self.engine.round_trip_frames
        return measured if measured > 0 else manual

    def latency_summary(self) -> str:
        settings = self.project.settings
        frames = self.effective_latency_samples
        ms = 1000.0 * frames / max(1, settings.sample_rate)
        if settings.latency_mode == "manual":
            if self.latency_was_rescaled:
                # Say it is a conversion. Reporting a rescaled figure as
                # "measured with a loopback" is the dialog asserting a
                # measurement that was never taken at this rate.
                at = settings.latency_samples_rate
                return (
                    f"{frames} samples ({ms:.1f} ms), converted from a loopback "
                    f"measured at {at / 1000:g} kHz — measure again to be exact"
                )
            return f"{frames} samples ({ms:.1f} ms), measured with a loopback"
        if self.engine.round_trip_frames > 0:
            spread = 1000.0 * self.engine.latency_spread_seconds
            state = "steady" if self.engine.latency_settled else f"±{spread:.1f} ms, settling"
            note = "" if self.audio.trustworthy else " — an estimate; a loopback test is exact"
            return f"{frames} samples ({ms:.1f} ms) from the driver, {state}{note}"
        return "waiting for the driver to report a round trip"

    def tune_buffer(self, candidates=(64, 128, 256, 512, 1024), seconds: float = 2.5, *,
                    probe: dict | None = None, cancel=None, progress=None):
        """Try each buffer size and report latency and dropouts for each.

        Returns a list of dicts, best first. The app never picks silently -- the
        numbers go in front of the user, because "lowest that survived a
        one-second test" is not the same as "safe during a long take".

        Without ``probe`` it runs start to finish on the GUI thread. A worker
        thread passes the ``probe`` from :meth:`begin_audio_probe` and calls
        :meth:`end_audio_probe` on the GUI thread afterwards. ``cancel`` (a
        threading.Event) stops it between sizes, returning what was measured;
        ``progress(text)`` says which size is being tried.
        """
        own = probe is None
        if own:
            probe = self.begin_audio_probe("choose an input and output device first")
        results: list[dict] = []
        try:
            for block in candidates:
                if cancel is not None and cancel.is_set():
                    break
                if progress is not None:
                    progress(f"Testing a {block}-frame buffer...")
                got = self._time_round_trip(
                    probe["input"], probe["output"], probe["sample_rate"], block,
                    probe["exclusive"], seconds, cancel,
                )
                if got["cancelled"]:
                    break
                if got["error"]:
                    results.append({"block": block, "ok": False, "reason": got["error"][:80]})
                    continue
                results.append({
                    "block": block, "ok": True, "round_trip_ms": got["round_trip_ms"],
                    "jitter_ms": got["jitter_ms"], "xruns": got["xruns"],
                    "callbacks": got["callbacks"],
                })
        finally:
            if own:
                self.end_audio_probe(probe)

        clean = [r for r in results if r.get("ok") and r.get("xruns") == 0]
        clean.sort(key=lambda r: (r["round_trip_ms"], r["block"]))
        rest = [r for r in results if r not in clean]
        return clean + rest

    def benchmark_backends(self, sample_rate: int | None = None, seconds: float = 3.0, *,
                           probe: dict | None = None, cancel=None, progress=None):
        """Measure every way of talking to the interface and rank them.

        Which backend is fastest is a property of the driver, not something to
        assume: on this machine ASIO is deterministic but its buffer is fixed
        by the Focusrite control panel, while WASAPI exclusive is lower but
        jitters. So the app measures instead of guessing.

        Returns dicts sorted best first, each with label, round_trip_ms,
        jitter_ms, xruns and the sample rate that actually opened. ``probe``,
        ``cancel`` and ``progress`` work as in :meth:`tune_buffer`.
        """
        own = probe is None
        if own:
            probe = self.begin_audio_probe()
        wanted = sample_rate or probe["sample_rate"]
        results: list[dict] = []
        try:
            for candidate in dv.candidates():
                if cancel is not None and cancel.is_set():
                    break
                row = {"label": candidate.label, "ok": False, "reason": "",
                       "round_trip_ms": float("nan"), "jitter_ms": float("nan"),
                       "xruns": 0, "sample_rate": wanted,
                       "trustworthy": candidate.latency_is_trustworthy,
                       "candidate": candidate}
                rates = [wanted] + [r for r in dv.STANDARD_RATES if r != wanted]
                opened = stopped = False
                for rate in rates[:4]:
                    if progress is not None:
                        progress(f"Testing {candidate.label} at {rate / 1000:g} kHz...")
                    got = self._time_round_trip(
                        candidate.input_device, candidate.output_device, rate,
                        candidate.block_size, candidate.exclusive, seconds, cancel,
                    )
                    if got["cancelled"]:
                        stopped = True
                        break
                    if got["error"]:
                        row["reason"] = got["error"][:90]
                        continue       # try the next rate
                    if got["usable"] <= 8:
                        row["reason"] = "opened but produced no audio"
                        continue
                    row.update(
                        ok=True, sample_rate=rate,
                        trustworthy=candidate.latency_is_trustworthy,
                        round_trip_ms=got["round_trip_ms"], jitter_ms=got["jitter_ms"],
                        xruns=got["xruns"], reason="",
                    )
                    opened = True
                    break
                if stopped:
                    break
                results.append(row)
                if opened:
                    # let the driver settle before the next open
                    if cancel is None:
                        time.sleep(0.4)
                    elif cancel.wait(0.4):
                        break
        finally:
            if own:
                self.end_audio_probe(probe)

        def rank(row):
            if not row["ok"]:
                return (2, 0.0, 0.0)
            # Dropouts disqualify, then steadiness, then the reported figure.
            # Jitter leads because it is measured the same way on every backend
            # and it is what stops latency compensation from being exact; the
            # absolute number is only comparable within a backend, since each
            # one is differently honest about what it leaves out.
            return (
                1 if row["xruns"] else 0,
                round(row["jitter_ms"], 1),
                row["round_trip_ms"],
            )

        results.sort(key=rank)
        return results

    def use_backend(self, candidate: "dv.Candidate", sample_rate: int) -> AudioStatus:
        """Adopt one of the benchmarked backends."""
        settings = self.project.settings
        self.session.begin("audio backend")
        settings.input_device = (
            candidate.input_device.label("in") if candidate.input_device else ""
        )
        settings.output_device = (
            candidate.output_device.label("out") if candidate.output_device else ""
        )
        settings.exclusive_mode = candidate.exclusive
        settings.block_size = candidate.block_size
        settings.sample_rate = sample_rate
        self.session.commit("audio")
        return self.apply_audio_settings()

    def set_source_blend(self, blend: float, track_id: str | None = None) -> None:
        """Crossfade between the written parts and the recordings over them.

        With no track given this moves every part at once, which is how you
        A/B the whole arrangement against the score.
        """
        blend = float(min(max(blend, 0.0), 1.0))
        targets = (
            [t for t in self.project.tracks if t.id == track_id]
            if track_id else list(self.project.tracks)
        )
        if not targets:
            return
        # Merged, like every other continuous control: both blend sliders are
        # wired to valueChanged, so an unmerged drag from Sung to MIDI was ~100
        # undo steps and pushed every earlier decision off the 200-step stack.
        # The label names the control so two different sliders cannot fold
        # into one another.
        self.session.begin(f"source blend {track_id or 'all'}", merge=True)
        for track in targets:
            track.source_blend = blend
        self.session.commit("blend")
        self.request_render("blend")

    def average_source_blend(self) -> float:
        tracks = self.project.tracks
        if not tracks:
            return 1.0
        return sum(t.source_blend for t in tracks) / len(tracks)

    def refresh_click(self) -> None:
        settings = self.project.settings
        end_beat = max(8.0, self.project.end_beat() + 8.0)
        self.engine.set_click_from_tempo(self.project.score.tempo_map, end_beat)
        self.engine.click_gain = (
            10.0 ** (settings.click_gain_db / 20.0) if settings.click_enabled else 0.0
        )
