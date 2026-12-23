"""The real-time engine: Acapella Studio's mix played by a Tracktion Engine audio server.

The classic :class:`~acapella.audio.engine.AudioEngine` plays a stereo mix that the
Python renderer builds in the background, so every fader, mute or effect change is
a re-render (seconds). Here the *mix* moves into a separate process
(``engine/server``, C++ on Tracktion Engine) and Python keeps everything that is
not mixing:

* each part's **dry stem** -- its clips, pitch-corrected and quantised, summed --
  is rendered by :class:`~acapella.dsp.render.Renderer` exactly as before, written
  as a WAV, and loaded into the server as that track's only clip;
* gain, pan, mute/solo, routing into buses, the master, and every effect chain run
  in the server, block by block, so a change is heard on the next audio block.

Three pieces:

:class:`Connection`
    starts ``strata_audio_server.exe --app``, talks newline-delimited JSON to it
    over localhost, and turns the pushed ``status`` events into callbacks. The
    server exits by itself if the app goes away, so it never keeps the device.
:class:`SceneSync`
    diffs the project against what the server has and sends only the changes.
:class:`EngineClient`
    the :class:`AudioEngine` interface the Studio already uses, backed by the server.

Nothing here touches the device until :meth:`EngineClient.open`.
"""
from __future__ import annotations

import base64
import collections
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core import diagnostics
from .engine import AudioEngine, EngineError, RecordResult, TransportState

ROOT = Path(__file__).resolve().parents[2]
#: The server's file name on this OS.
SERVER_NAME = "strata_audio_server" + (".exe" if sys.platform == "win32" else "")
#: Where the build puts the server (engine/README.md, "Build"). Visual Studio adds a Release
#: folder; single-config generators (Ninja, Makefiles: the usual Mac build) do not.
SERVER_EXE = ROOT / "engine" / "build" / "strata_audio_server_artefacts" / "Release" / SERVER_NAME
_BUILD_CANDIDATES = (SERVER_EXE, ROOT / "engine" / "build" / "strata_audio_server_artefacts" / SERVER_NAME)


def _bundled_server() -> list[Path]:
    """Where a packaged Acapella Studio keeps the server: next to the app's executable (PyInstaller puts
    data files in ``sys._MEIPASS``), in an ``engine`` folder, or in a Mac app's Contents/MacOS."""
    if not getattr(sys, "frozen", False):
        return []
    roots = [Path(getattr(sys, "_MEIPASS", "")), Path(sys.executable).resolve().parent]
    return [root / sub / SERVER_NAME for root in roots if str(root) for sub in ("", "engine")]
#: How long the server gets to say READY.
START_TIMEOUT = 15.0
CALL_TIMEOUT = 10.0
#: Preference values for :attr:`Preferences.audio_engine`.
ENGINE_AUTO, ENGINE_REALTIME, ENGINE_CLASSIC = "auto", "realtime", "classic"
ENGINE_LABELS = {
    ENGINE_AUTO: "Automatic (real-time when available)",
    ENGINE_REALTIME: "Real-time engine (Tracktion)",
    ENGINE_CLASSIC: "Classic engine (render, then play)",
}


class ServerUnavailable(EngineError):
    """The server could not be started or reached: use the classic engine."""


def server_exe() -> Path:
    """The server to start: ``ACAPELLA_ENGINE_EXE`` if set, else the first one that exists of a
    packaged copy and the developer build, else the default build path (reported as not built)."""
    override = os.environ.get("ACAPELLA_ENGINE_EXE")
    if override:
        return Path(override)
    for candidate in (*_bundled_server(), *_BUILD_CANDIDATES):
        if candidate.is_file():
            return candidate
    return SERVER_EXE


def server_available() -> bool:
    return server_exe().is_file()


def wants_realtime(preference: str) -> bool:
    """Should a new Studio start on the real-time engine?"""
    if os.environ.get("ACAPELLA_NO_AUDIO") == "1":
        return False                      # tests and headless runs never start the server
    if preference == ENGINE_CLASSIC:
        return False
    return server_available()


def _db(value: float) -> float:
    return float(10.0 ** (float(value) / 20.0))


# ----------------------------------------------------------------------------
# Connection
# ----------------------------------------------------------------------------

def _default_command() -> list[str]:
    command = [str(server_exe()), "--app", "--port", "0", "--parent", str(os.getpid())]
    dumps = diagnostics.prepare_engine_dumps()
    if dumps is not None:
        # The engine writes a minidump here if it crashes (engine/server/CrashDump.cpp). An engine
        # built before that ignores the flag.
        command += ["--dump-dir", str(dumps)]
    return command


class Connection:
    """One server process and its socket.

    ``command`` overrides the executable (tests run a fake server written in
    Python). Replies are matched to requests by id; lines with an ``event`` key are
    handed to ``on_event`` on the reader thread.
    """

    def __init__(self, command: list[str] | None = None,
                 on_event: Callable[[dict], None] | None = None,
                 on_lost: Callable[[str], None] | None = None) -> None:
        self.command = command or _default_command()
        self.on_event = on_event
        self.on_lost = on_lost
        self.proc: subprocess.Popen | None = None
        self.sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, list]] = {}
        #: Requests waiting for their answer: id -> (command, when it was sent).
        self._in_flight: dict[int, tuple[str, float]] = {}
        self._pending_lock = threading.Lock()
        self._next_id = 0
        self._reader: threading.Thread | None = None
        self._closing = False
        self.port = 0
        #: The engine's last lines of output, for the log when it stops.
        self.recent_output: collections.deque[str] = collections.deque(maxlen=40)

    @property
    def alive(self) -> bool:
        proc = self.proc                  # close() on another thread sets it to None
        return self.sock is not None and proc is not None and proc.poll() is None

    def start(self, timeout: float = START_TIMEOUT) -> None:
        if self.alive:
            return
        self._closing = False
        exe = Path(self.command[0])
        if (exe.suffix.lower() == ".exe" or exe.name == SERVER_NAME) and not exe.is_file():
            raise ServerUnavailable(f"the real-time engine is not built ({exe})")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=flags,
            )
        except OSError as exc:
            raise ServerUnavailable(f"the real-time engine could not start: {exc}") from exc
        port = self._read_ready(timeout)
        try:
            self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        except OSError as exc:
            self.kill()
            raise ServerUnavailable(f"could not connect to the real-time engine: {exc}") from exc
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(None)
        self.port = port
        self._reader = threading.Thread(target=self._read_loop, name="acapella-engine-reader", daemon=True)
        self._reader.start()

    def _read_ready(self, timeout: float) -> int:
        """The server prints ``READY port=N`` once it listens."""
        assert self.proc is not None and self.proc.stdout is not None
        found: queue.Queue = queue.Queue()

        proc = self.proc

        def keep(raw: bytes) -> str:
            line = raw.decode(errors="replace").rstrip()
            if line:
                self.recent_output.append(line)
                diagnostics.engine_line(line)         # engine.log in the logs folder
            return line

        def scan() -> None:
            for raw in iter(proc.stdout.readline, b""):
                line = keep(raw).strip()
                if line.startswith("READY port="):
                    found.put(int(line.split("=", 1)[1]))
                    break
            else:
                found.put(None)
            # Keep draining, into engine.log, so a chatty server never blocks on a full pipe.
            for raw in iter(proc.stdout.readline, b""):
                keep(raw)

        threading.Thread(target=scan, name="acapella-engine-stdout", daemon=True).start()
        try:
            port = found.get(timeout=timeout)
        except queue.Empty:
            port = None
        if not port:
            code = self.proc.poll() if self.proc is not None else None
            self.kill()
            diagnostics.log.error("The engine did not start: %s; its last output:\n%s",
                                  diagnostics.describe_exit_code(code) if code is not None else "no answer",
                                  "\n".join(self.recent_output) or "(none)")
            raise ServerUnavailable("the real-time engine did not start in time")
        diagnostics.log.info("Engine started (pid %s, port %s)", self.proc.pid if self.proc else "?", port)
        return port

    def _read_loop(self) -> None:
        buf = b""
        sock = self.sock
        reason = "connection closed"
        try:
            while sock is not None:
                chunk = sock.recv(1 << 16)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if "event" in msg:
                        if self.on_event is not None:
                            try:
                                self.on_event(msg)
                            except Exception:  # noqa: BLE001 - a listener must not kill the reader
                                pass
                        continue
                    with self._pending_lock:
                        waiter = self._pending.pop(msg.get("req"), None)
                    if waiter is not None:
                        waiter[1].append(msg)
                        waiter[0].set()
        except OSError as exc:
            reason = str(exc)
        # Wake everyone still waiting.
        with self._pending_lock:
            pending, self._pending = self._pending, {}
        for event, box in pending.values():
            box.append({"ok": False, "error": "the real-time engine stopped responding"})
            event.set()
        if not self._closing:
            reason = self._explain_loss(reason)
        if not self._closing and self.on_lost is not None:
            self.on_lost(reason)

    def _explain_loss(self, reason: str) -> str:
        """The engine went away: log why (its exit code says if it crashed) and what it said last."""
        proc = self.proc
        code = None
        if proc is not None:
            try:
                code = proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001 - still running: the socket broke on its own
                code = None
        how = diagnostics.describe_exit_code(code) if code is not None else "still running"
        diagnostics.log.error("Lost the real-time engine: %s; the engine %s. Its last output:\n%s",
                              reason, how, "\n".join(self.recent_output) or "(none)")
        return f"{reason}; the engine {how}" if code not in (None, 0) else reason

    #: Commands that load a plug-in, which can take the server seconds; it answers nothing meanwhile.
    SLOW_COMMANDS = frozenset({"instrument_render", "plugin_window"})
    #: Any other request unanswered for this long means the server is busy.
    BUSY_AFTER = 0.15

    @property
    def busy(self) -> bool:
        """Is the server in the middle of something slow (so a call now would have to wait)?"""
        now = time.monotonic()
        with self._pending_lock:
            return any(cmd in self.SLOW_COMMANDS or now - sent > self.BUSY_AFTER
                       for cmd, sent in self._in_flight.values())

    def call(self, cmd: str, timeout: float = CALL_TIMEOUT, **kw: Any) -> dict:
        # One read of the socket: close() on another thread sets it to None.
        sock = self.sock
        if sock is None:
            raise ServerUnavailable("the real-time engine is not running")
        with self._pending_lock:
            self._next_id += 1
            rid = self._next_id
            event, box = threading.Event(), []
            self._pending[rid] = (event, box)
            self._in_flight[rid] = (cmd, time.monotonic())
        try:
            return self._exchange(sock, rid, event, box, cmd, timeout, kw)
        finally:
            with self._pending_lock:
                self._in_flight.pop(rid, None)

    def _exchange(self, sock, rid: int, event: threading.Event, box: list, cmd: str,
                  timeout: float, kw: dict) -> dict:
        payload = (json.dumps({"req": rid, "cmd": cmd, **kw}, default=_jsonable) + "\n").encode()
        t0 = time.perf_counter()
        try:
            with self._send_lock:
                sock.sendall(payload)
        except OSError as exc:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise ServerUnavailable(f"the real-time engine is gone: {exc}") from exc
        if not event.wait(timeout):
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise EngineError(f"the real-time engine did not answer '{cmd}' within {timeout:.0f} s")
        reply = box[0]
        reply["rtt_ms"] = (time.perf_counter() - t0) * 1000.0
        if not reply.get("ok", False):
            raise EngineError(f"{cmd}: {reply.get('error', 'failed')}")
        return reply

    def close(self) -> None:
        self._closing = True
        sock = self.sock
        if sock is not None:
            try:
                self.call("quit", timeout=2.0)
            except Exception:  # noqa: BLE001 - it may already be gone
                pass
            try:
                sock.close()
            except OSError:
                pass
        self.sock = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.kill()
        self.proc = None

    def kill(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


# ----------------------------------------------------------------------------
# Scene sync
# ----------------------------------------------------------------------------
def chain_json(chain) -> dict:
    """An :class:`FxChain` in the shape the server's StrataChain reads."""
    return {
        "bypassed": bool(chain.bypassed),
        "input_gain_db": float(chain.input_gain_db),
        "output_gain_db": float(chain.output_gain_db),
        "slots": [
            {
                "id": s.id, "kind": s.kind, "name": s.name, "enabled": bool(s.enabled),
                "wet": float(s.wet), "params": dict(s.params),
                "plugin_path": s.plugin_path, "plugin_state": s.plugin_state,
            }
            for s in chain.slots
        ],
    }


@dataclass
class _OwnerState:
    kind: str
    name: str = ""
    gain: float | None = None
    pan: float | None = None
    mute: bool | None = None
    output: str | None = None
    chain: str = ""
    automation: str = ""
    dry_key: str = ""
    stem: str = ""
    sends: str = ""
    key: str = ""                 # the part keying this owner's sidechain
    live: str = ""                # an instrument track played live: its notes' digest


@dataclass
class SyncReport:
    commands: int = 0
    stems_written: int = 0
    focus_patches: int = 0
    warnings: list[str] = field(default_factory=list)


GUIDE_ID = "__guide__"


class SceneSync:
    """Keeps the server's Edit equal to the project, sending only what changed.

    :meth:`sync_mix` is cheap (a few small messages) and is run straight from the
    GUI thread on every edit. :meth:`sync_stems` renders and writes dry stems and
    belongs on a worker thread.
    """

    def __init__(self, call: Callable[..., dict], renderer, stem_dir: Path) -> None:
        self.call = call
        self.renderer = renderer
        self.stem_dir = Path(stem_dir)
        self.owners: dict[str, _OwnerState] = {}
        self.master_gain: float | None = None
        self.master_chain = ""
        self.guide_key = ""
        self._lock = threading.RLock()
        self.warnings: list[str] = []
        #: The plug-ins the server has loaded, as :meth:`plugins_wanted` names them.
        self.plugins_loaded: set[tuple[str, str, str]] = set()
        #: True while exporting: Renderer.render(for_export=True) has no guide, so
        #: the recordings are not crossfaded against it either.
        self.export_mode = False

    @property
    def project(self):
        return self.renderer.project

    def reset(self) -> None:
        with self._lock:
            self.call("scene_reset")
            self.owners.clear()
            self.master_gain = None
            self.master_chain = ""
            self.guide_key = ""
            self.plugins_loaded = set()

    def plugins_wanted(self) -> set[tuple[str, str, str]]:
        """Every plug-in the song plays through: (its track or bus, its slot, its file)."""
        project = self.project
        # A frozen track plays its file: nothing of its own is loaded.
        tracks = [t for t in project.tracks if not getattr(t, "frozen_file", "")]
        wanted = set()
        for oid, chain in [("master", project.master.fx), *((o.id, o.fx) for o in (*project.buses, *tracks))]:
            wanted |= {(oid, s.id, s.plugin_path) for s in chain.slots if s.plugin_path}
        for track in tracks:
            if self.plays_live(track) and track.instrument.plugin_path:
                wanted.add((track.id, track.instrument.id, track.instrument.plugin_path))
        return wanted

    def _send(self, report: SyncReport, cmd: str, **kw) -> dict:
        report.commands += 1
        reply = self.call(cmd, **kw)
        if reply.get("warning"):
            report.warnings.append(str(reply["warning"]))
        return reply

    # -- the mix ----------------------------------------------------------
    def track_gain(self, track) -> float:
        """Fader x the rehearsal level, as Renderer._contribution has it.

        The MIDI/recording crossfade is applied in the stem (the guide carries
        its own half), so only the recording half's factor is here.
        """
        project = self.project
        settings = project.settings
        gain = _db(track.gain_db)
        part = project.part_for_track(track)
        guide_on = bool(settings.guide_tones_enabled and track.guide_enabled
                        and part is not None and part.notes and not self.export_mode)
        if guide_on:
            from ..dsp.render import crossfade
            gain *= crossfade(track.source_blend)[0]
        any_armed = any(t.armed for t in project.tracks)
        if any_armed and not track.armed:
            gain *= float(np.clip(getattr(settings, "others_level", 1.0), 0.0, 1.0))
        return gain

    def sends(self, track) -> list[dict]:
        """A part's live sends, pre-fader ones first (the order they sit in on the
        server). A muted part sends nothing, as in Renderer.render."""
        project = self.project
        if not project.audible(track):
            return []
        tm = project.score.tempo_map
        out = []
        for s in getattr(track, "sends", None) or []:
            if not (s.enabled and project.bus_by_id(s.target) is not None):
                continue
            entry = {"bus": s.target, "gain": _db(s.level_db), "pre": bool(s.pre_fader)}
            moving = sorted((track.automation or {}).get(f"send:{s.target}") or [], key=lambda p: p.beat)
            if moving:
                # Its level follows the lane (dB): Tracktion's own curve on the send.
                entry["automation"] = [[round(tm.beat_to_time(p.beat), 6), float(p.value)] for p in moving]
            out.append(entry)
        return sorted(out, key=lambda s: not s["pre"])

    def automation(self, track) -> dict[str, list]:
        """Volume/pan lanes as (seconds, value), on the renderer's own frame grid."""
        tm = self.project.score.tempo_map
        sr = float(self.renderer.sample_rate)
        lanes = {}
        for name in ("volume", "pan"):
            pts = sorted((track.automation or {}).get(name) or [], key=lambda p: p.beat)
            lanes[name] = [[round(tm.beat_to_time(p.beat) * sr) / sr, float(p.value)] for p in pts]
        # Effect and plug-in parameters: evaluated by the track's chain stage each block.
        inst_id = getattr(getattr(track, "instrument", None), "id", "") or f"inst-{track.id}"
        params = []
        for key, points in sorted((track.automation or {}).items()):
            pts = sorted(points or [], key=lambda p: p.beat)
            if not pts:
                continue
            seconds = [[round(tm.beat_to_time(p.beat), 6), float(p.value)] for p in pts]
            if key.startswith("fx:") and key.count(":") == 3:
                _fx, slot, _effect, param = key.split(":")
                params.append({"slot": slot, "key": param, "index": -1, "points": seconds})
            elif key.startswith("plugin:") and key.count(":") == 2:
                _p, instance, index = key.split(":")
                slot = "@instrument" if instance == inst_id else instance
                params.append({"slot": slot, "key": "", "index": int(index), "points": seconds})
        if params:
            lanes["params"] = params
        return lanes

    def sync_mix(self) -> SyncReport:
        report = SyncReport()
        with self._lock:
            project = self.project
            wanted: dict[str, tuple[str, Any]] = {}
            for bus in project.buses:
                wanted[bus.id] = ("bus", bus)
            for track in project.tracks:
                wanted[track.id] = ("track", track)

            for oid in [o for o in self.owners if o not in wanted and o != GUIDE_ID]:
                self._send(report, "owner_remove", id=oid)
                del self.owners[oid]
            # Buses first so a track can be routed into one the moment it exists.
            for oid, (kind, obj) in sorted(wanted.items(), key=lambda kv: kv[1][0] != "bus"):
                if oid not in self.owners:
                    # A part is two stages on the server (effects, then fader) so
                    # a pre-fader send has somewhere to sit.
                    extra = {"split": True} if kind == "track" else {}
                    self._send(report, "owner_add", id=oid, kind=kind, name=obj.name, **extra)
                    self.owners[oid] = _OwnerState(kind=kind, name=obj.name)

            for oid, (kind, obj) in wanted.items():
                st = self.owners[oid]
                if kind == "track":
                    gain, pan = self.track_gain(obj), float(obj.pan)
                    mute = not project.audible(obj)
                    out = obj.output if project.bus_by_id(obj.output) else "master"
                else:
                    gain, pan = _db(obj.gain_db), float(obj.pan)
                    mute = bool(obj.mute)
                    out = obj.output if project.bus_by_id(obj.output) and obj.output != obj.id else "master"
                change: dict[str, Any] = {}
                if st.gain is None or abs(st.gain - gain) > 1e-9:
                    change["gain"] = gain
                if st.pan is None or abs(st.pan - pan) > 1e-9:
                    change["pan"] = pan
                if st.mute != mute:
                    change["mute"] = mute
                if st.output != out:
                    change["output"] = out
                if st.name != obj.name:
                    change["name"] = obj.name
                if kind == "track" and getattr(obj, "kind", "voice") == "instrument" and st.chain == "":
                    change["mono_sum"] = True
                if change:
                    self._send(report, "owner_set", id=oid, **change)
                    st.gain, st.pan, st.mute, st.output, st.name = gain, pan, mute, out, obj.name

                frozen = kind == "track" and bool(getattr(obj, "frozen_file", ""))
                if frozen:
                    from ..core.model import FxChain

                    cj = chain_json(FxChain())   # frozen: its effects are in its audio
                else:
                    cj = chain_json(obj.fx)
                fp = json.dumps(cj, sort_keys=True, default=str)
                if fp != st.chain:
                    self._send(report, "chain", id=oid, chain=cj)
                    st.chain = fp
                source = self.renderer.key_source(obj.fx, oid)
                if source != st.key:
                    self._send(report, "sidechain", id=oid, source=source)
                    st.key = source
                if kind == "track":
                    sends = self.sends(obj)
                    sfp = json.dumps(sends)
                    if sfp != st.sends:
                        self._send(report, "sends", id=oid, sends=sends)
                        st.sends = sfp
                    lanes = self.automation(obj)
                    afp = json.dumps(lanes)
                    if afp != st.automation:
                        self._send(report, "automation", id=oid, **lanes)
                        st.automation = afp

            master_gain = _db(project.master.gain_db)
            if self.master_gain is None or abs(self.master_gain - master_gain) > 1e-9:
                self._send(report, "master", gain=master_gain)
                self.master_gain = master_gain
            cj = chain_json(project.master.fx)
            fp = json.dumps(cj, sort_keys=True, default=str)
            if fp != self.master_chain:
                self._send(report, "chain", id="master", chain=cj)
                self.master_chain = fp
        self.warnings = report.warnings
        return report

    # -- the stems --------------------------------------------------------
    def sync_stems(self, progress: Callable[[float, str], None] | None = None,
                   focus: tuple[int, int] | None = None) -> SyncReport:
        """Render and send every part whose audio before its effects changed.

        ``focus`` = (start_frame, length): the stretch being listened to. A changed
        part is first rendered there only and spliced into the stem the server
        already has, so the edit is heard at once -- a pitch-correction change on a
        four-minute part takes ~0.1 s for 8 s of it against ~40 s for all of it.
        The whole part follows and replaces the patch, as the classic engine's
        focus-first render does.
        """
        report = self.sync_mix()
        renderer = self.renderer
        project = self.project
        self.stem_dir.mkdir(parents=True, exist_ok=True)
        renderer.prefetch_analyses(progress)
        tracks = list(project.tracks)
        if focus is not None:
            self._patch_focus(tracks, focus, report, progress)
        self.sync_live(report)
        for i, track in enumerate(tracks):
            st = self.owners.get(track.id)
            if st is None:
                continue
            if st.live:
                continue                       # played live from its notes: no stem
            frozen = getattr(track, "frozen_file", "")
            if frozen and self.renderer.session.folder is not None and (self.renderer.session.audio_dir / frozen).exists():
                # Frozen: the file it was frozen to is its stem (after its effects); no
                # instrument, no chain run for it. Unfreezing renders it again.
                key = "frozen:" + frozen
                if key != st.dry_key:
                    path = str(self.renderer.session.audio_dir / frozen)
                    self._send(report, "stem", id=track.id, file=path)
                    st.dry_key, st.stem = key, path
                continue
            key = renderer.dry_key(track)
            if key == st.dry_key:
                continue
            if progress:
                progress(i / max(1, len(tracks)), f"preparing {track.name}")
            dry = renderer.track_dry(track)
            path = ""
            if dry is not None:
                path = str(self._write(f"{track.id}-{_short(key)}", dry[:, None]))
                report.stems_written += 1
            self._send(report, "stem", id=track.id, file=path)
            st.dry_key, st.stem = key, path
        self._sync_guide(report)
        self._prune()
        return report

    # -- instrument tracks played live -----------------------------------------
    def plays_live(self, track) -> bool:
        """An instrument track whose notes the server plays itself (an edit is heard at
        once, no render). Not when a note carries MPE expression (that is rendered:
        see Renderer.midi_events) -- the live clip holds plain notes."""
        if getattr(track, "frozen_file", ""):
            return False                       # frozen: its audio file plays, no instrument
        return getattr(track, "kind", "voice") == "instrument"

    def sync_live(self, report: SyncReport | None = None) -> SyncReport:
        """Send every live instrument track whose notes or instrument changed; switch a
        track between live and rendered when it changes kind. Cheap: run on every edit."""
        report = report or SyncReport()
        with self._lock:                       # the GUI (each edit) and the render thread both call it
            wanted = self.plugins_wanted()
            self._sync_live(report)
            self.plugins_loaded = wanted       # sync_mix sent the effects, this the instruments
            return report

    def _sync_live(self, report: SyncReport) -> SyncReport:
        try:
            self._sync_guide_live(report)            # written vocal notes: heard at once too
        except EngineError as exc:
            report.warnings.append(str(exc))
        tm = self.project.score.tempo_map
        for track in list(self.project.tracks):
            st = self.owners.get(track.id)
            if st is None:
                continue
            if not self.plays_live(track):
                if st.live:
                    self._send(report, "live_notes", id=track.id, clear=True)
                    st.live = ""
                    st.dry_key = ""            # its stem renders again
                continue
            notes = self.renderer.instrument_notes(track)
            inst = track.instrument
            payload = [[int(n.pitch), round(float(tm.beat_to_time(n.start_beat)), 6),
                        round(float(tm.beat_to_time(n.end_beat)), 6),
                        max(1, min(127, int(getattr(n, "velocity", 96) or 96)))] for n in notes]
            instrument = {"kind": inst.kind, "preset": inst.preset, "plugin_path": inst.plugin_path,
                          "plugin_state": inst.plugin_state or "", "instance": inst.id or f"inst-{track.id}"}
            if inst.kind == "sampler":
                # The built-in sampler: its keymap (files written once per sound and setting).
                instrument["sampler"] = self.renderer.sampler_server_keymap(inst) or {}
            extra: dict = {}
            if any(getattr(n, "expression", None) or getattr(n, "release_velocity", 64) != 64 for n in notes):
                # Its own glide, slide, press and lift: the exact timed MIDI (MPE when
                # the switch is on, else one channel with the bend merged in).
                from ..dsp.render import mpe_for

                use_mpe = mpe_for(track)
                extra = {"events": self.renderer.midi_events(inst, notes, use_mpe), "mpe": bool(use_mpe)}
            digest = json.dumps([payload, instrument, extra], sort_keys=True)
            if digest == st.live:
                continue
            if st.stem:
                self._send(report, "stem", id=track.id, file="")      # the rendered stem goes
                st.stem = ""
            self._send(report, "live_notes", id=track.id, instrument=instrument, notes=payload, **extra)
            st.live = digest
        return report

    def _patch_focus(self, tracks, focus: tuple[int, int], report: SyncReport, progress) -> None:
        import soundfile as sf

        start, length = int(max(0, focus[0])), int(max(0, focus[1]))
        if length <= 0:
            return
        renderer = self.renderer
        for track in tracks:
            st = self.owners.get(track.id)
            if st is None or not st.stem or not Path(st.stem).is_file():
                continue                       # nothing to patch: the full render comes next
            key = renderer.dry_key(track)
            if key == st.dry_key:
                continue
            if progress:
                progress(0.05, f"previewing {track.name}")
            part = renderer._track_dry(track, start, length)
            old, _ = sf.read(st.stem, dtype="float32", always_2d=True)
            full = max(renderer.full_length(), start + length)
            audio = np.zeros(full, dtype=np.float32)
            audio[: min(full, len(old))] = old[:full, 0]
            audio = splice(audio, start, None if part is None else part[:length], renderer.sample_rate,
                           length=length)
            path = self._write(f"{track.id}-{_short(key)}-focus", audio[:, None])
            self._send(report, "stem", id=track.id, file=str(path))
            st.stem = str(path)                # dry_key left stale: the full render still runs
            report.focus_patches += 1

    def _sync_guide(self, report: SyncReport) -> None:
        """The MIDI guide tones, mixed into the master before its chain, as the renderer
        does -- played live by the server from their notes (StrataGuidePlugin), so a
        written note's edit is heard at once. A server without it gets a rendered stem."""
        if self._sync_guide_live(report):
            return
        renderer = self.renderer
        project = self.project
        if not project.settings.guide_tones_enabled:
            key, audio = "off", None
        else:
            tracks = [t for t in project.tracks if project.audible(t)]
            key = renderer._guide_key(tracks, 0, renderer.full_length())
            audio = None
            if key != self.guide_key:
                audio = renderer._guide_tones(0, renderer.full_length(), tracks)
                if audio is not None and not np.any(audio):
                    audio = None
        if key == self.guide_key:
            return
        if audio is None and GUIDE_ID not in self.owners:
            self.guide_key = key              # nothing to play and nothing to take away
            return
        if GUIDE_ID not in self.owners:
            self._send(report, "owner_add", id=GUIDE_ID, kind="bus", name="Guide")
            self.owners[GUIDE_ID] = _OwnerState(kind="bus", name="Guide", output="master")
        path = str(self._write(f"guide-{_short(key)}", audio)) if audio is not None else ""
        self._send(report, "stem", id=GUIDE_ID, file=path)
        self.owners[GUIDE_ID].stem = path
        self.guide_key = key

    #: False once the server has said it cannot play the guide live (an older build).
    guide_live_ok = True

    def _sync_guide_live(self, report: SyncReport) -> bool:
        if not self.guide_live_ok:
            return False
        project = self.project
        notes: list = []
        if project.settings.guide_tones_enabled:
            notes = self.renderer.guide_note_list([t for t in project.tracks if project.audible(t)])
        key = "live:" + json.dumps(notes)
        if key == self.guide_key:
            return True
        if not notes and GUIDE_ID not in self.owners:
            self.guide_key = key
            return True
        if GUIDE_ID not in self.owners:
            self._send(report, "owner_add", id=GUIDE_ID, kind="bus", name="Guide")
            self.owners[GUIDE_ID] = _OwnerState(kind="bus", name="Guide", output="master")
        try:
            self.call("guide_notes", id=GUIDE_ID, notes=notes)
        except EngineError as exc:
            if "unknown" in str(exc).lower():
                self.guide_live_ok = False        # render it instead
                return False
            raise
        report.commands += 1
        if self.owners[GUIDE_ID].stem:
            self._send(report, "stem", id=GUIDE_ID, file="")   # the rendered guide goes
            self.owners[GUIDE_ID].stem = ""
        self.guide_key = key
        return True

    INTERNAL = (GUIDE_ID, "__click__", "__input__")

    def mute_internal(self, mute: bool) -> None:
        """Silence the guide, click and input tracks for an export (Acapella Studio never
        exports them), or give them back their playback state."""
        for oid in self.INTERNAL:
            try:
                if mute:
                    self.call("owner_set", id=oid, mute=True)
                elif oid == GUIDE_ID and oid in self.owners:
                    self.call("owner_set", id=oid, mute=False)
            except EngineError:
                pass                      # not present on the server

    def _write(self, name: str, audio: np.ndarray) -> Path:
        import soundfile as sf

        path = self.stem_dir / f"{name}.wav"
        if not path.exists():
            tmp = path.with_suffix(".tmp.wav")
            sf.write(str(tmp), np.asarray(audio, dtype=np.float32), int(self.renderer.sample_rate),
                     subtype="FLOAT")
            os.replace(tmp, path)
        return path

    #: A stem the scene no longer uses is deleted only after this long: the server's
    #: playback graph swaps to a new clip asynchronously and may still be reading
    #: the old file (Windows lets a reader that shares delete keep going, then fail).
    PRUNE_AFTER_SECONDS = 30.0

    def _prune(self) -> None:
        """Delete stem files nothing has referred to for a while."""
        keep = {Path(o.stem).name for o in self.owners.values() if o.stem}
        now = time.monotonic()
        released = getattr(self, "_released", {})
        self._released = released
        for f in self.stem_dir.glob("*.wav"):
            if f.name in keep:
                released.pop(f.name, None)
                continue
            since = released.setdefault(f.name, now)
            if now - since >= self.PRUNE_AFTER_SECONDS:
                try:
                    f.unlink()
                    released.pop(f.name, None)
                except OSError:
                    pass                  # still open; next time


#: The seams of a live preview patch are crossfaded over this long. Laid in
#: hard, the freshly rendered stretch met the old stem with a step in the
#: waveform at both ends -- 7 clicks at 6 seams, measured on a ChoirSet soprano.
SPLICE_XFADE_S = 0.012


def splice(stem: np.ndarray, start: int, part, sample_rate: int, length: int | None = None) -> np.ndarray:
    """``stem`` with ``part`` laid over it from ``start``, crossfaded at both seams.

    The fades sit inside the patch: the old audio fades out as the new fades in
    over the first ``SPLICE_XFADE_S`` of it, and back over the last. Mono.
    """
    out = np.array(stem, dtype=np.float32, copy=True)
    n = int(length if length is not None else (0 if part is None else len(part)))
    start = max(0, int(start))
    end = min(out.size, start + n)
    if end <= start:
        return out
    new = np.zeros(end - start, dtype=np.float32)
    if part is not None:
        got = np.asarray(part, dtype=np.float32).reshape(-1)[: end - start]
        new[: got.size] = got
    k = min((end - start) // 2, max(1, int(SPLICE_XFADE_S * sample_rate)))
    w = np.ones(end - start, dtype=np.float32)
    if k > 1:
        ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
        if start > 0:
            w[:k] = ramp
        if end < out.size:
            w[-k:] = np.minimum(w[-k:], ramp[::-1])
    out[start:end] = out[start:end] * (1.0 - w) + new * w
    return out


def _short(key: str) -> str:
    import hashlib

    return hashlib.sha1(key.encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------
# Meters
# ----------------------------------------------------------------------------
class LiveLevels:
    """Stands in for :class:`RenderResult` where the UI asks for meter levels.

    The mixer and the track headers call ``level_at(key, frame)``; here the answer
    is the server's latest pushed peak for that track/bus (or ``"master"``),
    linear, decaying between pushes so a meter falls instead of freezing.
    """

    DECAY_PER_SECOND = 20.0   # dB

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self.start_frame = 0
        self.audio = np.zeros((0, 2), dtype=np.float32)
        self.envelopes: dict[str, np.ndarray] = {}
        self.warnings: list[str] = []
        self.stems: dict[str, np.ndarray] = {}
        self._peaks: dict[str, tuple[float, float]] = {}   # key -> (dB, when)
        self._lock = threading.Lock()

    @property
    def duration(self) -> float:
        return 0.0

    def update(self, meters: dict[str, float], master_db: float | None) -> None:
        now = time.monotonic()
        with self._lock:
            items = list(meters.items())
            if master_db is not None:
                items.append(("master", master_db))
            for key, db in items:
                # Peak hold with a steady fall, like a meter: a click shorter than
                # one push interval still shows, then drops away.
                held = self._decayed(self._peaks.get(key), now)
                self._peaks[key] = (max(float(db), held), now)

    def _decayed(self, entry, now: float) -> float:
        if entry is None:
            return -120.0
        db, when = entry
        return db - self.DECAY_PER_SECOND * max(0.0, now - when)

    def level_at(self, key: str, frame: int = 0) -> float:
        with self._lock:
            entry = self._peaks.get(key)
        if entry is None:
            return 0.0
        db = self._decayed(entry, time.monotonic())
        if db <= -100.0:
            return 0.0
        return float(10.0 ** (db / 20.0))


# ----------------------------------------------------------------------------
# The engine
# ----------------------------------------------------------------------------
#: PortAudio host API -> JUCE device type.
_HOST_TYPES = {
    "Windows WASAPI": ("Windows Audio (Exclusive Mode)", "Windows Audio"),
    "ASIO": ("ASIO", "ASIO"),
    "Windows DirectSound": ("DirectSound", "DirectSound"),
    "MME": ("DirectSound", "DirectSound"),
    "Windows WDM-KS": ("Windows Audio", "Windows Audio"),
}


def juce_device(info, exclusive: bool) -> tuple[str, str]:
    """(JUCE device type, device name) for a PortAudio :class:`DeviceInfo`."""
    excl, shared = _HOST_TYPES.get(getattr(info, "host_api", ""), ("Windows Audio", "Windows Audio"))
    return (excl if exclusive else shared), info.name


def _best_name(wanted: str, names: list[str]) -> str:
    """MME truncates names to 31 characters; JUCE does not. Match generously."""
    if wanted in names:
        return wanted
    low = wanted.lower()
    for n in names:
        if n.lower().startswith(low) or low.startswith(n.lower()):
            return n
    for n in names:
        if low[:20] and low[:20] in n.lower():
            return n
    return wanted


class EngineClient(AudioEngine):
    """:class:`AudioEngine`, with the mixing done by the real-time server.

    The Studio keeps calling the same methods. What changes underneath:

    * ``set_mix``/``patch_mix`` only note the length -- there is no rendered mix;
      :class:`SceneSync` keeps the server's tracks up to date instead;
    * the transport, the device, previews and (in a later stage) recording go to
      the server; position and meters come back on the pushed status stream.
    """

    realtime = True

    def __init__(self, sample_rate: int = 48000, block_size: int = 256,
                 connection_factory: Callable[..., Connection] | None = None) -> None:
        self.conn = None
        self._device_open = False
        self._opened_at = 0.0
        self._xrun_base: int | None = None
        self.capture_glitches = 0
        self.underruns = 0
        #: Called (on the reader thread) with every {"event": "midi", ...} message.
        self.midi_listeners: list[Callable[[dict], None]] = []
        #: Called (on the reader thread) when a plug-in window closes: {"track", "state"}.
        self.plugin_state_listeners: list[Callable[[dict], None]] = []
        super().__init__(sample_rate, block_size)
        self._rec_path = None
        self._rec_peaks = []
        self._connection_factory = connection_factory or Connection
        self.conn: Connection | None = None
        self.levels = LiveLevels(sample_rate)
        self._remote_playing = False
        self._remote_pos = 0.0
        self._remote_at = 0.0
        self._local_stop = True
        self._mix_frames = 0
        self._device_open = False
        self.device_type = ""
        self.cpu = 0.0
        self.server_xruns = 0
        self._was_playing_remote = False
        self._input_info = None
        self._output_info = None
        self.on_lost: Callable[[str], None] | None = None
        self.on_reconnect: Callable[[], None] | None = None
        self.lost_reason = ""
        self._reconnecting = False
        self._reconnect_thread: threading.Thread | None = None
        #: Held while a server is being started (see ensure_server).
        self._server_lock = threading.Lock()
        #: Why the audio device is not running, or "" while it is (see _device_health).
        self.device_problem = ""
        self._advancing = False
        self._prev_remote = (0.0, 0.0)          # (position, when) of the push before
        self._starts: list[tuple[float, int]] = []

    #: The device counts as stopped once its last callback is this old.
    STALL_MS = 600.0
    #: This many (re)starts of the device within RESTART_WINDOW seconds is a reopen storm.
    RESTART_STORM = 3
    RESTART_WINDOW = 10.0
    #: The playhead is never drawn further ahead of the server's last report than this.
    MAX_EXTRAPOLATION = 0.12

    def _device_health(self, msg: dict) -> str:
        """Is the device really running? "" if so, else a short reason, in words."""
        if "device_running" not in msg:
            return ""                               # an older server: nothing to go on
        now = time.monotonic()
        name = str(msg.get("device_name") or self.last_status or "the audio device")
        error = str(msg.get("device_error") or "").strip()
        starts = int(msg.get("device_starts", 0) or 0)
        if not self._starts or self._starts[-1][1] != starts:
            self._starts.append((now, starts))
        self._starts = [(t, n) for t, n in self._starts if now - t <= self.RESTART_WINDOW]
        restarts = self._starts[-1][1] - self._starts[0][1] if len(self._starts) > 1 else 0
        if not msg.get("device_open", True):
            return f"{name} is closed" + (f" ({error})" if error else "")
        if restarts >= self.RESTART_STORM:
            return (f"{name} keeps restarting ({restarts} times in {int(self.RESTART_WINDOW)} s)"
                    + (f": {error}" if error else "") + " -- its driver is resetting it")
        settled = now - self._opened_at > 1.5
        age = float(msg.get("callback_age_ms", -1.0))
        if settled and (not msg.get("device_running") or age < 0 or age > self.STALL_MS):
            return f"{name} has stopped sending audio" + (f" ({error})" if error else "")
        return ""

    # -- process ----------------------------------------------------------
    def ensure_server(self) -> Connection:
        conn = self.conn
        if conn is not None and conn.alive:
            return conn
        # One starter at a time: the GUI (play, record) and the reconnect thread
        # both get here, and two servers fighting over the device was the result.
        with self._server_lock:
            conn = self.conn
            if conn is not None and conn.alive:
                return conn                       # the other caller just started it
            conn = self._connection_factory(on_event=self._on_event, on_lost=self._on_lost)
            conn.start()
            try:
                conn.call("subscribe", on=True)
            except BaseException:
                conn.kill()                       # not left running, holding the device
                raise
            self.conn = conn
            return conn

    def call(self, cmd: str, **kw) -> dict:
        if self._reconnecting and threading.current_thread() is not self._reconnect_thread:
            conn = self.conn
            if conn is None or not conn.alive:
                # The reconnect thread is bringing the server back; starting a
                # second one from here is what orphaned a server on the device.
                raise ServerUnavailable(
                    "the real-time engine is restarting; try again in a moment")
        return self.ensure_server().call(cmd, **kw)

    def _on_event(self, msg: dict) -> None:
        if msg.get("event") == "plugin_state":
            for fn in list(self.plugin_state_listeners):
                try:
                    fn(msg)
                except Exception:  # noqa: BLE001
                    pass
            return
        if msg.get("event") == "midi":
            for fn in list(self.midi_listeners):
                try:
                    fn(msg)
                except Exception:  # noqa: BLE001
                    pass
            return
        if msg.get("event") == "input_tap":
            tap = self.input_tap
            if tap is not None:
                data = np.frombuffer(base64.b64decode(msg.get("data", "")), dtype=np.float32)
                if data.size:
                    tap.append(data.copy())
                    # The server pushes the tap every ~10 ms, straight from the audio callback's ring:
                    # the song position now is the newest sample's, near enough (see AudioEngine.tap_frame).
                    self.tap_frame = int(self.position)
            return
        if msg.get("event") != "status":
            return
        playing = bool(msg.get("playing"))
        position = float(msg.get("position", 0.0))
        if "clock" in msg:
            # (server clock, song position, playing): MIDI events carry the same clock,
            # so a played note's song time can be worked out (MPE expression capture).
            marks = getattr(self, "clock_marks", None)
            if marks is None:
                marks = self.clock_marks = []
            marks.append((float(msg["clock"]), position, bool(msg.get("playing", False))))
            if len(marks) > 4000:
                del marks[:1000]
        now = time.monotonic()
        # Only draw the playhead moving between pushes while the server's own
        # position really is moving: a transport that says "playing" over a
        # stopped device used to make the playhead creep forward and snap back.
        before, _when = self._prev_remote
        self._advancing = playing and position > before + 1e-4
        self._prev_remote = (position, now)
        self._remote_pos = position
        self._remote_at = now
        self.device_problem = self._device_health(msg)
        self.cpu = float(msg.get("cpu", 0.0))
        # Dropouts, counted the way the classic engine means them:
        #  * output underruns, timed on the server's audio thread;
        #  * input (capture) discontinuities that Windows flags -- JUCE's xrun
        #    count. Windows flags one as the stream starts, so the count is taken
        #    from a baseline captured once the device has settled.
        xr = int(msg.get("xruns", -1))
        if xr >= 0:
            if self._xrun_base is None and time.monotonic() - self._opened_at > 1.0:
                self._xrun_base = xr
            self.server_xruns = xr
        capture = max(0, self.server_xruns - self._xrun_base) if self._xrun_base is not None else 0
        self.capture_glitches = capture
        self.underruns = int(msg.get("underruns", 0))
        self.xruns = self.underruns + capture
        self.levels.update(msg.get("meters") or {}, msg.get("master_db"))
        meters = msg.get("meters") or {}
        inputs = [float(v) for k, v in meters.items() if k.startswith("__input__")]
        if inputs:
            peak = float(10.0 ** (max(inputs) / 20.0))
            self.input_peak = peak
            if peak >= 0.999:
                self.input_clipped = True
            if self._state is TransportState.RECORDING:
                self._rec_peaks.append(peak)
                self._rec_frames = int(max(0.0, (self._remote_pos - self._rec_start_frame / float(self.sample_rate)))
                                       * self.sample_rate)
        master = self.levels.level_at("master")
        self.output_peak[:] = master
        if self._was_playing_remote and not playing and self._state is not TransportState.STOPPED \
                and not self._local_stop and self._pending_start is None:
            # The server stopped by itself: stop_at, or the end of the song.
            self._state = TransportState.STOPPED
            self._stop_at = None
            if self.on_stop is not None:
                try:
                    self.on_stop()
                except Exception:  # noqa: BLE001
                    pass
        self._was_playing_remote = playing
        self._remote_playing = playing

    def _on_lost(self, reason: str) -> None:
        """The server died or the socket broke: say so, then bring it back."""
        self.lost_reason = reason
        self.stream_lost = True
        self._device_open = False
        self._state = TransportState.STOPPED
        if self.on_lost is not None:
            try:
                self.on_lost(reason)
            except Exception:  # noqa: BLE001
                pass
        if self._reconnecting:
            return
        self._reconnecting = True
        thread = threading.Thread(target=self._reconnect, name="acapella-engine-reconnect", daemon=True)
        self._reconnect_thread = thread
        thread.start()

    def _reconnect(self) -> None:
        try:
            for attempt in range(5):
                time.sleep(0.5 * (attempt + 1))
                try:
                    conn = self.conn
                    if conn is not None:
                        conn.kill()
                    self.conn = None
                    self.open(attempts=1)
                    self.stream_lost = False
                    if self.on_reconnect is not None:
                        self.on_reconnect()   # the Studio resends the whole scene
                    return
                except EngineError:
                    continue
        finally:
            self._reconnecting = False

    # -- device -----------------------------------------------------------
    def configure(self, input_device, output_device, *, sample_rate=None, block_size=None,
                  exclusive: bool = True, in_channels: int = 2) -> None:
        was_open = self.is_open
        if sample_rate:
            if int(sample_rate) != self.sample_rate:
                from . import click as click_mod

                self._accent_wave, self._beat_wave = click_mod.make_click_samples(int(sample_rate))
                self._click_len = max(len(self._accent_wave), len(self._beat_wave))
                self._click_dirty = True
            self.sample_rate = int(sample_rate)
            self.levels.sample_rate = self.sample_rate
        if block_size:
            self.block_size = int(block_size)
        self._input_info, self._output_info = input_device, output_device
        self._input_device, self._output_device = input_device, output_device
        self._exclusive = exclusive
        self._in_channels = (min(in_channels, input_device.max_input_channels) if input_device else 0)
        if was_open:
            self.open()

    @property
    def is_open(self) -> bool:
        conn = self.conn
        return self._device_open and conn is not None and conn.alive

    def open(self, attempts: int = 4, backoff: float = 0.3) -> None:
        conn = self.ensure_server()
        out = self._output_info
        if out is None:
            raise EngineError("no output device is configured")
        dtype, out_name = juce_device(out, self._exclusive)
        in_name = self._input_info.name if self._input_info is not None else ""
        devices = conn.call("devices").get("types", [])
        by_type = {d["type"]: d for d in devices}
        if dtype not in by_type:
            alt = "Windows Audio"
            if alt not in by_type:
                raise EngineError(f"the real-time engine has no '{dtype}' devices")
            dtype = alt
        entry = by_type[dtype]
        out_name = _best_name(out_name, entry.get("outputs", []))
        if in_name:
            in_name = _best_name(in_name, entry.get("inputs", []))
        last: Exception | None = None
        for i in range(max(1, attempts)):
            try:
                reply = conn.call("open", type=dtype, output=out_name, input=in_name,
                                  rate=int(self.sample_rate), block=int(self.block_size))
                dev = reply.get("device", {})
                self.device_type = dev.get("type", dtype)
                if dev.get("rate"):
                    self.sample_rate = int(round(float(dev["rate"])))
                if dev.get("block"):
                    self.block_size = int(dev["block"])
                self._device_open = True
                self.stream_lost = False
                self.device_problem = ""
                self._starts = []
                self._opened_at = time.monotonic()
                self._xrun_base = None
                self.last_status = f"{dev.get('name', out_name)} ({self.device_type})"
                return
            except EngineError as exc:
                last = exc
                time.sleep(backoff * (i + 1))
        raise EngineError(f"the real-time engine could not open {out_name}: {last}")

    def close(self) -> None:
        self._device_open = False
        self._state = TransportState.STOPPED
        conn = self.conn
        if conn is not None:
            conn.close()
        self.conn = None

    @property
    def stream_latency(self) -> tuple[float, float]:
        return (0.0, self.block_size / float(self.sample_rate or 48000))

    # -- material ---------------------------------------------------------
    def set_mix(self, mix: np.ndarray | None) -> None:
        self._mix_frames = 0 if mix is None else int(len(mix))

    def patch_mix(self, start_frame: int, block: np.ndarray) -> None:
        return None

    def set_length(self, frames: int) -> None:
        self._mix_frames = int(frames)

    @property
    def mix_frames(self) -> int:
        return self._mix_frames

    def preview(self, samples) -> None:
        audio = np.asarray(samples, dtype=np.float32)
        conn = self.conn                  # the reconnect thread can set it to None
        if audio.size == 0 or conn is None or not conn.alive:
            return
        if audio.ndim == 1:
            audio = audio[:, None]
        channels = int(min(2, audio.shape[1]))
        audio = np.ascontiguousarray(audio[:, :channels])
        try:
            if len(audio) > self.PREVIEW_INLINE_FRAMES and self._preview_file(conn, audio, channels):
                return
            data = base64.b64encode(audio.tobytes()).decode()
            conn.call("preview", data=data, channels=channels, rate=int(self.sample_rate))
        except EngineError:
            pass

    #: A longer preview (a whole imported track, a take) goes through a file: as text in the message
    #: a few minutes of audio held the window up for ten seconds.
    PREVIEW_INLINE_FRAMES = 5 * 48000

    def _preview_file(self, conn: Connection, audio: np.ndarray, channels: int) -> bool:
        """Play ``audio`` from a temporary raw file. False if the server is too old to read one."""
        import tempfile

        path = ""
        try:
            fd, path = tempfile.mkstemp(prefix="strata_preview_", suffix=".f32")
            with os.fdopen(fd, "wb") as f:
                f.write(audio.tobytes())
            reply = conn.call("preview", file=path, channels=channels, rate=int(self.sample_rate))
            return int(reply.get("frames", 0) or 0) > 0
        except OSError:                        # no room for the file: send it in the message
            return False
        finally:
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass

    def scrub(self, seconds: float | None, on: bool = True) -> bool:
        """Sound what is under the playhead while the ruler is dragged (the server
        loops ~80 ms there); ``on=False`` ends the drag. False without a server."""
        conn = self.conn
        if conn is None or not conn.alive or not self._device_open:
            return False
        kw: dict[str, Any] = {"on": bool(on)}
        if seconds is not None:
            kw["sec"] = max(0.0, float(seconds))
            self._remote_pos = kw["sec"]
            self._remote_at = time.monotonic()
        try:
            conn.call("scrub", **kw)
        except EngineError:
            return False
        return True

    def stop_preview(self) -> None:
        conn = self.conn
        if conn is not None and conn.alive:
            try:
                conn.call("preview_stop")
            except EngineError:
                pass

    # -- transport --------------------------------------------------------
    @property
    def state(self) -> TransportState:
        return self._state

    @property
    def position(self) -> int:
        pending = getattr(self, "_pending_start", None)
        if pending is not None:
            # The transport waits at 0 while a count-in that falls before the song
            # plays; the playhead counts up through it so the countdown shows.
            began, from_frame = pending["at"], pending["from_frame"]
            return int(from_frame + (time.monotonic() - began) * self.sample_rate)
        seconds = self._remote_pos
        if (self._state is not TransportState.STOPPED and self._remote_playing
                and self._advancing and not self.device_problem):
            seconds += min(self.MAX_EXTRAPOLATION, max(0.0, time.monotonic() - self._remote_at))
        return int(round(seconds * self.sample_rate))

    def seek(self, frame: int) -> None:
        if self._state is TransportState.RECORDING:
            return
        self._remote_pos = int(frame) / float(self.sample_rate)
        self._remote_at = time.monotonic()
        conn = self.conn
        if conn is not None and conn.alive:
            try:
                conn.call("seek", sec=self._remote_pos)
            except EngineError:
                pass

    def play(self, from_frame: int | None = None, stop_at: int | None = None) -> None:
        if self._state is TransportState.RECORDING:
            return
        self.keep_click_ahead(int(from_frame) if from_frame is not None else self.position)
        if (from_frame is not None and int(from_frame) < 0
                and self._count_in_audio(int(from_frame)) is not None):
            kw0: dict[str, Any] = {}
            if stop_at is not None:
                kw0["stop_at"] = int(stop_at) / float(self.sample_rate)
            self._stop_at = stop_at
            self._local_stop = False
            self._defer_start(int(from_frame), "play", kw0)
            self._state = TransportState.PLAYING
            self._was_playing_remote = True
            return
        kw: dict[str, Any] = {}
        if from_frame is not None:
            kw["sec"] = int(from_frame) / float(self.sample_rate)
            self._remote_pos = kw["sec"]
        if stop_at is not None:
            kw["stop_at"] = int(stop_at) / float(self.sample_rate)
        self._stop_at = stop_at
        self._local_stop = False
        self._remote_at = time.monotonic()
        self._prev_remote = (self._remote_pos - 1.0, self._remote_at)   # moving until shown otherwise
        self._advancing = True
        self._state = TransportState.PLAYING
        try:
            self.call("play", **kw)
            self._remote_playing = True
            self._was_playing_remote = True
        except EngineError:
            self._state = TransportState.STOPPED
            raise

    def stop(self) -> None:
        if self._cancel_deferred():
            self._count_in_cancelled = True            # stop_record: nothing was recorded
        self._local_stop = True
        self._state = TransportState.STOPPED
        self._stop_at = None
        self.input_peak = 0.0
        self.output_peak[:] = 0.0
        conn = self.conn
        if conn is not None and conn.alive:
            try:
                reply = conn.call("stop")
                self._remote_pos = float(reply.get("position", self._remote_pos))
            except EngineError:
                pass
        self._remote_playing = False
        # Else a stale "playing: false" push after the next play() reads as the
        # server having stopped by itself, and stops the transport under it.
        self._was_playing_remote = False
        if self._rec_path is not None:
            self._state = TransportState.STOPPED       # stop_record() collects the take

    def set_loop(self, start_frame: int, end_frame: int, enabled: bool = True) -> None:
        super().set_loop(start_frame, end_frame, enabled)
        conn = self.conn
        if conn is not None and conn.alive:
            try:
                conn.call("loop", start=start_frame / float(self.sample_rate),
                               end=end_frame / float(self.sample_rate), enabled=self.loop_enabled)
            except EngineError:
                pass

    def wait_until_stopped(self, timeout: float = 60.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._state is TransportState.STOPPED:
                return True
            time.sleep(0.02)
        return False

    # -- metronome -------------------------------------------------------
    # Acapella Studio's own click (the same samples as the classic engine, count-in
    # included) is rendered as a stem the server plays on a "__click__" track at
    # click_gain. Unlike the classic engine, it passes through the master chain.
    CLICK_ID = "__click__"

    def set_click_from_tempo(self, *args, **kwargs) -> None:
        super().set_click_from_tempo(*args, **kwargs)
        self._click_dirty = True
        self.push_click()

    @property
    def click_gain(self) -> float:
        return getattr(self, "_click_gain", 0.5)

    @click_gain.setter
    def click_gain(self, value: float) -> None:
        changed = float(value) != getattr(self, "_click_gain", None)
        self._click_gain = float(value)
        if changed and getattr(self, "_click_sent", False):
            try:
                self.call("owner_set", id=self.CLICK_ID, gain=self._click_gain,
                          mute=self._click_gain <= 0.0)
            except EngineError:
                pass

    def _click_window(self) -> tuple[int, int]:
        """The frames [lo, hi) the click stem covers; before any play, from 0."""
        window = getattr(self, "_click_span", None)
        if window is None:
            return 0, int(round(self.CLICK_AHEAD_S * self.sample_rate))
        return window

    def keep_click_ahead(self, frame: int) -> None:
        """Lay more click as the song goes on (see AudioEngine.keep_click_ahead),
        and slide the stem's window along with the playhead."""
        frame = max(0, int(frame))
        sr = float(self.sample_rate)
        lo, hi = self._click_window()
        inside = lo <= frame and frame + self.CLICK_MARGIN_S * sr <= hi
        if not inside:
            lo = max(0, frame - int(2.0 * sr))
            hi = frame + int(round(self.CLICK_AHEAD_S * sr))
            if getattr(self, "loop_enabled", False):
                # A loop keeps coming back to its start: keep all of it in the
                # window, or every pass would render the stem again.
                lo = max(0, min(lo, int(self.loop_start)))
                hi = max(hi, int(self.loop_end) + int(round(self.CLICK_MARGIN_S * sr)))
            self._click_span = (lo, hi)
            self._click_dirty = True
        super().keep_click_ahead(frame)          # may rebuild, and push, the track
        if getattr(self, "_click_dirty", False):
            self.push_click()

    def push_click(self, force: bool = False) -> None:
        """Send the click to the server (again after a scene reset: ``force``)."""
        conn = getattr(self, "conn", None)
        if conn is None or not conn.alive:
            return
        if not force and not getattr(self, "_click_dirty", False) and getattr(self, "_click_sent", False):
            return
        positions, accents = self._click
        # Tracktion will not place a clip before 0 s, so clicks at negative
        # positions (a count-in before bar 1) cannot live in this stem: they are
        # played by start_record() instead (_sound_count_in). And only the
        # window around the playhead is rendered (keep_click_ahead slides it):
        # a whole long take's click as one float file ran to hundreds of MB.
        lo, hi = self._click_window()
        keep = (positions >= max(0, lo)) & (positions < hi)
        positions, accents = positions[keep], accents[keep]
        path = ""
        start_s = 0.0
        if positions.size:
            import hashlib
            import tempfile

            import soundfile as sf

            base = max(0, int(lo))
            start_s = base / float(self.sample_rate)
            n = int(positions.max()) - base + self._click_len + 1
            audio = np.zeros(n, dtype=np.float32)
            for p, a in zip(positions.tolist(), accents.tolist()):
                wave = self._accent_wave if a else self._beat_wave
                at = int(p) - base
                end = min(n, at + len(wave))
                audio[at:end] += wave[: end - at]
            digest = hashlib.sha1(positions.tobytes() + accents.tobytes()
                                  + str(self.sample_rate).encode()
                                  + str(base).encode()).hexdigest()[:12]
            folder = Path(tempfile.gettempdir()) / "strata-engine-click"
            folder.mkdir(exist_ok=True)
            target = folder / f"click-{digest}.wav"
            if not target.exists():
                sf.write(str(target), audio, int(self.sample_rate), subtype="FLOAT")
            for stale in folder.glob("click-*.wav"):
                if stale != target and stale.name != Path(getattr(self, "_click_file", "")).name:
                    try:
                        stale.unlink()
                    except OSError:
                        pass              # still open in a server; next time
            self._click_file = str(target)
            path = str(target)
        try:
            conn.call("owner_add", id=self.CLICK_ID, kind="bus", name="Click")
            conn.call("stem", id=self.CLICK_ID, file=path, start=start_s)
            conn.call("owner_set", id=self.CLICK_ID, gain=float(self.click_gain), pan=0.0,
                      mute=float(self.click_gain) <= 0.0, output="master")
            self._click_sent, self._click_dirty = True, False
        except EngineError:
            pass

    # -- monitoring ------------------------------------------------------
    # The classic engine reads these attributes in its callback. Here a change is
    # sent to the server, whose hidden input track is the monitor path.
    @property
    def monitor_active(self) -> bool:
        return getattr(self, "_monitor_active", False)

    @monitor_active.setter
    def monitor_active(self, value: bool) -> None:
        changed = bool(value) != getattr(self, "_monitor_active", False)
        self._monitor_active = bool(value)
        if changed:
            self._send_monitor()

    @property
    def monitor_gain(self) -> float:
        return getattr(self, "_monitor_gain", 0.0)

    @monitor_gain.setter
    def monitor_gain(self, value: float) -> None:
        changed = float(value) != getattr(self, "_monitor_gain", 0.0)
        self._monitor_gain = float(value)
        if changed:
            self._send_monitor()

    @property
    def input_tap(self):
        return getattr(self, "_input_tap", None)

    @input_tap.setter
    def input_tap(self, value) -> None:
        """A list to append raw input blocks to (the assistant's voice input), as the
        classic engine does; here the server streams them as ``input_tap`` events."""
        changed = (value is None) != (getattr(self, "_input_tap", None) is None)
        self._input_tap = value
        if changed:
            self._send_monitor()

    def meter_input(self, on: bool, channel: int | None = None) -> None:
        """Keep input ``channel`` bound so its level shows (the setup wizard's meter)."""
        self._meter_input = bool(on)
        if channel is not None:
            self.monitor_channel = int(channel)
        self._send_monitor()

    def _send_monitor(self) -> None:
        conn = getattr(self, "conn", None)
        if conn is None or not conn.alive or not getattr(self, "_device_open", False):
            return
        if self._state is TransportState.RECORDING:
            return                         # record_start set it; the take owns the input
        try:
            conn.call("input", channel=int(getattr(self, "monitor_channel", 0)),
                      monitor=bool(self.monitor_active and self.monitor_gain > 0.0),
                      meter=bool(getattr(self, "_meter_input", False)),
                      tap=self.input_tap is not None,
                      gain=float(self.monitor_gain), pan=float(getattr(self, "monitor_pan", 0.0)))
        except EngineError:
            pass

    # -- MIDI ----------------------------------------------------------------
    def midi_devices(self) -> list[str]:
        try:
            return [d["name"] for d in self.call("midi_devices").get("inputs", [])]
        except EngineError:
            return []

    def plugin_window(self, track_id: str = "", title: str = "", instance: str = "",
                      plugin_path: str = "", plugin_state: str = "", owner: int = 0,
                      bounds=None, close: bool = False) -> dict:
        """Open (or bring forward) one plug-in instance's own window, in the server.
        The instrument the keyboard plays opens over its live instance; any other copy
        gets an instance of its own (``plugin_path`` + ``plugin_state``)."""
        kw = dict(track=track_id, title=title or "Acapella Studio", instance=instance,
                  plugin_path=plugin_path, plugin_state=plugin_state, owner=str(int(owner or 0)))
        if bounds and len(bounds) == 4:
            kw.update(x=int(bounds[0]), y=int(bounds[1]), w=int(bounds[2]), h=int(bounds[3]))
        if close:
            kw["close"] = True
        return self.call("plugin_window", timeout=30.0, **kw)

    def instrument_render(self, instrument: dict, notes: list, length: float, sample_rate: int,
                          events: list | None = None):
        """A VST3 instrument's notes ([pitch, start s, end s, velocity]) rendered by the
        server, as a (channels, frames) float32 array."""
        import os
        import tempfile

        import numpy as np
        import soundfile as sf

        fd, path = tempfile.mkstemp(prefix="strata_inst_", suffix=".wav")
        os.close(fd)
        try:
            kw = dict(instrument=instrument, notes=notes, length=float(length),
                      rate=int(sample_rate), file=path)
            if events is not None:
                kw["events"] = events          # exact timed MIDI (MPE, or the bend merged)
            self.call("instrument_render", timeout=max(30.0, length * 2.0 + 20.0), **kw)
            audio, _sr = sf.read(path, dtype="float32", always_2d=True)
            return np.ascontiguousarray(audio.T)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def plugin_info(self, instance: str = "", track_id: str = "") -> dict:
        """{"state", "window_open", "x", "y", "w", "h", "open_windows"} for one instance."""
        try:
            return self.call("plugin_state", instance=instance, track=track_id)
        except EngineError:
            return {}

    def plugin_state(self, track_id: str = "", instance: str = "") -> str:
        """A plug-in instance's state right now (base64), or "" if it is not loaded."""
        return str(self.plugin_info(instance=instance, track_id=track_id).get("state") or "")

    def midi_target(self, track_id: str, instrument: dict | None = None, monitor: bool = True,
                    device: str = "") -> dict:
        """Play the MIDI keyboard into ``track_id`` through ``instrument`` ("" stops).
        ``device`` limits it to one keyboard ("" = any connected one)."""
        return self.call("midi_target", track=track_id or "", instrument=instrument or {},
                         monitor=bool(monitor), device=device or "")

    # -- recording --------------------------------------------------------
    def start_record(self, path, from_frame: int, *, channels=None, input_name: str = "",
                     stop_at=None, midi: bool = False) -> None:
        """Record the input through the server from ``from_frame``, playing the mix.

        The server writes the raw capture; :meth:`stop_record` copies it to
        ``path``. As with the classic engine, the take is handed back raw and the
        Studio trims :attr:`latency_samples` (its calibrated delay) to align it.
        Every configured input channel is recorded (``channels``, default all of
        them), into one multichannel file, exactly as the classic engine does, so
        several parts can be armed on a multichannel interface.
        """
        if not midi and (self._input_info is None or self._in_channels <= 0):
            raise EngineError("no input device is configured, so nothing can be recorded")
        if self._state is TransportState.RECORDING or self._rec_path is not None:
            raise EngineError("already recording")
        self.keep_click_ahead(int(from_frame))
        n = int(self._in_channels or 1) if channels is None else int(channels)
        sr = float(self.sample_rate)
        kw: dict[str, Any] = {
            "channels": n, "sec": int(from_frame) / sr,
            "monitor_channel": int(min(getattr(self, "monitor_channel", 0), n - 1)),
            "monitor": bool(self.monitor_gain > 0.0), "gain": float(self.monitor_gain),
            "pan": float(getattr(self, "monitor_pan", 0.0)),
            "tap": self.input_tap is not None,
            "midi": bool(midi),
        }
        if stop_at is not None:
            kw["stop_at"] = int(stop_at) / sr
        self._rec_path = Path(path)
        self._rec_start_frame = int(from_frame)
        self._rec_frames = 0
        self._rec_channels = n
        self._rec_input_name = input_name
        self._rec_latency = int(self.latency_samples)
        self._rec_peaks: list[float] = []
        self._rec_started = time.monotonic()
        self._rec_glitches0 = (self.capture_glitches, self.underruns)
        self._local_stop = False
        self._stop_at = stop_at
        self._remote_pos = int(from_frame) / sr
        self._remote_at = time.monotonic()
        self._rec_capture = bool(getattr(self, "loop_record", False))
        self._count_in_cancelled = False
        self._rec_started_late = False
        if int(from_frame) < 0 and self._count_in_audio(int(from_frame)) is not None:
            # Tracktion cannot play before 0 s: asked to start at -8 beats it rolls
            # back about one and starts the song half a second later, under the
            # rest of the count-in. So the clicks play first, here, and the
            # transport starts at 0 exactly as they finish.
            self._defer_start(int(from_frame), "record", kw)
            self.last_status = "counting in"
            self._state = TransportState.RECORDING
            self._was_playing_remote = True
            return
        try:
            if self._rec_capture:
                # Loop take: the server writes every input straight on while the
                # playback loops (Tracktion's own loop recording keeps one pass).
                import tempfile

                folder = Path(tempfile.mkdtemp(prefix="strata-capture-"))
                kw["files"] = [str(folder / f"in{k}.wav") for k in range(n)]
                kw.pop("tap", None)
                reply = self.call("capture_start", **kw)
            else:
                reply = self.call("record_start", **kw)
        except EngineError:
            self._rec_path = None
            raise
        self._sound_count_in(int(from_frame), time.monotonic())
        self.last_status = f"recording from {reply.get('input', 'input')}"
        self._state = TransportState.RECORDING
        self._was_playing_remote = True

    #: The count-in buffer last sent to the server (float32, mono), for tests.
    last_count_in: np.ndarray | None = None
    #: After the start call returns, the transport takes about this long more to
    #: sound: measured on a recording of the device output, the song's first beat
    #: came 13-23 ms after the count-in's last at a round-trip lead alone; this
    #: centres it within the output device's ~10 ms period (measured -3..+8 ms; once +18 when the count-in itself started early).
    START_SOUND_LAG = 0.010
    #: A transport start waiting out a count-in that falls before 0 s:
    #: {"at", "from_frame", "kind", "kw", "timer"}; None otherwise.
    _pending_start = None

    def _count_in_audio(self, from_frame: int) -> np.ndarray | None:
        """The count-in clicks between ``from_frame`` and 0 s, rendered, or None."""
        positions, accents = getattr(self, "count_in_clicks", (np.zeros(0), np.zeros(0)))
        if from_frame >= 0 or not len(positions):
            return None
        sel = (positions >= from_frame) & (positions < 0)
        if not np.any(sel):
            return None
        n = -from_frame
        audio = np.zeros(n + self._click_len, dtype=np.float32)
        for p, a in zip(positions[sel].tolist(), accents[sel].tolist()):
            wave = self._accent_wave if a else self._beat_wave
            at = int(p) - from_frame
            audio[at:at + len(wave)] += wave
        return audio * float(self.click_gain)

    def _defer_start(self, from_frame: int, kind: str, kw: dict) -> None:
        """Play the count-in now and start the transport at 0 s when it ends.

        The record (or play) call goes out on a timer thread at the moment the
        last count-in beat ends; the connection is thread-safe. The take then
        begins at 0 s: ``_rec_start_frame`` says so, and the Studio places it by
        that rather than by the count-in it asked for.
        """
        import threading

        audio = self._count_in_audio(from_frame)
        kw = dict(kw)
        kw["sec"] = 0.0
        if kind == "record":
            self._rec_start_frame = 0
            self._rec_started_late = True
        delay = -from_frame / float(self.sample_rate)
        pending = {"at": time.monotonic(), "from_frame": from_frame, "kind": kind, "kw": kw}
        self._pending_start = pending
        if audio is not None:
            self.last_count_in = audio
            self.preview(audio)
        # Sent early by the time the server takes to get the transport rolling
        # (measured on the last such start: ~70 ms for record_start, which
        # flushes the scene and arms the inputs), so the song lands on the beat.
        lead = float(getattr(self, "_start_lead", 0.07)) + self.START_SOUND_LAG
        # Windows timers land within ~15 ms: wake 40 ms early, then wait out the
        # rest precisely in _begin_deferred.
        pending["fire_at"] = time.perf_counter() + max(0.0, delay - lead)
        timer = threading.Timer(max(0.0, delay - lead - 0.04), self._begin_deferred, args=(pending,))
        timer.daemon = True
        pending["timer"] = timer
        timer.start()

    def _begin_deferred(self, pending: dict) -> None:
        fire_at = pending.get("fire_at")
        while fire_at is not None and time.perf_counter() < fire_at:
            if self._pending_start is not pending:
                return
            remaining = fire_at - time.perf_counter()
            time.sleep(0.002 if remaining > 0.004 else 0)   # the last few ms spun, not slept
        if self._pending_start is not pending:
            return                                        # stopped during the count-in
        kind, kw = pending["kind"], pending["kw"]
        try:
            if kind == "record" and getattr(self, "_rec_capture", False):
                import tempfile

                folder = Path(tempfile.mkdtemp(prefix="strata-capture-"))
                kw["files"] = [str(folder / f"in{k}.wav") for k in range(int(kw.get("channels", 1)))]
                kw.pop("tap", None)
                reply = self.call("capture_start", **kw)
            elif kind == "record":
                reply = self.call("record_start", **kw)
            else:
                reply = self.call("play", **kw)
            rtt = float(reply.get("rtt_ms", 70.0)) / 1000.0
            self._start_lead = min(0.25, max(0.0, 0.5 * getattr(self, "_start_lead", 0.07) + 0.5 * rtt))
            if kind == "record":
                self.last_status = f"recording from {reply.get('input', 'input')}"
        except EngineError as exc:
            self.last_status = f"could not start after the count-in: {exc}"
            if self._pending_start is pending:
                # Nothing is playing or recording: say so, rather than leave the
                # UI showing a take the user then sings for nothing.
                self._pending_start = None
                self._state = TransportState.STOPPED
                self._local_stop = True
                self._was_playing_remote = False
                if kind == "record":
                    self._rec_path = None
                if self.on_stop is not None:
                    try:
                        self.on_stop()
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            self._remote_pos, self._remote_at = 0.0, time.monotonic()
            self._prev_remote = (-1.0, self._remote_at)
            if self._pending_start is pending:
                self._pending_start = None

    def _cancel_deferred(self) -> bool:
        """Stop pressed during a count-in before 0 s: nothing was started."""
        pending = self._pending_start
        if pending is None:
            return False
        self._pending_start = None
        timer = pending.get("timer")
        if timer is not None:
            timer.cancel()
        try:
            self.call("preview_stop")
        except EngineError:
            pass
        return True

    def _sound_count_in(self, from_frame: int, started_at: float) -> None:
        """Play the count-in clicks that fall before frame 0 (kept for callers
        that start the transport themselves; record and play defer instead).

        The transport starts at ``from_frame`` (negative with a count-in at
        bar 1) and runs through silence there, because the click stem cannot
        start before 0 s. So the count-in is rendered here, from ``from_frame``,
        and sent as a one-shot preview the moment the transport is rolling --
        less the few milliseconds since it started, so the clicks stay on the
        grid the take is recorded against.
        """
        positions, accents = getattr(self, "count_in_clicks", (np.zeros(0), np.zeros(0)))
        if from_frame >= 0 or not len(positions):
            return
        sel = (positions >= from_frame) & (positions < 0)
        if not np.any(sel):
            return
        n = -from_frame
        audio = np.zeros(n + self._click_len, dtype=np.float32)
        for p, a in zip(positions[sel].tolist(), accents[sel].tolist()):
            wave = self._accent_wave if a else self._beat_wave
            at = int(p) - from_frame
            audio[at:at + len(wave)] += wave
        audio *= float(self.click_gain)
        # Not trimmed for the few ms the transport has already run: that cut into
        # the first click on a busy machine (seven clicks heard, not eight), and a
        # count-in a few ms behind the transport is inaudible.
        del started_at
        self.last_count_in = audio
        self.preview(audio)

    def stop_record(self) -> RecordResult | None:
        path = self._rec_path
        if path is None:
            return None
        if self._cancel_deferred() or getattr(self, "_count_in_cancelled", False):
            # Stopped inside the count-in: nothing was recorded.
            self._count_in_cancelled = False
            self._rec_path = None
            self._local_stop = True
            self._state = TransportState.STOPPED
            return None
        self._rec_path = None
        self._local_stop = True
        self._state = TransportState.STOPPED
        try:
            if getattr(self, "_rec_capture", False):
                reply = self.call("capture_stop", timeout=30.0)
                reply = self._align_capture(reply, path)
            else:
                reply = self.call("record_stop", file=str(path), timeout=30.0)
        except EngineError as exc:
            return RecordResult(path=path, start_frame=self._rec_start_frame, started_late=bool(getattr(self, '_rec_started_late', False)), frames=0,
                                sample_rate=int(self.sample_rate), channels=self._rec_channels,
                                latency_samples=self._rec_latency, input_name=self._rec_input_name,
                                warning=f"the take could not be collected: {exc}")
        frames = int(reply.get("frames", 0))
        rate = int(round(float(reply.get("rate", self.sample_rate))))
        midi_notes = list(reply.get("midi_notes") or [])
        takes = reply.get("takes") or []
        if len(takes) > 1:
            frames = self._interleave(takes, path)
            reply["file"] = str(path)
            reply["channels"] = len(takes)
        if frames <= 0:
            if midi_notes:
                return RecordResult(path=path, start_frame=self._rec_start_frame, started_late=bool(getattr(self, '_rec_started_late', False)), frames=0,
                                    sample_rate=int(self.sample_rate), channels=0,
                                    latency_samples=0, midi_notes=midi_notes)
            return None
        c0, u0 = getattr(self, "_rec_glitches0", (0, 0))
        dropped_in, dropped_out = self.capture_glitches - c0, self.underruns - u0
        warning = ""
        if dropped_in > 0:
            warning = (f"the input glitched {dropped_in} time(s) during this take; "
                       "listen back before keeping it")
        elif dropped_out > 0:
            warning = f"playback dropped out {dropped_out} time(s) during this take (the recording is intact)"
        return RecordResult(
            path=Path(reply.get("file", path)), start_frame=self._rec_start_frame, started_late=bool(getattr(self, '_rec_started_late', False)), frames=frames,
            sample_rate=rate, channels=int(reply.get("channels", self._rec_channels)),
            latency_samples=self._rec_latency, input_name=self._rec_input_name, warning=warning,
            midi_notes=midi_notes,
        )

    def _align_capture(self, reply: dict, path: Path) -> dict:
        """One file from a loop capture, starting exactly at the record position.

        The server starts writing on the first block the transport plays and says
        which timeline second that block began at; anything before or after the
        asked-for start is padded or trimmed so sample 0 is the record position,
        as with every other take.
        """
        import soundfile as sf

        takes = reply.get("takes") or []
        n = self._interleave(takes, path) if takes else 0
        rate = float(reply.get("rate", self.sample_rate))
        offset = int(round((float(reply.get("first_sec", reply.get("start", 0.0)))
                            - float(reply.get("start", 0.0))) * rate))
        if n and offset:
            audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
            if offset > 0:
                audio = np.concatenate([np.zeros((offset, audio.shape[1]), np.float32), audio])
            else:
                audio = audio[-offset:]
            sf.write(str(path), audio, sr, subtype="FLOAT")
            n = len(audio)
        for t in takes:
            try:
                Path(t["file"]).unlink(missing_ok=True)
            except OSError:
                pass
        return {"file": str(path), "frames": n, "rate": rate, "channels": max(1, len(takes))}

    @staticmethod
    def _interleave(takes: list[dict], path: Path) -> int:
        """The server's one-mono-file-per-input takes as one multichannel file.

        They were armed together and stopped together; any difference in length
        (a block at most) is trimmed from the end so the channels stay aligned.
        """
        import soundfile as sf

        ordered = sorted(takes, key=lambda t: int(t.get("channel", 0)))
        columns = []
        rate = 0
        for t in ordered:
            audio, rate = sf.read(t["file"], dtype="float32", always_2d=True)
            columns.append(audio[:, 0])
        n = min(len(c) for c in columns) if columns else 0
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.stack([c[:n] for c in columns], axis=1), int(rate), subtype="FLOAT")
        return n

    def recording_peaks(self) -> np.ndarray:
        peaks = getattr(self, "_rec_peaks", None)
        return np.asarray(peaks or [], dtype=np.float32)

    # -- export -----------------------------------------------------------
    def render_offline(self, path: Path, start: float, end: float, sample_rate: int,
                       owner: str | None = None, timeout: float = 600.0) -> Path:
        """The mix (or one track, ``owner``) exactly as the server plays it, as a float WAV."""
        kw: dict[str, Any] = {"file": str(path), "start": float(start), "end": float(end),
                              "rate": int(sample_rate)}
        if owner:
            kw["owner"] = owner
        reply = self.call("render", timeout=timeout, **kw)
        return Path(reply["file"])

    def render_frames(self, start_frame: int, length: int, sample_rate: int,
                      owner: str | None = None) -> np.ndarray:
        """:meth:`render_offline` as an array of exactly ``length`` stereo frames."""
        import tempfile

        import soundfile as sf

        with tempfile.TemporaryDirectory(prefix="strata-export-") as tmp:
            path = Path(tmp) / "render.wav"
            self.render_offline(path, start_frame / float(sample_rate),
                                (start_frame + length) / float(sample_rate), sample_rate, owner)
            audio, _ = sf.read(str(path), dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        out = np.zeros((length, 2), dtype=np.float32)
        n = min(length, len(audio))
        out[:n] = audio[:n, :2]
        return out


# ----------------------------------------------------------------------------
# Studio glue
# ----------------------------------------------------------------------------
class RealtimeBridge:
    """What the Studio does differently when its engine is an :class:`EngineClient`.

    * every edit: :meth:`sync_mix` straight away on the calling thread -- a fader
      move reaches the server in well under a millisecond, no render;
    * the render worker, after its usual debounce: :meth:`sync_stems` -- only
      parts whose audio before effects changed are rendered and re-sent;
    * the meters: ``render_state.last_result`` is the engine's :class:`LiveLevels`.
    """

    def __init__(self, studio, engine: EngineClient) -> None:
        import tempfile

        self.studio = studio
        self.engine = engine
        self.stem_dir = Path(tempfile.mkdtemp(prefix="strata-engine-stems-"))
        self.sync: SceneSync | None = None
        self.last_report: SyncReport | None = None
        self._lock = threading.RLock()
        #: The keyboard's target is still to be sent (see update_midi); Studio.service retries it.
        self.midi_waiting = False
        engine.on_reconnect = self._on_reconnect

    @property
    def active(self) -> bool:
        conn = self.engine.conn           # the reconnect thread can set it to None
        return self.studio.engine is self.engine and conn is not None and conn.alive

    def _scene(self) -> SceneSync:
        with self._lock:
            if self.sync is None or self.sync.renderer is not self.studio.renderer:
                self.sync = SceneSync(self.engine.call, self.studio.renderer, self.stem_dir)
                self.sync.reset()
                self.engine.push_click(force=True)     # the reset took the click away too
            return self.sync

    def forget(self) -> None:
        """A different song (or a reconnect): the next sync starts from scratch."""
        with self._lock:
            self.sync = None
            self._midi_target = None

    def sync_edit(self) -> None:
        """An edit, on the GUI thread: :meth:`sync_mix`, unless the server would keep the window
        waiting -- it is loading a plug-in, or this edit makes it load one. Then the render worker,
        which every edit queues, sends it as soon as the server is free."""
        if self.active and not self._would_wait():
            self.sync_mix()

    def _would_wait(self) -> bool:
        """Would the server answer late: it is busy, or has a plug-in of the song still to load?"""
        conn, scene = self.engine.conn, self.sync
        if conn is None:
            return False
        return conn.busy or (scene is not None and bool(scene.plugins_wanted() - scene.plugins_loaded))

    def sync_mix(self) -> None:
        if not self.active:
            return
        try:
            self.last_report = self._scene().sync_mix()
        except EngineError as exc:
            self.studio.note_message(f"real-time engine: {exc}")
            return
        try:
            # Instrument notes go straight to the server: an edit is heard at once.
            self._scene().sync_live()
        except EngineError as exc:
            self.studio.note_message(f"real-time engine: {exc}")

    def focus_window(self) -> tuple[int, int] | None:
        """Where the user is listening: the focus range, else ~12 s around the playhead."""
        renderer = self.studio.renderer
        sr = renderer.sample_rate
        rng = getattr(self.studio, "focus_range", None)
        if rng is not None:
            tm = self.studio.project.score.tempo_map
            a = int(round(tm.beat_to_time(rng[0]) * sr))
            b = int(round(tm.beat_to_time(rng[1]) * sr))
            return (a, max(0, b - a))
        if self.engine.state is not TransportState.STOPPED:
            pos = int(self.engine.position * sr / float(self.engine.sample_rate or sr))
            return (max(0, pos - sr), 12 * sr)
        return None

    def sync_stems(self, progress=None) -> SyncReport | None:
        if not self.active:
            return None
        scene = self._scene()
        report = scene.sync_stems(progress, focus=self.focus_window())
        self.last_report = report
        self.engine.set_length(self.studio.renderer.full_length())
        self.engine.levels.sample_rate = self.engine.sample_rate
        return report

    def midi_track(self):
        """The instrument track the keyboard plays: the armed one, else the selected one."""
        project = self.studio.project
        armed = next((t for t in project.tracks
                      if t.armed and getattr(t, "kind", "voice") == "instrument"), None)
        if armed is not None:
            return armed
        selected = project.track_by_id(getattr(self.studio, "selected_track_id", "") or "")
        if selected is not None and getattr(selected, "kind", "voice") == "instrument":
            return selected
        return None

    def update_midi(self) -> None:
        """Point the MIDI keyboard at the armed (or selected) instrument track, or nowhere."""
        if not self.active:
            return
        track = self.midi_track()
        want = None
        device = ""
        if track is not None:
            inst = track.instrument
            device = getattr(track, "midi_input", "") or getattr(self.studio.prefs, "midi_input", "")
            want = (track.id, inst.kind, inst.preset, inst.plugin_path, inst.plugin_state, device,
                    repr(inst.sampler) if inst.kind == "sampler" else "")
        if want == getattr(self, "_midi_target", None):
            self.midi_waiting = False
            return
        on_gui = threading.get_ident() == getattr(self.studio, "_gui_thread", None)
        self.midi_waiting = on_gui and self._would_wait()
        if self.midi_waiting:
            return                                # not while the window would have to wait for it
        self._midi_target = want
        try:
            self._scene()                         # the part's track must exist first
            if track is None:
                self.engine.midi_target("")
            else:
                inst = track.instrument
                described = {
                    "kind": inst.kind, "preset": inst.preset, "plugin_path": inst.plugin_path,
                    "plugin_state": inst.plugin_state, "instance": inst.id or f"inst-{track.id}"}
                if inst.kind == "sampler":
                    described["sampler"] = self.studio.renderer.sampler_server_keymap(inst) or {}
                reply = self.engine.midi_target(track.id, described, monitor=True, device=device)
                if reply.get("warning"):
                    self.studio.note_message(f"{track.name}: {reply['warning']}")
                self.studio.midi_bound = list(reply.get("devices_bound") or [])
        except EngineError as exc:
            self.studio.note_message(f"MIDI keyboard: {exc}")

    def _on_reconnect(self) -> None:
        # Called on the engine's reconnect thread. Resending the scene walks the
        # whole song, so it is handed to the GUI thread, which owns the song.
        post = getattr(self.studio, "post", None)
        if post is not None:
            post(self._reconnected)
        else:
            self._reconnected()

    def _reconnected(self) -> None:
        self.forget()
        self.studio.note_message("the real-time engine restarted; the song was sent to it again")
        self.studio.request_render("engine reconnected")

    def export_hooks(self):
        """Install the engine as the source of the next export; returns an undo callable.

        For the export the track gains are those of an export (no guide crossfade);
        the guide and click tracks are left out by the server's render itself.
        """
        scene = self._scene()
        scene.export_mode = True
        scene.sync_mix()
        scene.mute_internal(True)
        renderer = self.studio.renderer
        sr = renderer.sample_rate
        renderer.external_mix = lambda start, length: self.engine.render_frames(start, length, sr)
        renderer.external_stem = lambda tid, start, length: self.engine.render_frames(start, length, sr, tid)

        def undo() -> None:
            renderer.external_mix = None
            renderer.external_stem = None
            scene.export_mode = False
            try:
                scene.mute_internal(False)
                self.engine.click_gain = self.engine.click_gain      # unchanged value: no-op
                if getattr(self.engine, "_click_sent", False):
                    self.engine.call("owner_set", id=self.engine.CLICK_ID,
                                     mute=self.engine.click_gain <= 0.0)
                scene.sync_mix()
            except EngineError:
                pass
        return undo

    def close(self) -> None:
        import shutil

        shutil.rmtree(self.stem_dir, ignore_errors=True)
