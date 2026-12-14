"""Building and running effect chains.

Instantiating a VST3 is slow, so chains are compiled once into a
:class:`ChainRuntime` and rebuilt only when their fingerprint changes. The
renderer holds one runtime per track, bus and master.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..core.model import FxChain, FxSlot
from . import builtins as bi
from .plugins import load_vst3, set_raw_state, state_bytes

MISSING_PLUGIN_NOTE = "plugin could not be loaded; slot bypassed"


@dataclass
class BuiltSlot:
    slot_id: str
    processor: bi.Processor | None
    wet: float = 1.0
    enabled: bool = True
    error: str = ""
    #: For a vst3 slot: the file it came from, and the plugin's state as it was
    #: freshly instantiated. Together they let a rebuild of the *same* slot reuse
    #: the instance without inheriting anything the last build wrote onto it.
    plugin_path: str = ""
    fresh_state: bytes | None = None
    #: The slot's "sidechain" parameter: the owner id keying it, or "" (no sidechain). Only set
    #: on slots whose processor takes a sidechain.
    sidechain_source: str = ""


def _fingerprint(chain: FxChain) -> str:
    return json.dumps(
        {
            "b": chain.bypassed,
            "i": chain.input_gain_db,
            "o": chain.output_gain_db,
            "s": [
                {
                    "id": s.id, "k": s.kind, "n": s.name, "e": s.enabled,
                    "p": {k: s.params[k] for k in sorted(s.params)},
                    "path": s.plugin_path, "state": s.plugin_state, "w": s.wet,
                }
                for s in chain.slots
            ],
        },
        sort_keys=True,
        default=str,
    )


def _vst3_for(slot: FxSlot, reuse: BuiltSlot | None):
    """This slot's plugin instance, as (plugin, fresh_state, error).

    Reuses the instance the *same slot* had last time, because instantiating a
    VST3 is slow -- 478 ms for Tape Cassette 2 -- and a chain is rebuilt on every
    change to it, including each notch of its Mix slider. What is not reused is
    another slot's instance: sharing one object between two slots that name the
    same file is what made whichever chain compiled last decide the settings for
    both, a measured 19 dB change to a part nobody had touched.

    A reused instance is put back to its *freshly instantiated* state first, not
    left as the last build finished with it, so a rebuild is indistinguishable
    from a first build -- undoing back to a slot with no saved state must not
    inherit the state it had a moment ago. Restoring costs 0.09 ms. If the plugin
    will not give its state back, a new instance is made instead rather than
    reusing a dirty one.
    """
    if reuse is not None and reuse.plugin_path == slot.plugin_path:
        plugin = getattr(reuse.processor, "plugin", None)
        if plugin is not None and reuse.fresh_state is not None:
            try:
                set_raw_state(plugin, reuse.fresh_state)
                return plugin, reuse.fresh_state, ""
            except Exception:  # noqa: BLE001 - fall back to a clean instance
                pass
    plugin, error = load_vst3(slot.plugin_path)
    if plugin is None:
        return None, None, error
    try:
        fresh = bytes(plugin.raw_state)
    except Exception:  # noqa: BLE001 - some plugins have no state to read
        fresh = None
    return plugin, fresh, ""


def build_slot(slot: FxSlot, reuse: BuiltSlot | None = None) -> BuiltSlot:
    if slot.kind == "vst3":
        plugin, fresh, error = _vst3_for(slot, reuse)
        if plugin is None:
            return BuiltSlot(slot.id, None, slot.wet, slot.enabled, error or MISSING_PLUGIN_NOTE)
        built = BuiltSlot(slot.id, bi.PedalboardProcessor(plugin), slot.wet, slot.enabled,
                          plugin_path=slot.plugin_path, fresh_state=fresh)
        if slot.plugin_state:
            try:
                set_raw_state(plugin, state_bytes(slot.plugin_state))
            except Exception as exc:  # noqa: BLE001 - stale state is not fatal
                built.error = f"saved plugin state was rejected: {exc}"
                return built
        for key, value in slot.params.items():
            try:
                setattr(plugin, key, value)
            except Exception:  # noqa: BLE001 - plugin renamed a parameter
                continue
        return built

    spec = bi.get(slot.name)
    if spec is None:
        return BuiltSlot(slot.id, None, slot.wet, slot.enabled, f"unknown effect '{slot.name}'")
    try:
        params = spec.sanitise(slot.params)
        processor = spec.factory(params)
    except Exception as exc:  # noqa: BLE001 - bad parameter combination
        return BuiltSlot(slot.id, None, slot.wet, slot.enabled, str(exc))
    source = ""
    if getattr(processor, "accepts_sidechain", False):
        source = str(params.get(bi.SIDECHAIN_PARAM) or "")
    return BuiltSlot(slot.id, processor, slot.wet, slot.enabled, sidechain_source=source)


@dataclass
class ChainRuntime:
    """A compiled chain, reused across renders until its settings change."""

    slots: list[BuiltSlot] = field(default_factory=list)
    input_gain: float = 1.0
    output_gain: float = 1.0
    bypassed: bool = False
    fingerprint: str = ""
    #: One render at a time through these plug-in instances: they hold state, and an
    #: automated pass moves their parameters while it runs. Two render threads sharing a
    #: runtime unlocked heard each other's automation (a measured 23 dB on Tape Cassette 2's
    #: Output, cached under the key of the render that had none).
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    @classmethod
    def build(cls, chain: FxChain, previous: "ChainRuntime | None" = None) -> "ChainRuntime":
        """Compile a chain, taking over ``previous``'s plugin instances by slot.

        Popped as they are handed out, so one instance can never end up in two
        slots even if two slots somehow shared an id.
        """
        # The new runtime takes over ``previous``'s instances, so it takes its lock too
        # (and holds it while writing their settings, in case a render is mid-way).
        lock = previous.lock if previous is not None else threading.RLock()
        with lock:
            spare = {b.slot_id: b for b in (previous.slots if previous is not None else ())}
            return cls(
                slots=[build_slot(s, spare.pop(s.id, None)) for s in chain.slots],
                input_gain=float(10.0 ** (chain.input_gain_db / 20.0)),
                output_gain=float(10.0 ** (chain.output_gain_db / 20.0)),
                bypassed=chain.bypassed,
                fingerprint=_fingerprint(chain),
                lock=lock,
            )

    def refresh(self, chain: FxChain) -> "ChainRuntime":
        """Rebuild only if something actually changed, keeping this chain's plugins."""
        if self.fingerprint == _fingerprint(chain):
            return self
        return ChainRuntime.build(chain, previous=self)

    @property
    def errors(self) -> list[str]:
        return [s.error for s in self.slots if s.error]

    @property
    def sidechain_sources(self) -> list[str]:
        """Owner ids that enabled slots of this chain want as their sidechain, in slot order."""
        return [s.sidechain_source for s in self.slots
                if s.sidechain_source and s.enabled and s.processor is not None]

    def process(self, audio: np.ndarray, sample_rate: float,
                sidechain: "np.ndarray | Mapping[str, np.ndarray | None] | None" = None,
                automation: "Mapping[str, dict] | None" = None,
                start_seconds: float = 0.0) -> np.ndarray:
        """Run the chain over ``audio`` (frames, or frames x channels).

        ``sidechain`` keys the slots that opted in with a non-empty "sidechain" parameter and whose
        effect takes one (compressor, gate); every other slot ignores it. It is either one array
        (mono or frames x channels, the length of ``audio``) given to all such slots, or a mapping
        from source id to array, each slot getting the entry its parameter names. A slot that
        opted in but gets no array -- ``sidechain`` None, or its source missing from the mapping --
        processes normally, keyed by its own input.
        """
        if self.bypassed or audio.size == 0:
            return audio
        with self.lock:
            return self._process(audio, sample_rate, sidechain, automation, start_seconds)

    def _process(self, audio, sample_rate, sidechain, automation, start_seconds) -> np.ndarray:
        out = np.asarray(audio, dtype=np.float32)
        if out.ndim == 1:
            out = out[:, None]
        if self.input_gain != 1.0:
            out = out * self.input_gain

        for built in self.slots:
            if not built.enabled or built.processor is None:
                continue
            key = None
            if sidechain is not None and built.sidechain_source:
                key = (sidechain.get(built.sidechain_source) if isinstance(sidechain, Mapping)
                       else sidechain)
            curves = (automation or {}).get(built.slot_id)
            try:
                if curves and key is None and hasattr(built.processor, "process_automated"):
                    # Its parameters move (track automation): in blocks, as they change.
                    wet = built.processor.process_automated(out, sample_rate, curves, start_seconds)
                elif key is not None:
                    wet = built.processor.process(out, sample_rate, sidechain=key)
                else:
                    wet = built.processor.process(out, sample_rate)
            except Exception as exc:  # noqa: BLE001 - never let one plugin kill a render
                # Left out of this pass, but said so: ``errors`` reports it (once per
                # slot) instead of the effect silently missing from a bounce.
                if not built.error:
                    built.error = f"effect failed and was skipped: {exc}"
                continue
            wet = np.asarray(wet, dtype=np.float32)
            if wet.ndim == 1:
                wet = wet[:, None]
            if wet.shape[0] != out.shape[0]:
                # Latency-compensating plugins can return a different length.
                if wet.shape[0] > out.shape[0]:
                    wet = wet[: out.shape[0]]
                else:
                    wet = np.pad(wet, ((0, out.shape[0] - wet.shape[0]), (0, 0)))
            if wet.shape[1] != out.shape[1]:
                wet = (
                    np.repeat(wet[:, :1], out.shape[1], axis=1)
                    if wet.shape[1] == 1
                    else wet[:, : out.shape[1]]
                )
            blend = float(np.clip(built.wet, 0.0, 1.0))
            out = wet if blend >= 1.0 else out * (1.0 - blend) + wet * blend

        if self.output_gain != 1.0:
            out = out * self.output_gain
        return out


def apply_chain(audio: np.ndarray, sample_rate: float, chain: FxChain,
                sidechain: "np.ndarray | Mapping[str, np.ndarray | None] | None" = None) -> np.ndarray:
    """One-shot helper for previews and tests."""
    return ChainRuntime.build(chain).process(audio, sample_rate, sidechain=sidechain)
