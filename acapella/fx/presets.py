"""Starting-point chains for a cappella work.

These are opinionated but conservative: gentle settings that improve a raw
close-mic'd vocal without committing to a sound, so they are a starting point
rather than a destination.
"""
from __future__ import annotations

from ..core.model import FxChain, FxSlot, PartRole
from ..util.ids import new_id


def _slot(name: str, **params) -> FxSlot:
    return FxSlot(id=new_id("fx"), kind="builtin", name=name, params=params)


def _chain(*slots: FxSlot, output_db: float = 0.0) -> FxChain:
    return FxChain(slots=list(slots), output_gain_db=output_db)


# --------------------------------------------------------------------------
# Track presets
# --------------------------------------------------------------------------
def clean_vocal() -> FxChain:
    """Tidy up, don't colour: what every recorded part should start with."""
    return _chain(
        _slot("highpass", cutoff_frequency_hz=85.0),
        _slot("gate", threshold_db=-52.0, ratio=4.0, attack_ms=2.0, release_ms=160.0),
        _slot("de_esser", frequency=6800.0, threshold_db=-26.0, ratio=4.0, release_ms=60.0),
        _slot("compressor", threshold_db=-20.0, ratio=2.8, attack_ms=10.0, release_ms=140.0),
    )


def lead_vocal() -> FxChain:
    return _chain(
        _slot("highpass", cutoff_frequency_hz=90.0),
        _slot("gate", threshold_db=-50.0, ratio=4.0, attack_ms=2.0, release_ms=150.0),
        _slot("de_esser", frequency=7000.0, threshold_db=-28.0, ratio=5.0, release_ms=50.0),
        _slot("compressor", threshold_db=-22.0, ratio=3.5, attack_ms=6.0, release_ms=120.0),
        _slot("peak_eq", cutoff_frequency_hz=300.0, gain_db=-2.0, q=1.2),
        _slot("high_shelf", cutoff_frequency_hz=9000.0, gain_db=2.5, q=0.7),
        _slot("compressor", threshold_db=-10.0, ratio=2.0, attack_ms=25.0, release_ms=200.0),
    )


def background_stack() -> FxChain:
    """For parts that are one voice of many -- narrower, darker, more controlled."""
    return _chain(
        _slot("highpass", cutoff_frequency_hz=120.0),
        _slot("gate", threshold_db=-48.0, ratio=6.0, attack_ms=2.0, release_ms=120.0),
        _slot("de_esser", frequency=6500.0, threshold_db=-24.0, ratio=5.0, release_ms=60.0),
        _slot("compressor", threshold_db=-18.0, ratio=4.0, attack_ms=8.0, release_ms=130.0),
        _slot("low_shelf", cutoff_frequency_hz=250.0, gain_db=-1.5, q=0.7),
        _slot("lowpass", cutoff_frequency_hz=15000.0),
    )


def vocal_bass() -> FxChain:
    """The one part that wants low end kept and the top rolled away."""
    return _chain(
        _slot("highpass", cutoff_frequency_hz=40.0),
        _slot("gate", threshold_db=-46.0, ratio=6.0, attack_ms=3.0, release_ms=140.0),
        _slot("compressor", threshold_db=-20.0, ratio=4.5, attack_ms=12.0, release_ms=160.0),
        _slot("low_shelf", cutoff_frequency_hz=140.0, gain_db=3.0, q=0.7),
        _slot("lowpass", cutoff_frequency_hz=6000.0),
    )


def vocal_percussion() -> FxChain:
    return _chain(
        _slot("highpass", cutoff_frequency_hz=60.0),
        _slot("gate", threshold_db=-44.0, ratio=8.0, attack_ms=0.5, release_ms=80.0),
        _slot("compressor", threshold_db=-16.0, ratio=5.0, attack_ms=1.0, release_ms=80.0),
        _slot("peak_eq", cutoff_frequency_hz=3500.0, gain_db=2.5, q=1.0),
    )


TRACK_PRESETS = {
    "Clean vocal": clean_vocal,
    "Lead vocal": lead_vocal,
    "Background stack": background_stack,
    "Vocal bass": vocal_bass,
    "Vocal percussion": vocal_percussion,
    "Empty": FxChain,
}


def for_role(role: PartRole) -> FxChain:
    if role is PartRole.LEAD:
        return lead_vocal()
    if role is PartRole.VOCAL_BASS:
        return vocal_bass()
    if role is PartRole.VOCAL_PERCUSSION:
        return vocal_percussion()
    if role is PartRole.OTHER:
        return clean_vocal()
    return background_stack()


# --------------------------------------------------------------------------
# Bus and master presets
# --------------------------------------------------------------------------
def choir_bus() -> FxChain:
    """Glue the stack together and give it one shared space."""
    return _chain(
        _slot("compressor", threshold_db=-16.0, ratio=2.0, attack_ms=20.0, release_ms=220.0),
        _slot("peak_eq", cutoff_frequency_hz=450.0, gain_db=-1.5, q=1.0),
        _slot("reverb", room_size=0.42, damping=0.55, wet_level=0.16, dry_level=1.0, width=1.0),
        _slot("width", width=1.15),
    )


def master_transparent() -> FxChain:
    return _chain(
        _slot("high_shelf", cutoff_frequency_hz=10000.0, gain_db=1.0, q=0.7),
        _slot("compressor", threshold_db=-12.0, ratio=1.6, attack_ms=30.0, release_ms=250.0),
        _slot("brickwall", ceiling_db=-1.0, release_ms=120.0, lookahead_ms=5.0),
    )


def master_loud() -> FxChain:
    return _chain(
        _slot("multiband", low_freq=180.0, high_freq=4200.0,
              low_threshold_db=-22.0, mid_threshold_db=-20.0, high_threshold_db=-18.0,
              ratio=2.5, attack_ms=12.0, release_ms=160.0, makeup_db=2.0),
        _slot("high_shelf", cutoff_frequency_hz=9500.0, gain_db=1.5, q=0.7),
        _slot("limiter", threshold_db=-4.0, release_ms=100.0),
        _slot("brickwall", ceiling_db=-1.0, release_ms=80.0, lookahead_ms=5.0),
    )


def master_warm() -> FxChain:
    return _chain(
        _slot("low_shelf", cutoff_frequency_hz=180.0, gain_db=1.5, q=0.7),
        _slot("peak_eq", cutoff_frequency_hz=2800.0, gain_db=-1.5, q=1.4),
        _slot("distortion", drive_db=3.0),
        _slot("compressor", threshold_db=-14.0, ratio=1.8, attack_ms=25.0, release_ms=280.0),
        _slot("brickwall", ceiling_db=-1.0, release_ms=140.0, lookahead_ms=5.0),
    )


BUS_PRESETS = {
    "Choir blend": choir_bus,
    "Empty": FxChain,
}

MASTER_PRESETS = {
    "Transparent": master_transparent,
    "Loud": master_loud,
    "Warm": master_warm,
    "Empty": FxChain,
}
