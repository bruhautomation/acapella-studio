"""The parametric EQ.

The assertion that matters most is that the drawn curve and the audio agree.
A visual EQ whose display is a guess at what the filters are doing is worse
than no display, because you would trust it -- so the response is measured out
of the processor itself and compared against what the editor would draw.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.fx import builtins as bi  # noqa: E402
from acapella.fx import eq  # noqa: E402

SR = 48000


def flat_params(**overrides) -> dict:
    params = eq.defaults()
    params.update(overrides)
    return params


def one_band(kind: str, freq: float, gain: float = 0.0, q: float = 1.0) -> dict:
    """An EQ with a single active band; every other band left transparent."""
    return flat_params(**{
        eq.key_for(0, "type"): kind,
        eq.key_for(0, "freq"): freq,
        eq.key_for(0, "gain"): gain,
        eq.key_for(0, "q"): q,
    })


def measured_db(params: dict, freq: float, sample_rate: int = SR) -> float:
    """Run a sine through the real processor and see what comes out.

    Deliberately measured rather than derived: this is the check that the
    filters do what the curve claims.
    """
    seconds = 0.5
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = np.sin(2.0 * np.pi * freq * t).astype(np.float32)[:, None]
    out = eq.ParametricEq(params).process(tone, sample_rate)

    # Skip the filter's start-up; measure on the settled tail.
    settled = out[int(0.25 * sample_rate):, 0]
    reference = tone[int(0.25 * sample_rate):, 0]
    rms_out = float(np.sqrt(np.mean(np.square(settled))))
    rms_in = float(np.sqrt(np.mean(np.square(reference))))
    return 20.0 * np.log10(max(rms_out, 1e-12) / max(rms_in, 1e-12))


# --------------------------------------------------------------------------
# The curve is the audio
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kind,freq,gain,q", [
    (eq.PEAK, 1000.0, 9.0, 1.0),
    (eq.PEAK, 3000.0, -12.0, 4.0),
    (eq.LOW_SHELF, 200.0, 6.0, 0.7),
    (eq.HIGH_SHELF, 6000.0, -8.0, 0.7),
])
def test_the_drawn_curve_matches_the_audio(kind, freq, gain, q):
    params = one_band(kind, freq, gain, q)
    drawn = float(eq.response_db(params, [freq], SR)[0])
    heard = measured_db(params, freq)
    assert heard == pytest.approx(drawn, abs=0.5)


def test_a_flat_eq_changes_nothing():
    params = flat_params()
    assert np.allclose(eq.response_db(params, [100.0, 1000.0, 10000.0], SR), 0.0)
    assert measured_db(params, 1000.0) == pytest.approx(0.0, abs=0.05)


def test_a_flat_eq_does_no_filtering_at_all():
    """Not merely inaudible: an untouched EQ must pass the samples through."""
    tone = np.random.default_rng(3).standard_normal((2048, 2)).astype(np.float32)
    out = eq.ParametricEq(flat_params()).process(tone, SR)
    assert np.array_equal(out, tone)


# --------------------------------------------------------------------------
# The bands themselves
# --------------------------------------------------------------------------
def test_a_bell_boosts_where_it_is_aimed():
    params = one_band(eq.PEAK, 1000.0, 12.0, 2.0)
    assert eq.response_db(params, [1000.0], SR)[0] == pytest.approx(12.0, abs=0.2)


def test_a_bell_leaves_the_far_ends_alone():
    params = one_band(eq.PEAK, 1000.0, 12.0, 2.0)
    low, high = eq.response_db(params, [60.0, 15000.0], SR)
    assert abs(low) < 1.0 and abs(high) < 1.0


def test_a_narrow_bell_is_narrower_than_a_wide_one():
    wide = eq.response_db(one_band(eq.PEAK, 1000.0, 12.0, 0.5), [1400.0], SR)[0]
    narrow = eq.response_db(one_band(eq.PEAK, 1000.0, 12.0, 8.0), [1400.0], SR)[0]
    assert narrow < wide, "a higher Q should affect less either side"


def test_a_cut_is_a_cut():
    params = one_band(eq.PEAK, 2000.0, -15.0, 2.0)
    assert eq.response_db(params, [2000.0], SR)[0] == pytest.approx(-15.0, abs=0.2)
    assert measured_db(params, 2000.0) < -10.0


def test_a_low_shelf_lifts_below_and_not_above():
    params = one_band(eq.LOW_SHELF, 300.0, 9.0, 0.7)
    below, above = eq.response_db(params, [50.0, 6000.0], SR)
    assert below == pytest.approx(9.0, abs=1.0)
    assert abs(above) < 1.0


def test_a_high_shelf_lifts_above_and_not_below():
    params = one_band(eq.HIGH_SHELF, 4000.0, 9.0, 0.7)
    below, above = eq.response_db(params, [200.0, 16000.0], SR)
    assert above == pytest.approx(9.0, abs=1.0)
    assert abs(below) < 1.0


def test_a_high_pass_removes_the_bottom():
    params = one_band(eq.HIGH_PASS, 200.0)
    assert eq.response_db(params, [40.0], SR)[0] < -20.0
    assert abs(eq.response_db(params, [4000.0], SR)[0]) < 0.5
    assert measured_db(params, 50.0) < -15.0


def test_a_low_pass_removes_the_top():
    params = one_band(eq.LOW_PASS, 3000.0)
    assert eq.response_db(params, [15000.0], SR)[0] < -20.0
    assert abs(eq.response_db(params, [200.0], SR)[0]) < 0.5


def test_a_pass_filter_ignores_its_gain():
    """Gain is meaningless on a pass filter and must not silently apply."""
    plain = eq.response_db(one_band(eq.HIGH_PASS, 200.0, 0.0), [1000.0], SR)[0]
    with_gain = eq.response_db(one_band(eq.HIGH_PASS, 200.0, 12.0), [1000.0], SR)[0]
    assert with_gain == pytest.approx(plain, abs=1e-9)


def test_an_off_band_does_nothing():
    params = one_band(eq.OFF, 1000.0, 18.0, 1.0)
    assert np.allclose(eq.response_db(params, [1000.0], SR), 0.0)


# --------------------------------------------------------------------------
# Bands together
# --------------------------------------------------------------------------
def test_bands_add_up_in_decibels():
    both = flat_params(**{
        eq.key_for(0, "type"): eq.PEAK, eq.key_for(0, "freq"): 500.0,
        eq.key_for(0, "gain"): 6.0,
        eq.key_for(1, "type"): eq.PEAK, eq.key_for(1, "freq"): 500.0,
        eq.key_for(1, "gain"): 6.0,
    })
    assert eq.response_db(both, [500.0], SR)[0] == pytest.approx(12.0, abs=0.3)


def test_a_boost_and_a_matching_cut_cancel():
    params = flat_params(**{
        eq.key_for(0, "type"): eq.PEAK, eq.key_for(0, "freq"): 1500.0,
        eq.key_for(0, "gain"): 10.0, eq.key_for(0, "q"): 2.0,
        eq.key_for(1, "type"): eq.PEAK, eq.key_for(1, "freq"): 1500.0,
        eq.key_for(1, "gain"): -10.0, eq.key_for(1, "q"): 2.0,
    })
    curve = eq.response_db(params, np.geomspace(30.0, 18000.0, 200), SR)
    assert np.max(np.abs(curve)) < 0.2


# --------------------------------------------------------------------------
# Housekeeping
# --------------------------------------------------------------------------
def test_it_is_registered_as_one_effect():
    spec = bi.get("eq")
    assert spec is not None and spec.category == "EQ"
    assert len(spec.params) == eq.BANDS * 4


def test_the_registered_defaults_are_flat():
    spec = bi.get("eq")
    assert np.allclose(eq.response_db(spec.defaults(), [100.0, 1000.0, 8000.0], SR), 0.0)


def test_the_factory_builds_something_that_processes():
    spec = bi.get("eq")
    processor = spec.factory(spec.defaults())
    out = processor.process(np.zeros((256, 2), dtype=np.float32), SR)
    assert out.shape == (256, 2)


def test_a_band_type_is_a_choice_and_rubbish_is_refused():
    spec = bi.get("eq")
    cleaned = spec.sanitise({eq.key_for(0, "type"): "nonsense"})
    assert cleaned[eq.key_for(0, "type")] in eq.BAND_TYPES


def test_settings_survive_being_read_back():
    params = one_band(eq.HIGH_SHELF, 5000.0, -4.0, 1.5)
    band = eq.bands_from(params)[0]
    assert (band.kind, band.freq, band.gain_db, band.q) == (eq.HIGH_SHELF, 5000.0, -4.0, 1.5)


def test_missing_settings_fall_back_to_the_defaults():
    """An older project, or a preset written before a band existed."""
    bands = eq.bands_from({})
    assert len(bands) == eq.BANDS
    assert [b.freq for b in bands] == list(eq.DEFAULT_FREQS)


def test_it_survives_a_silly_sample_rate():
    """The cutoff must stay under Nyquist or the maths goes imaginary."""
    params = one_band(eq.LOW_PASS, 18000.0)
    out = eq.ParametricEq(params).process(
        np.zeros((512, 1), dtype=np.float32), 22050
    )
    assert np.all(np.isfinite(out))


def test_stereo_is_filtered_per_channel():
    params = one_band(eq.PEAK, 1000.0, 12.0, 1.0)
    rng = np.random.default_rng(11)
    audio = rng.standard_normal((4096, 2)).astype(np.float32)
    audio[:, 1] *= 0.5
    out = eq.ParametricEq(params).process(audio, SR)
    assert out.shape == audio.shape
    # The quieter channel stays quieter: channels are not summed or swapped.
    assert np.std(out[:, 1]) < np.std(out[:, 0])
