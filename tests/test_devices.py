"""Device selection logic, exercised against a synthetic device list.

No hardware is touched: the point is the ranking and name-resolution rules,
which is where the interesting bugs live. The real interface appears once per
host API under an identical name, so "find the device called X" is ambiguous
and has to resolve to the best host API rather than the lowest index.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.audio.devices import DeviceInfo, best_pair, find_by_name  # noqa: E402

SCARLETT = "Focusrite USB (Focusrite USB Audio)"


def dev(index, name, host, ins, outs, lat=0.01) -> DeviceInfo:
    return DeviceInfo(index, name, host, ins, outs, 48000.0, lat, lat)


#: Ordered the way Windows actually reports them: MME and DirectSound first.
DEVICES = [
    dev(4, SCARLETT, "MME", 8, 0, 0.09),
    dev(13, SCARLETT, "MME", 0, 8, 0.09),
    dev(18, SCARLETT, "Windows DirectSound", 8, 0, 0.12),
    dev(27, SCARLETT, "Windows DirectSound", 0, 8, 0.12),
    dev(34, SCARLETT, "Windows WASAPI", 0, 2, 0.003),
    dev(37, SCARLETT, "Windows WASAPI", 2, 0, 0.003),
    dev(40, "Realtek(R) Audio", "Windows WASAPI", 2, 2, 0.01),
    dev(47, "Focusrite USB ()", "Windows WDM-KS", 8, 0, 0.01),
]


def test_best_pair_prefers_the_interface_on_the_fastest_shared_host_api():
    inp, out = best_pair(DEVICES)
    assert inp is not None and out is not None
    assert inp.host_api == "Windows WASAPI"
    assert out.host_api == "Windows WASAPI"
    assert inp.name == SCARLETT and out.name == SCARLETT


def test_best_pair_keeps_both_ends_on_one_host_api():
    """A duplex stream cannot straddle two host APIs, so the pair must match."""
    devices = [d for d in DEVICES if not (d.host_api == "Windows WASAPI" and d.max_output_channels)]
    inp, out = best_pair(devices)
    assert inp.host_api == out.host_api


def test_a_bare_name_resolves_to_the_best_host_api_not_the_lowest_index():
    # This is the bug that made the app open DirectSound: three devices share
    # this exact name and MME/DirectSound come first in the list.
    assert find_by_name(SCARLETT, "out", DEVICES).host_api == "Windows WASAPI"
    assert find_by_name(SCARLETT, "in", DEVICES).host_api == "Windows WASAPI"


def test_a_saved_label_pins_an_explicit_choice():
    label = DEVICES[3].label("out")            # the DirectSound output
    resolved = find_by_name(label, "out", DEVICES)
    assert resolved.host_api == "Windows DirectSound"


def test_a_stale_label_still_pins_the_host_api():
    stale = f"{SCARLETT}  [Windows DirectSound, 99 ch]"
    assert find_by_name(stale, "out", DEVICES).host_api == "Windows DirectSound"


def test_an_unknown_host_api_in_a_label_falls_back_to_the_name():
    stale = f"{SCARLETT}  [Some Removed API, 2 ch]"
    assert find_by_name(stale, "out", DEVICES).host_api == "Windows WASAPI"


def test_missing_and_empty_names():
    assert find_by_name("", "out", DEVICES) is None
    assert find_by_name("A Device That Left", "out", DEVICES) is None


def test_direction_is_respected():
    assert find_by_name(SCARLETT, "in", DEVICES).max_input_channels > 0
    assert find_by_name(SCARLETT, "out", DEVICES).max_output_channels > 0


def test_labels_round_trip():
    for device in DEVICES:
        for direction in ("in", "out"):
            if (device.max_input_channels if direction == "in" else device.max_output_channels):
                assert find_by_name(device.label(direction), direction, DEVICES) is device


# ---------------------------------------------------------------------------
# Backend candidates
# ---------------------------------------------------------------------------
ASIO_DEVICES = DEVICES + [
    dev(28, "FL Studio ASIO", "ASIO", 2, 2, 0.011),
    dev(29, "Focusrite USB ASIO", "ASIO", 2, 2, 0.011),
]


def test_candidates_cover_every_route_to_the_interface():
    from acapella.audio.devices import candidates

    labels = [c.label for c in candidates(ASIO_DEVICES)]
    assert "ASIO" in labels
    assert "Windows WASAPI (exclusive)" in labels
    assert "Windows WASAPI (shared)" in labels
    # ASIO first: it is the only backend that reports latency truthfully.
    assert labels[0] == "ASIO"


def test_candidates_pick_the_users_interface_over_other_hardware():
    from acapella.audio.devices import candidates

    for c in candidates(ASIO_DEVICES):
        assert c.input_device.is_preferred_hardware, c.label
        assert c.output_device.is_preferred_hardware, c.label


def test_asio_candidate_lets_the_driver_choose_the_buffer():
    from acapella.audio.devices import candidates

    by_label = {c.label: c for c in candidates(ASIO_DEVICES)}
    # The Focusrite ASIO driver refuses any size but its own, so 0 (meaning
    # "driver decides") is the only thing that reliably opens.
    assert by_label["ASIO"].block_size == 0
    assert by_label["Windows WASAPI (shared)"].block_size == 256


def test_only_asio_reports_latency_we_can_believe():
    from acapella.audio.devices import candidates

    for c in candidates(ASIO_DEVICES):
        assert c.latency_is_trustworthy == (c.label == "ASIO")


def test_candidates_skip_half_duplex_host_apis():
    from acapella.audio.devices import candidates

    # WDM-KS here has an input but no output for this box, so it cannot host a
    # duplex stream and must not be offered.
    assert "Windows WDM-KS" not in [c.label for c in candidates(DEVICES)]


def test_asio_setup_is_described_once_not_twice():
    from acapella.audio.devices import describe_setup

    asio = ASIO_DEVICES[-1]
    text = describe_setup(asio, asio, False)
    assert text == "Focusrite USB ASIO (ASIO)"


# ---------------------------------------------------------------------------
# ASIO buffer sizes
# ---------------------------------------------------------------------------
def test_buffer_size_options_follow_the_drivers_granularity():
    from acapella.audio.asio import BufferSizes

    # The real Focusrite USB ASIO driver: starts at 8, steps by 16. 64 and 128
    # are NOT on that sequence, and offering them makes streams fail to start.
    sizes = BufferSizes(minimum=8, maximum=1024, preferred=560, granularity=16)
    options = sizes.options()
    # Every offered size sits on the sequence -- except the driver's own
    # preferred size, which on this driver does not (560 is not 8 + 16n). It is
    # kept anyway: whatever the driver calls preferred is by definition valid.
    assert all((v - 8) % 16 == 0 or v == 560 for v in options), options
    assert 560 in options
    assert min(options) >= 8 and max(options) <= 1024
    assert len(options) <= 12


def test_power_of_two_drivers():
    from acapella.audio.asio import BufferSizes

    sizes = BufferSizes(minimum=64, maximum=1024, preferred=256, granularity=-1)
    assert sizes.options() == [64, 128, 256, 512, 1024]


def test_buffer_milliseconds():
    from acapella.audio.asio import BufferSizes

    sizes = BufferSizes(64, 1024, 256, -1)
    assert sizes.milliseconds(480, 48000) == pytest.approx(10.0)


def test_asio_helpers_degrade_gracefully_without_a_driver():
    from acapella.audio import asio

    # A device index that is not an ASIO device must not raise.
    assert asio.buffer_sizes(9999) is None
    assert isinstance(asio.show_control_panel(9999), str)
    assert asio.describe(9999, 48000) == ""


# --------------------------------------------------------------------------- Blue Yeti
YETI_IN, YETI_OUT = "Microphone (Yeti Stereo Microphone)", "Speakers (Yeti Stereo Microphone)"
#: This PC with the Focusrite unplugged: a motherboard "virtual mixer" and an RTX Voice
#: filter look like soundcards, and the app used to pick the virtual mixer over the Yeti.
YETI_PC = [
    dev(1, "Microphone (Yeti Stereo Microph", "MME", 2, 0, 0.09),
    dev(7, "Speakers (Yeti Stereo Microphon", "MME", 0, 2, 0.09),
    dev(30, "Speakers (Sonic Studio Virtual Mixer)", "Windows WASAPI", 0, 2, 0.003),
    dev(31, YETI_OUT, "Windows WASAPI", 0, 2, 0.003),
    dev(33, "Microphone (Sonic Studio Virtual Mixer)", "Windows WASAPI", 2, 0, 0.003),
    dev(36, "Microphone (RTX-Audio Point)", "Windows WASAPI", 2, 0, 0.003),
    dev(39, YETI_IN, "Windows WASAPI", 2, 0, 0.003),
    dev(41, "Speakers (Realtek(R) Audio)", "Windows WASAPI", 0, 2, 0.003),
]


def test_a_blue_yeti_is_chosen_over_virtual_devices():
    inp, out = best_pair(YETI_PC)
    assert inp.name == YETI_IN and inp.host_api == "Windows WASAPI"
    assert out.name == YETI_OUT, "monitor through the Yeti's own headphone jack"


def test_a_yeti_with_no_output_on_that_api_falls_back_to_real_speakers_not_a_virtual_mixer():
    devices = [d for d in YETI_PC if d.name != YETI_OUT]
    inp, out = best_pair(devices)
    assert inp.name == YETI_IN
    assert out.name == "Speakers (Realtek(R) Audio)"


def test_the_focusrite_still_wins_when_both_are_plugged_in():
    inp, out = best_pair(YETI_PC + DEVICES)
    assert inp.name == SCARLETT and out.name == SCARLETT


def test_benchmark_candidates_never_pair_a_yeti_with_a_focusrite():
    from acapella.audio.devices import candidates

    for c in candidates(YETI_PC + DEVICES):
        assert "yeti" not in c.input_device.name.lower() and "yeti" not in c.output_device.name.lower(), c.label
    for c in candidates(YETI_PC):
        assert "Yeti" in c.input_device.name and "Yeti" in c.output_device.name, c.label


def test_a_saved_focusrite_that_is_unplugged_resolves_to_nothing_so_the_yeti_is_picked():
    assert find_by_name("Focusrite USB ASIO  [ASIO, 2 ch]", "in", YETI_PC) is None
