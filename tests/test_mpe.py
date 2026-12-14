"""MPE end to end with a simulated Lightpad: rotated member channels, per-note bend /
CC74 / pressure, release velocity, the zone and bend-range RPNs; two notes bending
independently; the single-channel fallback; playback encoding round-trips."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.midi import mpe  # noqa: E402


def lightpad_stream():
    """Two fingers: C4 on channel 2 glides up 2 semitones, E4 on channel 3 glides down 1;
    each with its own slide and press; lifted at different speeds."""
    msgs = []
    msgs += [(0.0, m) for m in mpe._rpn_messages(0, (0, 6), 15)]          # MCM: lower zone, 15 members
    msgs += [(0.0, m) for m in mpe._rpn_messages(1, (0, 0), 48)]          # member bend range +/-48
    msgs += [
        (0.10, bytes([0x91, 60, 90])),                       # strike C4 on ch 2
        (0.12, bytes([0x92, 64, 70])),                       # strike E4 on ch 3
        (0.20, mpe._bend_msg(1, 2.0, 48.0)),                 # glide C4 +2
        (0.20, mpe._bend_msg(2, -1.0, 48.0)),                # glide E4 -1
        (0.25, bytes([0xB1, 74, 100])),                      # slide C4
        (0.25, bytes([0xB2, 74, 20])),                       # slide E4
        (0.30, bytes([0xD1, 127])),                          # press C4
        (0.30, bytes([0xD2, 40])),                           # press E4
        (0.50, bytes([0x81, 60, 110])),                      # lift C4 fast
        (0.60, bytes([0x82, 64, 10])),                       # lift E4 slowly
    ]
    return msgs


def decode(stream, mapping=None):
    dec = mpe.MpeDecoder(mapping or mpe.preset_for("Lightpad BLOCK"))
    for t, m in stream:
        dec.feed(m, t)
    return dec, dec.flush(1.0)


def test_the_lightpad_preset_is_mpe():
    m = mpe.preset_for("Lightpad BLOCK LKVK")
    assert m.mode == "mpe" and m.member_bend_range == 48
    assert m.route("bend") == "mpe:bend" and m.route("cc74") == "mpe:slide"
    assert m.route("pressure") == "mpe:press" and m.route("release") == "mpe:lift"
    assert m.route("velocity") == "mpe:strike"
    assert mpe.preset_for("Keystation 49").mode == "single"
    assert mpe.DeviceMapping.from_dict(m.to_dict()) == m


def test_five_dimensions_per_note_and_independent_bends():
    dec, notes = decode(lightpad_stream())
    c4, e4 = notes
    assert (c4.pitch, e4.pitch) == (60, 64)
    assert (c4.velocity, e4.velocity) == (90, 70)                         # strike
    assert (c4.release_velocity, e4.release_velocity) == (110, 10)        # lift
    assert abs(c4.bend[-1][1] - 2.0) < 0.01 and abs(e4.bend[-1][1] + 1.0) < 0.01   # glide, independent
    assert abs(c4.slide[-1][1] - 100 / 127) < 1e-3 and abs(e4.slide[-1][1] - 20 / 127) < 1e-3
    assert c4.press[-1][1] == 1.0 and abs(e4.press[-1][1] - 40 / 127) < 1e-3
    assert abs(c4.bend[-1][0] - 0.10) < 1e-9                              # seconds after its own start
    assert (c4.start, c4.end, e4.end) == (0.10, 0.50, 0.60)
    assert dec.zone_members == 15
    for kind in ("note", "velocity", "release", "bend", "pressure", "cc74"):
        assert kind in dec.activity


def test_zone_wide_bend_adds_to_every_note():
    stream = lightpad_stream()[:-2] + [(0.4, mpe._bend_msg(0, 1.0, 2.0)), (0.5, bytes([0x81, 60, 64])),
                                       (0.6, bytes([0x82, 64, 64]))]
    _dec, (c4, e4) = decode(stream)
    assert abs(c4.bend[-1][1] - 3.0) < 0.01 and abs(e4.bend[-1][1] - 0.0) < 0.01


def test_bend_range_comes_from_rpn0():
    stream = [(0.0, m) for m in mpe._rpn_messages(1, (0, 0), 24)] + [
        (0.1, bytes([0x91, 60, 100])), (0.2, mpe._bend_msg(1, 12.0, 24.0)), (0.3, bytes([0x81, 60, 64]))]
    _dec, (note,) = decode(stream)
    assert abs(note.bend[-1][1] - 12.0) < 0.01


def test_single_channel_fallback_treats_it_as_a_keyboard():
    mapping = mpe.preset_for("Lightpad BLOCK")
    mapping.mode = "single"
    mapping.master_bend_range = 2.0
    stream = [(0.1, bytes([0x90, 60, 100])), (0.1, bytes([0x90, 67, 100])),
              (0.2, mpe._bend_msg(0, 1.0, 2.0)), (0.3, bytes([0x80, 60, 64])), (0.3, bytes([0x80, 67, 64]))]
    dec = mpe.MpeDecoder(mapping)
    for t, m in stream:
        dec.feed(m, t)
    a, b = dec.flush(1.0)
    assert abs(a.bend[-1][1] - 1.0) < 0.01 and abs(b.bend[-1][1] - 1.0) < 0.01   # one bend for both


def test_velocity_curves():
    soft, hard, lin = (mpe.velocity_curve(n) for n in ("soft", "hard", "linear"))
    assert soft(40) > lin(40) > hard(40) and lin(40) == 40 and soft(127) == hard(127) == 127
    custom = mpe.velocity_curve("custom", [(64, 100)])
    assert custom(64) == 100 and custom(32) == 50 and custom(127) == 127


def test_playback_encodes_back_exactly():
    _dec, notes = decode(lightpad_stream())
    as_dicts = [{"pitch": n.pitch, "start": n.start, "end": n.end, "velocity": n.velocity,
                 "release_velocity": n.release_velocity,
                 "expression": {k: getattr(n, k) for k in mpe.CURVES}} for n in notes]
    enc = mpe.MpeEncoder("mpe", 48.0)
    stream = enc.setup() + enc.encode(as_dicts)
    _dec2, again = decode(stream)
    for a, b in zip(notes, again):
        assert (a.pitch, a.velocity, a.release_velocity) == (b.pitch, b.velocity, b.release_velocity)
        assert abs(a.start - b.start) < 1e-9 and abs(a.end - b.end) < 1e-9
        for name in mpe.CURVES:
            va = mpe.value_at(getattr(a, name), 0.3)
            vb = mpe.value_at(getattr(b, name), 0.3)
            assert abs(va - vb) < 0.01, (name, va, vb)
    channels = {m[0] & 0x0F for _t, m in enc.encode(as_dicts) if m[0] & 0xF0 == 0x90}
    assert len(channels) == 2 and 0 not in channels            # rotated onto member channels


def test_single_channel_playback_follows_the_newest_note():
    notes = [{"pitch": 60, "start": 0.0, "end": 1.0, "velocity": 100, "expression": {"bend": [(0.5, 2.0)]}},
             {"pitch": 64, "start": 0.2, "end": 1.0, "velocity": 100, "expression": {"bend": [(0.5, -1.0)]}}]
    out = mpe.MpeEncoder("single", 2.0).encode(notes)
    bends = [m for _t, m in out if m[0] == 0xE0]
    assert len(bends) == 1                                    # the older note's bend is merged away
    assert all(m[0] & 0x0F == 0 for _t, m in out)


def test_the_built_in_synth_bends_two_notes_independently():
    import numpy as np

    from acapella.dsp import synth

    sr = 48000
    up = synth.SynthNote(0, sr, 60, 100, (("bend", ((0, 0.0), (sr // 2, 2.0))),))
    down = synth.SynthNote(0, sr, 67, 100, (("bend", ((0, 0.0), (sr // 2, -2.0))),))
    plain = synth.SynthNote(0, sr, 60, 100)
    assert np.allclose(synth.voice(plain, sr, "organ"),
                       synth.voice(synth.SynthNote(0, sr, 60, 100, ()), sr, "organ"))   # parity kept

    def peaks(audio):
        spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), n=len(audio) * 4))
        freqs = np.fft.rfftfreq(len(audio) * 4, 1 / sr)
        top = sorted(np.argsort(spec)[-40:], key=lambda i: -spec[i])
        found = []
        for i in top:
            if all(abs(freqs[i] - f) > 8 for f in found):
                found.append(float(freqs[i]))
        return sorted(found[:2])

    mix = synth.render([up, down], sr, sr, "organ")
    first = peaks(mix[2000:sr // 2 - 2000].astype(np.float64))
    second = peaks(mix[sr // 2 + 2000:sr - 2000].astype(np.float64))
    c4, g4 = 261.63, 392.0
    assert abs(first[0] - c4) < 3 and abs(first[1] - g4) < 3
    assert abs(second[0] - c4 * 2 ** (2 / 12)) < 3          # C4 up to D4
    assert abs(second[1] - g4 * 2 ** (-2 / 12)) < 3         # G4 down to F4, at the same time


def test_slide_and_press_shape_the_built_in_synth():
    import numpy as np

    from acapella.dsp import synth

    sr = 48000
    quiet = synth.voice(synth.SynthNote(0, sr // 2, 60, 100, (("press", ((0, 0.0),)),)), sr, "organ")
    loud = synth.voice(synth.SynthNote(0, sr // 2, 60, 100, (("press", ((0, 1.0),)),)), sr, "organ")
    assert np.max(np.abs(loud)) > 3 * np.max(np.abs(quiet)) * 0.9
    dark = synth.voice(synth.SynthNote(0, sr // 2, 60, 100, (("slide", ((0, 0.0),)),)), sr, "organ")
    bright = synth.voice(synth.SynthNote(0, sr // 2, 60, 100, (("slide", ((0, 1.0),)),)), sr, "organ")

    def upper_share(x):
        spec = np.abs(np.fft.rfft(x))
        f = np.fft.rfftfreq(len(x), 1 / sr)
        return spec[f > 400].sum() / spec.sum()
    assert upper_share(bright) > upper_share(dark) + 0.2
