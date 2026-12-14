"""Musicality gates, measured the way tools/musicality_audit measures them (its own metrics, not the
engine's evaluator), with limits set from real music: held-out Bach chorales, the God Rest Ye arrangement and
the sheet-music Mary Did You Know (see tools/musicality_audit/out/report.md).

Each gate is a defect the audit found by ear and by number (Dec 2026):

* the bass is the lowest voice (references: above another voice 0.8-1.5 % of the time; pop styles were 30 %);
* backing voices do not tangle (references 0.07-0.42 crossings a bar; pop styles were 1.1-1.7);
* the song ends at home: the bass on the tonic under the tune's last note when the tune ends on it
  (Bach 73 %, a naive I-IV-V harmoniser 92 %; pop styles were 8-23 %);
* no minor 9th over the bass except on a dominant (Bach 0.9 % of beats; jazz was 10 %);
* melody ideas read as idiomatic as real tunes, within a margin (the co-writer was 1.9 bits/note worse).
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "tools" / "musicality_audit"
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(ROOT / "tools"))

import metrics as M  # noqa: E402
import run_audit as RA  # noqa: E402

STYLES = list(RA.STYLES)


def _melodies():
    out = [("twinkle", RA.TWINKLE, 4, 0.0, 0, "major"), ("ode", RA.ODE, 4, 0.0, 2, "major")]
    gr = [t for t in RA.harmonize_tests(quick=True) if t[0].startswith("God Rest")]
    if gr:
        name, mel, num, origin, tonic, mode, _ref = gr[0]
        out.append(("godrest", mel, num, origin, tonic, mode))
    return out


MELODIES = _melodies()


def _measure(kind, style, mel, num, origin, tonic, mode):
    if kind == "cowriter":
        voices, _ch = RA.engine_voices(mel, num, origin, tonic, mode, style)
    else:
        voices, _ch = RA.wizard_voices(mel, num, origin, tonic, mode, style)
    voices = RA.order_voices([(n, v) for n, v in voices if v])
    return M.harmony_metrics(voices, "Melody", tonic, mode, num, origin)


@pytest.fixture(scope="module")
def measured():
    out = {}
    for kind in ("cowriter", "wizard"):
        for style in STYLES:
            out[(kind, style)] = [_measure(kind, style, *m[1:]) for m in MELODIES]
    return out


@pytest.mark.parametrize("kind", ["cowriter", "wizard"])
@pytest.mark.parametrize("style", STYLES)
def test_the_bass_is_the_lowest_voice(measured, kind, style):
    worst = max(m["bass_above_share"] for m in measured[(kind, style)])
    assert worst <= 0.03, f"{kind}:{style}: the bass is above another voice {worst:.0%} of the time"


@pytest.mark.parametrize("kind", ["cowriter", "wizard"])
@pytest.mark.parametrize("style", STYLES)
def test_backing_voices_do_not_tangle(measured, kind, style):
    mean = statistics.mean(m["crossings_per_bar"] for m in measured[(kind, style)])
    assert mean <= 0.5, f"{kind}:{style}: {mean:.2f} voice crossings a bar"


@pytest.mark.parametrize("kind", ["cowriter", "wizard"])
@pytest.mark.parametrize("style", STYLES)
def test_the_song_ends_at_home(measured, kind, style):
    # every test tune ends on its tonic, so the last chord is I in root position
    home = [m["final_bass_tonic"] for m in measured[(kind, style)]]
    assert all(home), f"{kind}:{style}: the bass ends on the tonic in {sum(home)} of {len(home)} tunes"


@pytest.mark.parametrize("kind", ["cowriter", "wizard"])
@pytest.mark.parametrize("style", STYLES)
def test_no_minor_ninth_over_the_bass(measured, kind, style):
    worst = max(m["b9_over_bass"] for m in measured[(kind, style)])
    assert worst <= 0.03, f"{kind}:{style}: a minor 9th over the bass on {worst:.0%} of beats"


@pytest.mark.parametrize("kind", ["cowriter", "wizard"])
@pytest.mark.parametrize("style", STYLES)
def test_no_semitone_rubs_against_the_tune(measured, kind, style):
    # the a cappella reference rubs on 12 % of its melody beats (clusters); hymn references 2 %
    worst = max(m["melody_semitone_clash"] for m in measured[(kind, style)])
    assert worst <= 0.12, f"{kind}:{style}: a semitone against the melody on {worst:.0%} of its beats"


def test_melody_ideas_are_close_to_real_tunes():
    """Continue (bars 3-4 from bars 1-2) on held-out folk tunes and chorales, judged by the audit's corpus
    model (trained on music the app's own model never saw): the first idea within 1 bit/note of the real
    continuation on average, and far from a random walk."""
    model, _n = RA.train_melody_model([m for _n, m, *_x in RA.melody_tests(quick=True)])
    rows = RA.run_melody(model, quick=True)
    real = statistics.mean(r["real_ic"] for r in rows)
    top = statistics.mean(r["top_ic"] for r in rows)
    rand = statistics.mean(r["random_ic"] for r in rows)
    assert top - real <= 1.0, f"ideas {top:.2f} bits/note vs real {real:.2f}"
    assert rand - top >= 3.0
