# Musicality audit (separate from the app; changes no app code)

    python tools/musicality_audit/run_audit.py            # ~3 min with audio, ~15 s with --no-audio
    python tools/musicality_audit/run_audit.py --quick    # fewer test pieces

Needs: numpy, music21 (only for build_folk_corpus.py), pretty_midi, and for audio the `fluidsynth` CLI with a
General MIDI soundfont (FluidR3_GM.sf2) plus ffmpeg. Without them it still writes the numbers.

What it does, and why it is built this way:

* **Independent judge.** The co-writer ranks ideas with `theory/evaluate.py` / `phrases.score`, and the
  existing `tools/cowriter_eval.py` grades them with the same functions, so "beats Bach" only says the
  ranking agrees with itself. `metrics.py` imports none of that.
* **Judged against real music, not thresholds.** Every metric is also computed on the composer's own harmony
  (held-out Bach chorales, the God Rest Ye arrangement, the sheet-music Mary Did You Know texture) and on a
  deliberately naive I-IV-V-vi block-chord control. A style is in trouble when it is far from the
  references *and* worse than the naive control.
* **Melody judged by a corpus model.** `MelodyModel` (IDyOM-style n-gram over interval, duration and scale
  degree) is trained on ~1,600 Essen folk songs + training chorales, test tunes excluded. It scores how
  surprising each line is (bits per note): the real continuation, the co-writer's ideas, and a random walk.
* **Ears.** `out/audio/` has MIDI + MP3 of the same melody harmonised by the reference, the naive control
  and each style, and melody continuations (real / co-writer / random). The metrics only tell you where
  to listen.

Files: `metrics.py` (the measures), `run_audit.py` (test material, runs the app's engine, renders),
`report.py` (tables), `build_folk_corpus.py` (training melodies, cached in `cache/`), `refs/` (copies of
the reference projects). `_scratch/` is a temporary copy used to move the code into the analysis sandbox;
safe to delete.

## Listening guide (out/audio)

`harm_<melody>__<kind>.mp3`: kind = `reference` (the real harmony), `baseline` (naive control),
`cowriter_<style>` (a Harmonize card in that style), `wizard_<style>` (the Arrange wizard's default).
Melody in "Voice Oohs", centre; harmony in "Choir Aahs", panned.

Best comparisons:
1. Twinkle: `baseline` vs `cowriter_pop` vs `wizard_pop` vs `cowriter_jazz`
2. God Rest Ye: `reference` vs `cowriter_choral` vs `cowriter_pop` vs `cowriter_barbershop`
3. Ode to Joy: `baseline` vs `cowriter_contemporary` vs `wizard_pop`
4. Melody: `mel_<tune>__real` vs `__cowriter` vs `__random` (same lead-in, then bars 3-4)
