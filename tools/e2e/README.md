# Real-app smoke suite

Unit tests check pieces. This drives the real Acapella Studio window and the real audio engine the way a
singer would, records what the engine actually plays, and checks the sound: the notes are the right
pitches, the click keeps going, the fader is heard, a patch change is heard, a reopened song sounds
the same.

## Run it

Close Acapella Studio first (the suite starts its own engine and uses the audio device).

```
.venv/Scripts/python.exe -u tools/e2e/smoke.py              # every workflow, about 10 minutes
.venv/Scripts/python.exe -u tools/e2e/smoke.py vst_patch    # just one (or several, by name)
```

Workflows: new_song_and_vocal, record_take, mixer, save_and_reopen, tune_a_take, vst_patch,
cowriter, arrange_melody, beatbox, practice.

Each run writes `tools/e2e/results/<time>/`: a screenshot per step, the captured audio (`*.wav`)
and `report.json` (steps, timings, pass/fail and usability findings). The exit code is 1 if any step
failed.

## Settings

- `ACAPELLA_E2E_CODE`: run another copy of the code (for example a clean `git archive` of HEAD when
  the working tree holds unfinished work). Default: this checkout.
- `ACAPELLA_E2E_SONGS`: where test songs are saved. Default: `projects/` in this checkout.
- `E2E_TIMEOUT`: seconds before a hung run dumps every thread's stack and exits (default 1800).

## Needs

- The built audio engine and the venv, as for running Acapella Studio itself.
- `vst_patch` needs Surge XT installed; it opens the plug-in window and clicks its patch arrow with
  real mouse input, so leave the mouse alone while it runs.
- The sounds it sings and beatboxes are generated in `fixtures.py`, so every check knows exactly
  what went in.
