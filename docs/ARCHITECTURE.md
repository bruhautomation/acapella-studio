# Acapella Studio — Architecture

A section-oriented DAW for building a cappella recordings from a MIDI score.

## Why this stack

| Need | Choice | Reason |
|---|---|---|
| Low-latency I/O on the Scarlett 2i2 | `sounddevice` (PortAudio) with **every** Windows host API enabled | Electron/Web Audio cannot reach ASIO or WASAPI-exclusive at all — this is why the app is native Python, not a web app. See *Choosing a backend* below. |
| Pitch/time editing of vocals | Custom **TD-PSOLA** engine (numpy) | Time-domain PSOLA preserves formants for free on monophonic voice, and one engine does *both* pitch correction and time quantization from a single warp+ratio map. |
| Pitch detection | `librosa` pYIN (optionally `torchcrepe` later) | Robust, probabilistic voicing decision. |
| Effects, mastering, VST3 | `pedalboard` (Spotify, JUCE-backed) | Studio-grade built-ins (EQ, comp, reverb, limiter, convolution) *and* hosts the user's own VST3 plugins. C++ speed. |
| MIDI | `mido` + custom part extractor | Tempo map, markers, per-track/channel/voice separation. |
| UI | **PySide6** + `pyqtgraph` | Single process with the audio engine; pyqtgraph draws waveforms and pitch curves at 60fps. |
| Loudness | `pyloudnorm` | LUFS targets on export/mastering. |

## The performance model: offline render + thin realtime transport

Python cannot safely run a 16-track mixer with effects inside a 5 ms audio callback.
So it doesn't.

- **Render thread (background)** applies clip edits → pitch/time correction → track FX →
  bus FX → master chain, offline, into a single float32 stereo buffer. `pedalboard` is C++,
  so a 4-minute song renders in ~1-3 s and a single section in well under a second.
- **Audio callback (realtime)** only does: slice the pre-rendered buffer, add the click,
  add direct input monitoring, copy to output, and push the input block into a recording
  ring buffer. Constant, tiny, allocation-free.
- Any parameter change invalidates only the affected clips/region; the renderer patches
  that region and hot-swaps it. Playback never stops.

Cache keys are content hashes, so re-opening a project doesn't recompute anything.

## Choosing a backend

The PortAudio binary that ships with `sounddevice` already contains an ASIO
backend; it is simply not loaded unless `SD_ENABLE_ASIO` is set *before*
`sounddevice` is imported. `acapella/__init__.py` sets it, so importing any part of
the package is enough. The ASIO build is a superset — WASAPI, WDM-KS, DirectSound
and MME are all still there — so enabling it costs nothing when no ASIO driver
exists.

Which backend is actually fastest is a property of the driver, so the app
**measures rather than assumes** (`Studio.benchmark_backends`). Every route to the
interface is opened in turn and judged on dropouts, then jitter, then reported
latency. On the development machine the ranking was genuinely surprising, which is
the whole argument for measuring.

Two things make the absolute numbers untrustworthy, and the app says so in the UI:

* ASIO drivers must report true latency by specification. PortAudio's figure for the
  Windows APIs is an estimate, and in shared mode it omits the system mixer.
* PortAudio's *advertised* latency (`Stream.latency`) is a conservative guess that
  overstated reality by 3-4x here. The app instead reads the driver's own ADC/DAC
  timestamps out of the callback, discards the settling period, and takes a median.

The only measurement that cannot be fooled is the loopback chirp in
`acapella/audio/calibrate.py`, and an explicit calibration always overrides the
automatic estimate. It is stored as a sample count plus the rate it was measured
at (`ProjectSettings.latency_samples_rate`), because a sample count alone means
nothing once the rate moves — and it does move: `devices.negotiate()` exists to
follow the interface's own control panel. `Studio.manual_latency_samples` scales
the figure so the *duration* that was measured survives, and `latency_summary()`
says it was converted rather than presenting it as a fresh measurement. A project
saved before the rate was recorded reads 0 there and is left as it was.

ASIO's own quirks are handled in `acapella/audio/asio.py`: buffer size belongs to
the driver (the Focusrite one refuses every size but its own, so the app requests
"driver decides"), and `PaAsio_ShowControlPanel` opens the driver's window. Those
entry points are not declared in `sounddevice`'s CFFI bindings, so they are reached
with ctypes against the same DLL — Windows maps it once per path, so PortAudio's
state is shared.

## Signal chain

    take (raw wav)
      → trim / fades / clip gain
      → per-note level and mute      (applied to the source, so note times still
                                      line up with the analysis)
      → time warp   (quantize: onsets → MIDI reference or grid)     ┐
      → pitch curve (correct: f0 → MIDI reference or scale)         ├ one PSOLA pass
      → formants    (clip-wide shift × a per-note curve)            ┘
      → track FX chain (pedalboard)            ← cached per part (post-FX buffer)
      → fader, pan, volume/pan automation, MIDI↔sung blend   (never invalidates the cache)
      → group bus (e.g. "Choir", "Leads")  + bus FX
      → master chain → loudness limiter → output / export

## Package layout

    acapella/
      core/     project model, sections, tracks, clips, takes, undo, persistence;
                clip_edit.py: move / trim / split / duplicate / fade / comp
      midi/     MIDI import, tempo map, markers, part & voice separation
      audio/    device manager, transport, realtime engine, recorder, click, latency cal
      dsp/      f0 & onset analysis, note segmentation, PSOLA, correction, quantize, render
      fx/       plugin registry, chains, presets, buses, mastering, metering
      ui/       Qt app: transport, arrangement, section navigator, pitch editor, mixer, FX rack
      util/     cache, hashing, logging, config

Project files are a folder: `song.acap` (JSON) + `audio/` (takes) + `render/` (cache).
Takes are never modified — every edit is non-destructive and recomputed.

## Clips, takes and note identity

A clip is a window (`source_start`..`source_end`) onto an immutable take. Pitch
analysis runs once per **take** and is sliced for each clip, and every per-note edit
(pitch offset, bypass, hand-slid timing) is keyed by the note's start time *in the
take* — so splitting, trimming or comping a clip never renames a note, and each edit
simply ends up in whichever clip still contains its note. Projects saved before this
(schema < 3) are re-keyed on load.

Two kinds of seam, two crossfades: a **split** joins a take to itself, so the halves
overlap by 4 ms with a *linear* crossfade that sums back to the original exactly; a
**comp** joins two different performances, which are uncorrelated, so its seams use an
*equal-power* crossfade to keep the level from dipping. Each clip carries the shape of
each of its fades.

Clips are filed under the section they overlap most, not the one their start falls
in — a take begins in its count-in, which belongs to the previous section.

## Editing a note

Everything the user decides about one note is a single `NoteEdit` record on the clip
(schema 4), keyed by that note's start time in the take: pitch, time, vibrato, drift,
formant, gain, mute, bypass. One record per note rather than a dictionary per
parameter, because the note is the thing being edited and each tool writes one field
of it. `None` means "follow the clip's own setting", which is deliberately different
from an explicit zero — flattening a note's vibrato completely is a decision, and has
to survive a round trip.

**A hand edit is an instruction, not a suggestion.** It is applied exactly: never
scaled by Strength, never clipped by the "Max move" guard, with or without a written
note under it, and whether or not automatic correction is on. Each of those three
rules was at some point silently discarding edits, which makes the editor feel
broken in a way no error message explains.

Three rules the DSP has to follow for any of that to hold:

- **Split the pitch curve into exactly two parts** — the line with vibrato removed,
  and the vibrato — correct the line, add the vibrato back. Any third remainder term
  gets added on top of the target and pushes corrected notes off the pitch they were
  aimed at.
- **Separating vibrato takes about one cycle** (200 ms). The retune window is shorter
  on purpose, and using it here leaves most of the wobble in the "line", so asking to
  flatten a note barely does anything.
- **An onset only counts as a new note if the level dips** (3 dB). Vibrato sweeps the
  harmonics across the formants, so the level wobbles once per cycle; without this a
  strongly sung note is cut into one fragment per swing, and each fragment is then
  tuned to a different semitone. Note boundaries are judged on a running-median,
  vibrato-free copy of the pitch curve.

## Rendering the span you are listening to

Part audio after effects is cached per part for the whole song, so moving around a
finished mix is a slice rather than a render. The cost lands on the *first* render
after an edit: changing one clip drops that part's buffer, and rebuilding it end to
end is what stands between an edit and hearing it.

So a request narrower than half the song renders only its own window, cached under a
span-aware key; anything wider builds (and reuses) the whole-song buffer as before.
The part's effects start cold at the window's edge — a reverb tail reaching into it
is missing until the full render lands behind it and replaces it, which is the same
trade the focused preview already makes.

Measured at 192 kHz, four parts, 96 beats, 60-second takes:

| | before | after |
|---|---|---|
| level edit → eight bars audible | 1.42 s | **0.45 s** |
| pitch edit → eight bars audible | 3.14 s | **2.19 s** |
| eight bars, nothing changed | 0.29 s | 0.29 s |

Each clip inside that window was still processed end to end, so a two-bar preview
pitch-shifted a minute of singing. A windowed request now processes only the stretch
of each clip that lands in it:

| 192 kHz, 4 parts, 96 beats, 60 s takes | before | windowed parts | windowed clips |
|---|---|---|---|
| pitch edit → eight bars audible | 3.14 s | 2.19 s | **0.55 s** |
| level edit → eight bars audible | 1.42 s | 0.45 s | **0.52 s** |

Three things make that delicate, and each is handled explicitly in
`clip_audio_window`: grains carry phase across their boundaries, so the slice takes
a margin either side and trims it back; a time map means the output window is *not*
a fixed stretch of the recording, so the source range is found through the map and
the map handed to PSOLA is rebased on both axes; and the result is approximate at
its edges, so it is never stored as the clip's cached audio — the full render behind
it stays the authority.

> **How this fails.** Every bug found while building it was quiet: a plausible mix at
> a plausible level, with the audio in the wrong place. Writing the windowed audio at
> the clip's offset instead of the window's wrote 7% of the samples and read them from
> the wrong point; writing it at the window's start instead of the clip's entry left
> the total level *identical* and every note early. Assert how energy is distributed
> across the span, never just its level.

> **A trap worth knowing.** `full_length()` includes a two-second tail that no
> request ever asks for, so "does this request reach `full_length()`" is never true.
> A whole-song test written that way never fires, the whole-song buffer is never
> built, and a fader move quietly becomes a re-render.

## Sibilants

A note exists where the pitch track is voiced, so an "s" is not a note — it is the
gap between two of them. Sibilants therefore get their own spans on the analysis,
found from a per-frame measure of how much energy sits above 4 kHz.

Brightness rather than loudness or voicing, because both of the cheap signals get it
backwards. Measured on sung material:

| | voiced | level | brightness |
|---|---|---|---|
| sung vowel | 100% | 0.289 | 0.004 |
| sibilant, loud | 0% | 0.117 | 0.989 |
| sibilant, quiet | 34% | 0.041 | 0.989 |
| breath, quiet | 19% | 0.033 | 0.612 |
| breath, loud | 0% | 0.111 | 0.620 |

A quiet sibilant is *quieter* than a loud breath, and reads as *more* voiced than a
quiet breath — so a detector built on either would de-ess breaths and miss the
consonants it was aimed at. Brightness parts them with room on both sides of the
0.80 threshold. Level is used only to reject silence.

The pass costs about 0.28 s of a 7.1 s analysis on a 60-second take (pitch detection
is 6.1 s of that), and runs once per take, so it was not worth optimising.

**De-essing** compares each sibilant against the median level of the notes around it,
and reduces anything above `SIBILANT_TARGET_RATIO` (0.7) of that down to it. The ratio
is the whole point: an "s" is broadband noise, so it measures *below* a sung vowel even
when it is piercing. Measured on sung material, a piercing "s" sits at 0.97 of the
median note and a comfortable one at 0.54 — so a rule of "louder than the singing"
never fires at all, which is exactly how the first version failed.

Sibilant edits reuse `NoteEdit`, keyed by span start in take time with an `s` prefix so
they cannot collide with a note beginning on the same millisecond. The renderer needs
its own pass over `analysis.sibilants` for them: `apply_note_gain` walks
`analysis.notes`, and a sibilant is not a note, so without that pass the edit is stored
perfectly and changes no audio at all.

**Editing another part from the pitch editor.** The ghosts drawn behind the note being
edited are real notes on real clips, so each `Ghost` carries its clip id, its note key,
and the `shift` that converts back to that clip's own time. Selection is therefore a
*pair* — `selected_clip_id` with `selected_key` — and never a key alone. That is not
defensive: a note key is a time into a take, so two parts recorded from the song's start
have *identical* keys, and comparing keys alone lights up this part's note when you
select another part's. A test caught exactly that.

Every edit method takes the owning clip id, with `_target_clip("")` meaning "the clip on
screen", which is how the single-clip callers still read. A ghost edit leaves this clip's
correction curve untouched, so it redraws instead of rebuilding the curve, and the edit is
read back off the owning clip while the ghost is drawn — there is nothing to re-gather.
Hit testing tries this part's own notes first, because a ghost is drawn thinner and
picking purely by area would hand it an overlapping click.

Two traps worth keeping. The macros (`level_notes`, `de_ess`) act on the *selected*
clip: aiming another part's key at this clip writes an edit matching no note at all. And
a ghost selection must not outlive the ghosts — turning "Other parts" off, or muting that
part, would otherwise leave the next arrow key editing something no longer drawn.

## Two ways it clicked

Neither was the DSP, and both were in how audio was *handed over* rather than how it was
made.

`engine.preview()` installs a one-shot audition by rebinding `_preview`. Replacing a
buffer that was still playing dropped it at whatever amplitude it had reached — and
since dragging a note auditions about twelve times a second, and scrubbing fires a 90 ms
grain every 80 ms, almost every preview was cut off mid-flight. The 6 ms taper on the
audition itself only helps a buffer allowed to reach its end. A replaced preview now
leaves a short ramped tail that the callback mixes alongside the new one. One
subtlety, learned from a test that failed: only fade a preview that has actually
sounded. Fading one whose position is still zero invents a discontinuity instead of
smoothing one, and layers a phantom voice under the new audition — exactly what
"replaces rather than layers" exists to prevent.

`patch_mix` splices a partial re-render into the playing mix. The audio callback reads
that buffer without a lock, as an audio thread must, so a patch lands underneath a read
already in progress; and a partial render begins with a cold master chain, so its first
samples do not match what they replace. Both seams are now equal-power crossfaded.

## What a per-edit render actually costs

Measured at 192 kHz, four parts, 46 seconds: **389 ms per edit, now 263 ms**. Worth
recording because four plausible theories were wrong first — PSOLA, the note blobs
(13 ms of a redraw), the master FX chain (0 ms), and focusing the render on the edited
clip, which was built, measured at *twice as slow* (the focused pass is extra work
spliced in **before** the full render, not instead of it), and reverted.

The real costs were both full-length array passes:

* `_mix_down`'s no-automation fast path built `column_stack([mono*l, mono*r]).astype()`
  — two song-length temporaries, a third for the stack, a fourth for the cast. Four
  ~35 MB allocations per track per edit. It now writes into one preallocated array:
  181 ms → 81 ms, sample-identical.
* `measure()` filled `RenderResult.levels` on every render, 48 ms for the plain peak
  pass alone. Its only consumer is the export dialog's summary, so off the export path
  it is skipped entirely and `Levels()` defaults to −120 dB — silence rather than a
  plausible-looking wrong reading.

Per-track meter envelopes (~28 ms) are left alone on purpose: the mixer really does read
them, and that is not a good trade.

## How this codebase is kept honest

Almost nothing here fails loudly. The de-esser stored its edits perfectly and
changed no audio; a windowed render wrote 7% of its samples at a plausible level; a
take came off the wrong microphone in silence; the count-in click was dead code that
looked like a working feature. So the tests that matter never ask "did something
happen" — they ask "did *this* happen, against a baseline differing only by the change".

Four things enforce that beyond ordinary unit tests.

**Windowed renders must match full ones** (`test_windowed_agreement.py`). This is the
bug family the renderer keeps producing, and every instance has been silent. Rather
than another one-off test, it asserts the property directly for a range of edits, and
compares *energy profiles* per block rather than totals — comparing totals is exactly
what hid the placement bug, which kept the level identical while sliding every note
early. The window's first and last 60 ms are excluded, because its edges are
approximate by design: the effects and the grain train both start cold there.

**A golden fingerprint** (`test_golden_render.py`) renders a fixed song and compares
per-block loudness and the share of each block's energy in five bands. Two things about
it were learned by measurement, both after the test looked finished:

* It first used a spectral centroid, which was **inert** — low-passing the whole mix at
  2 kHz moved it 146 Hz against a 220 Hz tolerance, so a change that sounds like singing
  through a wall passed. Band shares replaced it.
* The fixture then had **no energy** below 250 Hz or above 6 kHz, because `voice_like`
  band-passes a sawtooth through three formants and strips the fundamental. Nothing can
  detect a change in a range with no energy in it. The fixture now has a bass part,
  per-note fundamentals and consonants, and all five bands carry signal.

As measured, it now catches any level change ≥3%, any low-pass at or below 16 kHz, and
any high-pass at or above 60 Hz, while an unchanged render reproduces at exactly 0.0000
drift. `scratchpad/golden_sensitivity.py` is how those numbers were obtained; a golden
test nobody has tried to break is a test that only manufactures confidence.

**Performance budgets** (`test_performance.py`, marked `bench`) are absolute thresholds
with roughly 3× headroom over measured values, excluded from the default run. They are
tripwires, not service levels.

**Invariants nothing else states** (`test_invariants.py`) — chiefly that the engine and
the project measure time at the same rate. `Studio.clocks_agree()` makes it checkable,
and `open_audio` warns if it is ever false.

The suite runs under `pytest -n auto` in about a minute. The speed is the lesser
benefit: distributing tests across processes changes their order, and the first parallel
run immediately failed a de-ess test that had passed serially for weeks — its fixture
drew from a shared module-level generator, so the audio it received depended on how many
tests had drawn before it, and it sat close enough to the sibilant detection floor for
that to decide the result. Fixtures that synthesise noise seed their own generator per
call for this reason.

## Counting a singer in

Recording begins *before* the downbeat: `start_recording` sets
`record_beat = start_beat - preroll` with no clamp, so at the top of the song the
transport starts at a negative frame. That is safe at every stage, and each stage was
checked rather than assumed — `engine._pos` is documented "frames from song start; may
be < 0", `_mix_playback` guards `pos + frames <= 0`, `click.count_in_positions()` returns
negative offsets by design, and `_render_track_uncached` places a clip with
`lo = max(0, at)` and reads `audio[lo - at : hi - at]`, so a clip starting before zero
skips into its own audio instead of being misplaced. The old `max(0.0, ...)` clamp is why
the first section had no count-in at all.

The click is re-issued per take from `start_recording`, because a count-in is relative to
where *this* take begins. `set_click_from_tempo` has always accepted `count_in_bars`, but
its only caller (`refresh_click`) never passed one, so the branch was dead code and the
pre-roll was silent everywhere — which on later sections is worse than it sounds, since
you get the waiting time with nothing to count you in.

One invariant this relies on: clicks are positioned in **engine** frames, while transport
positions come from `project.settings.sample_rate`. They agree because `open_audio` sets
both from the same negotiation. Nothing asserts it, and a test that fakes `audio.ready`
without opening a device will see the two clocks disagree.

`_takes_from_recording` splits the captured multichannel file into one mono take per
armed part and then deletes the raw capture — it is scratch, and at 192 kHz a
multichannel one is enormous. A part asking for an input the device does not have is
still clamped to the highest available channel, because that is all that can be done with
the audio in hand, but it now records a warning naming both inputs rather than silently
handing back a take from the wrong microphone.

## Beat Box

Three layers, each testable on its own, with nothing in the DSP knowing what a
project is.

**Detection** (`dsp/beatbox.py`) has its own transient detector instead of reusing
the sung-note one. That one deliberately ignores level changes under 3 dB so that
vibrato cannot shatter a held note — exactly the caution that would swallow a soft
hi-hat. Onsets are refined to the first *sample* reaching 20% of the hit's local
peak; placing them on an RMS frame would bias every hit late before quantizing had
started. Classification is readable rules on three features: share of energy below
200 Hz, spectral centroid, and time to fall 20 dB.

Measured on synthetic mouth sounds — deliberately not the drum kit, which would be
circular: onsets within about 1 ms, 100% on the right sixteenth under ±50 ms of slop
at 100 BPM, and 96% on the right drum, every miss at the snare/hi-hat boundary.
Those sounds are idealised, so 96% is a ceiling. The hand editor is not optional.

A hit in the first ~20 ms of the analysed audio used to be missed outright: there
was no quieter moment before it to rise out of, and trimming latency can easily put
a hit exactly there. The first lookback window now compares against the recording's
10th-percentile level. Padding the signal with silence would have been simpler and
wrong — every real take starts in room noise, and silence-to-noise is itself a large
rise, so it would have reported a hit at the start of every recording.

**Model.** `DrumHit.beat` is the *performed* position. Quantizing — `grid_division`,
`strength` and `swing`, with the same meanings as `QuantizeSettings` — is applied on
playback in `dsp/patterns.py` and never written back, so the grid can change after
the take. A `Pattern` is defined once and placed by `PatternClip`s, FL Studio's
model, so an edit reaches every placement; `make_pattern_unique` copies one off.

Two rules keep it predictable. A hit belongs to its nearest grid *line*, and it is
the line that wraps into the loop, so a "b" sung a hair early plays on the downbeat
rather than at the end of the pattern. And hits outside a pattern's span are kept
but not played, which makes resizing non-destructive: shortening two bars to one
hides bar two instead of folding it onto bar one.

**Recording, then converting.** Every take becomes an ordinary clip, beat tracks
included. The first design turned a beat track's take straight into a pattern, and
real use showed why that was wrong: there was no waveform to see, and the pattern
was sized to the section, so beatboxing past its end was dropped. On top of that,
`start_recording` always punched out a beat after the section ended. Now plain
Record runs until stopped (`punch_out=False`); only the Workflow board's
record-this-section passes `punch_out=True`.

Conversion is explicit: `convert_clip_to_beatbox`, `convert_clips_to_beatbox` and
`convert_track_to_beatbox`, each one undo step. `_beatbox_for_clip` detects on
`renderer.clip_source(clip)`, which already has latency and trims removed, and
places hits through the tempo map from the clip's start, so a count-in at negative
beats lands correctly. The pattern spans from the bar holding the first hit to the
bar holding the last — sized to the performance, never to a section. Drums go on
the clip's own track and the clip is muted, not deleted.

While recording, the callback folds each block's peak into a fixed summary of
`REC_PEAK_COLUMNS` columns (`engine.recording_peaks()`), which
`Studio.recording_view()` exposes, so the arrangement draws the take growing at
true level. Bounded on purpose: as an unbounded one-float-per-block list it was
360k entries eight minutes into a take at 192 kHz, and reading and drawing it
took 17.5 ms of every 33 ms GUI frame — holding the GIL that the Python audio
callback needs every 1.33 ms, so the second half of a long take glitched and the
dropped input blocks were written into it as silence. It is now 0.12 ms a frame
at any take length, for 0.31 µs more per block in the callback. When the columns
fill, neighbouring pairs are folded together with `max` and each column covers
twice as many blocks; peaks are never averaged, so a transient keeps its level
and its place.

**Rendering.** `render_clip` counts every hit's frame from the song's start and
renders any hit still ringing into the window, so a windowed render is
sample-identical to the full one. `Renderer.track_key` digests each placement *and*
the pattern it plays — digest only the placement and a step edit changes the model
while the old drums keep playing. Patterns render on any track holding a placement,
not only beat tracks, so the renderer never drops drums silently if the two disagree.

**A pre-existing bug this exposed.** `render_track` returned the whole-song buffer
uncut whenever a request counted as "the whole song" but asked for less than its
full length — a short tail was enough. Parts on the choir bus survived, because bus
sums are sized from whatever arrives; a part routed straight to master crashed the
mix. Beat tracks go to master, but so would a lead vocal. It was found by a probe
that varied the routing, after reasoning had said the golden test should crash too
and it did not. `_window_of` now returns a view, so there is no copy on a path that
runs for every part on every render, and makes a zero-padded copy only when the
window runs past the end of the buffer — a case that used to come back short.

**The window.** Drum blocks are picked up, dragged and edited on any track, since
converted drums land on whatever track held the recording; clicking empty space to
paint stays a beat-track gesture so a click on a singing lane still moves the
playhead. Right-click empty space offers **Add drums here** on any track.

**The kit: the singer's own sounds.** `Pattern.sounds` is a list of `DrumSound`
(lane, take id, start, end) — a *reference* into a take, not a copy of its audio,
so a kit costs nothing to save and a sound can be re-cut without re-recording. A
drum with no sound plays the synthesised voice. No schema bump: `from_jsonable`
defaults the missing field, and an older project opens with an empty kit.

`dsp/kit.py` chooses and prepares. `choose_sounds` keeps, per drum, the hit
scoring highest on confidence × loudness × room before the next onset (a confident
kick with a hat sung over its tail is a bad sample), sliced from 4 ms before the
attack to the drum's length or the next onset. `prepare` fades both ends and scales
to the synthesised kit's 0.9 peak, so velocity means the same with either kit.
`_beatbox_for_clip` harvests at conversion, storing take-relative times (the clip's
`source_start` added back). `Renderer.drum_sound` slices and caches by
(take, start, end, rate); `pattern_voices` hands `render_clip` a lane → array map.
The window invariant is unchanged — `render_clip` still counts every trigger from
song frame zero and includes tails ringing in — and is tested with sampled voices.
`track_key` already digests the pattern, so changing the kit is a cache miss.

**Re-dubbing one sound.** `start_sound_dub(pattern, lane)` starts an ordinary
capture with a `"dub"` entry in the recording context and an automatic punch-out
after `DUB_SECONDS`. `_takes_from_recording` sees the entry and hands off to
`_dub_from_recording`, which keeps the *loudest* hit whatever it was classified as
(asked for a kick, the singer made a kick), writes a take with no clip, and sets
that one sound as one undo step. Nothing heard: no take, a warning, nothing changed.

**The Beats view** (`ui/beats_view.py`) is the pitch editor's second view.
`beats_for_clip` finds the pattern made from the clip's take and the placement that
says where its beat one sits against the recording (same track and audible
preferred). Marks are placed through the tempo map from that placement: a ring at
the performed beat, a dot at `grid.quantize(beat)`. Edits go through `move_hit`,
`delete_hits` and `add_hit`, each one undo step via `_pattern_edit`, with beats
clamped inside one pass so a drag never hides a hit (see `in_span`). A drag has a
sideways deadzone so changing drum does not retime.

Pattern edits emit `"patterns"` rather than `"project"`, so a step
toggle refreshes the arrangement and Beat Box instead of rebuilding every panel.
The arrangement keeps pattern selection in its own set, because `selected_ids()`
filters against `project.clips` and would silently discard blocks. And Del and M are
action shortcuts, which never reach the canvas's `keyPressEvent`, so they are
handled in `ArrangementView.delete_selected` and `toggle_mute_selected`, where they
actually arrive.

## What the 2026-09-15 code review found

Three reviewers worked in parallel — the realtime engine, rendering, and the
project's data and history — and reproduced each finding with a script. The
reproductions live on as `tests/test_review_fixes.py`.

**Undo is decided at commit, not at begin.** `Session.begin` now records a pending
snapshot. `commit` compares it with the project: unchanged means no undo step,
and redo survives. That one change removed every "Ctrl+Z does nothing" step at
once: no-op trims, renames to the same name, section and score edits that moved
nothing. `begin(label, merge=True)` marks a continuous control, and repeats of
the same label within a second fold into one step. Faders, pan, clip gain,
correction and quantize sliders, and effect knobs use it; a fader drag used to
be two hundred steps, which pushed every earlier edit off the stack. Effects
edits used to happen *before* any `begin`, so there was nothing to undo to; the
rack now hears `aboutToChange` first. Undo and redo go through
`Studio.undo`/`redo`, which refuse while recording and refresh the click. The
window reloads the inspector and pitch editor after them.

**What a step costs (2026-09-23).** Deciding at commit meant *two* whole-project
dumps per edit, on the GUI thread: 105 ms each on a 1.29 MB song, so one fader
notch cost 239 ms and a slider sweep froze the window for 38 s. Three changes,
none of them visible to a caller. `begin(label, merge=True)` asks
`_folds_into_open_step` whether this tick will merge into the step already on the
stack; if it will, it pushes a marker with no snapshot and `commit` returns
without serialising, so a 50-tick gesture costs two dumps instead of a hundred.
`commit` keeps the snapshot it made and `_before()` hands it to the next
`begin` — anything that changes the project outside a begin/commit pair (a save,
which stamps `modified`; undo; redo; a cancelled edit) drops that baseline.
Steps are held zlib-deflated at level 1 (14x on project JSON for 5 ms, against
the 158 ms `_restore` already spends rebuilding dataclasses) and history is
bounded by `UNDO_BYTES` as well as by `UNDO_LIMIT`, because 200 steps of a real
song held 259 MB. `commit()` now returns whether it pushed a step — the stack
depth cannot say, once it has saturated at the limit — and `Session.group()` is a
context manager that makes a command built out of other commands one Ctrl+Z.

**Saving.** Save As copies `audio/` to the new folder; takes are resolved
relative to the project, so the copy used to be silent. Automatic saves back up
at most every five minutes, so 30 backups now reach back hours rather than
three minutes. A damaged `song.acap` opens from the newest readable backup,
with `Session.recovered_from` set.

**Takes.** Take files are named with the next free number and a collision
check. Two parts whose names cleaned up to the same string, or a take recorded
after a deletion, used to overwrite an existing WAV. `Take.kind == "sound"`
marks audio kept only for a drum kit: dub takes, and a deleted part's takes
that a kit still plays. They stay out of take lists, and `takes_for` skips them.
A take stopped before the count-in finished is discarded instead of muting the
good take. "Recording" on the board is restored before the take commits, so undo
returns to the real status. If a part disappears mid-take, the raw capture is
kept.

**Recording safety.** A dub or a second Record while a take is open used to
overwrite the open take's context, so the take was finished as a dub and its
file deleted. Both now refuse, and a context is only published once
`engine.start_record` succeeds. Play and Seek are ignored during a take. A
punch-out sets a flag that the window's timer finishes on the GUI thread
(`Studio.service`), which also notices a lost stream. Scripts without a GUI still
finish on the engine's helper thread.

**The engine.**
- **Writer failures:** the writer keeps draining its queue after an error, and the end marker has a timeout, so Stop can no longer hang. The queue now holds about 20 s of blocks.
- **Dropped blocks:** paid back to the file as silence, so the rest of the take stays in time. A partial take is returned with `RecordResult.warning`.
- **Clicks:** the callback crossfades on start, stop and seek, at the loop seam, and under any new mix or patch. `_xfade` holds the old material tagged with the mix that replaced it, so a callback between the two rebinds leaves it alone.
- **Loop:** split at its end, sample-accurate.
- **Previews:** one `_Voice` object per audition, so buffer and position can't be read out of step.
- **Click track:** `(positions, accents)` as one tuple, published by a single rebind, and read into locals once per block. As two attributes a callback could see the new positions against the old accents and index past the end of the shorter array — an `IndexError` in the audio callback, which PortAudio answers with `paAbort`.
- **NaN:** removed from mixes and output; the meters use `fmax`.
- **Count-in:** its clicks replace the song's own clicks in their span, instead of doubling them. A `Record` the engine refuses puts the song's own click back before re-raising, or the metronome would click off the beat grid for the rest of the session.
- **Latency:** every callback appends one delta; the median and spread are computed every `LATENCY_STATS_EVERY`-th callback, a hard cap rather than "unless it has settled" — a driver whose jitter sits above `LATENCY_STABLE_SPREAD` never settles, and paid 0.133 ms of statistics in every block for the session. The latency figure is taken when a take starts, and the 3.5 s wait runs once per session.
- **Rate-dependent lengths:** `_recompute_rate_dependent()` derives the declick, patch-seam, preview-tail and meter-decay figures, and both `__init__` and `configure()` call it. Computed once in `__init__` they stayed at the constructor's 48 kHz, so at 192 kHz every fade was a quarter of its intended length — Studio always builds `AudioEngine()` at the default rate and the real one only arrives later, through `configure()`.
- **Meters:** the peak hold is a time constant (`METER_FALL_DB_PER_SECOND`), not a per-block coefficient, which made the hold depend on the block rate. Clipping is also *latched* (`input_clipped`, `output_clipped`, cleared by `clear_clip()`): one clipped block is 1.33 ms at 192 kHz and the GUI looks every 33 ms, so no decay rate can guarantee it is seen.
- **Devices:** `Studio.available_devices(refresh=True)` closes the engine before `list_devices(True)` — that is `Pa_Terminate`/`Pa_Initialize`, which destroys the engine's stream underneath it — and reopens afterwards, finishing an open take first. Every other device-releasing path in the Audio dialog already brackets itself this way.

**Rendering.**
- **Sample-rate changes:** take audio is cached by take and rate. Keyed by take alone, a rate change played the song at the wrong speed and wrote that audio to the disk cache under correct-looking keys. `RENDER_CACHE_VERSION` retires those entries, and the rate-change check compares against the engine rather than the settings the dialog had already overwritten.
- **Hand-slid notes:** a slide now holds the music around the note. Anchors are placed far enough out to absorb the shift, because legato leaves no gap. Before, one slid note delayed the rest of the clip.
- **Previews:** windowed renders apply clip fades (`_fade_window`), skip PSOLA when the full render would, and skip clips that cannot reach the window.
- **Exports:** always slice the whole-song buffers. A section bounce stops at the section end with a 20 ms fade, instead of a hard-cut two-second "tail" of the next section. Whole-song bounces fade over their tail, 16-bit files get seeded TPDF dither, and a mix that would clip says so.
- **Crossover:** the de-esser and multiband crossover is a true LR4; the old 4th-order Butterworth pair summed to +3 dB.
- **Bus pan:** a bus is panned as a balance (unity at centre). This changed the golden fingerprint by exactly √2 on every block and nothing else, and it was re-blessed after checking that.
- **Stems:** same-named parts get unique stem names.
- **PSOLA:** a clip shorter than one pitch period passes through instead of vanishing.

**Found but not changed.**
- Pitch detection's 55 Hz floor, below a low bass's range. Lowering it changes every analysis, so it needs real bass takes to judge.
- `track_key` including the song length.
- Windowed PSOLA not phase-locked to the full render; its edges are crossfaded.
- Stereo plugin output folded to mono.
- A bus cannot feed another bus.
- `MasterSettings.limiter_enabled` is not wired to anything.
- `save_project` remembering song settings as machine-wide preferences.

## Where bar 1 is

`TempoMap.bar_origin_beat` says which beat bar 1 starts on. Bars were pinned to
beat 0, so a song that does not begin on a bar line — a pickup, or a MIDI export
that simply starts late — put every bar line, section edge and snap point out by
that much. Ben's file starts on beat 3 of a 4/4 bar, which is what made sections
impossible to draw where the music is.

Only `bar_to_beat`, `beat_to_bar` and so `format_position` read it; beat↔time
conversion is untouched, so nothing stored moves when it changes. Bars before
bar 1 are negative, which is what a pickup and a count-in are. Old projects load
with 0.0 and behave exactly as before.

The importer sets it from the *phase* of the first note (`_bar_origin`), not its
beat: a song whose first note is two and a half bars in still has bar 1 near the
start. `Studio.set_bar_origin` is one undo step and refreshes the click; Song
settings and the ruler's right-click menu both reach it.

**Sections** are no longer bar-only. `RulerCanvas.snap_division()` picks bar,
beat, 1/8 or 1/16 from the zoom, the drag preview uses the same value (it used to
draw a bar line while Alt dropped the edge elsewhere), and Alt means free
placement. `MIN_LENGTH` is a quarter beat rather than a whole one, so a half-bar
turnaround is expressible. `split_section` takes a division too.

**The count-in** counts back from where recording begins, beat by beat, through
the tempo map (`click.count_in_positions`). It used to measure from an earlier
bar line and round to whole beats, so a section starting off a bar line got the
wrong number of clicks, spaced off the grid, with silence before them.

## Rehearsing, inputs and keeping takes (2026-09-16)

**Inputs.** `ProjectSettings.default_input_channel` is the input every part
records from; `Track.use_default_input` (default True) says a part follows it,
and `Studio.input_channel_for(track)` is the only place the choice is resolved:
recording, dubs, the channel count opened on the device, and monitoring
(`service()` points `engine.monitor_channel` at the armed part's input — it was
input 1 regardless). The default is also a preference (`AUDIO_KEYS`), so it
carries to new songs. Old projects' imported parts alternated In 1 / In 2; they
now follow the default until broken out, which is what was asked for.

**Rehearsing.** `Studio.rehearse(section, track)` is the workflow board's click:
arm only that part (one undo step, none if already so), loop the section in
Loop mode, seek to its start. `ProjectSettings.others_level` scales every
non-armed part in `Renderer.render` when anything is armed and the render is not
for export — applied after the cached track buffers, so moving the slider costs a
remix, not a re-render of effects.

**Where the song starts.** `Studio.set_song_start(pickup_beats, add_silence)`.
Without silence it sets `bar_origin_beat` to the first music plus the lead-in.
With silence, `_shift_song` moves notes, markers, tempo changes after beat 0,
clips, takes, drum placements, sections (the first one reaching back to 0) and
automation together by `pad - first`, where `pad` fills the rest of bar 1, and
resets the origin to 0. Time signatures are bar-indexed and unaffected.

**Keeping a take.** `finish_recording` seeks back to the context's `start_beat`,
records `last_take` (ids, section, the undo depth after the record step) and
emits `"take-finished"` — not for drum-sound dubs. The window asks through
`MainWindow.take_prompt` (replaceable in tests). `discard_last_take` undoes the
record step when it is still on top of the stack, which restores the older
take's mute and the board status exactly, clears redo, and moves the file to
`audio/discarded`; otherwise it removes the takes and clips directly.
`Preferences.ask_keep_take` turns the question off.

## Beatboxing: processed and sliced

Two ways of using one take, not a sequence.

**Processed** (`dsp/tighten.py`) keeps the recording and edits it in place. Hits
come from the same transient detector as slicing; each one's slice runs to the
next hit or its own ring-out. A hit that has been moved, silenced or levelled is
lifted out of where it was played — both ends faded, the hole feathered — and
laid down at its target. Nothing else is touched, so a take with nothing asked of
it returns the identical array (`apply` returns its input). State lives on the
clip: `beat_edits` keyed by time in the *take* (like note edits, so trimming and
comping keep them) plus `beat_quantize`, `beat_division` and `beat_swing`.
Quantizing is computed against the song's own bar grid, so it lands on the lines
the ruler draws, and it is applied at render time — the take on disk is never
rewritten. `clip_audio_window` returns None for such a clip: tightening moves
audio across the whole take, so a window of the source cannot produce it.

**Sliced** is the sampler already described: one clean sound per drum, triggered
from a `Pattern`. `PitchEditor` shows processed; the Beat Box tab shows sliced;
`sliceRequested` → `convert_clip_to_beatbox` → `openBeatBox` is the door between
them.

## Transport: song or loop

`ProjectSettings.play_mode` is "song" or "loop", FL Studio's song/pattern switch,
shown as two buttons in the transport. Space obeys it: loop plays the selected
section round and round, song plays from the playhead to the end. L flips it.
`Studio.set_play_mode` also arms the engine's loop, and is not an undo step —
it changes what Play does, not the song.

"To the end" is enforced rather than assumed: `Studio.play` with no `to_beat` and
no loop passes `Studio.song_end_frame()` as the engine's `_stop_at`. The callback
only ever leaves `PLAYING` through `_stop_at`, so without one the transport ran on
through silence indefinitely and the arrangement scrolled the song off screen.
`song_end_frame()` takes the score's end plus `PLAY_TAIL_SECONDS` rather than
`engine.mix_frames` alone, so pressing Space while the first render is still
running does not stop the transport before the music it is about to produce; a mix
that reaches further still wins.

## Wheel and scrubbing

Ctrl+wheel zooms everywhere, anchored on the cursor: the arrangement's zoom kept
the anchor beat but re-centred it (so the song jumped sideways on every notch),
and the piano roll did not touch the scroll bar at all. The pitch editor
intercepts the wheel — pyqtgraph zooms on every turn by default — so a plain
wheel scrolls in time, Shift scrolls in pitch, and Ctrl zooms. The Beats view
does the same. A seek or scrub from the Pitch tab now moves the arrangement's
playhead and scrolls it into view (`MainWindow._seek_from_editor`).

## The MIDI importer

Six ways notes were lost, all found by counting note-ons in a file against notes
in the finished parts:

* **Note pairing.** `open_notes` held one start per (channel, pitch), so a pitch struck again before its note-off overwrote the first start and the file's note-offs then closed the wrong notes. A file that re-strikes a pitch on the same tick lost *every* note in the track. It is a FIFO queue now, oldest note closed first. One of Ben's files went from 2587 to 3360 beats of note length.
* **Voice splitting.** The cost of a voice that was still singing was just pitch distance, so an entrance under a held note joined that voice and `enforce_monophony` then chopped the held note back. A busy voice now costs `VOICE_BUSY_COST`, which also fixes staggered entries and rolled chords.
* **Crushed notes.** A note trimmed to nothing was kept as a 0.0001-beat stub, which `score_edit.normalise` silently deleted on the first edit — so the import count lied. Anything under `MIN_NOTE_BEATS` is dropped at import.
* **Grace notes and runs.** `collapse_to_line` dropped every note in an onset group, including notes that merely started nearby and never overlapped. It keeps those now.
* **Channels.** One track carrying several channels became one part, so drums on channel 10 counted as a voice and spread through the lower parts. Tracks are split per channel, and drum channels arrive with `is_drums` and are excluded by default.
* **Thinning.** A chord with more notes than voices kept the top N, losing the bass. It keeps the outer voices instead.

## The pitch editor without modes

It had six tool buttons (Pitch, Vibrato, Drift, Formant, Level, Separate), and what
a drag on a note did depended on which was lit. Now every gesture means one thing:
drag moves (pitch and time together, one undo step via `_move_note`), right-click
toggles `NoteEdit.mute` ("delete", drawn dashed), double-click splits or joins
(`_separate_at`). The other per-note fields are sliders for the selected note,
coalesced on a 350 ms timer into one undo step (`_slider_moved` / `_flush_sliders`,
flushed before any selection change). `bypass` is still in the model and the
corrector, with no gesture of its own.

Ben's report was "it's not clear if the waveform or note is moving, it doesn't go
where you think it will". Three causes, all fixed:

* **A retuned note was drawn at its sung pitch.** Only the correction curve moved,
  so on release the shape snapped back to where it started. Notes are now drawn,
  and hit-tested, at `note.midi + edit.pitch`.
* **Nothing on screen held still during a drag.** The dragged note now leaves a
  dashed outline where it was, its own segment of the corrected curve travels with
  it (the main curve is blanked over that span), and a label states the move.
* **A right-button drag on empty space zoomed the view** — pyqtgraph's default —
  and an axis lock chose pitch *or* time from the first 6 px. Right-presses are
  always consumed now, and the axis lock is replaced by a 12 px sideways deadzone
  before time moves at all.

Also fixed on the way: an analysis finishing on the worker thread replaced the
correction with one built from the note edits as they were when it *started*, and
could arrive for a clip no longer open. `_analysis_ready` now drops results for
other clips and rebuilds the curve from the current edits.

## Harmony voices

A harmony is not an edit to a note, it is an **additional** one, and that distinction
decides the whole design. The pitch curve is a function of time — it can hold one value
per instant — so "this note also sounds a fifth higher" cannot be expressed by bending
it. The note has to be rendered a second time and summed.

`NoteEdit.harmonies` is a list of semitone offsets (schema 5, no `_migrate` block needed:
an absent value takes the dataclass default). `adds_voices()` folds into `touched()`,
without which `prune_note_edits()` would quietly delete a harmonised note's record the
moment anything called it.

`harmony_voices()` runs one PSOLA pass per **distinct interval**, not per note: a third
added to twenty notes is one extra pass, and `_span_gate` decides which notes hear it.
Each voice rides the main ratio curve multiplied by the interval, so a retuned note takes
its harmony with it rather than drifting away from itself; with no correction on the clip
it falls back to a flat curve at the interval.

The gate is where the care is. Note spans are **input** time and the rendered voice is
**output** time, and those differ the moment anything is retimed — so each edge goes
through `time_map.to_output()` rather than being assumed. Placing a windowed buffer by
assumption is a mistake this renderer has made before and it is silent: plausible level,
wrong audio. Edges are tapered so the voice does not click in and out.

Both render paths carry it. `clip_audio` sums the voices after PSOLA but *before* the
clip gain and fades, so they inherit both and land in the cached audio;
`clip_audio_window` does the same with the rebased local map, `origin=take_lo` and the
window's own `output_duration`. `needs_harmony` also joins that path's early-out test,
or a harmonised clip would take the "nothing to do" exit and the voices would appear only
when the whole clip was rendered.

`_clip_key` digests `clip.note_edits`, and `digest()` walks dataclass fields via
`to_jsonable`, so the new field invalidates cached audio for free.

## The EQ

`acapella/fx/eq.py` hand-writes RBJ-cookbook biquads and runs them through
`scipy.signal.sosfilt`, rather than wrapping pedalboard's filters as the other EQ
builtins do. That is the whole design decision, and the reason is the display:
`response_db()` and `ParametricEq.process()` read **the same coefficients**, so the
drawn curve is the filters rather than an approximation of them. Pedalboard's
`HighpassFilter`/`LowpassFilter` expose only a cutoff, so drawing their response would
mean guessing at someone else's filter design — and a graphic EQ whose curve disagrees
with its audio is worse than one with no curve, because it gets believed. (There is
precedent either way: the de-esser and multiband compressor are already hand-written
because pedalboard lacks the primitives.)

The module deliberately has no dependency on `fx/builtins.py` — it exports a
`param_table()` of plain tuples that the registry turns into `ParamSpec`s. That keeps
the import one-way so the editor can import the DSP for drawing without a cycle.

Settings live as flat keys (`b3_freq`, `b3_gain`, …) in the existing
`params: dict[str, float | str | bool]`. Six fixed bands, not a growable list: presets,
undo, the chain fingerprint and the project file all already understand a flat dict, and
a nested blob would break that machinery for nothing. Band *type* uses `ParamSpec`'s
`choices`, so rubbish in a saved file is refused rather than reinterpreted as a float.

`ParametricEq` is stateless per call, like every other processor here. The renderer runs
windows and whole songs through the same chain, so a filter carrying state between calls
would make a windowed render differ from a full one — the same trap as everywhere else in
this codebase.

`EqEditor` is the one effect with a custom editor. `SlotWidget` otherwise builds a
`ParamSlider` per parameter, which for this effect would be twenty-four sliders: a true
rendering of the settings and a useless way to use an EQ. It is passed the project's
sample rate from `FxRack.refresh`, because biquad warping near the top of the range
depends on it and drawing everything at 48 kHz would quietly break the promise above.

## Detecting the key

`acapella/dsp/key.py` builds a pitch-class histogram from the notes the analyser already
found and correlates it against the Krumhansl–Kessler major and minor profiles. It is a
separate module from `analysis.py` deliberately: that one measures a single monophonic
take, while this is theory over a whole arrangement. Working from detected notes rather
than a chroma transform of the audio is both cheaper and better here — for a cappella
material the pitch track already *is* the thing a key is made of.

`Studio.detect_key` gathers the spans and returns a `Key | None`; it never writes. The
score's key feeds pitch correction as `scale_root`/`scale_type`, so replacing one the
singer chose deserves to be a visible decision — callers use `set_key`, which is already
one undo step and already a no-op when unchanged. The Song settings button fills the
combo boxes for the same reason: writing on detect would make Cancel a lie.

Three rules about which material votes, each of which would otherwise be a quiet wrong
answer rather than a failure:

* **Only clips, never takes.** `project.takes` keeps every take ever recorded, rejected
  ones included, so walking it would let an abandoned take choose the key. Muted clips
  are out too — they are not the song.
* **Weight by the overlap with the clip, not `note.duration`.** `slice_analysis` keeps a
  note straddling a clip's edge at its true start and end, so a note almost entirely
  trimmed away would otherwise vote at full strength.
* **Weight by confidence as well as length**, so a note the detector was unsure of counts
  for less.

And two conditions before it will answer at all. Total weight (`MIN_WEIGHT`, in seconds
of confident singing) is the obvious one — but it is not sufficient, and a test proved
it: a held C and a held G, three seconds each, clear it easily and correlate with C major
at **0.81**, while being equally the opening of several other keys. So there is a second
condition on how many distinct pitch classes carry real weight (`MIN_CLASSES`), because a
key is a claim about seven degrees, not two. An empty or perfectly even histogram returns
`None`, which is a real answer: it correlates with every key alike, and picking the first
would report a confident C major from silence. A cold take costs a full pYIN pass, hence
`cached_only` for callers that must not block.

## Note separation

Automatic segmentation is a guess, and a wrong boundary is not cosmetic: every
per-note edit made afterwards lands on the wrong stretch of audio. So the guess is
editable. `Take.note_splits` adds a boundary the analyser missed and
`Take.note_joins` dissolves one it invented, both in seconds into the take — they
describe the *recording*, so splitting, trimming or comping a clip cannot lose them.
`analysis.resegment()` applies them on top of the analysis and re-measures each
resulting note from the pitch track, so a note cut in two reports the pitch of each
half rather than inheriting an average.

Caching is in two layers on purpose:

    raw key      = audio identity + sample rate      → the pYIN pass (memory + disk)
    analysis key = raw key + the take's separations  → the resegmented notes (memory)

Moving a boundary changes only the second key, so it costs a list operation rather
than a fresh pitch detection over the whole take. Clip keys are built from the
analysis key, so clip audio invalidates by itself and nothing has to be cleared by
hand.

## Build phases

1. **Foundations** — env, deps, device probe, config, logging.
2. **Score** — MIDI import, tempo map, part/voice separation, sections. *(headless + CLI)*
3. **Transport** — ASIO engine, click, count-in, playback, recording, punch, take lanes,
   latency calibration.
4. **Correction** — pYIN analysis, note segmentation, PSOLA pitch correct + quantize,
   render cache.
5. **Mix** — FX chains, buses, master, VST3 hosting, metering, presets.
6. **UI** — the Qt application over all of it.
7. **Deliver** — export stems/sections/mix, project templates, packaging.
