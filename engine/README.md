# Acapella Studio real-time engine: Tracktion Engine proof of concept

A separate C++ audio-server process built on Tracktion Engine. The Python app drives it
over a localhost socket. It was measured on the same song against Acapella Studio's current engine,
which re-renders the mix in Python.

**Stage 1 verdict: go** (stage 2, built into the app, is described first below). Mixer changes reach the speakers within one or two audio blocks. The
current engine takes 0.3–9 s per change, and 10–30 s for an effect. The server uses 3–5 %
of one core and had no late callbacks. Details, caveats and the next stage are below.

## What's left / hardware checklist (all stages, 2026-12-01)

Everything below needs hardware that isn't connected to this PC (the Focusrite, a
MIDI keyboard, and a VST3 instrument that makes sound without a patch picked in
its own window). The software side of each item is already tested: against the
fake server, against the Yeti in WASAPI shared mode, and with offline parity
renders. These steps check the last part, on the real devices.

Before any of them: close FL Studio (it holds the Focusrite's ASIO driver), and
keep the default **shared** mode unless a step says otherwise.

### Focusrite (ASIO, multichannel)

**Plugged in during the final pass (Scarlett 2i2), with FL Studio closed.**
Verified here:
- The wizard opens it on "Focusrite USB ASIO".
- `record_check.py 5 --channels=2 --asio=...` gives a 4.98 s, 2-channel take with
  0 xruns.
- `live_check.py 8 --asio=...` plays Mary with 0 xruns at about 3 % CPU. A fader
  move and a mute reached the engine in 8–13 ms.

Still needs a person: singing into both inputs, the loopback latency
measurement, and the 64-sample glitch test.

1. **Audio > Set up audio...**: "Focusrite USB" is listed as *ASIO (the
   interface's own driver) — recommended* and opens.
2. Channels page: inputs 1 and 2 both move the meter, and the test tone comes out
   of the Focusrite.
3. Buffer page: run the glitch test at 128, then 64. Keep the smallest size that
   doesn't glitch.
4. Latency page: Measure with a loopback cable from output 1 into input 1
   (expect about 5–10 ms at 128).
5. Arm two parts on inputs 1 and 2, record 10 s, and check that each part got its
   own input.
6. Loop-record 4 passes of a section. They land in the take lanes; swipe-comp two
   of them, then Flatten comp. Undo brings it all back.
7. Play the Mary song for a minute at that buffer; the status bar shows no xruns.
   Then make the template mix: + Bus > Reverb return, SEND on two parts (one
   Pre). It should sound the same while playing as in an export of it.
8. Optional:
   `.venv\Scripts\python.exe engine\record_check.py 5 --channels=2 "--asio=Focusrite USB ASIO  [ASIO, 2 ch]"`
   (use the device label Audio settings shows).

### MIDI keyboard / controller

1. Plug it in, then add an instrument part (built-in synth, *Soft*). Arm it and
   play: you should hear the notes with no noticeable delay.
2. Record 8 bars. The notes appear in the Notes tab, and Undo removes them.
3. In the Mixer, right-click a part > MIDI learn: volume, then move a knob. The
   fader should follow. Forget MIDI controls clears it.
4. Try the FL Studio and Ableton Live schemes (Edit > Keyboard shortcuts...).
   F9 / Ctrl+L should record and loop as listed.

### VST3 instrument

1. Instrument part > Instrument... > Scan this PC. LABS is found as an
   instrument. Use Add plug-in... to link a `.vst3` from anywhere.
2. Pick LABS and choose a patch with **Edit sound...**. Play notes: you should
   hear LABS live, and the same sound when the part plays back and in an export.
3. A synth VST3 that sounds without a patch (e.g. Surge XT or Vital, if
   installed) confirms the same thing in one step.

### Known limits (not hardware)

- A keyed compressor or gate placed after a latency-adding slot in the *same*
  chain hears its key without that slot's delay on the real-time engine. Put
  dynamics first, as the templates do.
- One sidechain key per chain. The master can't be keyed.
- Bus-into-bus routing plays on the real-time engine. The classic engine's mix
  still sends every bus to the master.
- `pitch_shift` on the real-time engine is SoundTouch: close to pedalboard's, but
  not identical (see `engine/fx/PARITY.md`).
- Not built, by decision: an installer or packaging.

## Plan stage 5: workflow polish (2026-12-01)

| Feature | How | Verified |
|---|---|---|
| Shortcut schemes | `acapella/ui/shortcuts.py`. Every menu command is registered under its menu path ("Transport > Record section") with Acapella Studio's key. Its key is the user's own key (`prefs.shortcuts`), else the scheme's (`prefs.shortcut_scheme`: Acapella Studio, FL Studio, Ableton Live), else Acapella Studio's. `MainWindow.apply_shortcuts()` sets them all; undo and redo keep the platform's alternative keys when unchanged | `tests/test_workflow_polish.py`: no clashes in any scheme, and every command a scheme names exists |
| Editable shortcut list | Edit > Keyboard shortcuts...: scheme picker, search, one key box per command, "Reset my changes". A key used twice is named and OK is disabled | test; screenshot `results/polish/3_shortcuts_dialog.png` |
| Templates | `acapella/core/templates.py`. Built in: SATB choir, 5-part pop a cappella (the backing bus ducks under the lead through a keyed compressor), Vocal band. "Save as template" strips recordings, notes, automation and progress. Making a song from a template gives every part and bus a new id and rewrites outputs, sends, sidechain keys and part links | tests; screenshots 1 and 4 |
| Autosave and crash recovery | `acapella/core/recovery.py`. Each run keeps `running-<pid>.json` in `<settings>/recovery`, naming the open song. A never-saved song is also snapshotted there on the autosave schedule; saved songs already autosave into their own folder. A clean exit removes both files. At launch, a marker whose process is gone is offered back (Reopen / Not now) | tests (a dead pid, saved and unsaved songs, an empty marker cleared silently); screenshot 5 |

## Plan stage 4: sends, sidechain, plug-in delay compensation (2026-12-01)

| Feature | How | Verified |
|---|---|---|
| Sends and return buses | `Send` (target bus, level, pre/post, on) in `Track.sends`. Old songs open with none. Post-fader sends take the part after its fader, pan and automation. Pre-fader sends take it after its effects and before the fader, centred. A muted part sends nothing. Python: `Renderer.render` adds each send into its bus, and the bus's cache key includes the send. Server: each part is two `StrataStagePlugin`s (effects, then fader, `owner_add split`) with Tracktion `AuxSendPlugin`s between them (pre) or after (post), and an `AuxReturnPlugin` first on every bus (`sends` command; a level-only change is applied in place, without rebuilding the graph) | `tests/test_sends.py` (11). `scene_check.py --sends`: **−143 dB** (bypassed chains) |
| Mixer | "+ Bus" (Reverb return, Delay return, Empty bus); SEND on every part's strip opens the sends dialog (level, Pre, new return); right-click a bus to remove it, which reroutes its parts and drops its sends, undoably | test; screenshots `results/sends/` |
| Sidechain compressor and gate | DSP by a subagent: `acapella/fx/dynamics.py` and `SidechainDynamicsFx` in `engine/fx`, JUCE's algorithm with the envelope taken from the key. **Python and C++ bit-identical** in all 122 cases; keyed by its own input, each equals pedalboard exactly (`engine/fx/sidechain_parity.py`, `PARITY.md`). The key is the source part **after its effects and before its fader** (Ableton's "post FX"); a muted source keys nothing. Python: `Renderer._key_for` / `key_source`; the key is part of the keyed part's or bus's cache key; loops are caught. Server: a pre-fader aux send from the source into a hidden, muted `__key__<part>` track, which is the keyed stage's Tracktion sidechain source, read from its input channel 2 (`sidechain` command). UI: a Sidechain box on Compressor and Gate | `tests/test_sidechain_routing.py` (7), `tests/test_sidechain_fx.py` (31). `scene_check.py --sidechain`: a part, a bus, and a part keyed by a muted part: **−122 dB**. Keyed versus unkeyed differs by −2 dB on this song, so the key really is in use |
| Plug-in delay compensation | Stages report their chain's latency, and Tracktion lines up tracks, buses and aux sends. Tracktion doesn't compensate a sidechain input (measured: a key from a part with a 5 ms lookahead arrived exactly 220 samples late), so `Scene::alignKeys` works out from the routing how far each key and its stage's input are apart. The keyed stage then delays its signal (reported as latency) or its key. It runs before every play and render and on every key or latency change | `scene_check.py --pdc` (a 5 ms lookahead limiter on a part that sends and keys): with sends **−112 dB**; everything together (`--fx --sends --pdc --sidechain`) **−113 dB**. Before the fix: −28 dB |

Limits:
- One key per chain. The first live keyed slot wins; Tracktion has one sidechain
  input per plugin.
- Within one chain, a keyed compressor placed *after* a latency-adding slot
  (brickwall, pitch shift) gets its key without that slot's delay in C++, where
  Python is aligned. The templates and the tests put dynamics first.
- The master can't be keyed.
- In the Python renderer, buses still all go to the master; bus-to-bus routing
  exists only on the server.

## Plan stage 3: instruments and MIDI (2026-12-01)

| Feature | How | Verified |
|---|---|---|
| Instrument parts (`Track.kind = "instrument"`, `Track.instrument: InstrumentSlot`) | Play the part's score notes. The dry stem is rendered by `Renderer._instrument_dry`, so both engines, exports, the mixer and effects treat it like any part (mono, like every part) | `tests/test_instruments.py` |
| Built-in synth (`acapella/dsp/synth.py`) and its C++ twin (`engine/server/StrataSynth.h`) | Three sine partials and an ADSR, computed per sample in double precision from each note's own start | **parity −65 to −74 dB** on all four presets (`engine/synth_parity.py`). Found and fixed on the way: Tracktion hands MIDI timestamps to plugins in seconds, not samples |
| VST3 instruments | Classic engine and exports: pedalboard, rendered offline (`reset=False`, since renders run on a worker thread). Real-time engine live input: a Tracktion `ExternalPlugin` with the saved state restored | LABS (64-bit) loads and is detected as an instrument. It renders silence until a patch is chosen with **Edit sound...**, and there's no other VST3 instrument on this PC to confirm audible output |
| Plug-in scan and manual links (the user's request) | `plugins.scan(deep=True)` also searches the usual DAW and maker folders and the user's folders and linked files; `is_instrument` is learned and cached; VST2 `.dll` files are counted and explained. The picker has Scan / Add plug-in... / Add folder... / Edit sound... | tests (temporary folders); real scan on this PC: standard folders 1 VST3, deep scan 7 (LABS, Melodyne, Helix Native, ...), 23 VST2 seen; screenshot |
| Piano roll | The existing Notes editor (keyboard and grid, draw/select/snap/quantise) edits an instrument part's notes; "Edit this part's notes" opens it | screenshot |
| Live MIDI playing (real-time engine) | `midi_target`: a hidden `__midi__` track holds the instrument, takes every physical MIDI input, and routes into the part's track (through its chain, fader and pan; a stereo VST3 is summed to mono like the offline render). Follows the armed instrument part | routing checked live (no keyboard is connected here, so no notes were played) |
| MIDI recording | `record_start {"midi": true}` arms MIDI on the hidden track; `record_stop` returns the notes (seconds), which the Studio writes into the part as an overdub in one undo step. MIDI-only takes need no audio input | tests (fake server + Studio) |
| MIDI learn | The server forwards CC / note / pitch-wheel messages (a `PhysicalMidiInputDevice` listener) as `midi` events. The Studio queues them and applies them on the GUI thread through `service()`. The mixer strip's right-click menu has learn volume / pan / forget, saved in prefs (`midi_map`) | tests (CC → gain −60…+12 dB) |
| Classic engine | Live MIDI and MIDI recording need the server: one line, *"Playing and recording a MIDI keyboard needs the real-time engine (Audio > Audio settings > Engine)"*. Sung parts armed at the same time still record | test |
| Backwards compatibility | Old songs open with `instrument` defaulted (the tolerant serializer) | test, plus the real Mary song |

**Hardware checklist** (needs a MIDI keyboard / controller):

1. Plug in the keyboard. Add an instrument part (built-in synth, "Soft"), arm it, and
   play: you should hear the notes with no noticeable delay.
2. Record 8 bars. The notes appear in the Notes tab; Undo removes them.
3. Pick LABS, then use Edit sound... to choose a patch. Play: you should hear LABS
   live, and the same sound on playback.
4. In the Mixer, right-click the part, choose MIDI learn: volume, and move a knob.
   The fader should follow.

## Plan stage 2: comping and take lanes (2026-12-01)

Already in Acapella Studio before this stage: take lanes (T), swipe-comping with
equal-power crossfades at the seams, "use for section", and undo for each comp.
Added:

| | How | Verified |
|---|---|---|
| **Loop recording**: Loop + Record repeats the section, and every pass becomes a take | Classic engine: playback now wraps during a loop take (`AudioEngine.loop_record`) while the input is still written straight on. Real-time engine: Tracktion's own loop recording kept only one loop-length file, so the server captures each input itself (`capture_start`/`capture_stop`: a lock-free `ThreadedWriter` per input stage) and reports the timeline second of the first block for alignment. Either way, `Studio._loop_takes` splits the straight capture after the count-in and latency: one take per pass, placed at the section start, newest complete pass audible, lanes opened, one undo step | `tests/test_loop_comp.py`; `tests/test_realtime_engine.py` (capture + alignment); **live** on the Yeti, WASAPI shared, both engines (`engine/loop_record_check.py`): a 5.6 s loop take over a 2.32 s section gave passes of 2.32, 2.32 and 0.97 s, with pass 2 heard |
| **Flatten comp** (Takes tab) | The audible pieces are rendered raw (trims, comp crossfades and clip gain, no correction) and summed into one new take and one clip (no extra fades). Tuning settings carry over and the source takes are kept; one undo step | tests: flattened = the comp sample for sample (1e-5), undo/redo; visual |
| Undo throughout | Comp, loop take and flatten are each one step | tests |
| Visual | Loop passes in the lanes, the comp's used stretches lit, the flattened clip | `engine/comp_visual_check.py` → `engine/results/comp/` |

Not changed: a recording mutes only the clips *of the same section* (existing
behaviour). Mary's imported whole-song Lead clip has no section, so it stays audible
under new takes until it's muted or comped over.

## Plan stage 1: live pitch correction and editing (2026-12-01)

**Approach: segmented rendering, so that "preview = final" holds by construction.**

Processed clips (pitch correction, note edits, quantise, formant, level,
harmonies) are now rendered in segments. The cuts fall at quiet points between
notes, chosen from the analysis only (target 3 s, between 1 and 6 s), so an edit
never moves them. Each segment is rendered with 0.25 s of run-in either side,
cached by exactly what decides its samples, and crossfaded over 10 ms either side
of each cut. Full renders, windowed renders and note auditions are all assembled
from the same pieces (`render.py`, "Segments"; `Renderer.render_clip_span`).

Before this, a windowed render or an audition ran PSOLA cold from its own start,
so it differed from the final render everywhere in the window (residual −5 to
+2 dB). What you heard while editing was never what got rendered.

| | Before | Now | How verified |
|---|---|---|---|
| Windowed render vs final | different waveform (−5…+2 dB residual) | **bit-identical** (max diff 0.0) | Mary Lead, 2 windows; `tests/test_segmented_render.py` (3 windows) |
| One note's pitch edit | whole clip re-processed | **1–2 of 76 segments**; whole clip ready in 0.32 s | measured on Mary; test |
| One note's timing (quantise) edit | whole clip | **4 segments**: a stretch the time map only shifts counts as untimed and is reused | measured; test |
| Edit → new audio at the real-time engine | whole-part re-render | **0.45 s** for pitch, **0.51 s** for timing (incl. the 0.18 s edit debounce) | `engine/edit_latency_check.py` |
| Same edit on the classic engine (full mix re-render) | – | 3.3–4.5 s | same script |
| Stem the engine plays after an edit vs a fresh full render | – | **bit-identical** | same script |
| Note audition while dragging | separate PSOLA pass (≠ final) | the final audio for that note (except its 6 ms click guards); the segments it renders are cached, so the edit lands instantly | tests |
| Live edits while the song plays (real-time engine, Yeti shared) | – | edit → engine in 0.66 s, 0 underruns | `engine/live_edit_check.py` |
| Swapping a playing part's stem | **dropout** (silent blocks in 2 of 5 swaps: Tracktion's mapped-file cache returned silence for unmapped blocks) | **0 of 10** swaps glitch: the new file is pre-mapped around the playhead first | `engine/swap_check.py` (steady tone, any dip = a glitch) |

Other changes:

- **Cache version.** Clip keys now carry `RENDER_VERSION`, so audio cached on disk by
  the previous (unsegmented) renderer is never served as the new one's.
- **`invalidate(clip_id)` keeps that clip's segments.** Their keys are their content,
  which is what makes an edit cheap.
- **Stem cleanup on the real-time engine is deferred by 30 s**, because the server may
  still be reading a stem it has just swapped out.
- **Golden-render fingerprint** and all 310 render tests pass unchanged.

**Limits.** The first edit on a take that has never been analysed still waits for
the analysis (38 s for a 4-minute take on this machine); after that, edits are live.
A clip with beat-tightening work (`has_beat_work`) keeps the old whole-clip path.

## Stage 3: guided audio setup, and the last gaps closed (2026-12-01)

### Guided audio setup (`acapella/ui/audio_setup.py`, logic in `acapella/audio/setup.py`)

The setup runs on first launch, when `audio_configured` is false and audio isn't
disabled. It can be reopened from Audio settings → **Set up audio...**. The manual's
["Audio setup"](../docs/guide/manual.md#audio-setup--do-this-once) section describes it for users.

| Page | What it does | Verified |
|---|---|---|
| Interface | The devices the server found, grouped by hardware (`catalog()`), with the recommended driver preselected. The order of preference: the box's own ASIO driver, then Windows audio exclusive, then shared. USB mics get Windows audio. FL Studio ASIO, ASIO4ALL, Realtek ASIO and other wrappers are listed last with a one-line reason. Software endpoints (Stereo Mix, Steam, NVIDIA Broadcast...) are hidden | unit tests on the real machine's device list (`tests/golden/engine_devices.json`); screenshot |
| Channels | Input choice; a live input meter (the server meters the raw input even when not monitoring); a test tone through the engine's preview voice | wizard test (fake server); screenshot; live meter check |
| Buffer | A plain explanation, the recommended size, and a 10 s glitch test (underruns plus capture glitches, or PortAudio xruns on the classic engine) | wizard test; live: Yeti shared, 512, "No glitches in 10 seconds" |
| Latency | The existing `Studio.measure_latency`, reported in ms in plain words | wizard test (calibration stubbed); not run live, since it plays sweeps and needs a mic near the speakers |
| Summary | Device, driver, input, buffer, glitch result, alignment, engine | wizard test; screenshot |

The failures it explains (`explain()`), each with its fix:

- **In use:** names FL Studio, DAWs and browser tabs.
- **Exclusive disabled:** Control Panel > Sound > device > Advanced > "Allow
  applications to take exclusive control of this device".
- **Unplugged:** plug it in, then Rescan.

If exclusive fails and shared opens, the wizard explains both possible causes and gives
both fixes. Unit tests cover each case. A live run on the unplugged Focusrite said: "Focusrite USB
isn't connected any more. Plug it back in (and switch it on if it has a switch), wait a
few seconds, then press Rescan."

Screenshots: `engine/results/setup/`. They are unstyled because the check runs outside
the app's theme.

### Stage-2 gaps, now closed

| Gap | Now | Verified |
|---|---|---|
| Multichannel recording | Every configured input is recorded at once: one hidden mono input track per channel, all armed together. The client interleaves the takes into the single multichannel file the Studio splits per part, as the classic engine does | test (4 inputs → one 4-channel file, channel order kept); live: Yeti 2 channels → one 2-channel 3.00 s file |
| `input_tap` (the assistant's voice input) | The input stage writes channel 0 into a lock-free FIFO; the server streams it as `input_tap` events, appended to the list as before | test; live: ~47k samples per second over WASAPI and ASIO |
| ASIO recording | Same path as WASAPI | live: FL Studio ASIO, 2 channels, 2.90 s for 3 s requested, 0 glitches |
| Partial windowed renders | Focus first: a changed part is rendered over the focus range (or about 12 s around the playhead) and spliced into its current stem, then the whole part replaces it | test; measured: a pitch-correction edit on an unanalysed 4-minute take was 38.8 s for the whole part against 0.08 s for an 8 s window. Once the take's analysis is cached, both are quick (~1.3 s) |
| Input metering while not monitoring | Fixed bug: input meters read after the monitor gain (0 when not monitoring), so they showed silence. They now read the raw input peak | live: room noise now reads (−84 dBFS) where it read digital silence |

Nothing needed a classic-engine fallback.

### Hardware checklist (needs the Focusrite plugged in)

Run these with FL Studio closed:

1. Run **Set up audio...**. Check that "Focusrite USB" is listed with "ASIO (the
   interface's own driver) — recommended" and that it opens.
2. On the Channels page, check that inputs 1 and 2 both move the meter, and that
   the test tone comes out of the Focusrite's outputs.
3. On the Buffer page, run the glitch test at 128 and then 64. Note the smallest size
   with no glitches.
4. On the Latency page, press Measure with a loopback cable from output 1 into
   input 1. Expect around 5–10 ms at 128.
5. Arm two parts on inputs 1 and 2, record 10 s, and check each part got its own input.
6. Play the Mary song for a minute at the chosen buffer and watch the status bar for
   xruns.
7. Optional: `.venv\Scripts\python.exe engine\record_check.py 5 --channels=2 "--asio=Focusrite USB ASIO  [ASIO, 2 ch]"`
   (the device label must match what Audio settings shows).

## Stage 2: the real-time engine inside Acapella Studio (2026-12-01)

The proof of concept below led to a go, and the next stage is now built into the app.
When `strata_audio_server.exe` is built, Acapella Studio uses it by default and falls back to
the classic engine on its own if the server won't start.

### What works, and how it was verified

| Area | State | Verified by |
|---|---|---|
| **EngineClient** (`acapella/audio/realtime.py`) behind the `AudioEngine` interface | Works. Starts the server with the app (`--app --parent <pid>`); the server exits within 1–3 s if the app goes away. Reconnects and resends the song if the server crashes | `tests/test_realtime_engine.py` (fake server, incl. a kill → restart test); live runs through the Studio |
| **Scene sync** from the Studio's edits (tracks, clips, gain, pan, mute, solo, routing into buses, bus gain/pan/mute, master, effect chains, volume/pan automation, MIDI guide) | Works. A mixer edit is one small message sent straight from `request_render` (8–14 ms from the edit, incl. the undo snapshot). Only the dry stems of parts whose clips changed are re-rendered | tests (diffing: a fader move = 1 message, an FX edit = 1 chain message, a clip edit = 1 stem); `engine/scene_check.py` |
| **Sends** | The project model has none (only track→bus routing), so there is nothing to sync. Routing is done | – |
| **Meters and transport** pushed by the server (30 Hz) | Works. The mixer, track headers and MIX OUT meter read them through `LiveLevels` (peak hold with a 20 dB/s fall, so short transients like clicks show), and the position is interpolated between pushes | tests; screenshots |
| **Load → flush → play** | `scene.flush()` before every play, and a full sync whenever the engine (re)opens | the app opens a song before audio, which used to fail ("no song loaded") and now plays |
| **Preference** "Engine: Automatic / Real-time (Tracktion) / Classic" in Audio settings, saved as `audio_engine` | Works. Switches live. Automatic = real-time when built; any start failure → classic with a message | tests (fallback, `wants_realtime`); `tests/test_audio_settings_dialog.py` |
| **Only the mix moves.** Pitch-corrected / quantised parts stay in Python | Works. `Renderer.track_dry()` (the part before its effects, split out of `_render_track_uncached` so the classic samples are unchanged) is written as a float WAV per part and loaded as that track's clip | golden-render tests unchanged; parity below |
| **Built-in effects in C++** (`engine/fx`, all 22 keys of `acapella/fx/builtins.py`) | Bit-identical, or within float rounding, for every effect except `pitch_shift` (SoundTouch instead of Rubber Band: same ratio, different sound). See `engine/fx/PARITY.md` (247 cases) | `engine/fx/fx_parity.py` |
| **Whole song, offline: engine vs Python** (Mary, all 7 tracks, Choir bus with reverb, master compressor and brickwall, guide) | **−119 dB** difference over 30 s (max 2.4e-6). Mixing graph alone: −152 dB. The 2-sample delay of Tracktion's clip reader is compensated. Brickwall lookahead is compensated by Tracktion's PDC | `engine/scene_check.py --fx` |
| **VST3 hosting** | On (`JUCE_PLUGINHOST_VST3=1`), inside the chain, in slot order, with saved state | parity tests with Tape Cassette 2 (−33 to −43 dB; that plugin isn't reproducible against itself in Python either) |
| **Recording and input monitoring through the server** | Works over WASAPI shared: the take is written by Tracktion, copied to Acapella Studio's raw-take path, and the Studio trims its calibrated latency as before. The live waveform comes from the pushed input meter. Monitoring follows `monitor_gain`/`monitor_active`/`monitor_pan` | `engine/record_check.py` (3 s take from the Yeti: 2.98 s back, 0 glitches); tests |
| **ASIO** | Built in (`JUCE_ASIO=1`, Steinberg ASIO SDK 2.3.4 headers under its GPLv3 option; licence read, nothing in the SDK run). The server lists FL Studio ASIO, Focusrite USB/Thunderbolt ASIO and Realtek ASIO | live: 8 s of the song through the Studio on **FL Studio ASIO** (FL closed): 0 xruns, ~3 % engine CPU, edits sent in 8–12 ms. The Focusrite wasn't connected, so it wasn't tried |
| **Duplex xrun counting** | Solved. JUCE's WASAPI "xruns" are capture discontinuities only (and Windows flags one at every stream start); output underruns weren't counted at all. Now: `underruns` are timed on the audio thread (a gap longer than block + device buffer, so shared-mode bunching doesn't count), `capture_glitches` are counted from a baseline after the stream settles, and a take with glitches says so in its warning | the duplex Yeti run that showed 2–3 "xruns" now shows 0, with the same audio |
| **Export and bounce = playback** | On the real-time engine, `export_mix`/`export_stems` take the audio from the server's offline render of the same graph and effects. For the render, track gains switch to export semantics (no guide crossfade) and the guide, click and input tracks are muted, exactly as `Renderer.render(for_export=True)` leaves them out. Python's normalisation and end fade are then applied, through one shared helper (`Renderer._export_tail`). The classic engine exports exactly as before | tests (fake engine render ends up in the file; classic unchanged); `scene_check --fx` = engine export render vs Python export render: **−117 dB** |
| **Metronome** | Acapella Studio's own click (same samples, count-in included) is rendered as a stem on a `__click__` track at `click_gain`. It passes through the master chain (the classic engine mixes it after the master) | live: the click meter shows the hits; offline render contains them |
| **Visual check** | The real window on the real-time engine: playing, meters moving, the Lead fader moved with its widget to −20.0 dB, its meter dropping; status bar `48 kHz · 256 frames`, 0 xruns | `engine/visual_check.py` → `engine/results/visual/*.png` |
| **Full test suite** | **1536 passed**, 8 deselected (the 1509 existing + 27 new), on the final code | `pytest` (11–14 min) |

### Benchmarks with the real FX chain (Yeti, WASAPI shared, 60 s each)

Same song, five parts, same change cycle as before, all made through the app's own
mixer path. The current engine has the same FX chain.

| | current engine | real-time engine in the app |
|---|---|---|
| fader down −40 dB → heard | 5.9–6.0 s (max 9.0 s) | first block (−18 dB in the first 50 ms); the 20 dB criterion is met after 170–190 ms because the Choir bus **reverb tail** decays (the classic re-render cut the tail off, which is an artefact) |
| fader back / unmute → heard | 0.27–0.42 s (cache hit) | **10–15 ms** |
| mute → heard | 1.0 s | first block (reverb tail as above) |
| heavy EQ on/off → heard | 10.3–10.8 s (re-render) | **15–18 ms** median (max 32) |
| slowest audio callback | 22–25 ms | 0.7–1.2 ms |
| dropouts (underruns + capture glitches) | 0 counted by PortAudio (and an uncounted 500 ms gap at 256 exclusive) | **0** |
| CPU (one core) | 56–62 % (the app + render workers) | 12–16 % (the server, whole FX chain) |
| first load of the song | full mix render | 3.3 s (dry stems, from the analysis cache) |

(Shared mode on the Yeti forces 480-frame periods, so a "128" request runs at 480.
Full tables: `engine/results/report.md`.)

### Not done / caveats

- **ASIO** was played live through FL Studio ASIO only. The Focusrite wasn't connected.
  Recording over ASIO wasn't tried; recording was tested over WASAPI shared.
- ~~Recording captures only the first input or pair; `input_tap` not fed~~: closed in stage 3.
- **Metronome:** the click goes through the master chain (compressor, brickwall) on the
  real-time engine. A song-length click file is written whenever the tempo or count-in
  changes (about 50 MB at 48 kHz, written in well under a second).
- **pitch_shift** is approximate. Any slot whose processing differs (pitch_shift,
  non-deterministic VST3s) will differ between the engines by the same amount as in
  `PARITY.md`.
- ~~Partial windowed renders not used~~: closed in stage 3 (focus first).
- The server's own settings live in `%APPDATA%\StrataEngine\Settings.xml`, separate
  from Acapella Studio's preferences.

### Files added or changed in the app

- **New:** `acapella/audio/realtime.py`, `tests/test_realtime_engine.py`,
  `tests/fake_engine_server.py`.
- `acapella/core/studio.py`: engine choice and fallback, `set_engine_kind`, mix sync in
  `request_render`, stem sync in the render worker, a resync when the engine opens,
  export through the engine, and the status label.
- `acapella/core/prefs.py`: the `audio_engine` field.
- `acapella/ui/dialogs.py`: the Engine choice in Audio settings.
- `acapella/dsp/render.py`: `dry_key` and `track_dry`, `_export_tail` (factored out
  unchanged), and the `external_mix`/`external_stem` export hooks.
- **Server:** `engine/server/` (`Scene.h`, `StrataStage.h`, `StrataChainBridge.cpp`,
  `StrataChainAdapter.cpp`, `ParentWatch.cpp`, `Main.cpp`). `engine/fx/` is the C++
  FX port.
- **Checks and benchmarks:** `engine/scene_check.py`, `live_check.py`,
  `record_check.py`, `visual_check.py`, `bench_realtime.py`.

### Scene protocol (added to the server)

`scene_reset`; `owner_add {id, kind: track|bus, name}`, `owner_remove`,
`owner_set {id, gain (linear), pan, mute, output, name}`; `stem {id, file}`;
`chain {id|master, chain}` (param-only changes are applied lock-free, structural ones
rebuild the chain off the audio thread); `automation {id, volume, pan}`;
`master {gain}`; `play {sec, stop_at}`, `stop`, `seek`, `loop`; `preview {data}`;
`input {channel, monitor, gain, pan}`; `record_start`, `record_stop {file}`;
`render {file, start, end, rate, owner?}`; `subscribe` → `{"event": "status", ...}` at
30 Hz. Requests carry `req`, and replies echo it.


---

# Stage 1: proof of concept (kept for reference)

## What's here

| path | what |
|---|---|
| `server/Main.cpp`, `server/CMakeLists.txt` | `strata_audio_server.exe`: a console app on Tracktion Engine that speaks newline-delimited JSON on `127.0.0.1:47800` |
| `poc_client.py` | Reads the Mary song read-only, plays its 5 part tracks through the server and measures them |
| `bench_old_engine.py` | Runs the same measurement on Acapella Studio's current engine (headless app, temp copy of the song, temp `ACAPELLA_CONFIG_DIR`). Adapted from the earlier `live2.py` probe |
| `bench_common.py` | Shared change cycle, output-level detector and CPU helpers |
| `report.py` | Builds the tables below from `results/*.json` (also saved as `results/report.md`) |
| `third_party/tracktion_engine` | Tracktion Engine **v3.2.0** (commit `0a5f4e6a`), with JUCE **8.0.6** (submodule commit `19edd538`) |
| `build/` | CMake build tree (about 480 MB, can be deleted) |

Nothing under `acapella/`, `tests/` or `ai/` was changed. The Python scripts import
`acapella` read-only, and the old-engine bench works on a copy of the song in `%TEMP%`.

### Build

Needs VS 2022 Build Tools (C++ workload; built with MSVC 14.44 and Windows SDK 10.0.26100)
and CMake 3.22 or later. A first build takes about 15 min; configure alone takes about 2 min.

```powershell
& "C:\Program Files\CMake\bin\cmake.exe" -S engine\server -B engine\build -G "Visual Studio 17 2022" -A x64
```
```powershell
& "C:\Program Files\CMake\bin\cmake.exe" --build engine\build --config Release --target strata_audio_server --parallel
```

The output is `engine\build\strata_audio_server_artefacts\Release\strata_audio_server.exe`
(16 MB, static CRT). It built with no warnings at the default level. Avoid `-- /m` from Git
Bash, because MSYS rewrites it into a path; use `--parallel` instead.

### Run

```powershell
.venv\Scripts\python.exe engine\poc_client.py 256 30
```

This starts the server, opens the Yeti in **WASAPI shared mode**, plays for 30 s (at most
60 s) and closes the server. Add `--exclusive` to try exclusive mode first. Don't use it
while FL Studio or anything else is using the Yeti. The old-engine bench works the same
way: `bench_old_engine.py <block> [secs] [--exclusive]`.

The server keeps its own device settings in `%APPDATA%\StrataEnginePOC\Settings.xml`.
They are separate from Acapella Studio's preferences, and this file was not touched.

### Server protocol (one JSON object per line; each reply echoes `id` and adds `ok`, `t_recv`, `t_done`)

| cmd | args | does |
|---|---|---|
| `devices` | | Lists device types, inputs and outputs, plus the current device |
| `open` | `type`, `output`, `input`, `rate`, `block` | Switches the audio device |
| `load` | `bpm`, `tracks: [{name, gain_db, pan, mute, clips: [{file, beat, offset, length}]}]` | Builds a new Edit (WAV clips at beat positions) |
| `play` / `stop` / `seek` | `sec` | Transport |
| `track` | `track` index or `all`, plus any of `gain_db`, `pan`, `mute`, `solo` | Mixer |
| `fx` | `track` or `all`, `type`: `eq`/`reverb`, `enabled`, `params` | Inserts the built-in EQ or reverb the first time, then toggles or sets it |
| `status` | | Transport position, per-track meters, master peak, engine CPU, callback stats, xruns, plus graph/debug flags |
| `blocks` | `since` | Output peak of every audio block since a time (lock-free ring written on the audio thread) |
| `reset_stats`, `ping`, `quit` | | |

On real-time safety, every model change runs on the JUCE message thread, as Tracktion
requires. The socket thread only parses lines and posts them across. The only code of ours
on the audio thread is `OutputTap::processBlock`, which writes into a preallocated ring and
atomics with no locks and no allocation. Tracktion swaps its graph lock-free.

## How it was measured

- **Song.** *Mary Did You Know – Pentatonix*, five part tracks (Lead, Soprano, Alto, Tenor,
  Bass), from 20 s in, at 48 kHz, played through the Blue Yeti. The source WAVs are 44.1 kHz
  32-bit float.
- **Changes.** During playback, every ~1.7 s for Tracktion and after each re-render landed
  for the current engine, the script cycles through these changes on **all five tracks**:
  fader to −40 dB, fader back to 0 dB, mute, unmute, a heavy EQ cut on, and the EQ cut off.
- **"Heard".** Every output block's peak is recorded with a timestamp on the same clock as
  the command. A change counts as heard at the first block of a run that stays 20 dB below
  (or rises 20 dB above) the median of the preceding 0.5 s. A drop must hold for 1 s, so a
  rest in the music doesn't count. The figure excludes the device's own output latency,
  which is listed separately (5–11 ms here).
- **Effects.** A 6 dB EQ change in moving music could not be picked out reliably by level
  on either engine. That column therefore shows time to *applied*: for the server, the
  change made on the message thread (it is heard at the next block); for the current
  engine, the re-rendered mix swapped into the player. On the current engine, "applied" and
  "heard" agreed within 1–15 ms for every fader and mute change, so it is a fair proxy.
- **Like-for-like setup.** For the current engine, the metronome and MIDI guide tones were
  turned off and the non-part tracks muted, so both engines play the same five recordings.
- **CPU.** Process CPU time over the run divided by wall time. For the current engine this
  includes its render worker processes.

### Results (60 s runs; the Tracktion low-latency runs are 30 s)

| engine | mode | block | callbacks | mean cb ms | slowest cb ms | max gap ms | gaps > 2× | xruns | CPU % of 1 core | out latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| current | exclusive | 128 | 22,200 | 0.143 | 24.13 | 57.6 | 1702 | 0 | 65.0 | – |
| current | exclusive | 256 | 10,554 | 0.312 | **192.49** | **500.5** | 194 | 0 | 55.9 | – |
| current | exclusive | 512 | 5,571 | 0.239 | 23.95 | 45.7 | 14 | 0 | 61.9 | – |
| current | shared | 128 | 22,342 | 0.101 | 22.49 | 60.2 | 5923 | 0 | 61.2 | – |
| current | shared | 256 | 11,176 | 0.161 | 22.18 | 36.0 | 1059 | 0 | 57.9 | – |
| current | shared | 512 | 5,589 | 0.201 | 25.06 | 42.5 | 38 | 0 | 57.6 | – |
| Tracktion | shared | 480 (asked 128) | 5,917 | 0.079 | 0.17 | 10.8 | 0 | – | 3.9 | 10.0 |
| Tracktion | shared | 256 | 11,094 | 0.047 | 0.17 | 10.8 | 350* | – | 4.9 | 5.3 |
| Tracktion | shared | 512 | 5,547 | 0.069 | 0.18 | 20.8 | 0 | – | 4.2 | 10.7 |
| Tracktion | shared low-latency | 480 (asked 128/256/512) | 2,907–2,909 | 0.065–0.069 | 0.12–0.25 | 10.8 | 0 | – | 2.8–3.5 | 10.0 |

Change → heard at the output, in ms (median, with the max over 2–3 events):

| engine, mode, block | fader −40 dB | fader back | mute | unmute | EQ on/off applied |
|---|---|---|---|---|---|
| current, excl, 128 | 3,497 (max 3,883) | 287 | 1,021 | 281 | 10,212 (max 10,504) |
| current, excl, 256 | 9,047 | 345 | 1,032 | 792 | 31,912 |
| current, excl, 512 | 3,451 (max 3,888) | 280 | 1,022 | 281 | 9,498 (max 10,037) |
| current, shared, 128 | 6,020 (max 9,026) | 306 | 1,008 | 279 | 10,476 (max 10,762) |
| current, shared, 256 | 5,944 (max 8,958) | 419 | 1,002 | 273 | 10,352 (max 10,635) |
| current, shared, 512 | 5,958 (max 8,977) | 329 | 1,002 | 286 | 10,309 (max 10,555) |
| **Tracktion, shared, 480** | **54** | **9** | **14** | **9** | **0.3 (max 1.0)** |
| **Tracktion, shared, 256** | **50** | **8** | **3** | **7** | **0.3 (max 0.9)** |
| **Tracktion, shared, 512** | **55** | **3** | **17** | **3** | **0.3 (max 0.9)** |
| Tracktion, shared LL, 480 | 53–58 | 4–12 | 13–18 | 3–7 | 0.3 (max 0.9) |

- **Command round trip** (Python → server → reply): median **0.32 ms**, max 0.82 ms, over
  147 commands.
- **Tracktion's fader time.** The ~50 ms reflects Tracktion's built-in volume smoothing
  ramp reaching −20 dB. The fader starts moving on the very next block. Mute and unmute
  take one or two blocks.
- **Inserting an EQ on 5 tracks** (a graph rebuild) is applied in under 1 ms on the message
  thread and plays from the next block, with no glitch in the output timing.
- **Current engine timings.** Going *back* to a mix it has already rendered is quick
  (0.3 s, a cache hit). Every *new* mixer state is a re-mix taking 3–9 s, and an effect
  change re-runs the FX chain on every affected take (10–32 s).
- **\* Tracktion "gaps > 2×" at 256 in shared mode.** The Windows audio engine still runs a
  10 ms period, so JUCE receives 256-frame callbacks in pairs. That is bunching, not
  dropouts: the slowest callback was 0.17 ms and the output was continuous.
- **Current engine at 256 exclusive** had one 192 ms callback and a 500 ms gap in the
  output, which is an audible dropout. PortAudio did not count it as an xrun. Its callbacks
  regularly take 20–25 ms (the GIL), against a 2.7–10.7 ms budget.

### Caveats

- **No Tracktion runs in exclusive mode.** The current engine's exclusive runs were done
  first. While they held the Yeti, they blocked FL Studio's driver (AUDCLNT_E_DEVICE_IN_USE).
  After that, exclusive mode was refused to every program on the Yeti, so the one allowed
  retry fell back to shared low-latency mode. Shared mode works fine but adds about 10 ms
  of output latency, and the Yeti's shared period is fixed at 480 frames (10 ms), so a
  "128" request gives 480 frames. If exclusive mode is wanted later, check *Sound settings
  → Yeti → Properties → Advanced → Allow applications to take exclusive control* and close
  anything playing to it.
- **Runs that used exclusive mode** (all current engine, Yeti): three 60 s runs at
  128/256/512, plus about five shorter probe runs at 256. The first two Tracktion debug
  runs also opened it exclusively. No Tracktion measurement in the tables used exclusive
  mode.
- **The CPU comparison is not like for like.** The current engine renders the song's whole
  FX chain (around 35 effects: gates, de-essers, compressors, a bus reverb, a master
  limiter), and its figure includes the headless Qt app. The POC plays the five dry
  recordings plus an EQ. Its 3–5 % shows the engine's floor, not the cost of the same mix.
  Porting Acapella Studio's effects (or using VST3 equivalents) will raise it, but that cost is
  real-time and per block, not a re-render.
- **Not built or tested:** ASIO (it needs the Steinberg ASIO SDK headers, now GPLv3
  dual-licensed, then `JUCE_ASIO=1`), the Focusrite, recording or input monitoring, pitch
  correction, and Acapella Studio's own effects.

## Problems hit

1. **No compiler at first.** Only the VS 2017 Build Tools were present; 2022 arrived midway
   through.
2. **The JUCE submodule URL is SSH** (`git@github.com:`) and failed. It was re-pointed to
   HTTPS at the pinned commit.
3. **Play straight after `load` was silently cancelled.** Tracktion notices edit changes on
   a timer and rebuilds the playback graph, and the rebuild cancelled a `play()` that came
   in between. Fixed: `load` now flushes (`dispatchPendingUpdatesSynchronously` plus about
   300 ms of message loop) before it replies. The Python app's integration needs to respect
   the same rule.
4. **Duplex Yeti in JUCE's WASAPI exclusive mode** reported an xrun on every callback. JUCE
   counts WASAPI xruns only on the input side, and the Yeti's input and output are separate
   endpoints. The measured runs are output-only. Recording through the server needs a
   proper look.
5. **The Yeti exclusive-mode conflict** described under Caveats.
6. **The current engine's output was masked** by the metronome click and MIDI guide tones,
   which made fader changes look ineffective. Both are now switched off in the bench.

## Licences

- **Tracktion Engine** (`third_party/tracktion_engine/LICENSE.md`) is dual-licensed:
  **GPLv3 (or later)** or a **commercial licence** from Tracktion (several tiers, see
  tracktion.com/develop/tracktion-engine). It bundles third-party code: SoundTouch (LGPL
  2.1), libsamplerate (BSD), Airwindows (MIT), choc (ISC), crill (Boost), and others.
- **JUCE 8** (`modules/juce/LICENSE.md`) is dual-licensed: **AGPLv3** or the commercial
  **JUCE 8 EULA**. The JUCE 8 licence includes a free tier for small revenue (check the
  current EULA terms). Its bundled VST3 SDK is under Steinberg's proprietary VST3 licence or
  GPLv3; VST3 hosting is off in this build. ASIO would add Steinberg's ASIO SDK licence.
- **Personal use** (building and running this yourself, not distributing) is fine under the
  open-source licences.
- **A commercial or closed-source release of Acapella Studio** with this engine would need either:
  - (a) releasing Acapella Studio's source under GPLv3/AGPLv3, which is compatible for the combined
    work (AGPL also covers network use); or
  - (b) a **Tracktion Engine commercial licence plus a JUCE commercial licence** (or JUCE's
    free/indie tier if it qualifies), and compliance with the bundled LGPL code (dynamic
    linking or relinkable objects for SoundTouch, or disabling it).
- Running the engine as a separate process does **not** avoid the GPL for a product that
  ships it. The server itself would still be GPL, and closely coupled processes are
  generally treated as one work. Decide this before investing in the migration.

## Recommendation: **go**, with a licence decision first

The architecture fixes the core problem. A mixer change becomes a parameter write on the
next audio block (under 20 ms to hear, versus 0.3–9 s). Effect inserts are a lock-free
graph swap (under 1 ms, versus 10–30 s). The audio thread runs at under 0.25 ms per callback
with no GIL in the way. The socket bridge costs a third of a millisecond, so driving the
engine from PySide6 is not a bottleneck.

**Suggested next stage (about 2–3 weeks):**

1. **Licence decision.** Choose personal-only/GPL or budget for the commercial licences.
2. **A Python `EngineClient` module** in `acapella/audio/`, behind the existing
   `AudioEngine` interface. Sync the project model with the server
   (tracks/clips/gain/pan/mute/solo/sends) from the Studio's change events, and keep
   meters and transport as a pushed status stream instead of polling.
3. **A playback-only feature flag.** Rendered artefacts (pitch-corrected and quantised
   takes) stay in Python, are written as files and are loaded as clips. Only the *mix* moves
   to Tracktion. That removes re-renders for every mixer and FX change, while
   correction/quantise edits re-render just the affected clip.
4. **Map Acapella Studio's built-in effects** (`acapella/fx/builtins.py`) to Tracktion built-ins
   (EQ, compressor, reverb, delay) and a few custom `te::Plugin`s for the rest. Add VST3
   hosting (`JUCE_PLUGINHOST_VST3=1`).
5. **Recording and monitoring through the server**, with ASIO built in, tested on the
   Focusrite and on the Yeti in duplex. This is where problem 4 above needs solving.
6. **Re-run these benchmarks** with the real FX chain in the engine, and set a CPU budget.
