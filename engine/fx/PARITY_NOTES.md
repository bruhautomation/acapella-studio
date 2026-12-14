## Notes

### Why most cases are bit-identical
- Every pedalboard effect is the same JUCE class (`juce::dsp::Gain`, first-order `IIR::Filter`
  high/low-pass, `makePeakFilter`/`makeLowShelf`/`makeHighShelf`, `Limiter`, `juce::dsp::Reverb`,
  `Chorus`, `Phaser`, `Gain`+`WaveShaper(tanh)`), or a line-for-line port of pedalboard's own code
  (`Delay`, `Clipping`, `BrickwallLimiter`). `NoiseGate` and `Compressor` are `juce_NoiseGate.cpp` /
  `juce_Compressor.cpp` written out around the same `juce::dsp::BallisticsFilter` objects (so they can
  take a sidechain key, see the Sidechain section); unkeyed they perform JUCE's operations in JUCE's
  order and are still exact. Parameters are applied
  *before* `prepare()`, exactly as pedalboard does, so smoothed values (reverb, chorus mixers) start
  at their targets instead of ramping.
- The Python-side processors are reproduced in the same arithmetic: `ParametricEq` and the LR4
  crossovers run scipy's `sosfilt` DF2T loop in float32 with float32-rounded coefficients; the
  Butterworth sections follow scipy's zpk path (including numpy's complex division) and match
  `butter(2, ...)` bit for bit; the de-esser / multiband envelope keeps the numba kernel's float64
  state with float32 coefficients.
- All of them are block-size independent (checked at 64 / 512 / 1000 / 4096).

### Where it is not exact, and why
- **Project track chains (about -123 to -180 dB):** the 25 s takes are long enough that Python
  processes pedalboard effects in 16384-frame pieces and runs the numba envelope follower with
  `fastmath` (FMA contraction), which rounds slightly differently. That is float rounding, far below
  audibility.
- **convolution (about -147 dB):** pedalboard uses its own blocking fork of `juce::dsp::Convolution`;
  the C++ uses JUCE's convolution (zero latency, IR loaded before `prepare()`), which partitions the
  FFT differently. Rounding only.
- **pitch_shift (approximate):** pedalboard uses Rubber Band, which is not available here. The C++
  uses the SoundTouch copy shipped with Tracktion Engine (compiled into a private namespace). Waveform
  comparison is meaningless (different phase and transient behaviour); the pitch ratio is the same.
  At 0 semitones the C++ effect is a pure delay (Rubber Band at 0 st is nearly transparent: -132 dB).
  The latency is fixed (about 7.7k samples at 44.1 kHz with 512-sample blocks), and is the same over
  the whole +-24 st range, so changing semitones never changes the reported latency. Alignment is only
  approximate: measured on burst envelopes, the C++ output sits within about +-35 ms of the input
  depending on the shift. Rubber Band's own offset also varies with pitch (about +-17 ms).
- **vst3:** C++ restores the base64 `plugin_state` (standard base64 of the JUCE
  `getStateInformation` blob, which is what pedalboard's `raw_state` is) and then applies named
  params. pedalboard-style names (`saturation`) are matched by snake-casing the parameter names.
  Values in plugin units (dB, Hz) are converted through the plugin's own text parser when that
  round-trips; otherwise numbers in [0, 1] are treated as normalised. The test plugin (Tape
  Cassette 2) gives different output under pedalboard even between two Python runs (about -40 dB),
  and more so once other instances have run in the same process. One stereo case reached -12 dB
  inside the full suite but -33 dB when run alone. C++ runs are bit-identical to each other. The
  residual (typically -33 to -43 dB) is the plugin behaving differently under the two hosts, not a
  chain error. A missing plugin bypasses the slot with an
  error, as in Python.

### Latency
Only `brickwall` (lookahead, e.g. 220 samples at 44.1 kHz / 5 ms), `pitch_shift` and VST3 plugins
that report latency delay the signal. Python compensates whole-buffer. `StrataChain` keeps the same
alignment while streaming: a slot's dry path (for `wet` < 1) is delayed by that slot's latency, and a
disabled slot, or every slot of a bypassed chain, becomes a pure delay of the same length. So
`getLatencySamples()` is constant between `prepare()` calls and the host should use it for
plugin-delay compensation. `strata_fx_render` compensates it offline.

### Real-time-safety caveats
- `process()` takes no locks and does not allocate for the built-in effects. Parameters are atomics,
  snapshotted at block start. Filter coefficients are recomputed in place (no `Coefficients::Ptr`
  allocation).
- `pitch_shift`: SoundTouch's FIFOs are warmed up in `prepare()`, but changing `semitones` while
  playing makes SoundTouch rebuild its anti-alias filter on the audio thread, which allocates.
- `convolution`: changing the IR path loads the file on the calling (non-audio) thread through
  JUCE's wait-free loader. The new IR is cross-faded in by JUCE. `prepare()` makes the IR active
  before the first block.
- `brickwall.lookahead_ms` and `convolution.impulse_response` are "structural": `StrataChain::compare`
  reports `Change::structural` and the chain has to be rebuilt and re-prepared.
- VST3 slots run the hosted plugin's `processBlock` directly. Its real-time behaviour is the
  plugin's. Setting VST3 params by name calls `setValueNotifyingHost` from the caller's thread.
- Live changes that Python never makes (wet, input/output gain) are ramped over 20 ms. Enabling a
  slot resets its effect state. Enable/bypass switches are not cross-faded.
