// Internal: a fixed-latency streaming pitch shifter built on SoundTouch.
// SoundTouch is compiled into its own namespace in StrataFxPitch.cpp so it never
// clashes with the copy Tracktion Engine compiles into tracktion::engine.
#pragma once

#include <memory>

namespace strata::fx::detail
{
class PitchShifter
{
public:
    PitchShifter();
    ~PitchShifter();

    /** Not real-time. */
    void prepare (double sampleRate, int numChannels, int maxBlockSize, double semitones);
    /** Not strictly real-time: SoundTouch recomputes (and reallocates) its anti-alias filter. */
    void setSemitones (double semitones);
    /** Clears state and re-primes the fixed latency with silence. */
    void reset();
    void process (float* const* channels, int numChannels, int numSamples) noexcept;
    int getLatencySamples() const noexcept;
    /** How many output samples had to be zero-filled since prepare (should stay 0). */
    long long getUnderrunSamples() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace strata::fx::detail
