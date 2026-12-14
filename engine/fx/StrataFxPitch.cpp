// SoundTouch-based pitch shifter for the pitch_shift effect.
//
// Python's pitch_shift is pedalboard.PitchShift (Rubber Band). Rubber Band is GPL
// and not available here, so this is an approximation with the SoundTouch copy
// that ships with Tracktion Engine. It is compiled inside a private namespace
// (exactly as tracktion_engine_timestretch.cpp does it) so the two copies can be
// linked into the same binary.

// System headers SoundTouch includes, pulled in up front so that their include
// guards stop them from being re-included inside the namespace below.
#include <cassert>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory.h>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <vector>
#if defined(_MSC_VER)
 #include <intrin.h>
#endif
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
 #include <mmintrin.h>
 #include <xmmintrin.h>
#endif

#include "StrataFxPitch.h"

#ifdef _MSC_VER
 #pragma warning (push)
 #pragma warning (disable: 4005 4189 4267 4702 4458 4100 4244 4456 4457 4245 4706)
#endif
#ifdef __clang__
 #pragma clang diagnostic push
 #pragma clang diagnostic ignored "-Weverything"
#endif

// cpu_detect_x86.cpp declares an extern "C" global that a namespace cannot hide;
// renamed so this copy links next to Tracktion's own SoundTouch.
#define soundtouch_ac_test strata_fx_soundtouch_ac_test
namespace strata_fx_soundtouch
{
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/AAFilter.cpp"
    #undef PI
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/cpu_detect_x86.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/FIFOSampleBuffer.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/FIRFilter.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/InterpolateCubic.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/InterpolateLinear.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/InterpolateShannon.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/mmx_optimized.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/RateTransposer.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/SoundTouch.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/sse_optimized.cpp"
    #include "../third_party/tracktion_engine/modules/tracktion_engine/3rd_party/soundtouch/source/SoundTouch/TDStretch.cpp"
}

#ifdef __clang__
 #pragma clang diagnostic pop
#endif
#ifdef _MSC_VER
 #pragma warning (pop)
#endif

// Some of the above can drag in <windows.h>-style min/max macros.
#undef min
#undef max

namespace strata::fx::detail
{
using ST = strata_fx_soundtouch::soundtouch::SoundTouch;

struct PitchShifter::Impl
{
    ST st;
    double sampleRate = 44100.0, semitones = 0.0;
    int channels = 1, maxBlock = 512, latency = 0;
    std::vector<float> interleavedIn, interleavedOut, zeros;
    long long underruns = 0;

    void configure()
    {
        st.setSampleRate ((unsigned int) std::lround (sampleRate));
        st.setChannels ((unsigned int) channels);
        st.setTempo (1.0);
        st.setRate (1.0);
        st.setPitchSemiTones (semitones);
        st.setSetting (SETTING_USE_QUICKSEEK, 0);
        st.setSetting (SETTING_USE_AA_FILTER, 1);
    }

    void prime()
    {
        st.clear();
        int remaining = latency;
        while (remaining > 0)
        {
            const int n = std::min (remaining, maxBlock);
            st.putSamples (zeros.data(), (unsigned int) n);
            remaining -= n;
        }
    }
};

PitchShifter::PitchShifter() : impl (std::make_unique<Impl>()) {}
PitchShifter::~PitchShifter() = default;

void PitchShifter::prepare (double sampleRate, int numChannels, int maxBlockSize, double semitones)
{
    auto& s = *impl;
    s.sampleRate = sampleRate;
    s.channels = std::max (1, numChannels);
    s.maxBlock = std::max (1, maxBlockSize);
    // Fixed latency: SoundTouch's own initial buffering plus a block of headroom, so that after
    // priming with that much silence every block can be served in full. SoundTouch's buffering
    // depends on the pitch ratio, so take the worst case over the parameter range (+-24 st):
    // the latency then stays the same when the semitones change while playing.
    int worst = 0;
    for (double st : { -24.0, -12.0, -5.0, 0.0, 5.0, 12.0, 24.0, semitones })
    {
        s.semitones = st;
        s.configure();
        const int initial = std::max (0, s.st.getSetting (SETTING_INITIAL_LATENCY));
        const int nominalIn = std::max (0, s.st.getSetting (SETTING_NOMINAL_INPUT_SEQUENCE));
        worst = std::max (worst, initial + nominalIn);
    }
    s.semitones = semitones;
    s.configure();
    s.latency = worst + s.maxBlock + 256;

    s.interleavedIn.assign ((size_t) (s.maxBlock * s.channels), 0.0f);
    s.interleavedOut.assign ((size_t) (s.maxBlock * s.channels), 0.0f);
    s.zeros.assign ((size_t) (s.maxBlock * s.channels), 0.0f);

    // Warm up so that SoundTouch's FIFOs have grown to their steady-state capacity
    // before the audio thread uses them.
    s.prime();
    for (int i = 0; i < 64; ++i)
    {
        s.st.putSamples (s.zeros.data(), (unsigned int) s.maxBlock);
        s.st.receiveSamples (s.interleavedOut.data(), (unsigned int) s.maxBlock);
    }
    reset();
}

void PitchShifter::setSemitones (double semitones)
{
    impl->semitones = semitones;
    impl->st.setPitchSemiTones (semitones);
}

void PitchShifter::reset()
{
    impl->prime();
    impl->underruns = 0;
}

void PitchShifter::process (float* const* channels, int numChannels, int numSamples) noexcept
{
    auto& s = *impl;
    const int nch = std::min (numChannels, s.channels);
    int done = 0;

    while (done < numSamples)
    {
        const int n = std::min (numSamples - done, s.maxBlock);

        for (int i = 0; i < n; ++i)
            for (int c = 0; c < s.channels; ++c)
                s.interleavedIn[(size_t) (i * s.channels + c)] = channels[std::min (c, nch - 1)][done + i];

        s.st.putSamples (s.interleavedIn.data(), (unsigned int) n);
        const int got = (int) s.st.receiveSamples (s.interleavedOut.data(), (unsigned int) n);
        const int missing = n - got;

        if (missing > 0)
            s.underruns += missing;

        for (int c = 0; c < nch; ++c)
        {
            float* dst = channels[c] + done;
            for (int i = 0; i < missing; ++i)
                dst[i] = 0.0f;
            for (int i = 0; i < got; ++i)
                dst[missing + i] = s.interleavedOut[(size_t) (i * s.channels + c)];
        }

        done += n;
    }
}

int PitchShifter::getLatencySamples() const noexcept       { return impl->latency; }
long long PitchShifter::getUnderrunSamples() const noexcept { return impl->underruns; }

} // namespace strata::fx::detail
