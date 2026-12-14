// StrataFx -- see StrataFx.h. Each effect names the Python code it mirrors.
#include "StrataFx.h"
#include "StrataFxPitch.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>

namespace strata::fx
{
namespace
{
//==============================================================================
// Registry (acapella/fx/builtins.py REGISTRY + eq.param_table)
//==============================================================================
ParamSpec num (const char* key, double lo, double hi, double def, bool realtime = true)
{
    ParamSpec p;
    p.key = key;
    p.minimum = lo;
    p.maximum = hi;
    p.defaultValue = def;
    p.realtime = realtime;
    return p;
}

const juce::StringArray& eqBandTypes()
{
    static const juce::StringArray types { "off", "peak", "low shelf", "high shelf", "high-pass", "low-pass" };
    return types;
}

enum EqKind { eqOff = 0, eqPeak, eqLowShelf, eqHighShelf, eqHighPass, eqLowPass };

using Registry = std::vector<std::pair<juce::String, std::vector<ParamSpec>>>;

const Registry& registry()
{
    static const Registry reg = []
    {
        Registry r;
        r.push_back ({ "gain", { num ("gain_db", -60, 24, 0.0) } });

        {
            std::vector<ParamSpec> eq;
            const double freqs[] = { 80.0, 240.0, 700.0, 2000.0, 5000.0, 12000.0 };
            for (int i = 0; i < 6; ++i)
            {
                const juce::String b = "b" + juce::String (i + 1) + "_";
                ParamSpec type;
                type.key = b + "type";
                type.choices = eqBandTypes();
                type.defaultValue = eqPeak;
                eq.push_back (type);
                eq.push_back (num ((b + "freq").toRawUTF8(), 20.0, 20000.0, freqs[i]));
                eq.push_back (num ((b + "gain").toRawUTF8(), -24.0, 24.0, 0.0));
                eq.push_back (num ((b + "q").toRawUTF8(), 0.1, 12.0, 1.0));
            }
            r.push_back ({ "eq", eq });
        }

        r.push_back ({ "highpass", { num ("cutoff_frequency_hz", 20, 1000, 80.0) } });
        r.push_back ({ "lowpass", { num ("cutoff_frequency_hz", 500, 20000, 16000.0) } });
        r.push_back ({ "peak_eq", { num ("cutoff_frequency_hz", 30, 18000, 1000.0), num ("gain_db", -24, 24, 0.0), num ("q", 0.1, 12.0, 1.0) } });
        r.push_back ({ "low_shelf", { num ("cutoff_frequency_hz", 30, 1000, 200.0), num ("gain_db", -24, 24, 0.0), num ("q", 0.1, 4.0, 0.7) } });
        r.push_back ({ "high_shelf", { num ("cutoff_frequency_hz", 1000, 18000, 8000.0), num ("gain_db", -24, 24, 0.0), num ("q", 0.1, 4.0, 0.7) } });
        // "sidechain": builtins.SIDECHAIN_PARAM, the owner id keying the slot ("" = none). Text, and
        // realtime: changing it only changes which buffer the host passes, not the DSP.
        ParamSpec sidechain;
        sidechain.key = "sidechain";
        sidechain.isText = true;
        r.push_back ({ "gate", { num ("threshold_db", -90, 0, -55.0), num ("ratio", 1, 20, 6.0), num ("attack_ms", 0.1, 100, 1.0), num ("release_ms", 5, 2000, 120.0), sidechain } });
        r.push_back ({ "compressor", { num ("threshold_db", -60, 0, -18.0), num ("ratio", 1, 20, 3.0), num ("attack_ms", 0.1, 200, 8.0), num ("release_ms", 5, 2000, 140.0), sidechain } });
        r.push_back ({ "de_esser", { num ("frequency", 2000, 12000, 6500.0), num ("threshold_db", -60, 0, -28.0), num ("ratio", 1, 20, 4.0), num ("release_ms", 5, 500, 60.0) } });
        r.push_back ({ "multiband", { num ("low_freq", 60, 500, 180.0), num ("high_freq", 1000, 10000, 4000.0),
                                       num ("low_threshold_db", -60, 0, -20.0), num ("mid_threshold_db", -60, 0, -18.0),
                                       num ("high_threshold_db", -60, 0, -16.0), num ("ratio", 1, 12, 2.5),
                                       num ("attack_ms", 1, 200, 15.0), num ("release_ms", 20, 1000, 180.0),
                                       num ("makeup_db", -12, 24, 0.0) } });
        r.push_back ({ "limiter", { num ("threshold_db", -30, 0, -2.0), num ("release_ms", 5, 1000, 120.0) } });
        r.push_back ({ "brickwall", { num ("ceiling_db", -12, 0, -1.0), num ("release_ms", 1, 500, 100.0),
                                       num ("lookahead_ms", 0.1, 20, 5.0, false) } });
        r.push_back ({ "reverb", { num ("room_size", 0, 1, 0.45), num ("damping", 0, 1, 0.5), num ("wet_level", 0, 1, 0.18),
                                    num ("dry_level", 0, 1, 1.0), num ("width", 0, 1, 1.0) } });
        {
            ParamSpec ir;
            ir.key = "impulse_response";
            ir.isText = true;
            ir.realtime = false;
            r.push_back ({ "convolution", { ir, num ("mix", 0, 1, 0.25) } });
        }
        r.push_back ({ "delay", { num ("delay_seconds", 0.001, 4.0, 0.28), num ("feedback", 0, 0.95, 0.25), num ("mix", 0, 1, 0.2) } });
        r.push_back ({ "chorus", { num ("rate_hz", 0.05, 10, 0.8), num ("depth", 0, 1, 0.25), num ("centre_delay_ms", 1, 50, 12.0),
                                    num ("feedback", -0.95, 0.95, 0.0), num ("mix", 0, 1, 0.3) } });
        r.push_back ({ "phaser", { num ("rate_hz", 0.05, 10, 1.0), num ("depth", 0, 1, 0.5), num ("centre_frequency_hz", 100, 8000, 1300.0),
                                    num ("feedback", -0.95, 0.95, 0.0), num ("mix", 0, 1, 0.3) } });
        r.push_back ({ "pitch_shift", { num ("semitones", -24, 24, 0.0) } });
        r.push_back ({ "width", { num ("width", 0, 2, 1.0) } });
        r.push_back ({ "distortion", { num ("drive_db", 0, 40, 6.0) } });
        r.push_back ({ "clipping", { num ("threshold_db", -30, 0, -3.0) } });

        // Strata's own voice effects (acapella/fx/voxfx.py; StrataVoxFx.h).
        auto choice = [] (const char* key, juce::StringArray options, int def)
        {
            ParamSpec c;
            c.key = key;
            c.choices = options;
            c.defaultValue = def;
            return c;
        };
        r.push_back ({ "ensemble", { num ("rate_hz", 0.05, 5, 0.6), num ("depth_ms", 0, 10, 3.0), num ("delay_ms", 5, 40, 14.0),
                                      num ("spread", 0, 1, 0.8), num ("mix", 0, 1, 0.5) } });
        r.push_back ({ "flanger", { num ("rate_hz", 0.02, 5, 0.25), num ("depth", 0, 1, 0.7), num ("delay_ms", 0.5, 10, 2.5),
                                     num ("feedback", -0.95, 0.95, 0.5), num ("mix", 0, 1, 0.5) } });
        r.push_back ({ "saturator", { num ("drive_db", 0, 36, 12.0), choice ("character", { "tape", "tube", "fuzz" }, 0),
                                       num ("tone", -1, 1, 0.0), num ("output_db", -24, 12, 0.0), num ("mix", 0, 1, 1.0) } });
        r.push_back ({ "harmonizer", { num ("voice1_st", -24, 24, 4.0), num ("voice1_db", -48, 6, -6.0), num ("voice2_st", -24, 24, 7.0),
                                        num ("voice2_db", -48, 6, -9.0), num ("dry_db", -48, 6, 0.0), num ("window_ms", 20, 120, 60.0) } });
        r.push_back ({ "vocoder", { num ("bands", 8, 32, 16.0), num ("low_hz", 60, 400, 120.0), num ("high_hz", 2000, 12000, 8000.0),
                                     num ("attack_ms", 0.5, 50, 5.0), num ("release_ms", 10, 500, 60.0), num ("noise", 0, 1, 0.1),
                                     num ("carrier_hz", 40, 400, 110.0), num ("output_db", -24, 24, 0.0), sidechain } });
        r.push_back ({ "space_reverb", { choice ("preset", { "Room", "Hall", "Plate" }, 1), num ("size", 0, 1, 0.7),
                                          num ("decay_s", 0.2, 10, 2.8), num ("predelay_ms", 0, 200, 22.0),
                                          num ("damping", 0, 1, 0.45), num ("width", 0, 1, 1.0), num ("mix", 0, 1, 0.22) } });
        return r;
    }();
    return reg;
}

bool parsePythonFloat (const juce::String& text, double& out)
{
    const auto trimmed = text.trim();
    if (trimmed.isEmpty())
        return false;
    const auto utf8 = trimmed.toStdString();
    char* end = nullptr;
    out = std::strtod (utf8.c_str(), &end);
    return end != nullptr && *end == '\0';
}

//==============================================================================
// Shared DSP helpers for the Python-side processors
//==============================================================================
struct Sos32
{
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
};

/** scipy.signal.sosfilt's inner loop (direct form II transposed), in float32. */
struct Df2t
{
    float z0 = 0, z1 = 0;

    inline float tick (const Sos32& s, float x) noexcept
    {
        const float y = s.b0 * x + z0;
        z0 = s.b1 * x - s.a1 * y + z1;
        z1 = s.b2 * x - s.a2 * y;
        return y;
    }

    void clear() noexcept { z0 = z1 = 0; }
};

using cplx = std::complex<double>;

/** numpy's complex division (Smith's method), so the crossover matches scipy bit for bit. */
cplx npDiv (cplx a, cplx b)
{
    const double ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    if (std::abs (br) >= std::abs (bi))
    {
        if (br == 0.0 && bi == 0.0)
            return { ar / std::abs (br), ai / std::abs (bi) };
        const double rat = bi / br;
        const double scl = 1.0 / (br + bi * rat);
        return { (ar + ai * rat) * scl, (ai - ar * rat) * scl };
    }
    const double rat = br / bi;
    const double scl = 1.0 / (bi + br * rat);
    return { (ar * rat + ai) * scl, (ai * rat - ar) * scl };
}

cplx npMul (cplx a, cplx b)
{
    return { a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real() };
}

/** butter(2, wn, btype, output="sos").astype(float32), following scipy's zpk path. */
Sos32 butter2 (double wn, bool highpass)
{
    const double pi = 3.141592653589793;
    // buttap(2): p = -exp(1j*pi*m/(2N)), m = [-1, 1]
    cplx proto[2];
    for (int i = 0; i < 2; ++i)
    {
        const double m = (i == 0 ? -1.0 : 1.0);
        const double im = pi * m / 4.0;
        proto[i] = cplx (-(std::exp (0.0) * std::cos (im)), -(std::exp (0.0) * std::sin (im)));
    }

    const double fs = 2.0;
    const double warped = 2.0 * fs * std::tan (pi * wn / fs);
    cplx p[2];
    double k;
    double numeratorProd;   // prod(fs2 - z) in bilinear_zpk

    if (! highpass)
    {
        for (int i = 0; i < 2; ++i)
            p[i] = cplx (warped * proto[i].real(), warped * proto[i].imag());
        k = 1.0 * std::pow (warped, 2.0);
        numeratorProd = 1.0;
    }
    else
    {
        for (int i = 0; i < 2; ++i)
            p[i] = npDiv (cplx (warped, 0.0), proto[i]);
        const cplx prodNegP = npMul (-proto[0], -proto[1]);
        k = 1.0 * npDiv (cplx (1.0, 0.0), prodNegP).real();
        numeratorProd = 16.0;   // zeros at s = 0 -> (4 - 0) * (4 - 0)
    }

    const double fs2 = 2.0 * fs;
    cplx pz[2];
    for (int i = 0; i < 2; ++i)
        pz[i] = npDiv (cplx (fs2 + p[i].real(), p[i].imag()), cplx (fs2 - p[i].real(), -p[i].imag()));

    const cplx den = npMul (cplx (fs2 - p[0].real(), -p[0].imag()), cplx (fs2 - p[1].real(), -p[1].imag()));
    const double kz = k * npDiv (cplx (numeratorProd, 0.0), den).real();

    // poly(pz) = [1, -(p0 + p1), p0 * p1], real part
    const double a1 = (-pz[1] + -pz[0]).real();
    const double a2 = npMul (pz[0], pz[1]).real();

    Sos32 s;
    s.b0 = (float) kz;
    s.b1 = (float) (highpass ? kz * -2.0 : kz * 2.0);
    s.b2 = (float) kz;
    s.a1 = (float) a1;
    s.a2 = (float) a2;
    return s;
}

/** builtins._crossover's normalised frequency. */
double crossoverWn (double freq, double sampleRate)
{
    const double nyq = sampleRate * 0.5;
    return juce::jlimit (1e-4, 0.999, freq / nyq);
}

/** builtins._envelope's coefficient. */
float followerCoeff (double sampleRate, double ms)
{
    return (float) std::exp (-1.0 / std::max (1e-6, sampleRate * ms / 1000.0));
}

/** builtins._downward_gain for one sample. */
inline float downwardGain (float env, float thr, float exponent) noexcept
{
    if (! (env > thr))
        return 1.0f;
    float r = env / thr;
    r = std::max (r, 1.0f);
    return std::pow (r, exponent);
}

/** builtins._follow for one sample; the envelope state is float64 as in the numba kernel. */
inline float follow (double& env, float sample, float aAtt, float aRel) noexcept
{
    const double coeff = ((double) sample > env) ? (double) aAtt : (double) aRel;
    env = coeff * env + (1.0 - coeff) * (double) sample;
    return (float) env;
}

/** A plain circular delay of N samples per channel. */
struct FixedDelay
{
    juce::AudioBuffer<float> buffer;
    int length = 0, pos = 0;

    void prepare (int channels, int samples)
    {
        length = samples;
        buffer.setSize (std::max (1, channels), std::max (1, samples));
        clear();
    }

    void clear() noexcept
    {
        buffer.clear();
        pos = 0;
    }

    /** dst[c][i] = input delayed by length samples; src and dst may alias. */
    void process (const float* const* src, float* const* dst, int channels, int n) noexcept
    {
        if (length <= 0)
        {
            for (int c = 0; c < channels; ++c)
                if (src[c] != dst[c])
                    juce::FloatVectorOperations::copy (dst[c], src[c], n);
            return;
        }

        const int chans = std::min (channels, buffer.getNumChannels());
        int p = pos;
        for (int i = 0; i < n; ++i)
        {
            for (int c = 0; c < chans; ++c)
            {
                float* ring = buffer.getWritePointer (c);
                const float x = src[c][i];
                dst[c][i] = ring[p];
                ring[p] = x;
            }
            if (++p == length)
                p = 0;
        }
        pos = p;
    }
};

//==============================================================================
// Effects
//==============================================================================

/** pedalboard.Gain = juce::dsp::Gain (no ramp). */
class GainFx final : public StrataEffect
{
public:
    explicit GainFx (const std::vector<ParamSpec>& s) : StrataEffect ("gain", s) {}

protected:
    void paramsChanged (bool) override                         { gain.setGainDecibels ((float) param (0)); }
    void prepareDsp (const juce::dsp::ProcessSpec& s) override { gain.prepare (s); }
    void resetDsp() override                                   { gain.reset(); }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        juce::dsp::ProcessContextReplacing<float> ctx (b);
        gain.process (ctx);
    }

private:
    juce::dsp::Gain<float> gain;
};

/** pedalboard HighpassFilter/LowpassFilter (first order), PeakFilter, LowShelfFilter, HighShelfFilter. */
class JuceIirFx final : public StrataEffect
{
public:
    enum Kind { highpass1, lowpass1, peak, lowShelf, highShelf };

    JuceIirFx (const juce::String& key, const std::vector<ParamSpec>& s, Kind k) : StrataEffect (key, s), kind (k) {}

protected:
    void paramsChanged (bool) override { updateCoefficients(); }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        updateCoefficients();
        filter.prepare (s);
    }

    void resetDsp() override { filter.reset(); }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        juce::dsp::ProcessContextReplacing<float> ctx (b);
        filter.process (ctx);
    }

private:
    Kind kind;
    juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, juce::dsp::IIR::Coefficients<float>> filter;

    // pedalboard/plugins/IIRFilters.h clampCutoffFrequency
    static float clampCutoff (float f, float sr) { return juce::jlimit (1e-2f, (sr / 2) - 1e2f, f); }

    void updateCoefficients() noexcept
    {
        using AC = juce::dsp::IIR::ArrayCoefficients<float>;
        const double sr = spec.sampleRate;
        const float f = (float) param (0);

        switch (kind)
        {
            case highpass1: *filter.state = AC::makeFirstOrderHighPass (sr, f); break;
            case lowpass1:  *filter.state = AC::makeFirstOrderLowPass (sr, f); break;
            case peak:
            case lowShelf:
            case highShelf:
            {
                const float fc = clampCutoff (f, (float) sr);
                const float g = juce::Decibels::decibelsToGain<float> ((float) param (1));
                const float q = (float) param (2);
                if (kind == peak)          *filter.state = AC::makePeakFilter (sr, fc, q, g);
                else if (kind == lowShelf) *filter.state = AC::makeLowShelf (sr, fc, q, g);
                else                       *filter.state = AC::makeHighShelf (sr, fc, q, g);
                break;
            }
        }
    }
};

/** pedalboard NoiseGate / Compressor / Limiter = the juce::dsp classes. */
template <typename DspType>
class JuceDynamicsFx final : public StrataEffect
{
public:
    JuceDynamicsFx (const juce::String& key, const std::vector<ParamSpec>& s) : StrataEffect (key, s) {}

protected:
    void paramsChanged (bool) override
    {
        if constexpr (std::is_same_v<DspType, juce::dsp::Limiter<float>>)
        {
            dsp.setThreshold ((float) param (0));
            dsp.setRelease ((float) param (1));
        }
        else
        {
            dsp.setThreshold ((float) param (0));
            dsp.setRatio ((float) param (1));
            dsp.setAttack ((float) param (2));
            dsp.setRelease ((float) param (3));
        }
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override { dsp.prepare (s); }
    void resetDsp() override                                   { dsp.reset(); }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        juce::dsp::ProcessContextReplacing<float> ctx (b);
        dsp.process (ctx);
    }

private:
    DspType dsp;
};

/** pedalboard Compressor / NoiseGate (= juce::dsp::Compressor / juce::dsp::NoiseGate), with a sidechain.

    juce_Compressor.cpp / juce_NoiseGate.cpp written out around the same juce::dsp::BallisticsFilter
    objects, so that the envelope can follow a key signal while the gain goes on the input. Unkeyed,
    the key is the input itself and every operation is the one JUCE performs, in the same order and
    precision -- the output is the juce::dsp classes' bit for bit (fx_parity.py: exact). Keyed, it is
    acapella/fx/dynamics.py (sidechain_parity.py). Envelope state is per channel either way, so it
    carries over when a sidechain comes and goes between blocks. */
class SidechainDynamicsFx final : public StrataEffect
{
public:
    SidechainDynamicsFx (const juce::String& k, const std::vector<ParamSpec>& s)
        : StrataEffect (k, s), isGate (k == "gate")
    {
        if (isGate)
        {
            // NoiseGate::NoiseGate()
            rmsFilter.setLevelCalculationType (juce::dsp::BallisticsFilterLevelCalculationType::RMS);
            rmsFilter.setAttackTime (0.0f);
            rmsFilter.setReleaseTime (50.0f);
        }
    }

    bool acceptsSidechain() const noexcept override { return true; }

protected:
    void paramsChanged (bool) override
    {
        // Compressor::update() / NoiseGate::update()
        threshold = juce::Decibels::decibelsToGain ((float) param (0), -200.0f);
        thresholdInverse = 1.0f / threshold;
        if (isGate)
            exponent = (float) param (1) - 1.0f;          // currentRatio - 1
        else
            exponent = 1.0f / (float) param (1) - 1.0f;   // ratioInverse - 1
        envelopeFilter.setAttackTime ((float) param (2));
        envelopeFilter.setReleaseTime ((float) param (3));
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        if (isGate)
            rmsFilter.prepare (s);
        envelopeFilter.prepare (s);
        paramsChanged (true);
        resetDsp();
    }

    void resetDsp() override
    {
        rmsFilter.reset();
        envelopeFilter.reset();
    }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        for (size_t c = 0; c < b.getNumChannels(); ++c)
        {
            auto* x = b.getChannelPointer (c);
            for (size_t i = 0; i < b.getNumSamples(); ++i)
                x[i] = gainFor ((int) c, x[i]) * x[i];
        }
    }

    void processDspSidechain (juce::dsp::AudioBlock<float>& b, const float* const* key, int keyChannels) noexcept override
    {
        const auto nch = b.getNumChannels();
        const auto n = b.getNumSamples();
        if (keyChannels <= 0 || key == nullptr)
        {
            processDsp (b);
            return;
        }
        if (keyChannels == 1 || (size_t) keyChannels == nch)
        {
            for (size_t c = 0; c < nch; ++c)
            {
                auto* x = b.getChannelPointer (c);
                const float* k = key[keyChannels == 1 ? 0 : c];
                for (size_t i = 0; i < n; ++i)
                    x[i] = gainFor ((int) c, k[i]) * x[i];
            }
            return;
        }
        // Any other key layout (a stereo key on a mono chain): averaged to mono, as dynamics.prepare_key.
        const float scale = 1.0f / (float) keyChannels;
        for (size_t c = 0; c < nch; ++c)
        {
            auto* x = b.getChannelPointer (c);
            for (size_t i = 0; i < n; ++i)
            {
                float acc = key[0][i];
                for (int kc = 1; kc < keyChannels; ++kc)
                    acc += key[kc][i];
                x[i] = gainFor ((int) c, acc * scale) * x[i];
            }
        }
    }

private:
    /** Compressor::processSample / NoiseGate::processSample, minus the final `gain * input`. */
    float gainFor (int channel, float keySample) noexcept
    {
        if (isGate)
        {
            auto env = rmsFilter.processSample (channel, keySample);
            env = envelopeFilter.processSample (channel, env);
            return (env > threshold) ? 1.0f : std::pow (env * thresholdInverse, exponent);
        }
        const auto env = envelopeFilter.processSample (channel, keySample);
        return (env < threshold) ? 1.0f : std::pow (env * thresholdInverse, exponent);
    }

    const bool isGate;
    juce::dsp::BallisticsFilter<float> rmsFilter, envelopeFilter;
    float threshold = 1.0f, thresholdInverse = 1.0f, exponent = 0.0f;
};

/** pedalboard/plugins/BrickwallLimiter.h, ported line for line (true_peak=False). */
class BrickwallFx final : public StrataEffect
{
public:
    explicit BrickwallFx (const std::vector<ParamSpec>& s) : StrataEffect ("brickwall", s) {}

    int getLatencySamples() const noexcept override { return activeLookahead; }

protected:
    void paramsChanged (bool) override {}

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        const float lookaheadMs = (float) param (2);
        const int baseLookahead = std::max (1, (int) (s.sampleRate * lookaheadMs / 1000.0f));
        activeLookahead = baseLookahead;
        delayLine.setMaximumDelayInSamples (activeLookahead + 1);
        delayLine.prepare (s);
        delayLine.setDelay ((float) activeLookahead);
        peakBuffer.assign (s.maximumBlockSize, 0.0f);
        resetDsp();
    }

    void resetDsp() override
    {
        delayLine.reset();
        currentGain = 1.0f;
        holdCounter = 0;
    }

    void processDsp (juce::dsp::AudioBlock<float>& io) noexcept override
    {
        const int numSamples = (int) io.getNumSamples();
        const int numChannels = (int) io.getNumChannels();
        const float ceilingLinear = std::pow (10.0f, (float) param (0) / 20.0f);
        const float releaseCoeff = std::exp (-1.0f / (float) std::max (1, (int) (spec.sampleRate * (float) param (1) / 1000.0f)));
        const int lookaheadSamples = activeLookahead;

        for (int i = 0; i < numSamples; ++i)
        {
            float peak = 0.0f;
            for (int ch = 0; ch < numChannels; ++ch)
            {
                const float v = std::abs (io.getChannelPointer ((size_t) ch)[i]);
                if (v > peak)
                    peak = v;
            }
            peakBuffer[(size_t) i] = peak;
        }

        for (int i = 0; i < numSamples; ++i)
        {
            const float peak = peakBuffer[(size_t) i];
            const float targetGain = (peak > ceilingLinear) ? (ceilingLinear / std::max (peak, 1e-30f)) : 1.0f;

            if (targetGain < currentGain)
            {
                currentGain = targetGain;
                holdCounter = lookaheadSamples;
            }
            else if (targetGain < 1.0f)
            {
                holdCounter = lookaheadSamples;
            }
            else if (holdCounter > 0)
            {
                holdCounter--;
            }
            else
            {
                currentGain += (1.0f - releaseCoeff) * (1.0f - currentGain);
            }

            for (int ch = 0; ch < numChannels; ++ch)
            {
                float* p = io.getChannelPointer ((size_t) ch);
                delayLine.pushSample (ch, p[i]);
                const float delayed = delayLine.popSample (ch);
                p[i] = juce::jlimit (-ceilingLinear, ceilingLinear, delayed * currentGain);
            }
        }
    }

private:
    juce::dsp::DelayLine<float, juce::dsp::DelayLineInterpolationTypes::None> delayLine;
    std::vector<float> peakBuffer;
    int activeLookahead = 0, holdCounter = 0;
    float currentGain = 1.0f;
};

/** pedalboard.Reverb = juce::dsp::Reverb (parameters set before prepare, so no initial ramp). */
class ReverbFx final : public StrataEffect
{
public:
    explicit ReverbFx (const std::vector<ParamSpec>& s) : StrataEffect ("reverb", s) {}

protected:
    void paramsChanged (bool) override
    {
        auto p = reverb.getParameters();
        p.roomSize = (float) param (0);
        p.damping = (float) param (1);
        p.wetLevel = (float) param (2);
        p.dryLevel = (float) param (3);
        p.width = (float) param (4);
        reverb.setParameters (p);
    }

    // prepare() keeps the tail when the rate is unchanged: clear it, so every offline
    // render starts from silence (renders of a song with a reverb were not repeatable).
    void prepareDsp (const juce::dsp::ProcessSpec& s) override { reverb.prepare (s); reverb.reset(); }
    void resetDsp() override                                   { reverb.reset(); }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        if (b.getNumChannels() > 2)
            b = b.getSubsetChannelBlock (0, 2);
        juce::dsp::ProcessContextReplacing<float> ctx (b);
        reverb.process (ctx);
    }

private:
    juce::dsp::Reverb reverb;
};

/** pedalboard.Convolution: juce convolution (stereo, untrimmed, normalised) + a linear dry/wet mixer. */
class ConvolutionFx final : public StrataEffect
{
public:
    explicit ConvolutionFx (const std::vector<ParamSpec>& s) : StrataEffect ("convolution", s)
    {
        validateFile();
    }

protected:
    void paramsChanged (bool) override { mixer.setWetMixProportion ((float) param (1)); }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        if (fileOk)
            convolution.loadImpulseResponse (irFile, juce::dsp::Convolution::Stereo::yes,
                                             juce::dsp::Convolution::Trim::no, 0,
                                             juce::dsp::Convolution::Normalise::yes);
        convolution.prepare (s);   // makes the most recently loaded IR active for the first block
        mixer.prepare (s);
        mixer.setWetMixProportion ((float) param (1));
        resetDsp();
    }

    void resetDsp() override
    {
        convolution.reset();
        mixer.reset();
        mixer.setWetMixProportion ((float) param (1));
    }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        mixer.pushDrySamples (b);
        juce::dsp::ProcessContextReplacing<float> ctx (b);
        convolution.process (ctx);
        mixer.mixWetSamples (b);
    }

    void textParamChanged (int) override
    {
        validateFile();
        if (fileOk && prepared)   // the JUCE loader is wait-free and may run alongside process()
            convolution.loadImpulseResponse (irFile, juce::dsp::Convolution::Stereo::yes,
                                             juce::dsp::Convolution::Trim::no, 0,
                                             juce::dsp::Convolution::Normalise::yes);
    }

private:
    juce::dsp::Convolution convolution;
    juce::dsp::DryWetMixer<float> mixer;
    juce::File irFile;
    bool fileOk = false;

    void validateFile()
    {
        const auto path = textParam (0);
        fileOk = false;
        if (path.isNotEmpty() && juce::File::isAbsolutePath (path) && juce::File (path).existsAsFile())
        {
            juce::AudioFormatManager fm;
            fm.registerBasicFormats();
            std::unique_ptr<juce::AudioFormatReader> reader (fm.createReaderFor (juce::File (path)));
            fileOk = reader != nullptr && reader->lengthInSamples > 0;
        }
        irFile = fileOk ? juce::File (path) : juce::File();
        setError (fileOk ? juce::String() : "could not load impulse response '" + path + "'");
        active.store (fileOk, std::memory_order_release);
    }
};

/** pedalboard/plugins/Delay.h. */
class DelayFx final : public StrataEffect
{
public:
    explicit DelayFx (const std::vector<ParamSpec>& s) : StrataEffect ("delay", s) {}

protected:
    void paramsChanged (bool) override
    {
        delaySeconds = (float) param (0);
        feedback = (float) param (1);
        mix = (float) param (2);
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        // pedalboard reserves 30 s; the registry caps the delay at 4 s, and the size of the
        // ring does not change the output of a non-interpolating delay line.
        delayLine.setMaximumDelayInSamples ((int) (4.0 * s.sampleRate) + 16);
        delayLine.prepare (s);
        delayLine.setDelay ((float) (int) (delaySeconds * s.sampleRate));
    }

    void resetDsp() override { delayLine.reset(); }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        const float dryVolume = 1.0f - mix;
        const float wetVolume = mix;
        if (delaySeconds == 0.0f)
            return;
        delayLine.setDelay ((float) (int) (delaySeconds * spec.sampleRate));

        for (size_t c = 0; c < b.getNumChannels(); ++c)
        {
            float* x = b.getChannelPointer (c);
            for (size_t i = 0; i < b.getNumSamples(); ++i)
            {
                const float delayOutput = delayLine.popSample ((int) c);
                delayLine.pushSample ((int) c, x[i] + (feedback * delayOutput));
                x[i] = (x[i] * dryVolume) + (wetVolume * delayOutput);
            }
        }
    }

private:
    juce::dsp::DelayLine<float, juce::dsp::DelayLineInterpolationTypes::None> delayLine;
    float delaySeconds = 1.0f, feedback = 0.0f, mix = 1.0f;
};

/** pedalboard.Chorus / Phaser = juce::dsp::Chorus / Phaser. */
template <typename DspType>
class JuceModFx final : public StrataEffect
{
public:
    JuceModFx (const juce::String& key, const std::vector<ParamSpec>& s) : StrataEffect (key, s) {}

protected:
    void paramsChanged (bool) override
    {
        dsp.setRate ((float) param (0));
        dsp.setDepth ((float) param (1));
        if constexpr (std::is_same_v<DspType, juce::dsp::Chorus<float>>)
            dsp.setCentreDelay ((float) param (2));
        else
            dsp.setCentreFrequency ((float) param (2));
        dsp.setFeedback ((float) param (3));
        dsp.setMix ((float) param (4));
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override { dsp.prepare (s); }
    void resetDsp() override                                   { dsp.reset(); }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        juce::dsp::ProcessContextReplacing<float> ctx (b);
        dsp.process (ctx);
    }

private:
    DspType dsp;
};

/** pedalboard/plugins/Distortion.h: dB gain then tanh. */
class DistortionFx final : public StrataEffect
{
public:
    explicit DistortionFx (const std::vector<ParamSpec>& s) : StrataEffect ("distortion", s)
    {
        chain.get<1>().functionToUse = [] (float x) { return std::tanh (x); };
    }

protected:
    void paramsChanged (bool initial) override
    {
        if (! initial)
            chain.get<0>().setGainDecibels ((float) param (0));
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        chain.prepare (s);
        chain.get<0>().setGainDecibels ((float) param (0));
    }

    void resetDsp() override { chain.reset(); }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        juce::dsp::ProcessContextReplacing<float> ctx (b);
        chain.process (ctx);
    }

private:
    juce::dsp::ProcessorChain<juce::dsp::Gain<float>, juce::dsp::WaveShaper<float>> chain;
};

/** pedalboard/plugins/Clipping.h. */
class ClippingFx final : public StrataEffect
{
public:
    explicit ClippingFx (const std::vector<ParamSpec>& s) : StrataEffect ("clipping", s) {}

protected:
    void paramsChanged (bool) override
    {
        const float thr = (float) param (0);
        negative = -juce::Decibels::decibelsToGain<float> (thr);
        positive = juce::Decibels::decibelsToGain<float> (thr);
    }

    void prepareDsp (const juce::dsp::ProcessSpec&) override {}
    void resetDsp() override {}

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        for (size_t c = 0; c < b.getNumChannels(); ++c)
            juce::FloatVectorOperations::clip (b.getChannelPointer (c), b.getChannelPointer (c),
                                               negative, positive, (int) b.getNumSamples());
    }

private:
    float negative = -1.0f, positive = 1.0f;
};

/** builtins.WidthProcessor (mid/side). Mono passes through. */
class WidthFx final : public StrataEffect
{
public:
    explicit WidthFx (const std::vector<ParamSpec>& s) : StrataEffect ("width", s) {}

protected:
    void paramsChanged (bool) override
    {
        const double w = juce::jlimit (0.0, 2.0, param (0));
        sideScale = (float) (0.5 * w);
    }

    void prepareDsp (const juce::dsp::ProcessSpec&) override {}
    void resetDsp() override {}

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        if (b.getNumChannels() < 2)
            return;
        float* l = b.getChannelPointer (0);
        float* r = b.getChannelPointer (1);
        for (size_t i = 0; i < b.getNumSamples(); ++i)
        {
            const float mid = (l[i] + r[i]) * 0.5f;
            const float side = (l[i] - r[i]) * sideScale;
            l[i] = mid + side;
            r[i] = mid - side;
        }
    }

private:
    float sideScale = 0.5f;
};

/** eq.ParametricEq: six RBJ biquads in float32 sosfilt form. */
class EqFx final : public StrataEffect
{
public:
    explicit EqFx (const std::vector<ParamSpec>& s) : StrataEffect ("eq", s) {}

protected:
    void paramsChanged (bool) override
    {
        for (int b = 0; b < numBands; ++b)
            enabled[b] = design ((int) param (b * 4), param (b * 4 + 1), param (b * 4 + 2), param (b * 4 + 3),
                                 spec.sampleRate, coeffs[b]);
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        state.assign ((size_t) s.numChannels * numBands, Df2t {});
    }

    void resetDsp() override
    {
        for (auto& z : state)
            z.clear();
    }

    void processDsp (juce::dsp::AudioBlock<float>& blk) noexcept override
    {
        for (size_t c = 0; c < blk.getNumChannels(); ++c)
        {
            float* x = blk.getChannelPointer (c);
            Df2t* z = state.data() + c * numBands;
            for (size_t i = 0; i < blk.getNumSamples(); ++i)
            {
                float v = x[i];
                for (int b = 0; b < numBands; ++b)
                    if (enabled[b])
                        v = z[b].tick (coeffs[b], v);
                x[i] = v;
            }
        }
    }

private:
    static constexpr int numBands = 6;
    Sos32 coeffs[numBands];
    bool enabled[numBands] {};
    std::vector<Df2t> state;

    /** eq._biquad. Returns false when the band is flat (omitted from the cascade). */
    static bool design (int kind, double freqIn, double gainDb, double qIn, double sampleRate, Sos32& out) noexcept
    {
        if (kind == eqOff)
            return false;
        const bool gainType = kind == eqPeak || kind == eqLowShelf || kind == eqHighShelf;
        if (gainType && std::abs (gainDb) < 1e-6)
            return false;

        const double pi = 3.141592653589793;
        const double nyquist = sampleRate * 0.5;
        const double freq = juce::jlimit (1.0, nyquist * 0.999, freqIn);
        const double q = juce::jlimit (0.05, 40.0, qIn);
        const double w0 = 2.0 * pi * freq / sampleRate;
        const double cw = std::cos (w0);
        const double sw = std::sin (w0);
        const double alpha = sw / (2.0 * q);
        double b0, b1, b2, a0, a1, a2;

        if (kind == eqPeak)
        {
            const double amp = std::pow (10.0, gainDb / 40.0);
            b0 = 1.0 + alpha * amp; b1 = -2.0 * cw; b2 = 1.0 - alpha * amp;
            a0 = 1.0 + alpha / amp; a1 = -2.0 * cw; a2 = 1.0 - alpha / amp;
        }
        else if (kind == eqLowShelf || kind == eqHighShelf)
        {
            const double amp = std::pow (10.0, gainDb / 40.0);
            const double root = 2.0 * std::sqrt (amp) * alpha;
            const double plus = amp + 1.0, minus = amp - 1.0;
            if (kind == eqLowShelf)
            {
                b0 = amp * (plus - minus * cw + root);
                b1 = 2.0 * amp * (minus - plus * cw);
                b2 = amp * (plus - minus * cw - root);
                a0 = plus + minus * cw + root;
                a1 = -2.0 * (minus + plus * cw);
                a2 = plus + minus * cw - root;
            }
            else
            {
                b0 = amp * (plus + minus * cw + root);
                b1 = -2.0 * amp * (minus + plus * cw);
                b2 = amp * (plus + minus * cw - root);
                a0 = plus - minus * cw + root;
                a1 = 2.0 * (minus - plus * cw);
                a2 = plus - minus * cw - root;
            }
        }
        else if (kind == eqHighPass)
        {
            b0 = (1.0 + cw) / 2.0; b1 = -(1.0 + cw); b2 = (1.0 + cw) / 2.0;
            a0 = 1.0 + alpha; a1 = -2.0 * cw; a2 = 1.0 - alpha;
        }
        else if (kind == eqLowPass)
        {
            b0 = (1.0 - cw) / 2.0; b1 = 1.0 - cw; b2 = (1.0 - cw) / 2.0;
            a0 = 1.0 + alpha; a1 = -2.0 * cw; a2 = 1.0 - alpha;
        }
        else
        {
            return false;
        }

        if (std::abs (a0) < 1e-12)
            return false;
        out.b0 = (float) (b0 / a0);
        out.b1 = (float) (b1 / a0);
        out.b2 = (float) (b2 / a0);
        out.a1 = (float) (a1 / a0);
        out.a2 = (float) (a2 / a0);
        return true;
    }
};

/** builtins.DeEsser: LR4 split, the high band compressed by a peak follower (attack 1 ms). */
class DeEsserFx final : public StrataEffect
{
public:
    explicit DeEsserFx (const std::vector<ParamSpec>& s) : StrataEffect ("de_esser", s) {}

protected:
    void paramsChanged (bool) override
    {
        const double sr = spec.sampleRate;
        const double wn = crossoverWn (param (0), sr);
        low = butter2 (wn, false);
        high = butter2 (wn, true);
        thr = (float) std::pow (10.0, param (1) / 20.0);
        const double ratio = std::max (1.0, param (2));
        exponent = (float) (1.0 / std::max (1.0, ratio) - 1.0);
        aAtt = followerCoeff (sr, 1.0);
        aRel = followerCoeff (sr, param (3));
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override { channels.assign (s.numChannels, Channel {}); }
    void resetDsp() override                                   { for (auto& c : channels) c = Channel {}; }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        for (size_t c = 0; c < b.getNumChannels(); ++c)
        {
            auto& st = channels[c];
            float* x = b.getChannelPointer (c);
            for (size_t i = 0; i < b.getNumSamples(); ++i)
            {
                const float in = x[i];
                const float lo = st.lp2.tick (low, st.lp1.tick (low, in));
                const float hi = st.hp2.tick (high, st.hp1.tick (high, in));
                const float env = follow (st.env, std::abs (hi), aAtt, aRel);
                x[i] = lo + hi * downwardGain (env, thr, exponent);
            }
        }
    }

private:
    struct Channel
    {
        Df2t lp1, lp2, hp1, hp2;
        double env = 0.0;
    };
    std::vector<Channel> channels;
    Sos32 low, high;
    float thr = 1.0f, exponent = 0.0f, aAtt = 0.0f, aRel = 0.0f;
};

/** builtins.MultibandCompressor: two LR4 splits, three peak-follower compressors, makeup. */
class MultibandFx final : public StrataEffect
{
public:
    explicit MultibandFx (const std::vector<ParamSpec>& s) : StrataEffect ("multiband", s) {}

protected:
    void paramsChanged (bool) override
    {
        const double sr = spec.sampleRate;
        const double wnLo = crossoverWn (param (0), sr), wnHi = crossoverWn (param (1), sr);
        loLow = butter2 (wnLo, false);
        loHigh = butter2 (wnLo, true);
        hiLow = butter2 (wnHi, false);
        hiHigh = butter2 (wnHi, true);
        for (int i = 0; i < 3; ++i)
            thr[i] = (float) std::pow (10.0, param (2 + i) / 20.0);
        const double ratio = std::max (1.0, param (5));
        exponent = (float) (1.0 / std::max (1.0, ratio) - 1.0);
        aAtt = followerCoeff (sr, param (6));
        aRel = followerCoeff (sr, param (7));
        makeup = (float) std::pow (10.0, param (8) / 20.0);
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override { channels.assign (s.numChannels, Channel {}); }
    void resetDsp() override                                   { for (auto& c : channels) c = Channel {}; }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        for (size_t c = 0; c < b.getNumChannels(); ++c)
        {
            auto& st = channels[c];
            float* x = b.getChannelPointer (c);
            for (size_t i = 0; i < b.getNumSamples(); ++i)
            {
                const float in = x[i];
                const float lowBand = st.z[1].tick (loLow, st.z[0].tick (loLow, in));
                const float rest = st.z[3].tick (loHigh, st.z[2].tick (loHigh, in));
                const float midBand = st.z[5].tick (hiLow, st.z[4].tick (hiLow, rest));
                const float highBand = st.z[7].tick (hiHigh, st.z[6].tick (hiHigh, rest));

                const float gl = downwardGain (follow (st.env[0], std::abs (lowBand), aAtt, aRel), thr[0], exponent);
                const float gm = downwardGain (follow (st.env[1], std::abs (midBand), aAtt, aRel), thr[1], exponent);
                const float gh = downwardGain (follow (st.env[2], std::abs (highBand), aAtt, aRel), thr[2], exponent);

                float out = 0.0f;
                out += lowBand * gl;
                out += midBand * gm;
                out += highBand * gh;
                x[i] = out * makeup;
            }
        }
    }

private:
    struct Channel
    {
        Df2t z[8];
        double env[3] { 0.0, 0.0, 0.0 };
    };
    std::vector<Channel> channels;
    Sos32 loLow, loHigh, hiLow, hiHigh;
    float thr[3] { 1, 1, 1 }, exponent = 0, aAtt = 0, aRel = 0, makeup = 1;
};

/** pedalboard.PitchShift (Rubber Band) approximated with SoundTouch at a fixed latency. */
class PitchFx final : public StrataEffect
{
public:
    explicit PitchFx (const std::vector<ParamSpec>& s) : StrataEffect ("pitch_shift", s) {}

    int getLatencySamples() const noexcept override { return latency; }
    bool isApproximate() const noexcept override    { return true; }

protected:
    void paramsChanged (bool initial) override
    {
        const double st = param (0);
        if (! initial && st != currentSemitones)
            shifter.setSemitones (st);   // not strictly RT-safe, see PitchShifter
        currentSemitones = st;
    }

    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        shifter.prepare (s.sampleRate, (int) s.numChannels, (int) s.maximumBlockSize, currentSemitones);
        latency = shifter.getLatencySamples();
        bypassDelay.prepare ((int) s.numChannels, latency);
    }

    void resetDsp() override
    {
        shifter.reset();
        bypassDelay.clear();
    }

    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        float* chans[16] {};
        const int nch = std::min ((int) b.getNumChannels(), 16);
        for (int c = 0; c < nch; ++c)
            chans[c] = b.getChannelPointer ((size_t) c);

        if (currentSemitones == 0.0)   // unshifted: a clean delay of the same length
            bypassDelay.process (chans, chans, nch, (int) b.getNumSamples());
        else
            shifter.process (chans, nch, (int) b.getNumSamples());
    }

private:
    detail::PitchShifter shifter;
    FixedDelay bypassDelay;
    double currentSemitones = 0.0;
    int latency = 0;
};

// Strata's own voice effects: ensemble, flanger, saturator, harmonizer, vocoder, Room/Hall/Plate.
#include "StrataVoxFx.h"

} // namespace

//==============================================================================
// ParamSpec / registry API
//==============================================================================
double ParamSpec::clampToStored (const juce::var& value) const
{
    if (isChoice())
    {
        if (value.isString())
        {
            const int idx = choices.indexOf (value.toString());
            if (idx >= 0)
                return idx;
        }
        return defaultValue;
    }

    double d = 0.0;
    bool ok = true;
    if (value.isBool())
        d = (bool) value ? 1.0 : 0.0;
    else if (value.isInt() || value.isInt64() || value.isDouble())
        d = (double) value;
    else if (value.isString())
        ok = parsePythonFloat (value.toString(), d);
    else
        ok = false;

    if (! ok || std::isnan (d))
        return defaultValue;
    return juce::jlimit (minimum, maximum, d);
}

juce::var ParamSpec::storedToVar (double stored) const
{
    if (isChoice())
        return choices[juce::jlimit (0, choices.size() - 1, (int) stored)];
    return stored;
}

const std::vector<ParamSpec>* findEffectParams (const juce::String& effectKey)
{
    for (auto& entry : registry())
        if (entry.first == effectKey)
            return &entry.second;
    return nullptr;
}

juce::StringArray getBuiltinEffectKeys()
{
    juce::StringArray keys;
    for (auto& entry : registry())
        keys.add (entry.first);
    return keys;
}

//==============================================================================
// StrataEffect
//==============================================================================
StrataEffect::StrataEffect (const juce::String& effectKey, const std::vector<ParamSpec>& paramSpecs)
    : key (effectKey), specs (paramSpecs)
{
    values.reset (new std::atomic<double>[std::max<size_t> (1, specs.size())]);
    snapshot.assign (specs.size(), 0.0);
    for (size_t i = 0; i < specs.size(); ++i)
    {
        values[i].store (specs[i].isText ? 0.0 : specs[i].defaultValue);
        textValues.add (specs[i].isText ? specs[i].defaultText : juce::String());
    }
    takeSnapshot();
}

StrataEffect::~StrataEffect() = default;

std::unique_ptr<StrataEffect> StrataEffect::create (const juce::String& k)
{
    const auto* s = findEffectParams (k);
    if (s == nullptr)
        return nullptr;

    if (k == "gain")        return std::make_unique<GainFx> (*s);
    if (k == "eq")          return std::make_unique<EqFx> (*s);
    if (k == "highpass")    return std::make_unique<JuceIirFx> (k, *s, JuceIirFx::highpass1);
    if (k == "lowpass")     return std::make_unique<JuceIirFx> (k, *s, JuceIirFx::lowpass1);
    if (k == "peak_eq")     return std::make_unique<JuceIirFx> (k, *s, JuceIirFx::peak);
    if (k == "low_shelf")   return std::make_unique<JuceIirFx> (k, *s, JuceIirFx::lowShelf);
    if (k == "high_shelf")  return std::make_unique<JuceIirFx> (k, *s, JuceIirFx::highShelf);
    if (k == "gate")        return std::make_unique<SidechainDynamicsFx> (k, *s);
    if (k == "compressor")  return std::make_unique<SidechainDynamicsFx> (k, *s);
    if (k == "de_esser")    return std::make_unique<DeEsserFx> (*s);
    if (k == "multiband")   return std::make_unique<MultibandFx> (*s);
    if (k == "limiter")     return std::make_unique<JuceDynamicsFx<juce::dsp::Limiter<float>>> (k, *s);
    if (k == "brickwall")   return std::make_unique<BrickwallFx> (*s);
    if (k == "reverb")      return std::make_unique<ReverbFx> (*s);
    if (k == "convolution") return std::make_unique<ConvolutionFx> (*s);
    if (k == "delay")       return std::make_unique<DelayFx> (*s);
    if (k == "chorus")      return std::make_unique<JuceModFx<juce::dsp::Chorus<float>>> (k, *s);
    if (k == "phaser")      return std::make_unique<JuceModFx<juce::dsp::Phaser<float>>> (k, *s);
    if (k == "pitch_shift") return std::make_unique<PitchFx> (*s);
    if (k == "width")       return std::make_unique<WidthFx> (*s);
    if (k == "distortion")  return std::make_unique<DistortionFx> (*s);
    if (k == "clipping")    return std::make_unique<ClippingFx> (*s);
    if (k == "ensemble")    return std::make_unique<EnsembleFx> (*s);
    if (k == "flanger")     return std::make_unique<FlangerFx> (*s);
    if (k == "saturator")   return std::make_unique<SaturatorFx> (*s);
    if (k == "harmonizer")  return std::make_unique<HarmonizerFx> (*s);
    if (k == "vocoder")     return std::make_unique<VocoderFx> (*s);
    if (k == "space_reverb") return std::make_unique<SpaceReverbFx> (*s);
    return nullptr;
}

int StrataEffect::getParamIndex (const juce::String& paramKey) const noexcept
{
    for (size_t i = 0; i < specs.size(); ++i)
        if (specs[i].key == paramKey)
            return (int) i;
    return -1;
}

void StrataEffect::takeSnapshot() noexcept
{
    for (size_t i = 0; i < specs.size(); ++i)
        snapshot[i] = values[i].load (std::memory_order_relaxed);
}

void StrataEffect::prepare (double sampleRate, int maximumBlockSize, int numChannels)
{
    spec = { sampleRate, (juce::uint32) std::max (1, maximumBlockSize), (juce::uint32) std::max (1, numChannels) };
    appliedVersion = version.load (std::memory_order_acquire);
    takeSnapshot();
    paramsChanged (true);
    prepareDsp (spec);
    prepared = true;
}

void StrataEffect::reset()
{
    if (prepared)
        resetDsp();
}

bool StrataEffect::setParam (const juce::String& paramKey, const juce::var& value)
{
    const int idx = getParamIndex (paramKey);
    if (idx < 0)
        return false;

    const auto& p = specs[(size_t) idx];
    if (p.isText)
    {
        const auto text = value.isVoid() ? p.defaultText : value.toString();
        {
            const juce::ScopedLock sl (textLock);
            textValues.set (idx, text);
        }
        if (p.key == "sidechain")
            sidechainRequested.store (text.isNotEmpty(), std::memory_order_relaxed);
        textParamChanged (idx);
        return true;
    }

    values[(size_t) idx].store (p.clampToStored (value), std::memory_order_relaxed);
    version.fetch_add (1, std::memory_order_release);
    return true;
}

void StrataEffect::setParams (const juce::var& paramsObject)
{
    if (auto* obj = paramsObject.getDynamicObject())
        for (auto& prop : obj->getProperties())
            setParam (prop.name.toString(), prop.value);
}

juce::var StrataEffect::getParam (const juce::String& paramKey) const
{
    const int idx = getParamIndex (paramKey);
    if (idx < 0)
        return {};
    const auto& p = specs[(size_t) idx];
    if (p.isText)
        return textParam (idx);
    return p.storedToVar (values[(size_t) idx].load (std::memory_order_relaxed));
}

juce::String StrataEffect::textParam (int index) const
{
    const juce::ScopedLock sl (textLock);
    return textValues[index];
}

void StrataEffect::setError (const juce::String& message)
{
    const juce::ScopedLock sl (errorLock);
    error = message;
}

juce::String StrataEffect::getError() const
{
    const juce::ScopedLock sl (errorLock);
    return error;
}

void StrataEffect::process (juce::AudioBuffer<float>& buffer, int numSamples,
                            const juce::AudioBuffer<float>* sidechain, int sidechainStart) noexcept
{
    if (! prepared || numSamples <= 0)
        return;

    const auto v = version.load (std::memory_order_acquire);
    if (v != appliedVersion)
    {
        appliedVersion = v;
        takeSnapshot();
        paramsChanged (false);
    }

    const int nch = std::min (buffer.getNumChannels(), (int) spec.numChannels);
    int done = 0;
    while (done < numSamples)   // never hand the DSP more than it was prepared for
    {
        const int n = std::min (numSamples - done, (int) spec.maximumBlockSize);
        juce::dsp::AudioBlock<float> block (buffer.getArrayOfWritePointers(), (size_t) nch, (size_t) done, (size_t) n);
        if (sidechain != nullptr && acceptsSidechain())
        {
            const float* key[64] {};
            const int kch = std::min (sidechain->getNumChannels(), 64);
            for (int c = 0; c < kch; ++c)
                key[c] = sidechain->getReadPointer (c) + sidechainStart + done;
            processDspSidechain (block, key, kch);
        }
        else
        {
            processDsp (block);
        }
        done += n;
    }
}

//==============================================================================
// StrataChain
//==============================================================================
static const char* const missingPluginNote = "plugin could not be loaded; slot bypassed";

struct StrataChain::Slot
{
    juce::String id, kind, name, pluginPath, pluginState, error;
    juce::var params;

    std::unique_ptr<StrataEffect> effect;
#if STRATA_FX_VST3
    std::unique_ptr<juce::AudioPluginInstance> plugin;
    juce::AudioBuffer<float> pluginBuffer;
    juce::MidiBuffer midi;
    int pluginIns = 0, pluginOuts = 0;
#endif

    std::atomic<bool> enabled { true };
    std::atomic<double> wet { 1.0 };

    // audio-thread state
    bool wasEnabled = true;
    int latency = 0;
    double wetCurrent = 1.0, wetStep = 0.0;
    int wetRemaining = 0;
    juce::AudioBuffer<float> dry;
    FixedDelay delay;

    bool hasProcessor() const noexcept
    {
        if (effect != nullptr)
            return effect->isActive();
#if STRATA_FX_VST3
        return plugin != nullptr;
#else
        return false;
#endif
    }
};

namespace
{
juce::String normaliseParamName (const juce::String& s)
{
    juce::String out;
    bool lastUnderscore = false;
    for (auto c : s.toLowerCase())
    {
        if (juce::CharacterFunctions::isLetterOrDigit (c))
        {
            out << juce::String::charToString (c);
            lastUnderscore = false;
        }
        else if (! lastUnderscore)
        {
            out << "_";
            lastUnderscore = true;
        }
    }
    return out.trimCharactersAtStart ("_").trimCharactersAtEnd ("_");
}

double clip01 (double v) { return juce::jlimit (0.0, 1.0, v); }

#if STRATA_FX_VST3
/** pedalboard's `setattr(plugin, name, value)`, approximated: the parameter is found by its
    snake_cased name; bools map to 0/1; numbers are in the plugin's own units (dB, Hz...) as in
    pedalboard, converted with the plugin's text-to-value parser when its round trip agrees,
    and otherwise taken as a normalised value if they lie in [0, 1]; strings go to the parser. */
bool setPluginParam (juce::AudioPluginInstance& plugin, const juce::String& name, const juce::var& value)
{
    const auto wanted = normaliseParamName (name);
    for (auto* p : plugin.getParameters())
    {
        if (normaliseParamName (p->getName (256)) != wanted)
            continue;
        float norm;
        if (value.isBool())
            norm = (bool) value ? 1.0f : 0.0f;
        else if (value.isString())
            norm = p->getValueForText (value.toString());
        else
        {
            const double d = (double) value;
            const float parsed = p->getValueForText (juce::String (d));
            const double back = p->getText (parsed, 64).retainCharacters ("0123456789.-+eE").getDoubleValue();
            const bool roundTrips = std::abs (back - d) <= 1e-3 + 0.02 * std::abs (d);
            norm = roundTrips ? parsed : ((d >= 0.0 && d <= 1.0) ? (float) d : parsed);
        }
        p->setValueNotifyingHost (juce::jlimit (0.0f, 1.0f, norm));
        return true;
    }
    return false;
}
#endif

juce::var sortedObject (const juce::var& v)
{
    if (auto* obj = v.getDynamicObject())
    {
        juce::StringArray keys;
        for (auto& p : obj->getProperties())
            keys.add (p.name.toString());
        keys.sort (false);
        auto* out = new juce::DynamicObject();
        for (auto& k : keys)
            out->setProperty (k, sortedObject (obj->getProperty (k)));
        return juce::var (out);
    }
    if (auto* arr = v.getArray())
    {
        juce::Array<juce::var> out;
        for (auto& x : *arr)
            out.add (sortedObject (x));
        return out;
    }
    return v;
}

juce::String slotKind (const juce::var& s)  { return s.getProperty ("kind", "builtin").toString(); }
juce::String slotName (const juce::var& s)  { return s.getProperty ("name", "Gain").toString(); }

/** A slot's params with Python's sanitise() applied for builtin effects (missing -> default). */
juce::var effectiveParams (const juce::var& slot)
{
    const auto params = slot.getProperty ("params", juce::var());
    if (slotKind (slot) == "vst3")
        return sortedObject (params);
    const auto* specs = findEffectParams (slotName (slot));
    if (specs == nullptr)
        return sortedObject (params);
    auto* out = new juce::DynamicObject();
    for (auto& p : *specs)
    {
        const auto raw = params.getProperty (p.key, juce::var());
        const bool has = params.getDynamicObject() != nullptr && params.getDynamicObject()->hasProperty (p.key);
        if (p.isText)
            out->setProperty (p.key, has ? (raw.isVoid() ? juce::var (p.defaultText) : juce::var (raw.toString())) : juce::var (p.defaultText));
        else
            out->setProperty (p.key, p.storedToVar (has ? p.clampToStored (raw) : p.defaultValue));
    }
    return sortedObject (juce::var (out));
}
} // namespace

StrataChain::StrataChain() = default;
StrataChain::~StrataChain() = default;

std::unique_ptr<StrataChain> StrataChain::fromJson (const juce::String& json)
{
    return fromVar (juce::JSON::parse (json));
}

std::unique_ptr<StrataChain> StrataChain::fromVar (const juce::var& v)
{
    std::unique_ptr<StrataChain> chain (new StrataChain());
    chain->bypassed.store ((bool) v.getProperty ("bypassed", false));
    chain->inputGainDb.store ((double) v.getProperty ("input_gain_db", 0.0));
    chain->outputGainDb.store ((double) v.getProperty ("output_gain_db", 0.0));
    chain->fingerprintFull = fingerprint (v);
    chain->fingerprintStructural = structuralFingerprint (v);

    if (auto* arr = v.getProperty ("slots", juce::var()).getArray())
    {
        for (auto& sv : *arr)
        {
            auto slot = std::make_unique<Slot>();
            slot->id = sv.getProperty ("id", "").toString();
            slot->kind = slotKind (sv);
            slot->name = slotName (sv);
            slot->enabled.store ((bool) sv.getProperty ("enabled", true));
            slot->wet.store ((double) sv.getProperty ("wet", 1.0));
            slot->params = sv.getProperty ("params", juce::var());
            slot->pluginPath = sv.getProperty ("plugin_path", "").toString();
            slot->pluginState = sv.getProperty ("plugin_state", "").toString();

            if (slot->kind == "vst3")
            {
#if STRATA_FX_VST3
                juce::VST3PluginFormat format;
                juce::OwnedArray<juce::PluginDescription> types;
                if (slot->pluginPath.isNotEmpty())
                    format.findAllTypesForFile (types, slot->pluginPath);

                juce::String err;
                if (! types.isEmpty())
                    slot->plugin = format.createInstanceFromDescription (*types[0], 44100.0, 512, err);

                if (slot->plugin == nullptr)
                {
                    slot->error = err.isNotEmpty() ? err : juce::String (missingPluginNote);
                }
                else
                {
                    bool stateOk = true;
                    if (slot->pluginState.isNotEmpty())
                    {
                        // Standard base64 (Python's base64.b64encode) -- not MemoryBlock::fromBase64Encoding,
                        // which is JUCE's own format.
                        juce::MemoryOutputStream decoded;
                        if (juce::Base64::convertFromBase64 (decoded, slot->pluginState.trim()) && decoded.getDataSize() > 0)
                            slot->plugin->setStateInformation (decoded.getData(), (int) decoded.getDataSize());
                        else
                        {
                            slot->error = "saved plugin state was rejected: invalid base64";
                            stateOk = false;   // Python stops here: named params are not applied
                        }
                    }
                    if (stateOk)
                        if (auto* obj = slot->params.getDynamicObject())
                            for (auto& prop : obj->getProperties())
                                setPluginParam (*slot->plugin, prop.name.toString(), prop.value);   // renamed params are skipped
                }
#else
                slot->error = juce::String (missingPluginNote) + " (VST3 hosting not compiled in)";
#endif
            }
            else
            {
                slot->effect = StrataEffect::create (slot->name);
                if (slot->effect == nullptr)
                    slot->error = "unknown effect '" + slot->name + "'";
                else
                {
                    slot->effect->setParams (slot->params);
                    if (! slot->effect->isActive())
                        slot->error = slot->effect->getError();
                }
            }

            chain->slots.push_back (std::move (slot));
        }
    }

    return chain;
}

void StrataChain::prepare (double sr, int maximumBlockSize, int nch)
{
    sampleRate = sr;
    maxBlock = std::max (1, maximumBlockSize);
    numChannels = std::max (1, nch);
    totalLatency = 0;

    for (auto& s : slots)
    {
        s->latency = 0;
        if (s->effect != nullptr)
        {
            s->effect->prepare (sr, maxBlock, numChannels);
            s->latency = s->effect->getLatencySamples();
        }
#if STRATA_FX_VST3
        else if (s->plugin != nullptr)
        {
            auto& p = *s->plugin;
            p.releaseResources();
            juce::AudioProcessor::BusesLayout layout;
            if (p.getBusCount (true) > 0)
                layout.inputBuses.add (juce::AudioChannelSet::canonicalChannelSet (numChannels));
            layout.outputBuses.add (juce::AudioChannelSet::canonicalChannelSet (numChannels));
            if (p.checkBusesLayoutSupported (layout))
                p.setBusesLayout (layout);
            p.setRateAndBufferSizeDetails (sr, maxBlock);
            p.prepareToPlay (sr, maxBlock);
            s->pluginIns = p.getTotalNumInputChannels();
            s->pluginOuts = p.getTotalNumOutputChannels();
            s->pluginBuffer.setSize (std::max ({ s->pluginIns, s->pluginOuts, numChannels, 1 }), maxBlock);
            s->midi.ensureSize (256);
            s->latency = std::max (0, p.getLatencySamples());
        }
#endif
        if (! s->hasProcessor() && s->effect == nullptr)
            s->latency = 0;

        s->dry.setSize (numChannels, maxBlock);
        s->delay.prepare (numChannels, s->latency);
        s->wetCurrent = clip01 (s->wet.load());
        s->wetRemaining = 0;
        s->wasEnabled = s->enabled.load();
        totalLatency += s->latency;
    }

    inRamp = {};
    inRamp.current = inRamp.target = (float) std::pow (10.0, inputGainDb.load() / 20.0);
    outRamp = {};
    outRamp.current = outRamp.target = (float) std::pow (10.0, outputGainDb.load() / 20.0);
    prepared = true;
}

void StrataChain::reset()
{
    for (auto& s : slots)
    {
        if (s->effect != nullptr)
            s->effect->reset();
#if STRATA_FX_VST3
        else if (s->plugin != nullptr)
            s->plugin->reset();
#endif
        s->delay.clear();
    }
}

namespace
{
/** Smoothly ramps chain gains on change; while steady, multiplies exactly like numpy (`out * gain`). */
template <typename RampT>
void applyGain (RampT& ramp, float target, juce::AudioBuffer<float>& buffer, int nch, int n, double sampleRate) noexcept
{
    if (target != ramp.target)
    {
        ramp.target = target;
        ramp.remaining = std::max (1, (int) (0.02 * sampleRate));
        ramp.step = (ramp.target - ramp.current) / (float) ramp.remaining;
    }

    if (ramp.remaining <= 0)
    {
        if (ramp.current != 1.0f)
            for (int c = 0; c < nch; ++c)
                juce::FloatVectorOperations::multiply (buffer.getWritePointer (c), ramp.current, n);
        return;
    }

    const int rampN = std::min (n, ramp.remaining);
    for (int i = 0; i < rampN; ++i)
    {
        ramp.current += ramp.step;
        for (int c = 0; c < nch; ++c)
            buffer.getWritePointer (c)[i] *= ramp.current;
    }
    ramp.remaining -= rampN;
    if (ramp.remaining == 0)
        ramp.current = ramp.target;
    if (rampN < n && ramp.current != 1.0f)
        for (int c = 0; c < nch; ++c)
            juce::FloatVectorOperations::multiply (buffer.getWritePointer (c) + rampN, ramp.current, n - rampN);
}
} // namespace

void StrataChain::process (juce::AudioBuffer<float>& buffer, int numSamples,
                           const juce::AudioBuffer<float>* sidechain) noexcept
{
    if (! prepared || numSamples <= 0)
        return;

    if (sidechain != nullptr && (sidechain->getNumChannels() <= 0 || sidechain->getNumSamples() < numSamples))
        sidechain = nullptr;   // too short to key this block: run unkeyed rather than read past it

    // Keep every block within what the effects were prepared for.
    if (numSamples > maxBlock)
    {
        for (int start = 0; start < numSamples; start += maxBlock)
        {
            const int n = std::min (maxBlock, numSamples - start);
            float* ptrs[64] {};
            const int nch = std::min (buffer.getNumChannels(), 64);
            for (int c = 0; c < nch; ++c)
                ptrs[c] = buffer.getWritePointer (c) + start;
            juce::AudioBuffer<float> view (ptrs, nch, n);
            processBlock (view, n, sidechain, start);
        }
        return;
    }

    processBlock (buffer, numSamples, sidechain, 0);
}

void StrataChain::processBlock (juce::AudioBuffer<float>& buffer, int numSamples,
                                const juce::AudioBuffer<float>* sidechain, int sidechainStart) noexcept
{
    const int n = numSamples;
    const int nch = std::min (buffer.getNumChannels(), numChannels);
    const bool byp = bypassed.load (std::memory_order_relaxed);

    if (! byp)
        applyGain (inRamp, (float) std::pow (10.0, inputGainDb.load (std::memory_order_relaxed) / 20.0), buffer, nch, n, sampleRate);

    for (auto& sp : slots)
    {
        auto& s = *sp;
        if (! s.hasProcessor())
            continue;   // Python: processor is None -> the slot is skipped

        float* io[64] {};
        float* dryPtrs[64] {};
        for (int c = 0; c < nch; ++c)
        {
            io[c] = buffer.getWritePointer (c);
            dryPtrs[c] = s.dry.getWritePointer (c);
        }

        if (s.latency > 0)   // the dry path (and a disabled slot) are delayed to stay aligned
            s.delay.process (io, dryPtrs, nch, n);

        const bool en = ! byp && s.enabled.load (std::memory_order_relaxed);
        if (! en)
        {
            if (s.latency > 0)
                for (int c = 0; c < nch; ++c)
                    juce::FloatVectorOperations::copy (io[c], dryPtrs[c], n);
            s.wasEnabled = false;
            continue;
        }

        if (! s.wasEnabled)
        {
            if (s.effect != nullptr)
                s.effect->reset();
#if STRATA_FX_VST3
            else if (s.plugin != nullptr)
                s.plugin->reset();
#endif
            s.wasEnabled = true;
        }

        const double target = clip01 (s.wet.load (std::memory_order_relaxed));
        if (target != s.wetCurrent && s.wetRemaining == 0)
        {
            s.wetRemaining = std::max (1, (int) (0.02 * sampleRate));
            s.wetStep = (target - s.wetCurrent) / s.wetRemaining;
        }

        const bool ramping = s.wetRemaining > 0;
        const bool needDry = ramping || s.wetCurrent < 1.0;
        if (needDry && s.latency == 0)
            for (int c = 0; c < nch; ++c)
                juce::FloatVectorOperations::copy (dryPtrs[c], io[c], n);

        if (s.effect != nullptr)
        {
            if (sidechain != nullptr && s.effect->wantsSidechain())
                s.effect->process (buffer, n, sidechain, sidechainStart);
            else
                s.effect->process (buffer, n);
        }
#if STRATA_FX_VST3
        else
        {
            auto& pb = s.pluginBuffer;
            const int pch = pb.getNumChannels();
            for (int c = 0; c < pch; ++c)
            {
                if (c < nch)
                    juce::FloatVectorOperations::copy (pb.getWritePointer (c), io[c], n);
                else if (nch == 1 && c < s.pluginIns)
                    juce::FloatVectorOperations::copy (pb.getWritePointer (c), io[0], n);
                else
                    juce::FloatVectorOperations::clear (pb.getWritePointer (c), n);
            }
            juce::AudioBuffer<float> view (pb.getArrayOfWritePointers(), pch, n);
            s.midi.clear();
            s.plugin->processBlock (view, s.midi);
            for (int c = 0; c < nch; ++c)
            {
                const int src = s.pluginOuts <= 1 ? 0 : std::min (c, s.pluginOuts - 1);
                juce::FloatVectorOperations::copy (io[c], pb.getReadPointer (src), n);
            }
        }
#endif

        if (ramping)
        {
            for (int i = 0; i < n; ++i)
            {
                if (s.wetRemaining > 0)
                {
                    s.wetCurrent += s.wetStep;
                    if (--s.wetRemaining == 0)
                        s.wetCurrent = target;
                }
                const float a = (float) (1.0 - s.wetCurrent), b = (float) s.wetCurrent;
                for (int c = 0; c < nch; ++c)
                    io[c][i] = dryPtrs[c][i] * a + io[c][i] * b;
            }
        }
        else if (s.wetCurrent < 1.0)
        {
            // chain.py: out * (1.0 - blend) + wet * blend, in float32
            const float a = (float) (1.0 - s.wetCurrent), b = (float) s.wetCurrent;
            for (int c = 0; c < nch; ++c)
                for (int i = 0; i < n; ++i)
                    io[c][i] = dryPtrs[c][i] * a + io[c][i] * b;
        }
    }

    if (! byp)
        applyGain (outRamp, (float) std::pow (10.0, outputGainDb.load (std::memory_order_relaxed) / 20.0), buffer, nch, n, sampleRate);
}

StrataChain::Slot* StrataChain::findSlot (const juce::String& slotId) const noexcept
{
    for (auto& s : slots)
        if (s->id == slotId)
            return s.get();
    return nullptr;
}

juce::AudioPluginInstance* StrataChain::getPluginInstance (const juce::String& slotId) const noexcept
{
#if STRATA_FX_VST3
    if (auto* s = findSlot (slotId))
        return s->plugin.get();
#else
    juce::ignoreUnused (slotId);
#endif
    return nullptr;
}

bool StrataChain::setSlotParam (const juce::String& slotId, const juce::String& paramKey, const juce::var& value)
{
    auto* s = findSlot (slotId);
    if (s == nullptr)
        return false;
    if (s->effect != nullptr)
        return s->effect->setParam (paramKey, value);
#if STRATA_FX_VST3
    if (s->plugin != nullptr)
        return setPluginParam (*s->plugin, paramKey, value);
#endif
    return false;
}

bool StrataChain::setSlotEnabled (const juce::String& slotId, bool shouldBeEnabled)
{
    if (auto* s = findSlot (slotId))
    {
        s->enabled.store (shouldBeEnabled);
        return true;
    }
    return false;
}

bool StrataChain::setSlotWet (const juce::String& slotId, float wet)
{
    if (auto* s = findSlot (slotId))
    {
        s->wet.store ((double) wet);
        return true;
    }
    return false;
}

void StrataChain::setBypassed (bool b) noexcept     { bypassed.store (b); }
void StrataChain::setInputGainDb (float db) noexcept  { inputGainDb.store (db); }
void StrataChain::setOutputGainDb (float db) noexcept { outputGainDb.store (db); }

int StrataChain::getNumSlots() const noexcept { return (int) slots.size(); }

StrataChain::SlotInfo StrataChain::getSlotInfo (int index) const
{
    SlotInfo info;
    if (index < 0 || index >= (int) slots.size())
        return info;
    auto& s = *slots[(size_t) index];
    info.id = s.id;
    info.kind = s.kind;
    info.name = s.name;
    info.error = s.error;
    if (info.error.isEmpty() && s.effect != nullptr && ! s.effect->isActive())
        info.error = s.effect->getError();
    info.enabled = s.enabled.load();
    info.active = s.hasProcessor();
    info.wet = (float) s.wet.load();
    info.latencySamples = s.latency;
    return info;
}

juce::StringArray StrataChain::getErrors() const
{
    juce::StringArray errors;
    for (int i = 0; i < (int) slots.size(); ++i)
    {
        const auto e = getSlotInfo (i).error;
        if (e.isNotEmpty())
            errors.add (e);
    }
    return errors;
}

juce::String StrataChain::fingerprint (const juce::var& chain)
{
    auto* root = new juce::DynamicObject();
    root->setProperty ("b", (bool) chain.getProperty ("bypassed", false));
    root->setProperty ("i", (double) chain.getProperty ("input_gain_db", 0.0));
    root->setProperty ("o", (double) chain.getProperty ("output_gain_db", 0.0));
    juce::Array<juce::var> slotsOut;
    if (auto* arr = chain.getProperty ("slots", juce::var()).getArray())
    {
        for (auto& s : *arr)
        {
            auto* o = new juce::DynamicObject();
            o->setProperty ("e", (bool) s.getProperty ("enabled", true));
            o->setProperty ("id", s.getProperty ("id", "").toString());
            o->setProperty ("k", slotKind (s));
            o->setProperty ("n", slotName (s));
            o->setProperty ("p", effectiveParams (s));
            o->setProperty ("path", s.getProperty ("plugin_path", "").toString());
            o->setProperty ("state", s.getProperty ("plugin_state", "").toString());
            o->setProperty ("w", (double) s.getProperty ("wet", 1.0));
            slotsOut.add (juce::var (o));
        }
    }
    root->setProperty ("s", slotsOut);
    return juce::JSON::toString (juce::var (root), true);
}

juce::String StrataChain::structuralFingerprint (const juce::var& chain)
{
    juce::Array<juce::var> slotsOut;
    if (auto* arr = chain.getProperty ("slots", juce::var()).getArray())
    {
        for (auto& s : *arr)
        {
            auto* o = new juce::DynamicObject();
            o->setProperty ("id", s.getProperty ("id", "").toString());
            o->setProperty ("k", slotKind (s));
            o->setProperty ("n", slotName (s));
            o->setProperty ("path", s.getProperty ("plugin_path", "").toString());
            o->setProperty ("state", s.getProperty ("plugin_state", "").toString());

            auto* nonRealtime = new juce::DynamicObject();
            if (slotKind (s) != "vst3")
                if (const auto* specs = findEffectParams (slotName (s)))
                {
                    const auto eff = effectiveParams (s);
                    for (auto& p : *specs)
                        if (! p.realtime)
                            nonRealtime->setProperty (p.key, eff.getProperty (p.key, juce::var()));
                }
            o->setProperty ("nrt", juce::var (nonRealtime));
            slotsOut.add (juce::var (o));
        }
    }
    auto* root = new juce::DynamicObject();
    root->setProperty ("s", slotsOut);
    return juce::JSON::toString (juce::var (root), true);
}

StrataChain::Change StrataChain::compare (const juce::var& oldChain, const juce::var& newChain)
{
    if (structuralFingerprint (oldChain) != structuralFingerprint (newChain))
        return Change::structural;
    if (fingerprint (oldChain) != fingerprint (newChain))
        return Change::realtime;
    return Change::none;
}

bool StrataChain::applyRealtimeChanges (const juce::var& newChain)
{
    if (structuralFingerprint (newChain) != fingerprintStructural)
        return false;

    bypassed.store ((bool) newChain.getProperty ("bypassed", false));
    inputGainDb.store ((double) newChain.getProperty ("input_gain_db", 0.0));
    outputGainDb.store ((double) newChain.getProperty ("output_gain_db", 0.0));

    if (auto* arr = newChain.getProperty ("slots", juce::var()).getArray())
    {
        for (int i = 0; i < arr->size() && i < (int) slots.size(); ++i)
        {
            const auto& sv = arr->getReference (i);
            auto& s = *slots[(size_t) i];
            s.enabled.store ((bool) sv.getProperty ("enabled", true));
            s.wet.store ((double) sv.getProperty ("wet", 1.0));
            const auto params = sv.getProperty ("params", juce::var());
            if (s.effect != nullptr)
            {
                // sanitise(): keys that disappeared go back to their defaults
                for (auto& p : s.effect->getParamSpecs())
                {
                    if (! p.realtime)
                        continue;
                    const bool has = params.getDynamicObject() != nullptr && params.getDynamicObject()->hasProperty (p.key);
                    const auto fallback = p.isText ? juce::var (p.defaultText) : p.storedToVar (p.defaultValue);
                    s.effect->setParam (p.key, has ? params.getProperty (p.key, juce::var()) : fallback);
                }
            }
            else if (auto* obj = params.getDynamicObject())
            {
                for (auto& prop : obj->getProperties())
                    setSlotParam (s.id, prop.name.toString(), prop.value);
            }
            s.params = params;
        }
    }

    fingerprintFull = fingerprint (newChain);
    return true;
}

} // namespace strata::fx
