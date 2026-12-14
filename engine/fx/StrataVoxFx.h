// StrataVoxFx -- C++ twins of acapella/fx/voxfx.py: ensemble, flanger, saturator,
// harmonizer, vocoder, and the Room / Hall / Plate reverb. Included by StrataFx.cpp
// inside its anonymous namespace (it uses StrataEffect and ParamSpec from there).
//
// Same conventions as voxfx.py, so the two give the same samples (engine/fx/voxfx_parity.py):
//  * a delay ring of fixed size M with write index w; a read d >= 1 samples back is
//    ring[(w - d) mod M], linearly interpolated, and the current sample is written after;
//  * double-precision state carried sample to sample, so any block size gives one result;
//  * parameters are read per block (StrataEffect's snapshot).
#pragma once

static constexpr double voxTwoPi = 6.283185307179586476925286766559;

/** A fixed ring per channel, read fractionally, as voxfx._read. */
struct VoxRing
{
    std::vector<std::vector<double>> data;
    int size = 1;
    void prepare (int channels, int samples)
    {
        size = std::max (2, samples);
        data.assign ((size_t) channels, std::vector<double> ((size_t) size, 0.0));
    }
    void clear() { for (auto& d : data) std::fill (d.begin(), d.end(), 0.0); }
    double read (int c, juce::int64 w, double d) const noexcept
    {
        const double rp = (double) w - d;
        const double i = std::floor (rp);
        const double f = rp - i;
        auto a = (juce::int64) i % size;
        if (a < 0) a += size;
        const auto b = (a + 1) % size;
        const auto& r = data[(size_t) c];
        return r[(size_t) a] * (1.0 - f) + r[(size_t) b] * f;
    }
};

static inline juce::int64 voxMod (juce::int64 a, juce::int64 m) noexcept { a %= m; return a < 0 ? a + m : a; }

//==============================================================================
class EnsembleFx final : public StrataEffect
{
public:
    explicit EnsembleFx (const std::vector<ParamSpec>& s) : StrataEffect ("ensemble", s) {}
protected:
    void paramsChanged (bool) override {}
    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        ring.prepare ((int) s.numChannels, (int) (s.sampleRate * 0.06) + 8);
        resetDsp();
    }
    void resetDsp() override { ring.clear(); w = 0; phase = 0.0; }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        const double sr = spec.sampleRate, rate = param (0), depth = param (1), delay = param (2),
                     spread = param (3), mix = param (4);
        const int ch = (int) b.getNumChannels();
        for (size_t i = 0; i < b.getNumSamples(); ++i)
        {
            for (int c = 0; c < ch; ++c)
            {
                double acc = 0.0;
                const double side = c % 2 == 0 ? -1.0 : 1.0;
                for (int v = 0; v < 3; ++v)
                {
                    const double d = (delay + depth * 0.5 * (1.0 + std::sin (voxTwoPi * (phase + v / 3.0)))) * sr / 1000.0;
                    const double y = ring.read (c, w, d);
                    const double wt = ch == 1 ? 1.0 / 3.0 : (1.0 + side * ((v - 1.0) * spread)) * 0.5 * (2.0 / 3.0);
                    acc += wt * y;
                }
                float* x = b.getChannelPointer ((size_t) c);
                const double xv = x[i];
                ring.data[(size_t) c][(size_t) w] = xv;
                x[i] = (float) ((1.0 - mix) * xv + mix * acc);
            }
            w = (w + 1) % ring.size;
            phase += rate / sr;
            phase -= std::floor (phase);
        }
    }
private:
    VoxRing ring;
    juce::int64 w = 0;
    double phase = 0.0;
};

//==============================================================================
class FlangerFx final : public StrataEffect
{
public:
    explicit FlangerFx (const std::vector<ParamSpec>& s) : StrataEffect ("flanger", s) {}
protected:
    void paramsChanged (bool) override {}
    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        ring.prepare ((int) s.numChannels, (int) (s.sampleRate * 0.025) + 8);
        resetDsp();
    }
    void resetDsp() override { ring.clear(); w = 0; phase = 0.0; }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        const double sr = spec.sampleRate, rate = param (0), depth = param (1), delay = param (2),
                     feedback = param (3), mix = param (4);
        const int ch = (int) b.getNumChannels();
        for (size_t i = 0; i < b.getNumSamples(); ++i)
        {
            for (int c = 0; c < ch; ++c)
            {
                const double d = (0.1 + delay * (1.0 + depth * std::sin (voxTwoPi * (phase + 0.25 * c)))) * sr / 1000.0;
                const double y = ring.read (c, w, d);
                float* x = b.getChannelPointer ((size_t) c);
                const double xv = x[i];
                ring.data[(size_t) c][(size_t) w] = xv + feedback * y;
                x[i] = (float) ((1.0 - mix) * xv + mix * y);
            }
            w = (w + 1) % ring.size;
            phase += rate / sr;
            phase -= std::floor (phase);
        }
    }
private:
    VoxRing ring;
    juce::int64 w = 0;
    double phase = 0.0;
};

//==============================================================================
class SaturatorFx final : public StrataEffect
{
public:
    explicit SaturatorFx (const std::vector<ParamSpec>& s) : StrataEffect ("saturator", s) {}
protected:
    void paramsChanged (bool) override {}
    void prepareDsp (const juce::dsp::ProcessSpec& s) override { state.assign ((size_t) s.numChannels * 3, 0.0); }
    void resetDsp() override { std::fill (state.begin(), state.end(), 0.0); }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        const double sr = spec.sampleRate, drive = param (0), tone = param (2), outDb = param (3), mix = param (4);
        const int character = (int) param (1);
        const double g = std::pow (10.0, drive / 20.0);
        const double comp = std::pow (10.0, -drive / 40.0) * std::pow (10.0, outDb / 20.0);
        const double r = 1.0 - voxTwoPi * 10.0 / sr;
        const double a = std::exp (-voxTwoPi * 1000.0 / sr);
        const double loG = std::pow (10.0, -tone * 6.0 / 20.0), hiG = std::pow (10.0, tone * 6.0 / 20.0);
        const double bias = std::tanh (0.25);
        for (size_t c = 0; c < b.getNumChannels(); ++c)
        {
            float* x = b.getChannelPointer (c);
            double* st = state.data() + c * 3;
            for (size_t i = 0; i < b.getNumSamples(); ++i)
            {
                const double xv = x[i], u = g * xv;
                double s;
                if (character == 0)
                    s = std::tanh (u);
                else if (character == 1)
                {
                    const double s0 = std::tanh (u + 0.25) - bias;
                    s = s0 - st[0] + r * st[1];
                    st[0] = s0;
                    st[1] = s;
                }
                else
                {
                    const double cl = u > 1.0 ? 1.0 : (u < -1.0 ? -1.0 : u);
                    s = 0.85 * cl + 0.15 * std::tanh (u);
                }
                st[2] = (1.0 - a) * s + a * st[2];
                const double hi = s - st[2];
                s = st[2] * loG + hi * hiG;
                x[i] = (float) ((1.0 - mix) * xv + mix * s * comp);
            }
        }
    }
private:
    std::vector<double> state;
};

//==============================================================================
class HarmonizerFx final : public StrataEffect
{
public:
    explicit HarmonizerFx (const std::vector<ParamSpec>& s) : StrataEffect ("harmonizer", s) {}
protected:
    void paramsChanged (bool) override {}
    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        ring.prepare ((int) s.numChannels, (int) (s.sampleRate * 0.13) + 8);
        resetDsp();
    }
    void resetDsp() override { ring.clear(); w = 0; phases[0] = phases[1] = 0.0; }
    static double db (double v) { return v <= -48.0 ? 0.0 : std::pow (10.0, v / 20.0); }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        const double sr = spec.sampleRate;
        const double ratios[2] { std::pow (2.0, param (0) / 12.0), std::pow (2.0, param (2) / 12.0) };
        const double gains[2] { db (param (1)), db (param (3)) };
        const double dry = db (param (4));
        const double win = param (5) * sr / 1000.0;
        const int ch = (int) b.getNumChannels();
        for (size_t i = 0; i < b.getNumSamples(); ++i)
        {
            for (int c = 0; c < ch; ++c)
            {
                float* x = b.getChannelPointer ((size_t) c);
                const double xv = x[i];
                double acc = dry * xv;
                for (int v = 0; v < 2; ++v)
                {
                    const double p1 = phases[v];
                    double p2 = p1 + 0.5;
                    p2 -= std::floor (p2);
                    const double y1 = ring.read (c, w, 1.0 + p1 * win);
                    const double y2 = ring.read (c, w, 1.0 + p2 * win);
                    const double g1 = 0.5 - 0.5 * std::cos (voxTwoPi * p1);
                    const double g2 = 0.5 - 0.5 * std::cos (voxTwoPi * p2);
                    acc += gains[v] * (g1 * y1 + g2 * y2);
                }
                ring.data[(size_t) c][(size_t) w] = xv;
                x[i] = (float) acc;
            }
            w = (w + 1) % ring.size;
            for (int v = 0; v < 2; ++v)
            {
                phases[v] += (1.0 - ratios[v]) / win;
                phases[v] -= std::floor (phases[v]);
            }
        }
    }
private:
    VoxRing ring;
    juce::int64 w = 0;
    double phases[2] {};
};

//==============================================================================
class VocoderFx final : public StrataEffect
{
public:
    static constexpr int maxBands = 32;
    explicit VocoderFx (const std::vector<ParamSpec>& s) : StrataEffect ("vocoder", s) {}
    bool acceptsSidechain() const noexcept override { return true; }
protected:
    void paramsChanged (bool) override {}
    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        channels = (int) s.numChannels;
        zmod.assign ((size_t) channels * 2 * maxBands * 2, 0.0);
        env.assign ((size_t) channels * maxBands, 0.0);
        resetDsp();
    }
    void resetDsp() override
    {
        std::fill (zmod.begin(), zmod.end(), 0.0);
        std::fill (std::begin (zcar), std::end (zcar), 0.0);
        std::fill (env.begin(), env.end(), 0.0);
        saw = 0.0;
        seed = 22222;
    }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override { run (b, nullptr, 0); }
    void processDspSidechain (juce::dsp::AudioBlock<float>& b, const float* const* key, int keyChannels) noexcept override
    {
        run (b, key, keyChannels);
    }
private:
    static double biquad (double* z, double b0, double b2, double a1, double a2, double x) noexcept
    {
        const double y = b0 * x + z[0];
        z[0] = -a1 * y + z[1];
        z[1] = b2 * x - a2 * y;
        return y;
    }

    void coefficients (double sr, int bands, double low, double high) noexcept
    {
        high = std::max (high, low * 1.5);
        const double octaves = std::log2 (high / low);
        const double step = std::pow (2.0, 1.0 / (bands / octaves));
        const double q = std::sqrt (step) / (step - 1.0);
        for (int bnd = 0; bnd < bands; ++bnd)
        {
            double f = low * std::pow (high / low, (bnd + 0.5) / bands);
            f = std::min (f, 0.45 * sr);
            const double w0 = voxTwoPi * f / sr;
            const double alpha = std::sin (w0) / (2.0 * q);
            const double a0 = 1.0 + alpha;
            coef[bnd][0] = alpha / a0;
            coef[bnd][1] = -alpha / a0;
            coef[bnd][2] = -2.0 * std::cos (w0) / a0;
            coef[bnd][3] = (1.0 - alpha) / a0;
        }
    }

    void run (juce::dsp::AudioBlock<float>& b, const float* const* key, int keyChannels) noexcept
    {
        const double sr = spec.sampleRate;
        const int nb = juce::jlimit (1, maxBands, (int) std::lround (param (0)));
        coefficients (sr, nb, param (1), param (2));
        const double aAtt = std::exp (-1.0 / std::max (1e-6, sr * param (3) / 1000.0));
        const double aRel = std::exp (-1.0 / std::max (1e-6, sr * param (4) / 1000.0));
        const double noise = param (5), carrierHz = param (6);
        const double gain = std::pow (10.0, param (7) / 20.0) * 8.0;
        const int ch = (int) b.getNumChannels();
        for (size_t i = 0; i < b.getNumSamples(); ++i)
        {
            double k = 0.0;
            if (key != nullptr && keyChannels > 0)
            {
                for (int j = 0; j < keyChannels; ++j) k += key[j][i];
                k /= keyChannels;
            }
            else
            {
                saw += carrierHz / sr;
                saw -= std::floor (saw);
                k = (2.0 * saw - 1.0) * 0.5;
            }
            seed = (seed * 1664525ull + 1013904223ull) % 4294967296ull;
            k += noise * 0.5 * ((double) seed / 4294967296.0 * 2.0 - 1.0);
            double outs[64] {};
            for (int bnd = 0; bnd < nb; ++bnd)
            {
                const double* cf = coef[bnd];
                const double cv = biquad (&zcar[(2 * bnd + 1) * 2], cf[0], cf[1], cf[2], cf[3],
                                          biquad (&zcar[(2 * bnd) * 2], cf[0], cf[1], cf[2], cf[3], k));
                for (int c = 0; c < ch && c < 64; ++c)
                {
                    const float* x = b.getChannelPointer ((size_t) c);
                    double* zm = zmod.data() + (size_t) c * 2 * maxBands * 2;
                    const double mv = biquad (&zm[(2 * bnd + 1) * 2], cf[0], cf[1], cf[2], cf[3],
                                              biquad (&zm[(2 * bnd) * 2], cf[0], cf[1], cf[2], cf[3], x[i]));
                    const double e = std::abs (mv);
                    double& en = env[(size_t) c * maxBands + (size_t) bnd];
                    const double a = e > en ? aAtt : aRel;
                    en = a * en + (1.0 - a) * e;
                    outs[c] += cv * en * gain;
                }
            }
            for (int c = 0; c < ch && c < 64; ++c)
                b.getChannelPointer ((size_t) c)[i] = (float) outs[c];
        }
    }

    int channels = 1;
    std::vector<double> zmod, env;
    double zcar[2 * maxBands * 2] {};
    double coef[maxBands][4] {};
    double saw = 0.0;
    unsigned long long seed = 22222;
};

//==============================================================================
class SpaceReverbFx final : public StrataEffect
{
public:
    explicit SpaceReverbFx (const std::vector<ParamSpec>& s) : StrataEffect ("space_reverb", s) {}
protected:
    void paramsChanged (bool) override {}
    void prepareDsp (const juce::dsp::ProcessSpec& s) override
    {
        lm = (int) (s.sampleRate * 0.0631 * 1.5) + 16;
        dm = (int) (s.sampleRate * 0.0115) + 8;
        pm = (int) (s.sampleRate * 0.2) + 8;
        lines.assign ((size_t) 8 * (size_t) lm, 0.0);
        diff.assign ((size_t) 4 * (size_t) dm, 0.0);
        pre.assign ((size_t) pm, 0.0);
        resetDsp();
    }
    void resetDsp() override
    {
        std::fill (lines.begin(), lines.end(), 0.0);
        std::fill (diff.begin(), diff.end(), 0.0);
        std::fill (pre.begin(), pre.end(), 0.0);
        std::fill (std::begin (lp), std::end (lp), 0.0);
        lw = dw = pw = 0;
    }
    void processDsp (juce::dsp::AudioBlock<float>& b) noexcept override
    {
        static const double lineMs[3][8] = {
            { 7.1, 8.3, 9.7, 11.3, 12.7, 14.1, 15.9, 17.3 },
            { 29.7, 33.1, 37.9, 41.3, 47.1, 51.7, 57.3, 63.1 },
            { 13.7, 16.1, 19.3, 21.7, 24.1, 27.9, 30.7, 33.3 } };
        static const double diffMs[3][4] = { { 1.3, 2.1, 3.4, 4.7 }, { 3.1, 4.7, 7.3, 11.3 }, { 0.9, 1.7, 2.9, 4.3 } };
        static const double diffG[3] = { 0.65, 0.70, 0.78 };
        const double sr = spec.sampleRate;
        const int preset = juce::jlimit (0, 2, (int) param (0));
        const double scale = 0.5 + param (1);
        const double decay = std::max (0.05, param (2));
        const auto preN = (juce::int64) std::llround (param (3) * sr / 1000.0);
        const double damp = param (4) * 0.85, width = param (5), mix = param (6);
        juce::int64 lens[8], dlens[4];
        double gains[8];
        for (int k = 0; k < 8; ++k)
        {
            lens[k] = std::max ((juce::int64) 2, (juce::int64) std::llround (lineMs[preset][k] * scale * sr / 1000.0));
            gains[k] = std::pow (10.0, -3.0 * (double) lens[k] / (decay * sr));
        }
        for (int j = 0; j < 4; ++j)
            dlens[j] = std::max ((juce::int64) 1, (juce::int64) std::llround (diffMs[preset][j] * sr / 1000.0));
        const double dg = diffG[preset];
        const int ch = (int) b.getNumChannels();
        for (size_t i = 0; i < b.getNumSamples(); ++i)
        {
            double u = 0.0;
            for (int c = 0; c < ch; ++c) u += b.getChannelPointer ((size_t) c)[i];
            u /= ch;
            double v = preN >= 1 ? pre[(size_t) voxMod (pw - preN, pm)] : u;
            pre[(size_t) pw] = u;
            pw = (pw + 1) % pm;
            u = v;
            for (int j = 0; j < 4; ++j)
            {
                double* d = diff.data() + (size_t) j * (size_t) dm;
                const double dv = d[voxMod (dw - dlens[j], dm)];
                const double y = -dg * u + dv;
                d[dw] = u + dg * y;
                u = y;
            }
            dw = (dw + 1) % dm;
            double o[8], s[8], total = 0.0;
            for (int k = 0; k < 8; ++k)
            {
                o[k] = lines[(size_t) k * (size_t) lm + (size_t) voxMod (lw - lens[k], lm)];
                lp[k] = (1.0 - damp) * o[k] + damp * lp[k];
                s[k] = lp[k] * gains[k];
                total += s[k];
            }
            for (int k = 0; k < 8; ++k)
            {
                const double inj = (k == 0 || k == 1 || k == 4 || k == 6) ? 1.0 : -1.0;
                lines[(size_t) k * (size_t) lm + (size_t) lw] = s[k] - 0.25 * total + 0.35 * inj * u;
            }
            lw = (lw + 1) % lm;
            double left = 0.3 * (o[0] + o[2] - o[4] + o[6]);
            double right = 0.3 * (o[1] + o[3] - o[5] + o[7]);
            const double mid = 0.5 * (left + right), side = 0.5 * (left - right) * width;
            left = mid + side;
            right = mid - side;
            for (int c = 0; c < ch; ++c)
            {
                float* x = b.getChannelPointer ((size_t) c);
                const double wet = ch == 1 ? 0.5 * (left + right) : (c % 2 == 0 ? left : right);
                x[i] = (float) ((1.0 - mix) * x[i] + mix * wet);
            }
        }
    }
private:
    std::vector<double> lines, diff, pre;
    double lp[8] {};
    int lm = 1, dm = 1, pm = 1;
    juce::int64 lw = 0, dw = 0, pw = 0;
};
