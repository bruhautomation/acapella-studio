/*
    StrataSynthPlugin -- the C++ twin of acapella/dsp/synth.py.

    Strata's built-in instrument has to sound the same whether Python renders it
    (classic engine, exports) or the server plays it live from a MIDI keyboard, so
    this computes every sample from the same formula in double precision, from each
    note's own start: three sine partials, an ADSR, velocity and LEVEL gain. Keep the
    PRESETS table and the maths in step with synth.py (engine/synth_parity.py
    checks them against each other).

    Real-time safe: a fixed voice array, no allocation, preset changes via an atomic.
*/
#pragma once
#include <JuceHeader.h>

namespace te = tracktion;

struct StrataSynthPreset
{
    double partials[3];
    double attack, decay, sustain, release;
};

inline const StrataSynthPreset& strataSynthPreset (int index)
{
    // Same order and numbers as synth.PRESETS: soft, organ, pluck, pad.
    static const StrataSynthPreset presets[] = {
        { { 1.0, 0.30, 0.12 }, 0.010, 0.120, 0.70, 0.150 },
        { { 1.0, 0.50, 0.33 }, 0.005, 0.000, 1.00, 0.060 },
        { { 1.0, 0.40, 0.20 }, 0.002, 0.300, 0.00, 0.100 },
        { { 1.0, 0.20, 0.05 }, 0.300, 0.500, 0.80, 0.600 },
    };
    return presets[juce::jlimit (0, 3, index)];
}

inline int strataSynthPresetIndex (const juce::String& name)
{
    const juce::StringArray names { "soft", "organ", "pluck", "pad" };
    return juce::jmax (0, names.indexOf (name));
}

class StrataSynthPlugin final : public te::Plugin
{
public:
    static const char* xmlTypeName;
    static constexpr double level = 0.25;           // synth.LEVEL
    static constexpr int maxVoices = 32;

    explicit StrataSynthPlugin (te::PluginCreationInfo info) : te::Plugin (info) {}
    ~StrataSynthPlugin() override                   { notifyListenersOfDeletion(); }

    juce::String getName() const override           { return "Strata synth"; }
    juce::String getPluginType() override           { return xmlTypeName; }
    juce::String getSelectableDescription() override { return getName(); }
    bool takesMidiInput() override                  { return true; }
    bool takesAudioInput() override                 { return false; }
    bool isSynth() override                         { return true; }
    bool producesAudioWhenNoAudioInput() override   { return true; }
    int getNumOutputChannelsGivenInputs (int) override { return 2; }

    void initialise (const te::PluginInitialisationInfo& info) override { sampleRate = info.sampleRate; }
    void deinitialise() override {}
    void setPreset (const juce::String& name)       { preset.store (strataSynthPresetIndex (name)); }

    void applyToBuffer (const te::PluginRenderContext& fc) override
    {
        auto* dest = fc.destBuffer;
        if (dest == nullptr) return;
        const int n = fc.bufferNumSamples, start = fc.bufferStartSample;
        dest->clear (start, n);
        const auto& p = strataSynthPreset (preset.load());

        if (fc.bufferForMidiMessages != nullptr && fc.bufferForMidiMessages->isAllNotesOff)
            for (auto& v : voices) v.active = false;

        int pos = 0;
        auto render = [&] (int upTo)
        {
            for (auto& v : voices)
                if (v.active)
                    for (int i = pos; i < upTo; ++i)
                        if (! renderSample (v, p, dest, start + i))
                            break;
            pos = upTo;
        };
        if (fc.bufferForMidiMessages != nullptr)
        {
            for (auto& m : *fc.bufferForMidiMessages)
            {
                // Tracktion hands plugins MIDI timestamps in seconds from the block start.
                const int at = juce::jlimit (0, n, juce::roundToInt (m.getTimeStamp() * sampleRate));
                render (at);
                if (m.isNoteOn())       noteOn (m.getNoteNumber(), m.getVelocity(), m.getChannel() - 1);
                else if (m.isNoteOff()) noteOff (m.getNoteNumber(), m.getChannel() - 1);
                else if (m.isPitchWheel()) bend (m.getChannel() - 1, m.getPitchWheelValue());
                else if (m.isChannelPressure()) expression (m.getChannel() - 1, 2, m.getChannelPressureValue() / 127.0);
                else if (m.isAftertouch())
                {
                    for (auto& v : voices)
                        if (v.active && v.pitch == m.getNoteNumber() && v.channel == m.getChannel() - 1)
                        {
                            makeExpressive (v);
                            v.press = m.getAfterTouchValue() / 127.0;
                        }
                }
                else if (m.isController()) controller (m.getChannel() - 1, m.getControllerNumber(), m.getControllerValue());
                else if (m.isAllNotesOff() || m.isAllSoundOff())
                    for (auto& v : voices) if (v.active && v.held < 0) v.held = v.age;
            }
        }
        render (n);
    }

    void restorePluginStateFromValueTree (const juce::ValueTree&) override {}

private:
    struct Voice
    {
        bool active = false;
        int pitch = 0, velocity = 0;
        juce::int64 age = 0;          // samples since note-on
        juce::int64 held = -1;        // samples held when released (-1 = still held)
        double releaseLevel = 0.0;
        // MPE: its channel, and once expression reaches it, a running phase.
        int channel = 0;
        bool expressive = false;
        double phase = 0.0, slide = -1.0, press = -1.0;   // -1: not sent
    };

    // MPE Lower Zone: channel 0 is the master (zone-wide bend), 1..15 the members.
    std::array<double, 16> channelBend {};               // semitones now, per channel
    std::array<double, 16> bendRange { 2.0, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48 };
    std::array<double, 16> channelSlide { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<double, 16> channelPress { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<int, 16> rpnMsb {}, rpnLsb {};

    double bendFor (const Voice& v) const
    {
        return (v.channel != 0 ? channelBend[(size_t) v.channel] : 0.0) + channelBend[0];
    }

    void makeExpressive (Voice& v)
    {
        if (v.expressive) return;
        // Continue the plain formula's phase exactly where it is.
        const double freq = 440.0 * std::pow (2.0, (v.pitch - 69) / 12.0);
        v.phase = 2.0 * juce::MathConstants<double>::pi * freq * ((double) v.age / sampleRate);
        v.expressive = true;
    }

    void bend (int channel, int value)
    {
        channel = juce::jlimit (0, 15, channel);
        channelBend[(size_t) channel] = (value - 8192) / 8192.0 * bendRange[(size_t) channel];
        for (auto& v : voices)
            if (v.active && (channel == 0 || v.channel == channel))
                makeExpressive (v);
    }

    void expression (int channel, int which, double value)      // which: 1 slide, 2 press
    {
        channel = juce::jlimit (0, 15, channel);
        (which == 1 ? channelSlide : channelPress)[(size_t) channel] = value;
        for (auto& v : voices)
            if (v.active && (channel == 0 || v.channel == channel))
            {
                makeExpressive (v);
                (which == 1 ? v.slide : v.press) = value;
            }
    }

    void controller (int channel, int number, int value)
    {
        channel = juce::jlimit (0, 15, channel);
        if (number == 74) { expression (channel, 1, value / 127.0); return; }
        if (number == 101) { rpnMsb[(size_t) channel] = value; return; }
        if (number == 100) { rpnLsb[(size_t) channel] = value; return; }
        if (number == 6 && rpnMsb[(size_t) channel] == 0 && rpnLsb[(size_t) channel] == 0)
        {
            if (channel == 0) bendRange[0] = value;
            else for (size_t c = 1; c < 16; ++c) bendRange[c] = value;    // zone-wide for members
        }
    }

    void noteOn (int pitch, int velocity, int channel = 0)
    {
        Voice* slot = nullptr;
        for (auto& v : voices) if (! v.active) { slot = &v; break; }
        if (slot == nullptr) slot = &voices[0];          // steal the first
        *slot = {};
        slot->active = true;
        slot->pitch = pitch;
        slot->velocity = juce::jlimit (1, 127, velocity);
        slot->channel = juce::jlimit (0, 15, channel);
        // A member channel's bend / slide / press sent just before the note belong to it.
        const auto c = (size_t) slot->channel;
        if ((c != 0 && channelBend[c] != 0.0) || channelBend[0] != 0.0 || channelSlide[c] >= 0.0 || channelPress[c] >= 0.0)
        {
            slot->expressive = true;
            slot->slide = channelSlide[c];
            slot->press = channelPress[c];
        }
    }

    void noteOff (int pitch, int channel = 0)
    {
        for (auto& v : voices)
            if (v.active && v.held < 0 && v.pitch == pitch && (v.channel == channel || channel == 0))
            {
                v.held = juce::jmax ((juce::int64) 1, v.age);
                const auto& p = strataSynthPreset (preset.load());
                v.releaseLevel = sustainPhase (p, (double) (v.held - 1) / sampleRate);
                break;
            }
    }

    double sustainPhase (const StrataSynthPreset& p, double t) const
    {
        const double a = juce::jmax (p.attack, 1.0 / sampleRate);     // synth.envelope: max(a, 1/sr)
        if (t < a) return t / a;
        if (p.decay > 0.0) return p.sustain + (1.0 - p.sustain) * std::exp (-(t - a) / (p.decay / 4.0));
        return p.sustain;
    }

    /** Adds one sample of voice v; false once it has finished (and frees it). */
    bool renderSample (Voice& v, const StrataSynthPreset& p, juce::AudioBuffer<float>* dest, int index)
    {
        const double t = (double) v.age / sampleRate;
        double env;
        if (v.held >= 0 && v.age >= v.held)
        {
            const double tr = (double) (v.age - v.held) / sampleRate;
            env = v.releaseLevel * juce::jmax (0.0, 1.0 - tr / juce::jmax (p.release, 1.0 / sampleRate));
            if (tr >= p.release) { v.active = false; return false; }
        }
        else
            env = sustainPhase (p, t);

        if (v.expressive)
            return renderExpressive (v, p, dest, index, env);
        const double freq = 440.0 * std::pow (2.0, (v.pitch - 69) / 12.0);
        double wave = 0.0, sumG = 0.0;
        for (int h = 1; h <= 3; ++h)
        {
            const double g = p.partials[h - 1];
            sumG += g;
            if (g != 0.0 && freq * h < 0.45 * sampleRate)
                wave += g * std::sin (2.0 * juce::MathConstants<double>::pi * freq * h * t);
        }
        const float s = (float) (wave * env * level * (v.velocity / 127.0) / sumG);
        for (int c = 0; c < juce::jmin (2, dest->getNumChannels()); ++c)
            dest->addSample (c, index, s);
        ++v.age;
        return true;
    }

    /** The same voice with its own expression (acapella/dsp/synth.py _expressive_voice):
        Glide bends the pitch, Slide opens the upper partials, Press sets the level. */
    bool renderExpressive (Voice& v, const StrataSynthPreset& p, juce::AudioBuffer<float>* dest, int index, double env)
    {
        const double freq = 440.0 * std::pow (2.0, (v.pitch - 69 + bendFor (v)) / 12.0);
        const double weight = v.slide >= 0.0 ? std::pow (juce::jlimit (0.0, 2.0, 2.0 * v.slide), 1.5) : 1.0;
        double wave = 0.0, sumG = 0.0;
        for (int h = 1; h <= 3; ++h)
        {
            const double g = p.partials[h - 1];
            sumG += g;
            if (g != 0.0 && freq * h < 0.45 * sampleRate)
                wave += g * (h == 1 ? 1.0 : weight) * std::sin (v.phase * h);
        }
        const double pressGain = v.press >= 0.0 ? 0.3 + 0.7 * v.press : 1.0;
        const float s = (float) (wave * env * level * pressGain * (v.velocity / 127.0) / sumG);
        for (int c = 0; c < juce::jmin (2, dest->getNumChannels()); ++c)
            dest->addSample (c, index, s);
        v.phase += 2.0 * juce::MathConstants<double>::pi * freq / sampleRate;
        ++v.age;
        return true;
    }

    double sampleRate = 48000.0;
    std::atomic<int> preset { 0 };
    std::array<Voice, maxVoices> voices {};
};
