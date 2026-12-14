/*
    StrataSamplerPlugin -- the C++ twin of acapella/dsp/sampler.py (Strata's built-in
    sampler / slicer), so a sampler track plays live from the MIDI keyboard, the Lightpad
    and its own notes exactly as Python renders it for the classic engine and exports.

    The app sends a *keymap*: buffer files (mono float WAVs it wrote at the song's rate)
    and zones -- which keys play which stretch of which buffer, at what root, fired or
    gated, repitched or not, reversed, faded, with a choke group -- plus the ADSR. Every
    sample is computed from the same formula as sampler.voice():

        pos  = age * rate                (rate = 2^((pitch - root)/12) if repitched, else 1)
        x    = start + pos               (reversed: end - 1 - pos), linear interpolation
        gain = zone gain * velocity/127 * envelope * region fades (by pos)

    and a voice ends when pos reaches the region's last sample. A note that is bent
    (MPE / pitch wheel) advances pos by the bent rate one sample at a time instead.

    Real-time safe: the keymap is built on the message thread and swapped in under a
    spin lock the audio thread only ever try-locks; voices are a fixed array.
*/
#pragma once
#include <JuceHeader.h>
#include <memory>

namespace te = tracktion;

class StrataSamplerPlugin final : public te::Plugin
{
public:
    static const char* xmlTypeName;
    static constexpr int maxVoices = 64;
    static constexpr double chokeSeconds = 0.005;      // sampler.CHOKE_SECONDS

    explicit StrataSamplerPlugin (te::PluginCreationInfo info) : te::Plugin (info) {}
    ~StrataSamplerPlugin() override                  { notifyListenersOfDeletion(); }

    juce::String getName() const override            { return "Strata sampler"; }
    juce::String getPluginType() override            { return xmlTypeName; }
    juce::String getSelectableDescription() override { return getName(); }
    bool takesMidiInput() override                   { return true; }
    bool takesAudioInput() override                  { return false; }
    bool isSynth() override                          { return true; }
    bool producesAudioWhenNoAudioInput() override    { return true; }
    int getNumOutputChannelsGivenInputs (int) override { return 2; }

    void initialise (const te::PluginInitialisationInfo& info) override { sampleRate = info.sampleRate; }
    void deinitialise() override {}
    void restorePluginStateFromValueTree (const juce::ValueTree&) override {}

    /** The keymap JSON from dsp/sampler.write_keymap (message thread). */
    void setKeymap (const juce::var& km)
    {
        auto next = std::make_shared<Keymap>();
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        if (auto* files = km["files"].getArray())
            for (auto& f : *files)
            {
                juce::AudioBuffer<float> buf;
                std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (juce::File (f.toString())));
                if (reader != nullptr && reader->lengthInSamples > 0)
                {
                    buf.setSize (1, (int) reader->lengthInSamples);
                    reader->read (&buf, 0, (int) reader->lengthInSamples, 0, true, false);
                }
                next->buffers.push_back (std::move (buf));
            }
        if (auto* zones = km["zones"].getArray())
            for (auto& z : *zones)
            {
                Zone zone;
                zone.lo = (int) z["lo"]; zone.hi = (int) z["hi"]; zone.root = (int) z["root"];
                zone.buffer = (int) z["buffer"];
                zone.start = (juce::int64) (double) z["start"]; zone.end = (juce::int64) (double) z["end"];
                zone.gain = (double) z["gain"];
                zone.fadeIn = (double) z["fade_in"]; zone.fadeOut = (double) z["fade_out"];
                zone.reverse = (bool) z["reverse"]; zone.choke = (int) z["choke"];
                zone.fired = (bool) z["fired"]; zone.repitch = (bool) z["repitch"];
                if (zone.buffer >= 0 && zone.buffer < (int) next->buffers.size())
                {
                    const auto n = (juce::int64) next->buffers[(size_t) zone.buffer].getNumSamples();
                    zone.end = juce::jmin (zone.end, n);
                    if (zone.end - zone.start >= 2)
                        next->zones.push_back (zone);
                }
            }
        next->attack = (double) km.getProperty ("attack", 0.002);
        next->decay = (double) km.getProperty ("decay", 0.0);
        next->sustain = juce::jlimit (0.0, 1.0, (double) km.getProperty ("sustain", 1.0));
        next->release = (double) km.getProperty ("release", 0.06);
        const juce::SpinLock::ScopedLockType sl (lock);
        keymap = std::move (next);
        for (auto& v : voices) v.active = false;
    }

    void applyToBuffer (const te::PluginRenderContext& fc) override
    {
        auto* dest = fc.destBuffer;
        if (dest == nullptr) return;
        const int n = fc.bufferNumSamples, start = fc.bufferStartSample;
        dest->clear (start, n);
        const juce::SpinLock::ScopedTryLockType sl (lock);
        if (! sl.isLocked() || keymap == nullptr) return;
        const Keymap& km = *keymap;

        if (fc.bufferForMidiMessages != nullptr && fc.bufferForMidiMessages->isAllNotesOff)
            for (auto& v : voices) v.active = false;

        int pos = 0;
        auto render = [&] (int upTo)
        {
            for (auto& v : voices)
                if (v.active)
                    for (int i = pos; i < upTo; ++i)
                        if (! renderSample (km, v, dest, start + i))
                            break;
            pos = upTo;
        };
        if (fc.bufferForMidiMessages != nullptr)
            for (auto& m : *fc.bufferForMidiMessages)
            {
                const int at = juce::jlimit (0, n, juce::roundToInt (m.getTimeStamp() * sampleRate));
                render (at);
                if (m.isNoteOn())            noteOn (km, m.getNoteNumber(), m.getVelocity(), m.getChannel() - 1);
                else if (m.isNoteOff())      noteOff (km, m.getNoteNumber(), m.getChannel() - 1);
                else if (m.isPitchWheel())   bend (m.getChannel() - 1, m.getPitchWheelValue());
                else if (m.isController())   controller (m.getChannel() - 1, m.getControllerNumber(), m.getControllerValue());
                else if (m.isAllNotesOff() || m.isAllSoundOff())
                    for (auto& v : voices) if (v.active && v.held < 0) v.held = v.age;
            }
        render (n);
    }

private:
    struct Zone
    {
        int lo = 0, hi = 127, root = 60, buffer = 0;
        juce::int64 start = 0, end = 0;
        double gain = 1.0, fadeIn = 0.0, fadeOut = 0.0;
        bool reverse = false, fired = false, repitch = true;
        int choke = 0;
    };
    struct Keymap
    {
        std::vector<juce::AudioBuffer<float>> buffers;
        std::vector<Zone> zones;
        double attack = 0.002, decay = 0.0, sustain = 1.0, release = 0.06;
    };
    struct Voice
    {
        bool active = false;
        int zone = 0, pitch = 0, velocity = 0, channel = 0;
        juce::int64 age = 0, held = -1, chokedAt = -1;
        double releaseLevel = 0.0, pos = 0.0;
        bool bent = false;
    };

    std::array<double, 16> channelBend {};
    std::array<double, 16> bendRange { 2.0, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48 };
    std::array<int, 16> rpnMsb {}, rpnLsb {};

    int zoneFor (const Keymap& km, int pitch) const
    {
        for (size_t i = 0; i < km.zones.size(); ++i)
            if (km.zones[i].lo <= pitch && pitch <= km.zones[i].hi)
                return (int) i;
        return -1;
    }

    void noteOn (const Keymap& km, int pitch, int velocity, int channel)
    {
        const int z = zoneFor (km, pitch);
        if (z < 0) return;
        const auto& zone = km.zones[(size_t) z];
        if (zone.choke > 0)
            for (auto& v : voices)
                if (v.active && v.chokedAt < 0 && km.zones[(size_t) v.zone].choke == zone.choke)
                    v.chokedAt = v.age;
        Voice* slot = nullptr;
        for (auto& v : voices) if (! v.active) { slot = &v; break; }
        if (slot == nullptr)
        {
            slot = &voices[0];                           // steal the oldest
            for (auto& v : voices) if (v.age > slot->age) slot = &v;
        }
        *slot = {};
        slot->active = true;
        slot->zone = z;
        slot->pitch = pitch;
        slot->velocity = juce::jlimit (1, 127, velocity);
        slot->channel = juce::jlimit (0, 15, channel);
        slot->bent = bendFor (*slot) != 0.0;
    }

    void noteOff (const Keymap& km, int pitch, int channel)
    {
        for (auto& v : voices)
            if (v.active && v.held < 0 && v.pitch == pitch && (v.channel == channel || channel == 0)
                && ! km.zones[(size_t) v.zone].fired)
            {
                v.held = juce::jmax ((juce::int64) 1, v.age);
                v.releaseLevel = gatedLevel (km, (double) (v.held - 1) / sampleRate);
                break;
            }
    }

    double bendFor (const Voice& v) const
    {
        return (v.channel != 0 ? channelBend[(size_t) v.channel] : 0.0) + channelBend[0];
    }

    void bend (int channel, int value)
    {
        channel = juce::jlimit (0, 15, channel);
        channelBend[(size_t) channel] = (value - 8192) / 8192.0 * bendRange[(size_t) channel];
        for (auto& v : voices)
            if (v.active && (channel == 0 || v.channel == channel))
                v.bent = true;
    }

    void controller (int channel, int number, int value)
    {
        channel = juce::jlimit (0, 15, channel);
        if (number == 101) { rpnMsb[(size_t) channel] = value; return; }
        if (number == 100) { rpnLsb[(size_t) channel] = value; return; }
        if (number == 6 && rpnMsb[(size_t) channel] == 0 && rpnLsb[(size_t) channel] == 0)
        {
            if (channel == 0) bendRange[0] = value;
            else for (size_t c = 1; c < 16; ++c) bendRange[c] = value;
        }
    }

    /** sampler._envelope, gated, before release. */
    double gatedLevel (const Keymap& km, double t) const
    {
        const double a = juce::jmax (km.attack, 1.0 / sampleRate);
        if (t < a) return t / a;
        if (km.decay > 0.0) return km.sustain + (1.0 - km.sustain) * juce::jmax (0.0, 1.0 - (t - a) / km.decay);
        return km.sustain;
    }

    bool renderSample (const Keymap& km, Voice& v, juce::AudioBuffer<float>* dest, int index)
    {
        const auto& zone = km.zones[(size_t) v.zone];
        const auto& buf = km.buffers[(size_t) zone.buffer];
        const double length = (double) (zone.end - zone.start);
        const double rate0 = zone.repitch ? std::pow (2.0, (v.pitch - zone.root) / 12.0) : 1.0;
        double p;
        if (v.bent && zone.repitch)
            p = v.pos;
        else
            p = (double) v.age * rate0;
        if (p >= length - 1.0) { v.active = false; return false; }

        const double t = (double) v.age / sampleRate;
        double env;
        if (zone.fired)
        {
            const double a = juce::jmax (km.attack, 1.0 / sampleRate);
            env = t < a ? t / a : 1.0;
        }
        else if (v.held >= 0 && v.age >= v.held)
        {
            const double tr = (double) (v.age - v.held) / sampleRate;
            if (v.age >= v.held + (juce::int64) std::ceil (km.release * sampleRate)) { v.active = false; return false; }
            env = v.releaseLevel * juce::jmax (0.0, 1.0 - tr / juce::jmax (km.release, 1.0 / sampleRate));
        }
        else
            env = gatedLevel (km, t);
        if (v.chokedAt >= 0)
        {
            const double fade = juce::jmax (1.0, chokeSeconds * sampleRate);
            const double k = 1.0 - (double) (v.age - v.chokedAt) / fade;
            if (v.age >= v.chokedAt + (juce::int64) std::ceil (fade)) { v.active = false; return false; }
            env *= juce::jlimit (0.0, 1.0, k);
        }

        const double x = zone.reverse ? (double) (zone.end - 1) - p : (double) zone.start + p;
        const int count = buf.getNumSamples();
        const auto i = (juce::int64) std::floor (x);
        const double f = x - (double) i;
        const int i0 = (int) juce::jlimit ((juce::int64) 0, (juce::int64) (count - 1), i);
        const int i1 = (int) juce::jlimit ((juce::int64) 0, (juce::int64) (count - 1), i + 1);
        const float* d = buf.getReadPointer (0);
        const double wave = (double) d[i0] * (1.0 - f) + (double) d[i1] * f;
        double g = 1.0;
        if (zone.fadeIn > 0.0)  g = juce::jmin (g, p / zone.fadeIn);
        if (zone.fadeOut > 0.0) g = juce::jmin (g, juce::jmax (0.0, (length - 1.0 - p) / zone.fadeOut));
        const float s = (float) (wave * g * env * zone.gain * (v.velocity / 127.0));
        for (int c = 0; c < juce::jmin (2, dest->getNumChannels()); ++c)
            dest->addSample (c, index, s);
        // Where the next sample reads from: the plain formula, or (bent) one bent step on.
        v.pos = (v.bent && zone.repitch) ? p + std::pow (2.0, (v.pitch - zone.root + bendFor (v)) / 12.0)
                                         : (double) (v.age + 1) * rate0;
        ++v.age;
        return true;
    }

    double sampleRate = 48000.0;
    juce::SpinLock lock;
    std::shared_ptr<Keymap> keymap;
    std::array<Voice, maxVoices> voices {};
};
