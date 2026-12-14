/*
    StrataGuidePlugin -- the written parts' guide tones, played live by the server.

    The C++ twin of acapella/dsp/render.py Renderer._guide_note / _guide_tones. Each
    note's sound depends on its whole length (its gentle decay runs over the note,
    and it releases just before the end), which a MIDI synth only learns at note-off;
    so this plugin holds the guide notes themselves -- [pitch, start s, end s, left
    gain, right gain] -- and computes every sample from the song position with the
    same formula. A new list (a note edit) is heard at once: no render, no stem.

    Real-time safe: the list is swapped under a SpinLock the audio thread only tries.
*/
#pragma once
#include <JuceHeader.h>

namespace te = tracktion;

class StrataGuidePlugin final : public te::Plugin
{
public:
    static const char* xmlTypeName;

    struct Note
    {
        double frequency;
        juce::int64 begin, stop;          // samples
        float left, right;                // gain (guide level x part level x pan x crossfade)
    };

    explicit StrataGuidePlugin (te::PluginCreationInfo info) : te::Plugin (info) {}
    ~StrataGuidePlugin() override                   { notifyListenersOfDeletion(); }

    juce::String getName() const override           { return "Strata guide"; }
    juce::String getPluginType() override           { return xmlTypeName; }
    juce::String getSelectableDescription() override { return getName(); }
    bool takesMidiInput() override                  { return false; }
    bool takesAudioInput() override                 { return true; }
    bool isSynth() override                         { return false; }
    bool producesAudioWhenNoAudioInput() override   { return true; }
    int getNumOutputChannelsGivenInputs (int) override { return 2; }

    void initialise (const te::PluginInitialisationInfo& info) override
    {
        sampleRate = info.sampleRate;
        rebuild();
    }
    void deinitialise() override {}
    void restorePluginStateFromValueTree (const juce::ValueTree&) override {}

    /** Message thread: [[pitch, start s, end s, left, right], ...]. */
    void setNotes (const juce::var& list)
    {
        source = list;
        rebuild();
    }

    void applyToBuffer (const te::PluginRenderContext& fc) override
    {
        auto* dest = fc.destBuffer;
        if (dest == nullptr || ! fc.isPlaying) return;      // a guide sounds while the song plays
        const juce::SpinLock::ScopedTryLockType held (lock);
        if (! held.isLocked()) return;
        const int n = fc.bufferNumSamples, start = fc.bufferStartSample;
        const auto first = (juce::int64) std::llround (fc.editTime.getStart().inSeconds() * sampleRate);
        const auto last = first + n;
        const int channels = juce::jmin (2, dest->getNumChannels());
        // Notes are sorted by start; one that started long ago may still sound.
        for (auto& note : notes)
        {
            if (note.begin >= last) break;
            if (note.stop <= first) continue;
            const auto total = juce::jmax ((juce::int64) 1, note.stop - note.begin);
            const auto lo = juce::jmax (first, note.begin), hi = juce::jmin (last, note.stop);
            const double attack = juce::jmax (1.0, (double) (int) (sampleRate * 0.012));
            const double release = juce::jmax (1.0, (double) (int) (sampleRate * 0.05));
            for (auto s = lo; s < hi; ++s)
            {
                const double k = (double) (s - note.begin);        // samples into the note
                const double phase = 2.0 * juce::MathConstants<double>::pi * note.frequency * (k / sampleRate);
                const double tone = std::sin (phase) + 0.28 * std::sin (2.0 * phase) + 0.10 * std::sin (3.0 * phase);
                double env = juce::jlimit (0.0, 1.0, k / attack);
                env *= juce::jlimit (0.0, 1.0, ((double) total - k) / release);
                env *= 1.0 - 0.25 * juce::jlimit (0.0, 1.0, k / (double) total);
                const double v = tone * env * 0.22;
                const int i = start + (int) (s - first);
                dest->addSample (0, i, (float) (v * note.left));
                if (channels > 1) dest->addSample (1, i, (float) (v * note.right));
            }
        }
    }

private:
    void rebuild()
    {
        std::vector<Note> fresh;
        if (auto* list = source.getArray())
            for (auto& v : *list)
                if (auto* a = v.getArray(); a != nullptr && a->size() >= 5)
                {
                    const double pitch = (double) (*a)[0];
                    Note note;
                    note.frequency = 440.0 * std::pow (2.0, (pitch - 69.0) / 12.0);
                    // Renderer: begin = round(beat_to_time(start) * sr), the same for stop.
                    note.begin = (juce::int64) std::llround ((double) (*a)[1] * sampleRate);
                    note.stop = (juce::int64) std::llround ((double) (*a)[2] * sampleRate);
                    note.left = (float) (double) (*a)[3];
                    note.right = (float) (double) (*a)[4];
                    if (note.stop > note.begin) fresh.push_back (note);
                }
        std::sort (fresh.begin(), fresh.end(), [] (const Note& x, const Note& y) { return x.begin < y.begin; });
        const juce::SpinLock::ScopedLockType hold (lock);
        notes.swap (fresh);
    }

    double sampleRate = 48000.0;
    juce::var source;
    juce::SpinLock lock;
    std::vector<Note> notes;
};
