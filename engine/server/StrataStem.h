#pragma once
/*  StrataStemPlugin: a part's rendered stem, played at the transport's position, and
    crossfaded when it is replaced.

    Stems used to be Tracktion wave clips, and a new render (every committed note
    edit in the Pitch editor, twice: the focus patch, then the whole part) swapped
    the clip under the playing transport. Measured at the device output, swapping a
    steady tone for an identical copy put a step of 0.13-0.20 (on a 0.3 tone) into
    5 swaps of 6: a pop on every edit made while the song plays. Here the new file
    is mapped and paged in on the message thread, published with one atomic store,
    and the audio thread fades the old one out and the new one in over 20 ms.

    The file is read straight at the block's edit time (no reader latency to
    cancel, unlike the clip path) and a mono stem is laid on both channels, as a
    mono wave clip on a stereo track is.
*/
#include <tracktion_engine/tracktion_engine.h>

namespace te = tracktion;

class StrataStemPlugin final : public te::Plugin
{
public:
    static const char* xmlTypeName;

    /** One mapped stem file. */
    struct Source
    {
        std::unique_ptr<juce::MemoryMappedAudioFormatReader> reader;
        juce::int64 start = 0;           // edit sample where the file's first sample plays
        juce::int64 length = 0;
        int channels = 1;
        double freeAfterMs = 0;
    };

    explicit StrataStemPlugin (te::PluginCreationInfo info) : te::Plugin (info) {}
    ~StrataStemPlugin() override
    {
        notifyListenersOfDeletion();
        delete current.exchange (nullptr);
    }

    juce::String getName() const override           { return "Strata stem"; }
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
        scratch.setSize (2, juce::jmax (8192, info.blockSizeSamples * 2));
    }
    void deinitialise() override {}
    void restorePluginStateFromValueTree (const juce::ValueTree&) override {}

    /** Message thread: map ``file`` (playing from ``startSeconds``) and make it the one
        heard, crossfading from whatever played before. An empty file fades it out.
        Returns false if the file cannot be mapped (the caller falls back to a clip). */
    bool setStem (const juce::File& file, double startSeconds, double rate)
    {
        std::unique_ptr<Source> s;
        if (file != juce::File())
        {
            juce::WavAudioFormat wav;
            std::unique_ptr<juce::MemoryMappedAudioFormatReader> reader (wav.createMemoryMappedReader (file));
            if (reader == nullptr || ! reader->mapEntireFile()) return false;
            if (std::abs (reader->sampleRate - rate) > 0.5) return false;   // would need resampling: use a clip
            s = std::make_unique<Source>();
            s->length = reader->lengthInSamples;
            s->channels = (int) juce::jmax (1u, reader->numChannels);
            s->start = (juce::int64) std::llround (startSeconds * rate);
            // Page the whole file in now, so the audio thread never waits on the disk.
            for (juce::int64 i = 0; i < s->length; i += 1024)
                reader->touchSample (i);
            s->reader = std::move (reader);
        }
        const double now = juce::Time::getMillisecondCounterHiRes();
        auto* old = current.exchange (s.release());
        if (old != nullptr)
        {
            // The audio thread may still be fading it out: keep it well past that.
            old->freeAfterMs = now + 3000.0;
            graveyard.emplace_back (old);
        }
        graveyard.erase (std::remove_if (graveyard.begin(), graveyard.end(),
                                         [now] (auto& g) { return g->freeAfterMs < now; }),
                         graveyard.end());
        return true;
    }

    bool hasStem() const { return current.load() != nullptr; }

    void applyToBuffer (const te::PluginRenderContext& fc) override
    {
        auto* dest = fc.destBuffer;
        auto* now = current.load();
        if (now != playing)
        {
            // A replacement: the outgoing one fades out as the new one fades in.
            fading = playing;
            playing = now;
            fadeTotal = juce::jmax (1, (int) (fadeSeconds * (sampleRate > 0 ? sampleRate : 48000.0)));
            fadeLeft = fading != nullptr ? fadeTotal : 0;
            inLeft = playing != nullptr && fading != nullptr ? fadeTotal : 0;
            if (fading == nullptr && playing != nullptr && fc.isPlaying)
                inLeft = fadeTotal;          // a first stem arriving mid-play fades in too
        }
        if (dest == nullptr || ! fc.isPlaying)
        {
            // Stopped: a stem that changed meanwhile starts clean, with no fade. Fading it
            // in at the next play swallowed the song's downbeat (the beat-0 click, and any
            // singing right on beat 1) -- the fades are only for a swap under a playing song.
            fading = nullptr;
            fadeLeft = inLeft = 0;
            return;
        }
        const int n = fc.bufferNumSamples;
        const auto first = (juce::int64) std::llround (fc.editTime.getStart().inSeconds() * sampleRate);
        if (n > scratch.getNumSamples()) return;               // never larger than prepared

        if (fading != nullptr)
        {
            const int count = juce::jmin (n, fadeLeft);
            mix (*fading, *dest, fc.bufferStartSample, first, count,
                 (float) fadeLeft / (float) fadeTotal, (float) (fadeLeft - count) / (float) fadeTotal);
            fadeLeft -= count;
            if (fadeLeft <= 0) fading = nullptr;
        }
        if (playing != nullptr)
        {
            if (inLeft > 0)
            {
                const int count = juce::jmin (n, inLeft);
                const float g0 = 1.0f - (float) inLeft / (float) fadeTotal;
                const float g1 = 1.0f - (float) (inLeft - count) / (float) fadeTotal;
                mix (*playing, *dest, fc.bufferStartSample, first, count, g0, g1);
                if (count < n)
                    mix (*playing, *dest, fc.bufferStartSample + count, first + count, n - count, 1.0f, 1.0f);
                inLeft -= count;
            }
            else
            {
                mix (*playing, *dest, fc.bufferStartSample, first, n, 1.0f, 1.0f);
            }
        }
    }

    double sampleRate = 48000.0;
    static constexpr double fadeSeconds = 0.020;

private:
    /** Add ``count`` samples of ``s`` from edit sample ``at`` onto ``dest`` (from
        ``offset``), its gain ramping g0 -> g1. */
    void mix (const Source& s, juce::AudioBuffer<float>& dest, int offset, juce::int64 at, int count,
              float g0, float g1)
    {
        if (count <= 0) return;
        const juce::int64 pos = at - s.start;
        const juce::int64 lo = juce::jmax ((juce::int64) 0, pos);
        const juce::int64 hi = juce::jmin (s.length, pos + count);
        if (hi <= lo) return;
        const int skip = (int) (lo - pos), m = (int) (hi - lo);
        const int ch = juce::jmin (2, s.channels);
        s.reader->read (&scratch, 0, m, lo, true, ch > 1);
        const float slope = (g1 - g0) / (float) count;
        const float a = g0 + slope * (float) skip, b = g0 + slope * (float) (skip + m);
        for (int c = 0; c < juce::jmin (2, dest.getNumChannels()); ++c)
            dest.addFromWithRamp (c, offset + skip, scratch.getReadPointer (juce::jmin (c, ch - 1)), m, a, b);
    }

    std::atomic<Source*> current { nullptr };
    std::vector<std::unique_ptr<Source>> graveyard;   // message thread
    Source* playing = nullptr;                        // audio thread
    Source* fading = nullptr;                         // audio thread
    int fadeLeft = 0, inLeft = 0, fadeTotal = 1;      // audio thread
    juce::AudioBuffer<float> scratch;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StrataStemPlugin)
};
