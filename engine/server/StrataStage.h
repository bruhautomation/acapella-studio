/*
    StrataStagePlugin -- one per Strata track, bus and the master.

    Reproduces what acapella/dsp/render.py does to a part after its clips are
    summed (the "dry stem" Python hands us as a WAV):

        track :  mono FX chain on channel 0 -> fader gain -> constant-power pan
                 (render._pan_gains) -> stereo
        bus   :  stereo FX chain -> bus gain -> balance (render._balance_gains)
        master:  stereo FX chain -> master gain

    The FX chain is a ChainProcessor (StrataChainAdapter.h wraps the C++ port of
    acapella/fx). Swapping chains is lock-free: the message thread prepares the
    new chain, publishes the pointer, and keeps the old one alive for a while in
    a graveyard so the audio thread never frees anything.

    Gain and pan are atomics, ramped across one block when they change so a
    fader move never zips; when nothing moves the output is sample-identical to
    the Python mixdown.
*/
#pragma once
#include <JuceHeader.h>

namespace te = tracktion;

//==============================================================================
struct ChainProcessor
{
    virtual ~ChainProcessor() = default;
    /** Message thread, before the chain is published. */
    virtual void prepare (double sampleRate, int maxBlockSize, int numChannels) = 0;
    /** Audio thread. Processes the first numChannels channels of buffer in place. */
    virtual void process (juce::AudioBuffer<float>& buffer, int numChannels, int numSamples) noexcept = 0;
    /** Audio thread. As process(), with a sidechain key (mono, numSamples long) for
        the slots that listen to one. The default ignores the key. */
    virtual void processKeyed (juce::AudioBuffer<float>& buffer, int numChannels, int numSamples,
                               const juce::AudioBuffer<float>* key) noexcept
    {
        juce::ignoreUnused (key);
        process (buffer, numChannels, numSamples);
    }
    /** Message thread: apply a param-only change; return false if it needs a rebuild. */
    virtual bool update (const juce::var& chain) { juce::ignoreUnused (chain); return false; }
    virtual juce::String errors() const { return {}; }
    /** Audio thread: an automated parameter of the effect in ``slotId`` (real-time safe
        for built-in effects: an atomic store). */
    virtual void setSlotParam (const juce::String& slotId, const juce::String& key, double value) noexcept
    {
        juce::ignoreUnused (slotId, key, value);
    }
    /** Clears every effect's state (reverb tails, delay lines): a render starts from silence. */
    virtual void reset() {}
    /** The hosted plug-in in slot `slotId`, if this chain has one (MIDI-learned knobs). */
    virtual juce::AudioPluginInstance* pluginFor (const juce::String& slotId) const { juce::ignoreUnused (slotId); return nullptr; }
    /** Valid after prepare(); constant until the chain is rebuilt. */
    virtual int latencySamples() const { return 0; }
};

/** Built by StrataChainAdapter.cpp (or a passthrough when the FX library is absent). */
std::unique_ptr<ChainProcessor> makeChainProcessor (const juce::var& chain, juce::String& error);

//==============================================================================
/** A track's automation lanes, as render.automation_segments reads them: points
    (seconds, value), linear between points, the end values held outside them.
    Volume is a dB offset on the fader; pan replaces the knob. */
struct Automation
{
    std::vector<double> volX, volV, panX, panV;

    static double valueAt (const std::vector<double>& x, const std::vector<double>& v, double t) noexcept
    {
        if (x.empty()) return 0.0;
        if (t <= x.front()) return v.front();
        if (t >= x.back()) return v.back();
        auto it = std::upper_bound (x.begin(), x.end(), t);
        const auto i = (size_t) (it - x.begin()) - 1;
        const double span = x[i + 1] - x[i];
        return span <= 0.0 ? v[i + 1] : v[i] + (v[i + 1] - v[i]) * (t - x[i]) / span;
    }
    bool hasVolume() const noexcept { return ! volX.empty(); }
    bool hasPan() const noexcept    { return ! panX.empty(); }
};

/** Automated effect and plug-in parameters on a track's chain stage: evaluated once a
    block, at its start (render.Renderer.fx_automation steps in ~21 ms blocks too). */
struct ParamLane
{
    juce::String slot, key;      // slot "@instrument": the track's own instrument
    int index = -1;              // >= 0: a plug-in parameter (0..1) by index
    std::vector<double> x, v;
};
struct ParamAutomation
{
    std::vector<ParamLane> lanes;
};

//==============================================================================
class StrataStagePlugin final : public te::Plugin
{
public:
    enum class Mode { track = 0, bus = 1, master = 2 };
    static const char* xmlTypeName;

    explicit StrataStagePlugin (te::PluginCreationInfo info) : te::Plugin (info) {}

    ~StrataStagePlugin() override
    {
        notifyListenersOfDeletion();
        delete active.exchange (nullptr);
        delete automation.exchange (nullptr);
        delete paramAuto.exchange (nullptr);
        delete keyDelay.exchange (nullptr);
    }

    juce::String getName() const override                   { return "Strata stage"; }
    juce::String getPluginType() override                   { return xmlTypeName; }
    juce::String getSelectableDescription() override        { return getName(); }
    bool takesAudioInput() override                         { return true; }
    bool producesAudioWhenNoAudioInput() override           { return false; }
    int getNumOutputChannelsGivenInputs (int) override      { return 2; }
    /** Tracktion's plugin-delay compensation lines every path up with this (a
        brickwall's lookahead, a pitch shifter), as pedalboard does offline. */
    double getLatencySeconds() override
    {
        return sampleRate > 0 ? getLatencySamples() / sampleRate : 0.0;
    }
    /** The chain's latency plus any delay lining this stage up with its key. */
    int getLatencySamples() const                            { return latency.load() + keyDelaySamples(); }

    /** Message thread. Tracktion does not delay-compensate a sidechain input (its
        summing node passes the key through as it comes; measured: a key part with a
        5 ms lookahead arrived exactly that late). Scene::alignKeys works out, from
        the routing, how far the key and this stage's own input are apart and sets:
        `signal` -- delay this stage's input (reported as latency, so the graph
        lines every other path up), or `key` -- delay the key. One of them is 0. */
    void setKeyAlign (int signal, int key)
    {
        signal = juce::jlimit (0, 1 << 18, signal);
        key = juce::jlimit (0, 1 << 18, key);
        if (signal == keyDelaySamples() && key == keyLagSamples()) return;
        std::unique_ptr<KeyDelay> d;
        if (signal > 0 || key > 0)
        {
            d = std::make_unique<KeyDelay>();
            d->length = signal;
            d->keyLength = key;
            d->ring.setSize (2, juce::jmax (1, signal));
            d->ring.clear();
            d->keyRing.setSize (1, juce::jmax (1, key));
            d->keyRing.clear();
        }
        auto* old = keyDelay.exchange (d.release());
        if (old != nullptr)
            delayGraveyard.push_back ({ juce::Time::getMillisecondCounter(), std::unique_ptr<KeyDelay> (old) });
    }
    int keyDelaySamples() const
    {
        auto* d = keyDelay.load();
        return d != nullptr ? d->length : 0;
    }
    int keyLagSamples() const
    {
        auto* d = keyDelay.load();
        return d != nullptr ? d->keyLength : 0;
    }
    /** The chain's own latency, without any alignment delay. */
    int chainLatencySamples() const                          { return latency.load(); }
    double preparedRate() const                              { return sampleRate; }
    /** Message thread: start writing what arrives here (channel 0, before gain) to
        `writer` from the next block the transport plays. The writer's own FIFO and
        background thread keep the audio thread free of file I/O. */
    void startCapture (juce::AudioFormatWriter::ThreadedWriter* writer)
    {
        captureStart.store (-1.0);
        captured.store (0);
        capture.store (writer);
    }
    /** Message thread: stop; the caller deletes the writer after a block or two. */
    void stopCapture()                                       { capture.store (nullptr); }
    /** Timeline seconds of the first captured sample (-1 until the first block). */
    double captureStartSeconds() const                       { return captureStart.load(); }
    juce::int64 capturedSamples() const                      { return captured.load(); }

    /** Message thread: peak of what arrived (before gain) since the last call. */
    float takeRawPeak()                                      { return rawPeak.exchange (0.0f); }
    void getChannelNames (juce::StringArray* ins, juce::StringArray* outs) override
    {
        for (auto* a : { ins, outs })
            if (a != nullptr) { a->add ("Left"); a->add ("Right"); }
    }

    void initialise (const te::PluginInitialisationInfo& info) override
    {
        prepareFor (info.sampleRate, info.blockSizeSamples);
    }

    void prepareFor (double rate, int block)
    {
        sampleRate = rate;
        blockSize = block;
        if (auto* c = active.load())
        {
            c->prepare (sampleRate, blockSize, channelsForMode());
            latency.store (c->latencySamples());
        }
    }


    void deinitialise() override {}

    void setMode (Mode m)                                   { mode = m; }
    Mode getMode() const                                    { return mode; }
    int channelsForMode() const                             { return mode == Mode::track ? 1 : 2; }

    /** Message thread. Linear gain (fader x any crossfade factor) and pan -1..1. */
    void setGainPan (float linearGain, float panValue)
    {
        gain.store (linearGain);
        pan.store (juce::jlimit (-1.0f, 1.0f, panValue));
    }

    /** Message thread: install a newly built chain (already prepared here). */
    void setChain (std::unique_ptr<ChainProcessor> c)
    {
        if (c != nullptr && sampleRate > 0)
            c->prepare (sampleRate, juce::jmax (blockSize, 32), channelsForMode());
        latency.store (c != nullptr ? c->latencySamples() : 0);
        auto* old = active.exchange (c.release());
        if (old != nullptr)
            graveyard.push_back ({ juce::Time::getMillisecondCounter(), std::unique_ptr<ChainProcessor> (old) });
        collectGarbage();
    }

    ChainProcessor* currentChain() const                    { return active.load(); }

    /** Message thread. The input tap: channel 0 of what reaches this stage (the raw
        input, on an input track) copied into a lock-free FIFO for the app. */
    void enableTap (bool on)
    {
        if (on && tapFifo == nullptr)
        {
            tapBuffer.allocate ((size_t) tapSize, true);
            tapFifo = std::make_unique<juce::AbstractFifo> (tapSize);
        }
        if (on && tapFifo != nullptr) tapFifo->reset();
        tapOn.store (on && tapFifo != nullptr);
    }

    /** Message thread: drain up to maxSamples of tapped input. */
    int readTap (float* dest, int maxSamples)
    {
        if (tapFifo == nullptr) return 0;
        const auto scope = tapFifo->read (juce::jmin (maxSamples, tapFifo->getNumReady()));
        if (scope.blockSize1 > 0) std::memcpy (dest, tapBuffer.get() + scope.startIndex1, sizeof (float) * (size_t) scope.blockSize1);
        if (scope.blockSize2 > 0) std::memcpy (dest + scope.blockSize1, tapBuffer.get() + scope.startIndex2, sizeof (float) * (size_t) scope.blockSize2);
        return scope.blockSize1 + scope.blockSize2;
    }

    /** Message thread. nullptr clears it. */
    /** Message thread: this stage's automated effect / plug-in parameters (or none). */
    void setParamAutomation (std::unique_ptr<ParamAutomation> a)
    {
        auto* old = paramAuto.exchange (a.release());
        if (old != nullptr)
            paramGraveyard.push_back ({ juce::Time::getMillisecondCounter(), std::unique_ptr<ParamAutomation> (old) });
        const auto now = juce::Time::getMillisecondCounter();
        paramGraveyard.erase (std::remove_if (paramGraveyard.begin(), paramGraveyard.end(),
                                              [now] (auto& g) { return now - g.first > 2000; }),
                              paramGraveyard.end());
    }

    /** Message thread: the instrument on this track (its "@instrument" lanes), or nullptr
        -- set to nullptr before that instrument goes. */
    void setInstrument (juce::AudioPluginInstance* api) noexcept { instrument.store (api); }

    void setAutomation (std::unique_ptr<Automation> a)
    {
        auto* old = automation.exchange (a.release());
        if (old != nullptr)
            autoGraveyard.push_back ({ juce::Time::getMillisecondCounter(), std::unique_ptr<Automation> (old) });
    }

    /** Message thread: free chains nobody can still be using. */
    void collectGarbage()
    {
        const auto now = juce::Time::getMillisecondCounter();
        graveyard.erase (std::remove_if (graveyard.begin(), graveyard.end(),
                                         [now] (auto& g) { return now - g.first > 2000; }),
                         graveyard.end());
        autoGraveyard.erase (std::remove_if (autoGraveyard.begin(), autoGraveyard.end(),
                                             [now] (auto& g) { return now - g.first > 2000; }),
                             autoGraveyard.end());
        delayGraveyard.erase (std::remove_if (delayGraveyard.begin(), delayGraveyard.end(),
                                              [now] (auto& g) { return now - g.first > 2000; }),
                              delayGraveyard.end());
    }

    void applyToBuffer (const te::PluginRenderContext& fc) override
    {
        auto* dest = fc.destBuffer;
        if (dest == nullptr || fc.bufferNumSamples <= 0)
            return;
        const int n = fc.bufferNumSamples;
        const int start = fc.bufferStartSample;
        const int numCh = dest->getNumChannels();
        if (numCh == 0)
            return;

        juce::AudioBuffer<float> view (dest->getArrayOfWritePointers(), numCh, start, n);

        {
            // The raw level arriving here, before any gain: for an input track this
            // is the input meter, whether or not the input is being monitored.
            const float pk = view.getMagnitude (0, 0, n);
            float prev = rawPeak.load (std::memory_order_relaxed);
            while (pk > prev && ! rawPeak.compare_exchange_weak (prev, pk)) {}
        }

        if (auto* w = capture.load (std::memory_order_acquire); w != nullptr && fc.isPlaying)
        {
            if (captureStart.load() < 0.0)
                captureStart.store (fc.editTime.getStart().inSeconds());
            const float* ch0[] = { view.getReadPointer (0) };
            w->write (ch0, n);                        // lock-free FIFO, written on the writer's thread
            captured.fetch_add (n);
        }

        if (tapOn.load (std::memory_order_relaxed))
        {
            // Lock-free, no allocation; samples that do not fit are dropped.
            const auto scope = tapFifo->write (juce::jmin (n, tapFifo->getFreeSpace()));
            auto* src = view.getReadPointer (0);
            if (scope.blockSize1 > 0) std::memcpy (tapBuffer.get() + scope.startIndex1, src, sizeof (float) * (size_t) scope.blockSize1);
            if (scope.blockSize2 > 0) std::memcpy (tapBuffer.get() + scope.startIndex2, src + scope.blockSize1, sizeof (float) * (size_t) scope.blockSize2);
        }
        const int want = channelsForMode();

        // An instrument part is mono like every part (acapella/dsp/render.py averages a
        // stereo instrument): a live VST3 arriving in stereo is summed the same way.
        if (monoSum.load() && mode == Mode::track && numCh >= 2)
        {
            view.addFrom (0, 0, view, 1, 0, n);
            view.applyGain (0, 0, n, 0.5f);
        }

        if (auto* d = keyDelay.load(); d != nullptr && keyed.load() && d->keyLength > 0 && numCh >= 3)
        {
            // The key is ahead of this stage's input: hold it back (setKeyAlign).
            auto* x = view.getWritePointer (2);
            auto* r = d->keyRing.getWritePointer (0);
            int pos = d->keyPos;
            for (int i = 0; i < n; ++i)
            {
                const float y = r[pos];
                r[pos] = x[i];
                x[i] = y;
                if (++pos == d->keyLength) pos = 0;
            }
            d->keyPos = pos;
        }
        if (auto* d = keyDelay.load(); d != nullptr && keyed.load() && d->length > 0)
        {
            // The key is behind: delay the signal instead (setKeyAlign).
            const int chans = juce::jmin (want, numCh, d->ring.getNumChannels());
            int pos = d->pos;
            for (int ch = 0; ch < chans; ++ch)
            {
                auto* x = view.getWritePointer (ch);
                auto* r = d->ring.getWritePointer (ch);
                pos = d->pos;
                for (int i = 0; i < n; ++i)
                {
                    const float y = r[pos];
                    r[pos] = x[i];
                    x[i] = y;
                    if (++pos == d->length) pos = 0;
                }
            }
            d->pos = pos;
        }

        if (auto* pa = paramAuto.load(); pa != nullptr && ! pa->lanes.empty())
        {
            // Automated parameters, at this block's start (the effect picks them up now).
            const double t = fc.editTime.getStart().inSeconds();
            auto* c = active.load();
            for (auto& lane : pa->lanes)
            {
                if (lane.x.empty()) continue;
                const double value = Automation::valueAt (lane.x, lane.v, t);
                if (lane.slot == "@instrument")
                {
                    if (auto* api = instrument.load())
                    {
                        auto& params = api->getParameters();
                        if (juce::isPositiveAndBelow (lane.index, params.size()))
                            params[lane.index]->setValue ((float) juce::jlimit (0.0, 1.0, value));
                    }
                }
                else if (c != nullptr)
                {
                    if (lane.index >= 0)
                    {
                        if (auto* api = c->pluginFor (lane.slot))
                        {
                            auto& params = api->getParameters();
                            if (juce::isPositiveAndBelow (lane.index, params.size()))
                                params[lane.index]->setValue ((float) juce::jlimit (0.0, 1.0, value));
                        }
                    }
                    else
                        c->setSlotParam (lane.slot, lane.key, value);
                }
            }
        }

        if (auto* c = active.load())
        {
            if (keyed.load() && numCh >= 3)
            {
                // Channel 2: the key part (Scene::setSidechain wires it in).
                juce::AudioBuffer<float> key (dest->getArrayOfWritePointers() + 2, 1, start, n);
                c->processKeyed (view, juce::jmin (want, numCh), n, &key);
            }
            else
                c->process (view, juce::jmin (want, numCh), n);
        }

        // The first half of a split track (Scene: a project part): effects only.
        // Hands on the mono part on both sides at unity -- what a pre-fader send
        // takes -- and the fader stage after it reads channel 0 as usual.
        if (chainOnly.load() && mode == Mode::track)
        {
            if (numCh >= 2) view.copyFrom (1, 0, view, 0, 0, n);
            for (int ch = 2; ch < numCh; ++ch)
                view.clear (ch, 0, n);
            return;
        }

        const float g = gain.load(), p = pan.load();

        // Automated track: per-sample gain and pan, exactly as render._mix_down.
        if (auto* a = automation.load(); a != nullptr && mode == Mode::track && numCh >= 2
                                         && (a->hasVolume() || a->hasPan()))
        {
            const double t0 = fc.editTime.getStart().inSeconds();
            const double dt = 1.0 / juce::jmax (1.0, sampleRate);
            auto* L = view.getWritePointer (0);
            auto* R = view.getWritePointer (1);
            for (int i = 0; i < n; ++i)
            {
                const double t = t0 + i * dt;
                float x = L[i] * g;
                if (a->hasVolume())
                    x *= std::pow (10.0f, (float) Automation::valueAt (a->volX, a->volV, t) / 20.0f);
                const double pp = a->hasPan() ? juce::jlimit (-1.0, 1.0, Automation::valueAt (a->panX, a->panV, t)) : (double) p;
                const double angle = (pp + 1.0) * 0.25 * juce::MathConstants<double>::pi;
                L[i] = x * (float) std::cos (angle);
                R[i] = x * (float) std::sin (angle);
            }
            for (int ch = 2; ch < numCh; ++ch)
                view.clear (ch, 0, n);
            lastL = lastR = -1.0f;
            return;
        }

        float gl, gr;
        if (mode == Mode::track)
        {
            const double angle = (p + 1.0) * 0.25 * juce::MathConstants<double>::pi;
            gl = (float) (std::cos (angle) * g);
            gr = (float) (std::sin (angle) * g);
        }
        else if (mode == Mode::bus)
        {
            gl = juce::jmin (1.0f, 1.0f - p) * g;
            gr = juce::jmin (1.0f, 1.0f + p) * g;
        }
        else
        {
            gl = gr = g;
        }
        if (lastL < 0.0f) { lastL = gl; lastR = gr; }

        if (numCh < 2)
        {
            view.applyGainRamp (0, 0, n, lastL, gl);
            lastL = gl; lastR = gr;
            return;
        }

        if (mode == Mode::track)
        {
            // Mono in channel 0 -> both sides.
            view.copyFrom (1, 0, view, 0, 0, n);
        }

        if (lastL == gl) view.applyGain (0, 0, n, gl); else view.applyGainRamp (0, 0, n, lastL, gl);
        if (lastR == gr) view.applyGain (1, 0, n, gr); else view.applyGainRamp (1, 0, n, lastR, gr);
        for (int ch = 2; ch < numCh; ++ch)
            view.clear (ch, 0, n);
        lastL = gl; lastR = gr;
    }

    void restorePluginStateFromValueTree (const juce::ValueTree&) override {}

private:
    Mode mode = Mode::track;
    double sampleRate = 0.0;
    int blockSize = 0;
    std::atomic<ChainProcessor*> active { nullptr };
    std::atomic<float> gain { 1.0f }, pan { 0.0f };
    std::atomic<int> latency { 0 };
    std::atomic<float> rawPeak { 0.0f };
    std::atomic<bool> monoSum { false };
    std::atomic<bool> chainOnly { false };
    std::atomic<bool> keyed { false };
    struct KeyDelay
    {
        juce::AudioBuffer<float> ring, keyRing;
        int length = 0, pos = 0, keyLength = 0, keyPos = 0;
    };
    std::atomic<KeyDelay*> keyDelay { nullptr };
    std::vector<std::pair<juce::uint32, std::unique_ptr<KeyDelay>>> delayGraveyard;
public:
    void setMonoSum (bool on)                                { monoSum.store (on); }
    /** Message thread: read a sidechain key from input channel 2. */
    void setKeyed (bool on)                                  { keyed.store (on); }
    /** Effects only, no fader: the first of a track's two stages. */
    void setChainOnly (bool on)                              { chainOnly.store (on); }
private:
    std::atomic<juce::AudioFormatWriter::ThreadedWriter*> capture { nullptr };
    std::atomic<double> captureStart { -1.0 };
    std::atomic<juce::int64> captured { 0 };
    static constexpr int tapSize = 1 << 17;      // ~2.7 s at 48 kHz
    juce::HeapBlock<float> tapBuffer;
    std::unique_ptr<juce::AbstractFifo> tapFifo;
    std::atomic<bool> tapOn { false };
    float lastL = -1.0f, lastR = -1.0f;      // -1: first block takes the value without a ramp
    std::vector<std::pair<juce::uint32, std::unique_ptr<ChainProcessor>>> graveyard;
    std::atomic<Automation*> automation { nullptr };
    std::atomic<ParamAutomation*> paramAuto { nullptr };
    std::atomic<juce::AudioPluginInstance*> instrument { nullptr };
    std::vector<std::pair<juce::uint32, std::unique_ptr<ParamAutomation>>> paramGraveyard;
    std::vector<std::pair<juce::uint32, std::unique_ptr<Automation>>> autoGraveyard;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StrataStagePlugin)
};
