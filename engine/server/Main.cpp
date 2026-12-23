/*
    Strata audio server -- proof of concept on Tracktion Engine.

    A console process that owns the audio device and a Tracktion Edit, driven by
    newline-delimited JSON over a localhost TCP socket (default 127.0.0.1:47800).

    Threads:
      * message thread  -- JUCE dispatch loop; every Edit/model change happens here
                           (Tracktion's rule), so commands are marshalled onto it.
      * socket thread   -- accepts one client at a time, splits lines, posts them.
      * audio thread    -- Tracktion's graph. The only code of ours that runs on it is
                           OutputTap::processBlock, which writes to preallocated
                           arrays and atomics: no locks, no allocation.

    Every reply carries "t_recv" (socket thread saw the line) and "t_done"
    (the change was made on the message thread), both in ms on the same clock
    as the audio-block timestamps, so a client can tell how long after a change
    the output actually changed.
*/
#include <JuceHeader.h>
#include "Scene.h"
#include <thread>

void watchParentProcess (unsigned long parentPid);
void installCrashDumps (const std::string& folderUtf8);   // CrashDump.cpp

const char* StrataStagePlugin::xmlTypeName = "strataStage";
const char* StrataSynthPlugin::xmlTypeName = "strataSynth";
const char* StrataSamplerPlugin::xmlTypeName = "strataSampler";
const char* StrataGuidePlugin::xmlTypeName = "strataGuide";
const char* StrataStemPlugin::xmlTypeName = "strataStem";

namespace te = tracktion;
using juce::var;

static double nowMs() { return juce::Time::getMillisecondCounterHiRes(); }

//==============================================================================
/** Sits after Tracktion's mix on the audio thread: records each block's start
    time and output peak into a lock-free ring, and counts late callbacks. */
class OutputTap final : public juce::AudioProcessor
{
public:
    struct Block { double tMs; float peak; };
    static constexpr int ringSize = 1 << 16;    // ~175 s at 128 frames / 48 kHz

    OutputTap() : juce::AudioProcessor (BusesProperties()) {}

    const juce::String getName() const override             { return "OutputTap"; }
    void prepareToPlay (double sr, int bs) override
    {
        sampleRate = sr; blockSize = bs;
        lastMs.store (0.0);
        starts.fetch_add (1);          // every (re)start of the audio device lands here
    }
    /** How many times the device has started (a reopen storm shows as this climbing). */
    std::atomic<juce::int64> starts { 0 };
    /** Milliseconds since the last audio callback; -1 before the first. */
    double callbackAgeMs() const
    {
        const double last = lastMs.load();
        return last > 0.0 ? nowMs() - last : -1.0;
    }
    void releaseResources() override {}

    /** A one-shot played over everything, regardless of the transport (score-note
        auditions). Owned by the message thread; the audio thread only reads it. */
    struct Voice
    {
        juce::AudioBuffer<float> data;
        std::atomic<int> pos { 0 };
        double freeAfterMs = 0;
    };
    /** A replaced preview, fading out. */
    struct Fading { Voice* voice = nullptr; int left = 0; int total = 1; };

    /** Message thread: start a new preview; the one it replaces fades out. */
    void startPreview (std::unique_ptr<Voice> v)
    {
        if (v != nullptr)
            v->freeAfterMs = nowMs() + 2000.0 + 1000.0 * v->data.getNumSamples() / juce::jmax (1.0, sampleRate);
        auto* old = voice.exchange (v.release());
        if (old != nullptr)
        {
            old->freeAfterMs = juce::jmax (old->freeAfterMs, nowMs() + 2000.0);
            graveyard.emplace_back (old);
        }
        collectGarbage();
    }

    void collectGarbage()
    {
        const double now = nowMs();
        graveyard.erase (std::remove_if (graveyard.begin(), graveyard.end(),
                                         [now] (auto& v) { return v->freeAfterMs < now; }),
                         graveyard.end());
    }

    void mixVoice (Voice* v, juce::AudioBuffer<float>& b, float startGain, float endGain)
    {
        const int n = b.getNumSamples();
        const int pos = v->pos.load();
        const int len = v->data.getNumSamples();
        const int count = juce::jmin (n, len - pos);
        if (count <= 0) return;
        const int vch = v->data.getNumChannels();
        for (int c = 0; c < juce::jmin (2, b.getNumChannels()); ++c)
            b.addFromWithRamp (c, 0, v->data.getReadPointer (juce::jmin (c, vch - 1), pos), count,
                               startGain, startGain + (endGain - startGain) * (float) count / (float) n);
        v->pos.store (pos + count);
    }

    /** Mix a replaced voice on, fading it out over ``fadeTotal`` samples whatever
        the block size. One block was the whole fade before: 2.7 ms at 128 frames,
        short enough to pop when a note dragged in the Pitch editor re-auditions
        every 80 ms over the last one. */
    void mixFading (Fading& f, juce::AudioBuffer<float>& b)
    {
        const int n = b.getNumSamples();
        const int pos = f.voice->pos.load();
        const int count = juce::jmin (n, f.voice->data.getNumSamples() - pos, f.left);
        if (count > 0)
        {
            const float g0 = (float) f.left / (float) f.total;
            const float g1 = (float) (f.left - count) / (float) f.total;
            const int vch = f.voice->data.getNumChannels();
            for (int c = 0; c < juce::jmin (2, b.getNumChannels()); ++c)
                b.addFromWithRamp (c, 0, f.voice->data.getReadPointer (juce::jmin (c, vch - 1), pos), count, g0, g1);
            f.voice->pos.store (pos + count);
        }
        f.left = count > 0 ? f.left - count : 0;
        if (f.left <= 0) f.voice = nullptr;
    }

    void processBlock (juce::AudioBuffer<float>& b, juce::MidiBuffer&) override
    {
        auto* v = voice.load();
        if (v != playingVoice)
        {
            if (playingVoice != nullptr)
            {
                // The replaced one fades out over ~12 ms in a free slot (or the
                // most faded one's, which is the quietest to lose).
                int slot = 0;
                for (int i = 0; i < (int) fading.size(); ++i)
                {
                    if (fading[(size_t) i].voice == nullptr) { slot = i; break; }
                    if (fading[(size_t) i].left < fading[(size_t) slot].left) slot = i;
                }
                const int total = previewFadeMs.load() > 0
                    ? juce::jmax (1, (int) (previewFadeMs.load() * 0.001 * (sampleRate > 0 ? sampleRate : 48000.0)))
                    : juce::jmax (1, b.getNumSamples());        // 0: one block, as it used to be
                fading[(size_t) slot] = { playingVoice, total, total };
            }
            playingVoice = v;
        }
        for (auto& f : fading)
            if (f.voice != nullptr) mixFading (f, b);
        if (playingVoice != nullptr) mixVoice (playingVoice, b, 1.0f, 1.0f);

        // The output itself, captured on request (diagnostics: clicks, levels).
        if (const int p = capturePos.load(); p >= 0 && p < capture.getNumSamples())
        {
            const int n = juce::jmin (b.getNumSamples(), capture.getNumSamples() - p);
            for (int c = 0; c < 2; ++c)
                capture.copyFrom (c, p, b, juce::jmin (c, b.getNumChannels() - 1), 0, n);
            capturePos.store (p + n);
        }

        const double t = nowMs();
        float peak = 0.0f;
        for (int c = 0; c < b.getNumChannels(); ++c)
            peak = std::max (peak, b.getMagnitude (c, 0, b.getNumSamples()));

        const auto i = writeIndex.load (std::memory_order_relaxed);
        ring[(size_t) (i & (ringSize - 1))] = { t, peak };
        writeIndex.store (i + 1, std::memory_order_release);

        const double prev = lastMs.exchange (t);
        if (prev > 0.0 && sampleRate > 0.0)
        {
            const double budget = 1000.0 * b.getNumSamples() / sampleRate;
            const double gap = t - prev;
            if (gap > 1.5 * budget) late15.fetch_add (1);
            if (gap > 2.0 * budget) late20.fetch_add (1);
            // An output underrun: the callback came later than the device's whole
            // buffer could cover. Shared-mode bunching (several callbacks per
            // device period) stays under this and is not counted.
            if (gap > budget + slackMs.load()) underruns.fetch_add (1);
            double m = maxGap.load();
            while (gap > m && ! maxGap.compare_exchange_weak (m, gap)) {}
        }
        callbacks.fetch_add (1);
        lastNumSamples.store (b.getNumSamples());
        float mp = masterPeak.load();
        while (peak > mp && ! masterPeak.compare_exchange_weak (mp, peak)) {}
    }

    void resetCounters()
    {
        late15 = 0; late20 = 0; maxGap = 0.0; callbacks = 0;
    }

    // Message-thread reader: blocks whose time is >= sinceMs (newest last).
    juce::Array<var> blocksSince (double sinceMs, int limit) const
    {
        juce::Array<var> out;
        const auto end = writeIndex.load (std::memory_order_acquire);
        const auto start = end > ringSize ? end - ringSize : (int64_t) 0;
        int64_t first = end;
        while (first > start && ring[(size_t) ((first - 1) & (ringSize - 1))].tMs >= sinceMs)
            --first;
        for (auto i = first; i < end && out.size() < limit; ++i)
        {
            const auto& blk = ring[(size_t) (i & (ringSize - 1))];
            juce::Array<var> pair { var (blk.tMs), var (juce::Decibels::gainToDecibels (blk.peak, -120.0f)) };
            out.add (var (pair));
        }
        return out;
    }

    double sampleRate = 0.0;
    int blockSize = 0;
    std::array<Block, ringSize> ring {};
    std::atomic<int64_t> writeIndex { 0 }, callbacks { 0 }, late15 { 0 }, late20 { 0 };
    std::atomic<double> lastMs { 0.0 }, maxGap { 0.0 };
    std::atomic<int> lastNumSamples { 0 };
    std::atomic<int64_t> underruns { 0 };
    std::atomic<double> slackMs { 20.0 };
    std::atomic<float> masterPeak { 0.0f };
    std::atomic<Voice*> voice { nullptr };
    Voice* playingVoice = nullptr;          // audio thread only
    std::array<Fading, 4> fading {};        // audio thread only
    /** The device output, captured for ``capture`` seconds (-1: not capturing). */
    juce::AudioBuffer<float> capture;
    std::atomic<int> capturePos { -1 };
    /** How long a replaced preview fades out (0: one block). */
    std::atomic<double> previewFadeMs { 12.0 };

    /** Message thread: start capturing the next ``frames`` of output. */
    void startCapture (int frames)
    {
        capturePos.store (-1);
        juce::Thread::sleep (30);           // let a copy in flight finish before resizing
        capture.setSize (2, juce::jmax (1, frames));
        capture.clear();
        capturePos.store (0);
    }
    std::vector<std::unique_ptr<Voice>> graveyard;

    // Boilerplate.
    double getTailLengthSeconds() const override            { return 0; }
    bool acceptsMidi() const override                       { return false; }
    bool producesMidi() const override                      { return false; }
    juce::AudioProcessorEditor* createEditor() override     { return nullptr; }
    bool hasEditor() const override                         { return false; }
    int getNumPrograms() override                           { return 1; }
    int getCurrentProgram() override                        { return 0; }
    void setCurrentProgram (int) override                   {}
    const juce::String getProgramName (int) override        { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override  {}
    void setStateInformation (const void*, int) override    {}
};

//==============================================================================
/** Hears every physical MIDI input (on the MIDI thread) and queues controller and
    note messages for the status stream: MIDI learn needs the CCs, the app's
    keyboard display the notes. A mutex is fine here -- this is not the audio thread. */
struct MidiWatcher
{
    struct Item { juce::MidiMessage message; juce::String device; };

    /** One per device, so every message says which device sent it (each device has
        its own mapping: MPE or not, bend range, velocity curve). */
    struct Tagger final : te::PhysicalMidiInputDevice::Listener
    {
        Tagger (MidiWatcher& w, juce::String n) : watcher (w), name (std::move (n)) {}
        void handleIncomingMidiMessage (const juce::MidiMessage& m) override { watcher.push (m, name); }
        MidiWatcher& watcher;
        juce::String name;
    };

    void push (const juce::MidiMessage& m, const juce::String& device)
    {
        // Everything a controller plays with: notes (with release velocity), CCs, pitch
        // bend, channel and key pressure, program changes -- an MPE controller's five
        // dimensions arrive as these, on rotating channels. Stamped on arrival.
        if (! (m.isController() || m.isNoteOnOrOff() || m.isPitchWheel() || m.isChannelPressure()
               || m.isAftertouch() || m.isProgramChange())) return;
        juce::MidiMessage stamped (m);
        stamped.setTimeStamp (juce::Time::getMillisecondCounterHiRes() * 0.001);
        const std::scoped_lock sl (lock);
        if (queue.size() < 16384) queue.push_back ({ stamped, device });
    }

    te::PhysicalMidiInputDevice::Listener* taggerFor (const juce::String& device)
    {
        auto& t = taggers[device];
        if (t == nullptr) t = std::make_unique<Tagger> (*this, device);
        return t.get();
    }

    std::vector<Item> drain()
    {
        const std::scoped_lock sl (lock);
        std::vector<Item> out;
        out.swap (queue);
        return out;
    }
    std::mutex lock;
    std::vector<Item> queue;
    std::map<juce::String, std::unique_ptr<Tagger>> taggers;
};

//==============================================================================
/** Headless UI hooks: run Tracktion's tasks (offline renders) inline and keep its
    warnings so they can be put in the reply instead of vanishing. */
struct HeadlessUI final : te::UIBehaviour
{
    void runTaskWithProgressBar (te::ThreadPoolJobWithProgress& task) override
    {
        while (task.runJob() == juce::ThreadPoolJob::jobNeedsRunningAgain) {}
    }
    void showWarningMessage (const juce::String& m) override       { lastWarning = m; std::cout << "WARN " << m << std::endl; }
    void showWarningAlert (const juce::String& t, const juce::String& m) override { showWarningMessage (t + ": " + m); }
    juce::String lastWarning;
};

//==============================================================================
class Server final : private juce::Thread,
                     private juce::Timer
{
public:
    /** appMode: the Strata app's own server. No device is opened until the app asks,
        the process exits when the app's connection drops, and status is pushed. */
    Server (int portToUse, bool appModeToUse)
        : juce::Thread ("socket"), port (portToUse), appMode (appModeToUse),
          engine (std::make_unique<te::PropertyStorage> (appModeToUse ? "StrataEngine" : "StrataEnginePOC"),
                  std::make_unique<HeadlessUI>(), nullptr)
    {
        engine.getPluginManager().createBuiltInType<StrataStagePlugin>();
        engine.getPluginManager().createBuiltInType<StrataSynthPlugin>();
        engine.getPluginManager().createBuiltInType<StrataSamplerPlugin>();
        engine.getPluginManager().createBuiltInType<StrataGuidePlugin>();
        engine.getPluginManager().createBuiltInType<StrataStemPlugin>();
        if (engine.getPluginManager().pluginFormatManager.getNumFormats() == 0)
            engine.getPluginManager().pluginFormatManager.addDefaultFormats();
        auto& dm = engine.getDeviceManager();
        dm.initialise (2, 2);
        if (appMode)
            dm.deviceManager.closeAudioDevice();     // nothing plays until the app opens its device
        auto t = std::make_unique<OutputTap>();
        tap = t.get();
        dm.setGlobalOutputAudioProcessor (std::move (t));
        startThread();
        startTimerHz (30);
        tapPump.startTimerHz (100);
        attachMidiWatcher();
    }

    void attachMidiWatcher()
    {
        auto& dm = engine.getDeviceManager();
        for (auto& d : dm.getMidiInDevices())
            if (auto* p = dynamic_cast<te::PhysicalMidiInputDevice*> (d.get()))
            {
                p->setEnabled (true);
                auto* tagger = midiWatcher.taggerFor (p->getName());
                p->removeListener (tagger);
                p->addListener (tagger);
            }
    }

    ~Server() override
    {
        tapPump.stopTimer();
        signalThreadShouldExit();
        if (listener != nullptr) listener->close();
        {
            const juce::ScopedLock sl (writeLock);
            if (client != nullptr) client->close();
        }
        stopThread (3000);
        stopTimer();
        scene.clear();
        clearEdit();
    }

private:
    //==============================================================================
    // Socket thread
    void run() override
    {
        listener = std::make_unique<juce::StreamingSocket>();
        if (! listener->createListener (port, "127.0.0.1"))
        {
            std::cerr << "cannot listen on port " << port << std::endl;
            juce::MessageManager::callAsync ([] { juce::MessageManager::getInstance()->stopDispatchLoop(); });
            return;
        }
        std::cout << "READY port=" << listener->getBoundPort() << std::endl;

        while (! threadShouldExit())
        {
            std::unique_ptr<juce::StreamingSocket> s (listener->waitForNextConnection());
            if (s == nullptr) continue;
            {
                const juce::ScopedLock sl (writeLock);
                client = s.get();
            }
            std::string pending;
            char buf[65536];
            while (! threadShouldExit())
            {
                const int ready = s->waitUntilReady (true, 200);
                if (ready < 0) break;
                if (ready == 0) continue;
                const int n = s->read (buf, sizeof (buf), false);
                if (n <= 0) break;
                // Only what just arrived can hold the line's end: looking through all of
                // ``pending`` each time made a long preview (tens of MB) take half a minute.
                size_t from = pending.size();
                pending.append (buf, (size_t) n);
                size_t nl;
                while ((nl = pending.find ('\n', from)) != std::string::npos)
                {
                    from = 0;                        // what follows the line is unread
                    auto line = juce::String::fromUTF8 (pending.data(), (int) nl).trim();
                    pending.erase (0, nl + 1);
                    if (line.isEmpty()) continue;
                    const double tRecv = nowMs();
                    juce::MessageManager::callAsync ([this, line, tRecv] { dispatch (line, tRecv); });
                }
            }
            {
                const juce::ScopedLock sl (writeLock);
                client = nullptr;
            }
            if (appMode)
            {
                // The app went away (closed or crashed): give the device back. A
                // clean shutdown gets three seconds; then the process ends anyway,
                // so a stuck driver can never keep the device from the user.
                std::thread ([] { std::this_thread::sleep_for (std::chrono::seconds (3)); std::_Exit (0); }).detach();
                juce::MessageManager::callAsync ([] { juce::MessageManager::getInstance()->stopDispatchLoop(); });
                return;
            }
        }
    }

    void send (const var& v)
    {
        auto text = juce::JSON::toString (v, true) + "\n";
        const juce::ScopedLock sl (writeLock);
        if (client != nullptr)
            client->write (text.toRawUTF8(), (int) text.getNumBytesAsUTF8());
    }

    //==============================================================================
    // Message thread
    void dispatch (const juce::String& line, double tRecv)
    {
        auto reply = new juce::DynamicObject();
        var replyVar (reply);
        var msg;
        auto parse = juce::JSON::parse (line, msg);
        reply->setProperty ("t_recv", tRecv);
        if (parse.failed() || ! msg.isObject())
        {
            reply->setProperty ("ok", false);
            reply->setProperty ("error", "bad json: " + parse.getErrorMessage());
            send (replyVar);
            return;
        }
        reply->setProperty ("id", msg["id"]);
        reply->setProperty ("req", msg["req"]);
        const auto cmd = msg["cmd"].toString();
        reply->setProperty ("cmd", cmd);
        try
        {
            handle (cmd, msg, *reply);
            if (! reply->hasProperty ("ok")) reply->setProperty ("ok", true);
        }
        catch (const std::exception& e)
        {
            reply->setProperty ("ok", false);
            reply->setProperty ("error", juce::String (e.what()));
        }
        reply->setProperty ("t_done", nowMs());
        send (replyVar);
        if (cmd == "quit")
            juce::MessageManager::getInstance()->stopDispatchLoop();
    }

    [[noreturn]] static void fail (const juce::String& m) { throw std::runtime_error (m.toStdString()); }

    te::AudioTrack& trackAt (const var& msg)
    {
        if (edit == nullptr) fail ("no song loaded");
        auto tracks = te::getAudioTracks (*edit);
        const int i = (int) msg["track"];
        if (i < 0 || i >= tracks.size()) fail ("bad track index");
        return *tracks[i];
    }

    void handle (const juce::String& cmd, const var& msg, juce::DynamicObject& r)
    {
        auto& dm = engine.getDeviceManager();
        auto& adm = dm.deviceManager;

        if (cmd == "ping") return;
        if (cmd == "midi_devices")
        {
            scene.handle (cmd, msg, r);       // rescans first...
            attachMidiWatcher();              // ...so the new devices get the listener too
            return;
        }
        if (cmd == "midi_send")
        {
            // Test hook: send MIDI out of a device (a loop cable feeds it back in).
            // {"device": name, "messages": [[status, data1, data2, delay_ms], ...]}
            const auto want = msg["device"].toString();
            std::unique_ptr<juce::MidiOutput> out;
            for (auto& d : juce::MidiOutput::getAvailableDevices())
                if (d.name == want) { out = juce::MidiOutput::openDevice (d.identifier); break; }
            if (out == nullptr) fail ("no MIDI output called " + want);
            int sent = 0;
            if (auto* list = msg["messages"].getArray())
                for (auto& m : *list)
                {
                    auto* a = m.getArray();
                    if (a == nullptr || a->size() < 3) continue;
                    out->sendMessageNow (juce::MidiMessage ((int) (*a)[0], (int) (*a)[1], (int) (*a)[2]));
                    ++sent;
                    if (a->size() > 3 && (int) (*a)[3] > 0)
                        juce::Thread::sleep ((int) (*a)[3]);
                }
            r.setProperty ("sent", sent);
            return;
        }
        if (cmd == "midi_inject")
        {
            // Test hook: messages as if a device called `device` had played them (a
            // simulated MPE controller). {"device": name, "messages": [[b0, b1(, b2)], ...]}
            const auto device = msg.getProperty ("device", "Simulated MPE").toString();
            int sent = 0;
            if (auto* list = msg["messages"].getArray())
                for (auto& m : *list)
                    if (auto* a = m.getArray(); a != nullptr && a->size() >= 2)
                    {
                        const auto mm = a->size() >= 3 ? juce::MidiMessage ((int) (*a)[0], (int) (*a)[1], (int) (*a)[2])
                                                       : juce::MidiMessage ((int) (*a)[0], (int) (*a)[1]);
                        midiWatcher.push (mm, device);
                        ++sent;
                    }
            r.setProperty ("sent", sent);
            return;
        }
        if (cmd == "record_start")
            stopAtSec = msg.hasProperty ("stop_at") ? (double) msg["stop_at"] : -1.0;
        if (scene.handle (cmd, msg, r)) return;
        if (cmd == "quit") { clearEdit(); return; }

        if (cmd == "devices")
        {
            juce::Array<var> types;
            for (auto* type : adm.getAvailableDeviceTypes())
            {
                type->scanForDevices();
                auto o = new juce::DynamicObject();
                o->setProperty ("type", type->getTypeName());
                juce::Array<var> outs, ins;
                for (auto& n : type->getDeviceNames (false)) outs.add (n);
                for (auto& n : type->getDeviceNames (true))  ins.add (n);
                o->setProperty ("outputs", outs);
                o->setProperty ("inputs", ins);
                types.add (var (o));
            }
            r.setProperty ("types", types);
            describeDevice (r);
            return;
        }

        if (cmd == "open")
        {
            if (auto* e = activeEdit()) e->getTransport().stop (false, false);
            if (msg.hasProperty ("type"))
                adm.setCurrentAudioDeviceType (msg["type"].toString(), true);
            auto setup = adm.getAudioDeviceSetup();
            if (msg.hasProperty ("output")) setup.outputDeviceName = msg["output"].toString();
            if (msg.hasProperty ("input"))  setup.inputDeviceName = msg["input"].toString();
            if (msg.hasProperty ("rate"))   setup.sampleRate = (double) msg["rate"];
            if (msg.hasProperty ("block"))  setup.bufferSize = (int) msg["block"];
            setup.useDefaultInputChannels = true;
            setup.useDefaultOutputChannels = true;
            auto err = adm.setAudioDeviceSetup (setup, true);
            dm.dispatchPendingUpdates();
            if (auto* e = activeEdit()) e->getTransport().ensureContextAllocated (true);
            if (err.isNotEmpty()) { r.setProperty ("ok", false); r.setProperty ("error", err); }
            describeDevice (r);
            return;
        }

        if (cmd == "load")   { loadSong (msg, r); return; }

        if (cmd == "play")
        {
            auto* e = activeEdit();
            if (e == nullptr) fail ("no song loaded");
            scene.flush();                   // load -> flush -> play, or the play is dropped
            auto& tc = e->getTransport();
            if (msg.hasProperty ("sec")) tc.setPosition (te::TimePosition::fromSeconds ((double) msg["sec"]));
            stopAtSec = msg.hasProperty ("stop_at") ? (double) msg["stop_at"] : -1.0;
            tc.play (false);
            if (! tc.isPlaying()) fail ("transport refused to start");
            stopReported = false;
            return;
        }
        if (cmd == "scrub")
        {
            // {"sec": t, "on": true|false}. While on, Tracktion plays a short loop
            // (scrubbingBlockLength, ~80 ms) at the playhead -- dragging the ruler
            // sounds what is under it, as in any DAW. Started from a stopped
            // transport it stops again (and goes back to where it was put) when off.
            auto* e = activeEdit();
            if (e == nullptr) fail ("no song loaded");
            auto& tc = e->getTransport();
            const bool on = (bool) msg.getProperty ("on", true);
            if (on)
            {
                if (! scrubbing)
                {
                    scene.flush();
                    scrubStartedPlaying = ! tc.isPlaying();
                    tc.setUserDragging (true);
                    if (scrubStartedPlaying) tc.play (false);
                    scrubbing = true;
                }
                if (msg.hasProperty ("sec"))
                    tc.setPosition (te::TimePosition::fromSeconds (juce::jmax (0.0, (double) msg["sec"])));
            }
            else if (scrubbing)
            {
                const auto at = msg.hasProperty ("sec") ? te::TimePosition::fromSeconds (juce::jmax (0.0, (double) msg["sec"]))
                                                        : tc.getPosition();
                tc.setUserDragging (false);
                if (scrubStartedPlaying) tc.stop (false, false);
                tc.setPosition (at);
                scrubbing = scrubStartedPlaying = false;
            }
            r.setProperty ("position", tc.getPosition().inSeconds());
            return;
        }
        if (cmd == "stop")
        {
            stopAtSec = -1.0;
            if (auto* e = activeEdit()) e->getTransport().stop (false, false);
            stopReported = true;
            return;
        }
        if (cmd == "loop")
        {
            auto* e = activeEdit();
            if (e == nullptr) fail ("no song loaded");
            auto& tc = e->getTransport();
            const double a = (double) msg["start"], b = (double) msg["end"];
            const bool on = (bool) msg["enabled"] && b > a;
            if (on) tc.setLoopRange (te::TimeRange (te::TimePosition::fromSeconds (a), te::TimePosition::fromSeconds (b)));
            tc.looping = on;
            return;
        }
        if (cmd == "preview")
        {
            // {"data": base64 float32, interleaved, "channels": n, "rate": sr}, or
            // {"file": path} of the same bytes (a long one: minutes of audio are
            // tens of MB, slow to send and parse as text).
            juce::MemoryOutputStream raw;
            if (const auto path = msg["file"].toString(); path.isNotEmpty())
            {
                juce::FileInputStream in { juce::File (path) };
                if (! in.openedOk()) fail ("cannot read " + path);
                raw.writeFromInputStream (in, -1);
            }
            else
                juce::Base64::convertFromBase64 (raw, msg["data"].toString());
            const int ch = juce::jlimit (1, 2, (int) msg.getProperty ("channels", 1));
            const int frames = (int) (raw.getDataSize() / sizeof (float)) / ch;
            auto v = std::make_unique<OutputTap::Voice>();
            if (frames > 0)
            {
                v->data.setSize (ch, frames);
                auto* src = static_cast<const float*> (raw.getData());
                for (int i = 0; i < frames; ++i)
                    for (int c = 0; c < ch; ++c)
                        v->data.setSample (c, i, src[i * ch + c]);
                tap->startPreview (std::move (v));
            }
            r.setProperty ("frames", frames);
            return;
        }
        if (cmd == "preview_stop") { tap->startPreview (nullptr); return; }
        if (cmd == "capture")
        {
            // {"seconds"}: record what the device plays from now on (diagnostics).
            const double sr = tap->sampleRate > 0 ? tap->sampleRate : 48000.0;
            if (msg.hasProperty ("preview_fade_ms"))
                tap->previewFadeMs.store ((double) msg["preview_fade_ms"]);
            tap->startCapture ((int) (sr * juce::jlimit (0.1, 120.0, (double) msg.getProperty ("seconds", 5.0))));
            r.setProperty ("rate", sr);
            return;
        }
        if (cmd == "capture_save")
        {
            // {"file"}: write what has been captured so far (32-bit float wav, stereo).
            const int got = juce::jmax (0, tap->capturePos.load());
            juce::File dest (msg["file"].toString());
            dest.deleteFile();
            juce::WavAudioFormat wav;
            std::unique_ptr<juce::OutputStream> stream (dest.createOutputStream());
            if (stream == nullptr) { r.setProperty ("error", "cannot write " + dest.getFullPathName()); return; }
            std::unique_ptr<juce::AudioFormatWriter> w (wav.createWriterFor (stream.release(),
                tap->sampleRate > 0 ? tap->sampleRate : 48000.0, 2, 32, {}, 0));
            if (w != nullptr && got > 0) w->writeFromAudioSampleBuffer (tap->capture, 0, got);
            r.setProperty ("frames", got);
            return;
        }
        if (cmd == "render")       { renderOffline (msg, r); return; }
        if (cmd == "subscribe")    { pushStatus = (bool) msg.getProperty ("on", true); return; }
        if (cmd == "seek")
        {
            auto* e = activeEdit();
            if (e == nullptr) fail ("no song loaded");
            e->getTransport().setPosition (te::TimePosition::fromSeconds ((double) msg["sec"]));
            return;
        }

        if (cmd == "track")
        {
            // "track": index, or "all": true
            juce::Array<te::AudioTrack*> targets;
            if ((bool) msg["all"]) { if (edit == nullptr) fail ("no song loaded"); targets = te::getAudioTracks (*edit); }
            else targets.add (&trackAt (msg));
            for (auto* t : targets)
            {
                if (msg.hasProperty ("gain_db")) t->getVolumePlugin()->setVolumeDb ((float) (double) msg["gain_db"]);
                if (msg.hasProperty ("pan"))     t->getVolumePlugin()->setPan ((float) (double) msg["pan"]);
                if (msg.hasProperty ("mute"))    t->setMute ((bool) msg["mute"]);
                if (msg.hasProperty ("solo"))    t->setSolo ((bool) msg["solo"]);
            }
            return;
        }

        if (cmd == "fx")
        {
            // {"track": i | "all": true, "type": "eq"|"reverb", "enabled": bool, "params": {...}}
            juce::Array<te::AudioTrack*> targets;
            if ((bool) msg["all"]) { if (edit == nullptr) fail ("no song loaded"); targets = te::getAudioTracks (*edit); }
            else targets.add (&trackAt (msg));
            const auto type = msg["type"].toString();
            const juce::String xmlType = type == "eq" ? te::EqualiserPlugin::xmlTypeName
                                       : type == "reverb" ? te::ReverbPlugin::xmlTypeName : "";
            if (xmlType.isEmpty()) fail ("fx type must be eq or reverb");
            for (auto* t : targets)
            {
                te::Plugin::Ptr p;
                for (auto* existing : t->pluginList)
                    if (existing->getPluginType() == xmlType) { p = existing; break; }
                if (p == nullptr)
                {
                    p = edit->getPluginCache().createNewPlugin (xmlType, {});
                    if (p == nullptr) fail ("could not create plugin");
                    t->pluginList.insertPlugin (p, 0, nullptr);   // before the track's volume/pan
                    r.setProperty ("inserted", true);
                }
                if (msg.hasProperty ("enabled")) p->setEnabled ((bool) msg["enabled"]);
                if (auto* params = msg["params"].getDynamicObject())
                    for (auto& nv : params->getProperties())
                        setFxParam (*p, nv.name.toString(), (float) (double) nv.value);
            }
            return;
        }

        if (cmd == "status")
        {
            auto* ae = activeEdit();
            r.setProperty ("playing", ae != nullptr && ae->getTransport().isPlaying());
            r.setProperty ("position", ae != nullptr ? ae->getTransport().getPosition().inSeconds() : 0.0);
            r.setProperty ("cpu", dm.getCpuUsage());
            auto st = dm.getCPUStatistics();
            r.setProperty ("cb_mean_ms", st.meanSeconds * 1000.0);
            r.setProperty ("cb_max_ms", st.maximumSeconds * 1000.0);
            r.setProperty ("callbacks", (juce::int64) tap->callbacks.load());
            r.setProperty ("callback_samples", tap->lastNumSamples.load());
            r.setProperty ("late_1_5x", (juce::int64) tap->late15.load());
            r.setProperty ("late_2x", (juce::int64) tap->late20.load());
            r.setProperty ("max_gap_ms", tap->maxGap.load());
            r.setProperty ("master_peak_db", juce::Decibels::gainToDecibels (tap->masterPeak.exchange (0.0f), -120.0f));
            auto* dev = adm.getCurrentAudioDevice();
            r.setProperty ("xruns", dev != nullptr ? dev->getXRunCount() : -1);
            juce::Array<var> meters;
            for (auto& c : meterClients)
                meters.add (juce::jmax (c->getAndClearAudioLevel (0).dB, c->getAndClearAudioLevel (1).dB));
            r.setProperty ("meters_db", meters);
            r.setProperty ("now", nowMs());
            if (edit != nullptr)
            {
                auto* ctx = edit->getTransport().getCurrentPlaybackContext();
                r.setProperty ("ctx", ctx != nullptr);
                r.setProperty ("ctx_allocated", ctx != nullptr && ctx->isPlaybackGraphAllocated());
                r.setProperty ("ctx_pending", ctx != nullptr && ctx->isPlayPending());
                r.setProperty ("playhead_playing", ctx != nullptr && ctx->getNodePlayHead() != nullptr && ctx->getNodePlayHead()->isPlaying());
                r.setProperty ("edit_loading", edit->isLoading());
                if (auto* wo = dm.getDefaultWaveOutDevice())
                    r.setProperty ("wave_out", wo->getName() + (wo->isEnabled() ? " (enabled)" : " (disabled)"));
            }
            return;
        }

        if (cmd == "reset_stats")
        {
            tap->resetCounters();
            dm.restCPUStatistics();
            return;
        }

        if (cmd == "blocks")
        {
            r.setProperty ("blocks", tap->blocksSince ((double) msg["since"], msg.hasProperty ("limit") ? (int) msg["limit"] : 4000));
            return;
        }

        fail ("unknown command: " + cmd);
    }

    void describeDevice (juce::DynamicObject& r)
    {
        auto& dm = engine.getDeviceManager();
        auto* dev = dm.deviceManager.getCurrentAudioDevice();
        if (dev != nullptr && dev->getCurrentSampleRate() > 0)
            tap->slackMs = juce::jmax (5.0, 1000.0 * (dev->getOutputLatencyInSamples() + dev->getCurrentBufferSizeSamples())
                                                / dev->getCurrentSampleRate());
        auto d = new juce::DynamicObject();
        if (dev != nullptr)
        {
            d->setProperty ("type", dev->getTypeName());
            d->setProperty ("name", dev->getName());
            d->setProperty ("rate", dev->getCurrentSampleRate());
            d->setProperty ("block", dev->getCurrentBufferSizeSamples());
            d->setProperty ("output_latency_samples", dev->getOutputLatencyInSamples());
            d->setProperty ("input_latency_samples", dev->getInputLatencyInSamples());
            d->setProperty ("setup", dm.deviceManager.getAudioDeviceSetup().inputDeviceName + " / "
                                       + dm.deviceManager.getAudioDeviceSetup().outputDeviceName);
        }
        d->setProperty ("engine_output_latency_ms", dm.getOutputLatencySeconds() * 1000.0);
        d->setProperty ("block_ms", dm.getBlockSizeMs());
        r.setProperty ("device", var (d));
    }

    static void setFxParam (te::Plugin& p, const juce::String& name, float v)
    {
        if (auto* eq = dynamic_cast<te::EqualiserPlugin*> (&p))
        {
            if (name == "low_gain")  eq->setLowGain (v);
            else if (name == "mid1_gain") eq->setMidGain1 (v);
            else if (name == "mid2_gain") eq->setMidGain2 (v);
            else if (name == "high_gain") eq->setHighGain (v);
            else if (name == "low_freq")  eq->setLowFreq (v);
            else if (name == "high_freq") eq->setHighFreq (v);
            else fail ("unknown eq param " + name);
        }
        else if (auto* rv = dynamic_cast<te::ReverbPlugin*> (&p))
        {
            if (name == "room")  rv->setRoomSize (v);
            else if (name == "damp") rv->setDamp (v);
            else if (name == "wet")  rv->setWet (v);
            else if (name == "dry")  rv->setDry (v);
            else if (name == "width") rv->setWidth (v);
            else fail ("unknown reverb param " + name);
        }
    }

    void clearEdit()
    {
        if (edit == nullptr) return;
        edit->getTransport().stop (false, true);
        auto tracks = te::getAudioTracks (*edit);
        for (int i = 0; i < (int) meterClients.size() && i < tracks.size(); ++i)
            if (auto* lm = tracks[i]->getLevelMeterPlugin())
                lm->measurer.removeClient (*meterClients[(size_t) i]);
        meterClients.clear();
        edit.reset();
    }

    void loadSong (const var& msg, juce::DynamicObject& r)
    {
        clearEdit();
        const auto t0 = nowMs();
        auto tmp = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("strata_poc.tracktionedit");
        edit = te::createEmptyEdit (engine, tmp);
        edit->playInStopEnabled = true;
        const double bpm = msg.hasProperty ("bpm") ? (double) msg["bpm"] : 120.0;
        edit->tempoSequence.getTempo (0)->setBpm (bpm);

        auto* tracksVar = msg["tracks"].getArray();
        if (tracksVar == nullptr) fail ("load needs tracks");
        edit->ensureNumberOfAudioTracks (tracksVar->size());
        auto tracks = te::getAudioTracks (*edit);
        int clipCount = 0;
        for (int i = 0; i < tracksVar->size(); ++i)
        {
            const auto& tv = (*tracksVar)[i];
            auto* track = tracks[i];
            track->setName (tv["name"].toString());
            if (auto* clips = tv["clips"].getArray())
            {
                for (auto& cv : *clips)
                {
                    juce::File f (cv["file"].toString());
                    te::AudioFile af (engine, f);
                    if (! af.isValid()) fail ("cannot read " + f.getFullPathName());
                    const double offset = (double) cv["offset"];
                    double length = (double) cv["length"];
                    if (length <= 0.0) length = af.getLength() - offset;
                    const auto start = edit->tempoSequence.toTime (te::BeatPosition::fromBeats ((double) cv["beat"]));
                    te::ClipPosition pos { te::TimeRange (start, te::TimeDuration::fromSeconds (length)),
                                           te::TimeDuration::fromSeconds (offset) };
                    if (track->insertWaveClip (f.getFileNameWithoutExtension(), f, pos, false) == nullptr)
                        fail ("insert failed for " + f.getFullPathName());
                    ++clipCount;
                }
            }
            if (tv.hasProperty ("gain_db")) track->getVolumePlugin()->setVolumeDb ((float) (double) tv["gain_db"]);
            if (tv.hasProperty ("pan"))     track->getVolumePlugin()->setPan ((float) (double) tv["pan"]);
            if (tv.hasProperty ("mute"))    track->setMute ((bool) tv["mute"]);

            auto c = std::make_unique<te::LevelMeasurer::Client>();
            if (auto* lm = track->getLevelMeterPlugin()) lm->measurer.addClient (*c);
            meterClients.push_back (std::move (c));
        }
        // Tracktion notices edit changes on a timer and then rebuilds the playback graph,
        // which cancels a play() that arrives in between (seen: play straight after load
        // was silently dropped). Flush and let the deferred rebuild happen before replying.
        edit->dispatchPendingUpdatesSynchronously();
        for (int i = 0; i < 10; ++i)
            juce::MessageManager::getInstance()->runDispatchLoopUntil (30);
        edit->getTransport().ensureContextAllocated (true);
        r.setProperty ("tracks", tracksVar->size());
        r.setProperty ("clips", clipCount);
        r.setProperty ("length_s", edit->getLength().inSeconds());
        r.setProperty ("load_ms", nowMs() - t0);
    }

    //==============================================================================
    te::Edit* activeEdit() const        { return scene.getEdit() != nullptr ? scene.getEdit() : edit.get(); }

    /** 30 Hz: the pushed status stream, stop_at, and freeing retired buffers. */
    void timerCallback() override
    {
        tap->collectGarbage();
        scene.collectGarbage();
        if (++midiCheckTicks >= 60)            // every ~2 s: hot-plugged MIDI keyboards
        {
            midiCheckTicks = 0;
            attachMidiWatcher();
            scene.rebindMidiIfDevicesChanged();
        }
        auto* e = activeEdit();
        const bool playing = e != nullptr && e->getTransport().isPlaying();
        const double pos = e != nullptr ? e->getTransport().getPosition().inSeconds() : 0.0;
        const double nowClock = juce::Time::getMillisecondCounterHiRes() * 0.001;
        // Where the transport started from: the last position seen while stopped.
        if (! playing) lastIdlePos = pos;
        if (playing && ! wasPlaying) playStartPos = lastIdlePos;
        wasPlaying = playing;
        if (playing && stopAtSec >= 0.0 && pos >= stopAtSec)
        {
            e->getTransport().stop (false, false);
            stopAtSec = -1.0;
        }
        if (! pushStatus) return;
        auto& dm = engine.getDeviceManager();
        auto o = new juce::DynamicObject();
        var ev (o);
        o->setProperty ("event", "status");
        o->setProperty ("playing", e != nullptr && e->getTransport().isPlaying());
        o->setProperty ("recording", e != nullptr && e->getTransport().isRecording());
        o->setProperty ("position", pos);
        // The same clock MIDI events are stamped with: song time of a MIDI event is
        // position + (event t - clock) while playing.
        o->setProperty ("clock", juce::Time::getMillisecondCounterHiRes() * 0.001);
        o->setProperty ("meters", scene.meters());
        o->setProperty ("master_db", juce::Decibels::gainToDecibels (tap->masterPeak.exchange (0.0f), -120.0f));
        o->setProperty ("cpu", dm.getCpuUsage());
        auto* dev = dm.deviceManager.getCurrentAudioDevice();
        o->setProperty ("xruns", dev != nullptr ? dev->getXRunCount() : -1);
        o->setProperty ("late", (juce::int64) tap->late20.load());
        o->setProperty ("underruns", (juce::int64) tap->underruns.load());
        o->setProperty ("device_open", dev != nullptr);
        // Device health, so the app never shows a moving playhead over a stopped
        // device: is it running, how stale is its last callback, how often has it
        // (re)started, and the driver's own last error.
        o->setProperty ("device_running", dev != nullptr && dev->isPlaying());
        o->setProperty ("callback_age_ms", tap->callbackAgeMs());
        o->setProperty ("device_starts", (juce::int64) tap->starts.load());
        o->setProperty ("device_error", dev != nullptr ? dev->getLastError() : juce::String());
        o->setProperty ("device_name", dev != nullptr ? dev->getName() : juce::String());
        o->setProperty ("now", nowMs());
        send (ev);

        for (auto& ps : scene.takeClosedStates())
        {
            auto pe = new juce::DynamicObject();
            var pv (pe);
            pe->setProperty ("event", "plugin_state");
            pe->setProperty ("instance", ps.instance);
            pe->setProperty ("track", ps.track);
            pe->setProperty ("state", ps.state);
            pe->setProperty ("closed", ps.closed);
            pe->setProperty ("x", ps.bounds.getX()); pe->setProperty ("y", ps.bounds.getY());
            pe->setProperty ("w", ps.bounds.getWidth()); pe->setProperty ("h", ps.bounds.getHeight());
            send (pv);
        }

        for (auto& item : midiWatcher.drain())
        {
            const auto& mm = item.message;
            auto me = new juce::DynamicObject();
            var mv (me);
            me->setProperty ("event", "midi");
            me->setProperty ("device", item.device);
            me->setProperty ("channel", mm.getChannel());
            me->setProperty ("t", mm.getTimeStamp());
            if (playing)
            {
                // From the message's own arrival time, not when this 30 Hz pump drains it:
                // the song position it arrived at, and seconds since the transport started.
                const double songSec = pos - (nowClock - mm.getTimeStamp());
                me->setProperty ("song_sec", songSec);
                me->setProperty ("rec_sec", juce::jmax (0.0, songSec - playStartPos));
            }
            juce::Array<var> raw;
            for (int i = 0; i < mm.getRawDataSize(); ++i) raw.add ((int) mm.getRawData()[i]);
            me->setProperty ("raw", raw);
            if (mm.isController())
            {
                me->setProperty ("type", "cc");
                me->setProperty ("cc", mm.getControllerNumber());
                me->setProperty ("value", mm.getControllerValue());
            }
            else if (mm.isPitchWheel())
            {
                me->setProperty ("type", "pitchwheel");
                me->setProperty ("value", mm.getPitchWheelValue());
            }
            else if (mm.isChannelPressure())
            {
                me->setProperty ("type", "pressure");
                me->setProperty ("value", mm.getChannelPressureValue());
            }
            else if (mm.isAftertouch())
            {
                me->setProperty ("type", "aftertouch");
                me->setProperty ("note", mm.getNoteNumber());
                me->setProperty ("value", mm.getAfterTouchValue());
            }
            else if (mm.isProgramChange())
            {
                me->setProperty ("type", "program");
                me->setProperty ("value", mm.getProgramChangeNumber());
            }
            else
            {
                me->setProperty ("type", mm.isNoteOn() ? "note_on" : "note_off");
                me->setProperty ("note", mm.getNoteNumber());
                me->setProperty ("velocity", mm.getVelocity());
            }
            send (mv);
        }

        pushTap();
    }

    /** The input tap, as float32 base64, at most ~0.5 s per push. Run at 100 Hz by
        tapPump as well as with the 30 Hz status: Practice mode draws the singer's
        pitch from it, and at 30 Hz the voice reached the screen ~33 ms late on
        average before any drawing (the brief asks for about 30 ms in all). */
    void pushTap()
    {
        if (! pushStatus) return;
        juce::HeapBlock<float> tapped;
        const int got = scene.readTap (tapped, 24000);
        if (got > 0)
        {
            auto t = new juce::DynamicObject();
            var tv (t);
            t->setProperty ("event", "input_tap");
            t->setProperty ("data", juce::Base64::toBase64 (tapped.get(), sizeof (float) * (size_t) got));
            t->setProperty ("frames", got);
            send (tv);
        }
    }

    struct TapPump final : juce::Timer
    {
        explicit TapPump (Server& o) : owner (o) {}
        void timerCallback() override { owner.pushTap(); }
        Server& owner;
    };
    TapPump tapPump { *this };

    void renderOffline (const var& msg, juce::DynamicObject& r)
    {
        auto* e = activeEdit();
        if (e == nullptr) fail ("nothing to render");
        e->getTransport().stop (false, false);
        scene.flush (false);
        scene.alignKeys ((double) msg.getProperty ("rate", 48000.0), (int) msg.getProperty ("block", 512));
        scene.flush (false);
        juce::File dest (msg["file"].toString());
        dest.deleteFile();
        te::Renderer::Parameters params (*e);
        params.destFile = dest;
        juce::WavAudioFormat wav;
        params.audioFormat = &wav;
        params.bitDepth = 32;
        params.sampleRateForAudio = (double) msg.getProperty ("rate", 48000.0);
        params.blockSizeForAudio = (int) msg.getProperty ("block", 512);
        const double a = (double) msg.getProperty ("start", 0.0);
        const double b = msg.hasProperty ("end") ? (double) msg["end"] : e->getLength().inSeconds();
        params.time = te::TimeRange (te::TimePosition::fromSeconds (a), te::TimePosition::fromSeconds (b));
        params.useMasterPlugins = true;
        params.usePlugins = true;
        params.canRenderInMono = false;
        params.checkNodesForAudio = false;
        params.realTimeRender = false;
        params.tracksToDo = te::toBitSet (te::getAllTracks (*e));
        if (scene.getEdit() == e && ! (bool) msg.getProperty ("include_internal", false))
        {
            // Every audio track except the guide, click and input -- plus the
            // edit's non-audio tracks (tempo, markers), which the renderer expects.
            auto keep = scene.exportTracks();
            for (auto* t : te::getAllTracks (*e))
                if (dynamic_cast<te::AudioTrack*> (t) == nullptr)
                    keep.add (t);
            params.tracksToDo = te::toBitSet (keep);
        }
        if (msg.hasProperty ("owner"))
        {
            // One part on its own, after its fader and pan, before any bus or the
            // master: what Renderer.export_stems writes per track.
            // A list renders those together: a bus with the tracks that feed it (a
            // stem per bus and return; the app subtracts the feeders' own sound).
            juce::Array<te::Track*> chosen;
            auto add = [&] (const juce::String& id)
            {
                auto* t = scene.trackFor (id);
                if (t == nullptr) fail ("unknown owner " + id);
                chosen.addIfNotAlreadyThere (t);
            };
            if (auto* list = msg["owner"].getArray())
                for (auto& id : *list) add (id.toString());
            else
                add (msg["owner"].toString());
            params.tracksToDo = te::toBitSet (chosen);
            params.useMasterPlugins = false;
        }
        const double t0 = nowMs();
        // The live graph must not process the same effects while the render does (a
        // reverb shared by both made every render of a song different).
        e->getTransport().freePlaybackContext();
        if (scene.getEdit() == e) scene.resetChains();      // from silence, every time
        bool ok = te::Renderer::renderToFile ("strata export", params).existsAsFile();
        if (ok && renderIsSilent (dest) && editHasAudio (*e))
        {
            // The first render after the song changed came out silent (its new audio
            // files were not ready to read yet): once more, now that they are.
            for (int i = 0; i < 10; ++i)
                juce::MessageManager::getInstance()->runDispatchLoopUntil (20);
            dest.deleteFile();
            if (scene.getEdit() == e) scene.resetChains();
            ok = te::Renderer::renderToFile ("strata export", params).existsAsFile();
            r.setProperty ("rerendered", true);
        }
        e->getTransport().ensureContextAllocated (true);     // the render took the plugins over
        if (! ok)
        {
            auto& ui = static_cast<HeadlessUI&> (engine.getUIBehaviour());
            fail ("render failed: " + (ui.lastWarning.isNotEmpty() ? ui.lastWarning : juce::String ("no output")));
        }
        r.setProperty ("file", dest.getFullPathName());
        r.setProperty ("render_ms", nowMs() - t0);
    }

    static bool renderIsSilent (const juce::File& f)
    {
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::AudioFormatReader> reader (wav.createReaderFor (f.createInputStream().release(), true));
        if (reader == nullptr || reader->lengthInSamples <= 0) return false;
        juce::Range<float> levels[2];
        const int ch = (int) juce::jmin (2u, reader->numChannels);
        reader->readMaxLevels (0, reader->lengthInSamples, levels, ch);
        for (int c = 0; c < ch; ++c)
            if (levels[c].getStart() != 0.0f || levels[c].getEnd() != 0.0f) return false;
        return true;
    }

    static bool editHasAudio (te::Edit& e)
    {
        for (auto* t : te::getAudioTracks (e))
            if (! t->getName().startsWith ("__") && ! t->getClips().isEmpty())
                return true;
        return false;
    }

    const int port;
    const bool appMode;
    bool pushStatus = false, stopReported = true;
    double stopAtSec = -1.0;
    bool scrubbing = false, scrubStartedPlaying = false;
    te::Engine engine;
    Scene scene { engine };
    MidiWatcher midiWatcher;
    double lastIdlePos = 0.0, playStartPos = 0.0;
    bool wasPlaying = false;
    int midiCheckTicks = 0;
    std::unique_ptr<te::Edit> edit;
    OutputTap* tap = nullptr;
    std::vector<std::unique_ptr<te::LevelMeasurer::Client>> meterClients;

    std::unique_ptr<juce::StreamingSocket> listener;
    juce::CriticalSection writeLock;
    juce::StreamingSocket* client = nullptr;
};

//==============================================================================
int main (int argc, char* argv[])
{
    int port = 47800;
    for (int i = 1; i + 1 < argc; ++i)
        if (juce::String (argv[i]) == "--port") port = juce::String (argv[i + 1]).getIntValue();
    bool app = false;
    unsigned long parentPid = 0;
    for (int i = 1; i < argc; ++i)
    {
        if (juce::String (argv[i]) == "--app") app = true;
        if (juce::String (argv[i]) == "--parent" && i + 1 < argc) parentPid = (unsigned long) juce::String (argv[i + 1]).getLargeIntValue();
        if (juce::String (argv[i]) == "--dump-dir" && i + 1 < argc) installCrashDumps (argv[i + 1]);
    }
    watchParentProcess (parentPid);

    juce::ScopedJuceInitialiser_GUI init;
    {
        Server server (port, app);
        juce::MessageManager::getInstance()->runDispatchLoop();
    }
    return 0;
}
