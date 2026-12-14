/*
    The live mirror of a Strata project inside a Tracktion Edit.

    Python owns the project; it sends granular commands (engine/README.md,
    "Scene protocol") and this keeps an Edit in step:

        Strata track  -> te::AudioTrack holding the track's dry stem WAV at 0 s,
                         a StrataStagePlugin (mono chain, fader, constant-power pan)
        Strata bus    -> te::AudioTrack with no clips; tracks routed into it with
                         TrackOutput::setOutputToTrack; stage in bus mode
        master        -> StrataStagePlugin in the Edit's master plugin list

    Mute/solo arrive already resolved (Python's Project.audible), so Tracktion's
    own solo logic is never used. Every method runs on the message thread.
*/
#pragma once
#include <thread>
#include "StrataStage.h"
#include "StrataSynth.h"
#include "StrataSampler.h"
#include "StrataGuide.h"
#include "StrataStem.h"
#include <set>
#include <functional>

using juce::var;

/** A hosted plug-in's own editor, in a native top-level window of the server
    process. Closing it hands the plug-in's state back (Scene::closedStates). */
class PluginWindow final : public juce::DocumentWindow
{
public:
    /** A normal top-level window: native title bar (drag, minimise, close), resizable
        when the plug-in's editor is, owned by Strata's main window (`owner`, an HWND;
        0 = none) so it stays above Strata without blocking it and minimises with it. */
    PluginWindow (const juce::String& title, juce::AudioProcessorEditor* editor, juce::int64 owner,
                  juce::Rectangle<int> wanted, std::function<void()> onClose)
        : juce::DocumentWindow (title, juce::Colour (0xff1b1f27),
                                juce::DocumentWindow::minimiseButton | juce::DocumentWindow::closeButton),
          closed (std::move (onClose))
    {
        setUsingNativeTitleBar (true);
        setContentOwned (editor, true);
        const bool resizable = editor->isResizable();
        setResizable (resizable, false);
        if (resizable)
            if (auto* c = editor->getConstrainer())
                setResizeLimits (juce::jmax (64, c->getMinimumWidth()), juce::jmax (64, c->getMinimumHeight()),
                                 juce::jmax (64, c->getMaximumWidth()), juce::jmax (64, c->getMaximumHeight()));
        centreWithSize (getWidth(), getHeight());
        if (! wanted.isEmpty() || wanted.getPosition() != juce::Point<int>())
        {
            auto r = getBounds().withPosition (wanted.getPosition());
            if (resizable && wanted.getWidth() > 64 && wanted.getHeight() > 64)
                r = r.withSize (wanted.getWidth(), wanted.getHeight());
            // Only where a screen still is (a monitor may have been unplugged).
            if (juce::Desktop::getInstance().getDisplays().getDisplayForRect (r) != nullptr
                 && juce::Desktop::getInstance().getDisplays().getTotalBounds (true).intersects (r))
                setBounds (r);
        }
        setVisible (true);
        raise (owner);
    }

    /** Own it by Strata's window and bring it to the front -- on a helper thread.

        Both talk to Strata's window, which belongs to another process's GUI thread,
        and that thread is usually blocked waiting for this very command's reply.
        Done here on the message thread, that was a deadlock which only the app's
        30 s timeout broke: every plug-in window opened from the app took 30 s and
        reported "the real-time engine did not answer". Off the message thread,
        whatever waits on Strata waits on its own, and the server keeps answering. */
    void raise (juce::int64 owner = 0)
    {
       #if JUCE_WINDOWS
        auto* me = getWindowHandle();
        if (me == nullptr) return;
        std::thread ([me, owner]
        {
            static juce::DynamicLibrary user32 ("user32.dll");
            using SetLongPtr = juce::pointer_sized_int (__stdcall*) (void*, int, juce::pointer_sized_int);
            using SetPos = int (__stdcall*) (void*, void*, int, int, int, int, unsigned);
            using SetFg = int (__stdcall*) (void*);
            // No cross-process owner any more (GWLP_HWNDPARENT = Strata's window): it tied
            // this process's window messages to Strata's GUI thread, and any synchronous
            // call Strata made meanwhile (a 1 s state poll) deadlocked against it for the
            // call's whole timeout. Strata keeps these windows above itself instead, with
            // asynchronous SetWindowPos when it is activated (the reply carries "hwnd").
            juce::ignoreUnused (owner);
            juce::ignoreUnused (SetLongPtr {});
            if (auto fn = (SetPos) user32.getFunction ("SetWindowPos"))
                fn (me, nullptr /* HWND_TOP */, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040 /* NOSIZE|NOMOVE|SHOWWINDOW */);
            if (auto fn = (SetFg) user32.getFunction ("SetForegroundWindow"))
                fn (me);
        }).detach();
       #else
        juce::ignoreUnused (owner);
        setAlwaysOnTop (true);
        toFront (true);
       #endif
    }

    void closeButtonPressed() override
    {
        if (closed) closed();
    }

private:
    std::function<void()> closed;
};

/** Remembers the last parameter moved on a plug-in (in its window, or by its host):
    "move a knob" for MIDI learn. Any thread; read on the message thread. */
struct TouchListener final : juce::AudioProcessorListener
{
    void audioProcessorParameterChanged (juce::AudioProcessor*, int index, float) override
    {
        last.store (index);
        ++seq;
    }
    void audioProcessorChanged (juce::AudioProcessor*, const ChangeDetails&) override {}
    void audioProcessorParameterChangeGestureBegin (juce::AudioProcessor*, int index) override
    {
        last.store (index);
        ++seq;
    }
    std::atomic<int> last { -1 };
    std::atomic<int> seq { 0 };
};

struct PendingState
{
    juce::String instance, track, state;
    juce::Rectangle<int> bounds;
    bool closed = true;
};

class Scene
{
    struct Reopen
    {
        juce::String instance, track, title, state;
        juce::Rectangle<int> bounds;
        juce::int64 owner = 0;
        juce::String path;
    };

public:
    explicit Scene (te::Engine& e) : engine (e) {}
    ~Scene() { clear(); }

    te::Edit* getEdit() const                               { return edit.get(); }
    bool isDirty() const                                    { return dirty; }

    /** Make the Edit ready to play: Tracktion rebuilds its graph on a timer after
        edits, and a play() that lands before the rebuild is silently cancelled. */
    void flush (bool align = true)
    {
        if (edit == nullptr) return;
        if (align) alignKeys();
        if (! dirty) return;
        edit->dispatchPendingUpdatesSynchronously();
        for (int i = 0; i < 3; ++i)
            juce::MessageManager::getInstance()->runDispatchLoopUntil (20);
        edit->getTransport().ensureContextAllocated (true);
        dirty = false;
    }

    void reset()
    {
        clear();
        auto tmp = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("strata_live.tracktionedit");
        edit = te::createEmptyEdit (engine, tmp);
        edit->playInStopEnabled = true;
        edit->clickTrackEnabled = false;
        if (auto mv = edit->getMasterVolumePlugin())
        {
            mv->setVolumeDb (0.0f);
            mv->setPan (0.0f);
            mv->setPanLaw (te::PanLawLinear);
        }
        // Master stage at the end of the master chain.
        if (auto p = edit->getPluginCache().createNewPlugin (StrataStagePlugin::xmlTypeName, {}))
        {
            edit->getMasterPluginList().insertPlugin (p, -1, nullptr);
            master = dynamic_cast<StrataStagePlugin*> (p.get());
            if (master != nullptr) master->setMode (StrataStagePlugin::Mode::master);
        }
        dirty = true;
    }

    void clear()
    {
        for (auto& [id, e] : windows) e.window.reset();
        windows.clear();
        captureEnd();
        if (writerThread.isThreadRunning()) writerThread.stopThread (2000);
        if (edit == nullptr) return;
        edit->getTransport().stop (false, true);
        for (auto& [id, o] : owners)
            if (o.track != nullptr)
                if (auto* lm = o.track->getLevelMeterPlugin())
                    lm->measurer.removeClient (*o.meter);
        owners.clear();
        keyTracks.clear();
        // The keyboard's instrument lived on one of those tracks. Forget it, or the next
        // midi_target for the same instance (the same song opened again) matched the old
        // signature, loaded nothing onto the new MIDI-in track, and every key was silent.
        midiOwner = {};
        midiInstrument = {};
        midiInstance = {};
        midiPluginPath = {};
        midiAppliedState = {};
        lastMidiTarget = var();
        master = nullptr;
        nextAuxBus = 0;
        edit.reset();
    }

    //==============================================================================
    struct Owner
    {
        juce::String id, kind, output = "master", stem;
        te::AudioTrack::Ptr track;
        StrataStagePlugin* stage = nullptr;
        /** A project track is split in two (effects, then fader), so a pre-fader
            send can sit between them. nullptr: the stage does both. */
        StrataStagePlugin* fader = nullptr;
        StrataStagePlugin* gainStage() const     { return fader != nullptr ? fader : stage; }
        int auxBus = -1;                          // a bus's aux return number
        juce::String sends;                       // the last "sends" list, to skip repeats
        te::AuxSendPlugin* keySend = nullptr;     // this part as a sidechain key (pre-fader, unity)
        juce::String keyedBy;                     // the part keying this owner's chain, or ""
        // An instrument track played live: its instrument (first on the track) and its
        // notes as a MIDI clip -- an edit is a new note list, no render.
        te::Plugin::Ptr liveInstrument;
        juce::String liveSig, liveState;
        /** Where that instrument and its notes' MIDI clip live: a hidden track routed into
            this one. On this track itself the instrument came first in the chain and wrote
            its output over everything routed in -- the keyboard's notes (the MIDI-in
            track plays into this one) were silent on every live instrument track. */
        te::AudioTrack::Ptr liveTrack;
        std::unique_ptr<te::LevelMeasurer::Client> meter;
        te::AudioFileCache::Reader::Ptr warm;     // keeps a new stem mapped near the playhead
    };

    bool handle (const juce::String& cmd, const var& msg, juce::DynamicObject& r)
    {
        if (cmd == "scene_reset")  { reset(); return true; }
        if (edit == nullptr && cmd.startsWith ("owner") ) reset();

        if (cmd == "owner_add")    { addOwner (msg, r); return true; }
        if (cmd == "owner_remove") { removeOwner (msg["id"].toString()); return true; }
        if (cmd == "owner_set")    { setOwner (msg, r); return true; }
        if (cmd == "stem")         { setStem (msg, r); return true; }
        if (cmd == "chain")        { setChain (msg, r); return true; }
        if (cmd == "automation")   { setAutomation (msg); return true; }
        if (cmd == "sends")        { setSends (msg, r); return true; }
        if (cmd == "sidechain")    { setSidechain (msg, r); return true; }
        if (cmd == "input")        { setInput (msg, r); return true; }
        if (cmd == "record_start") { recordStart (msg, r); return true; }
        if (cmd == "record_stop")  { recordStop (msg, r); return true; }
        if (cmd == "capture_start") { captureStart (msg, r); return true; }
        if (cmd == "midi_devices")  { midiDevices (r); return true; }
        if (cmd == "midi_target")   { midiTarget (msg, r); return true; }
        if (cmd == "plugin_window") { pluginWindow (msg, r); return true; }
        if (cmd == "plugin_state")  { pluginState (msg, r); return true; }
        if (cmd == "plugin_params") { pluginParams (msg, r); return true; }
        if (cmd == "midi_note")     { midiNote (msg, r); return true; }
        if (cmd == "live_notes")    { liveNotes (msg, r); return true; }
        if (cmd == "guide_notes")   { guideNotes (msg, r); return true; }
        if (cmd == "plugin_param")  { pluginParam (msg, r); return true; }
        if (cmd == "synth_check")   { synthCheck (msg, r); return true; }
        if (cmd == "instrument_render") { instrumentRender (msg, r); return true; }
        if (cmd == "capture_stop")  { captureStop (r); return true; }
        if (cmd == "master")
        {
            need();
            if (master != nullptr)
                master->setGainPan ((float) (double) msg["gain"], 0.0f);
            return true;
        }
        if (cmd == "scene_info")   { describe (r); return true; }
        return false;
    }

    /** Peak per owner since last call, in dB, plus the ids, for the status stream. */
    var meters()
    {
        auto o = new juce::DynamicObject();
        for (auto& [id, owner] : owners)
        {
            if (id.startsWith ("__input__") && owner.stage != nullptr)
                o->setProperty (id, juce::Decibels::gainToDecibels (owner.stage->takeRawPeak(), -100.0f));
            else if (owner.meter != nullptr)
                o->setProperty (id, juce::jmax (owner.meter->getAndClearAudioLevel (0).dB,
                                                owner.meter->getAndClearAudioLevel (1).dB));
        }
        return var (o);
    }

    //==============================================================================
    // Recording, monitoring and the input tap. Each input channel k that is in use
    // gets a hidden track "__input__k" bound to that channel as a mono input: its
    // meter is the input meter, its stage is the monitor path (gain, pan), its
    // stage's FIFO is the input tap, and when armed it records. Recording N
    // channels arms N of them at once; the client interleaves the N mono takes
    // into the one multichannel file Strata splits per part.
    static juce::String inputId (int channel)               { return "__input__" + juce::String (channel); }

    te::WaveInputDevice* monoInputFor (int channel)
    {
        auto& dm = engine.getDeviceManager();
        const int pairStart = channel - (channel % 2);
        if (dm.isDeviceInChannelStereo (pairStart))
        {
            dm.setDeviceInChannelStereo (pairStart, false);
            dm.dispatchPendingUpdates();
        }
        for (auto* w : dm.getWaveInputDevices())
        {
            const auto& chans = w->getChannels();
            if (chans.size() == 1 && chans.front().indexInDevice == channel)
                return w;
        }
        return nullptr;
    }

    Owner& inputOwner (int channel)
    {
        need();
        const auto id = inputId (channel);
        if (owners.count (id) == 0)
        {
            juce::DynamicObject tmp;
            var add (new juce::DynamicObject());
            add.getDynamicObject()->setProperty ("id", id);
            add.getDynamicObject()->setProperty ("kind", "track");
            add.getDynamicObject()->setProperty ("name", "Input " + juce::String (channel + 1));
            addOwner (add, tmp);
            owners[id].stage->setGainPan (0.0f, 0.0f);          // silent until asked to monitor
        }
        return owners[id];
    }

    /** Bind input `channel` to its hidden track. monitor: audible; arm: records. */
    te::InputDeviceInstance* bindInput (int channel, bool monitor, bool arm)
    {
        auto& o = inputOwner (channel);
        auto* wip = monoInputFor (channel);
        if (wip == nullptr) fail ("there is no input " + juce::String (channel + 1) + " on this device");
        wip->setEnabled (true);
        // Always "on": the track's stage gain decides whether it is heard, and an
        // "off" input would also stop its meter and the tap.
        wip->setMonitorMode (te::InputDevice::MonitorMode::on);
        edit->getTransport().ensureContextAllocated();
        te::InputDeviceInstance* chosen = nullptr;
        for (auto* inst : edit->getAllInputDevices())
        {
            if (&inst->getInputDevice() == wip)
            {
                if (! inst->getTargets().contains (o.track->itemID))
                    [[maybe_unused]] auto res = inst->setTarget (o.track->itemID, false, nullptr, 0);
                inst->setRecordingEnabled (o.track->itemID, arm);
                chosen = inst;
            }
        }
        if (chosen == nullptr) fail ("input " + juce::String (channel + 1) + " is not available to the song");
        if (! monitor && o.stage != nullptr)
            o.stage->setGainPan (0.0f, 0.0f);
        dirty = true;
        return chosen;
    }

    void unbindInputsExcept (const std::set<int>& keep)
    {
        for (auto& [id, o] : owners)
        {
            if (! id.startsWith ("__input__")) continue;
            const int ch = id.fromLastOccurrenceOf ("__", false, false).getIntValue();
            if (keep.count (ch) != 0) continue;
            for (auto* inst : edit->getAllInputDevices())
                if (inst->getTargets().contains (o.track->itemID))
                {
                    inst->setRecordingEnabled (o.track->itemID, false);
                    [[maybe_unused]] auto res = inst->removeTarget (o.track->itemID, nullptr);
                }
            if (o.stage != nullptr) { o.stage->setGainPan (0.0f, 0.0f); o.stage->enableTap (false); }
        }
    }

    /** {"channel", "monitor", "gain", "pan", "meter", "tap"}: bind one input for
        monitoring, metering and/or the tap; nothing asked for -> unbind all. */
    void setInput (const var& msg, juce::DynamicObject& r)
    {
        const int ch = (int) msg.getProperty ("channel", 0);
        const bool monitor = (bool) msg.getProperty ("monitor", false);
        const bool meter = (bool) msg.getProperty ("meter", false);
        const bool tap = (bool) msg.getProperty ("tap", false);
        if (! monitor && ! meter && ! tap)
        {
            if (edit != nullptr) unbindInputsExcept ({});
            return;
        }
        need();
        unbindInputsExcept ({ ch });
        bindInput (ch, monitor, false);
        auto& o = owners[inputId (ch)];
        if (o.stage != nullptr)
        {
            o.stage->setGainPan (monitor ? (float) (double) msg.getProperty ("gain", 1.0) : 0.0f,
                                 (float) (double) msg.getProperty ("pan", 0.0));
            o.stage->enableTap (tap);
        }
        tapChannel = tap ? ch : -1;
        r.setProperty ("input", inputId (ch));
    }

    /** {"channels": N (inputs 0..N-1), "sec", "monitor_channel", "monitor", "gain", "pan", "tap"} */
    void recordStart (const var& msg, juce::DynamicObject& r)
    {
        need();
        if ((bool) msg.getProperty ("midi", false))
            armMidi (true);
        if ((int) msg.getProperty ("channels", 1) <= 0)
        {
            // MIDI only: nothing to capture from the audio inputs.
            flush();
            auto& tc = edit->getTransport();
            tc.setPosition (te::TimePosition::fromSeconds ((double) msg.getProperty ("sec", 0.0)));
            tc.record (false, false);
            if (! tc.isRecording()) fail ("the transport would not start recording");
            recordStartSec = (double) msg.getProperty ("sec", 0.0);
            recordChannels.clear();
            r.setProperty ("channels", 0);
            return;
        }
        const int n = juce::jlimit (1, 64, (int) msg.getProperty ("channels", 1));
        const int monitorCh = (int) msg.getProperty ("monitor_channel", 0);
        const bool monitor = (bool) msg.getProperty ("monitor", false);
        std::set<int> used;
        for (int k = 0; k < n; ++k) used.insert (k);
        unbindInputsExcept (used);
        recordChannels.clear();
        for (int k = 0; k < n; ++k)
        {
            bindInput (k, monitor && k == monitorCh, true);
            auto& o = owners[inputId (k)];
            auto clips = o.track->getClips();                    // nothing left from a previous take
            for (int i = clips.size(); --i >= 0;)
                clips.getUnchecked (i)->removeFromParent();
            if (k == monitorCh && monitor && o.stage != nullptr)
                o.stage->setGainPan ((float) (double) msg.getProperty ("gain", 1.0), (float) (double) msg.getProperty ("pan", 0.0));
            if (o.stage != nullptr)
                o.stage->enableTap ((bool) msg.getProperty ("tap", false) && k == monitorCh);
            recordChannels.push_back (k);
        }
        tapChannel = (bool) msg.getProperty ("tap", false) ? monitorCh : -1;
        flush();
        auto& tc = edit->getTransport();
        tc.setPosition (te::TimePosition::fromSeconds ((double) msg.getProperty ("sec", 0.0)));
        tc.record (false, false);
        if (! tc.isRecording()) fail ("the transport would not start recording");
        recordStartSec = (double) msg.getProperty ("sec", 0.0);
        r.setProperty ("channels", n);
        auto& dm = engine.getDeviceManager();
        r.setProperty ("record_adjust_ms", dm.getRecordAdjustmentMs());
    }

    /** Stops and hands back one mono take per recorded channel:
        {"takes": [{"channel", "file", "frames", "rate"}], "start"}. With one channel
        and msg.file given, that take is also copied to msg.file. */
    void recordStop (const var& msg, juce::DynamicObject& r)
    {
        auto& tc = edit->getTransport();
        tc.stop (false, false);
        if (midiArmed)
            r.setProperty ("midi_notes", takeMidiNotes());
        if (recordChannels.empty())
        {
            if (! r.hasProperty ("midi_notes")) fail ("nothing was recording");
            r.setProperty ("takes", juce::Array<var>());
            r.setProperty ("start", recordStartSec);
            r.setProperty ("frames", 0);
            return;
        }
        juce::Array<var> takes;
        for (int k : recordChannels)
        {
            auto& o = owners[inputId (k)];
            for (int i = 0; i < 25 && o.track->getClips().isEmpty(); ++i)
                juce::MessageManager::getInstance()->runDispatchLoopUntil (20);
            te::WaveAudioClip* clip = nullptr;
            for (auto* c : o.track->getClips())
                if (auto* w = dynamic_cast<te::WaveAudioClip*> (c))
                    clip = w;
            if (clip == nullptr) fail ("input " + juce::String (k + 1) + " came back empty");
            auto src = clip->getOriginalFile();
            te::AudioFile af (engine, src);
            auto t = new juce::DynamicObject();
            t->setProperty ("channel", k);
            t->setProperty ("file", src.getFullPathName());
            t->setProperty ("frames", (juce::int64) af.getLengthInSamples());
            t->setProperty ("rate", af.getSampleRate());
            t->setProperty ("channels", af.getNumChannels());
            // Loop recording: Tracktion keeps each pass as a take of this clip, one
            // file per pass, in order. Hand them all back; the app joins them into
            // one straight capture and splits it into its own takes.
            juce::Array<var> passes;
            auto takesTree = clip->state.getChildWithName (te::IDs::TAKES);
            for (int i = 0; i < takesTree.getNumChildren(); ++i)
            {
                const auto srcString = takesTree.getChild (i)[te::IDs::source].toString();
                auto f = te::SourceFileReference::findFileFromString (*edit, srcString);
                if (! f.existsAsFile()) continue;
                te::AudioFile pf (engine, f);
                auto p = new juce::DynamicObject();
                p->setProperty ("file", f.getFullPathName());
                p->setProperty ("frames", (juce::int64) pf.getLengthInSamples());
                passes.add (var (p));
            }
            if (passes.size() > 1)
                t->setProperty ("passes", passes);
            takes.add (var (t));
            clip->removeFromParent();
            for (auto* inst : edit->getAllInputDevices())
                if (inst->getTargets().contains (o.track->itemID))
                    inst->setRecordingEnabled (o.track->itemID, false);
        }
        juce::File dest (msg["file"].toString());
        if (recordChannels.size() == 1 && dest != juce::File())
        {
            dest.getParentDirectory().createDirectory();
            dest.deleteFile();
            if (! juce::File (takes[0]["file"].toString()).copyFileTo (dest))
                fail ("could not copy the take to " + dest.getFullPathName());
            r.setProperty ("file", dest.getFullPathName());
        }
        r.setProperty ("takes", takes);
        r.setProperty ("start", recordStartSec);
        r.setProperty ("frames", takes[0]["frames"]);
        r.setProperty ("rate", takes[0]["rate"]);
        r.setProperty ("channels", (int) recordChannels.size());
        recordChannels.clear();
        dirty = true;
    }

    /** Loop recording: {"channels": N, "files": [path per input], "sec", "monitor_channel",
        "monitor", "gain", "pan"}. Plays from `sec` (looping as set) and writes every
        input straight on, one pass after another, to its file. Tracktion's own loop
        recording keeps a single loop-length file, so the app captures instead. */
    void captureStart (const var& msg, juce::DynamicObject& r)
    {
        need();
        const int n = juce::jlimit (1, 64, (int) msg.getProperty ("channels", 1));
        auto* files = msg["files"].getArray();
        if (files == nullptr || files->size() < n) fail ("capture_start needs a file per input");
        const int monitorCh = (int) msg.getProperty ("monitor_channel", 0);
        const bool monitor = (bool) msg.getProperty ("monitor", false);
        std::set<int> used;
        for (int k = 0; k < n; ++k) used.insert (k);
        unbindInputsExcept (used);
        captureEnd();
        if (! writerThread.isThreadRunning()) writerThread.startThread();
        const double rate = engine.getDeviceManager().getSampleRate();
        juce::WavAudioFormat wav;
        for (int k = 0; k < n; ++k)
        {
            bindInput (k, monitor && k == monitorCh, false);
            auto& o = owners[inputId (k)];
            if (k == monitorCh && monitor && o.stage != nullptr)
                o.stage->setGainPan ((float) (double) msg.getProperty ("gain", 1.0), (float) (double) msg.getProperty ("pan", 0.0));
            juce::File f ((*files)[k].toString());
            f.getParentDirectory().createDirectory();
            f.deleteFile();
            auto stream = f.createOutputStream();
            if (stream == nullptr) fail ("cannot write " + f.getFullPathName());
            std::unique_ptr<juce::AudioFormatWriter> w (wav.createWriterFor (stream.release(), rate, 1, 32, {}, 0));
            if (w == nullptr) fail ("cannot write a WAV file");
            auto threaded = std::make_unique<juce::AudioFormatWriter::ThreadedWriter> (w.release(), writerThread, 1 << 18);
            o.stage->startCapture (threaded.get());
            captures.push_back ({ k, f, std::move (threaded) });
        }
        flush();
        auto& tc = edit->getTransport();
        tc.setPosition (te::TimePosition::fromSeconds ((double) msg.getProperty ("sec", 0.0)));
        tc.play (false);
        if (! tc.isPlaying()) fail ("the transport would not start");
        recordStartSec = (double) msg.getProperty ("sec", 0.0);
        r.setProperty ("channels", n);
    }

    void captureStop (juce::DynamicObject& r)
    {
        edit->getTransport().stop (false, false);
        if (captures.empty()) fail ("nothing was being captured");
        double firstSec = -1.0;
        juce::Array<var> takes;
        for (auto& c : captures)
        {
            auto& o = owners[inputId (c.channel)];
            o.stage->stopCapture();
            if (firstSec < 0.0) firstSec = o.stage->captureStartSeconds();
            auto t = new juce::DynamicObject();
            t->setProperty ("channel", c.channel);
            t->setProperty ("file", c.file.getFullPathName());
            t->setProperty ("frames", o.stage->capturedSamples());
            t->setProperty ("rate", engine.getDeviceManager().getSampleRate());
            takes.add (var (t));
        }
        captureEnd();                                   // flushes and closes the files
        r.setProperty ("takes", takes);
        r.setProperty ("start", recordStartSec);
        r.setProperty ("first_sec", firstSec);
        r.setProperty ("frames", takes[0]["frames"]);
        r.setProperty ("rate", engine.getDeviceManager().getSampleRate());
        r.setProperty ("channels", (int) takes.size());
    }

    void captureEnd()
    {
        if (captures.empty()) return;
        for (auto& c : captures)
            if (auto it = owners.find (inputId (c.channel)); it != owners.end() && it->second.stage != nullptr)
                it->second.stage->stopCapture();
        juce::Thread::sleep (60);                      // let a block in flight finish writing
        captures.clear();                              // ThreadedWriter flushes on destruction
    }

    //==============================================================================
    // MIDI: live playing and recording of instrument parts. One hidden track
    // ("__midi__") holds the instrument -- Strata's synth twin or a VST3 -- takes
    // every MIDI input, and is routed into the instrument part's own track, so what
    // you play goes through that part's effects, fader and pan.
    static constexpr const char* midiId = "__midi__";

    /** Tracktion's MIDI rescan runs on a timer: let it finish before reporting,
        or a keyboard plugged in a moment ago is not in the list yet. */
    void rescanMidiNow()
    {
        auto& dm = engine.getDeviceManager();
        dm.rescanMidiDeviceList();
        for (int i = 0; i < 4; ++i)
            juce::MessageManager::getInstance()->runDispatchLoopUntil (25);
        dm.dispatchPendingUpdates();
    }

    /** The MIDI inputs as Tracktion sees them (bindable), as a fingerprint string. */
    juce::String midiInputsSignature()
    {
        juce::StringArray names;
        for (auto& d : engine.getDeviceManager().getMidiInDevices())
            if (d != nullptr && d->getDeviceType() == te::InputDevice::physicalMidiDevice)
                names.add (d->getName());
        return names.joinIntoString ("|");
    }

    /** A keyboard plugged in after a part was armed for MIDI: bind it too. Called
        from the server's timer every couple of seconds; cheap when nothing changed. */
    void rebindMidiIfDevicesChanged()
    {
        if (edit == nullptr || midiOwner.isEmpty() || lastMidiTarget.isVoid()) return;
        const auto sig = midiInputsSignature();
        if (sig == lastMidiSignature) return;
        lastMidiSignature = sig;
        juce::DynamicObject tmp;

        midiTarget (lastMidiTarget, tmp);
    }

    void midiDevices (juce::DynamicObject& r)
    {
        auto& dm = engine.getDeviceManager();
        rescanMidiNow();
        juce::Array<var> raw, outs;
        for (auto& d : juce::MidiInput::getAvailableDevices())  raw.add (d.name);
        for (auto& d : juce::MidiOutput::getAvailableDevices()) outs.add (d.name);
        r.setProperty ("system_inputs", raw);       // what Windows offers (diagnostics)
        r.setProperty ("system_outputs", outs);
        juce::Array<var> list;
        for (auto& d : dm.getMidiInDevices())
            if (d != nullptr && d->getDeviceType() == te::InputDevice::physicalMidiDevice)
            {
                auto o = new juce::DynamicObject();
                o->setProperty ("name", d->getName());
                o->setProperty ("enabled", d->isEnabled());
                list.add (var (o));
            }
        r.setProperty ("inputs", list);
    }

    /** {"track": owner id or "" to stop, "instrument": {kind, preset, plugin_path, plugin_state},
        "monitor": bool} */
    void midiTarget (const var& msg, juce::DynamicObject& r)
    {
        need();
        const auto target = msg["track"].toString();
        auto& dm = engine.getDeviceManager();
        if (target.isEmpty() || owners.count (target) == 0)
        {
            // The live instrument stays loaded (and its window open): only the keyboard lets go.
            if (owners.count (midiId) != 0)
                for (auto* inst : edit->getAllInputDevices())
                    if (inst->getTargets().contains (owners[midiId].track->itemID))
                        [[maybe_unused]] auto res = inst->removeTarget (owners[midiId].track->itemID, nullptr);
            midiOwner = {};
            lastMidiTarget = var();
            return;
        }
        if (owners.count (midiId) == 0)
        {
            juce::DynamicObject tmp;
            var add (new juce::DynamicObject());
            add.getDynamicObject()->setProperty ("id", midiId);
            add.getDynamicObject()->setProperty ("kind", "bus");     // stereo pass-through stage
            add.getDynamicObject()->setProperty ("name", "MIDI in");
            addOwner (add, tmp);
        }
        auto& mo = owners[midiId];
        // The instrument, first in the chain (before the pass-through stage).
        const auto inst = msg["instrument"];
        // Which plug-in instance this is (the app's stable id); its state is not part of
        // the signature: a state change is applied to the loaded instance, not a reload.
        const auto instance = inst.getProperty ("instance", target).toString();
        auto bare = inst.clone();
        if (auto* d = bare.getDynamicObject()) { d->removeProperty ("plugin_state"); d->setProperty ("instance", instance); }
        const auto signature = juce::JSON::toString (bare, true);
        const auto wantedState = inst["plugin_state"].toString();
        if (signature != midiInstrument)
        {
            // A window over the instrument being unloaded becomes a window over a parked
            // copy of it (same state, same place): each copy keeps its own window.
            Reopen park;
            if (auto it = windows.find (midiInstance); it != windows.end() && it->second.parked == nullptr)
            {
                park = { midiInstance, it->second.track, it->second.title, stateOf (liveInstrument()),
                         it->second.window->getBounds(), it->second.owner, midiPluginPath };
                windows.erase (it);              // the editor goes before its plug-in
            }
            // A parked window for the incoming instance becomes the live one.
            Reopen adopt;
            if (auto it = windows.find (instance); it != windows.end() && it->second.parked != nullptr)
            {
                adopt = { instance, it->second.track, it->second.title, stateOf (it->second.parked.get()),
                          it->second.window->getBounds(), it->second.owner, {} };
                windows.erase (it);
            }
            for (auto* p : mo.track->pluginList.getPlugins())
                if (dynamic_cast<StrataSynthPlugin*> (p) != nullptr || dynamic_cast<StrataSamplerPlugin*> (p) != nullptr
                    || dynamic_cast<te::ExternalPlugin*> (p) != nullptr)
                    p->deleteFromParent();
            te::Plugin::Ptr plugin;
            if (inst["kind"].toString() == "vst3" && inst["plugin_path"].toString().isNotEmpty())
                plugin = makeExternal (inst, r);
            if (plugin == nullptr && inst["kind"].toString() == "sampler")
            {
                // The built-in sampler (StrataSampler.h): its keymap comes with the instrument.
                plugin = edit->getPluginCache().createNewPlugin (StrataSamplerPlugin::xmlTypeName, {});
                if (auto* smp = dynamic_cast<StrataSamplerPlugin*> (plugin.get()))
                    smp->setKeymap (inst["sampler"]);
            }
            if (plugin == nullptr)
            {
                plugin = edit->getPluginCache().createNewPlugin (StrataSynthPlugin::xmlTypeName, {});
                if (auto* ss = dynamic_cast<StrataSynthPlugin*> (plugin.get()))
                    ss->setPreset (inst["preset"].toString());
            }
            if (plugin != nullptr)
                mo.track->pluginList.insertPlugin (plugin, 0, nullptr);
            midiInstrument = signature;
            midiInstance = instance;
            midiPluginPath = inst["plugin_path"].toString();
            midiAppliedState = wantedState;
            if (park.instance.isNotEmpty())
            {
                try { reopenParked (park); } catch (...) {}
            }
            if (adopt.instance.isNotEmpty())
                if (auto* api = liveInstrument())
                {
                    applyState (api, adopt.state);
                    pendingStates.push_back ({ adopt.instance, adopt.track, adopt.state, adopt.bounds, false });
                    try { openWindow (adopt.instance, adopt.track, adopt.title, api, nullptr, adopt.bounds, adopt.owner); } catch (...) {}
                }
        }
        else if (wantedState != midiAppliedState)
        {
            // The app changed the state (undo, a preset): apply it unless it is already there.
            midiAppliedState = wantedState;
            if (auto* api = liveInstrument())
                if (wantedState.isNotEmpty() && wantedState != stateOf (api))
                    applyState (api, wantedState);
        }
        if (mo.output != target)
        {
            mo.track->getOutput().setOutputToTrack (owners[target].track.get());
            mo.output = target;
        }
        if (mo.stage != nullptr) mo.stage->setGainPan (1.0f, 0.0f);
        // Every physical MIDI input plays it.
        edit->getTransport().ensureContextAllocated();
        int bound = 0;
        for (auto& d : dm.getMidiInDevices())
        {
            if (d == nullptr || d->getDeviceType() != te::InputDevice::physicalMidiDevice) continue;
            d->setEnabled (true);
            d->setMonitorMode ((bool) msg.getProperty ("monitor", true) ? te::InputDevice::MonitorMode::on
                                                                        : te::InputDevice::MonitorMode::off);
        }
        dm.dispatchPendingUpdates();
        edit->getTransport().ensureContextAllocated();
        // {"device": name} plays only that keyboard; "" (or absent) plays every one.
        const auto wantDevice = msg.getProperty ("device", "").toString();
        juce::Array<var> boundNames;
        for (auto* instance : edit->getAllInputDevices())
            if (instance->getInputDevice().getDeviceType() == te::InputDevice::physicalMidiDevice)
            {
                const auto name = instance->getInputDevice().getName();
                const bool wanted = wantDevice.isEmpty() || name == wantDevice;
                const bool has = instance->getTargets().contains (mo.track->itemID);
                if (wanted && ! has)
                    [[maybe_unused]] auto res = instance->setTarget (mo.track->itemID, false, nullptr, 0);
                else if (! wanted && has)
                    [[maybe_unused]] auto res = instance->removeTarget (mo.track->itemID, nullptr);
                if (wanted) { ++bound; boundNames.add (name); }
            }
        r.setProperty ("devices_bound", boundNames);
        midiOwner = target;
        lastMidiTarget = msg;
        lastMidiSignature = midiInputsSignature();
        dirty = true;
        r.setProperty ("inputs_bound", bound);
    }

    /** The live instrument the keyboard plays (the hosted VST3 on the MIDI track). */
    juce::AudioPluginInstance* liveInstrument()
    {
        if (owners.count (midiId) == 0) return nullptr;
        for (auto* p : owners[midiId].track->pluginList.getPlugins())
            if (auto* ext = dynamic_cast<te::ExternalPlugin*> (p))
                return ext->getAudioPluginInstance();
        return nullptr;
    }

    /** A plug-in's state as plain base64 -- the form the app saves in the song and hands
        to its own (pedalboard) copies. It was JUCE's MemoryBlock text ("<size>.<chars>")
        until December 2026, which applyState could not read back: every state the app
        sent was dropped, and the song kept playing the sound the plug-in loaded with. */
    static juce::String stateOf (juce::AudioPluginInstance* api)
    {
        if (api == nullptr) return {};
        juce::MemoryBlock mb;
        api->getStateInformation (mb);
        return juce::Base64::toBase64 (mb.getData(), mb.getSize());
    }

    /** A saved state's bytes: plain base64, or the older JUCE MemoryBlock text. */
    static bool decodeState (const juce::String& text, juce::MemoryBlock& out)
    {
        const auto t = text.trim();
        if (t.isEmpty()) return false;
        const int dot = t.indexOfChar ('.');
        if (dot > 0 && t.substring (0, dot).containsOnly ("0123456789"))
            return out.fromBase64Encoding (t) && out.getSize() > 0;
        juce::MemoryOutputStream raw;
        if (! juce::Base64::convertFromBase64 (raw, t)) return false;
        out = raw.getMemoryBlock();
        return out.getSize() > 0;
    }

    static void applyState (juce::AudioPluginInstance* api, const juce::String& state)
    {
        if (api == nullptr || state.isEmpty()) return;
        juce::MemoryBlock mb;
        if (decodeState (state, mb))
            api->setStateInformation (mb.getData(), (int) mb.getSize());
    }

    /** The plug-in instance with this id: the live instrument, or a parked copy. */
    juce::AudioPluginInstance* instanceFor (const juce::String& instance)
    {
        if (instance.isNotEmpty() && instance == midiInstance)
            if (auto* live = liveInstrument())
                return live;
        if (auto it = windows.find (instance); it != windows.end() && it->second.parked != nullptr)
            return it->second.parked.get();
        return nullptr;
    }

    /** A plug-in loaded only to show its window (not the instrument the keyboard plays,
        or an effect): its own instance, with its own state. */
    std::unique_ptr<juce::AudioPluginInstance> loadParked (const juce::String& path, const juce::String& state)
    {
        auto& pm = engine.getPluginManager();
        if (pm.pluginFormatManager.getNumFormats() == 0)
            pm.pluginFormatManager.addDefaultFormats();
        juce::OwnedArray<juce::PluginDescription> found;
        juce::VST3PluginFormat fmt;
        fmt.findAllTypesForFile (found, path);
        if (found.isEmpty()) fail ("the plug-in would not load: " + path);
        juce::String error;
        auto api = pm.pluginFormatManager.createPluginInstance (*found[0], 48000.0, 512, error);
        if (api == nullptr) fail ("the plug-in would not load: " + error);
        api->prepareToPlay (48000.0, 512);
        applyState (api.get(), state);
        return api;
    }

    void openWindow (const juce::String& instance, const juce::String& track, const juce::String& title,
                     juce::AudioPluginInstance* api, std::unique_ptr<juce::AudioPluginInstance> parked,
                     juce::Rectangle<int> bounds, juce::int64 owner)
    {
        auto* editor = api->createEditorIfNeeded();
        if (editor == nullptr)
            fail (api->getName() + " has no window of its own");
        auto& e = windows[instance];
        e.window.reset();
        if (e.api != nullptr && e.touch != nullptr) e.api->removeListener (e.touch.get());
        e.parked = std::move (parked);
        e.api = api;
        e.touch = std::make_unique<TouchListener>();
        api->addListener (e.touch.get());
        e.track = track;
        e.title = title;
        e.owner = owner;
        e.window = std::make_unique<PluginWindow> (title, editor, owner, bounds, [this, instance] {
            juce::MessageManager::callAsync ([this, instance] { closeWindow (instance, true); });
        });
    }

    void reopenParked (const Reopen& w)
    {
        if (w.path.isEmpty()) return;
        auto parked = loadParked (w.path, w.state);
        auto* api = parked.get();
        openWindow (w.instance, w.track, w.title, api, std::move (parked), w.bounds, w.owner);
    }

    /** The native handle of an instance's open window (0 if none), for the app to keep it above. */
    juce::int64 windowHandle (const juce::String& instance)
    {
        auto it = windows.find (instance);
        if (it == windows.end() || it->second.window == nullptr) return 0;
        return (juce::int64) (juce::pointer_sized_int) it->second.window->getWindowHandle();
    }

    /** {"instance", "track", "title", "plugin_path", "plugin_state", "owner", "x","y","w","h"}:
        open (or bring to the front) that plug-in instance's own window. The instrument the
        keyboard plays opens over the live instance (turn a knob, hear it); any other copy
        gets an instance of its own. {"instance", "close": true} closes it. */
    void pluginWindow (const var& msg, juce::DynamicObject& r)
    {
        auto instance = msg.getProperty ("instance", "").toString();
        const auto track = msg["track"].toString();
        if (instance.isEmpty() && track.isNotEmpty() && track == midiOwner)
            instance = midiInstance;                 // the older {"track"} form
        if ((bool) msg.getProperty ("close", false))
        {
            r.setProperty ("closed", windows.count (instance) != 0);
            closeWindow (instance, true);           // as if its close button was pressed
            return;
        }
        if (instance.isEmpty()) fail ("which plug-in? (no instance id)");
        if (auto it = windows.find (instance); it != windows.end() && it->second.window != nullptr)
        {
            it->second.window->setMinimised (false);
            it->second.window->setVisible (true);
            it->second.window->raise();              // not toFront: see PluginWindow::raise
            r.setProperty ("opened", false);
            r.setProperty ("hwnd", windowHandle (instance));
            r.setProperty ("live", it->second.parked == nullptr);
            return;
        }
        const auto title = msg.getProperty ("title", "Strata").toString();
        const auto owner = msg.getProperty ("owner", "0").toString().getLargeIntValue();
        const juce::Rectangle<int> bounds ((int) msg.getProperty ("x", 0), (int) msg.getProperty ("y", 0),
                                           (int) msg.getProperty ("w", 0), (int) msg.getProperty ("h", 0));
        if (instance == midiInstance)
            if (auto* live = liveInstrument())
            {
                openWindow (instance, track, title, live, nullptr, bounds, owner);
                r.setProperty ("opened", true);
                r.setProperty ("live", true);
                r.setProperty ("hwnd", windowHandle (instance));
                r.setProperty ("name", live->getName());
                return;
            }
        const auto path = msg["plugin_path"].toString();
        if (path.isEmpty()) fail ("that plug-in is not loaded live and no plugin_path was given");
        auto parked = loadParked (path, msg["plugin_state"].toString());
        auto* api = parked.get();
        r.setProperty ("name", api->getName());
        openWindow (instance, track, title, api, std::move (parked), bounds, owner);
        r.setProperty ("opened", true);
        r.setProperty ("live", false);
        r.setProperty ("hwnd", windowHandle (instance));
    }

    /** Every effect chain back to silence (before an offline render, so a render of
        the same song is the same, sample for sample). */
    void resetChains()
    {
        for (auto& [id, o] : owners)
            if (o.stage != nullptr)
                if (auto* c = o.stage->currentChain()) c->reset();
        if (master != nullptr)
            if (auto* c = master->currentChain()) c->reset();
    }

    /** Every copy of plug-in instance `instance` that is loaded: the live instrument or
        a parked copy, and the instance in a live effect chain (slot id). */
    juce::Array<juce::AudioPluginInstance*> loadedCopies (const juce::String& instance)
    {
        juce::Array<juce::AudioPluginInstance*> out;
        if (auto* a = instanceFor (instance)) out.addIfNotAlreadyThere (a);
        for (auto& [id, o] : owners)
            if (o.stage != nullptr)
                if (auto* c = o.stage->currentChain())
                    if (auto* a = c->pluginFor (instance)) out.addIfNotAlreadyThere (a);
        if (master != nullptr)
            if (auto* c = master->currentChain())
                if (auto* a = c->pluginFor (instance)) out.addIfNotAlreadyThere (a);
        return out;
    }

    /** {"instance", "plugin_path"?, "plugin_state"?} -> {"params": [{index, name, value, text}],
        "touched": index of the knob last moved in its window (-1), "touch_seq"}. Loads a
        copy just to list them when none is loaded. */
    void pluginParams (const var& msg, juce::DynamicObject& r)
    {
        const auto instance = msg["instance"].toString();
        auto copies = loadedCopies (instance);
        std::unique_ptr<juce::AudioPluginInstance> temp;
        juce::AudioPluginInstance* api = copies.isEmpty() ? nullptr : copies.getFirst();
        if (api == nullptr)
        {
            const auto path = msg["plugin_path"].toString();
            if (path.isEmpty()) fail ("that plug-in is not loaded");
            temp = loadParked (path, msg["plugin_state"].toString());
            api = temp.get();
        }
        juce::Array<var> list;
        const auto& params = api->getParameters();
        const int listed = (bool) msg.getProperty ("list", true) ? params.size() : 0;   // a learn poll needs none
        for (int i = 0; i < listed && i < 4000; ++i)
        {
            auto* p = params[i];
            auto d = new juce::DynamicObject();
            d->setProperty ("index", i);
            d->setProperty ("name", p->getName (64));
            d->setProperty ("value", p->getValue());
            d->setProperty ("text", p->getCurrentValueAsText());
            list.add (var (d));
        }
        r.setProperty ("params", list);
        int touched = -1, seq = 0;
        if (auto it = windows.find (instance); it != windows.end() && it->second.touch != nullptr)
        {
            touched = it->second.touch->last.load();
            seq = it->second.touch->seq.load();
        }
        r.setProperty ("touched", touched);
        r.setProperty ("touch_seq", seq);
        r.setProperty ("loaded", ! copies.isEmpty());
    }

    /** {"instance", "index", "value" 0..1}: move that knob on every loaded copy of it. */
    void pluginParam (const var& msg, juce::DynamicObject& r)
    {
        const auto instance = msg["instance"].toString();
        const int index = (int) msg["index"];
        const float value = juce::jlimit (0.0f, 1.0f, (float) (double) msg["value"]);
        int moved = 0;
        for (auto* api : loadedCopies (instance))
        {
            const auto& params = api->getParameters();
            if (juce::isPositiveAndBelow (index, params.size()))
            {
                params[index]->setValueNotifyingHost (value);
                ++moved;
            }
        }
        r.setProperty ("moved", moved);
    }

    /** {"id", "instrument": {kind, preset, plugin_path, plugin_state, instance},
        "notes": [[pitch, start s, end s, velocity], ...]} -- or {"id", "clear": true}.
        The track plays its notes through its own instrument, live: an edit is heard
        as soon as the new list arrives (no stem to render). The instrument is reloaded
        only when it changes; a new state is applied to the loaded one. */
    /** The hidden track an owner's live instrument plays on (made on first use). */
    te::AudioTrack* liveTrackFor (Owner& o)
    {
        if (o.liveTrack == nullptr)
        {
            auto t = edit->insertNewAudioTrack (te::TrackInsertPoint (nullptr, te::getAllTracks (*edit).getLast()),
                                                nullptr, true);
            if (t == nullptr) fail ("could not add the instrument's track");
            t->setName (o.id + " (instrument)");
            if (auto vp = t->getVolumePlugin())
            {
                vp->setVolumeDb (0.0f);
                vp->setPan (0.0f);
                vp->setPanLaw (te::PanLawLinear);
                vp->setEnabled (false);
            }
            t->getOutput().setOutputToTrack (o.track.get());
            o.liveTrack = t;
            dirty = true;
        }
        return o.liveTrack.get();
    }

    void liveNotes (const var& msg, juce::DynamicObject& r)
    {
        need();
        auto& o = ownerFor (msg["id"].toString());
        auto* lt = liveTrackFor (o);
        auto removeMidi = [lt]
        {
            auto clips = lt->getClips();
            for (int i = clips.size(); --i >= 0;)
                if (dynamic_cast<te::MidiClip*> (clips.getUnchecked (i)) != nullptr)
                    clips.getUnchecked (i)->removeFromParent();
        };
        if ((bool) msg.getProperty ("clear", false))
        {
            removeMidi();
            if (o.stage != nullptr) o.stage->setInstrument (nullptr);
            if (o.liveInstrument != nullptr) o.liveInstrument->deleteFromParent();
            o.liveInstrument = nullptr;
            o.liveSig = o.liveState = {};
            dirty = true;
            return;
        }
        const auto inst = msg["instrument"];
        auto bare = inst.clone();
        if (auto* d = bare.getDynamicObject()) d->removeProperty ("plugin_state");
        const auto sig = juce::JSON::toString (bare, true);
        const auto state = inst["plugin_state"].toString();
        if (sig != o.liveSig || o.liveInstrument == nullptr)
        {
            if (o.stage != nullptr) o.stage->setInstrument (nullptr);
            if (o.liveInstrument != nullptr) o.liveInstrument->deleteFromParent();
            o.liveInstrument = nullptr;
            te::Plugin::Ptr plugin;
            if (inst["kind"].toString() == "vst3" && inst["plugin_path"].toString().isNotEmpty())
                plugin = makeExternal (inst, r);
            if (plugin == nullptr && inst["kind"].toString() == "sampler")
            {
                // The built-in sampler (StrataSampler.h): its keymap comes with the instrument.
                plugin = edit->getPluginCache().createNewPlugin (StrataSamplerPlugin::xmlTypeName, {});
                if (auto* smp = dynamic_cast<StrataSamplerPlugin*> (plugin.get()))
                    smp->setKeymap (inst["sampler"]);
            }
            if (plugin == nullptr)
            {
                plugin = edit->getPluginCache().createNewPlugin (StrataSynthPlugin::xmlTypeName, {});
                if (auto* ss = dynamic_cast<StrataSynthPlugin*> (plugin.get()))
                    ss->setPreset (inst["preset"].toString());
            }
            lt->pluginList.insertPlugin (plugin, 0, nullptr);           // played into the track's chain
            o.liveInstrument = plugin;
            if (o.stage != nullptr)
                if (auto* ext = dynamic_cast<te::ExternalPlugin*> (plugin.get()))
                    o.stage->setInstrument (ext->getAudioPluginInstance());
            o.liveSig = sig;
            o.liveState = state;
        }
        else if (state != o.liveState)
        {
            if (auto* ext = dynamic_cast<te::ExternalPlugin*> (o.liveInstrument.get()))
                applyState (ext->getAudioPluginInstance(), state);
            o.liveState = state;
        }
        // The notes: one MIDI clip from the song's start, replaced whole.
        removeMidi();
        double end = 1.0;
        if (auto* notes = msg["notes"].getArray())
            for (auto& nv : *notes)
                end = juce::jmax (end, (double) nv[2] + 1.0);
        if (auto* events = msg["events"].getArray())
            for (auto& ev : *events)
                end = juce::jmax (end, (double) ev[0] + 1.0);
        auto clip = lt->insertMIDIClip (te::TimeRange (te::TimePosition(), te::TimeDuration::fromSeconds (end)), nullptr);
        int count = 0;
        if (clip != nullptr && msg.hasProperty ("events"))
        {
            // Notes with their own expression: the exact timed MIDI the app encodes
            // (acapella/midi/mpe.MpeEncoder) -- MPE, each note on its own channel with
            // its bend, CC74 and pressure, and its note-off velocity (lift); or one
            // channel with the newest note's bend merged in.
            juce::MidiMessageSequence seq;
            for (auto& ev : *msg["events"].getArray())
                if (auto* a = ev.getArray(); a != nullptr && a->size() >= 3)
                {
                    auto m = a->size() >= 4 ? juce::MidiMessage ((int) (*a)[1], (int) (*a)[2], (int) (*a)[3])
                                            : juce::MidiMessage ((int) (*a)[1], (int) (*a)[2]);
                    m.setTimeStamp ((double) (*a)[0]);
                    seq.addEvent (m);
                }
            seq.updateMatchedPairs();
            const bool mpe = (bool) msg.getProperty ("mpe", false);
            clip->setMPEMode (mpe);
            if (mpe)
                clip->getSequence().importFromEditTimeSequenceWithNoteExpression (seq, edit.get(), te::TimePosition(), nullptr);
            else
                clip->getSequence().importMidiSequence (seq, edit.get(), te::TimePosition(), nullptr);
            count = clip->getSequence().getNumNotes();
        }
        else if (clip != nullptr)
            if (auto* notes = msg["notes"].getArray())
                for (auto& nv : *notes)
                {
                    const auto ba = edit->tempoSequence.toBeats (te::TimePosition::fromSeconds ((double) nv[1]));
                    const auto bb = edit->tempoSequence.toBeats (te::TimePosition::fromSeconds ((double) nv[2]));
                    clip->getSequence().addNote ((int) nv[0], ba, bb - ba, juce::jlimit (1, 127, (int) nv[3]), 0, nullptr);
                    ++count;
                }
        r.setProperty ("notes", count);
        dirty = true;
    }

    /** {"id", "notes": [[pitch, start s, end s, left gain, right gain], ...]}: the guide
        tones, played live by StrataGuidePlugin first on that owner's track (a note edit
        is heard at once). An empty list silences it. */
    void guideNotes (const var& msg, juce::DynamicObject& r)
    {
        need();
        auto& o = ownerFor (msg["id"].toString());
        StrataGuidePlugin* guide = nullptr;
        for (auto* p : o.track->pluginList.getPlugins())
            if (auto* g = dynamic_cast<StrataGuidePlugin*> (p)) guide = g;
        if (guide == nullptr)
        {
            auto plugin = edit->getPluginCache().createNewPlugin (StrataGuidePlugin::xmlTypeName, {});
            o.track->pluginList.insertPlugin (plugin, 0, nullptr);
            guide = dynamic_cast<StrataGuidePlugin*> (plugin.get());
            dirty = true;
        }
        if (guide == nullptr) fail ("the guide could not be made");
        guide->setNotes (msg["notes"]);
        r.setProperty ("notes", msg["notes"].size());
    }

    /** {"notes": [[pitch, velocity], ...], "on": bool}: play (or release) notes on the
        instrument the keyboard plays -- hearing a note as its part sounds it, live, with
        no render (auditions in the Notes tab). The app makes the part's track the MIDI
        target first. */
    void midiNote (const var& msg, juce::DynamicObject& r)
    {
        if (owners.count (midiId) == 0 || owners[midiId].track == nullptr)
            fail ("no instrument is loaded live");
        auto& track = *owners[midiId].track;
        const bool on = (bool) msg.getProperty ("on", true);
        const int channel = juce::jlimit (1, 16, (int) msg.getProperty ("channel", 1));
        int sent = 0;
        if (auto* notes = msg["notes"].getArray())
            for (auto& n : *notes)
                if (auto* a = n.getArray(); a != nullptr && a->size() >= 1)
                {
                    const int pitch = juce::jlimit (0, 127, (int) (*a)[0]);
                    const int velocity = juce::jlimit (1, 127, a->size() > 1 ? (int) (*a)[1] : 96);
                    track.injectLiveMidiMessage (on ? juce::MidiMessage::noteOn (channel, pitch, (juce::uint8) velocity)
                                                    : juce::MidiMessage::noteOff (channel, pitch),
                                                 auditionSource);
                    ++sent;
                }
        if ((bool) msg.getProperty ("all_off", false))
            track.injectLiveMidiMessage (juce::MidiMessage::allNotesOff (channel), auditionSource);
        r.setProperty ("sent", sent);
    }

    /** {"instance"} (or the older {"track"}) -> {"state": base64, "window_open", "x","y","w","h"}. */
    void pluginState (const var& msg, juce::DynamicObject& r)
    {
        auto instance = msg.getProperty ("instance", "").toString();
        const auto track = msg["track"].toString();
        if (instance.isEmpty() && track.isNotEmpty() && track == midiOwner)
            instance = midiInstance;
        r.setProperty ("state", stateOf (instanceFor (instance)));
        auto it = windows.find (instance);
        r.setProperty ("window_open", it != windows.end());
        if (it != windows.end() && it->second.window != nullptr)
        {
            auto b = it->second.window->getBounds();
            r.setProperty ("x", b.getX()); r.setProperty ("y", b.getY());
            r.setProperty ("w", b.getWidth()); r.setProperty ("h", b.getHeight());
            r.setProperty ("minimised", it->second.window->isMinimised());
        }
        juce::Array<var> open;
        for (auto& [id, e] : windows) open.add (id);
        r.setProperty ("open_windows", open);
    }

    /** Close a plug-in window; with `report`, queue its state (and where it was) for the app. */
    void closeWindow (const juce::String& instance, bool report)
    {
        auto it = windows.find (instance);
        if (it == windows.end()) return;
        if (report)
        {
            auto* api = it->second.parked != nullptr ? it->second.parked.get() : instanceFor (instance);
            pendingStates.push_back ({ instance, it->second.track, stateOf (api),
                                       it->second.window != nullptr ? it->second.window->getBounds() : juce::Rectangle<int>(),
                                       true });
        }
        it->second.window.reset();              // the editor goes before its plug-in
        windows.erase (it);
    }

    /** Plug-in states to hand to the app: windows closed, or a parked copy that became live. */
    std::vector<PendingState> takeClosedStates()
    {
        auto out = std::move (pendingStates);
        pendingStates.clear();
        return out;
    }

    te::Plugin::Ptr makeExternal (const var& inst, juce::DynamicObject& r) { return makeExternal (inst, r, *edit); }

    te::Plugin::Ptr makeExternal (const var& inst, juce::DynamicObject& r, te::Edit& target)
    {
        auto& pm = engine.getPluginManager();
        if (pm.pluginFormatManager.getNumFormats() == 0)
            pm.pluginFormatManager.addDefaultFormats();
        juce::OwnedArray<juce::PluginDescription> found;
        juce::VST3PluginFormat fmt;
        fmt.findAllTypesForFile (found, inst["plugin_path"].toString());
        if (found.isEmpty())
        {
            r.setProperty ("warning", "the instrument would not load: " + inst["plugin_path"].toString());
            return {};
        }
        pm.knownPluginList.addType (*found[0]);
        auto plugin = target.getPluginCache().createNewPlugin (te::ExternalPlugin::xmlTypeName, *found[0]);
        if (auto* ext = dynamic_cast<te::ExternalPlugin*> (plugin.get()))
        {
            if (auto* api = ext->getAudioPluginInstance())
                applyState (api, inst["plugin_state"].toString());
        }
        return plugin;
    }

    /** Recording an instrument part: arm MIDI recording on the hidden track. */
    void armMidi (bool arm)
    {
        if (owners.count (midiId) == 0) return;
        for (auto* inst : edit->getAllInputDevices())
            if (inst->getInputDevice().getDeviceType() == te::InputDevice::physicalMidiDevice
                 && inst->getTargets().contains (owners[midiId].track->itemID))
                inst->setRecordingEnabled (owners[midiId].track->itemID, arm);
        midiArmed = arm;
    }

    /** The notes recorded into the hidden track, as [pitch, start s, end s, velocity];
        the clip is removed again (the app writes the notes into the part). */
    var takeMidiNotes()
    {
        juce::Array<var> out;
        if (owners.count (midiId) == 0) return out;
        auto& mo = owners[midiId];
        for (int i = 0; i < 20 && mo.track->getClips().isEmpty() && midiArmed; ++i)
            juce::MessageManager::getInstance()->runDispatchLoopUntil (20);
        auto clips = mo.track->getClips();
        for (int i = clips.size(); --i >= 0;)
        {
            if (auto* mc = dynamic_cast<te::MidiClip*> (clips.getUnchecked (i)))
            {
                for (auto* note : mc->getSequence().getNotes())
                {
                    const auto t0 = mc->getTimeOfContentBeat (note->getBeatPosition());
                    const auto t1 = mc->getTimeOfContentBeat (note->getBeatPosition() + note->getLengthBeats());
                    juce::Array<var> n { var (note->getNoteNumber()), var (t0.inSeconds()),
                                         var (t1.inSeconds()), var (note->getVelocity()) };
                    out.add (var (n));
                }
            }
            clips.getUnchecked (i)->removeFromParent();
        }
        midiArmed = false;
        armMidi (false);
        return out;
    }

    /** Offline parity check of the synth twin: {"notes": [[pitch, start s, end s, vel]],
        "preset", "length" s, "file", "rate"} -> renders them through StrataSynthPlugin. */
    void synthCheck (const var& msg, juce::DynamicObject& r)
    {
        need();
        auto track = edit->insertNewAudioTrack (te::TrackInsertPoint (nullptr, te::getAllTracks (*edit).getLast()), nullptr, true);
        if (auto vp = track->getVolumePlugin()) { vp->setVolumeDb (0.0f); vp->setPanLaw (te::PanLawLinear); vp->setEnabled (false); }
        te::Plugin::Ptr synthP;
        if (msg.hasProperty ("sampler"))
        {
            // The sampler twin (StrataSampler.h), checked the same way: engine/sampler_parity.py.
            synthP = edit->getPluginCache().createNewPlugin (StrataSamplerPlugin::xmlTypeName, {});
            dynamic_cast<StrataSamplerPlugin*> (synthP.get())->setKeymap (msg["sampler"]);
        }
        else
        {
            synthP = edit->getPluginCache().createNewPlugin (StrataSynthPlugin::xmlTypeName, {});
            dynamic_cast<StrataSynthPlugin*> (synthP.get())->setPreset (msg["preset"].toString());
        }
        track->pluginList.insertPlugin (synthP, 0, nullptr);
        const double length = (double) msg["length"];
        auto clip = track->insertMIDIClip (te::TimeRange (te::TimePosition(), te::TimeDuration::fromSeconds (length)), nullptr);
        if (auto* notes = msg["notes"].getArray())
            for (auto& nv : *notes)
            {
                const double a = (double) nv[1], b = (double) nv[2];
                const auto ba = edit->tempoSequence.toBeats (te::TimePosition::fromSeconds (a));
                const auto bb = edit->tempoSequence.toBeats (te::TimePosition::fromSeconds (b));
                clip->getSequence().addNote ((int) nv[0], ba, bb - ba, (int) nv[3], 0, nullptr);
            }
        dirty = true;
        flush();
        juce::File dest (msg["file"].toString());
        dest.deleteFile();
        te::Renderer::Parameters params (*edit);
        params.destFile = dest;
        juce::WavAudioFormat wav;
        params.audioFormat = &wav;
        params.bitDepth = 32;
        params.sampleRateForAudio = (double) msg.getProperty ("rate", 48000.0);
        params.blockSizeForAudio = 512;
        params.time = te::TimeRange (te::TimePosition(), te::TimeDuration::fromSeconds (length));
        params.useMasterPlugins = false;
        params.canRenderInMono = false;
        params.checkNodesForAudio = false;
        params.tracksToDo = te::toBitSet (juce::Array<te::Track*> { track.get() });
        const bool ok = te::Renderer::renderToFile ("synth check", params).existsAsFile();
        edit->deleteTrack (track.get());
        if (! ok) fail ("synth render failed");
        r.setProperty ("file", dest.getFullPathName());
    }

    /** A VST3 instrument track rendered offline through the same host that plays it
        live, in an Edit of its own (the live song keeps playing undisturbed).
        msg: instrument {plugin_path, plugin_state}, notes [[pitch, start s, end s, vel]],
        length (s), rate, file. Some instruments (LABS) only sound when hosted like this. */
    void instrumentRender (const var& msg, juce::DynamicObject& r)
    {
        if (msg.hasProperty ("events"))
        {
            instrumentRenderEvents (msg, r);
            return;
        }
        auto tmp = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("strata_inst_render.tracktionedit");
        auto offline = te::createEmptyEdit (engine, tmp);
        if (auto mv = offline->getMasterVolumePlugin()) { mv->setVolumeDb (0.0f); mv->setPanLaw (te::PanLawLinear); }
        offline->ensureNumberOfAudioTracks (1);
        auto* track = te::getAudioTracks (*offline)[0];
        if (auto vp = track->getVolumePlugin()) { vp->setVolumeDb (0.0f); vp->setPanLaw (te::PanLawLinear); vp->setEnabled (false); }
        auto plugin = makeExternal (msg["instrument"], r, *offline);
        if (plugin == nullptr) fail (r.getProperty ("warning").toString().isNotEmpty() ? r.getProperty ("warning").toString()
                                                                                       : juce::String ("the instrument would not load"));
        track->pluginList.insertPlugin (plugin, 0, nullptr);
        const double length = juce::jmax (0.1, (double) msg["length"]);
        auto clip = track->insertMIDIClip (te::TimeRange (te::TimePosition(), te::TimeDuration::fromSeconds (length)), nullptr);
        if (auto* notes = msg["notes"].getArray())
            for (auto& nv : *notes)
            {
                const auto ba = offline->tempoSequence.toBeats (te::TimePosition::fromSeconds ((double) nv[1]));
                const auto bb = offline->tempoSequence.toBeats (te::TimePosition::fromSeconds ((double) nv[2]));
                clip->getSequence().addNote ((int) nv[0], ba, bb - ba, juce::jlimit (1, 127, (int) nv[3]), 0, nullptr);
            }
        offline->dispatchPendingUpdatesSynchronously();
        // Sample-based instruments load their samples after the state is set.
        const int settleMs = (int) msg.getProperty ("settle_ms", 300);
        for (int waited = 0; waited < settleMs; waited += 20)
            juce::MessageManager::getInstance()->runDispatchLoopUntil (20);
        juce::File dest (msg["file"].toString());
        dest.deleteFile();
        te::Renderer::Parameters params (*offline);
        params.destFile = dest;
        juce::WavAudioFormat wav;
        params.audioFormat = &wav;
        params.bitDepth = 32;
        params.sampleRateForAudio = (double) msg.getProperty ("rate", 48000.0);
        params.blockSizeForAudio = 512;
        params.time = te::TimeRange (te::TimePosition(), te::TimeDuration::fromSeconds (length));
        params.useMasterPlugins = false;
        params.canRenderInMono = false;
        params.checkNodesForAudio = false;
        params.realTimeRender = (bool) msg.getProperty ("realtime", false);
        params.tracksToDo = te::toBitSet (juce::Array<te::Track*> { track });
        const bool ok = te::Renderer::renderToFile ("instrument render", params).existsAsFile();
        clip = nullptr;                  // release what lives in the Edit before the Edit goes
        plugin = nullptr;
        offline.reset();
        tmp.deleteFile();
        if (! ok) fail ("the instrument render failed");
        r.setProperty ("file", dest.getFullPathName());
    }

    /** The instrument played from exact, timed MIDI: {"events": [[seconds, b0, b1(, b2)], ...]}
        -- MPE (each note on its own member channel with its own bend, CC74 and pressure)
        or plain MIDI with the bend merged. Played straight into the plug-in instance,
        block by block, so every message lands on its sample. */
    void instrumentRenderEvents (const var& msg, juce::DynamicObject& r)
    {
        const double rate = (double) msg.getProperty ("rate", 48000.0);
        const double length = juce::jmax (0.1, (double) msg["length"]);
        const int block = 512;
        auto inst = msg["instrument"];
        auto api = loadParked (inst["plugin_path"].toString(), {});
        api->releaseResources();
        api->setNonRealtime (true);
        api->setRateAndBufferSizeDetails (rate, block);
        api->prepareToPlay (rate, block);
        applyState (api.get(), inst["plugin_state"].toString());
        const int settleMs = (int) msg.getProperty ("settle_ms", 300);
        for (int waited = 0; waited < settleMs; waited += 20)
            juce::MessageManager::getInstance()->runDispatchLoopUntil (20);

        struct Ev { juce::int64 at; juce::MidiMessage m; };
        std::vector<Ev> events;
        if (auto* list = msg["events"].getArray())
            for (auto& v : *list)
                if (auto* a = v.getArray(); a != nullptr && a->size() >= 3)
                {
                    const auto at = (juce::int64) std::llround ((double) (*a)[0] * rate);
                    const auto m = a->size() >= 4 ? juce::MidiMessage ((int) (*a)[1], (int) (*a)[2], (int) (*a)[3])
                                                  : juce::MidiMessage ((int) (*a)[1], (int) (*a)[2]);
                    events.push_back ({ juce::jmax ((juce::int64) 0, at), m });
                }
        std::stable_sort (events.begin(), events.end(), [] (const Ev& x, const Ev& y) { return x.at < y.at; });

        juce::File dest (msg["file"].toString());
        dest.deleteFile();
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream> (dest);
        juce::WavAudioFormat wav;
        auto writer = std::unique_ptr<juce::AudioFormatWriter> (
            wav.createWriterFor (stream.get(), rate, 2, 32, {}, 0));
        if (writer == nullptr) fail ("could not write " + dest.getFullPathName());
        stream.release();                                  // the writer owns it now

        const int outs = juce::jmax (2, api->getTotalNumOutputChannels(), api->getTotalNumInputChannels());
        juce::AudioBuffer<float> buffer (outs, block);
        juce::MidiBuffer midi;
        const auto total = (juce::int64) std::llround (length * rate);
        size_t next = 0;
        for (juce::int64 pos = 0; pos < total; pos += block)
        {
            const int n = (int) juce::jmin ((juce::int64) block, total - pos);
            buffer.clear();
            midi.clear();
            while (next < events.size() && events[next].at < pos + n)
            {
                midi.addEvent (events[next].m, (int) juce::jmax ((juce::int64) 0, events[next].at - pos));
                ++next;
            }
            juce::AudioBuffer<float> view (buffer.getArrayOfWritePointers(), outs, n);
            api->processBlock (view, midi);
            writer->writeFromAudioSampleBuffer (view, 0, n);
        }
        writer.reset();
        api->releaseResources();
        api.reset();
        r.setProperty ("file", dest.getFullPathName());
        r.setProperty ("events", (int) events.size());
    }

    /** Message thread: the tap's new samples, or none. */
    int readTap (juce::HeapBlock<float>& out, int maxSamples)
    {
        if (tapChannel < 0) return 0;
        auto it = owners.find (inputId (tapChannel));
        if (it == owners.end() || it->second.stage == nullptr) return 0;
        out.realloc ((size_t) maxSamples);
        return it->second.stage->readTap (out.get(), maxSamples);
    }

    /** Every track an export should contain: not the guide, the click or the
        input track (ids starting "__"), which Strata never exports. */
    juce::Array<te::Track*> exportTracks()
    {
        juce::Array<te::Track*> out;
        for (auto& [id, o] : owners)
            if (! id.startsWith ("__") && o.track != nullptr)
                out.add (o.track.get());
        return out;
    }

    te::AudioTrack* trackFor (const juce::String& id)
    {
        auto it = owners.find (id);
        return it == owners.end() ? nullptr : it->second.track.get();
    }

    void collectGarbage()
    {
        for (auto& [id, o] : owners)
            if (o.stage != nullptr) o.stage->collectGarbage();
        if (master != nullptr) master->collectGarbage();
    }

private:
    [[noreturn]] static void fail (const juce::String& m) { throw std::runtime_error (m.toStdString()); }

    void need()
    {
        if (edit == nullptr) reset();
    }

    Owner& ownerFor (const juce::String& id)
    {
        auto it = owners.find (id);
        if (it == owners.end()) fail ("unknown owner " + id);
        return it->second;
    }

    void addOwner (const var& msg, juce::DynamicObject& r)
    {
        need();
        const auto id = msg["id"].toString();
        if (id.isEmpty() || id == "master") fail ("owner needs an id other than master");
        if (owners.count (id) != 0) { r.setProperty ("existed", true); return; }

        auto track = edit->insertNewAudioTrack (te::TrackInsertPoint (nullptr, te::getAllTracks (*edit).getLast()), nullptr, true);
        if (track == nullptr) fail ("could not add a track");
        track->setName (msg["name"].toString().isNotEmpty() ? msg["name"].toString() : id);

        // Tracktion's own fader stays at unity: gain and pan live in the stage, with
        // Strata's pan laws. Disabling it rather than removing keeps the meter last.
        if (auto vp = track->getVolumePlugin())
        {
            vp->setVolumeDb (0.0f);
            vp->setPan (0.0f);
            vp->setPanLaw (te::PanLawLinear);
            vp->setEnabled (false);
        }

        Owner o;
        o.id = id;
        o.kind = msg["kind"].toString() == "bus" ? "bus" : "track";
        o.track = track;
        if (auto p = edit->getPluginCache().createNewPlugin (StrataStagePlugin::xmlTypeName, {}))
        {
            track->pluginList.insertPlugin (p, 0, nullptr);
            o.stage = dynamic_cast<StrataStagePlugin*> (p.get());
            if (o.stage != nullptr)
                o.stage->setMode (o.kind == "bus" ? StrataStagePlugin::Mode::bus : StrataStagePlugin::Mode::track);
        }
        if (o.kind == "track" && (bool) msg.getProperty ("split", false) && o.stage != nullptr)
        {
            if (auto p = edit->getPluginCache().createNewPlugin (StrataStagePlugin::xmlTypeName, {}))
            {
                track->pluginList.insertPlugin (p, 1, nullptr);
                o.fader = dynamic_cast<StrataStagePlugin*> (p.get());
                if (o.fader != nullptr)
                {
                    o.fader->setMode (StrataStagePlugin::Mode::track);
                    o.stage->setChainOnly (true);
                }
            }
        }
        if (o.kind == "bus" && ! id.startsWith ("__"))
        {
            // Its aux return, ahead of its effects: what parts send to it joins what
            // is routed into it. Tracktion lines the paths up (delay compensation).
            o.auxBus = nextAuxBus++;
            if (auto p = edit->getPluginCache().createNewPlugin (te::AuxReturnPlugin::xmlTypeName, {}))
            {
                if (auto* ret = dynamic_cast<te::AuxReturnPlugin*> (p.get()))
                    ret->busNumber = o.auxBus;
                track->pluginList.insertPlugin (p, 0, nullptr);
            }
        }
        o.meter = std::make_unique<te::LevelMeasurer::Client>();
        if (auto* lm = track->getLevelMeterPlugin()) lm->measurer.addClient (*o.meter);
        owners.emplace (id, std::move (o));
        lastGain[id] = 1.0f;
        lastPan[id] = 0.0f;
        dirty = true;
    }

    void removeOwner (const juce::String& id)
    {
        auto it = owners.find (id);
        if (it == owners.end()) return;
        if (it->second.liveTrack != nullptr)
        {
            it->second.liveInstrument = nullptr;
            edit->deleteTrack (it->second.liveTrack.get());
            it->second.liveTrack = nullptr;
        }
        // Anything routed into a removed bus goes to the master; sends to it go.
        const int bus = it->second.auxBus;
        for (auto& [oid, o] : owners)
        {
            if (o.output == id) { o.output = "master"; o.track->getOutput().setOutputToDefaultDevice (false); }
            if (bus >= 0)
                for (auto* p : o.track->pluginList.getPlugins())
                    if (auto* s = dynamic_cast<te::AuxSendPlugin*> (p); s != nullptr && s->getBusNumber() == bus)
                    {
                        p->deleteFromParent();
                        o.sends = {};
                    }
        }
        for (auto& [oid, o] : owners)
            if (o.keyedBy == id && o.stage != nullptr)
            {
                o.stage->setSidechainSourceID ({});
                o.stage->setKeyed (false);
                o.stage->setKeyAlign (0, 0);
                        o.keyedBy = {};
            }
        if (auto k = keyTracks.find (id); k != keyTracks.end())
        {
            if (k->second.track != nullptr) edit->deleteTrack (k->second.track.get());
            keyTracks.erase (k);
        }
        if (auto* lm = it->second.track->getLevelMeterPlugin()) lm->measurer.removeClient (*it->second.meter);
        edit->deleteTrack (it->second.track.get());
        owners.erase (it);
        dirty = true;
    }

    void setOwner (const var& msg, juce::DynamicObject&)
    {
        auto& o = ownerFor (msg["id"].toString());
        if (msg.hasProperty ("gain") || msg.hasProperty ("pan"))
        {
            const float g = msg.hasProperty ("gain") ? (float) (double) msg["gain"] : lastGain[o.id];
            const float p = msg.hasProperty ("pan") ? (float) (double) msg["pan"] : lastPan[o.id];
            lastGain[o.id] = g; lastPan[o.id] = p;
            if (auto* gs = o.gainStage()) gs->setGainPan (g, p);
        }
        if (msg.hasProperty ("mute"))  o.track->setMute ((bool) msg["mute"]);
        if (msg.hasProperty ("mono_sum") && o.stage != nullptr) o.stage->setMonoSum ((bool) msg["mono_sum"]);
        if (msg.hasProperty ("name"))  o.track->setName (msg["name"].toString());
        if (msg.hasProperty ("output"))
        {
            const auto out = msg["output"].toString();
            if (out != o.output)
            {
                if (out == "master" || owners.count (out) == 0)
                    o.track->getOutput().setOutputToDefaultDevice (false);
                else
                    o.track->getOutput().setOutputToTrack (owners[out].track.get());
                o.output = owners.count (out) ? out : juce::String ("master");
                dirty = true;
            }
        }
    }

    /** {"id": track, "sends": [{"bus": id, "gain": linear, "pre": bool}]}: the whole
        list each time. Pre-fader sends sit between the track's effects and fader
        stages, post-fader ones after the fader. */
    void setSends (const var& msg, juce::DynamicObject& r)
    {
        auto& o = ownerFor (msg["id"].toString());
        const auto signature = juce::JSON::toString (msg["sends"], true);
        if (signature == o.sends) return;
        if (o.fader == nullptr) fail ("sends need a split track (owner_add split)");

        std::vector<te::AuxSendPlugin*> existing;
        for (auto* p : o.track->pluginList.getPlugins())
            if (auto* s = dynamic_cast<te::AuxSendPlugin*> (p); s != nullptr && s != o.keySend)
                existing.push_back (s);
        const auto* list = msg["sends"].getArray();
        std::vector<var> wanted;
        if (list != nullptr)
            for (auto& s : *list)
            {
                auto it = owners.find (s["bus"].toString());
                if (it == owners.end() || it->second.auxBus < 0)
                    r.setProperty ("warning", "send to unknown bus " + s["bus"].toString());
                else
                    wanted.push_back (s);
            }
        auto busOf = [this] (const var& s) { return owners[s["bus"].toString()].auxBus; };
        auto isPre = [&o] (te::AuxSendPlugin* s) {
            return o.track->pluginList.indexOf (s) < o.track->pluginList.indexOf (o.fader);
        };
        // Same buses, same sides of the fader: only levels moved. Set them in place,
        // which never rebuilds the graph (a fader-style drag).
        bool same = existing.size() == wanted.size();
        for (size_t i = 0; same && i < wanted.size(); ++i)
            same = existing[i]->getBusNumber() == busOf (wanted[i])
                   && isPre (existing[i]) == (bool) wanted[i]["pre"];
        if (! same)
        {
            for (auto* s : existing) s->deleteFromParent();
            existing.clear();
            for (auto& s : wanted)
            {
                auto p = edit->getPluginCache().createNewPlugin (te::AuxSendPlugin::xmlTypeName, {});
                auto* send = dynamic_cast<te::AuxSendPlugin*> (p.get());
                if (send == nullptr) fail ("could not create an aux send");
                send->busNumber = busOf (s);
                // Pre: just before the fader stage. Post: after it, in list order.
                int at = o.track->pluginList.indexOf (o.fader);
                if (! (bool) s["pre"])
                {
                    at += 1;
                    for (auto* e : existing)
                        if (! isPre (e)) at = juce::jmax (at, o.track->pluginList.indexOf (e) + 1);
                }
                o.track->pluginList.insertPlugin (p, at, nullptr);
                existing.push_back (send);
            }
            dirty = true;
        }
        for (size_t i = 0; i < wanted.size(); ++i)
        {
            existing[i]->setGainDb (juce::Decibels::gainToDecibels ((float) (double) wanted[i]["gain"], -100.0f));
            auto& curve = existing[i]->gain->getCurve();
            curve.clear();
            if (auto* pts = wanted[i]["automation"].getArray())
                for (auto& pt : *pts)
                    if (auto* pair = pt.getArray(); pair != nullptr && pair->size() >= 2)
                        curve.addPoint (te::TimePosition::fromSeconds ((double) (*pair)[0]),
                                        te::decibelsToVolumeFaderPosition ((float) (double) (*pair)[1]), 0.0f);
        }
        o.sends = signature;
        r.setProperty ("sends", (int) wanted.size());
    }

    /** {"id": owner, "source": part id or ""}: what the sidechain-capable slots in
        this owner's chain (compressor, gate) listen to.

        The key is the source part after its effects and before its fader, as the
        Python renderer has it (render.Renderer._key_for): a pre-fader aux send at
        unity from the source into a hidden, muted "__key__<source>" track, which
        Tracktion makes a sidechain source; this owner's stage takes that track's
        channel 0 as input channel 2. A muted source keys nothing (its send is
        silenced with the part). Tracktion's delay compensation lines the key up with
        the signal it controls. */
    void setSidechain (const var& msg, juce::DynamicObject& r)
    {
        auto& o = ownerFor (msg["id"].toString());
        const auto source = msg["source"].toString();
        if (source == o.keyedBy) return;
        if (o.stage == nullptr) fail ("no stage for " + o.id);
        o.keyedBy = {};
        o.stage->setSidechainSourceID ({});
        for (int i = o.stage->getNumWires(); --i >= 0;)
            if (auto* w = o.stage->getWire (i))
                o.stage->breakConnection (w->sourceChannelIndex, w->destChannelIndex);
        o.stage->setKeyed (false);
        o.stage->setKeyAlign (0, 0);
        dirty = true;
        if (source.isEmpty()) return;

        auto it = owners.find (source);
        if (it == owners.end() || it->second.fader == nullptr || source == o.id)
        {
            r.setProperty ("warning", "no part " + source + " to key from");
            return;
        }
        auto& key = keyTrackFor (it->second);
        o.stage->setSidechainSourceID (key->itemID);
        for (int ch = 0; ch < 4; ++ch)
            o.stage->makeConnection (ch, ch, nullptr);       // 0-1: own track, 2-3: the key
        o.stage->setKeyed (true);
        o.keyedBy = source;
        r.setProperty ("key_track", key->getName());
        alignKeys();
    }

    /** Line every sidechain key up with the signal it controls.

        Tracktion delay-compensates audio paths but not a sidechain input, so the
        latency on each side is worked out here from the routing:

            total(x)  = input(x) + x's stage latency (chain + any signal delay)
            input(track) = 0;  input(bus) = max total() of what is routed or sent in
            key(x)    = total(source)      (the key send sits after the chain)

        and a keyed stage delays its signal by key - input, or its key by the
        opposite. Stages are prepared at `rate` first so every chain's latency is
        known. Runs before play and render and on any key or latency change. */
public:
    void alignKeys (double rate = 0.0, int block = 0)
    {
        if (edit == nullptr) return;
        if (rate <= 0.0)
        {
            auto& dm = engine.getDeviceManager();
            rate = dm.getSampleRate() > 0 ? dm.getSampleRate() : 48000.0;
            block = dm.getBlockSize() > 0 ? dm.getBlockSize() : 512;
        }
        bool anyKeyed = false;
        for (auto& [oid, o] : owners)
        {
            for (auto* st : { o.stage, o.fader })
                if (st != nullptr && st->preparedRate() != rate)
                    st->prepareFor (rate, juce::jmax (block, 32));
            anyKeyed = anyKeyed || o.keyedBy.isNotEmpty();
        }
        if (! anyKeyed)
        {
            for (auto& [oid, o] : owners)
                if (o.stage != nullptr && (o.stage->keyDelaySamples() || o.stage->keyLagSamples()))
                    o.stage->setKeyAlign (0, 0);
            return;
        }

        // Who feeds each bus: routed outputs and aux sends (not key sends).
        std::map<juce::String, std::vector<juce::String>> feeds;
        std::map<int, juce::String> busByAux;
        for (auto& [oid, o] : owners)
            if (o.auxBus >= 0) busByAux[o.auxBus] = oid;
        for (auto& [oid, o] : owners)
        {
            if (o.output != "master" && owners.count (o.output)) feeds[o.output].push_back (oid);
            if (o.track != nullptr)
                for (auto* p : o.track->pluginList.getPlugins())
                    if (auto* send = dynamic_cast<te::AuxSendPlugin*> (p); send != nullptr && send != o.keySend)
                        if (auto b = busByAux.find (send->getBusNumber()); b != busByAux.end())
                            feeds[b->second].push_back (oid);
        }

        std::map<juce::String, int> signal, key;
        for (auto& [oid, o] : owners) { signal[oid] = 0; key[oid] = 0; }
        std::function<int (const juce::String&, int)> input, total;
        total = [&] (const juce::String& id, int depth) -> int {
            auto& o = owners[id];
            const int own = o.stage != nullptr ? o.stage->chainLatencySamples() : 0;
            return input (id, depth) + own + signal[id];
        };
        input = [&] (const juce::String& id, int depth) -> int {
            if (depth > 32) return 0;                   // a routing loop: give up quietly
            int most = 0;
            if (auto f = feeds.find (id); f != feeds.end())
                for (auto& src : f->second)
                    most = juce::jmax (most, total (src, depth + 1));
            return most;
        };
        for (int pass = 0; pass < 8; ++pass)
        {
            bool moved = false;
            for (auto& [oid, o] : owners)
            {
                if (o.keyedBy.isEmpty() || owners.count (o.keyedBy) == 0) continue;
                const int d = total (o.keyedBy, 0) - input (oid, 0);
                const int s = juce::jmax (0, d), k = juce::jmax (0, -d);
                if (s != signal[oid] || k != key[oid]) { signal[oid] = s; key[oid] = k; moved = true; }
            }
            if (! moved) break;
        }
        bool changed = false;
        for (auto& [oid, o] : owners)
            if (o.stage != nullptr
                && (o.stage->keyDelaySamples() != signal[oid] || o.stage->keyLagSamples() != key[oid]))
            {
                o.stage->setKeyAlign (signal[oid], key[oid]);
                changed = true;
            }
        if (changed)
        {
            if (edit->getTransport().isPlaying()) edit->restartPlayback();
            dirty = true;
        }
    }

    /** The hidden key track for a part, made on first use. */
    te::AudioTrack::Ptr& keyTrackFor (Owner& src)
    {
        auto& key = keyTracks[src.id];
        if (key.track != nullptr) return key.track;
        key.bus = nextAuxBus++;
        key.track = edit->insertNewAudioTrack (te::TrackInsertPoint (nullptr, te::getAllTracks (*edit).getLast()), nullptr, true);
        if (key.track == nullptr) fail ("could not add a key track");
        key.track->setName ("__key__" + src.id);
        if (auto vp = key.track->getVolumePlugin()) vp->setEnabled (false);
        if (auto p = edit->getPluginCache().createNewPlugin (te::AuxReturnPlugin::xmlTypeName, {}))
        {
            if (auto* ret = dynamic_cast<te::AuxReturnPlugin*> (p.get())) ret->busNumber = key.bus;
            key.track->pluginList.insertPlugin (p, 0, nullptr);
        }
        // Never heard: a muted track still feeds its sidechain send (that sits
        // before Tracktion's muting) and its aux return ignores the mute.
        key.track->setMute (true);
        if (auto p = edit->getPluginCache().createNewPlugin (te::AuxSendPlugin::xmlTypeName, {}))
        {
            if (auto* send = dynamic_cast<te::AuxSendPlugin*> (p.get()))
            {
                send->busNumber = key.bus;
                send->setGainDb (0.0f);
                src.track->pluginList.insertPlugin (p, src.track->pluginList.indexOf (src.fader), nullptr);
                src.keySend = send;
            }
        }
        dirty = true;
        return key.track;
    }

    void setStem (const var& msg, juce::DynamicObject& r)
    {
        auto& o = ownerFor (msg["id"].toString());
        const auto file = msg["file"].toString();
        if (file == o.stem) return;

        // Played by the owner's stem plugin, crossfaded on replacement (see
        // StrataStem.h: a swapped clip popped on 5 swaps in 6). A file the plugin
        // cannot map at the device's rate falls back to a wave clip.
        if (auto* player = stemPlayer (o))
        {
            const double rate = engine.getDeviceManager().getSampleRate() > 0
                                  ? engine.getDeviceManager().getSampleRate() : 48000.0;
            const double start = (double) msg.getProperty ("start", 0.0);
            if (player->setStem (file.isEmpty() ? juce::File() : juce::File (file), start, rate))
            {
                auto old = o.track->getClips();
                for (int i = old.size(); --i >= 0;)
                    if (dynamic_cast<te::MidiClip*> (old.getUnchecked (i)) == nullptr)
                    {
                        old.getUnchecked (i)->removeFromParent();
                        dirty = true;
                    }
                o.stem = file;
                if (file.isNotEmpty())
                {
                    te::AudioFile af (engine, juce::File (file));
                    r.setProperty ("length_s", af.getLength());
                    r.setProperty ("channels", af.getNumChannels());
                    r.setProperty ("stem_rate", af.getSampleRate());
                    r.setProperty ("player", "plugin");
                }
                return;
            }
            player->setStem ({}, 0.0, rate);          // silent: the clip below plays it
        }

        if (file.isNotEmpty() && edit != nullptr && edit->getTransport().isPlaying())
            prewarm (o, juce::File (file), (double) msg.getProperty ("start", 0.0));
        auto clips = o.track->getClips();
        for (int i = clips.size(); --i >= 0;)
            if (dynamic_cast<te::MidiClip*> (clips.getUnchecked (i)) == nullptr)   // a live track's notes stay
                clips.getUnchecked (i)->removeFromParent();
        o.stem = file;
        dirty = true;
        if (file.isEmpty()) return;

        juce::File f (file);
        te::AudioFile af (engine, f);
        if (! af.isValid()) fail ("cannot read stem " + file);
        const double start = (double) msg.getProperty ("start", 0.0);
        // Tracktion's clip reader delivers audio this many source samples late
        // (measured against the Python renderer: -152 dB residual once aligned).
        // Starting the clip that far into its file cancels it.
        const double lead = readerLatencySamples / juce::jmax (1.0, af.getSampleRate());
        te::ClipPosition pos { te::TimeRange (te::TimePosition::fromSeconds (start), te::TimeDuration::fromSeconds (af.getLength() - lead)),
                               te::TimeDuration::fromSeconds (lead) };
        auto clip = o.track->insertWaveClip (f.getFileNameWithoutExtension(), f, pos, false);
        if (clip == nullptr) fail ("insert failed for " + file);
        // A stem is the finished part: no fades, no auto-crossfades, unity gain.
        clip->setFadeIn ({});
        clip->setFadeOut ({});
        clip->setGainDB (0.0f);
        r.setProperty ("length_s", af.getLength());
        r.setProperty ("channels", af.getNumChannels());
        r.setProperty ("stem_rate", af.getSampleRate());
    }

    /** {"id", "volume": [[sec, dB], ...], "pan": [[sec, pos], ...]} -- empty lists clear. */
    void setAutomation (const var& msg)
    {
        auto& o = ownerFor (msg["id"].toString());
        auto a = std::make_unique<Automation>();
        auto read = [] (const var& pts, std::vector<double>& x, std::vector<double>& v)
        {
            if (auto* arr = pts.getArray())
                for (auto& pt : *arr)
                    if (auto* pair = pt.getArray(); pair != nullptr && pair->size() >= 2)
                    {
                        x.push_back ((double) (*pair)[0]);
                        v.push_back ((double) (*pair)[1]);
                    }
        };
        read (msg["volume"], a->volX, a->volV);
        read (msg["pan"], a->panX, a->panV);
        if (auto* gs = o.gainStage())
            gs->setAutomation (a->volX.empty() && a->panX.empty() ? nullptr : std::move (a));
        // Effect and plug-in parameters: [{"slot", "key", "index", "points"}], on the chain stage.
        auto pa = std::make_unique<ParamAutomation>();
        if (auto* lanes = msg["params"].getArray())
            for (auto& l : *lanes)
            {
                ParamLane lane;
                lane.slot = l["slot"].toString();
                lane.key = l["key"].toString();
                lane.index = (int) l.getProperty ("index", -1);
                read (l["points"], lane.x, lane.v);
                if (! lane.x.empty()) pa->lanes.push_back (std::move (lane));
            }
        if (o.stage != nullptr)
            o.stage->setParamAutomation (pa->lanes.empty() ? nullptr : std::move (pa));
    }

    /** The owner's stem player, first on its track (made on first use). */
    StrataStemPlugin* stemPlayer (Owner& o)
    {
        if (o.track == nullptr || edit == nullptr) return nullptr;
        for (auto* p : o.track->pluginList.getPlugins())
            if (auto* s = dynamic_cast<StrataStemPlugin*> (p)) return s;
        auto plugin = edit->getPluginCache().createNewPlugin (StrataStemPlugin::xmlTypeName, {});
        o.track->pluginList.insertPlugin (plugin, 0, nullptr);
        dirty = true;
        return dynamic_cast<StrataStemPlugin*> (plugin.get());
    }

    /** Swapping a playing part's stem: Tracktion reads clips through a memory-mapped
        cache, and blocks it hasn't mapped yet come back as silence -- measured as
        whole blocks of dropout in 2 of 5 live swaps. So map the new file around the
        playhead first (about a second, waiting at most ~300 ms) and keep the reader
        alive until the next swap, so its read point stays mapped. */
    void prewarm (Owner& o, const juce::File& f, double clipStart)
    {
        te::AudioFile af (engine, f);
        if (! af.isValid()) return;
        auto reader = engine.getAudioFileManager().cache.createReader (af);
        if (reader == nullptr) return;
        const double rate = af.getSampleRate();
        const double fileSec = edit->getTransport().getPosition().inSeconds() - clipStart
                               + readerLatencySamples / juce::jmax (1.0, rate);
        reader->setReadPosition ((te::SampleCount) (juce::jmax (0.0, fileSec) * rate));
        const int ch = juce::jmax (1, af.getNumChannels());
        const auto set = juce::AudioChannelSet::canonicalChannelSet (ch);
        juce::AudioBuffer<float> scratch (ch, 4096);
        const auto deadline = juce::Time::getMillisecondCounter() + 300;
        for (int done = 0; done < (int) rate && juce::Time::getMillisecondCounter() < deadline; done += 4096)
            reader->readSamples (4096, scratch, set, 0, set, 100);
        o.warm = reader;
    }

    void setChain (const var& msg, juce::DynamicObject& r)
    {
        const auto id = msg["id"].toString();
        StrataStagePlugin* stage = nullptr;
        if (id == "master") { need(); stage = master; }
        else stage = ownerFor (id).stage;
        if (stage == nullptr) fail ("no stage for " + id);

        const auto chain = msg["chain"];
        if (! (bool) msg["rebuild"])
            if (auto* current = stage->currentChain())
                if (current->update (chain))
                {
                    r.setProperty ("rebuilt", false);
                    return;
                }

        juce::String error;
        auto built = makeChainProcessor (chain, error);
        if (built == nullptr) fail ("chain could not be built: " + error);
        const auto slotErrors = built->errors();
        const int before = stage->getLatencySamples();
        stage->setChain (std::move (built));
        r.setProperty ("rebuilt", true);
        r.setProperty ("latency", stage->getLatencySamples());
        if (stage->getLatencySamples() != before && edit != nullptr)
        {
            // A new latency means new delay compensation for every path.
            edit->restartPlayback();
            dirty = true;
            alignKeys();                      // and new key delays for what it keys
        }
        if (error.isNotEmpty() || slotErrors.isNotEmpty())
            r.setProperty ("warning", (error + " " + slotErrors).trim());
    }

    void describe (juce::DynamicObject& r)
    {
        juce::Array<var> list;
        for (auto& [id, o] : owners)
        {
            auto d = new juce::DynamicObject();
            d->setProperty ("id", id);
            d->setProperty ("kind", o.kind);
            d->setProperty ("output", o.output);
            d->setProperty ("stem", o.stem);
            d->setProperty ("mute", o.track->isMuted (false));
            d->setProperty ("clips", o.track->getClips().size());
            list.add (var (d));
        }
        r.setProperty ("owners", list);
        r.setProperty ("length_s", edit != nullptr ? edit->getLength().inSeconds() : 0.0);
    }

    te::Engine& engine;
    std::unique_ptr<te::Edit> edit;
    std::map<juce::String, Owner> owners;
    std::map<juce::String, float> lastGain, lastPan;
    int nextAuxBus = 0;
    struct WindowEntry
    {
        std::unique_ptr<juce::AudioPluginInstance> parked;   // null: the window is over the live instrument
        std::unique_ptr<TouchListener> touch;                // the knob last moved in the window
        std::unique_ptr<PluginWindow> window;                // declared last: goes first
        juce::AudioPluginInstance* api = nullptr;
        juce::String track, title;
        juce::int64 owner = 0;

        ~WindowEntry()
        {
            window.reset();                                  // the editor before anything it shows
            if (api != nullptr && touch != nullptr) api->removeListener (touch.get());
        }
        WindowEntry() = default;
        WindowEntry (WindowEntry&&) = delete;
    };
    std::map<juce::String, WindowEntry> windows;             // plug-in instance id -> its window
    std::vector<PendingState> pendingStates;
    juce::String midiInstance, midiPluginPath, midiAppliedState;
    te::MPESourceID auditionSource = te::createUniqueMPESourceID();
    var lastMidiTarget;                 // the last midi_target message, to rebind on hot-plug
    juce::String lastMidiSignature;
    struct KeyTrack { te::AudioTrack::Ptr track; int bus = -1; };
    std::map<juce::String, KeyTrack> keyTracks;           // source part id -> its key track
    StrataStagePlugin* master = nullptr;
    bool dirty = false;
    std::vector<int> recordChannels;
    juce::String midiOwner, midiInstrument;
    bool midiArmed = false;
    struct Capture { int channel; juce::File file; std::unique_ptr<juce::AudioFormatWriter::ThreadedWriter> writer; };
    std::vector<Capture> captures;
    juce::TimeSliceThread writerThread { "strata capture" };
    int tapChannel = -1;
    double recordStartSec = 0.0;
    static constexpr double readerLatencySamples = 2.0;
};
