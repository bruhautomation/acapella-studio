// StrataFx -- a JUCE-only re-implementation of Strata's built-in effect chain
// (acapella/fx/builtins.py, eq.py, chain.py), meant to sound the same as the
// Python/pedalboard renderer so that a real-time engine can run the chains.
//
// Threading model
//   * StrataChain::fromVar / prepare / reset / destructor: NOT real-time (they
//     allocate, may instantiate VST3s, may load impulse responses). Call them from
//     a non-audio thread while audio is not running through this object.
//   * StrataChain::process: real-time safe for the built-in effects (no locks, no
//     allocation). See the notes on pitch_shift and VST3 slots in PARITY.md. The optional
//     sidechain buffer is only read.
//   * setSlotParam / setSlotEnabled / setSlotWet / setBypassed / setInputGainDb /
//     setOutputGainDb / applyRealtimeChanges: any (non-audio) thread, concurrently
//     with process(). Values are published through atomics and picked up at the
//     start of the next block.
//
// Channel model: the chain keeps the channel count it was prepared with, like
// pedalboard (track chains run mono, bus/master chains stereo).
#pragma once

#include <juce_core/juce_core.h>
#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_dsp/juce_dsp.h>

#ifndef STRATA_FX_VST3
 #define STRATA_FX_VST3 0
#endif

#if STRATA_FX_VST3
 #include <juce_audio_processors/juce_audio_processors.h>
#endif

#include <atomic>
#include <memory>
#include <vector>

namespace strata::fx
{

//==============================================================================
/** One parameter of a built-in effect, mirroring acapella.fx.builtins.ParamSpec. */
struct ParamSpec
{
    juce::String key;
    double minimum = 0.0, maximum = 0.0, defaultValue = 0.0;
    juce::StringArray choices;          ///< non-empty: a choice parameter, stored as the index of the choice
    bool isText = false;                ///< a text (file path) parameter; numeric fields unused
    juce::String defaultText;
    /** false: changing it needs the slot rebuilt (StrataChain::compare reports "structural"). */
    bool realtime = true;

    bool isChoice() const noexcept { return ! choices.isEmpty(); }

    /** ParamSpec.clamp() for numeric and choice parameters. Choices return their index. */
    double clampToStored (const juce::var& value) const;
    /** The stored value turned back into what Python would hold (choice string / number). */
    juce::var storedToVar (double stored) const;
};

/** The parameter table of a built-in effect key, or nullptr for an unknown key. */
const std::vector<ParamSpec>* findEffectParams (const juce::String& effectKey);
/** Every built-in effect key, in registry order. */
juce::StringArray getBuiltinEffectKeys();

//==============================================================================
/** One built-in effect (a slot's processor). */
class StrataEffect
{
public:
    /** nullptr for an unknown key. */
    static std::unique_ptr<StrataEffect> create (const juce::String& effectKey);
    virtual ~StrataEffect();

    const juce::String& getKey() const noexcept                 { return key; }
    const std::vector<ParamSpec>& getParamSpecs() const noexcept { return specs; }
    int getParamIndex (const juce::String& paramKey) const noexcept;

    /** Not real-time. Applies the current parameters before preparing the DSP, as pedalboard does. */
    void prepare (double sampleRate, int maximumBlockSize, int numChannels);
    /** Clears all internal state (delay lines, envelopes, filter memories). */
    void reset();

    /** Sets one parameter (clamped like ParamSpec.clamp). Safe from any non-audio thread while
        process() runs; numeric values are applied at the start of the next block. Text parameters
        (the convolution IR path) load the file on the calling thread. Returns false for an unknown key. */
    bool setParam (const juce::String& paramKey, const juce::var& value);
    /** Sets every key present in a {key: value} object; unknown keys are ignored. */
    void setParams (const juce::var& paramsObject);
    juce::var getParam (const juce::String& paramKey) const;

    /** Real-time safe. Processes the first numSamples of the first prepared-numChannels channels in place.

        sidechain (read only; may be nullptr): the key signal for effects that take one (compressor,
        gate -- see acceptsSidechain()), samples [sidechainStart, sidechainStart + numSamples) of it.
        It keys the envelope while the gain is applied to buffer. A key with as many channels as the
        effect keys channel by channel, a mono key keys every channel, any other channel count is
        averaged to mono. Effects without a sidechain input ignore it; nullptr = keyed by the input,
        exactly as without this argument. */
    void process (juce::AudioBuffer<float>& buffer, int numSamples,
                  const juce::AudioBuffer<float>* sidechain = nullptr, int sidechainStart = 0) noexcept;

    /** true for effects with a sidechain input (compressor, gate). */
    virtual bool acceptsSidechain() const noexcept { return false; }
    /** acceptsSidechain() and the slot's "sidechain" parameter is non-empty. Real-time safe. */
    bool wantsSidechain() const noexcept { return acceptsSidechain() && sidechainRequested.load (std::memory_order_relaxed); }

    /** Samples of delay this effect introduces (constant between prepare() calls). */
    virtual int getLatencySamples() const noexcept { return 0; }
    /** false: the effect cannot run (e.g. convolution without a readable IR) -- treat the slot as bypassed. */
    bool isActive() const noexcept { return active.load (std::memory_order_acquire); }
    juce::String getError() const;
    /** true where the C++ version is a different algorithm from Python's (pitch_shift). */
    virtual bool isApproximate() const noexcept { return false; }

protected:
    StrataEffect (const juce::String& effectKey, const std::vector<ParamSpec>& paramSpecs);

    /** The parameter snapshot for this block (numeric / choice index). */
    double param (int index) const noexcept { return snapshot[(size_t) index]; }
    juce::String textParam (int index) const;

    /** Push the snapshot into the DSP. initial == true: called before prepareDsp(). */
    virtual void paramsChanged (bool initial) = 0;
    virtual void prepareDsp (const juce::dsp::ProcessSpec& spec) = 0;
    virtual void resetDsp() = 0;
    virtual void processDsp (juce::dsp::AudioBlock<float>& block) noexcept = 0;
    /** The block keyed by `key` (keyChannels channel pointers, aligned with the block's first sample).
        Default: ignore the key. */
    virtual void processDspSidechain (juce::dsp::AudioBlock<float>& block, const float* const* /*key*/, int /*keyChannels*/) noexcept
    {
        processDsp (block);
    }
    /** Called on the setter's thread when a text parameter changes. */
    virtual void textParamChanged (int /*index*/) {}

    void setError (const juce::String& message);

    juce::dsp::ProcessSpec spec { 44100.0, 512, 1 };
    bool prepared = false;
    std::atomic<bool> active { true };
    std::atomic<bool> sidechainRequested { false };

private:
    juce::String key;
    std::vector<ParamSpec> specs;
    std::unique_ptr<std::atomic<double>[]> values;
    std::vector<double> snapshot;
    std::atomic<juce::uint32> version { 1 };
    juce::uint32 appliedVersion = 0;
    juce::StringArray textValues;
    mutable juce::CriticalSection textLock;   // never taken on the audio thread
    juce::String error;
    mutable juce::CriticalSection errorLock;  // never taken on the audio thread

    void takeSnapshot() noexcept;

    JUCE_DECLARE_NON_COPYABLE (StrataEffect)
};

//==============================================================================
/** A compiled FX chain with the semantics of acapella.fx.chain.ChainRuntime.process.

    Built from a juce::var of the form
      {"bypassed":bool,"input_gain_db":f,"output_gain_db":f,
       "slots":[{"id":str,"kind":"builtin"|"vst3","name":key,"enabled":bool,"wet":f,
                 "params":{...},"plugin_path":str,"plugin_state":base64}]}

    Latency: slots that delay the signal (brickwall, pitch_shift, VST3 with latency) are
    compensated inside the chain for the wet/dry blend, and a disabled or bypassed slot is
    replaced by a pure delay of the same length, so getLatencySamples() stays constant
    between prepare() calls. The host should apply plugin-delay compensation with it.
*/
class StrataChain
{
public:
    enum class Change
    {
        none,        ///< identical
        realtime,    ///< only values that applyRealtimeChanges() can apply live differ
        structural   ///< slots added/removed/reordered/retyped, VST3 path/state, or a non-realtime param: rebuild
    };

    struct SlotInfo
    {
        juce::String id, kind, name, error;
        bool enabled = true, active = false;
        float wet = 1.0f;
        int latencySamples = 0;
    };

    /** Not real-time. Never returns nullptr; problems are recorded as slot errors (slot bypassed). */
    static std::unique_ptr<StrataChain> fromVar (const juce::var& chain);
    static std::unique_ptr<StrataChain> fromJson (const juce::String& json);
    ~StrataChain();

    /** Not real-time. */
    void prepare (double sampleRate, int maximumBlockSize, int numChannels);
    /** Not real-time (cheap, but touches every effect). */
    void reset();
    /** Real-time safe (for builtin effects). Longer blocks than maximumBlockSize are split.

        sidechain (optional, read only, never resized or written): the key for the slots whose effect
        takes one (compressor, gate) *and* whose "sidechain" parameter is non-empty; all other slots
        ignore it, and those slots run unkeyed (keyed by their own input) when it is nullptr. It must
        hold at least numSamples samples (otherwise it is ignored); its channel count may differ from
        the chain's (mono keys every channel). It is not delayed for the latency of earlier slots,
        and the chain's input gain is not applied to it. */
    void process (juce::AudioBuffer<float>& buffer, int numSamples,
                  const juce::AudioBuffer<float>* sidechain = nullptr) noexcept;

    bool setSlotParam (const juce::String& slotId, const juce::String& paramKey, const juce::var& value);
    /** The hosted VST3 in that slot (for its parameters: MIDI-learned knobs), or nullptr. */
    juce::AudioPluginInstance* getPluginInstance (const juce::String& slotId) const noexcept;
    bool setSlotEnabled (const juce::String& slotId, bool enabled);
    bool setSlotWet (const juce::String& slotId, float wet);
    void setBypassed (bool shouldBeBypassed) noexcept;
    void setInputGainDb (float db) noexcept;
    void setOutputGainDb (float db) noexcept;

    /** Total delay of the chain in samples (constant between prepare() calls). */
    int getLatencySamples() const noexcept { return totalLatency; }
    int getNumSlots() const noexcept;
    SlotInfo getSlotInfo (int index) const;
    juce::StringArray getErrors() const;

    /** The JSON this chain was built from, normalised (sorted keys). */
    const juce::String& getFingerprint() const noexcept           { return fingerprintFull; }
    const juce::String& getStructuralFingerprint() const noexcept { return fingerprintStructural; }

    /** Like chain._fingerprint: changes whenever anything about the chain changes. */
    static juce::String fingerprint (const juce::var& chain);
    /** Changes only when the chain must be rebuilt (see Change::structural). */
    static juce::String structuralFingerprint (const juce::var& chain);
    static Change compare (const juce::var& oldChain, const juce::var& newChain);

    /** Applies a Change::realtime difference in place (params, enabled, wet, gains, bypass).
        Any non-audio thread. Returns false (and changes nothing) if the change is structural. */
    bool applyRealtimeChanges (const juce::var& newChain);

    struct Slot;

private:
    StrataChain();
    Slot* findSlot (const juce::String& slotId) const noexcept;
    void processBlock (juce::AudioBuffer<float>& buffer, int numSamples,
                       const juce::AudioBuffer<float>* sidechain, int sidechainStart) noexcept;

    std::vector<std::unique_ptr<Slot>> slots;
    std::atomic<bool> bypassed { false };
    std::atomic<double> inputGainDb { 0.0 }, outputGainDb { 0.0 };
    juce::String fingerprintFull, fingerprintStructural;

    double sampleRate = 44100.0;
    int maxBlock = 0, numChannels = 0, totalLatency = 0;
    bool prepared = false;

    struct Ramp
    {
        float current = 1.0f, target = 1.0f, step = 0.0f;
        int remaining = 0;
    };
    Ramp inRamp, outRamp;

    JUCE_DECLARE_NON_COPYABLE (StrataChain)
};

} // namespace strata::fx
