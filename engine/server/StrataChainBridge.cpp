/*
    ChainProcessor backed by strata::fx::StrataChain (engine/fx), the C++ port of
    acapella/fx with offline parity against the Python chain (engine/fx/PARITY.md).
*/
#include "StrataStage.h"
#include "StrataFx.h"

namespace
{
    struct StrataChainProcessor final : ChainProcessor
    {
        std::unique_ptr<strata::fx::StrataChain> chain;
        juce::var spec;

        void prepare (double sampleRate, int maxBlockSize, int numChannels) override
        {
            chain->prepare (sampleRate, maxBlockSize, numChannels);
        }

        void process (juce::AudioBuffer<float>& buffer, int, int numSamples) noexcept override
        {
            chain->process (buffer, numSamples);     // touches only its prepared channel count
        }

        void processKeyed (juce::AudioBuffer<float>& buffer, int, int numSamples,
                           const juce::AudioBuffer<float>* key) noexcept override
        {
            chain->process (buffer, numSamples, key);   // keyed slots listen to `key`
        }

        bool update (const juce::var& newChain) override
        {
            if (strata::fx::StrataChain::compare (spec, newChain) == strata::fx::StrataChain::Change::structural)
                return false;
            chain->applyRealtimeChanges (newChain);
            spec = newChain;
            return true;
        }

        juce::String errors() const override        { return chain->getErrors().joinIntoString ("; "); }
        void reset() override                        { chain->reset(); }
        void setSlotParam (const juce::String& slotId, const juce::String& key, double value) noexcept override
        {
            chain->setSlotParam (slotId, key, juce::var (value));
        }
        juce::AudioPluginInstance* pluginFor (const juce::String& slotId) const override
        {
            return chain->getPluginInstance (slotId);
        }
        int latencySamples() const override         { return chain->getLatencySamples(); }
    };
}

std::unique_ptr<ChainProcessor> makeStrataChain (const juce::var& chain, juce::String& error)
{
    auto p = std::make_unique<StrataChainProcessor>();
    p->chain = strata::fx::StrataChain::fromVar (chain);
    p->spec = chain;
    if (p->chain == nullptr) { error = "chain could not be built"; return nullptr; }
    return p;
}
