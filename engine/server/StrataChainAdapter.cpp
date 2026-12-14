/*
    Bridges StrataStagePlugin to the C++ port of acapella/fx (engine/fx/StrataFx.*).
    Built with STRATA_HAVE_FX=1 when that library is present; otherwise chains are
    passthrough and the server says so in the error it returns.
*/
#include "StrataStage.h"

#if STRATA_HAVE_FX
 #include "../fx/StrataFx.h"
#endif

namespace
{
    struct Passthrough final : ChainProcessor
    {
        void prepare (double, int, int) override {}
        void process (juce::AudioBuffer<float>&, int, int) noexcept override {}
        bool update (const juce::var&) override { return true; }
    };
}

#if STRATA_HAVE_FX
// Defined in StrataChainBridge.cpp once the StrataChain API is final.
std::unique_ptr<ChainProcessor> makeStrataChain (const juce::var& chain, juce::String& error);
#endif

std::unique_ptr<ChainProcessor> makeChainProcessor (const juce::var& chain, juce::String& error)
{
   #if STRATA_HAVE_FX
    return makeStrataChain (chain, error);
   #else
    if (auto* slots = chain["slots"].getArray(); slots != nullptr && ! slots->isEmpty())
        error = "effects not built into this server: chain plays dry";
    return std::make_unique<Passthrough>();
   #endif
}
