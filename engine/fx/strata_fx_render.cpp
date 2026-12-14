// strata_fx_render <in.wav> <chain.json> <out.wav> [--block N] [--no-latency-comp] [--sidechain key.wav]
// strata_fx_render --selftest
//
// --sidechain: a WAV (any channel count, same sample rate) passed to StrataChain::process as the
// sidechain of every block; it keys the compressor / gate slots whose "sidechain" parameter is
// set. It is trimmed or zero-padded to the input's length (plus the compensated latency).
//
// Runs a WAV (mono or stereo) through a StrataChain in fixed-size blocks, the way a
// real-time host would, and writes a 32-bit float WAV with the same channel count.
// By default the chain's latency is compensated (the input is followed by `latency`
// samples of silence and the first `latency` output samples are dropped), so the
// output lines up with acapella.fx.chain.apply_chain. A one-line JSON summary
// (latency, slot errors) is printed to stdout.
#include "StrataFx.h"

#include <juce_audio_formats/juce_audio_formats.h>
#if STRATA_FX_VST3
 #include <juce_events/juce_events.h>
#endif

#include <iostream>
#include <thread>

namespace
{
int fail (const juce::String& message)
{
    std::cerr << "strata_fx_render: " << message << std::endl;
    return 1;
}

//==============================================================================
// --selftest: the live-update API (which the offline parity test cannot reach).
juce::var chainJson (const juce::String& text) { return juce::JSON::parse (text); }

void fillNoise (juce::AudioBuffer<float>& b, juce::Random& r, int n)
{
    for (int c = 0; c < b.getNumChannels(); ++c)
        for (int i = 0; i < n; ++i)
            b.setSample (c, i, (r.nextFloat() * 2.0f - 1.0f) * 0.5f);
}

int selfTest()
{
    using strata::fx::StrataChain;
    int failures = 0;
    auto check = [&] (bool ok, const char* what)
    {
        std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
        failures += ok ? 0 : 1;
    };

    const auto base = chainJson (R"({"bypassed":false,"input_gain_db":0,"output_gain_db":0,"slots":[
        {"id":"a","kind":"builtin","name":"compressor","enabled":true,"wet":1,"params":{"threshold_db":-18}},
        {"id":"b","kind":"builtin","name":"brickwall","enabled":true,"wet":1,"params":{"lookahead_ms":5}},
        {"id":"c","kind":"builtin","name":"reverb","enabled":true,"wet":0.5,"params":{}}]})");
    const auto paramChange = chainJson (R"({"bypassed":false,"input_gain_db":-3,"output_gain_db":0,"slots":[
        {"id":"a","kind":"builtin","name":"compressor","enabled":false,"wet":0.7,"params":{"threshold_db":-30,"ratio":5}},
        {"id":"b","kind":"builtin","name":"brickwall","enabled":true,"wet":1,"params":{"lookahead_ms":5,"ceiling_db":-4}},
        {"id":"c","kind":"builtin","name":"reverb","enabled":true,"wet":0.5,"params":{"room_size":0.9}}]})");
    const auto lookaheadChange = chainJson (R"({"bypassed":false,"input_gain_db":0,"output_gain_db":0,"slots":[
        {"id":"a","kind":"builtin","name":"compressor","enabled":true,"wet":1,"params":{"threshold_db":-18}},
        {"id":"b","kind":"builtin","name":"brickwall","enabled":true,"wet":1,"params":{"lookahead_ms":9}},
        {"id":"c","kind":"builtin","name":"reverb","enabled":true,"wet":0.5,"params":{}}]})");
    const auto reordered = chainJson (R"({"bypassed":false,"input_gain_db":0,"output_gain_db":0,"slots":[
        {"id":"b","kind":"builtin","name":"brickwall","enabled":true,"wet":1,"params":{"lookahead_ms":5}},
        {"id":"a","kind":"builtin","name":"compressor","enabled":true,"wet":1,"params":{"threshold_db":-18}},
        {"id":"c","kind":"builtin","name":"reverb","enabled":true,"wet":0.5,"params":{}}]})");
    // Same as base but with the defaults spelled out: Python's sanitise() makes them equal.
    const auto explicitDefaults = chainJson (R"({"bypassed":false,"input_gain_db":0,"output_gain_db":0,"slots":[
        {"id":"a","kind":"builtin","name":"compressor","enabled":true,"wet":1,"params":{"threshold_db":-18,"ratio":3}},
        {"id":"b","kind":"builtin","name":"brickwall","enabled":true,"wet":1,"params":{"lookahead_ms":5,"ceiling_db":-1}},
        {"id":"c","kind":"builtin","name":"reverb","enabled":true,"wet":0.5,"params":{}}]})");

    check (StrataChain::compare (base, base) == StrataChain::Change::none, "compare: identical -> none");
    check (StrataChain::compare (base, explicitDefaults) == StrataChain::Change::none, "compare: explicit defaults -> none");
    check (StrataChain::compare (base, paramChange) == StrataChain::Change::realtime, "compare: params/enabled/wet/gain -> realtime");
    check (StrataChain::compare (base, lookaheadChange) == StrataChain::Change::structural, "compare: brickwall lookahead -> structural");
    check (StrataChain::compare (base, reordered) == StrataChain::Change::structural, "compare: reorder -> structural");

    const double sr = 48000.0;
    const int block = 256, blocks = 400;
    juce::Random rng (42);
    juce::AudioBuffer<float> input (2, block * blocks);
    fillNoise (input, rng, input.getNumSamples());

    auto render = [&] (StrataChain& chain)
    {
        juce::AudioBuffer<float> out (input);
        juce::AudioBuffer<float> blk (2, block);
        for (int b = 0; b < blocks; ++b)
        {
            for (int c = 0; c < 2; ++c)
                blk.copyFrom (c, 0, out, c, b * block, block);
            chain.process (blk, block);
            for (int c = 0; c < 2; ++c)
                out.copyFrom (c, b * block, blk, c, 0, block);
        }
        return out;
    };
    auto identical = [] (const juce::AudioBuffer<float>& x, const juce::AudioBuffer<float>& y)
    {
        for (int c = 0; c < x.getNumChannels(); ++c)
            for (int i = 0; i < x.getNumSamples(); ++i)
                if (x.getSample (c, i) != y.getSample (c, i))
                    return false;
        return true;
    };

    // A chain updated in place must end up processing like a chain built from the new settings.
    auto live = StrataChain::fromVar (base);
    live->prepare (sr, block, 2);
    render (*live);
    check (! live->applyRealtimeChanges (lookaheadChange), "applyRealtimeChanges refuses a structural change");
    check (live->applyRealtimeChanges (paramChange), "applyRealtimeChanges accepts a realtime change");
    live->prepare (sr, block, 2);   // settle ramps; prepare also resets
    live->reset();
    auto fresh = StrataChain::fromVar (paramChange);
    fresh->prepare (sr, block, 2);
    check (identical (render (*live), render (*fresh)), "updated chain == chain built from the new JSON");
    check (live->getFingerprint() == StrataChain::fingerprint (paramChange), "fingerprint follows applied changes");

    // Hammer the setters from another thread while audio runs.
    auto hammered = StrataChain::fromVar (base);
    hammered->prepare (sr, block, 2);
    std::atomic<bool> stop { false };
    std::thread writer ([&]
    {
        juce::Random r (7);
        while (! stop.load())
        {
            hammered->setSlotParam ("a", "threshold_db", -60.0 * r.nextDouble());
            hammered->setSlotParam ("c", "room_size", r.nextDouble());
            hammered->setSlotWet ("c", r.nextFloat());
            hammered->setSlotEnabled ("b", r.nextBool());
            hammered->setInputGainDb ((float) (-12.0 * r.nextDouble()));
        }
    });
    const auto out = render (*hammered);
    stop = true;
    writer.join();
    bool finite = true;
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < out.getNumSamples(); ++i)
            finite = finite && std::isfinite (out.getSample (c, i)) && std::abs (out.getSample (c, i)) < 10.0f;
    check (finite, "concurrent setters while processing: output finite");
    check (hammered->getLatencySamples() == live->getLatencySamples(), "latency constant while slots toggle");

    // Pitch shift latency must not depend on the semitones.
    auto p1 = StrataChain::fromJson (R"({"slots":[{"id":"p","name":"pitch_shift","params":{"semitones":-12}}]})");
    auto p2 = StrataChain::fromJson (R"({"slots":[{"id":"p","name":"pitch_shift","params":{"semitones":7}}]})");
    p1->prepare (sr, block, 1);
    p2->prepare (sr, block, 1);
    check (p1->getLatencySamples() == p2->getLatencySamples(), "pitch_shift latency independent of semitones");

    // Sidechain.
    {
        const auto keyed = chainJson (R"({"slots":[
            {"id":"c","name":"compressor","params":{"threshold_db":-30,"ratio":8,"attack_ms":1,"release_ms":60,"sidechain":"kick"}},
            {"id":"g","name":"gate","params":{"threshold_db":-20,"ratio":10,"sidechain":"kick"}}]})");
        const auto unkeyed = chainJson (R"({"slots":[
            {"id":"c","name":"compressor","params":{"threshold_db":-30,"ratio":8,"attack_ms":1,"release_ms":60}},
            {"id":"g","name":"gate","params":{"threshold_db":-20,"ratio":10}}]})");
        check (StrataChain::compare (unkeyed, keyed) == StrataChain::Change::realtime, "compare: sidechain source -> realtime");

        auto renderKeyed = [&] (StrataChain& chain, const juce::AudioBuffer<float>* key)
        {
            juce::AudioBuffer<float> out (input);
            juce::AudioBuffer<float> blk (2, block);
            for (int b = 0; b < blocks; ++b)
            {
                for (int c = 0; c < 2; ++c)
                    blk.copyFrom (c, 0, out, c, b * block, block);
                if (key != nullptr)
                {
                    float* kp[2] {};
                    for (int c = 0; c < key->getNumChannels(); ++c)
                        kp[c] = const_cast<float*> (key->getReadPointer (c)) + b * block;
                    const juce::AudioBuffer<float> view (kp, key->getNumChannels(), block);
                    chain.process (blk, block, &view);
                }
                else
                {
                    chain.process (blk, block);
                }
                for (int c = 0; c < 2; ++c)
                    out.copyFrom (c, b * block, blk, c, 0, block);
            }
            return out;
        };
        auto make = [&] (const juce::var& v) { auto ch = StrataChain::fromVar (v); ch->prepare (sr, block, 2); return ch; };

        const auto plain = renderKeyed (*make (unkeyed), nullptr);
        check (identical (renderKeyed (*make (keyed), nullptr), plain), "sidechain param set, no buffer -> unkeyed");
        check (identical (renderKeyed (*make (unkeyed), &input), plain), "no sidechain param -> buffer ignored");

        // The chain's second slot sees the first slot's output, so key == input only matches for one slot.
        const auto one = chainJson (R"({"slots":[{"id":"c","name":"compressor","params":{"threshold_db":-30,"ratio":8,"sidechain":"x"}}]})");
        const auto oneUnkeyed = chainJson (R"({"slots":[{"id":"c","name":"compressor","params":{"threshold_db":-30,"ratio":8}}]})");
        check (identical (renderKeyed (*make (one), &input), renderKeyed (*make (oneUnkeyed), nullptr)), "sidechain == input -> unkeyed output");

        juce::AudioBuffer<float> silence (1, input.getNumSamples());
        silence.clear();
        check (identical (renderKeyed (*make (one), &silence), input), "silent mono key -> compressor passes the input");

        auto live = make (keyed);
        check (live->applyRealtimeChanges (unkeyed), "applyRealtimeChanges: sidechain removed");
        check (identical (renderKeyed (*live, &input), plain), "removed sidechain param -> buffer ignored again");

        juce::AudioBuffer<float> shortKey (2, block / 2);
        shortKey.clear();
        juce::AudioBuffer<float> blk (input);
        blk.setSize (2, block, true);
        juce::AudioBuffer<float> ref (blk);
        make (one)->process (blk, block, &shortKey);
        make (oneUnkeyed)->process (ref, block);
        check (identical (blk, ref), "sidechain shorter than the block -> ignored");
    }

    std::cout << (failures == 0 ? "selftest OK" : "selftest FAILED") << std::endl;
    return failures == 0 ? 0 : 1;
}
} // namespace

int main (int argc, char* argv[])
{
#if STRATA_FX_VST3
    juce::ScopedJuceInitialiser_GUI juceInit;   // VST3 hosting needs a message manager
#endif

    juce::StringArray positional;
    juce::String sidechainPath;
    int blockSize = 512;
    bool compensate = true;

    for (int i = 1; i < argc; ++i)
    {
        const auto a = juce::String (juce::CharPointer_UTF8 (argv[i]));
        if (a == "--block" && i + 1 < argc)
            blockSize = juce::String (argv[++i]).getIntValue();
        else if (a == "--no-latency-comp")
            compensate = false;
        else if (a == "--sidechain" && i + 1 < argc)
            sidechainPath = juce::String (juce::CharPointer_UTF8 (argv[++i]));
        else if (a == "--selftest")
            return selfTest();
        else
            positional.add (a);
    }

    if (positional.size() != 3 || blockSize <= 0)
        return fail ("usage: strata_fx_render <in.wav> <chain.json> <out.wav> [--block N] [--no-latency-comp] [--sidechain key.wav]");

    const juce::File inFile (juce::File::getCurrentWorkingDirectory().getChildFile (positional[0]));
    const juce::File jsonFile (juce::File::getCurrentWorkingDirectory().getChildFile (positional[1]));
    const juce::File outFile (juce::File::getCurrentWorkingDirectory().getChildFile (positional[2]));

    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (inFile));
    if (reader == nullptr)
        return fail ("cannot read " + inFile.getFullPathName());

    const int numChannels = (int) reader->numChannels;
    const int numFrames = (int) reader->lengthInSamples;
    const double sampleRate = reader->sampleRate;

    juce::var chainVar;
    const auto parsed = juce::JSON::parse (jsonFile.loadFileAsString(), chainVar);
    if (parsed.failed())
        return fail ("bad chain json: " + parsed.getErrorMessage());

    auto chain = strata::fx::StrataChain::fromVar (chainVar);
    chain->prepare (sampleRate, blockSize, numChannels);
    const int latency = compensate ? chain->getLatencySamples() : 0;

    juce::AudioBuffer<float> audio (numChannels, numFrames + latency);
    audio.clear();
    reader->read (&audio, 0, numFrames, 0, true, true);

    const int total = numFrames + latency;

    // The whole sidechain, zero-padded to `total`; each block gets a view of its part of it.
    juce::AudioBuffer<float> sidechain;
    if (sidechainPath.isNotEmpty())
    {
        const juce::File scFile (juce::File::getCurrentWorkingDirectory().getChildFile (sidechainPath));
        std::unique_ptr<juce::AudioFormatReader> scReader (formats.createReaderFor (scFile));
        if (scReader == nullptr)
            return fail ("cannot read sidechain " + scFile.getFullPathName());
        if (scReader->sampleRate != sampleRate)
            return fail ("sidechain sample rate differs from the input's");
        sidechain.setSize ((int) scReader->numChannels, total);
        sidechain.clear();
        scReader->read (&sidechain, 0, (int) std::min<juce::int64> (scReader->lengthInSamples, numFrames), 0, true, true);
    }

    juce::AudioBuffer<float> block (numChannels, blockSize);
    for (int start = 0; start < total; start += blockSize)
    {
        const int n = std::min (blockSize, total - start);
        for (int c = 0; c < numChannels; ++c)
            block.copyFrom (c, 0, audio, c, start, n);
        if (sidechain.getNumChannels() > 0)
        {
            float* scPtrs[64] {};
            const int sch = std::min (sidechain.getNumChannels(), 64);
            for (int c = 0; c < sch; ++c)
                scPtrs[c] = sidechain.getWritePointer (c) + start;   // read only; AudioBuffer wants non-const
            const juce::AudioBuffer<float> scView (scPtrs, sch, n);
            chain->process (block, n, &scView);
        }
        else
        {
            chain->process (block, n);
        }
        for (int c = 0; c < numChannels; ++c)
            audio.copyFrom (c, start, block, c, 0, n);
    }

    outFile.deleteFile();
    std::unique_ptr<juce::FileOutputStream> stream (outFile.createOutputStream());
    if (stream == nullptr)
        return fail ("cannot write " + outFile.getFullPathName());

    juce::WavAudioFormat wav;
    std::unique_ptr<juce::AudioFormatWriter> writer (wav.createWriterFor (stream.get(), sampleRate, (unsigned int) numChannels,
                                                                          32, {}, 0));
    if (writer == nullptr)
        return fail ("cannot create a float WAV writer");
    stream.release();   // the writer owns it now
    writer->writeFromAudioSampleBuffer (audio, latency, numFrames);
    writer.reset();

    auto* info = new juce::DynamicObject();
    info->setProperty ("latency", chain->getLatencySamples());
    info->setProperty ("frames", numFrames);
    info->setProperty ("channels", numChannels);
    info->setProperty ("sample_rate", sampleRate);
    juce::Array<juce::var> errors;
    for (auto& e : chain->getErrors())
        errors.add (e);
    info->setProperty ("errors", errors);
    std::cout << juce::JSON::toString (juce::var (info), true) << std::endl;
    return 0;
}
