#include <emscripten/bind.h>
#include "FeatureExtractor.h"
#include "ModelFeatures.h"
#include <cstdint>
#include <cstdlib>
#include <vector>

using namespace emscripten;
using namespace VoxPath;

namespace {

// Plain JS object for the React hook. Perturbation values are fractions
// (0.01 == 1 %), HNR is in dB. `modelInput` is already in the model's
// feature order, so JS never re-orders features itself.
val toJs(const FrameFeatures& f) {
    const VoiceFeatures& v = f.voice;
    val result = val::object();
    result.set("updated", f.updated);
    result.set("levelDb", f.levelDb);
    result.set("f0", f.f0);
    result.set("valid", v.valid);
    result.set("voicedSec", v.voicedSec);
    result.set("numPeriods", v.numPeriods);
    result.set("f0Mean", v.f0MeanHz);
    result.set("jitter", v.jitterLocal);
    result.set("jitterAbs", v.jitterAbsSec);
    result.set("rap", v.rap);
    result.set("ppq5", v.ppq5);
    result.set("shimmer", v.shimmerLocal);
    result.set("shimmerDb", v.shimmerDb);
    result.set("apq3", v.apq3);
    result.set("apq5", v.apq5);
    result.set("apq11", v.apq11);
    result.set("nhr", v.nhr);
    result.set("hnr", v.hnrDb);

    const ModelInput x = toModelInput(v);
    val input = val::array();
    for (float value : x) input.call<void>("push", value);
    result.set("modelInput", input);
    return result;
}

} // namespace

// Thin wrapper so JS can push audio chunks into the shared C++ extractor.
class WasmProcessor {
public:
    explicit WasmProcessor(double sampleRate) : extractor_(sampleRate) {}

    // Convenience path: JS passes a Float32Array, which is copied into the Wasm heap.
    val process(const val& inputFloat32Array) {
        const std::vector<float> chunk = convertJSArrayToNumberVector<float>(inputFloat32Array);
        return toJs(extractor_.analyze(chunk.data(), chunk.size()));
    }

    // Faster approach: JS allocates a buffer on the Wasm heap once, writes each
    // chunk into it, and passes the pointer here (no per-chunk copies or allocations).
    val processPtr(uintptr_t inputPtr, int length) {
        const float* buffer = reinterpret_cast<const float*>(inputPtr);
        return toJs(extractor_.analyze(buffer, static_cast<std::size_t>(length)));
    }

    // Whole-recording analysis (used by web/scripts/verify-pipeline.mjs to
    // compare against the native VoxPathOffline tool on the same audio).
    val analyzeRecordingPtr(uintptr_t inputPtr, int length) {
        FrameFeatures f;
        f.updated = true;
        f.voice = extractor_.analyzeRecording(reinterpret_cast<const float*>(inputPtr),
                                              static_cast<std::size_t>(length));
        return toJs(f);
    }

    // Memory management helpers for JS
    uintptr_t allocBuffer(int size) {
        return reinterpret_cast<uintptr_t>(malloc(size * sizeof(float)));
    }

    void freeBuffer(uintptr_t ptr) {
        free(reinterpret_cast<void*>(ptr));
    }

    void setNoiseThreshold(float db) {
        extractor_.setNoiseThreshold(db);
    }

    void reset() {
        extractor_.reset();
    }

    static val featureNames() {
        val names = val::array();
        for (const char* name : kModelFeatureNames) names.call<void>("push", std::string(name));
        return names;
    }

private:
    FeatureExtractor extractor_;
};

EMSCRIPTEN_BINDINGS(my_module) {
    class_<WasmProcessor>("WasmProcessor")
        .constructor<double>()
        .function("process", &WasmProcessor::process)
        .function("processPtr", &WasmProcessor::processPtr)
        .function("analyzeRecordingPtr", &WasmProcessor::analyzeRecordingPtr)
        .function("allocBuffer", &WasmProcessor::allocBuffer)
        .function("freeBuffer", &WasmProcessor::freeBuffer)
        .function("setNoiseThreshold", &WasmProcessor::setNoiseThreshold)
        .function("reset", &WasmProcessor::reset)
        .class_function("featureNames", &WasmProcessor::featureNames);
}
