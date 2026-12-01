#include <emscripten/bind.h>
#include "FeatureExtractor.h"
#include <vector>

using namespace emscripten;
using namespace VoxPath;

// Wrapper class to be friendlier to JS if needed, or directly expose FeatureExtractor
// We'll create a simple wrapper to manage the memory logic simpler for JS
class WasmProcessor {
public:
    WasmProcessor(int sampleRate, int fftSize)
        : extractor_(sampleRate, fftSize) {}

    // JS passes a memory view (Float32Array), we copy it to C++ vector and process
    val process(const val& inputFloat32Array) {
        // Convert JS Float32Array to C++ std::vector
        std::vector<float> chunk;
        std::vector<float> temp;

        // Length of array
        unsigned int length = inputFloat32Array["length"].as<unsigned int>();
        chunk.resize(length);

        // Copy data from JS memory to C++ memory
        // There are more efficient ways (Typed Arrays on Heap), but this is safest for start
        emscripten::val memory = val::module_property("HEAPF32");
        // We can't easily read directly without heap access if input is external.
        // Actually, simplest pattern:
        // JS calls `passInput(ptr, size)`, C++ reads from ptr.
        // But Embind supports std::vector conversion automatically if configured?
        // Let's use the explicit copy loop for clarity or memory_view if possible.

        // Better approach:
        // Use emscripten::typed_memory_view if the pointer is passed.
        // For now, let's assume `inputFloat32Array` is a JS Float32Array.
        // Embind's `val` might be slow for iteration.

        // Let's convert manually using a helper in JS usually, but here:
        for(unsigned int i=0; i<length; ++i) {
            chunk[i] = inputFloat32Array[i].as<float>();
        }

        FrameFeatures features = extractor_.analyze(chunk);

        // Return a JS object
        val result = val::object();
        result.set("f0", features.f0);
        result.set("amplitude", features.amplitude);
        result.set("jitter", features.jitter);
        result.set("shimmer", features.shimmer);

        return result;
    }

    // Faster approach: JS allocates a pointer on Wasm Heap, writes to it, sends pointer here.
    val processPtr(uintptr_t inputPtr, int length) {
        float* buffer = reinterpret_cast<float*>(inputPtr);
        std::vector<float> chunk(buffer, buffer + length);

        FrameFeatures features = extractor_.analyze(chunk);

        val result = val::object();
        result.set("f0", features.f0);
        result.set("amplitude", features.amplitude);
        result.set("jitter", features.jitter);
        result.set("shimmer", features.shimmer);
        return result;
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

private:
    FeatureExtractor extractor_;
};

EMSCRIPTEN_BINDINGS(my_module) {
    class_<WasmProcessor>("WasmProcessor")
        .constructor<int, int>()
        .function("process", &WasmProcessor::process)
        .function("processPtr", &WasmProcessor::processPtr)
        .function("allocBuffer", &WasmProcessor::allocBuffer)
        .function("freeBuffer", &WasmProcessor::freeBuffer)
        .function("setNoiseThreshold", &WasmProcessor::setNoiseThreshold);
}
