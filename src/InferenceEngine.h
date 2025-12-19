#pragma once

#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>
#include <memory>

namespace VoxPath {

/**
 * @brief Wraps ONNX Runtime to perform inference on audio features.
 */
class InferenceEngine {
public:
    /**
     * @brief Construct a new Inference Engine.
     * @param modelPath Path to the .onnx model file.
     */
    explicit InferenceEngine(const std::string& modelPath);

    /**
     * @brief Predict pathology probability.
     * @param pitch Normalized F0.
     * @param amplitude Normalized Amplitude.
     * @return float Probability of pathology (Class 1).
     */
    float predict(float pitch, float amplitude);

private:
    Ort::Env env_;
    Ort::Session session_{nullptr};
    Ort::AllocatorWithDefaultOptions allocator_;
    
    // Metadata for the model input/output names
    std::vector<const char*> inputNames_;
    std::vector<const char*> outputNames_;
    
    // Keeping strings alive if needed (Or we can hardcode for this specific model)
    std::vector<std::string> inputNameStrings_;
    std::vector<std::string> outputNameStrings_;
};

} // namespace VoxPath
