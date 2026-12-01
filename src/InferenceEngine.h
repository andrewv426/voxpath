#pragma once

#include "ModelFeatures.h"

#include <onnxruntime_cxx_api.h>
#include <array>
#include <cstdint>
#include <string>

namespace VoxPath {

/**
 * @brief Wraps ONNX Runtime to run the Parkinson's voice classifier.
 *
 * The model takes raw voice measures (float32 [1, kNumModelFeatures], in
 * kModelFeatureNames order; log transform and standardisation are inside the
 * graph) and returns [P(healthy), P(Parkinson's)]. The constructor checks the
 * model's input shape and its "feature_names" metadata against the extractor's
 * layout, so a model trained on different columns fails loudly at startup.
 */
class InferenceEngine {
public:
    /**
     * @brief Construct a new Inference Engine.
     * @param modelPath Path to the .onnx model file.
     * @throws std::runtime_error if the model does not match the feature layout.
     */
    explicit InferenceEngine(const std::string& modelPath);

    /**
     * @brief Predict P(Parkinson's) for one set of voice measures.
     * @return float Probability of class 1, or -1 on inference error.
     */
    float predict(const ModelInput& features);

private:
    Ort::Env env_;
    Ort::Session session_{nullptr};
    Ort::MemoryInfo memoryInfo_;

    std::string inputName_;
    std::string outputName_;

    // Tensors are bound to these buffers once, so predict() does not allocate tensors.
    ModelInput input_{};
    std::array<float, 2> output_{};
    std::array<int64_t, 2> inputShape_{1, static_cast<int64_t>(kNumModelFeatures)};
    std::array<int64_t, 2> outputShape_{1, 2};
    Ort::Value inputTensor_{nullptr};
    Ort::Value outputTensor_{nullptr};
};

} // namespace VoxPath
