#include "InferenceEngine.h"

#include <iostream>
#include <sstream>
#include <stdexcept>

namespace VoxPath {

namespace {
std::string expectedFeatureList() {
    std::ostringstream joined;
    for (std::size_t i = 0; i < kNumModelFeatures; ++i) {
        if (i) joined << ',';
        joined << kModelFeatureNames[i];
    }
    return joined.str();
}
} // namespace

InferenceEngine::InferenceEngine(const std::string& modelPath)
    : env_(ORT_LOGGING_LEVEL_WARNING, "VoxPathInference"),
      memoryInfo_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions sessionOptions;
    sessionOptions.SetIntraOpNumThreads(1);
    sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
    session_ = Ort::Session(env_, modelPath.c_str(), sessionOptions);

    Ort::AllocatorWithDefaultOptions allocator;
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() < 1) {
        throw std::runtime_error("Model must have one input and at least one output");
    }
    inputName_ = session_.GetInputNameAllocated(0, allocator).get();
    outputName_ = session_.GetOutputNameAllocated(0, allocator).get();

    const auto inputDims = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (inputDims.size() != 2 || inputDims[1] != static_cast<int64_t>(kNumModelFeatures)) {
        throw std::runtime_error("Model input width does not match the " + std::to_string(kNumModelFeatures) +
                                 " extracted features");
    }

    auto names = session_.GetModelMetadata().LookupCustomMetadataMapAllocated("feature_names", allocator);
    const auto expectedNames = expectedFeatureList();
    if (!names || expectedNames != names.get()) {
        throw std::runtime_error("Model feature_names metadata does not match the extractor: expected \"" +
                                 expectedNames + "\"");
    }

    inputTensor_ = Ort::Value::CreateTensor<float>(memoryInfo_, input_.data(), input_.size(), inputShape_.data(),
                                                   inputShape_.size());
    outputTensor_ = Ort::Value::CreateTensor<float>(memoryInfo_, output_.data(), output_.size(),
                                                    outputShape_.data(), outputShape_.size());
}

float InferenceEngine::predict(const ModelInput& features) {
    input_ = features;
    const char* inputNames[] = {inputName_.c_str()};
    const char* outputNames[] = {outputName_.c_str()};
    try {
        session_.Run(Ort::RunOptions{nullptr}, inputNames, &inputTensor_, 1, outputNames, &outputTensor_, 1);
        return output_[1];  // [P(healthy), P(Parkinson's)]
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Inference Error: " << e.what() << std::endl;
        return -1.0f;
    }
}

} // namespace VoxPath
