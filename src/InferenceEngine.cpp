#include "InferenceEngine.h"
#include <iostream>
#include <array>

namespace VoxPath {

InferenceEngine::InferenceEngine(const std::string& modelPath)
    : env_(ORT_LOGGING_LEVEL_WARNING, "VoxPathInference") {
    
    Ort::SessionOptions sessionOptions;
    sessionOptions.SetIntraOpNumThreads(1);
    sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);

    // Load Model
    session_ = Ort::Session(env_, modelPath.c_str(), sessionOptions);

    // Get Input/Output Names
    // For this specific Dummy model, we know inputs are 'input' and outputs are 'output'.
    // However, robustly we should query.
    // NOTE: The C++ API for getting names implies ownership transfer in some versions.
    // For simplicity in this tutorial phase, we will hardcode the names matching generate_model.py.
    // Using dynamic names requires careful memory management with Ort::AllocatedStringPtr.
    
    inputNames_.push_back("input");
    outputNames_.push_back("output");
}

float InferenceEngine::predict(float pitch, float amplitude) {
    // 1. Prepare Input Tensor
    // Shape: [1, 2] -> Batch 1, 2 features
    std::vector<int64_t> inputShape = {1, 2};
    std::vector<float> inputData = {pitch, amplitude}; // Normalized assumed

    // Create memory info for CPU
    auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo, 
        inputData.data(), 
        inputData.size(), 
        inputShape.data(), 
        inputShape.size()
    );

    // 2. Run Inference
    // Session::Run expects arrays of names and values
    // auto outputTensors = session_.Run(Ort::RunOptions{nullptr}, inputNames_.data(), &inputTensor, 1, outputNames_.data(), 1);
    
    // Using try-catch for safety
    try {
        auto outputTensors = session_.Run(
            Ort::RunOptions{nullptr}, 
            inputNames_.data(), 
            &inputTensor, 
            1, 
            outputNames_.data(), 
            1
        );

        // 3. Extract Output
        // Output is [1, 2] logits/probs -> [Healthy, Pathology]
        // We want the standard probability of class 1 (Pathology)
        float* floatArr = outputTensors[0].GetTensorMutableData<float>();
        
        // Return class 1 probability
        return floatArr[1]; 
        
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Inference Error: " << e.what() << std::endl;
        return -1.0f;
    }
}

} // namespace VoxPath
