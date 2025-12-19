#include "RingBuffer.h"
#include "AudioCapture.h"
#include "FeatureExtractor.h"
#include "InferenceEngine.h"
#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <iomanip>

void processingLoop(VoxPath::RingBuffer<float>& buffer, std::atomic<bool>& running) {
    const int FFT_SIZE = 1024;
    const int SAMPLE_RATE = 44100;
    
    VoxPath::FeatureExtractor extractor(SAMPLE_RATE, FFT_SIZE);
    
    // Initialize Inference Engine (Path relative to build dir or absolute)
    // For simplicity, we assume running from build root where voxpath_model.onnx is copied or path is fixed
    VoxPath::InferenceEngine inference("../voxpath_model.onnx"); 
    
    std::vector<float> chunk(FFT_SIZE);

    std::cout << "  -> Processing Thread Started (FFT Size: " << FFT_SIZE << ")" << std::endl;

    while (running) {
        // Wait for enough data
        if (buffer.getReadAvailable() >= FFT_SIZE) {
            // Read 1024 samples
            // Note: In a sliding window overlap approach, we would peek + read shift.
            // For this Phase 2 simplistic approach, we process non-overlapping chunks.
            buffer.read(chunk.data(), FFT_SIZE);
            
            // Analyze
            auto features = extractor.analyze(chunk);
            
            // Only print if we detect voice (F0 > 0)
            if (features.f0 > 0.0) {
                // Normalize for model (Simple heuristic: F0/300, Amp/1.0)
                float normPitch = static_cast<float>(features.f0) / 300.0f;
                float normAmp = static_cast<float>(features.amplitude);

                float prob = inference.predict(normPitch, normAmp);

                std::cout << "\r[VOICE] F0: " << std::fixed << std::setprecision(1) << features.f0 << " Hz"
                          << " | Jit: " << std::setprecision(2) << features.jitter
                          << " | Shim: " << std::setprecision(2) << features.shimmer
                          << " | Prob: " << std::setprecision(2) << prob
                          << "   " << std::flush;
            } else {
                 std::cout << "\r[....] Listening...                                 " << std::flush;
            }

        } else {
            // Yield CPU if not enough data
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
}

int main() {
    std::cout << "Starting VoxPath Audio Engine (Phase 2)..." << std::endl;

    const size_t BUFFER_SIZE = 65536; 
    VoxPath::RingBuffer<float> ringBuffer(BUFFER_SIZE);

    try {
        VoxPath::AudioCapture capture(ringBuffer, 44100.0, 256);
        capture.start();
        std::cout << "Audio capture started." << std::endl;

        std::atomic<bool> running(true);
        std::thread processor(processingLoop, std::ref(ringBuffer), std::ref(running));

        // Run until user presses Enter
        std::cout << "Press [ENTER] to stop..." << std::endl;
        std::cin.get();
        
        running = false;
        if (processor.joinable()) {
            processor.join();
        }

        std::cout << "\nStopping capture..." << std::endl;
        capture.stop();

    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "VoxPath terminated successfully." << std::endl;
    return 0;
}
