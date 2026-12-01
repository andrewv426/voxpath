#include "RingBuffer.h"
#include "AudioCapture.h"
#include "FeatureExtractor.h"
#include "InferenceEngine.h"
#include <iostream>
#include <array>
#include <thread>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <string>

#ifndef VOXPATH_MODEL_PATH
#define VOXPATH_MODEL_PATH "web/public/voxpath_model.onnx"
#endif

namespace {

constexpr double SAMPLE_RATE = 44100.0;
constexpr std::size_t CHUNK_SIZE = 1024;

void processingLoop(VoxPath::RingBuffer<float>& buffer, VoxPath::FeatureExtractor& extractor,
                    VoxPath::InferenceEngine& inference, std::atomic<bool>& running) {
    std::array<float, CHUNK_SIZE> chunk;

    std::cout << "  -> Processing Thread Started (chunk " << CHUNK_SIZE << ", 2 s analysis window)" << std::endl;

    while (running) {
        if (buffer.getReadAvailable() < CHUNK_SIZE) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }
        buffer.read(chunk.data(), CHUNK_SIZE);
        const auto features = extractor.analyze(chunk.data(), chunk.size());
        if (!features.updated) continue;

        const auto& v = features.voice;
        if (!v.valid) {
            std::cout << "\r[....] Sustain an 'ahh' (" << std::fixed << std::setprecision(1) << v.voicedSec
                      << " s voiced in window, need 1.0 s)                                 " << std::flush;
            continue;
        }

        const float prob = inference.predict(VoxPath::toModelInput(v));
        if (prob < 0.0f) continue;
        std::cout << "\r[VOICE] F0 " << std::fixed << std::setprecision(1) << v.f0MeanHz << " Hz"
                  << " | Jitter " << std::setprecision(2) << v.jitterLocal * 100.0 << "%"
                  << " | Shimmer " << v.shimmerLocal * 100.0 << "%"
                  << " | HNR " << std::setprecision(1) << v.hnrDb << " dB"
                  << " | P(PD-like) " << std::setprecision(2) << prob << "   " << std::flush;
    }
}

} // namespace

int main(int argc, char** argv) {
    std::cout << "Starting VoxPath Audio Engine..." << std::endl;
    std::cout << "Research demo only: not a diagnostic or medical device." << std::endl;

    const std::string modelPath = argc > 1 ? argv[1] : VOXPATH_MODEL_PATH;

    const size_t BUFFER_SIZE = 65536;
    VoxPath::RingBuffer<float> ringBuffer(BUFFER_SIZE);

    try {
        VoxPath::InferenceEngine inference(modelPath);
        std::cout << "Model loaded: " << modelPath << std::endl;
        VoxPath::FeatureExtractor extractor(SAMPLE_RATE);

        VoxPath::AudioCapture capture(ringBuffer, SAMPLE_RATE, 256);
        capture.start();
        std::cout << "Audio capture started." << std::endl;

        std::atomic<bool> running(true);
        std::thread processor(processingLoop, std::ref(ringBuffer), std::ref(extractor), std::ref(inference),
                              std::ref(running));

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
