#include "RingBuffer.h"
#include "AudioCapture.h"
#include "FeatureExtractor.h"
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
                std::cout << "\r[VOICE] F0: " << std::fixed << std::setprecision(1) << features.f0 << " Hz"
                          << " | Jitter: " << std::setprecision(2) << features.jitter
                          << " | Shimmer: " << std::setprecision(2) << features.shimmer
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

        // Let it run for 15 seconds
        // In a real app we'd wait for user input or signal
        std::this_thread::sleep_for(std::chrono::seconds(15));
        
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
