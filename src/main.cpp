#include "RingBuffer.h"
#include "AudioCapture.h"
#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <cmath>
#include <iomanip>

int main() {
    std::cout << "Starting VoxPath Audio Engine..." << std::endl;

    // 1. Initialize RingBuffer (SPSC)
    // Allocate 1 second worth of buffer at 44.1kHz (approx), 
    // or a power of 2 like 65536 for alignment/performance reasons ideally,
    // but here we just use a safe large size.
    const size_t BUFFER_SIZE = 65536; 
    VoxPath::RingBuffer<float> ringBuffer(BUFFER_SIZE);

    try {
        // 2. Initialize Audio Capture
        // 44100 Hz, 256 frames per callback
        VoxPath::AudioCapture capture(ringBuffer, 44100.0, 256);
        
        // 3. Start Capture
        capture.start();
        std::cout << "Audio capture started. Listening..." << std::endl;

        // 4. Main Processing Loop (Consumer)
        // In a real application, this might be a dedicated audio processing thread.
        // Here we run it on the main thread.
        
        std::vector<float> processBuffer(1024); // Process in chunks of 1024
        bool running = true;
        
        // Run for 10 seconds for demonstration
        auto startTime = std::chrono::steady_clock::now();
        
        while (running) {
            // Check time
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - startTime).count() >= 10) {
                running = false;
            }

            // Attempt to read from ring buffer
            size_t available = ringBuffer.getReadAvailable();
            if (available >= processBuffer.size()) {
                size_t read = ringBuffer.read(processBuffer.data(), processBuffer.size());
                
                // "Process" the audio: Calculate RMS amplitude for visualization
                double sumSquares = 0.0;
                for (size_t i = 0; i < read; ++i) {
                    sumSquares += processBuffer[i] * processBuffer[i];
                }
                double rms = std::sqrt(sumSquares / read);
                
                // Simple ASCII VU Meter
                int bars = static_cast<int>(rms * 50.0); // Scale for display
                if (bars > 50) bars = 50;
                
                std::cout << "\rLevel: [";
                for (int i = 0; i < 50; ++i) {
                    if (i < bars) std::cout << "#";
                    else std::cout << " ";
                }
                std::cout << "] " << std::fixed << std::setprecision(4) << rms << std::flush;
            } else {
                // Sleep specifically to avoid busy waiting in this demo main loop.
                // In a real audio thread, we might use a condition variable or 
                // hybrid sleep/spin if this was strictly a processing thread.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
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
