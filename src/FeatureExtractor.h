#pragma once

#include <vector>
#include <complex>
#include <fftw3.h>
#include <deque>

namespace VoxPath {

struct FrameFeatures {
    double f0;          // Fundamental Frequency (Hz)
    double amplitude;   // Peak Amplitude (Linear)
    double jitter;      // Running approx. jitter
    double shimmer;     // Running approx. shimmer
};

/**
 * @brief Performs DSP analysis on audio chunks.
 * 
 * Responsibilities:
 * 1. Hamming Window application.
 * 2. FFT via FFTW3.
 * 3. F0 (Fudamental Frequency) extraction via spectral peak picking.
 * 4. Jitter/Shimmer calculation over a rolling window of history.
 */
class FeatureExtractor {
public:
    FeatureExtractor(int sampleRate, int fftSize);
    ~FeatureExtractor();

    // Prevent copies because of raw pointers (fftw_plan)
    FeatureExtractor(const FeatureExtractor&) = delete;
    FeatureExtractor& operator=(const FeatureExtractor&) = delete;

    /**
     * @brief Process a chunk of time-domain audio.
     * @param chunk Input audio (must match fftSize).
     * @return FrameFeatures Extracted biomarkers.
     */
    FrameFeatures analyze(const std::vector<float>& chunk);

private:
    void applyHammingWindow(const std::vector<float>& input);
    void computeFFT();
    double extractF0();
    
    // Config
    int sampleRate_;
    int fftSize_;
    
    // FFTW Resources (RAII managed in this class)
    float* fftIn_;
    fftwf_complex* fftOut_;
    fftwf_plan fftPlan_;

    // DSP buffers
    std::vector<float> hammingWindow_;
    
    // Biomarker History (for Jitter/Shimmer)
    std::deque<double> f0History_;
    std::deque<double> ampHistory_;
    static const size_t HISTORY_SIZE = 5; 
};

} // namespace VoxPath
