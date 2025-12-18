#include "FeatureExtractor.h"
#include <cmath>
#include <numeric>
#include <algorithm>
#include <iostream>

namespace VoxPath {

// Constants for math
constexpr double PI = 3.14159265358979323846;

FeatureExtractor::FeatureExtractor(int sampleRate, int fftSize)
    : sampleRate_(sampleRate), fftSize_(fftSize) {
    
    // Allocate FFTW resources
    fftIn_ = fftwf_alloc_real(fftSize);
    fftOut_ = fftwf_alloc_complex(fftSize / 2 + 1);
    
    // Create Plan (ESTIMATE is faster for startup, MEASURE is better for long-running)
    fftPlan_ = fftwf_plan_dft_r2c_1d(fftSize, fftIn_, fftOut_, FFTW_ESTIMATE);

    // Pre-calculate Hamming Window
    // w[n] = 0.54 - 0.46 * cos(2*pi*n / (N-1))
    hammingWindow_.resize(fftSize);
    for (int i = 0; i < fftSize; ++i) {
        hammingWindow_[i] = 0.54f - 0.46f * std::cos(2.0f * PI * i / (fftSize - 1));
    }
}

FeatureExtractor::~FeatureExtractor() {
    fftwf_destroy_plan(fftPlan_);
    fftwf_free(fftIn_);
    fftwf_free(fftOut_);
}

FrameFeatures FeatureExtractor::analyze(const std::vector<float>& chunk) {
    if (chunk.size() != static_cast<size_t>(fftSize_)) {
        return {0.0, 0.0, 0.0, 0.0};
    }

    applyHammingWindow(chunk);
    computeFFT();
    double f0 = extractF0();
    
    // Calculate simple peak amplitude (RMS of input or Max of spectrum?)
    // User asked for "Peak Amplitude" to calculate Shimmer.
    // Let's use the magnitude of the F0 peak in the spectrum for robustness against noise.
    double maxMag = 0.0;
    // We already found F0, so we can store the mag during that search or re-find.
    // For efficiency, let's just grab the max magnitude from the same logic.
    // Re-scanning briefly for clarity:
    int limit = fftSize_ / 2 + 1;
    for (int i = 1; i < limit; ++i) { // Skip DC
        double real = fftOut_[i][0];
        double imag = fftOut_[i][1];
        double mag = std::sqrt(real*real + imag*imag);
        if (mag > maxMag) maxMag = mag; 
    }

    // Update History
    if (f0 > 50.0) { // Only track if valid voice detected
        f0History_.push_back(f0);
        ampHistory_.push_back(maxMag);
        if (f0History_.size() > HISTORY_SIZE) f0History_.pop_front();
        if (ampHistory_.size() > HISTORY_SIZE) ampHistory_.pop_front();
    }

    // Calculate Jitter (Mean Absolute Difference of F0)
    double jitter = 0.0;
    if (f0History_.size() >= 2) {
        double sumDiff = 0.0;
        for (size_t i = 1; i < f0History_.size(); ++i) {
            sumDiff += std::abs(f0History_[i] - f0History_[i-1]);
        }
        jitter = sumDiff / (f0History_.size() - 1);
        
        // Normalize (User didn't ask for %, but usually Jitter is %)
        // Let's keep it absolute Hz for now as per "biomarker" request.
    }

    // Calculate Shimmer (Mean Absolute Difference of Amplitude)
    double shimmer = 0.0;
    if (ampHistory_.size() >= 2) {
        double sumDiff = 0.0;
        for (size_t i = 1; i < ampHistory_.size(); ++i) {
            sumDiff += std::abs(ampHistory_[i] - ampHistory_[i-1]);
        }
        shimmer = sumDiff / (ampHistory_.size() - 1);
    }
    
    return {f0, maxMag, jitter, shimmer};
}

void FeatureExtractor::applyHammingWindow(const std::vector<float>& input) {
    for (int i = 0; i < fftSize_; ++i) {
        fftIn_[i] = input[i] * hammingWindow_[i];
    }
}

void FeatureExtractor::computeFFT() {
    fftwf_execute(fftPlan_);
}

double FeatureExtractor::extractF0() {
    // Simple Peak Picking algorithm
    // Range: 50Hz to 400Hz (Human Voice)
    
    int minBin = static_cast<int>(50.0 * fftSize_ / sampleRate_);
    int maxBin = static_cast<int>(400.0 * fftSize_ / sampleRate_);
    
    double maxMag = -1.0;
    int maxBinIndex = -1;

    for (int i = minBin; i <= maxBin; ++i) {
        double real = fftOut_[i][0];
        double imag = fftOut_[i][1];
        double magSq = real*real + imag*imag; // Compare squared for speed
        
        if (magSq > maxMag) {
            maxMag = magSq;
            maxBinIndex = i;
        }
    }

    // If signal is too weak, return 0
    if (maxMag < 0.0001) return 0.0;

    // Convert bin to Hz
    return static_cast<double>(maxBinIndex) * sampleRate_ / fftSize_;
}

} // namespace VoxPath
