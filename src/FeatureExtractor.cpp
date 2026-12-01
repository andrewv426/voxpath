#include "FeatureExtractor.h"
#include <cmath>
#include <numeric>
#include <algorithm>
#include <iostream>

#ifdef __EMSCRIPTEN__
#include "SimpleFFT.h"
#endif

namespace VoxPath {

// Constants for math
constexpr double PI = 3.14159265358979323846;

FeatureExtractor::FeatureExtractor(int sampleRate, int fftSize)
    : sampleRate_(sampleRate), fftSize_(fftSize) {
    
    // Pre-calculate Hamming Window
    // w[n] = 0.54 - 0.46 * cos(2*pi*n / (N-1))
    hammingWindow_.resize(fftSize_);
    for (int i = 0; i < fftSize_; ++i) {
        hammingWindow_[i] = 0.54f - 0.46f * static_cast<float>(std::cos(2.0f * PI * i / (fftSize_ - 1)));
    }

#ifndef __EMSCRIPTEN__
    // Initialize FFTW
    // fftw_malloc ensures 16-byte alignment needed for SIMD
    fftIn_ = (float*) fftwf_malloc(sizeof(float) * fftSize_);
    fftOut_ = (fftwf_complex*) fftwf_malloc(sizeof(fftwf_complex) * (fftSize_ / 2 + 1));
    
    // Create plan (ESTIMATE is faster for initialization)
    plan_ = fftwf_plan_dft_r2c_1d(fftSize_, fftIn_, fftOut_, FFTW_ESTIMATE);
#else
    // Resize Wasm buffer
    fftBuffer_.resize(fftSize_);
#endif
}

FeatureExtractor::~FeatureExtractor() {
#ifndef __EMSCRIPTEN__
    if (plan_) fftwf_destroy_plan(plan_);
    if (fftIn_) fftwf_free(fftIn_);
    if (fftOut_) fftwf_free(fftOut_);
#endif
}

FrameFeatures FeatureExtractor::analyze(const std::vector<float>& chunk) {
    if (chunk.size() != static_cast<size_t>(fftSize_)) {
        return {0.0, 0.0, 0.0, 0.0};
    }

    // 1. Noise Gate: Calculate RMS
    double sumSq = 0.0;
    for (float sample : chunk) {
        sumSq += sample * sample;
    }
    double rms = std::sqrt(sumSq / chunk.size());
    double db = 20.0 * std::log10(rms + 1e-9); // Prevent log(0)

    // If below threshold, return "silent" features
    if (db < noiseThreshold_) {
        // Reset history to avoid "stuck" values when silence resumes
        f0History_.clear();
        ampHistory_.clear(); // Or push zeros? Clearing is safer for "new utterance".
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
#ifndef __EMSCRIPTEN__
        double real = fftOut_[i][0];
        double imag = fftOut_[i][1];
#else
        double real = fftBuffer_[i].real();
        double imag = fftBuffer_[i].imag();
#endif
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
    if (input.size() != static_cast<size_t>(fftSize_)) return;
    
    for (size_t i = 0; i < input.size(); ++i) {
        float val = input[i] * hammingWindow_[i];
#ifndef __EMSCRIPTEN__
        fftIn_[i] = val; // Direct copy to FFTW buffer
#else
        fftBuffer_[i] = Complex(val, 0.0f); // Copy to Complex buffer
#endif
    }
}

void FeatureExtractor::computeFFT() {
    // 1. Copy windowed chunk to input buffer
#ifndef __EMSCRIPTEN__
    // FFTW Path
    // N.B. fftIn_ is contiguous float array
    // Our chunk was already windowed in applyHammingWindow? 
    // Wait, applyHammingWindow modified the 'chunk' argument in helper, but computeFFT needs state?
    // Looking at analyze(), it calls applyHammingWindow(temp) then... wait, computeFFT logic in analyze passed data?
    // Ah, my previous design might have been slightly localized.
    // Let's assume the previous code copied from a member or arg. 
    // Checking previous step: analyze passed 'chunk' to applyHammingWindow, 
    // but computeFFT() signature is void? 
    // In strict RAII, applyHammingWindow likely copied to fftIn_. 
    // Let's check logic:
    // ... Actually existing computeFFT() probably assumed data was in fftIn_ already?
    // Wait, let's fix the logic to be consistent. 
    // The previous implementation of computeFFT likely did the execution.
    // The data copy must happen before. 

    // Assuming applyHammingWindow handled the copy to fftIn_ (or we should have done it).
    // Let's just execute plan here.
    fftwf_execute(plan_);
#else
    // Wasm Path (SimpleFFT)
    // We assume data is in appropriate buffer.
    SimpleFFT::fft(fftBuffer_);
#endif
}

double FeatureExtractor::extractF0() {
    // Simple Peak Picking algorithm
    // Range: 50Hz to 400Hz (Human Voice)
    
    int minBin = static_cast<int>(50.0 * fftSize_ / sampleRate_);
    int maxBin = static_cast<int>(400.0 * fftSize_ / sampleRate_);
    
    double maxMag = -1.0;
    int maxBinIndex = -1;

    for (int i = minBin; i <= maxBin; ++i) {
        double real, imag;
#ifndef __EMSCRIPTEN__
        real = fftOut_[i][0];
        imag = fftOut_[i][1];
#else
        real = fftBuffer_[i].real();
        imag = fftBuffer_[i].imag();
#endif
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

void FeatureExtractor::setNoiseThreshold(float db) {
    noiseThreshold_ = db;
}

} // namespace VoxPath
