#pragma once

#include "ModelFeatures.h"
#include "VoiceAnalyzer.h"

#include <cstddef>
#include <vector>

namespace VoxPath {

struct ExtractorConfig {
    double windowSec = 2.0;  // sustained-vowel analysis window
    double hopSec = 0.5;     // re-analyse after this much new audio
    VoiceAnalysisConfig voice;
};

/** Result of pushing one chunk of audio. */
struct FrameFeatures {
    bool updated = false;   // a window analysis finished during this call
    double levelDb = -120;  // RMS level of the pushed chunk (dBFS)
    double f0 = 0.0;        // pitch of the latest 40 ms frame, 0 if unvoiced
    VoiceFeatures voice;    // most recent window analysis
};

/**
 * @brief Streaming front end shared by the native engine and the Wasm build.
 *
 * Keeps the last windowSec of audio in a preallocated ring and runs
 * VoiceAnalyzer over it every hopSec. Call from the processing thread, never
 * from the audio callback: the analysis is far too heavy for real-time context.
 */
class FeatureExtractor {
public:
    explicit FeatureExtractor(double sampleRate, const ExtractorConfig& config = {});

    FeatureExtractor(const FeatureExtractor&) = delete;
    FeatureExtractor& operator=(const FeatureExtractor&) = delete;

    /**
     * @brief Append audio and analyse when a hop's worth has accumulated.
     */
    FrameFeatures analyze(const float* samples, std::size_t n);
    FrameFeatures analyze(const std::vector<float>& chunk) { return analyze(chunk.data(), chunk.size()); }

    /** @brief Analyse a complete recording in one pass (offline use). */
    VoiceFeatures analyzeRecording(const float* samples, std::size_t n);

    /**
     * @brief Set the noise gate threshold.
     * @param db Threshold in decibels (e.g. -40.0).
     */
    void setNoiseThreshold(float db);

    /** @brief Forget buffered audio (e.g. when the microphone restarts). */
    void reset();

    const FrameFeatures& latest() const { return latest_; }
    double sampleRate() const { return analyzer_.sampleRate(); }

private:
    // Copy the newest `count` samples from the ring into `out`, oldest first.
    void copyNewest(std::size_t count, float* out) const;

    VoiceAnalyzer analyzer_;
    std::vector<float> ring_;
    std::vector<float> window_;
    std::size_t writePos_ = 0;
    std::size_t filled_ = 0;
    std::size_t sinceAnalysis_ = 0;
    std::size_t hopSamples_;
    FrameFeatures latest_;
};

} // namespace VoxPath
