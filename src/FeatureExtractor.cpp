#include "FeatureExtractor.h"

#include <algorithm>
#include <cmath>

namespace VoxPath {

FeatureExtractor::FeatureExtractor(double sampleRate, const ExtractorConfig& config)
    : analyzer_(sampleRate, config.voice),
      ring_(static_cast<std::size_t>(std::lround(config.windowSec * sampleRate)), 0.0f),
      window_(ring_.size(), 0.0f),
      hopSamples_(static_cast<std::size_t>(std::max(1L, std::lround(config.hopSec * sampleRate)))) {}

FrameFeatures FeatureExtractor::analyze(const float* samples, std::size_t n) {
    latest_.updated = false;
    if (n == 0) return latest_;

    // 1. Level of this chunk (for the UI and the calibration flow)
    double sumSq = 0.0;
    for (std::size_t i = 0; i < n; ++i) sumSq += static_cast<double>(samples[i]) * samples[i];
    latest_.levelDb = 10.0 * std::log10(sumSq / static_cast<double>(n) + 1e-12);

    // 2. Append to the ring (no allocation)
    const std::size_t capacity = ring_.size();
    for (std::size_t i = 0; i < n; ++i) {
        ring_[writePos_] = samples[i];
        writePos_ = (writePos_ + 1) % capacity;
    }
    filled_ = std::min(capacity, filled_ + n);
    sinceAnalysis_ += n;

    // 3. Live pitch readout from the newest frame only
    const std::size_t frame = std::min(filled_, static_cast<std::size_t>(analyzer_.frameLength()));
    copyNewest(frame, window_.data());
    latest_.f0 = analyzer_.instantaneousF0(window_.data(), frame);

    // 4. Full cycle-level analysis of the whole window once per hop
    if (sinceAnalysis_ >= hopSamples_) {
        sinceAnalysis_ = 0;
        copyNewest(filled_, window_.data());
        latest_.voice = analyzer_.analyze(window_.data(), filled_);
        latest_.updated = true;
    }
    return latest_;
}

void FeatureExtractor::copyNewest(std::size_t count, float* out) const {
    const std::size_t capacity = ring_.size();
    const std::size_t start = (writePos_ + capacity - count) % capacity;
    const std::size_t firstPart = std::min(count, capacity - start);
    std::copy_n(ring_.begin() + static_cast<std::ptrdiff_t>(start), firstPart, out);
    std::copy_n(ring_.begin(), count - firstPart, out + firstPart);
}

VoiceFeatures FeatureExtractor::analyzeRecording(const float* samples, std::size_t n) {
    return analyzer_.analyze(samples, n);
}

void FeatureExtractor::setNoiseThreshold(float db) {
    analyzer_.setNoiseGateDb(db);
}

void FeatureExtractor::reset() {
    std::fill(ring_.begin(), ring_.end(), 0.0f);
    writePos_ = 0;
    filled_ = 0;
    sinceAnalysis_ = 0;
    latest_ = FrameFeatures{};
}

} // namespace VoxPath
