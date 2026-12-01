#pragma once

#include "VoiceAnalyzer.h"

#include <array>
#include <cstddef>

namespace VoxPath {

/**
 * Model input layout. Names are the UCI Parkinsons column names; the training
 * script stores the same list in the ONNX metadata ("feature_names") and the
 * inference engine refuses a model whose list differs.
 *
 * Only scale-free perturbation and noise measures are used. F0 and absolute
 * jitter are left out because they mostly encode sex/vocal-fold size, and the
 * dataset's healthy group is mostly higher-pitched voices.
 */
constexpr std::size_t kNumModelFeatures = 10;

constexpr std::array<const char*, kNumModelFeatures> kModelFeatureNames = {
    "MDVP:Jitter(%)", "MDVP:RAP",     "MDVP:PPQ",     "MDVP:Shimmer", "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",   "Shimmer:APQ5", "MDVP:APQ",     "NHR",          "HNR",
};

using ModelInput = std::array<float, kNumModelFeatures>;

inline ModelInput toModelInput(const VoiceFeatures& f) {
    return {
        static_cast<float>(f.jitterLocal), static_cast<float>(f.rap),       static_cast<float>(f.ppq5),
        static_cast<float>(f.shimmerLocal), static_cast<float>(f.shimmerDb), static_cast<float>(f.apq3),
        static_cast<float>(f.apq5),        static_cast<float>(f.apq11),     static_cast<float>(f.nhr),
        static_cast<float>(f.hnrDb),
    };
}

} // namespace VoxPath
