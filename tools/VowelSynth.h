#pragma once

// Synthetic sustained /a/ with known cycle-to-cycle perturbation, used to
// sanity-check the voice analyzer. A Rosenberg glottal pulse train with
// per-cycle Gaussian period (jitter) and amplitude (shimmer) perturbation is
// differentiated (lip radiation), passed through four formant resonators and
// mixed with white noise at a target harmonics-to-noise ratio.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace VoxPath {

struct VowelSpec {
    double sampleRate = 44100.0;
    double durationSec = 3.0;
    double f0Hz = 120.0;
    double jitterPct = 0.0;   // SD of the period, % of the mean period
    double shimmerPct = 0.0;  // SD of the cycle amplitude, % of the mean amplitude
    double hnrDb = 200.0;     // >= 100 means no added noise
    double glitchProb = 0.0;  // chance per cycle of a 1.45x period (irregular voicing)
    double gapSec = 0.0;      // silent gap in the middle (a voice break)
    uint32_t seed = 1;
};

struct SynthVowel {
    std::vector<float> samples;
    std::vector<double> periodsSec;  // realised source periods
    std::vector<double> amplitudes;  // realised source amplitudes
    double trueJitterLocal = 0.0;    // mean |dT| / mean T of the realised periods
    double trueShimmerLocal = 0.0;   // mean |dA| / mean A of the realised amplitudes
};

inline SynthVowel synthesizeVowel(const VowelSpec& spec) {
    constexpr double kPi = 3.14159265358979323846;
    std::mt19937 rng(spec.seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    const double fs = spec.sampleRate;
    const std::size_t n = static_cast<std::size_t>(spec.durationSec * fs);
    const double meanPeriod = 1.0 / spec.f0Hz;
    SynthVowel out;
    std::vector<double> source(n, 0.0);

    // Glottal flow, one cycle at a time (fractional cycle boundaries are exact).
    double cycleStart = 0.0;
    while (cycleStart * fs < static_cast<double>(n)) {
        double period = meanPeriod * (1.0 + spec.jitterPct / 100.0 * gauss(rng));
        if (spec.glitchProb > 0.0 && uniform(rng) < spec.glitchProb) period *= 1.45;
        const double amplitude = 1.0 + spec.shimmerPct / 100.0 * gauss(rng);
        out.periodsSec.push_back(period);
        out.amplitudes.push_back(amplitude);
        const double tOpen = 0.40 * period, tClose = 0.16 * period;
        const std::size_t i0 = static_cast<std::size_t>(std::ceil(cycleStart * fs));
        const double cycleEnd = cycleStart + period;
        for (std::size_t i = i0; i < n && static_cast<double>(i) < cycleEnd * fs; ++i) {
            const double t = static_cast<double>(i) / fs - cycleStart;
            double g = 0.0;
            if (t < tOpen) g = 0.5 * (1.0 - std::cos(kPi * t / tOpen));
            else if (t < tOpen + tClose) g = std::cos(kPi * (t - tOpen) / (2.0 * tClose));
            source[i] = amplitude * g;
        }
        cycleStart = cycleEnd;
    }

    if (spec.gapSec > 0.0) {
        const double mid = 0.5 * static_cast<double>(n);
        const std::size_t g0 = static_cast<std::size_t>(mid - 0.5 * spec.gapSec * fs);
        const std::size_t g1 = std::min(n, static_cast<std::size_t>(mid + 0.5 * spec.gapSec * fs));
        for (std::size_t i = g0; i < g1; ++i) source[i] = 0.0;
    }

    // Lip radiation (first difference) and formant resonators for /a/.
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 1; i < n; ++i) y[i] = source[i] - source[i - 1];
    const double formants[4][2] = {{730, 90}, {1090, 110}, {2440, 170}, {3400, 250}};
    for (const auto& fb : formants) {
        const double r = std::exp(-kPi * fb[1] / fs);
        const double a1 = 2.0 * r * std::cos(2.0 * kPi * fb[0] / fs);
        const double a2 = -r * r;
        const double b0 = 1.0 - a1 - a2;
        double y1 = 0.0, y2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double v = b0 * y[i] + a1 * y1 + a2 * y2;
            y2 = y1;
            y1 = v;
            y[i] = v;
        }
    }

    double power = 0.0, peak = 0.0;
    for (double v : y) power += v * v;
    power /= static_cast<double>(n);
    if (spec.hnrDb < 100.0) {
        const double noiseSd = std::sqrt(power / std::pow(10.0, spec.hnrDb / 10.0));
        for (double& v : y) v += noiseSd * gauss(rng);
    }
    for (double v : y) peak = std::max(peak, std::abs(v));
    out.samples.resize(n);
    for (std::size_t i = 0; i < n; ++i) out.samples[i] = static_cast<float>(0.5 * y[i] / peak);

    auto localPerturbation = [](const std::vector<double>& v) {
        double diff = 0.0, mean = 0.0;
        for (std::size_t i = 1; i < v.size(); ++i) diff += std::abs(v[i] - v[i - 1]);
        for (double x : v) mean += x;
        return (diff / static_cast<double>(v.size() - 1)) / (mean / static_cast<double>(v.size()));
    };
    out.trueJitterLocal = localPerturbation(out.periodsSec);
    out.trueShimmerLocal = localPerturbation(out.amplitudes);
    return out;
}

} // namespace VoxPath
