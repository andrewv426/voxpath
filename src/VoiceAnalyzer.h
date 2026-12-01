#pragma once

#include "Autocorrelator.h"

#include <cstddef>
#include <vector>

namespace VoxPath {

/**
 * Analysis parameters. Defaults follow Praat's voice report (the definitions
 * behind the MDVP-named columns of the UCI Parkinsons dataset).
 */
struct VoiceAnalysisConfig {
    double pitchFloorHz = 75.0;
    double pitchCeilingHz = 600.0;
    double timeStepSec = 0.01;
    double periodsPerWindow = 3.0;   // pitch (autocorrelation) window = 3 / floor
    double voicingThreshold = 0.45;
    double silenceThreshold = 0.03;  // frame peak relative to the buffer peak
    double octaveCost = 0.01;        // per octave, favours higher F0 candidates
    double octaveJumpCost = 0.35;    // path cost per octave of F0 change between frames
    double voicedUnvoicedCost = 0.14;
    double minPeriodSec = 0.0001;    // Praat "shortest period"
    double maxPeriodSec = 0.02;      // Praat "longest period"
    double maxPeriodFactor = 1.3;
    double maxAmplitudeFactor = 1.6;
    double minPulseCorrelation = 0.3;
    double noiseGateDb = -100.0;     // frames quieter than this (dBFS RMS) are unvoiced
    double minVoicedSec = 1.0;       // features are only reported as valid above this
    int minPeriods = 50;
};

/**
 * Sustained-vowel voice measures over one analysis buffer.
 * Perturbation values are fractions (0.01 == 1 %), the same units the UCI
 * dataset stores despite its "(%)" column name.
 */
struct VoiceFeatures {
    bool valid = false;
    double voicedSec = 0.0;
    int numPulses = 0;
    int numPeriods = 0;

    double f0MeanHz = 0.0;      // MDVP:Fo(Hz)   (display only)
    double jitterLocal = 0.0;   // MDVP:Jitter(%)
    double jitterAbsSec = 0.0;  // MDVP:Jitter(Abs) (display only)
    double rap = 0.0;           // MDVP:RAP
    double ppq5 = 0.0;          // MDVP:PPQ
    double shimmerLocal = 0.0;  // MDVP:Shimmer
    double shimmerDb = 0.0;     // MDVP:Shimmer(dB)
    double apq3 = 0.0;          // Shimmer:APQ3
    double apq5 = 0.0;          // Shimmer:APQ5
    double apq11 = 0.0;         // MDVP:APQ
    double nhr = 0.0;           // NHR
    double hnrDb = 0.0;         // HNR
};

/**
 * @brief Praat-style cycle-level voice analysis of a mono buffer.
 *
 * 1. Pitch: Hann-windowed autocorrelation per 10 ms frame (Boersma 1993),
 *    computed via FFT and divided by the window's own autocorrelation, then a
 *    Viterbi path over the candidates (octave-jump and voicing costs).
 * 2. Harmonicity: the strength r of each voiced frame's autocorrelation peak
 *    -> HNR = 10 log10(r / (1 - r)), NHR = (1 - r) / r, averaged over voiced
 *    frames (this is what Praat's voice report averages).
 * 3. Glottal pulses: seeded at the waveform extremum in the middle of each
 *    voiced stretch, then followed backward and forward by cycle-to-cycle
 *    cross-correlation with sub-sample refinement, like Praat's
 *    "To PointProcess (periodic, cc)".
 * 4. Jitter and shimmer from the pulse times and per-pulse amplitudes using
 *    Praat's formulas and period/amplitude-factor filters.
 *
 * Scratch buffers are reused between calls; after the first call with a
 * given buffer length analyze() does not allocate.
 */
class VoiceAnalyzer {
public:
    explicit VoiceAnalyzer(double sampleRate, const VoiceAnalysisConfig& config = {});

    VoiceFeatures analyze(const float* samples, std::size_t n);

    /**
     * @brief F0 of a single frame ending at samples + n (0 if unvoiced).
     *        Used for the live pitch readout between full analyses.
     */
    double instantaneousF0(const float* samples, std::size_t n);

    /** @brief Frames whose RMS level (dBFS) is below this are treated as unvoiced. */
    void setNoiseGateDb(double db) { config_.noiseGateDb = db; }

    const VoiceAnalysisConfig& config() const { return config_; }
    double sampleRate() const { return sampleRate_; }
    int frameLength() const { return frameLength_; }

private:
    static constexpr int kMaxCandidates = 5;  // candidate 0 is "unvoiced"

    struct Candidate {
        double period = 0.0;  // samples; 0 for the unvoiced candidate
        double r = 0.0;       // normalised autocorrelation at that lag
        double score = 0.0;   // path strength
    };

    struct Frame {
        std::size_t center = 0;
        int numCandidates = 0;
        Candidate candidates[kMaxCandidates];
        double delta[kMaxCandidates];  // Viterbi scores
        int back[kMaxCandidates];
        bool voiced = false;
        double period = 0.0;    // chosen period (samples)
        double strength = 0.0;  // r of the chosen candidate
    };

    struct TrackedPulse {
        double time;  // samples
        bool gap;     // a cycle was skipped between this pulse and the previous one found
    };

    void frameCandidates(const float* buf, double globalPeak, Frame& frame);
    void choosePitchPath();
    void trackPulses(const float* buf, std::size_t n, double tleft, double tright);
    double findMaximumCorrelation(const float* buf, std::size_t n, double t1, double period, double tmin2,
                                  double tmax2, double* tout);
    double periodAt(double position) const;
    double hannWindowedRms(const float* buf, std::size_t n, double t, double left, double right) const;
    void computePerturbation(const float* buf, std::size_t n, VoiceFeatures& out);

    double sampleRate_;
    VoiceAnalysisConfig config_;
    int minLag_;
    int maxLag_;
    int frameLength_;
    int hop_;

    Autocorrelator autocorrelator_;
    std::vector<float> window_;
    std::vector<float> windowAutocorr_;
    std::vector<float> frame_;
    std::vector<float> autocorr_;

    std::vector<float> buffer_;
    std::vector<Frame> frames_;
    std::vector<double> pulses_;
    std::vector<int> pulseChain_;   // pulses with equal ids form one unbroken chain
    std::vector<double> amplitudes_;
    std::vector<double> correlation_;
    std::vector<TrackedPulse> backward_;
    std::vector<TrackedPulse> forward_;
    int nextChain_ = 0;
};

} // namespace VoxPath
