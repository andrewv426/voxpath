#include "VoiceAnalyzer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace VoxPath {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Vertex of the parabola through (-1, a), (0, b), (1, c).
// Returns the offset in [-0.5, 0.5] and writes the interpolated peak value.
double parabolicPeak(double a, double b, double c, double* peak) {
    const double denom = a - 2.0 * b + c;
    double offset = 0.0;
    if (denom < 0.0) {
        offset = std::clamp(0.5 * (a - c) / denom, -0.5, 0.5);
    }
    *peak = b - 0.25 * (a - c) * offset;
    return offset;
}

bool withinFactor(double a, double b, double maxFactor) {
    if (a <= 0.0 || b <= 0.0) return false;
    return (a > b ? a / b : b / a) <= maxFactor;
}

} // namespace

VoiceAnalyzer::VoiceAnalyzer(double sampleRate, const VoiceAnalysisConfig& config)
    : sampleRate_(sampleRate),
      config_(config),
      minLag_(std::max(2, static_cast<int>(std::floor(sampleRate / config.pitchCeilingHz)))),
      maxLag_(static_cast<int>(std::ceil(sampleRate / config.pitchFloorHz))),
      frameLength_(static_cast<int>(std::lround(config.periodsPerWindow * sampleRate / config.pitchFloorHz))),
      hop_(std::max(1, static_cast<int>(std::lround(config.timeStepSec * sampleRate)))),
      autocorrelator_(frameLength_, maxLag_ + 1) {
    window_.resize(frameLength_);
    for (int i = 0; i < frameLength_; ++i) {
        window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * (i + 0.5) / frameLength_));
    }
    frame_.resize(frameLength_);
    autocorr_.resize(maxLag_ + 2);
    windowAutocorr_.resize(maxLag_ + 2);
    autocorrelator_.compute(window_.data(), windowAutocorr_.data());
    const float w0 = windowAutocorr_[0];
    for (float& v : windowAutocorr_) v /= w0;
    correlation_.resize(static_cast<std::size_t>(maxLag_) + 8);
}

// ---------------------------------------------------------------------------
// 1. Pitch candidates per frame (Boersma 1993, as in Praat's "To Pitch (ac)")
// ---------------------------------------------------------------------------
void VoiceAnalyzer::frameCandidates(const float* buf, double globalPeak, Frame& frame) {
    const VoiceAnalysisConfig& cfg = config_;
    const int n = frameLength_;
    frame.numCandidates = 1;
    frame.candidates[0] = Candidate{};

    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += buf[i];
    mean /= n;
    double peak = 0.0, sumSq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = buf[i] - mean;
        peak = std::max(peak, std::abs(v));
        sumSq += v * v;
    }

    // Unvoiced candidate: quiet frames (relative to the buffer peak) are strongly unvoiced.
    const double intensity = globalPeak > 0.0 ? std::min(1.0, peak / globalPeak) : 1.0;
    const double silent = 2.0 - intensity / (cfg.silenceThreshold / (1.0 + cfg.voicingThreshold));
    frame.candidates[0].score = cfg.voicingThreshold + std::max(0.0, silent);

    const double rmsDb = 10.0 * std::log10(sumSq / n + 1e-20);
    if (peak <= 0.0 || rmsDb < cfg.noiseGateDb) {
        frame.candidates[0].score = cfg.voicingThreshold + 2.0;
        return;
    }

    for (int i = 0; i < n; ++i) frame_[i] = static_cast<float>((buf[i] - mean) * window_[i]);
    autocorrelator_.compute(frame_.data(), autocorr_.data());
    const double r0 = autocorr_[0];
    if (r0 <= 0.0) return;
    auto normalized = [&](int k) { return (autocorr_[k] / r0) / windowAutocorr_[k]; };

    double prev = normalized(minLag_ - 1);
    double cur = normalized(minLag_);
    for (int k = minLag_; k <= maxLag_; ++k) {
        const double next = normalized(k + 1);
        if (cur > prev && cur >= next) {
            double value = 0.0;
            const double lag = k + parabolicPeak(prev, cur, next, &value);
            if (value > 1.0) value = 1.0 / value;  // as in Praat
            if (value > 0.5 * cfg.voicingThreshold) {
                Candidate c;
                c.period = lag;
                c.r = value;
                c.score = value - cfg.octaveCost * std::log2(cfg.pitchCeilingHz * lag / sampleRate_);
                // Keep the best (kMaxCandidates - 1) voiced candidates.
                if (frame.numCandidates < kMaxCandidates) {
                    frame.candidates[frame.numCandidates++] = c;
                } else {
                    int worst = 1;
                    for (int j = 2; j < kMaxCandidates; ++j) {
                        if (frame.candidates[j].score < frame.candidates[worst].score) worst = j;
                    }
                    if (c.score > frame.candidates[worst].score) frame.candidates[worst] = c;
                }
            }
        }
        prev = cur;
        cur = next;
    }
}

// Viterbi path through the candidates (Praat's Pitch path finder).
void VoiceAnalyzer::choosePitchPath() {
    const double correction = 0.01 / config_.timeStepSec;
    const double jumpCost = config_.octaveJumpCost * correction;
    const double vuvCost = config_.voicedUnvoicedCost * correction;
    auto transition = [&](const Candidate& a, const Candidate& b) {
        const bool aVoiced = a.period > 0.0, bVoiced = b.period > 0.0;
        if (!aVoiced && !bVoiced) return 0.0;
        if (aVoiced != bVoiced) return vuvCost;
        return jumpCost * std::abs(std::log2(a.period / b.period));
    };

    for (std::size_t i = 0; i < frames_.size(); ++i) {
        Frame& f = frames_[i];
        for (int k = 0; k < f.numCandidates; ++k) {
            f.back[k] = 0;
            f.delta[k] = f.candidates[k].score;
            if (i == 0) continue;
            const Frame& p = frames_[i - 1];
            double best = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < p.numCandidates; ++j) {
                const double v = p.delta[j] - transition(p.candidates[j], f.candidates[k]);
                if (v > best) {
                    best = v;
                    f.back[k] = j;
                }
            }
            f.delta[k] += best;
        }
    }

    int k = 0;
    const Frame& last = frames_.back();
    for (int j = 1; j < last.numCandidates; ++j) {
        if (last.delta[j] > last.delta[k]) k = j;
    }
    for (std::size_t i = frames_.size(); i-- > 0;) {
        Frame& f = frames_[i];
        f.period = f.candidates[k].period;
        f.strength = f.candidates[k].r;
        f.voiced = f.period > 0.0;
        k = f.back[k];
    }
}

// Pitch period at a sample position, linearly interpolating F0 between frames.
double VoiceAnalyzer::periodAt(double position) const {
    const double x = (position - static_cast<double>(frames_[0].center)) / hop_;
    const long last = static_cast<long>(frames_.size()) - 1;
    const long i0 = std::clamp(static_cast<long>(std::floor(x)), 0L, last);
    const long i1 = std::min(i0 + 1, last);
    const Frame& a = frames_[static_cast<std::size_t>(i0)];
    const Frame& b = frames_[static_cast<std::size_t>(i1)];
    if (a.voiced && b.voiced) {
        const double frac = std::clamp(x - static_cast<double>(i0), 0.0, 1.0);
        const double f0 = (1.0 - frac) / a.period + frac / b.period;
        return 1.0 / f0;
    }
    if (a.voiced) return a.period;
    if (b.voiced) return b.period;
    return 0.0;
}

// ---------------------------------------------------------------------------
// 2. Glottal pulses (Praat's "To PointProcess (periodic, cc)")
// ---------------------------------------------------------------------------

// Normalised cross-correlation of the one-period window around t1 with windows
// whose centre lies in [tmin2, tmax2]. Returns the peak correlation (or -1 if
// the search runs off the buffer) and the best-matching centre in *tout.
double VoiceAnalyzer::findMaximumCorrelation(const float* buf, std::size_t n, double t1, double period,
                                             double tmin2, double tmax2, double* tout) {
    const double half = 0.5 * period;
    const long ileft1 = std::lround(t1 - half);
    const long iright1 = std::lround(t1 + half);
    const long len = iright1 - ileft1 + 1;
    const long ileft2min = static_cast<long>(std::floor(tmin2 - half));
    const long ileft2max = static_cast<long>(std::ceil(tmax2 - half));
    const long count = ileft2max - ileft2min + 3;
    if (ileft1 < 0 || iright1 >= static_cast<long>(n) || ileft2min - 1 < 0 ||
        ileft2max + 1 + len > static_cast<long>(n) || count < 3) {
        return -1.0;
    }
    if (static_cast<std::size_t>(count) > correlation_.size()) correlation_.resize(static_cast<std::size_t>(count));

    const float* a = buf + ileft1;
    double sumAA = 0.0;
    for (long i = 0; i < len; ++i) sumAA += static_cast<double>(a[i]) * a[i];

    const long first = ileft2min - 1;
    double sumBB = 0.0;
    for (long i = 0; i < len; ++i) sumBB += static_cast<double>(buf[first + i]) * buf[first + i];
    for (long j = 0; j < count; ++j) {
        const long start = first + j;
        if (j > 0) {
            const double added = buf[start + len - 1];
            const double removed = buf[start - 1];
            sumBB += added * added - removed * removed;
        }
        const float* b = buf + start;
        double dot = 0.0;
        for (long i = 0; i < len; ++i) dot += static_cast<double>(a[i]) * b[i];
        const double denom = std::sqrt(sumAA * std::max(sumBB, 0.0));
        correlation_[static_cast<std::size_t>(j)] = denom > 0.0 ? dot / denom : 0.0;
    }

    // Best interior local maximum; fall back to the global maximum.
    long best = -1, globalBest = 1;
    for (long j = 1; j + 1 < count; ++j) {
        const double r = correlation_[j];
        if (r > correlation_[globalBest]) globalBest = j;
        if (r >= correlation_[j - 1] && r >= correlation_[j + 1] && (best < 0 || r > correlation_[best])) best = j;
    }
    double peak = 0.0, offset = 0.0;
    if (best >= 0) {
        offset = parabolicPeak(correlation_[best - 1], correlation_[best], correlation_[best + 1], &peak);
    } else {
        best = globalBest;
        peak = correlation_[best];
    }
    *tout = t1 + (static_cast<double>(first + best) + offset - static_cast<double>(ileft1));
    return peak;
}

void VoiceAnalyzer::trackPulses(const float* buf, std::size_t n, double tleft, double tright) {
    // Seed: the absolute extremum within half a period of the stretch's middle.
    const double tmid = 0.5 * (tleft + tright);
    const double midPeriod = periodAt(tmid);
    if (midPeriod <= 0.0) return;
    const long lo = std::max(1L, static_cast<long>(std::ceil(tmid - 0.5 * midPeriod)));
    const long hi = std::min(static_cast<long>(n) - 2, static_cast<long>(std::floor(tmid + 0.5 * midPeriod)));
    if (hi <= lo) return;
    long ext = lo;
    for (long i = lo; i <= hi; ++i) {
        if (std::abs(buf[i]) > std::abs(buf[ext])) ext = i;
    }
    const double sign = buf[ext] >= 0.0f ? 1.0 : -1.0;
    double unused = 0.0;
    const double seed = static_cast<double>(ext) +
                        parabolicPeak(sign * buf[ext - 1], sign * buf[ext], sign * buf[ext + 1], &unused);

    const double minR = config_.minPulseCorrelation;
    auto follow = [&](std::vector<TrackedPulse>& out, double direction) {
        out.clear();
        double t = seed;
        bool skipped = false;
        while (true) {
            const double period = periodAt(t);
            if (period <= 0.0) break;
            const double near = t + direction * 0.8 * period;
            const double far = t + direction * 1.25 * period;
            double tnew = 0.0;
            const double r = findMaximumCorrelation(buf, n, t, period, std::min(near, far), std::max(near, far), &tnew);
            if (r == -1.0) tnew = t + direction * period;  // ran off the buffer: this period drops out
            const bool pastEdge = direction < 0 ? tnew < tleft : tnew > tright;
            if (pastEdge) {
                const bool justPast = direction < 0 ? tnew > tleft - 0.5 * period : tnew < tright + 0.5 * period;
                if (r > 0.7 && justPast) out.push_back({tnew, skipped});
                break;
            }
            if (r > minR) {
                out.push_back({tnew, skipped});
                skipped = false;
            } else {
                skipped = true;
            }
            t = tnew;
        }
    };
    follow(backward_, -1.0);
    follow(forward_, 1.0);

    // Assemble in time order; a skipped cycle starts a new chain.
    int chain = nextChain_++;
    for (std::size_t k = backward_.size(); k-- > 0;) {
        pulses_.push_back(backward_[k].time);
        pulseChain_.push_back(chain);
        if (backward_[k].gap) chain = nextChain_++;
    }
    pulses_.push_back(seed);
    pulseChain_.push_back(chain);
    for (const TrackedPulse& p : forward_) {
        if (p.gap) chain = nextChain_++;
        pulses_.push_back(p.time);
        pulseChain_.push_back(chain);
    }
}

// ---------------------------------------------------------------------------
// 3. Jitter and shimmer (Praat's PointProcess / AmplitudeTier formulas)
// ---------------------------------------------------------------------------
double VoiceAnalyzer::hannWindowedRms(const float* buf, std::size_t n, double t, double left, double right) const {
    const long j0 = std::max(0L, static_cast<long>(std::ceil(t - left)));
    const long j1 = std::min(static_cast<long>(n) - 1, static_cast<long>(std::floor(t + right)));
    double sum = 0.0, windowSum = 0.0;
    for (long j = j0; j <= j1; ++j) {
        const double d = static_cast<double>(j) - t;
        const double width = d < 0.0 ? left : right;
        const double w = width > 0.0 ? 0.5 + 0.5 * std::cos(kPi * d / width) : (d == 0.0 ? 1.0 : 0.0);
        const double v = buf[j] * w;
        sum += v * v;
        windowSum += w * w;
    }
    return windowSum > 0.0 ? std::sqrt(sum / windowSum) : 0.0;
}

void VoiceAnalyzer::computePerturbation(const float* buf, std::size_t n, VoiceFeatures& out) {
    const std::size_t count = pulses_.size();
    const double minP = config_.minPeriodSec * sampleRate_;
    const double maxP = config_.maxPeriodSec * sampleRate_;
    const double maxPF = config_.maxPeriodFactor;
    const double maxAF = config_.maxAmplitudeFactor;

    // period(i): interval between pulse i-1 and pulse i, or -1 across a chain break.
    auto period = [&](std::size_t i) {
        return (i > 0 && i < count && pulseChain_[i] == pulseChain_[i - 1]) ? pulses_[i] - pulses_[i - 1] : -1.0;
    };
    auto ok = [&](double p) { return p >= minP && p <= maxP; };

    out.numPulses = static_cast<int>(count);

    double periodSum = 0.0;
    int periodCount = 0;
    for (std::size_t i = 1; i < count; ++i) {
        const double p = period(i);
        if (ok(p)) {
            periodSum += p;
            ++periodCount;
        }
    }
    out.numPeriods = periodCount;
    if (periodCount == 0) return;
    const double meanPeriod = periodSum / periodCount;

    // Jitter: local, local absolute, rap, ppq5
    double localSum = 0.0, rapSum = 0.0, ppqSum = 0.0;
    int localN = 0, rapN = 0, ppqN = 0;
    for (std::size_t i = 2; i < count; ++i) {
        const double p1 = period(i - 1), p2 = period(i);
        if (ok(p1) && ok(p2) && withinFactor(p1, p2, maxPF)) {
            localSum += std::abs(p2 - p1);
            ++localN;
        }
        if (i >= 3) {
            const double p0 = period(i - 2);
            if (ok(p0) && ok(p1) && ok(p2) && withinFactor(p0, p1, maxPF) && withinFactor(p1, p2, maxPF)) {
                rapSum += std::abs(p1 - (p0 + p1 + p2) / 3.0);
                ++rapN;
            }
        }
        if (i >= 5) {
            std::array<double, 5> ps{};
            bool valid = true;
            for (std::size_t k = 0; k < 5 && valid; ++k) {
                ps[k] = period(i - 4 + k);
                valid = ok(ps[k]) && (k == 0 || withinFactor(ps[k - 1], ps[k], maxPF));
            }
            if (valid) {
                const double mean5 = (ps[0] + ps[1] + ps[2] + ps[3] + ps[4]) / 5.0;
                ppqSum += std::abs(ps[2] - mean5);
                ++ppqN;
            }
        }
    }

    // Per-pulse amplitude: Hann-windowed RMS over +-0.2 of the adjacent periods.
    amplitudes_.assign(count, -1.0);
    double ampSum = 0.0;
    int ampN = 0;
    for (std::size_t i = 1; i + 1 < count; ++i) {
        const double p1 = period(i), p2 = period(i + 1);
        if (ok(p1) && ok(p2) && withinFactor(p1, p2, maxPF)) {
            const double a = hannWindowedRms(buf, n, pulses_[i], 0.2 * p1, 0.2 * p2);
            if (a > 0.0) {
                amplitudes_[i] = a;
                ampSum += a;
                ++ampN;
            }
        }
    }

    // Shimmer: local, local dB, apq3, apq5, apq11
    double shimSum = 0.0, shimDbSum = 0.0;
    int shimN = 0;
    for (std::size_t i = 1; i < count; ++i) {
        const double a1 = amplitudes_[i - 1], a2 = amplitudes_[i];
        if (a1 > 0.0 && a2 > 0.0 && ok(period(i)) && withinFactor(a1, a2, maxAF)) {
            shimSum += std::abs(a1 - a2);
            shimDbSum += std::abs(20.0 * std::log10(a2 / a1));
            ++shimN;
        }
    }
    auto apq = [&](std::size_t points, double* result) {
        double sum = 0.0;
        int num = 0;
        for (std::size_t end = points - 1; end < count; ++end) {
            const std::size_t first = end + 1 - points;
            bool valid = true;
            double mean = 0.0;
            for (std::size_t j = first; j <= end && valid; ++j) {
                valid = amplitudes_[j] > 0.0 &&
                        (j == first || (ok(period(j)) && withinFactor(amplitudes_[j - 1], amplitudes_[j], maxAF)));
                mean += amplitudes_[j];
            }
            if (!valid) continue;
            mean /= static_cast<double>(points);
            sum += std::abs(amplitudes_[first + points / 2] - mean);
            ++num;
        }
        *result = num > 0 ? sum / num : -1.0;
        return num > 0;
    };

    if (localN == 0 || rapN == 0 || ppqN == 0 || ampN == 0 || shimN == 0) return;
    const double meanAmp = ampSum / ampN;
    double apq3 = 0.0, apq5 = 0.0, apq11 = 0.0;
    if (!apq(3, &apq3) || !apq(5, &apq5) || !apq(11, &apq11)) return;

    out.jitterAbsSec = (localSum / localN) / sampleRate_;
    out.jitterLocal = (localSum / localN) / meanPeriod;
    out.rap = (rapSum / rapN) / meanPeriod;
    out.ppq5 = (ppqSum / ppqN) / meanPeriod;
    out.shimmerLocal = (shimSum / shimN) / meanAmp;
    out.shimmerDb = shimDbSum / shimN;
    out.apq3 = apq3 / meanAmp;
    out.apq5 = apq5 / meanAmp;
    out.apq11 = apq11 / meanAmp;
    out.valid = true;  // provisional; analyze() applies the duration requirements
}

// ---------------------------------------------------------------------------
VoiceFeatures VoiceAnalyzer::analyze(const float* samples, std::size_t n) {
    VoiceFeatures out;
    frames_.clear();
    pulses_.clear();
    pulseChain_.clear();
    nextChain_ = 0;
    if (n < static_cast<std::size_t>(frameLength_ + hop_)) return out;

    // Remove DC and find the global peak (the silence threshold is relative to it).
    buffer_.assign(samples, samples + n);
    double mean = 0.0;
    for (float v : buffer_) mean += v;
    mean /= static_cast<double>(n);
    double globalPeak = 0.0;
    for (float& v : buffer_) {
        v = static_cast<float>(v - mean);
        globalPeak = std::max(globalPeak, static_cast<double>(std::abs(v)));
    }
    const float* buf = buffer_.data();

    // 1. Pitch contour
    const std::size_t halfFrame = static_cast<std::size_t>(frameLength_ / 2);
    for (std::size_t c = halfFrame; c - halfFrame + frameLength_ <= n; c += hop_) {
        frames_.emplace_back();
        Frame& f = frames_.back();
        f.center = c;
        frameCandidates(buf + (c - halfFrame), globalPeak, f);
    }
    if (frames_.empty()) return out;
    choosePitchPath();

    // Harmonicity and F0 over voiced frames (Praat's voice report averages the
    // autocorrelation strength of the chosen pitch candidates).
    int voicedFrames = 0;
    double f0Sum = 0.0, hnrSum = 0.0, nhrSum = 0.0;
    for (const Frame& f : frames_) {
        if (!f.voiced) continue;
        ++voicedFrames;
        f0Sum += sampleRate_ / f.period;
        const double r = std::clamp(f.strength, 1e-6, 1.0 - 1e-6);
        hnrSum += 10.0 * std::log10(r / (1.0 - r));
        nhrSum += (1.0 - r) / r;
    }
    out.voicedSec = voicedFrames * static_cast<double>(hop_) / sampleRate_;
    if (voicedFrames == 0) return out;
    out.f0MeanHz = f0Sum / voicedFrames;
    out.hnrDb = hnrSum / voicedFrames;
    out.nhr = nhrSum / voicedFrames;

    // 2. Glottal pulses within each voiced stretch
    const std::size_t numFrames = frames_.size();
    const double halfHop = 0.5 * hop_;
    for (std::size_t i = 0; i < numFrames;) {
        if (!frames_[i].voiced) {
            ++i;
            continue;
        }
        std::size_t j = i;
        while (j + 1 < numFrames && frames_[j + 1].voiced) ++j;
        const double tleft = std::max(0.0, static_cast<double>(frames_[i].center) - halfHop);
        const double tright = std::min(static_cast<double>(n - 1), static_cast<double>(frames_[j].center) + halfHop);
        trackPulses(buf, n, tleft, tright);
        i = j + 1;
    }

    // 3. Jitter and shimmer
    computePerturbation(buf, n, out);
    out.valid = out.valid && out.voicedSec >= config_.minVoicedSec && out.numPeriods >= config_.minPeriods;
    return out;
}

double VoiceAnalyzer::instantaneousF0(const float* samples, std::size_t n) {
    if (n < static_cast<std::size_t>(frameLength_)) return 0.0;
    Frame f;
    frameCandidates(samples + (n - frameLength_), 0.0, f);
    int best = 0;
    for (int k = 1; k < f.numCandidates; ++k) {
        if (f.candidates[k].score > f.candidates[best].score) best = k;
    }
    const double period = f.candidates[best].period;
    return period > 0.0 ? sampleRate_ / period : 0.0;
}

} // namespace VoxPath
