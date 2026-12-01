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
}

// Pitch candidates per frame (Boersma 1993).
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

// Praat's Sound_findMaximumCorrelation: correlate the one-period window around t1 with
// windows whose left edge runs over [tmin2, tmax2] - period/2, skipping samples outside
// the buffer. Returns -1 if no local maximum was found; otherwise writes the
// interpolated centre to *tout and the window's peak amplitude to *peak.
double VoiceAnalyzer::findMaximumCorrelation(const float* buf, std::size_t n, double t1, double period,
                                             double tmin2, double tmax2, double* tout, double* peak) const {
    const long size = static_cast<long>(n);
    const double half = 0.5 * period;
    const long ileft1 = std::lround(t1 - half);
    const long iright1 = std::lround(t1 + half);
    const long ileft2min = static_cast<long>(std::floor(tmin2 - half));
    const long ileft2max = static_cast<long>(std::ceil(tmax2 - half));
    const long len = iright1 - ileft1 + 1;

    double maxCorr = -1.0, r1Best = 0.0, r3Best = 0.0, ir = 0.0;
    double r1 = 0.0, r2 = 0.0, r3 = 0.0;
    *peak = 0.0;
    for (long ileft2 = ileft2min; ileft2 <= ileft2max; ++ileft2) {
        double norm1 = 0.0, norm2 = 0.0, product = 0.0, localPeak = 0.0;
        const bool inside = ileft1 >= 0 && iright1 < size && ileft2 >= 0 && ileft2 + len <= size;
        for (long k = 0; k < len; ++k) {
            const long i1 = ileft1 + k, i2 = ileft2 + k;
            if (!inside && (i1 < 0 || i1 >= size || i2 < 0 || i2 >= size)) continue;
            const double a = buf[i1], b = buf[i2];
            norm1 += a * a;
            norm2 += b * b;
            product += a * b;
            localPeak = std::max(localPeak, std::abs(b));
        }
        r1 = r2;
        r2 = r3;
        r3 = product != 0.0 ? product / std::sqrt(norm1 * norm2) : 0.0;
        if (r2 > maxCorr && r2 >= r1 && r2 >= r3) {
            r1Best = r1;
            maxCorr = r2;
            r3Best = r3;
            ir = static_cast<double>(ileft2 - 1);
            *peak = localPeak;  // as in Praat: the peak of the window just computed
        }
    }
    if (maxCorr > -1.0) {
        const double d2r = 2.0 * maxCorr - r1Best - r3Best;
        if (d2r != 0.0) {
            const double dr = 0.5 * (r3Best - r1Best);
            maxCorr += 0.5 * dr * dr / d2r;
            ir += dr / d2r;
        }
        *tout = t1 + (ir - static_cast<double>(ileft1));
    }
    return maxCorr;
}

// Praat's Sound_Pitch_to_PointProcess_cc for one voiced stretch [tleft, tright]:
// seed at the extremum nearest the middle, then follow cycles backward and forward.
void VoiceAnalyzer::trackPulses(const float* buf, std::size_t n, double tleft, double tright, double globalPeak) {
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
    pulses_.push_back(seed);

    const double minR = config_.minPulseCorrelation;
    const double edgePeak = 0.023333 * globalPeak, minPeak = 0.01 * globalPeak;
    double t = seed;
    for (double period = periodAt(t); period > 0.0; period = periodAt(t)) {
        double peak = 0.0;
        const double r = findMaximumCorrelation(buf, n, t, period, t - 1.25 * period, t - 0.8 * period, &t, &peak);
        if (r == -1.0) t -= period;  // this period drops out
        if (t < tleft) {
            if (r > 0.7 && peak > edgePeak && t - addedRight_ > 0.8 * period) pulses_.push_back(t);
            break;
        }
        // Don't refill the end of the previous stretch.
        if (r > minR && (peak == 0.0 || peak > minPeak) && t - addedRight_ > 0.8 * period) pulses_.push_back(t);
    }
    t = seed;
    for (double period = periodAt(t); period > 0.0; period = periodAt(t)) {
        double peak = 0.0;
        const double r = findMaximumCorrelation(buf, n, t, period, t + 0.8 * period, t + 1.25 * period, &t, &peak);
        if (r == -1.0) t += period;
        if (t > tright) {
            if (r > 0.7 && peak > edgePeak) {
                pulses_.push_back(t);
                addedRight_ = t;
            }
            break;
        }
        if (r > minR && (peak == 0.0 || peak > minPeak)) {
            pulses_.push_back(t);
            addedRight_ = t;
        }
    }
}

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

// Praat's voice-report perturbation measures: jitter from the PointProcess
// (PointProcess_getJitter_*, PointProcess_getMeanPeriod) and shimmer from the
// AmplitudeTier built per period (AmplitudeTier_getShimmer_*).
void VoiceAnalyzer::computePerturbation(const float* buf, std::size_t n, VoiceFeatures& out) {
    const std::vector<double>& t = pulses_;
    const std::size_t count = t.size();
    const double minP = config_.minPeriodSec * sampleRate_;
    const double maxP = config_.maxPeriodSec * sampleRate_;
    const double maxPF = config_.maxPeriodFactor;
    const double maxAF = config_.maxAmplitudeFactor;

    out.numPulses = static_cast<int>(count);
    if (count < 3) return;

    auto interval = [&](std::size_t i) { return t[i + 1] - t[i]; };
    auto inRange = [&](double p) { return p >= minP && p <= maxP; };
    // PointProcess_isPeriod: in range, and not too different from both of its neighbours.
    auto isPeriod = [&](std::size_t i) {
        const double p = interval(i);
        if (!inRange(p)) return false;
        const bool offPrev = i > 0 && !withinFactor(p, interval(i - 1), maxPF);
        const bool offNext = i + 2 < count && !withinFactor(p, interval(i + 1), maxPF);
        return !(offPrev && offNext);
    };
    // `num` consecutive intervals from `first`, all in range and each within maxPF of the next.
    auto periodsUsable = [&](std::size_t first, std::size_t num) {
        for (std::size_t k = 0; k < num; ++k) {
            if (!inRange(interval(first + k))) return false;
            if (k > 0 && !withinFactor(interval(first + k - 1), interval(first + k), maxPF)) return false;
        }
        return true;
    };

    double periodSum = 0.0;
    int periodCount = 0;
    for (std::size_t i = 0; i + 1 < count; ++i) {
        if (!isPeriod(i)) continue;
        periodSum += interval(i);
        ++periodCount;
    }
    out.numPeriods = periodCount;
    if (periodCount == 0) return;
    const double meanPeriod = periodSum / periodCount;

    double localSum = 0.0, rapSum = 0.0, ppqSum = 0.0;
    int localN = 0, rapN = 0, ppqN = 0;
    for (std::size_t first = 0; first + 2 < count; ++first) {
        if (periodsUsable(first, 2)) {
            localSum += std::abs(interval(first + 1) - interval(first));
            ++localN;
        }
        if (first + 3 < count && periodsUsable(first, 3)) {
            const double p1 = interval(first), p2 = interval(first + 1), p3 = interval(first + 2);
            rapSum += std::abs(p2 - (p1 + p2 + p3) / 3.0);
            ++rapN;
        }
        if (first + 5 < count && periodsUsable(first, 5)) {
            double sum5 = 0.0;
            for (std::size_t k = 0; k < 5; ++k) sum5 += interval(first + k);
            ppqSum += std::abs(interval(first + 2) - sum5 / 5.0);
            ++ppqN;
        }
    }

    // Amplitude per period: Hann-windowed RMS over +-0.2 of the adjacent periods.
    ampTimes_.clear();
    ampValues_.clear();
    for (std::size_t i = 1; i + 1 < count; ++i) {
        if (!periodsUsable(i - 1, 2)) continue;
        const double a = hannWindowedRms(buf, n, t[i], 0.2 * interval(i - 1), 0.2 * interval(i));
        if (a <= 0.0) continue;
        ampTimes_.push_back(t[i]);
        ampValues_.push_back(a);
    }
    const std::size_t m = ampValues_.size();
    if (m < 2) return;
    // Praat's shimmer denominator averages every tier point except the last.
    double ampSum = 0.0;
    for (std::size_t k = 0; k + 1 < m; ++k) ampSum += ampValues_[k];
    const double meanAmp = ampSum / static_cast<double>(m - 1);

    // `points` consecutive tier points: every gap in range, every neighbour pair within maxAF.
    auto pointsUsable = [&](std::size_t first, std::size_t points) {
        for (std::size_t k = 1; k < points; ++k) {
            if (!inRange(ampTimes_[first + k] - ampTimes_[first + k - 1])) return false;
            if (!withinFactor(ampValues_[first + k - 1], ampValues_[first + k], maxAF)) return false;
        }
        return true;
    };
    auto apq = [&](std::size_t points, double* result) {
        double sum = 0.0;
        int num = 0;
        for (std::size_t first = 0; first + points <= m; ++first) {
            if (!pointsUsable(first, points)) continue;
            double mean = 0.0;
            for (std::size_t k = 0; k < points; ++k) mean += ampValues_[first + k];
            mean /= static_cast<double>(points);
            sum += std::abs(ampValues_[first + points / 2] - mean);
            ++num;
        }
        if (num == 0) return false;
        *result = sum / num / meanAmp;
        return true;
    };

    double shimSum = 0.0, shimDbSum = 0.0;
    int shimN = 0;
    for (std::size_t first = 0; first + 1 < m; ++first) {
        if (!pointsUsable(first, 2)) continue;
        const double a1 = ampValues_[first], a2 = ampValues_[first + 1];
        shimSum += std::abs(a1 - a2);
        shimDbSum += std::abs(std::log10(a1 / a2));
        ++shimN;
    }

    double apq3 = 0.0, apq5 = 0.0, apq11 = 0.0;
    if (localN == 0 || rapN == 0 || ppqN == 0 || shimN == 0) return;
    if (!apq(3, &apq3) || !apq(5, &apq5) || !apq(11, &apq11)) return;

    out.jitterAbsSec = (localSum / localN) / sampleRate_;
    out.jitterLocal = (localSum / localN) / meanPeriod;
    out.rap = (rapSum / rapN) / meanPeriod;
    out.ppq5 = (ppqSum / ppqN) / meanPeriod;
    out.shimmerLocal = (shimSum / shimN) / meanAmp;
    out.shimmerDb = 20.0 * shimDbSum / shimN;
    out.apq3 = apq3;
    out.apq5 = apq5;
    out.apq11 = apq11;
    out.valid = true;  // provisional; analyze() applies the duration requirements
}

VoiceFeatures VoiceAnalyzer::analyze(const float* samples, std::size_t n) {
    VoiceFeatures out;
    frames_.clear();
    pulses_.clear();
    addedRight_ = -std::numeric_limits<double>::infinity();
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

    const std::size_t halfFrame = static_cast<std::size_t>(frameLength_ / 2);
    for (std::size_t c = halfFrame; c - halfFrame + frameLength_ <= n; c += hop_) {
        frames_.emplace_back();
        Frame& f = frames_.back();
        f.center = c;
        frameCandidates(buf + (c - halfFrame), globalPeak, f);
    }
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
        trackPulses(buf, n, tleft, tright, globalPeak);
        i = j + 1;
    }
    std::sort(pulses_.begin(), pulses_.end());
    pulses_.erase(std::unique(pulses_.begin(), pulses_.end()), pulses_.end());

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
