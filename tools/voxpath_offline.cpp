// Offline driver for the VoxPath feature extractor and classifier.
//
//   VoxPathOffline analyze <file.wav> [--model PATH] [--json]
//   VoxPathOffline synth --out FILE.wav [--f0 HZ] [--jitter PCT] [--shimmer PCT] [--hnr DB] [--dur SEC] [--seed N]
//   VoxPathOffline selftest [--model PATH]
//
// `selftest` synthesises vowels with known jitter/shimmer/noise, checks that
// the extractor recovers them, checks that the streaming (chunked) path agrees
// with whole-buffer analysis, and runs the classifier on every case.

#include "FeatureExtractor.h"
#include "InferenceEngine.h"
#include "ModelFeatures.h"
#include "VowelSynth.h"
#include "WavIO.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#ifndef VOXPATH_MODEL_PATH
#define VOXPATH_MODEL_PATH "web/public/voxpath_model.onnx"
#endif

using namespace VoxPath;

namespace {

struct Args {
    std::string command;
    std::vector<std::string> positional;
    std::map<std::string, std::string> options;
    bool has(const std::string& k) const { return options.count(k) > 0; }
    double num(const std::string& k, double fallback) const {
        auto it = options.find(k);
        return it == options.end() ? fallback : std::atof(it->second.c_str());
    }
    std::string str(const std::string& k, const std::string& fallback) const {
        auto it = options.find(k);
        return it == options.end() ? fallback : it->second;
    }
};

Args parseArgs(int argc, char** argv) {
    Args a;
    if (argc > 1) a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            const bool flag = (i + 1 >= argc) || std::strncmp(argv[i + 1], "--", 2) == 0;
            a.options[s.substr(2)] = flag ? "1" : argv[++i];
        } else {
            a.positional.push_back(s);
        }
    }
    return a;
}

std::unique_ptr<InferenceEngine> loadModel(const Args& args, bool required) {
    const std::string path = args.str("model", VOXPATH_MODEL_PATH);
    try {
        return std::make_unique<InferenceEngine>(path);
    } catch (const std::exception& e) {
        if (required) throw;
        std::cerr << "(model not loaded: " << e.what() << ")\n";
        return nullptr;
    }
}

void printJson(const std::string& file, double rate, const VoiceFeatures& v, double probability) {
    const ModelInput x = toModelInput(v);
    std::printf("{\n  \"file\": \"%s\",\n  \"sample_rate\": %.0f,\n  \"valid\": %s,\n", file.c_str(), rate,
                v.valid ? "true" : "false");
    std::printf("  \"voiced_sec\": %.3f,\n  \"num_pulses\": %d,\n  \"num_periods\": %d,\n", v.voicedSec, v.numPulses,
                v.numPeriods);
    std::printf("  \"f0_mean_hz\": %.4f,\n  \"jitter_abs_sec\": %.9g,\n  \"features\": {\n", v.f0MeanHz,
                v.jitterAbsSec);
    for (std::size_t i = 0; i < kNumModelFeatures; ++i) {
        std::printf("    \"%s\": %.9g%s\n", kModelFeatureNames[i], static_cast<double>(x[i]),
                    i + 1 < kNumModelFeatures ? "," : "");
    }
    std::printf("  },\n  \"probability\": %s\n}\n",
                probability >= 0 ? std::to_string(probability).c_str() : "null");
}

void printHuman(const VoiceFeatures& v, double probability) {
    std::printf("valid=%s voiced=%.2fs pulses=%d periods=%d F0=%.2f Hz\n", v.valid ? "yes" : "no", v.voicedSec,
                v.numPulses, v.numPeriods, v.f0MeanHz);
    const ModelInput x = toModelInput(v);
    for (std::size_t i = 0; i < kNumModelFeatures; ++i) {
        std::printf("  %-18s %.6f\n", kModelFeatureNames[i], static_cast<double>(x[i]));
    }
    if (probability >= 0) std::printf("  P(Parkinson's-like voice) = %.3f\n", probability);
}

int cmdAnalyze(const Args& args) {
    if (args.positional.empty()) {
        std::cerr << "usage: VoxPathOffline analyze <file.wav> [--model PATH] [--json]\n";
        return 2;
    }
    const std::string path = args.positional[0];
    const WavData wav = readWav(path);
    FeatureExtractor extractor(wav.sampleRate);
    const VoiceFeatures v = extractor.analyzeRecording(wav.samples.data(), wav.samples.size());
    auto model = loadModel(args, false);
    const double prob = (model && v.valid) ? model->predict(toModelInput(v)) : -1.0;
    if (args.has("json")) printJson(path, wav.sampleRate, v, prob);
    else printHuman(v, prob);
    return 0;
}

int cmdSynth(const Args& args) {
    VowelSpec spec;
    spec.sampleRate = args.num("rate", 44100);
    spec.durationSec = args.num("dur", 3.0);
    spec.f0Hz = args.num("f0", 120);
    spec.jitterPct = args.num("jitter", 0);
    spec.shimmerPct = args.num("shimmer", 0);
    spec.hnrDb = args.num("hnr", 200);
    spec.seed = static_cast<uint32_t>(args.num("seed", 1));
    const std::string out = args.str("out", "");
    if (out.empty()) {
        std::cerr << "usage: VoxPathOffline synth --out FILE.wav [...]\n";
        return 2;
    }
    const SynthVowel s = synthesizeVowel(spec);
    writeWav(out, s.samples, spec.sampleRate);
    std::printf("{\"file\": \"%s\", \"true_jitter_local\": %.9g, \"true_shimmer_local\": %.9g}\n", out.c_str(),
                s.trueJitterLocal, s.trueShimmerLocal);
    return 0;
}

struct Check {
    int failures = 0;
    void expect(bool ok, const std::string& what) {
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
        if (!ok) ++failures;
    }
};

std::string fmt(const char* f, double a, double b = 0, double c = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

int cmdSelftest(const Args& args) {
    auto model = loadModel(args, args.has("model"));
    Check check;
    const double fs = 44100.0;

    struct Case {
        const char* name;
        double f0, jitter, shimmer, hnr;
    };
    const std::vector<Case> cases = {
        {"clean 120 Hz", 120, 0.0, 0.0, 200},   {"jitter 0.5%", 120, 0.5, 0.0, 200},
        {"jitter 1%", 120, 1.0, 0.0, 200},      {"jitter 2%", 120, 2.0, 0.0, 200},
        {"shimmer 2%", 120, 0.0, 2.0, 200},     {"shimmer 4%", 120, 0.0, 4.0, 200},
        {"shimmer 8%", 120, 0.0, 8.0, 200},     {"HNR 30 dB", 120, 0.0, 0.0, 30},
        {"HNR 20 dB", 120, 0.0, 0.0, 20},       {"HNR 10 dB", 120, 0.0, 0.0, 10},
        {"clean 220 Hz", 220, 0.0, 0.0, 200},   {"220 Hz jitter 1%", 220, 1.0, 0.0, 200},
        {"typical healthy", 200, 0.25, 2.0, 25}, {"typical PD-like", 130, 0.9, 6.0, 15},
    };

    std::printf("%-18s %8s %8s %9s %9s %9s %8s %7s %8s\n", "case", "F0", "trueJit", "jitter%", "trueShim",
                "shimmer%", "HNR dB", "valid", "P(PD)");
    std::map<std::string, VoiceFeatures> results;
    std::map<std::string, SynthVowel> synths;
    FeatureExtractor extractor(fs);
    double slowestMs = 0.0;
    for (const Case& c : cases) {
        VowelSpec spec;
        spec.sampleRate = fs;
        spec.f0Hz = c.f0;
        spec.jitterPct = c.jitter;
        spec.shimmerPct = c.shimmer;
        spec.hnrDb = c.hnr;
        spec.seed = 7;
        const SynthVowel s = synthesizeVowel(spec);
        const auto t0 = std::chrono::steady_clock::now();
        const VoiceFeatures v = extractor.analyzeRecording(s.samples.data(), s.samples.size());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        slowestMs = std::max(slowestMs, ms);
        const double prob = (model && v.valid) ? model->predict(toModelInput(v)) : -1.0;
        std::printf("%-18s %8.2f %8.3f %9.3f %9.3f %9.3f %8.2f %7s %8.3f\n", c.name, v.f0MeanHz,
                    s.trueJitterLocal * 100, v.jitterLocal * 100, s.trueShimmerLocal * 100, v.shimmerLocal * 100,
                    v.hnrDb, v.valid ? "yes" : "no", prob);
        results[c.name] = v;
        synths.emplace(c.name, s);
        if (model) check.expect(!v.valid || (prob >= 0.0 && prob <= 1.0), std::string(c.name) + ": probability in [0,1]");
    }
    std::printf("slowest whole-recording analysis (3 s audio): %.1f ms\n\n", slowestMs);

    for (const Case& c : cases) {
        check.expect(results[c.name].valid, std::string(c.name) + ": valid analysis");
        const double f0 = results[c.name].f0MeanHz;
        check.expect(std::abs(f0 / c.f0 - 1.0) < 0.01,
                     std::string(c.name) + fmt(": F0 %.2f Hz within 1%% of %.0f Hz", f0, c.f0));
    }

    check.expect(results["clean 120 Hz"].jitterLocal < 0.0005,
                 fmt("clean vowel jitter %.4f%% below 0.05%% floor", results["clean 120 Hz"].jitterLocal * 100));
    check.expect(results["clean 120 Hz"].shimmerLocal < 0.005,
                 fmt("clean vowel shimmer %.4f%% below 0.5%% floor", results["clean 120 Hz"].shimmerLocal * 100));
    // Praat's cc pulse method (which the dataset used, and which we mirror) centres a
    // one-period window on each pulse, so every measured period blends two source
    // periods. For independent per-cycle jitter that reads as roughly half the
    // source value; Praat itself shows the same ratio on these signals
    // (scripts/check_extractor_parity.py). Check scaling, not absolute equality.
    for (const char* name : {"jitter 0.5%", "jitter 1%", "jitter 2%", "220 Hz jitter 1%"}) {
        const double truth = synths.at(name).trueJitterLocal;
        const double got = results[name].jitterLocal;
        const double ratio = got / truth;
        check.expect(ratio > 0.4 && ratio < 0.6,
                     std::string(name) + fmt(": measured/source jitter %.3f (Praat-style window averaging ~0.47)",
                                             ratio));
    }
    const double j05 = results["jitter 0.5%"].jitterLocal, j1 = results["jitter 1%"].jitterLocal,
                 j2 = results["jitter 2%"].jitterLocal;
    check.expect(j1 / j05 > 1.8 && j1 / j05 < 2.2 && j2 / j1 > 1.8 && j2 / j1 < 2.2,
                 fmt("jitter scales linearly with source jitter (x%.2f, x%.2f)", j1 / j05, j2 / j1));
    check.expect(results["shimmer 2%"].shimmerLocal < results["shimmer 4%"].shimmerLocal &&
                     results["shimmer 4%"].shimmerLocal < results["shimmer 8%"].shimmerLocal,
                 "shimmer increases with source amplitude perturbation");
    check.expect(results["HNR 30 dB"].hnrDb > results["HNR 20 dB"].hnrDb &&
                     results["HNR 20 dB"].hnrDb > results["HNR 10 dB"].hnrDb,
                 "HNR decreases as noise is added");
    for (const char* name : {"HNR 30 dB", "HNR 20 dB", "HNR 10 dB"}) {
        const double target = name[4] == '3' ? 30 : (name[4] == '2' ? 20 : 10);
        check.expect(std::abs(results[name].hnrDb - target) < 3.0,
                     std::string(name) + fmt(": measured %.2f dB within 3 dB", results[name].hnrDb));
    }

    // Streaming path: feed 1024-sample chunks like the live engine and compare
    // the final 2 s window with whole-buffer analysis of the same 2 s.
    {
        const SynthVowel& s = synths.at("typical PD-like");
        FeatureExtractor streaming(fs);
        FrameFeatures last;
        for (std::size_t i = 0; i + 1024 <= s.samples.size(); i += 1024) {
            const FrameFeatures f = streaming.analyze(s.samples.data() + i, 1024);
            if (f.updated) last = f;
        }
        const std::size_t consumed = (s.samples.size() / 1024) * 1024;
        const std::size_t window = static_cast<std::size_t>(2.0 * fs);
        // `last` was computed at the most recent hop boundary, which may be before `consumed`.
        check.expect(last.voice.valid, "streaming analysis produced a valid window");
        FeatureExtractor offline(fs);
        const VoiceFeatures ref = offline.analyzeRecording(s.samples.data() + consumed - window, window);
        check.expect(std::abs(last.voice.jitterLocal / ref.jitterLocal - 1.0) < 0.25 &&
                         std::abs(last.voice.shimmerLocal / ref.shimmerLocal - 1.0) < 0.25,
                     fmt("streaming jitter %.3f%% / shimmer %.3f%% agree with offline window", last.voice.jitterLocal * 100,
                         last.voice.shimmerLocal * 100));
        check.expect(last.f0 > 0.0, fmt("instantaneous F0 readout %.1f Hz", last.f0));
    }

    std::printf("\n%s: %d failure(s)\n", check.failures == 0 ? "SELFTEST OK" : "SELFTEST FAILED", check.failures);
    return check.failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    const Args args = parseArgs(argc, argv);
    try {
        if (args.command == "analyze") return cmdAnalyze(args);
        if (args.command == "synth") return cmdSynth(args);
        if (args.command == "selftest") return cmdSelftest(args);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    std::cerr << "usage: VoxPathOffline {analyze|synth|selftest} ...\n";
    return 2;
}
