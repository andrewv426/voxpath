#pragma once

// Minimal RIFF/WAVE reader and writer for the offline tools.
// Reads 16/24/32-bit PCM and 32-bit float; multi-channel input is averaged to mono.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace VoxPath {

struct WavData {
    double sampleRate = 0.0;
    std::vector<float> samples;  // mono, [-1, 1]
};

inline WavData readWav(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u16 = [&](std::size_t o) { uint16_t v; std::memcpy(&v, &bytes[o], 2); return v; };
    auto u32 = [&](std::size_t o) { uint32_t v; std::memcpy(&v, &bytes[o], 4); return v; };
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(&bytes[8], "WAVE", 4) != 0) {
        throw std::runtime_error(path + " is not a RIFF/WAVE file");
    }

    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    std::size_t dataOffset = 0, dataSize = 0;
    for (std::size_t o = 12; o + 8 <= bytes.size();) {
        const std::size_t payload = o + 8;
        const std::size_t available = bytes.size() - payload;
        const uint32_t size = u32(o + 4);
        if (std::memcmp(&bytes[o], "fmt ", 4) == 0) {
            if (size < 16 || size > available) throw std::runtime_error(path + ": truncated WAV format chunk");
            format = u16(payload);
            channels = u16(payload + 2);
            rate = u32(payload + 4);
            bits = u16(payload + 14);
            if (format == 0xFFFE && size >= 40) format = u16(payload + 24);  // WAVE_FORMAT_EXTENSIBLE
        } else if (std::memcmp(&bytes[o], "data", 4) == 0) {
            dataOffset = payload;
            dataSize = std::min<std::size_t>(size, available);
        }
        if (size > available) break;
        o = payload + size + (size & 1);
    }
    if (dataOffset == 0 || channels == 0) throw std::runtime_error(path + ": missing fmt or data chunk");
    if (rate == 0) throw std::runtime_error(path + ": invalid WAV sample rate");
    const bool isFloat = format == 3 && bits == 32;
    const bool isPcm = format == 1 && (bits == 16 || bits == 24 || bits == 32);
    if (!isFloat && !isPcm) throw std::runtime_error(path + ": unsupported WAV encoding");

    const std::size_t bytesPerSample = bits / 8;
    const std::size_t frames = dataSize / (bytesPerSample * channels);
    WavData wav;
    wav.sampleRate = rate;
    wav.samples.resize(frames);
    for (std::size_t f = 0; f < frames; ++f) {
        double sum = 0.0;
        for (std::size_t c = 0; c < channels; ++c) {
            const char* p = &bytes[dataOffset + (f * channels + c) * bytesPerSample];
            double v = 0.0;
            if (isFloat) {
                float x;
                std::memcpy(&x, p, 4);
                v = x;
            } else if (bits == 16) {
                int16_t x;
                std::memcpy(&x, p, 2);
                v = x / 32768.0;
            } else if (bits == 24) {
                int32_t x = (static_cast<uint8_t>(p[0]) | (static_cast<uint8_t>(p[1]) << 8) |
                             (static_cast<int8_t>(p[2]) * 65536));
                v = x / 8388608.0;
            } else {
                int32_t x;
                std::memcpy(&x, p, 4);
                v = x / 2147483648.0;
            }
            sum += v;
        }
        wav.samples[f] = static_cast<float>(sum / channels);
    }
    return wav;
}

/** Writes mono 32-bit float WAV. */
inline void writeWav(const std::string& path, const std::vector<float>& samples, double sampleRate) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write " + path);
    auto put32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto put16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
    const uint32_t dataBytes = static_cast<uint32_t>(samples.size() * 4);
    out.write("RIFF", 4);
    put32(36 + dataBytes);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    put32(16);
    put16(3);  // IEEE float
    put16(1);
    put32(static_cast<uint32_t>(sampleRate));
    put32(static_cast<uint32_t>(sampleRate) * 4);
    put16(4);
    put16(32);
    out.write("data", 4);
    put32(dataBytes);
    out.write(reinterpret_cast<const char*>(samples.data()), dataBytes);
}

} // namespace VoxPath
