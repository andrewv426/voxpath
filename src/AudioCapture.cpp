#include "AudioCapture.h"
#include <iostream>

namespace VoxPath {

AudioCapture::AudioCapture(RingBuffer<float>& buffer, double sampleRate, unsigned long framesPerBuffer)
    : ringBuffer_(buffer), stream_(nullptr), sampleRate_(sampleRate), framesPerBuffer_(framesPerBuffer) {
    
    PaError err = Pa_Initialize();
    if (err != paNoError) {
        throw std::runtime_error("PortAudio Initialize failed: " + std::string(Pa_GetErrorText(err)));
    }

    PaStreamParameters inputParameters;
    inputParameters.device = Pa_GetDefaultInputDevice();
    if (inputParameters.device == paNoDevice) {
        throw std::runtime_error("No default input device found.");
    }
    inputParameters.channelCount = 1; // Mono
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = Pa_GetDeviceInfo(inputParameters.device)->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    err = Pa_OpenStream(
        &stream_,
        &inputParameters,
        nullptr, // No output
        sampleRate_,
        framesPerBuffer_,
        paClipOff, // We want raw audio
        &AudioCapture::paCallback,
        this
    );

    if (err != paNoError) {
        throw std::runtime_error("PortAudio OpenStream failed: " + std::string(Pa_GetErrorText(err)));
    }
}

AudioCapture::~AudioCapture() {
    stop();
    if (stream_) {
        Pa_CloseStream(stream_);
    }
    Pa_Terminate();
}

void AudioCapture::start() {
    if (stream_ && !isActive()) {
        PaError err = Pa_StartStream(stream_);
        if (err != paNoError) {
            throw std::runtime_error("PortAudio StartStream failed: " + std::string(Pa_GetErrorText(err)));
        }
    }
}

void AudioCapture::stop() {
    if (stream_ && isActive()) {
        Pa_StopStream(stream_);
    }
}

bool AudioCapture::isActive() const {
    if (!stream_) return false;
    return Pa_IsStreamActive(stream_) == 1;
}

int AudioCapture::paCallback(const void* inputBuffer, void* outputBuffer,
                             unsigned long framesPerBuffer,
                             const PaStreamCallbackTimeInfo* timeInfo,
                             PaStreamCallbackFlags statusFlags,
                             void* userData) {
    auto* self = static_cast<AudioCapture*>(userData);
    const float* in = static_cast<const float*>(inputBuffer);

    // Write to lock-free ring buffer
    // Note: In a real-time thread, we should avoid logging or complex logic.
    // If write fails (buffer full), we drop frames (overrun).
    
    if (inputBuffer == nullptr) {
        // Input underflow or silent
        // We could write zeros, but for now we just ignore
        return paContinue;
    }

    // Attempt to write all frames
    size_t written = self->ringBuffer_.write(in, framesPerBuffer);
    
    // If written < framesPerBuffer, we have a buffer overrun condition.
    // In a production system we might increment a counter here.

    return paContinue;
}

} // namespace VoxPath
