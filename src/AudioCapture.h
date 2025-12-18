#pragma once

#include "RingBuffer.h"
#include <portaudio.h>
#include <memory>
#include <stdexcept>
#include <iostream>

namespace VoxPath {

/**
 * @brief Handles audio input using PortAudio and writes to a lock-free RingBuffer.
 */
class AudioCapture {
public:
    /**
     * @brief Construct a new Audio Capture object
     * 
     * @param buffer Reference to the shared RingBuffer instance.
     * @param sampleRate Desired sample rate (e.g., 44100.0).
     * @param framesPerBuffer Desired buffer size per callback (e.g., 256).
     */
    AudioCapture(RingBuffer<float>& buffer, double sampleRate = 44100.0, unsigned long framesPerBuffer = 256);

    ~AudioCapture();

    /**
     * @brief Starts the audio stream.
     * @throws std::runtime_error if PortAudio fails to start.
     */
    void start();

    /**
     * @brief Stops the audio stream.
     */
    void stop();

    /**
     * @brief Checks if the stream is active.
     */
    bool isActive() const;

private:
    // PortAudio callback function
    static int paCallback(const void* inputBuffer, void* outputBuffer,
                          unsigned long framesPerBuffer,
                          const PaStreamCallbackTimeInfo* timeInfo,
                          PaStreamCallbackFlags statusFlags,
                          void* userData);

    RingBuffer<float>& ringBuffer_;
    PaStream* stream_;
    double sampleRate_;
    unsigned long framesPerBuffer_;
};

} // namespace VoxPath
