#pragma once

#include <complex>
#include <vector>
#ifndef __EMSCRIPTEN__
    #include <fftw3.h>
#endif

namespace VoxPath {

/**
 * @brief Autocorrelation of a real frame via the Wiener-Khinchin theorem
 *        (FFT -> power spectrum -> inverse FFT).
 *
 * Native builds use FFTW3; Wasm builds use SimpleFFT. Buffers and plans are
 * allocated once in the constructor, so compute() does not allocate.
 */
class Autocorrelator {
public:
    /**
     * @param frameLength Number of input samples per frame.
     * @param maxLag Largest lag that must be free of circular wrap-around.
     */
    Autocorrelator(int frameLength, int maxLag);
    ~Autocorrelator();

    Autocorrelator(const Autocorrelator&) = delete;
    Autocorrelator& operator=(const Autocorrelator&) = delete;

    /**
     * @brief Compute r[k] = sum_i frame[i] * frame[i + k] for k in [0, maxLag].
     * @param frame frameLength samples (already windowed).
     * @param out Receives maxLag + 1 values.
     */
    void compute(const float* frame, float* out);

    int fftSize() const { return fftSize_; }

private:
    int frameLength_;
    int maxLag_;
    int fftSize_;

#ifdef __EMSCRIPTEN__
    std::vector<std::complex<float>> buffer_;
#else
    float* real_ = nullptr;
    fftwf_complex* spectrum_ = nullptr;
    fftwf_plan forward_ = nullptr;
    fftwf_plan inverse_ = nullptr;
#endif
};

} // namespace VoxPath
