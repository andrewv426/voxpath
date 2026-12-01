#include "Autocorrelator.h"

#include <algorithm>

#ifdef __EMSCRIPTEN__
#include "SimpleFFT.h"
#endif

namespace VoxPath {

namespace {
int nextPowerOfTwo(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}
} // namespace

Autocorrelator::Autocorrelator(int frameLength, int maxLag)
    : frameLength_(frameLength),
      maxLag_(maxLag),
      // Zero-pad so lags up to maxLag do not wrap around.
      fftSize_(nextPowerOfTwo(frameLength + maxLag + 1)) {
#ifdef __EMSCRIPTEN__
    buffer_.resize(fftSize_);
#else
    real_ = fftwf_alloc_real(fftSize_);
    spectrum_ = fftwf_alloc_complex(fftSize_ / 2 + 1);
    forward_ = fftwf_plan_dft_r2c_1d(fftSize_, real_, spectrum_, FFTW_ESTIMATE);
    inverse_ = fftwf_plan_dft_c2r_1d(fftSize_, spectrum_, real_, FFTW_ESTIMATE);
#endif
}

Autocorrelator::~Autocorrelator() {
#ifndef __EMSCRIPTEN__
    if (forward_) fftwf_destroy_plan(forward_);
    if (inverse_) fftwf_destroy_plan(inverse_);
    if (real_) fftwf_free(real_);
    if (spectrum_) fftwf_free(spectrum_);
#endif
}

void Autocorrelator::compute(const float* frame, float* out) {
    const float scale = 1.0f / static_cast<float>(fftSize_);
#ifdef __EMSCRIPTEN__
    for (int i = 0; i < fftSize_; ++i) {
        buffer_[i] = std::complex<float>(i < frameLength_ ? frame[i] : 0.0f, 0.0f);
    }
    SimpleFFT::fft(buffer_);
    // The power spectrum is real and even, so a forward FFT of it equals
    // N times its inverse FFT: no separate inverse transform is needed.
    for (int i = 0; i < fftSize_; ++i) {
        buffer_[i] = std::complex<float>(std::norm(buffer_[i]), 0.0f);
    }
    SimpleFFT::fft(buffer_);
    for (int k = 0; k <= maxLag_; ++k) out[k] = buffer_[k].real() * scale;
#else
    std::copy(frame, frame + frameLength_, real_);
    std::fill(real_ + frameLength_, real_ + fftSize_, 0.0f);
    fftwf_execute(forward_);
    const int bins = fftSize_ / 2 + 1;
    for (int i = 0; i < bins; ++i) {
        const float re = spectrum_[i][0];
        const float im = spectrum_[i][1];
        spectrum_[i][0] = re * re + im * im;
        spectrum_[i][1] = 0.0f;
    }
    fftwf_execute(inverse_);
    for (int k = 0; k <= maxLag_; ++k) out[k] = real_[k] * scale;
#endif
}

} // namespace VoxPath
