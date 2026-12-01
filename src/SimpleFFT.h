#pragma once

#include <vector>
#include <complex>
#include <cmath>

// Simple Cooleey-Tukey FFT implementation for power-of-2 sizes
// We use this for Wasm builds to avoid linking full FFTW3
namespace VoxPath {

class SimpleFFT {
public:
    using Complex = std::complex<float>;

    static void fft(std::vector<Complex>& x) {
        size_t N = x.size();
        if (N <= 1) return;

        std::vector<Complex> even(N / 2);
        std::vector<Complex> odd(N / 2);

        for (size_t i = 0; i < N / 2; ++i) {
            even[i] = x[2 * i];
            odd[i] = x[2 * i + 1];
        }

        fft(even);
        fft(odd);

        for (size_t k = 0; k < N / 2; ++k) {
            Complex t = std::polar(1.0f, -2.0f * 3.14159265f * k / N) * odd[k];
            x[k] = even[k] + t;
            x[k + N / 2] = even[k] - t;
        }
    }
};

} // namespace VoxPath
