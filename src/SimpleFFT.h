#pragma once

#include <vector>
#include <complex>
#include <cmath>
#include <cstddef>
#include <utility>

// Simple Cooley-Tukey FFT implementation for power-of-2 sizes
// We use this for Wasm builds to avoid linking full FFTW3.
// Iterative and in-place, so it does not allocate per call (the voice
// analyzer runs ~100 of these per analysis window).
namespace VoxPath {

class SimpleFFT {
public:
    using Complex = std::complex<float>;

    static void fft(std::vector<Complex>& x) {
        const size_t n = x.size();
        if (n <= 1) return;

        // Bit-reversal permutation
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(x[i], x[j]);
        }

        // Butterflies. Twiddles advance in double precision so the
        // recurrence error stays far below float resolution.
        for (size_t len = 2; len <= n; len <<= 1) {
            const double angle = -2.0 * 3.14159265358979323846 / static_cast<double>(len);
            const std::complex<double> wStep(std::cos(angle), std::sin(angle));
            const size_t half = len / 2;
            std::complex<double> w(1.0, 0.0);
            for (size_t k = 0; k < half; ++k) {
                const Complex wf(static_cast<float>(w.real()), static_cast<float>(w.imag()));
                for (size_t i = k; i < n; i += len) {
                    const Complex u = x[i];
                    const Complex t = wf * x[i + half];
                    x[i] = u + t;
                    x[i + half] = u - t;
                }
                w *= wStep;
            }
        }
    }
};

} // namespace VoxPath
