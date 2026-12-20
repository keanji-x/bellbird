#pragma once
// Synthesis glue for one ACE Flash window. Input [side, real/imag, frame, bin].
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Complex = std::complex<double>;
constexpr int N = 4096, bins = N / 2, hop = 480, steps = 512;
constexpr double pi = 3.14159265358979323846;
using Spectrum = std::array<Complex, N>;

void inverse_fft(Spectrum& x) {
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (int length = 2; length <= N; length *= 2) {
        const auto root = std::polar(1., 2 * pi / length);
        for (int p = 0; p < N; p += length) {
            Complex w(1, 0);
            for (int k = 0; k < length / 2; ++k) {
                const auto a = x[p + k], b = w * x[p + k + length / 2];
                x[p + k] = a + b;
                x[p + k + length / 2] = a - b;
                w *= root;
            }
        }
    }
}

void little(std::ostream& out, uint32_t value, int bytes) {
    for (int k = 0; k < bytes; ++k) out.put(static_cast<char>((value >> (8 * k)) & 255));
}
}  // namespace

static std::vector<double> inverse_audio(const std::vector<float>& values) {
    if (values.size() != 4 * steps * bins) throw std::runtime_error("Invalid spectrum shape");
    Spectrum x;
    std::array<double, N> window;
    for (int i = 0; i < N; ++i) window[i] = 0.5 - 0.5 * std::cos(2 * pi * i / N);
    constexpr int samples = steps * hop;
    std::vector<double> wav(samples * 2);
    double peak = 0;
    for (int side = 0; side < 2; ++side) {
        std::vector<double> total(samples + N), norm(samples + N);
        for (int frame = 0; frame < steps; ++frame) {
            const auto p = values.data() + (side * 2 * steps + frame) * bins;
            for (int i = 0; i < bins; ++i) x[i] = Complex(p[i], p[i + steps * bins]);
            x[bins] = 0;
            for (int i = 1; i < bins; ++i) x[N - i] = std::conj(x[i]);
            inverse_fft(x);
            for (int i = 0; i < N; ++i) {
                total[frame * hop + i] += x[i].real() * window[i] / N;
                norm[frame * hop + i] += window[i] * window[i];
            }
        }
        for (int i = 0; i < samples; ++i) {
            const double value = total[i + bins] / norm[i + bins];
            peak = std::max(peak, std::abs(value));
            wav[i * 2 + side] = value;
        }
    }
    if (!(peak > 0) || !std::isfinite(peak)) throw std::runtime_error("Invalid PCM");
    return wav;
}

static void write_stereo(const std::string& path, const std::vector<double>& wav) {
    if (wav.empty() || wav.size() % 2 || wav.size() > ((UINT32_MAX - 36) / 2))
        throw std::runtime_error("Invalid waveform size");
    uint32_t samples = wav.size() / 2;
    double peak = 0;
    for (const auto v : wav) {
        if (!std::isfinite(v)) throw std::runtime_error("Nonfinite waveform");
        peak = std::max(peak, std::abs(v));
    }
    if (!(peak > 0)) throw std::runtime_error("Silent waveform");
    const double gain = std::min(1., 0.95 / peak);
    std::ofstream out(path, std::ios::binary);
    out.write("RIFF", 4);
    little(out, 36 + samples * 4, 4);
    out.write("WAVEfmt ", 8);
    little(out, 16, 4);
    little(out, 1, 2);
    little(out, 2, 2);
    little(out, 48000, 4);
    little(out, 192000, 4);
    little(out, 4, 2);
    little(out, 16, 2);
    out.write("data", 4);
    little(out, samples * 4, 4);
    for (auto v : wav) little(out, static_cast<uint16_t>(std::lrint(v * gain * 32768.)), 2);
    out.close();
    if (!out) throw std::runtime_error("Failed to save WAV");
    std::cout << "pcm_frames=" << samples << " gain=" << gain << std::endl;
}
