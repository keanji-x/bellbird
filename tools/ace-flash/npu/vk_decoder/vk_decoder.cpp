// Thin CLI wrapper around the in-process vk_ace_decoder C-ABI library.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

#include "vk_ace_decoder.h"

static double now_ms() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static bool parse_int_arg(const char* s, int* out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < -2147483648L || v > 2147483647L) return false;
    *out = static_cast<int>(v);
    return true;
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open file: " + path);
    const std::streamoff sz = f.tellg();
    if (sz <= 0) throw std::runtime_error("empty or unreadable file: " + path);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("failed reading file: " + path);
    }
    return buf;
}

static int run_decoder(const std::string& bin_path, const std::string& lat_path, const std::string& out_path, int repeats, int mode) {
    const std::vector<uint8_t> blob = read_file_bytes(bin_path);
    std::vector<float> latent(VK_ACE_DECODER_LATENT_FLOATS);
    {
        std::ifstream lf(lat_path, std::ios::binary | std::ios::ate);
        const std::streamoff expected = static_cast<std::streamoff>(latent.size() * sizeof(float));
        if (!lf || lf.tellg() != expected) {
            throw std::runtime_error("Invalid latent file (expected " + std::to_string(expected) + " bytes): " + lat_path);
        }
        lf.seekg(0);
        if (!lf.read(reinterpret_cast<char*>(latent.data()), expected)) {
            throw std::runtime_error("Failed reading latent file: " + lat_path);
        }
    }

    char err[512] = {};
    const double t0 = now_ms();
    VkAceDecoderHandle* handle = vk_ace_decoder_open_memory(blob.data(), blob.size(), mode, err, sizeof(err));
    if (!handle) {
        throw std::runtime_error(std::string("vk_ace_decoder_open_memory failed: ") + err);
    }
    const double load_ms = now_ms() - t0;

    std::vector<float> spectrum(VK_ACE_DECODER_SPEC_FLOATS);
    try {
        for (int rep = 0; rep < repeats; ++rep) {
            const double ts = now_ms();
            const int32_t rc = vk_ace_decoder_decode_128(
                handle, latent.data(), latent.size(), spectrum.data(), spectrum.size(), err, sizeof(err)
            );
            if (rc != VK_ACE_OK) {
                throw std::runtime_error(std::string("vk_ace_decoder_decode_128 failed (") + std::to_string(rc) + "): " + err);
            }
            const double infer_ms = now_ms() - ts;
            std::printf("vk_decoder mode=%d run=%d load_ms=%.1f infer_ms=%.1f rtf_128f=%.3f rtf_stride96=%.3f\n",
                        mode, rep, load_ms, infer_ms, (infer_ms / 1000.0) / 5.12, (infer_ms / 1000.0) / 3.84);
            std::fflush(stdout);
        }
    } catch (...) {
        vk_ace_decoder_close(handle);
        throw;
    }
    vk_ace_decoder_close(handle);

    std::ofstream out(out_path, std::ios::binary);
    if (!out || !out.write(reinterpret_cast<const char*>(spectrum.data()), static_cast<std::streamsize>(spectrum.size() * sizeof(float)))) {
        throw std::runtime_error("Failed writing output spectrum: " + out_path);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <decoder_fp16.bin> <latent.f32> <spectrum.f32> [repeats=3] [mode=0(0:fp32,1:mix,2:fp16)]\n", argv[0]);
        return 2;
    }
    int repeats = 3, mode = 0;
    if (argc >= 5 && (!parse_int_arg(argv[4], &repeats) || repeats < 1)) { std::fprintf(stderr, "Invalid repeats: %s\n", argv[4]); return 2; }
    if (argc >= 6 && (!parse_int_arg(argv[5], &mode) || mode < 0 || mode > 2)) { std::fprintf(stderr, "Invalid mode: %s\n", argv[5]); return 2; }
    try { return run_decoder(argv[1], argv[2], argv[3], repeats, mode); }
    catch (const std::exception& e) { std::fprintf(stderr, "Error: %s\n", e.what()); return 1; }
}
