// Thin CLI wrapper around the in-process vk_ace_decoder C-ABI library.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

#include "vk_ace_decoder_ext.h"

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

static int run_decoder(const std::string& bin_path, const std::string& lat_path, const std::string& out_path, int repeats, int mode, int frames) {
    const bool is_256 = (frames == 256);
    const size_t lat_floats = is_256 ? VK_ACE_DECODER_LATENT_FLOATS_256 : VK_ACE_DECODER_LATENT_FLOATS;
    const size_t spec_floats = is_256 ? VK_ACE_DECODER_SPEC_FLOATS_256 : VK_ACE_DECODER_SPEC_FLOATS;
    const std::vector<uint8_t> blob = read_file_bytes(bin_path);
    std::vector<float> latent(lat_floats);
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
    std::unique_ptr<VkAceDecoderHandle, decltype(&vk_ace_decoder_close)> handle(
        vk_ace_decoder_open_memory(blob.data(), blob.size(), mode, err, sizeof(err)),
        &vk_ace_decoder_close
    );
    if (!handle) {
        throw std::runtime_error(std::string("vk_ace_decoder_open_memory failed: ") + err);
    }
    const double load_ms = now_ms() - t0;

    std::vector<float> spectrum(spec_floats);
    for (int rep = 0; rep < repeats; ++rep) {
        const double ts = now_ms();
        const int32_t rc = is_256
            ? vk_ace_decoder_decode_256(handle.get(), latent.data(), latent.size(), spectrum.data(), spectrum.size(), err, sizeof(err))
            : vk_ace_decoder_decode_128(handle.get(), latent.data(), latent.size(), spectrum.data(), spectrum.size(), err, sizeof(err));
        if (rc != VK_ACE_OK) {
            throw std::runtime_error(std::string(is_256 ? "vk_ace_decoder_decode_256" : "vk_ace_decoder_decode_128") +
                                     " failed (" + std::to_string(rc) + "): " + err);
        }
        const double infer_ms = now_ms() - ts;
        if (is_256) {
            std::printf("vk_decoder frames=256 mode=%d run=%d load_ms=%.1f infer_ms=%.1f rtf_256f=%.3f rtf_stride224=%.3f\n",
                        mode, rep, load_ms, infer_ms, (infer_ms / 1000.0) / 10.24, (infer_ms / 1000.0) / 8.96);
        } else {
            std::printf("vk_decoder mode=%d run=%d load_ms=%.1f infer_ms=%.1f rtf_128f=%.3f rtf_stride96=%.3f\n",
                        mode, rep, load_ms, infer_ms, (infer_ms / 1000.0) / 5.12, (infer_ms / 1000.0) / 3.84);
        }
        std::fflush(stdout);
    }
    handle.reset();

    std::ofstream out(out_path, std::ios::binary);
    if (!out || !out.write(reinterpret_cast<const char*>(spectrum.data()), static_cast<std::streamsize>(spectrum.size() * sizeof(float)))) {
        throw std::runtime_error("Failed writing output spectrum: " + out_path);
    }
    return 0;
}

int main(int argc, char** argv) {
    std::vector<const char*> pos;
    int frames = 128;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--frames") {
            if (i + 1 >= argc || !parse_int_arg(argv[i + 1], &frames) || (frames != 128 && frames != 256)) {
                std::fprintf(stderr, "Invalid --frames value (expected 128 or 256)\n");
                return 2;
            }
            ++i;
        } else {
            pos.push_back(argv[i]);
        }
    }
    if (pos.size() < 3) {
        std::fprintf(stderr, "Usage: %s <decoder_fp16.bin> <latent.f32> <spectrum.f32> [repeats=3] [mode=0(0:fp32,1:mix,2:fp16)] [--frames 128|256]\n", argv[0]);
        return 2;
    }
    int repeats = 3, mode = 0;
    if (pos.size() >= 4 && (!parse_int_arg(pos[3], &repeats) || repeats < 1)) { std::fprintf(stderr, "Invalid repeats: %s\n", pos[3]); return 2; }
    if (pos.size() >= 5 && (!parse_int_arg(pos[4], &mode) || mode < 0 || mode > 2)) { std::fprintf(stderr, "Invalid mode: %s\n", pos[4]); return 2; }
    try { return run_decoder(pos[0], pos[1], pos[2], repeats, mode, frames); }
    catch (const std::exception& e) { std::fprintf(stderr, "Error: %s\n", e.what()); return 1; }
}
