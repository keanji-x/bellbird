// Shared graph-bound QNN context cache identity helper (C++17, zero external dependencies).
// Binds every cached `.qnnctx` to:
//   - model fingerprint (16 bytes)
//   - subgraph ID (e.g. "voxcpm2.locdit.b1")
//   - Hexagon HTP architecture (HAL-authoritative)
//   - ORT API version + QNN HTP runtime library identity
//   - full source ONNX graph bytes (+ external `.onnx.data` bytes if present)
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1 << 6)
#endif
#define VOICE_QNN_ARM64_SHA2_SUPPORT 1
#else
#define VOICE_QNN_ARM64_SHA2_SUPPORT 0
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace voice_qnn {

// Non-symlink regular-file open helper (O_NOFOLLOW prevents symlink traversal/swap attacks).
inline int open_regular_nofollow(const std::string& path, struct stat* st_out) {
    struct stat lst {};
    if (::lstat(path.c_str(), &lst) != 0 || !S_ISREG(lst.st_mode)) {
        return -1;
    }
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat fst {};
    if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) ||
        fst.st_dev != lst.st_dev || fst.st_ino != lst.st_ino) {
        ::close(fd);
        return -1;
    }
    if (st_out) *st_out = fst;
    return fd;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() noexcept {
        if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

// Retry POSIX ::read(2) across signal interruptions (EINTR).
inline ssize_t read_retry_eintr(int fd, void* buf, size_t len) noexcept {
    while (true) {
        const ssize_t rc = ::read(fd, buf, len);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        return rc;
    }
}

inline bool file_readable_regular(const std::string& path) {
    int fd = open_regular_nofollow(path, nullptr);
    if (fd < 0) return false;
    ::close(fd);
    return true;
}

inline bool file_nonempty_regular(const std::string& path) {
    struct stat st {};
    int fd = open_regular_nofollow(path, &st);
    if (fd < 0) return false;
    ::close(fd);
    return st.st_size > 0;
}

inline std::string join_path_simple(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

inline std::string hex_fingerprint16(const uint8_t fp[16]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (size_t i = 0; i < 16; ++i) {
        out[2 * i] = kHex[(fp[i] >> 4) & 0x0F];
        out[2 * i + 1] = kHex[fp[i] & 0x0F];
    }
    return out;
}

// Self-contained FIPS 180-4 SHA-256.
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_bytes_ += len;
        size_t off = 0;
        if (buf_len_ > 0 && buf_len_ < 64) {
            const size_t take = std::min(len, static_cast<size_t>(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64) {
                compress_blocks(buf_, 1);
                buf_len_ = 0;
            }
        }
        const size_t full_blocks = (len - off) / 64;
        if (full_blocks > 0) {
            compress_blocks(data + off, full_blocks);
            off += full_blocks * 64;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_, data + off, buf_len_);
        }
    }

    void update_str(const std::string& s) {
        const uint64_t n = static_cast<uint64_t>(s.size());
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((n >> (8 * i)) & 0xFFu);
        update(le, 8);
        if (!s.empty()) {
            update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        }
    }

    bool update_fd(int fd) {
        if (fd < 0) return false;
        std::vector<uint8_t> chunk(1u << 20);  // 1 MiB streaming buffer
        while (true) {
            const ssize_t got = read_retry_eintr(fd, chunk.data(), chunk.size());
            if (got > 0) {
                update(chunk.data(), static_cast<size_t>(got));
            } else if (got == 0) {
                return true;
            } else {
                return false;
            }
        }
    }

    bool update_file(const std::string& path) {
        ScopedFd fd(open_regular_nofollow(path, nullptr));
        if (fd.fd < 0) return false;
        return update_fd(fd.fd);
    }

    bool update_file_fingerprint(const std::string& path) {
        struct stat st {};
        ScopedFd fd(open_regular_nofollow(path, &st));
        if (fd.fd < 0 || st.st_size < 0) return false;
        const uint64_t sz = static_cast<uint64_t>(st.st_size);
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((sz >> (8 * i)) & 0xFFu);
        update(le, 8);
        uint8_t sample[4096];
        const size_t head_target = std::min<size_t>(static_cast<size_t>(sz), sizeof(sample));
        size_t head_read = 0;
        while (head_read < head_target) {
            const ssize_t r = read_retry_eintr(fd.fd, sample + head_read, head_target - head_read);
            if (r <= 0) {
                return false;
            }
            head_read += static_cast<size_t>(r);
        }
        if (head_read > 0) update(sample, head_read);
        if (st.st_size > static_cast<off_t>(sizeof(sample))) {
            const off_t tail_off = st.st_size - static_cast<off_t>(sizeof(sample));
            if (::lseek(fd.fd, tail_off, SEEK_SET) != tail_off) {
                return false;
            }
            size_t tail_read = 0;
            while (tail_read < sizeof(sample)) {
                const ssize_t r = read_retry_eintr(fd.fd, sample + tail_read, sizeof(sample) - tail_read);
                if (r <= 0) {
                    return false;
                }
                tail_read += static_cast<size_t>(r);
            }
            update(sample, sizeof(sample));
        }
        return true;
    }

    std::string final_hex(size_t hex_chars = 64) {
        const uint64_t total_bits = total_bytes_ * 8u;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero = 0u;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        update(be, 8);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 8; ++i) {
            const uint32_t v = state_[i];
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = kHex[(v >> (28 - 4 * j)) & 0xFu];
            }
        }
        if (hex_chars < out.size()) out.resize(hex_chars);
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

#if VOICE_QNN_ARM64_SHA2_SUPPORT
    static bool arm64_has_sha2() {
        static const bool supported = (::getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
        return supported;
    }

    __attribute__((target("crypto")))
    void compress_blocks_arm64_sha2(const uint8_t* data, size_t nblocks) {
        uint32x4_t state0 = vld1q_u32(&state_[0]);
        uint32x4_t state1 = vld1q_u32(&state_[4]);
        for (size_t blk = 0; blk < nblocks; ++blk, data += 64) {
            uint32x4_t abcd = state0;
            uint32x4_t efgh = state1;
            uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0)));
            uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
            uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
            uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
            uint32x4_t t, prev;
#define VOICE_SHA256_ROUND4(m, r)                     \
    do {                                              \
        t = vaddq_u32((m), vld1q_u32(&kK[(r)]));      \
        prev = abcd;                                  \
        abcd = vsha256hq_u32(abcd, efgh, t);          \
        efgh = vsha256h2q_u32(efgh, prev, t);         \
    } while (0)
            VOICE_SHA256_ROUND4(m0, 0);  m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
            VOICE_SHA256_ROUND4(m1, 4);  m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
            VOICE_SHA256_ROUND4(m2, 8);  m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
            VOICE_SHA256_ROUND4(m3, 12); m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);
            VOICE_SHA256_ROUND4(m0, 16); m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
            VOICE_SHA256_ROUND4(m1, 20); m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
            VOICE_SHA256_ROUND4(m2, 24); m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
            VOICE_SHA256_ROUND4(m3, 28); m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);
            VOICE_SHA256_ROUND4(m0, 32); m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
            VOICE_SHA256_ROUND4(m1, 36); m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
            VOICE_SHA256_ROUND4(m2, 40); m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
            VOICE_SHA256_ROUND4(m3, 44); m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);
            VOICE_SHA256_ROUND4(m0, 48);
            VOICE_SHA256_ROUND4(m1, 52);
            VOICE_SHA256_ROUND4(m2, 56);
            VOICE_SHA256_ROUND4(m3, 60);
#undef VOICE_SHA256_ROUND4
            state0 = vaddq_u32(state0, abcd);
            state1 = vaddq_u32(state1, efgh);
        }
        vst1q_u32(&state_[0], state0);
        vst1q_u32(&state_[4], state1);
    }
#endif

    void compress_blocks(const uint8_t* data, size_t nblocks) {
#if VOICE_QNN_ARM64_SHA2_SUPPORT
        if (arm64_has_sha2()) {
            compress_blocks_arm64_sha2(data, nblocks);
            return;
        }
#endif
        for (size_t i = 0; i < nblocks; ++i) {
            compress(data + i * 64);
        }
    }

    void compress(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

inline std::string compute_graph_export_identity(
    const std::string& runtime_dir,
    const uint8_t      model_fp[16],
    const std::string& subgraph_id,
    uint16_t           hexagon_arch,
    uint32_t           ort_api_version,
    const std::string& source_onnx_path
) {
    Sha256 h;
    h.update_str("VOICE_QNN_GRAPH_ID_V3");
    h.update(model_fp, 16);
    h.update_str(subgraph_id);
    h.update_str("v" + std::to_string(static_cast<unsigned>(hexagon_arch)));
    h.update_str("ort_api_" + std::to_string(ort_api_version));
    if (!h.update_file_fingerprint(join_path_simple(runtime_dir, "libQnnHtp.so"))) {
        return std::string();
    }
    if (!h.update_file(source_onnx_path)) {
        return std::string();
    }
    const std::string ext_data = source_onnx_path + ".data";
    if (file_readable_regular(ext_data)) {
        h.update_str("ext_data");
        if (!h.update_file(ext_data)) {
            return std::string();
        }
    }
    return h.final_hex(16);
}

inline std::string build_qnn_cache_filename(
    const uint8_t      model_fp[16],
    const std::string& subgraph_id,
    uint16_t           hexagon_arch,
    const std::string& graph_id16
) {
    char fname[256];
    std::snprintf(fname, sizeof(fname), "%s_%s_v%u_%s_v3.qnnctx",
                  hex_fingerprint16(model_fp).c_str(), subgraph_id.c_str(),
                  static_cast<unsigned>(hexagon_arch), graph_id16.c_str());
    return std::string(fname);
}

inline bool is_safe_manifest_filename(const std::string& name) {
    if (name.empty() || name.size() > 160 || name[0] == '.') return false;
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) return false;
    if (name.find("..") != std::string::npos) return false;
    for (unsigned char c : name) {
        if (c < 0x20 || c >= 0x7f) return false;
    }
    return true;
}

inline bool is_lower_hex_of_len(const std::string& s, size_t n) {
    if (s.size() != n) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline std::string sha256_file_hex(const std::string& path) {
    Sha256 h;
    if (!h.update_file(path)) return std::string();
    return h.final_hex(64);
}

struct FileStatKey {
    uint64_t dev = 0;
    uint64_t ino = 0;
    int64_t  size = 0;
    int64_t  mtim_sec = 0;
    int64_t  mtim_nsec = 0;
    int64_t  ctim_sec = 0;
    int64_t  ctim_nsec = 0;

    bool operator==(const FileStatKey& o) const noexcept {
        return dev == o.dev && ino == o.ino && size == o.size &&
               mtim_sec == o.mtim_sec && mtim_nsec == o.mtim_nsec &&
               ctim_sec == o.ctim_sec && ctim_nsec == o.ctim_nsec;
    }
};

inline FileStatKey make_file_stat_key(const struct stat& st) noexcept {
    FileStatKey k;
    k.dev = static_cast<uint64_t>(st.st_dev);
    k.ino = static_cast<uint64_t>(st.st_ino);
    k.size = static_cast<int64_t>(st.st_size);
#if defined(__APPLE__)
    k.mtim_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    k.mtim_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
    k.ctim_sec = static_cast<int64_t>(st.st_ctimespec.tv_sec);
    k.ctim_nsec = static_cast<int64_t>(st.st_ctimespec.tv_nsec);
#else
    k.mtim_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    k.mtim_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    k.ctim_sec = static_cast<int64_t>(st.st_ctim.tv_sec);
    k.ctim_nsec = static_cast<int64_t>(st.st_ctim.tv_nsec);
#endif
    return k;
}

inline int64_t current_realtime_ns() noexcept {
    constexpr int64_t kNsPerSec = 1000000000LL;
    struct timespec ts {};
    if (::clock_gettime(CLOCK_REALTIME, &ts) != 0 || ts.tv_sec < 0 ||
        ts.tv_nsec < 0 || ts.tv_nsec >= kNsPerSec) {
        return -1;
    }
    const int64_t sec = static_cast<int64_t>(ts.tv_sec);
    const int64_t nsec = static_cast<int64_t>(ts.tv_nsec);
    if (sec > (std::numeric_limits<int64_t>::max() - nsec) / kNsPerSec) {
        return -1;
    }
    return sec * kNsPerSec + nsec;
}

inline bool is_timestamp_stable_ns(
    int64_t sec,
    int64_t nsec,
    int64_t now_ns,
    int64_t racy_guard_ns
) noexcept {
    constexpr int64_t kNsPerSec = 1000000000LL;
    if (sec < 0 || nsec < 0 || nsec >= kNsPerSec || now_ns < 0 || racy_guard_ns < 0) {
        return false;
    }
    if (sec > (std::numeric_limits<int64_t>::max() - nsec) / kNsPerSec) {
        return false;
    }
    const int64_t ts_ns = sec * kNsPerSec + nsec;
    return now_ns >= ts_ns && (now_ns - ts_ns) >= racy_guard_ns;
}

struct VerifiedSha256CacheEntry {
    FileStatKey key;
    std::string sha256_hex;
    int64_t cached_at_ns = -1;
};

struct VerifiedSha256Cache {
    static constexpr size_t kMaxEntries = 512u;
    std::mutex mu;
    int64_t last_observed_realtime_ns = -1;
    uint64_t clock_epoch = 0;
    std::unordered_map<std::string, VerifiedSha256CacheEntry> entries;
};

inline VerifiedSha256Cache& verified_sha256_cache() {
    static VerifiedSha256Cache cache;
    return cache;
}

inline void clear_verified_sha256_cache() {
    VerifiedSha256Cache& cache = verified_sha256_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.entries.clear();
    cache.last_observed_realtime_ns = -1;
    ++cache.clock_epoch;
}

inline void erase_verified_sha256_if_matching(
    const std::string& path,
    const FileStatKey& expected_key
) {
    VerifiedSha256Cache& cache = verified_sha256_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    const auto it = cache.entries.find(path);
    if (it != cache.entries.end() && it->second.key == expected_key) {
        cache.entries.erase(it);
    }
}

inline bool post_hash_fstat_matches(int fd, const FileStatKey& pre_key) noexcept {
    if (fd < 0) return false;
    struct stat post_st {};
    return (::fstat(fd, &post_st) == 0) && S_ISREG(post_st.st_mode) &&
           (make_file_stat_key(post_st) == pre_key);
}

// Compute SHA-256 of a regular non-symlink file with process-local stat-keyed caching
// and racy-stat protection. Every call still enforces `open_regular_nofollow` + `fstat`;
// files modified or metadata-changed within `racy_guard_ns` always bypass the cache,
// real clock rollbacks invalidate the entire cache, and read/post-fstat mismatches fail closed.
inline std::string sha256_file_hex_cached(
    const std::string& path,
    bool* out_cache_hit = nullptr,
    int64_t racy_guard_ns = 2000000000LL,
    int64_t now_realtime_ns = -1
) {
    if (out_cache_hit != nullptr) {
        *out_cache_hit = false;
    }
    struct stat st {};
    ScopedFd fd(open_regular_nofollow(path, &st));
    if (fd.fd < 0) {
        VerifiedSha256Cache& cache = verified_sha256_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        cache.entries.erase(path);
        return std::string();
    }

    const FileStatKey pre_key = make_file_stat_key(st);
    VerifiedSha256Cache& cache = verified_sha256_cache();
    int64_t now_ns = -1;
    bool cacheable = false;
    uint64_t observed_epoch = 0;
    {
        std::string cached_hex;
        bool hit = false;
        {
            std::lock_guard<std::mutex> lock(cache.mu);
            // Sample CLOCK_REALTIME inside the cache mutex so concurrent callers cannot
            // reorder sampling vs. lock acquisition and trigger false rollback clears.
            now_ns = (now_realtime_ns >= 0) ? now_realtime_ns : current_realtime_ns();
            cacheable =
                (now_ns >= 0) && (racy_guard_ns >= 0) && (pre_key.size >= 0) &&
                is_timestamp_stable_ns(pre_key.mtim_sec, pre_key.mtim_nsec, now_ns, racy_guard_ns) &&
                is_timestamp_stable_ns(pre_key.ctim_sec, pre_key.ctim_nsec, now_ns, racy_guard_ns);
            bool rolled_back = false;
            if (now_ns >= 0) {
                if (cache.last_observed_realtime_ns >= 0 &&
                    now_ns < cache.last_observed_realtime_ns) {
                    // System clock moved backwards: invalidate all cached digests.
                    cache.entries.clear();
                    cache.last_observed_realtime_ns = now_ns;
                    ++cache.clock_epoch;
                    rolled_back = true;
                } else {
                    cache.last_observed_realtime_ns =
                        std::max(cache.last_observed_realtime_ns, now_ns);
                }
            }
            observed_epoch = cache.clock_epoch;
            if (!rolled_back && cacheable) {
                const auto it = cache.entries.find(path);
                if (it != cache.entries.end() && it->second.key == pre_key &&
                    now_ns >= it->second.cached_at_ns) {
                    cached_hex = it->second.sha256_hex;
                    hit = true;
                }
            } else if (!cacheable) {
                cache.entries.erase(path);
            }
        }
        if (hit) {
            if (out_cache_hit != nullptr) {
                *out_cache_hit = true;
            }
            return cached_hex;
        }
    }

    // Never hold the cache mutex while performing disk I/O / SHA-256 hashing.
    Sha256 h;
    const bool read_ok = h.update_fd(fd.fd);
    if (!read_ok || !post_hash_fstat_matches(fd.fd, pre_key)) {
        erase_verified_sha256_if_matching(path, pre_key);
        return std::string();
    }
    const std::string hex = h.final_hex(64);
    if (cacheable && hex.size() == 64u) {
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.clock_epoch == observed_epoch) {
            if (cache.entries.size() >= VerifiedSha256Cache::kMaxEntries &&
                cache.entries.find(path) == cache.entries.end()) {
                cache.entries.clear();
            }
            cache.entries[path] = VerifiedSha256CacheEntry{pre_key, hex, now_ns};
        }
    }
    return hex;
}

// Minimal strict JSON DOM + parser for `accel_bundle_manifest.json` (zero external deps).
struct MiniJson {
    enum class Kind { Null, Bool, Int, String, Object, Array };
    Kind kind = Kind::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    std::string str_val;
    std::map<std::string, MiniJson> obj_val;
    std::vector<MiniJson> arr_val;

    const MiniJson* get(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj_val.find(k);
        return (it == obj_val.end()) ? nullptr : &it->second;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& src) : s_(src) {}

    bool parse(MiniJson* out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        // Strict RFC 8259 JSON whitespace only (space, tab, LF, CR).
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(MiniJson* out, int depth) {
        if (depth > 16 || pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth + 1);
        if (c == '[') return parse_array(out, depth + 1);
        if (c == '"') {
            out->kind = MiniJson::Kind::String;
            return parse_string(&out->str_val);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out->kind = MiniJson::Kind::Bool;
            out->bool_val = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out->kind = MiniJson::Kind::Bool;
            out->bool_val = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out->kind = MiniJson::Kind::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_int(out);
        }
        return false;
    }

    bool parse_string(std::string* out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out->clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            const unsigned char uc = static_cast<unsigned char>(c);
            if (uc < 0x20 || uc >= 0x7f) return false;  // strict printable ASCII subset
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"': out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/': out->push_back('/'); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    default: return false;
                }
            } else {
                out->push_back(c);
            }
        }
        return false;
    }

    bool parse_int(MiniJson* out) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
        // RFC 8259 forbids leading zeros (e.g. `01`, `-01`).
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') return false;
        } else {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            return false;
        }
        try {
            out->int_val = std::stoll(s_.substr(start, pos_ - start));
            out->kind = MiniJson::Kind::Int;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool parse_object(MiniJson* out, int depth) {
        ++pos_;  // '{'
        out->kind = MiniJson::Kind::Object;
        out->obj_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(&key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            skip_ws();
            MiniJson val;
            if (!parse_value(&val, depth)) return false;
            if (out->obj_val.find(key) != out->obj_val.end()) return false;  // reject duplicate keys
            out->obj_val.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    bool parse_array(MiniJson* out, int depth) {
        ++pos_;  // '['
        out->kind = MiniJson::Kind::Array;
        out->arr_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            MiniJson val;
            if (!parse_value(&val, depth)) return false;
            out->arr_val.push_back(std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }
};

// Read a non-symlink regular file into memory up to `max_bytes` via `O_NOFOLLOW`.
inline bool read_regular_file_bounded(
    const std::string& path,
    size_t max_bytes,
    std::string* out,
    std::string* err_out
) {
    struct stat st {};
    ScopedFd fd(open_regular_nofollow(path, &st));
    if (fd.fd < 0) {
        if (err_out) *err_out = "unreadable or symlink file: " + path;
        return false;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
        if (err_out) *err_out = "invalid file size: " + path;
        return false;
    }
    const size_t expected = static_cast<size_t>(st.st_size);
    out->assign(expected, '\0');
    size_t got_total = 0;
    while (got_total < expected) {
        const ssize_t r = read_retry_eintr(fd.fd, &(*out)[got_total], expected - got_total);
        if (r <= 0) {
            if (err_out) *err_out = "short read on file: " + path;
            return false;
        }
        got_total += static_cast<size_t>(r);
    }
    return true;
}

// Minimal zero-copy bounds-checked protobuf wire scanner for ONNX ModelProto external file references:
//   1. `EPContext` nodes with `embed_mode == 0` -> string attribute `ep_cache_context` (external `.bin`)
//      (embedded `embed_mode == 1` payloads of 200+ MiB are skipped in O(1) without copying!)
//   2. `TensorProto` (initializers, sparse_initializer values/indices, and node attribute `t`/`tensors`)
//      with `data_location == 1` (EXTERNAL) -> `external_data["location"]`
//   3. Nested `GraphProto` subgraphs in node attributes `g`/`graphs` (bounded recursion depth <= 8).
// Normalize a QNN SDK version string (e.g. `v2.53.0.260801` -> `2.53.0`).
// Returns false on empty, `unknown`, or malformed inputs rather than fabricating defaults.
inline bool normalize_qnn_sdk_version(
    const std::string& raw,
    std::string* out_norm
) {
    size_t i = 0;
    while (i < raw.size() && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\r' || raw[i] == '\n')) ++i;
    if (i < raw.size() && (raw[i] == 'v' || raw[i] == 'V')) ++i;
    auto parse_num = [&](int* dst) -> bool {
        if (i >= raw.size() || raw[i] < '0' || raw[i] > '9') return false;
        int v = 0;
        size_t digits = 0;
        while (i < raw.size() && raw[i] >= '0' && raw[i] <= '9') {
            if (++digits > 4) return false;
            v = v * 10 + (raw[i] - '0');
            ++i;
        }
        *dst = v;
        return true;
    };
    int maj = 0, min = 0, pat = 0;
    if (!parse_num(&maj)) return false;
    if (i >= raw.size() || raw[i] != '.') return false;
    ++i;
    if (!parse_num(&min)) return false;
    if (i < raw.size() && raw[i] == '.') {
        const size_t dot_pos = i;
        ++i;
        int parsed_pat = 0;
        if (parse_num(&parsed_pat)) {
            pat = parsed_pat;
        } else {
            i = dot_pos;
        }
    }
    if (i < raw.size() && raw[i] != '.' && raw[i] != '_' && raw[i] != '+' && raw[i] != '-' && raw[i] != ' ') {
        return false;
    }
    if (out_norm) {
        *out_norm = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
    }
    return true;
}

struct OnnxCtxMetadata {
    int64_t ir_version = 0;
    size_t ep_context_count = 0;
    std::set<std::string> ep_sdk_versions;
    std::set<std::string> external_refs;
};

namespace pb_detail {

constexpr int kMaxProtoDepth = 8;

inline bool read_varint(const uint8_t* data, size_t len, size_t* pos, uint64_t* out) {
    uint64_t val = 0;
    unsigned shift = 0;
    while (*pos < len && shift < 64) {
        const uint8_t b = data[(*pos)++];
        val |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            *out = val;
            return true;
        }
        shift += 7;
    }
    return false;
}

inline bool skip_field(const uint8_t* data, size_t len, size_t* pos, uint32_t wire_type) {
    uint64_t v = 0;
    switch (wire_type) {
        case 0: return read_varint(data, len, pos, &v);
        case 1:
            if (len - *pos < 8) return false;
            *pos += 8;
            return true;
        case 2:
            if (!read_varint(data, len, pos, &v) || v > static_cast<uint64_t>(len - *pos)) return false;
            *pos += static_cast<size_t>(v);
            return true;
        case 5:
            if (len - *pos < 4) return false;
            *pos += 4;
            return true;
        default:
            return false;
    }
}

inline bool read_bytes(const uint8_t* data, size_t len, size_t* pos, const uint8_t** ptr, size_t* n) {
    uint64_t sz = 0;
    if (!read_varint(data, len, pos, &sz) || sz > static_cast<uint64_t>(len - *pos)) return false;
    *ptr = data + *pos;
    *n = static_cast<size_t>(sz);
    *pos += *n;
    return true;
}

inline bool scan_graph_proto(const uint8_t* data, size_t len, OnnxCtxMetadata* meta, int depth);

inline bool scan_tensor_proto(const uint8_t* data, size_t len, std::set<std::string>* out_refs) {
    size_t pos = 0;
    uint64_t data_location = 0;
    std::vector<std::string> locations;
    while (pos < len) {
        uint64_t tag = 0;
        if (!read_varint(data, len, &pos, &tag)) return false;
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (field == 14 && wt == 0) {
            if (!read_varint(data, len, &pos, &data_location)) return false;
        } else if (field == 13 && wt == 2) {
            const uint8_t* entry = nullptr;
            size_t elen = 0;
            if (!read_bytes(data, len, &pos, &entry, &elen)) return false;
            size_t epos = 0;
            std::string k, v;
            while (epos < elen) {
                uint64_t etag = 0;
                if (!read_varint(entry, elen, &epos, &etag)) return false;
                const uint32_t ef = static_cast<uint32_t>(etag >> 3);
                const uint32_t ewt = static_cast<uint32_t>(etag & 7u);
                if ((ef == 1 || ef == 2) && ewt == 2) {
                    const uint8_t* sp = nullptr;
                    size_t sl = 0;
                    if (!read_bytes(entry, elen, &epos, &sp, &sl)) return false;
                    if (sl > 512) return false;
                    if (ef == 1) k.assign(reinterpret_cast<const char*>(sp), sl);
                    else v.assign(reinterpret_cast<const char*>(sp), sl);
                } else {
                    if (!skip_field(entry, elen, &epos, ewt)) return false;
                }
            }
            if (k == "location") locations.push_back(v);
        } else {
            if (!skip_field(data, len, &pos, wt)) return false;
        }
    }
    if (data_location == 1) {
        if (locations.empty()) return false;
        for (const auto& loc : locations) out_refs->insert(loc);
    }
    return true;
}

inline bool scan_sparse_tensor_proto(const uint8_t* data, size_t len, std::set<std::string>* out_refs) {
    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!read_varint(data, len, &pos, &tag)) return false;
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if ((field == 1 || field == 2) && wt == 2) {
            const uint8_t* tp = nullptr;
            size_t tl = 0;
            if (!read_bytes(data, len, &pos, &tp, &tl)) return false;
            if (!scan_tensor_proto(tp, tl, out_refs)) return false;
        } else {
            if (!skip_field(data, len, &pos, wt)) return false;
        }
    }
    return true;
}

inline bool scan_node_proto(const uint8_t* data, size_t len, OnnxCtxMetadata* meta, int depth) {
    size_t pos = 0;
    std::string op_type;
    bool has_embed_mode = false;
    int64_t embed_mode = 0;
    bool has_ctx_str = false;
    const uint8_t* ctx_ptr = nullptr;
    size_t ctx_len = 0;
    bool has_sdk_str = false;
    const uint8_t* sdk_ptr = nullptr;
    size_t sdk_len = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!read_varint(data, len, &pos, &tag)) return false;
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (field == 4 && wt == 2) {
            const uint8_t* sp = nullptr;
            size_t sl = 0;
            if (!read_bytes(data, len, &pos, &sp, &sl)) return false;
            if (sl <= 256) op_type.assign(reinterpret_cast<const char*>(sp), sl);
        } else if (field == 5 && wt == 2) {
            const uint8_t* attr = nullptr;
            size_t alen = 0;
            if (!read_bytes(data, len, &pos, &attr, &alen)) return false;
            size_t apos = 0;
            std::string aname;
            int64_t ai = 0;
            bool has_i = false;
            const uint8_t* as_ptr = nullptr;
            size_t as_len = 0;
            bool has_s = false;
            while (apos < alen) {
                uint64_t atag = 0;
                if (!read_varint(attr, alen, &apos, &atag)) return false;
                const uint32_t af = static_cast<uint32_t>(atag >> 3);
                const uint32_t awt = static_cast<uint32_t>(atag & 7u);
                if (af == 1 && awt == 2) {
                    const uint8_t* sp = nullptr;
                    size_t sl = 0;
                    if (!read_bytes(attr, alen, &apos, &sp, &sl)) return false;
                    if (sl <= 256) aname.assign(reinterpret_cast<const char*>(sp), sl);
                } else if (af == 3 && awt == 0) {
                    uint64_t iv = 0;
                    if (!read_varint(attr, alen, &apos, &iv)) return false;
                    ai = static_cast<int64_t>(iv);
                    has_i = true;
                } else if (af == 4 && awt == 2) {
                    // Zero-copy slice! Embedded 222 MiB `ep_cache_context` payloads are NEVER copied.
                    if (!read_bytes(attr, alen, &apos, &as_ptr, &as_len)) return false;
                    has_s = true;
                } else if ((af == 5 || af == 10) && awt == 2) {
                    const uint8_t* tp = nullptr;
                    size_t tl = 0;
                    if (!read_bytes(attr, alen, &apos, &tp, &tl)) return false;
                    if (!scan_tensor_proto(tp, tl, &meta->external_refs)) return false;
                } else if ((af == 6 || af == 11) && awt == 2) {
                    const uint8_t* gp = nullptr;
                    size_t gl = 0;
                    if (!read_bytes(attr, alen, &apos, &gp, &gl)) return false;
                    if (!scan_graph_proto(gp, gl, meta, depth + 1)) return false;
                } else if ((af == 22 || af == 23) && awt == 2) {
                    const uint8_t* stp = nullptr;
                    size_t stl = 0;
                    if (!read_bytes(attr, alen, &apos, &stp, &stl)) return false;
                    if (!scan_sparse_tensor_proto(stp, stl, &meta->external_refs)) return false;
                } else {
                    if (!skip_field(attr, alen, &apos, awt)) return false;
                }
            }
            if (aname == "embed_mode" && has_i) {
                has_embed_mode = true;
                embed_mode = ai;
            } else if (aname == "ep_cache_context" && has_s) {
                has_ctx_str = true;
                ctx_ptr = as_ptr;
                ctx_len = as_len;
            } else if (aname == "ep_sdk_version" && has_s) {
                has_sdk_str = true;
                sdk_ptr = as_ptr;
                sdk_len = as_len;
            }
        } else {
            if (!skip_field(data, len, &pos, wt)) return false;
        }
    }
    if (op_type == "EPContext") {
        meta->ep_context_count += 1;
        if (!has_embed_mode || embed_mode == 0) {
            if (!has_ctx_str || ctx_len == 0 || ctx_len > 256) return false;
            meta->external_refs.insert(std::string(reinterpret_cast<const char*>(ctx_ptr), ctx_len));
        }
        // Every single EPContext node MUST declare a valid, parseable `ep_sdk_version`.
        if (!has_sdk_str || sdk_len == 0 || sdk_len > 128) return false;
        std::string norm_sdk;
        if (!normalize_qnn_sdk_version(
                std::string(reinterpret_cast<const char*>(sdk_ptr), sdk_len), &norm_sdk)) {
            return false;
        }
        meta->ep_sdk_versions.insert(norm_sdk);
    }
    return true;
}

inline bool scan_graph_proto(const uint8_t* data, size_t len, OnnxCtxMetadata* meta, int depth) {
    if (depth > kMaxProtoDepth) return false;
    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!read_varint(data, len, &pos, &tag)) return false;
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (field == 1 && wt == 2) {
            const uint8_t* np = nullptr;
            size_t nl = 0;
            if (!read_bytes(data, len, &pos, &np, &nl)) return false;
            if (!scan_node_proto(np, nl, meta, depth)) return false;
        } else if (field == 5 && wt == 2) {
            const uint8_t* tp = nullptr;
            size_t tl = 0;
            if (!read_bytes(data, len, &pos, &tp, &tl)) return false;
            if (!scan_tensor_proto(tp, tl, &meta->external_refs)) return false;
        } else if (field == 15 && wt == 2) {
            const uint8_t* stp = nullptr;
            size_t stl = 0;
            if (!read_bytes(data, len, &pos, &stp, &stl)) return false;
            if (!scan_sparse_tensor_proto(stp, stl, &meta->external_refs)) return false;
        } else {
            if (!skip_field(data, len, &pos, wt)) return false;
        }
    }
    return true;
}

struct MmapGuard {
    void* ptr = MAP_FAILED;
    size_t len = 0;
    ~MmapGuard() {
        if (ptr != MAP_FAILED && len > 0) {
            ::munmap(ptr, len);
        }
    }
};

}  // namespace pb_detail

inline bool inspect_onnx_ctx_file(
    const std::string& onnx_path,
    OnnxCtxMetadata* out_meta,
    std::string* err_out
) {
    struct stat st {};
    int fd = open_regular_nofollow(onnx_path, &st);
    if (fd < 0) {
        if (err_out) *err_out = "unreadable or symlink ONNX file: " + onnx_path;
        return false;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > (2ULL * 1024ULL * 1024ULL * 1024ULL)) {
        ::close(fd);
        if (err_out) *err_out = "invalid ONNX file size: " + onnx_path;
        return false;
    }
    const size_t len = static_cast<size_t>(st.st_size);
    pb_detail::MmapGuard mapping;
    mapping.ptr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    mapping.len = len;
    ::close(fd);
    if (mapping.ptr == MAP_FAILED) {
        if (err_out) *err_out = "mmap failed for ONNX file: " + onnx_path;
        return false;
    }

    const uint8_t* data = static_cast<const uint8_t*>(mapping.ptr);
    size_t pos = 0;
    bool saw_graph = false;
    while (pos < len) {
        uint64_t tag = 0;
        if (!pb_detail::read_varint(data, len, &pos, &tag)) {
            if (err_out) *err_out = "malformed ONNX protobuf header in " + onnx_path;
            return false;
        }
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (field == 1 && wt == 0) {
            uint64_t ir_val = 0;
            if (!pb_detail::read_varint(data, len, &pos, &ir_val)) {
                if (err_out) *err_out = "malformed ONNX ir_version in " + onnx_path;
                return false;
            }
            out_meta->ir_version = static_cast<int64_t>(ir_val);
        } else if (field == 7 && wt == 2) {
            const uint8_t* gp = nullptr;
            size_t gl = 0;
            if (!pb_detail::read_bytes(data, len, &pos, &gp, &gl) ||
                !pb_detail::scan_graph_proto(gp, gl, out_meta, 0)) {
                if (err_out) *err_out = "malformed ONNX GraphProto in " + onnx_path;
                return false;
            }
            saw_graph = true;
        } else {
            if (!pb_detail::skip_field(data, len, &pos, wt)) {
                if (err_out) *err_out = "malformed ONNX field in " + onnx_path;
                return false;
            }
        }
    }
    if (!saw_graph) {
        if (err_out) *err_out = "ONNX file missing GraphProto: " + onnx_path;
        return false;
    }
    if (out_meta->ir_version <= 0) {
        if (err_out) *err_out = "ONNX file missing valid ir_version: " + onnx_path;
        return false;
    }
    return true;
}

inline bool extract_onnx_external_refs(
    const std::string& onnx_path,
    std::set<std::string>* out_refs,
    std::string* err_out
) {
    OnnxCtxMetadata meta;
    if (!inspect_onnx_ctx_file(onnx_path, &meta, err_out)) return false;
    out_refs->insert(meta.external_refs.begin(), meta.external_refs.end());
    return true;
}

// Maximum size (64 KiB) accepted when reading `accel_bundle_manifest.json` (shared across Rust/Python/Kotlin/C++).
inline constexpr size_t kMaxBundleManifestBytes = 64u * 1024u;

// Query whether a valid `accel_bundle_manifest.json` in `bundle_dir` declares `subgraph_id`.
// Returns 1 if declared, 0 if manifest is valid JSON/object and omits `subgraph_id`, -1 if missing/corrupt.
inline int manifest_declares_subgraph(const std::string& bundle_dir, const std::string& subgraph_id) {
    const std::string manifest_path = join_path_simple(bundle_dir, "accel_bundle_manifest.json");
    std::string raw;
    if (!read_regular_file_bounded(manifest_path, kMaxBundleManifestBytes, &raw, nullptr)) {
        return -1;
    }
    MiniJson root;
    if (!MiniJsonParser(raw).parse(&root) || root.kind != MiniJson::Kind::Object) {
        return -1;
    }
    const MiniJson* sgs = root.get("subgraphs");
    if (!sgs || sgs->kind != MiniJson::Kind::Object) {
        return -1;
    }
    return (sgs->get(subgraph_id) != nullptr) ? 1 : 0;
}

inline constexpr size_t kMinManifestLmMaxSeq = 64u;
inline constexpr size_t kMaxManifestLmMaxSeq = 24576u;

// Verify `accel_bundle_manifest.json` in `bundle_dir` before opening any precompiled `.ctx.onnx`.
// Enforces:
//   - non-symlink regular files via O_NOFOLLOW for manifest, `.ctx.onnx`, `.pf16.ctx.onnx`, and all external weights;
//   - model_fp, backend_id, target_tag, runtime_abi==3, strict compile_options (htp_arch, fp16_precision==true, opt_mode in 1..3, onnx_ir_version in 1..10), runtime_compat, subgraph_id;
//   - full SHA-256 of EVERY listed file AND every external reference parsed via zero-copy mmap out of `.ctx.onnx` / `.pf16.ctx.onnx` / extra sibling contexts (including nested subgraphs, attribute tensors, and sparse initializers)!
inline bool verify_precompiled_bundle_manifest(
    const std::string&              bundle_dir,
    const uint8_t                   model_fp[16],
    const std::string&              expected_backend_id,
    const std::string&              expected_target_tag,
    const std::string&              subgraph_id,
    const std::string&              primary_ctx_filename,
    const std::string&              optional_pf16_filename,
    std::string*                    err_out,
    size_t*                         out_manifest_lm_max_seq = nullptr,
    const std::vector<std::string>& extra_optional_filenames = {}
) {
    if (out_manifest_lm_max_seq != nullptr) {
        *out_manifest_lm_max_seq = 0u;
    }
    const std::string manifest_path = join_path_simple(bundle_dir, "accel_bundle_manifest.json");
    std::string raw;
    if (!read_regular_file_bounded(manifest_path, kMaxBundleManifestBytes, &raw, err_out)) {
        if (err_out && err_out->empty()) {
            *err_out = "missing precompiled graph identity manifest: " + manifest_path;
        }
        return false;
    }

    MiniJson root;
    MiniJsonParser parser(raw);
    if (!parser.parse(&root) || root.kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "malformed JSON in accel_bundle_manifest.json";
        return false;
    }

    const MiniJson* sv = root.get("schema_version");
    const MiniJson* rabi = root.get("runtime_abi");
    const MiniJson* bid = root.get("backend_id");
    const MiniJson* ttag = root.get("target_tag");
    const MiniJson* mfp = root.get("model_fp");
    const MiniJson* copts = root.get("compile_options");
    const MiniJson* sgs = root.get("subgraphs");
    if (!sv || sv->kind != MiniJson::Kind::Int || sv->int_val != 1) {
        if (err_out) *err_out = "accel_bundle_manifest.json: unsupported schema_version";
        return false;
    }
    if (!rabi || rabi->kind != MiniJson::Kind::Int || rabi->int_val != 3) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing or mismatched runtime_abi (expected 3)";
        return false;
    }
    if (!bid || bid->kind != MiniJson::Kind::String || bid->str_val != expected_backend_id) {
        if (err_out) *err_out = "accel_bundle_manifest.json: backend_id mismatch";
        return false;
    }
    if (!ttag || ttag->kind != MiniJson::Kind::String || ttag->str_val != expected_target_tag) {
        if (err_out) *err_out = "accel_bundle_manifest.json: target_tag mismatch";
        return false;
    }
    if (!copts || copts->kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing compile_options object";
        return false;
    }
    const MiniJson* opt_arch = copts->get("htp_arch");
    const MiniJson* opt_fp16 = copts->get("fp16_precision");
    const MiniJson* opt_mode = copts->get("opt_mode");
    const MiniJson* opt_ir = copts->get("onnx_ir_version");
    if (!opt_arch || opt_arch->kind != MiniJson::Kind::String ||
        (expected_backend_id + ":" + opt_arch->str_val) != expected_target_tag ||
        !opt_fp16 || opt_fp16->kind != MiniJson::Kind::Bool || !opt_fp16->bool_val ||
        !opt_mode || opt_mode->kind != MiniJson::Kind::String ||
        (opt_mode->str_val != "1" && opt_mode->str_val != "2" && opt_mode->str_val != "3") ||
        !opt_ir || opt_ir->kind != MiniJson::Kind::Int ||
        opt_ir->int_val < 1 || opt_ir->int_val > 10) {
        if (err_out) *err_out = "accel_bundle_manifest.json: invalid compile_options (require matching htp_arch, fp16_precision=true, opt_mode=1..3, onnx_ir_version=1..10)";
        return false;
    }
    size_t parsed_lm_max_seq = 0u;
    if (const MiniJson* opt_kv = copts->get("lm_max_seq")) {
        if (opt_kv->kind != MiniJson::Kind::Int ||
            opt_kv->int_val < static_cast<int64_t>(kMinManifestLmMaxSeq) ||
            opt_kv->int_val > static_cast<int64_t>(kMaxManifestLmMaxSeq)) {
            if (err_out) *err_out = "accel_bundle_manifest.json: invalid compile_options.lm_max_seq (expected integer in 64..24576)";
            return false;
        }
        parsed_lm_max_seq = static_cast<size_t>(opt_kv->int_val);
    }
    const MiniJson* rcompat = root.get("runtime_compat");
    if (!rcompat || rcompat->kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing runtime_compat object";
        return false;
    }
    const MiniJson* qnn_ver = rcompat->get("qnn_sdk_version");
    std::string bundle_norm_sdk;
    if (!qnn_ver || qnn_ver->kind != MiniJson::Kind::String ||
        !normalize_qnn_sdk_version(qnn_ver->str_val, &bundle_norm_sdk)) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing or unrecognized runtime_compat.qnn_sdk_version";
        return false;
    }

    const std::string expected_fp = hex_fingerprint16(model_fp);
    if (!mfp || mfp->kind != MiniJson::Kind::String || mfp->str_val != expected_fp) {
        if (err_out) *err_out = "accel_bundle_manifest.json: model_fp mismatch (refusing cross-model precompiled graph)";
        return false;
    }
    if (!sgs || sgs->kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing subgraphs object";
        return false;
    }
    const MiniJson* sg_entry = sgs->get(subgraph_id);
    if (!sg_entry || sg_entry->kind != MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: subgraph '" + subgraph_id + "' not registered";
        return false;
    }
    int64_t expected_sg_ir = opt_ir->int_val;
    if (const MiniJson* sg_ir = sg_entry->get("onnx_ir_version")) {
        if (sg_ir->kind != MiniJson::Kind::Int || sg_ir->int_val < 1 || sg_ir->int_val > 10) {
            if (err_out) *err_out = "accel_bundle_manifest.json: invalid per-subgraph onnx_ir_version";
            return false;
        }
        expected_sg_ir = sg_ir->int_val;
    }
    std::string expected_sg_sdk = bundle_norm_sdk;
    if (const MiniJson* sg_sdk = sg_entry->get("qnn_sdk_version")) {
        if (sg_sdk->kind != MiniJson::Kind::String ||
            !normalize_qnn_sdk_version(sg_sdk->str_val, &expected_sg_sdk)) {
            if (err_out) *err_out = "accel_bundle_manifest.json: invalid per-subgraph qnn_sdk_version";
            return false;
        }
    }
    const MiniJson* files = sg_entry->get("files");
    if (!files || files->kind != MiniJson::Kind::Object || files->obj_val.empty()) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing files map for '" + subgraph_id + "'";
        return false;
    }
    if (!is_safe_manifest_filename(primary_ctx_filename) || files->get(primary_ctx_filename) == nullptr) {
        if (err_out) *err_out = "accel_bundle_manifest.json: primary context '" + primary_ctx_filename + "' not listed";
        return false;
    }
    if (!optional_pf16_filename.empty() &&
        (!is_safe_manifest_filename(optional_pf16_filename) || files->get(optional_pf16_filename) == nullptr)) {
        if (err_out) *err_out = "accel_bundle_manifest.json: sibling pf16 context '" + optional_pf16_filename + "' not listed";
        return false;
    }
    for (const auto& extra_fname : extra_optional_filenames) {
        if (extra_fname.empty()) continue;
        if (!is_safe_manifest_filename(extra_fname) || files->get(extra_fname) == nullptr) {
            if (err_out) *err_out = "accel_bundle_manifest.json: sibling context '" + extra_fname + "' not listed";
            return false;
        }
    }

    // 1. Inspect the actual ONNX protobuf(s) via zero-copy mmap to verify REAL ir_version,
    //    REAL normalized EPContext.ep_sdk_version, AND EVERY external weight/context reference!
    std::set<std::string> required_external_refs;
    std::set<std::string> inspected_ctx_files;
    auto inspect_and_bind = [&](const std::string& ctx_fname) -> bool {
        if (!inspected_ctx_files.insert(ctx_fname).second) {
            return true;
        }
        OnnxCtxMetadata meta;
        if (!inspect_onnx_ctx_file(join_path_simple(bundle_dir, ctx_fname), &meta, err_out)) {
            return false;
        }
        if (meta.ir_version < 1 || meta.ir_version > 10 || meta.ir_version != expected_sg_ir) {
            if (err_out) {
                *err_out = "accel_bundle_manifest.json: graph '" + ctx_fname + "' actual ir_version=" +
                           std::to_string(meta.ir_version) + " conflicts with manifest/compat expected=" +
                           std::to_string(expected_sg_ir);
            }
            return false;
        }
        if (meta.ep_context_count == 0) {
            if (err_out) {
                *err_out = "accel_bundle_manifest.json: graph '" + ctx_fname +
                           "' contains zero EPContext nodes (refusing non-QNN ONNX as ctx bundle)";
            }
            return false;
        }
        if (meta.ep_sdk_versions.size() != 1) {
            if (err_out) {
                *err_out = "accel_bundle_manifest.json: graph '" + ctx_fname +
                           "' missing or ambiguous EPContext.ep_sdk_version";
            }
            return false;
        }
        const std::string& actual_sdk = *meta.ep_sdk_versions.begin();
        if (actual_sdk != expected_sg_sdk) {
            if (err_out) {
                *err_out = "accel_bundle_manifest.json: graph '" + ctx_fname + "' actual ep_sdk_version=" +
                           actual_sdk + " conflicts with manifest=" + expected_sg_sdk;
            }
            return false;
        }
        required_external_refs.insert(meta.external_refs.begin(), meta.external_refs.end());
        return true;
    };
    if (!inspect_and_bind(primary_ctx_filename)) {
        return false;
    }
    if (!optional_pf16_filename.empty() && !inspect_and_bind(optional_pf16_filename)) {
        return false;
    }
    for (const auto& extra_fname : extra_optional_filenames) {
        if (!extra_fname.empty() && !inspect_and_bind(extra_fname)) {
            return false;
        }
    }
    for (const auto& ext_ref : required_external_refs) {
        if (!is_safe_manifest_filename(ext_ref)) {
            if (err_out) *err_out = "accel_bundle_manifest.json: unsafe external reference '" + ext_ref + "' in ONNX graph";
            return false;
        }
        if (files->get(ext_ref) == nullptr) {
            if (err_out) *err_out = "accel_bundle_manifest.json: external weight '" + ext_ref + "' referenced by graph is missing from manifest";
            return false;
        }
    }

    // 2. Verify every declared file in `files` is a non-symlink regular file matching full SHA-256.
    for (const auto& kv : files->obj_val) {
        const std::string& fname = kv.first;
        const MiniJson& digest = kv.second;
        if (!is_safe_manifest_filename(fname) ||
            digest.kind != MiniJson::Kind::String ||
            !is_lower_hex_of_len(digest.str_val, 64)) {
            if (err_out) *err_out = "accel_bundle_manifest.json: invalid file/sha256 entry for '" + fname + "'";
            return false;
        }
        const std::string actual = sha256_file_hex_cached(join_path_simple(bundle_dir, fname));
        if (actual.empty() || actual != digest.str_val) {
            if (err_out) *err_out = "accel_bundle_manifest.json: SHA-256 mismatch or symlink for '" + fname + "'";
            return false;
        }
    }
    if (out_manifest_lm_max_seq != nullptr) {
        *out_manifest_lm_max_seq = parsed_lm_max_seq;
    }
    return true;
}

// Strict decimal layer-index parser for LM shard I/O names (`k_in_<idx>`, `v_out_<idx>`, ...).
// Rejects empty suffixes, signs, whitespace, non-digits, uint32 overflow, and indices >= max_layers.
inline bool parse_layer_index(
    const std::string& name,
    const char*        prefix,
    uint32_t           max_layers,
    uint32_t*          out_idx
) {
    if (prefix == nullptr || out_idx == nullptr) {
        return false;
    }
    const size_t prefix_len = std::strlen(prefix);
    if (name.size() <= prefix_len || name.compare(0, prefix_len, prefix) != 0) {
        return false;
    }
    constexpr uint32_t kMaxU32 = std::numeric_limits<uint32_t>::max();
    uint32_t val = 0u;
    for (size_t i = prefix_len; i < name.size(); ++i) {
        const char ch = name[i];
        if (ch < '0' || ch > '9') {
            return false;
        }
        const uint32_t digit = static_cast<uint32_t>(ch - '0');
        if (val > (kMaxU32 - digit) / 10u) {
            return false;
        }
        val = val * 10u + digit;
    }
    if (val >= max_layers) {
        return false;
    }
    *out_idx = val;
    return true;
}

// Validate ONNX tensor metadata against expected float32 type, exact rank, exact per-dimension
// shape, and host buffer element count (rejecting non-tensors, non-float32, and transposed
// equal-numel shapes such as `[1, 2048, 16]` vs `[1, 16, 2048]`).
inline bool validate_tensor_spec(
    bool                        is_tensor,
    bool                        is_float32,
    const std::vector<int64_t>& actual_dims,
    const int64_t*              expected_dims,
    size_t                      expected_rank,
    size_t                      expected_numel
) {
    if (!is_tensor || !is_float32) {
        return false;
    }
    if (expected_dims == nullptr || expected_rank == 0 || actual_dims.size() != expected_rank) {
        return false;
    }
    size_t numel = 1u;
    for (size_t i = 0; i < expected_rank; ++i) {
        const int64_t expected_d = expected_dims[i];
        if (expected_d <= 0 || actual_dims[i] != expected_d) {
            return false;
        }
        const size_t dim_u = static_cast<size_t>(expected_d);
        if (numel > std::numeric_limits<size_t>::max() / dim_u) {
            return false;
        }
        numel *= dim_u;
    }
    return numel == expected_numel;
}

inline bool validate_tensor_spec(
    bool                        is_tensor,
    bool                        is_float32,
    const std::vector<int64_t>& actual_dims,
    const std::vector<int64_t>& expected_dims,
    size_t                      expected_numel
) {
    return validate_tensor_spec(
        is_tensor,
        is_float32,
        actual_dims,
        expected_dims.data(),
        expected_dims.size(),
        expected_numel);
}

// Compute the exact dirty KV slot range to clear before writing at `pos` on an LM shard.
// Returns `false` if `pos > valid_len || pos >= max_seq` (or any out pointer is NULL).
inline bool compute_lm_kv_clear_range(
    uint32_t  pos,
    uint32_t  valid_len,
    uint32_t  dirty_len,
    uint32_t  max_seq,
    uint32_t* out_clear_start,
    uint32_t* out_clear_count,
    uint32_t* out_new_valid,
    uint32_t* out_new_dirty
) {
    if (out_clear_start == nullptr || out_clear_count == nullptr ||
        out_new_valid == nullptr || out_new_dirty == nullptr) {
        return false;
    }
    if (pos > valid_len || pos >= max_seq) {
        return false;
    }
    const uint32_t dirty = std::min(dirty_len, max_seq);
    if (pos == 0u) {
        *out_clear_start = 0u;
        *out_clear_count = dirty;
        *out_new_valid = 0u;
        *out_new_dirty = 0u;
    } else if (pos < valid_len) {
        *out_clear_start = pos;
        *out_clear_count = (dirty > pos) ? (dirty - pos) : 0u;
        *out_new_valid = pos;
        *out_new_dirty = std::min(dirty, pos);
    } else {
        *out_clear_start = pos;
        *out_clear_count = 0u;
        *out_new_valid = valid_len;
        *out_new_dirty = dirty;
    }
    return true;
}

// Resolve an explicit CLI online-compile source `.onnx` path strictly within `cdir`.
// Never silently falls back to `rdir` when `cdir != rdir` (isolated cache directory).
inline bool resolve_online_source_onnx(
    const std::string& rdir,
    const std::string& cdir,
    const std::string& sg,
    std::string*       out_path
) {
    if (out_path == nullptr || cdir.empty() || sg.empty()) {
        return false;
    }
    const std::string fname = sg + ".onnx";
    if (!is_safe_manifest_filename(fname)) {
        out_path->clear();
        return false;
    }
    const std::string cdir_onnx = join_path_simple(cdir, fname);
    if (file_nonempty_regular(cdir_onnx)) {
        *out_path = cdir_onnx;
        return true;
    }
    // Only when `!isolated_cache_dir` (`cdir == rdir`) is `rdir` eligible, which is `cdir_onnx` above.
    (void)rdir;
    out_path->clear();
    return false;
}

// Sanitize a subgraph identifier to match PR 1 `is_valid_subgraph`:
// 1..=32 ASCII lowercase [a-z0-9_.-], lowercasing A-Z -> a-z, rejecting leading/trailing '.',
// '..', MAC-like values, blocked media/doc extensions, whitespace, '=', '/', '\\', or oversize.
inline const char* sanitize_subgraph_id_buf(const char* raw, char out[33]) noexcept {
    static constexpr const char* kFallback = "custom";
    if (raw == nullptr || out == nullptr) return kFallback;
    size_t len = 0u;
    while (raw[len] != '\0') {
        if (len >= 32u) return kFallback;
        unsigned char c = static_cast<unsigned char>(raw[len]);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + ('a' - 'A'));
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '_' || c == '.' || c == '-';
        if (!ok) return kFallback;
        out[len] = static_cast<char>(c);
        ++len;
    }
    if (len == 0u || out[0] == '.' || out[len - 1u] == '.') return kFallback;
    out[len] = '\0';
    for (size_t i = 1u; i < len; ++i) {
        if (out[i - 1u] == '.' && out[i] == '.') return kFallback;
    }
    // Reject 17-char MAC-like `xx-xx-xx-xx-xx-xx`.
    if (len == 17u && out[2] == '-') {
        bool mac = true;
        for (size_t i = 0u; i < 17u; ++i) {
            if (i % 3u == 2u) {
                if (out[i] != '-') { mac = false; break; }
            } else {
                const char c = out[i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) { mac = false; break; }
            }
        }
        if (mac) return kFallback;
    }
    // Reject obvious media/document filenames.
    const char* dot = std::strrchr(out, '.');
    if (dot != nullptr && dot[1] != '\0') {
        const char* ext = dot + 1;
        static constexpr const char* kBlockedExts[] = {
            "mp3", "wav", "flac", "ogg", "m4a", "aac", "mp4", "txt", "md", "pdf",
            "doc", "docx", "json", "log", "csv", "zip", "apk", "jpg", "png",
        };
        for (const char* blocked : kBlockedExts) {
            if (std::strcmp(ext, blocked) == 0) return kFallback;
        }
    }
    return out;
}

inline std::string sanitize_subgraph_id(const std::string& raw) {
    char buf[33];
    return std::string(sanitize_subgraph_id_buf(raw.c_str(), buf));
}

}  // namespace voice_qnn
