// engram_v2_repack.cpp: DS41ENG2 balanced-v2 Engram repacker and byte-exact verifier.
//
// Build (no deps beyond libc/libc++/libstdc++):
//   g++ -O3 -std=c++17 -pthread -Wall -Wextra engram_v2_repack.cpp -o engram_v2_repack
//
// Modes:
//   --repack        --model-dir D --hash-meta F --out-dir O [--layers 1,14] [--ranks 0,1,2,3] [--threads 4] [--force]
//   --verify-src    --model-dir D --hash-meta F --v2-dir O  [--layers 1,14] [--ranks 0,1,2,3] [--threads 4]
//   --verify-v1     --v2-file F2 --v1-file F1 --layer L --v2-rank R2 --v1-rank R1 --hash-meta F [--samples 10000]
//   --verify-all-v1 --v2-dir O --v1-dir V --layer L --hash-meta F [--samples 10000]
//   --self-test
//
// Format (mirrors ds41-fast v5b include/ds41_engram_hot_cache.hpp:2041-2228):
//   page 0      BalancedShardHeaderV2, little endian, FNV-1a 64 of bytes [0,656) stored at 656, zero to 4096.
//   pages 1..N  15 rows x 264 B ([256 B FP8 E4M3 | 8 B UE8M0]) + 136 B zero pad; unused tail slots zero.
//   rank r owns heads h with h % 4 == r (2+2+2 per rank). Local rows run contiguously over the owned heads in
//   ascending h with no gap: local(h, g) = head_local_start[h] + (g - head_global_start[h]).
//   head_global_start[h] = offsets[li][h], head_num_rows[h] = primes[li][h] (engram_hash_meta_1214.bin), so
//   every global row the exact hash can emit for head h lands on exactly one rank.
//   v1 (headerless) rank r holds global rows [r*part, min((r+1)*part, total)), part = ceil(total / 4).

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace ev2 {

namespace fs = std::filesystem;

// ---- Format constants ---------------------------------------------------------------------------------------
inline constexpr uint64_t kPage = 4096, kW = 256, kS = 8, kRowBytes = kW + kS, kRowsPerPage = kPage / kRowBytes;
inline constexpr uint64_t kPayload = kRowsPerPage * kRowBytes;  // 3960
inline constexpr uint32_t kHeads = 24, kWorld = 4, kVersion = 2, kFlagHeadModW = 1;
inline constexpr size_t kHdrDigestOff = 656, kHdrEnd = 664;
inline constexpr uint64_t kNotOwned = ~uint64_t(0);
inline constexpr char kMagic[8] = {'D', 'S', '4', '1', 'E', 'N', 'G', '2'};
static_assert(kRowsPerPage == 15 && kPayload == 3960, "packed4k geometry");

// engram_hash_meta_1214.bin (DS41EGH1): <8s6I> header, <8Q48I48I> tables, <129280I> token map, sha256 footer.
inline constexpr size_t kMetaVocab = 129280, kMetaTablesOff = 32, kMetaPrimesOff = 96, kMetaOffsetsOff = 288,
                        kMetaTablesEnd = 480, kMetaShaOff = kMetaTablesEnd + 4 * kMetaVocab, kMetaBytes = kMetaShaOff + 32;
static_assert(kMetaBytes == 517632, "DS41EGH1 size");
inline constexpr const char* kConstantsSha = "0c5426a30305e39b18b2032489a73354da3c403f03e4cb59a7e366ae424ff36a";
inline constexpr const char* kManifestName = "engram_v2_manifest.json";

[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error(m); }
[[noreturn]] inline void fail_errno(const std::string& m) { fail(m + ": " + std::strerror(errno)); }

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
inline uint64_t fnv1a64(const uint8_t* d, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= d[i]; h *= 1099511628211ULL; }
    return h;
}
inline uint32_t get32(const uint8_t* p) { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= uint32_t(p[i]) << (8 * i); return v; }
inline uint64_t get64(const uint8_t* p) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i); return v; }
inline void put32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)); }
inline void put64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i)); }
inline bool all_zero(const uint8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) if (p[i]) return false; return true; }
inline uint64_t pages_for(uint64_t rows) { return (rows + kRowsPerPage - 1) / kRowsPerPage; }
inline std::string shard_name(uint32_t layer, uint32_t rank) {
    return "engram_L" + std::to_string(layer) + "_rank" + std::to_string(rank) + ".bin";
}
inline std::string hex(const uint8_t* d, size_t n) {
    static const char* k = "0123456789abcdef";
    std::string s(2 * n, '0');
    for (size_t i = 0; i < n; ++i) { s[2 * i] = k[d[i] >> 4]; s[2 * i + 1] = k[d[i] & 15]; }
    return s;
}
inline std::string hex64(uint64_t v) { char b[19]; std::snprintf(b, sizeof b, "0x%016llx", (unsigned long long)v); return b; }

// ---- SHA-256 (FIPS 180-4) -----------------------------------------------------------------------------------
struct Sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf[64] = {};
    size_t n = 0;
    uint64_t bytes = 0;
    static uint32_t rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, size_t len) {
        auto* p = static_cast<const uint8_t*>(data);
        bytes += len;
        if (n) {
            const size_t take = std::min(64 - n, len);
            std::memcpy(buf + n, p, take);
            n += take; p += take; len -= take;
            if (n == 64) { block(buf); n = 0; }
        }
        for (; len >= 64; p += 64, len -= 64) block(p);
        if (len) { std::memcpy(buf, p, len); n = len; }
    }
    std::array<uint8_t, 32> final() {
        const uint64_t bits = bytes * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (n != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = uint8_t(bits >> (56 - 8 * i));
        update(len, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 4; ++j) out[4 * i + j] = uint8_t(h[i] >> (24 - 8 * j));
        return out;
    }
};
inline std::string sha256_hex(const void* d, size_t n) { Sha256 s; s.update(d, n); auto o = s.final(); return hex(o.data(), 32); }

// ---- POSIX I/O helpers --------------------------------------------------------------------------------------
struct Fd {
    int fd = -1;
    Fd() = default;
    explicit Fd(int f) : fd(f) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& o) noexcept : fd(o.fd) { o.fd = -1; }
    Fd& operator=(Fd&& o) noexcept { if (this != &o) { reset(); fd = o.fd; o.fd = -1; } return *this; }
    ~Fd() { reset(); }
    void reset() { if (fd >= 0) ::close(fd); fd = -1; }
};
inline Fd open_ro(const std::string& p) {
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail_errno("open " + p);
    return Fd(fd);
}
inline uint64_t fd_size(int fd, const std::string& p) {
    struct stat st{};
    if (::fstat(fd, &st) != 0) fail_errno("fstat " + p);
    return uint64_t(st.st_size);
}
inline void read_full(int fd, void* buf, size_t len, uint64_t off, const std::string& what) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len) {
        const ssize_t r = ::pread(fd, p, len, off_t(off));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) fail_errno("pread " + what);
        if (r == 0) fail("pread " + what + ": unexpected EOF at " + std::to_string(off));
        p += r; off += uint64_t(r); len -= size_t(r);
    }
}
inline void write_full(int fd, const void* buf, size_t len, uint64_t off, const std::string& what) {
    auto* p = static_cast<const uint8_t*>(buf);
    while (len) {
        const ssize_t r = ::pwrite(fd, p, len, off_t(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) fail_errno("pwrite " + what);
        p += r; off += uint64_t(r); len -= size_t(r);
    }
}
inline void drop_cache(int fd, uint64_t off, uint64_t len) {
#if defined(__linux__)
    (void)::posix_fadvise(fd, off_t(off), off_t(len), POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)off; (void)len;
#endif
}
inline void fsync_dir(const std::string& dir) {
    Fd d(::open(dir.c_str(), O_RDONLY | O_CLOEXEC));
    if (d.fd >= 0) (void)::fsync(d.fd);
}
inline std::vector<uint8_t> read_file(const std::string& p) {
    Fd f = open_ro(p);
    std::vector<uint8_t> v(fd_size(f.fd, p));
    if (!v.empty()) read_full(f.fd, v.data(), v.size(), 0, p);
    return v;
}
inline void write_file_atomic(const std::string& p, const void* d, size_t n) {
    const std::string tmp = p + ".tmp";
    {
        Fd f(::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644));
        if (f.fd < 0) fail_errno("open " + tmp);
        write_full(f.fd, d, n, 0, tmp);
        if (::fsync(f.fd) != 0) fail_errno("fsync " + tmp);
    }
    if (::rename(tmp.c_str(), p.c_str()) != 0) fail_errno("rename " + tmp);
    fsync_dir(fs::path(p).parent_path().string().empty() ? "." : fs::path(p).parent_path().string());
}
struct AlignedBuf {
    uint8_t* p = nullptr;
    explicit AlignedBuf(size_t n) {
        void* m = nullptr;
        if (::posix_memalign(&m, kPage, std::max<size_t>(n, kPage)) != 0) fail("posix_memalign failed");
        p = static_cast<uint8_t*>(m);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    ~AlignedBuf() { std::free(p); }
};

// ---- Hash meta (DS41EGH1) -----------------------------------------------------------------------------------
struct Meta {
    std::string path, footer_sha, tables_sha;
    uint32_t primes[2][kHeads] = {}, offsets[2][kHeads] = {};
};
inline Meta parse_meta(const std::vector<uint8_t>& d, const std::string& path, bool strict_1214) {
    if (d.size() != kMetaBytes) fail(path + ": DS41EGH1 must be " + std::to_string(kMetaBytes) + " bytes, got " + std::to_string(d.size()));
    if (std::memcmp(d.data(), "DS41EGH1", 8) != 0) fail(path + ": bad magic (want DS41EGH1)");
    if (get32(&d[8]) != 1 || get32(&d[12]) != kMetaVocab || get32(&d[24]) != 1 || get32(&d[28]) != 14)
        fail(path + ": bad DS41EGH1 header (version/vocab/layers)");
    Meta m;
    m.path = path;
    m.footer_sha = sha256_hex(d.data(), kMetaShaOff);
    if (m.footer_sha != hex(&d[kMetaShaOff], 32)) fail(path + ": SHA-256 footer mismatch");
    m.tables_sha = sha256_hex(&d[kMetaTablesOff], kMetaTablesEnd - kMetaTablesOff);
    if (strict_1214 && m.tables_sha != kConstantsSha)
        fail(path + ": tables SHA-256 " + m.tables_sha + " differs from 1214 CONSTANTS_SHA " + kConstantsSha);
    for (int li = 0; li < 2; ++li) {
        uint64_t acc = 0;
        for (uint32_t h = 0; h < kHeads; ++h) {
            m.primes[li][h] = get32(&d[kMetaPrimesOff + 4 * (li * kHeads + h)]);
            m.offsets[li][h] = get32(&d[kMetaOffsetsOff + 4 * (li * kHeads + h)]);
            if (m.primes[li][h] == 0 || m.offsets[li][h] != acc) fail(path + ": primes/offsets are not a contiguous partition");
            acc += m.primes[li][h];
        }
    }
    return m;
}
inline Meta load_meta(const std::string& path, bool strict_1214) { return parse_meta(read_file(path), path, strict_1214); }

struct Geo {
    uint32_t layer = 0;
    uint64_t n[kHeads] = {}, g0[kHeads] = {}, total = 0;
    uint64_t v1_begin(uint32_t r) const { return std::min<uint64_t>(r * ((total + kWorld - 1) / kWorld), total); }
    uint64_t v1_end(uint32_t r) const { return v1_begin(r + 1); }
};
inline Geo geo_of(const Meta& m, uint32_t layer) {
    if (layer != 1 && layer != 14) fail("layer must be 1 or 14");
    const int li = layer == 1 ? 0 : 1;
    Geo g;
    g.layer = layer;
    for (uint32_t h = 0; h < kHeads; ++h) { g.n[h] = m.primes[li][h]; g.g0[h] = m.offsets[li][h]; g.total += g.n[h]; }
    return g;
}

// ---- BalancedShardHeaderV2 (byte-for-byte mirror of ds41_engram_hot_cache.hpp:2064-2228) ---------------------
struct Hdr {
    char magic[8] = {'D', 'S', '4', '1', 'E', 'N', 'G', '2'};
    uint32_t version = kVersion, flags = kFlagHeadModW, layer_id = 0, rank = 0, world_size = kWorld, num_heads = kHeads;
    uint64_t total_rows = 0, local_rows = 0, data_offset_bytes = kPage;
    uint8_t head_owner[kHeads] = {};
    uint64_t head_global_start[kHeads] = {}, head_num_rows[kHeads] = {}, head_local_start[kHeads] = {};
    uint64_t header_digest = 0;
};
inline Hdr make_header(const Geo& g, uint32_t rank) {
    if (rank >= kWorld) fail("rank must be 0..3");
    Hdr h;
    h.layer_id = g.layer;
    h.rank = rank;
    h.total_rows = g.total;
    for (uint32_t i = 0; i < kHeads; ++i) {
        h.head_owner[i] = uint8_t(i % kWorld);
        h.head_global_start[i] = g.g0[i];
        h.head_num_rows[i] = g.n[i];
        h.head_local_start[i] = kNotOwned;
        if (i % kWorld == rank) { h.head_local_start[i] = h.local_rows; h.local_rows += g.n[i]; }
    }
    return h;
}
inline void encode_header(const Hdr& h, uint8_t page[kPage]) {
    std::memset(page, 0, kPage);
    std::memcpy(page, kMagic, 8);
    put32(page + 8, h.version); put32(page + 12, h.flags); put32(page + 16, h.layer_id);
    put32(page + 20, h.rank); put32(page + 24, h.world_size); put32(page + 28, h.num_heads);
    put64(page + 32, h.total_rows); put64(page + 40, h.local_rows); put64(page + 48, h.data_offset_bytes);
    std::memcpy(page + 56, h.head_owner, kHeads);
    for (uint32_t i = 0; i < kHeads; ++i) {
        put64(page + 80 + 8 * i, h.head_global_start[i]);
        put64(page + 272 + 8 * i, h.head_num_rows[i]);
        put64(page + 464 + 8 * i, h.head_local_start[i]);
    }
    put64(page + kHdrDigestOff, fnv1a64(page, kHdrDigestOff));
}
inline bool decode_header(const uint8_t page[kPage], Hdr& out) {
    if (std::memcmp(page, kMagic, 8) != 0) return false;
    const uint64_t digest = get64(page + kHdrDigestOff);
    if (digest != fnv1a64(page, kHdrDigestOff)) return false;
    Hdr h;
    std::memcpy(h.magic, page, 8);
    h.version = get32(page + 8); h.flags = get32(page + 12); h.layer_id = get32(page + 16);
    h.rank = get32(page + 20); h.world_size = get32(page + 24); h.num_heads = get32(page + 28);
    h.total_rows = get64(page + 32); h.local_rows = get64(page + 40); h.data_offset_bytes = get64(page + 48);
    std::memcpy(h.head_owner, page + 56, kHeads);
    for (uint32_t i = 0; i < kHeads; ++i) {
        h.head_global_start[i] = get64(page + 80 + 8 * i);
        h.head_num_rows[i] = get64(page + 272 + 8 * i);
        h.head_local_start[i] = get64(page + 464 + 8 * i);
    }
    h.header_digest = digest;
    out = h;
    return true;
}
// Same checks as validate_balanced_shard_header_v2 (the engine gate at 07_engram_store.cuh:258-262).
inline bool validate_struct(const Hdr& h, uint32_t layer, uint32_t rank, uint32_t world, uint64_t file_size) {
    if (std::memcmp(h.magic, kMagic, 8) != 0 || h.version != kVersion || h.layer_id != layer || h.rank != rank) return false;
    if (h.world_size != world || h.world_size == 0 || h.rank >= h.world_size || h.num_heads != kHeads) return false;
    if (h.data_offset_bytes < kPage || h.data_offset_bytes % kPage != 0) return false;
    if (h.total_rows == 0 || h.local_rows == 0 || h.local_rows > h.total_rows) return false;
    uint64_t sg = 0, sl = 0;
    for (uint32_t i = 0; i < h.num_heads; ++i) {
        if (h.head_owner[i] >= h.world_size || h.head_global_start[i] != sg || h.head_num_rows[i] == 0) return false;
        sg += h.head_num_rows[i];
        if (h.head_owner[i] == h.rank) {
            if (h.head_local_start[i] != sl) return false;
            sl += h.head_num_rows[i];
        } else if (h.head_local_start[i] != kNotOwned) {
            return false;
        }
    }
    if (sg != h.total_rows || sl != h.local_rows) return false;
    return file_size >= h.data_offset_bytes + pages_for(h.local_rows) * kPage;
}
// Strict: engine checks + byte-identical to the canonical encoding for this hash meta (owner = h % 4, flags,
// data offset 4096, head ranges == primes/offsets, zero tail) + exact file size. Empty string means OK.
inline std::string check_header_strict(const uint8_t page[kPage], const Geo& g, uint32_t rank, uint64_t file_size) {
    Hdr h;
    if (!decode_header(page, h)) return "header: bad magic or FNV-1a digest";
    if (!validate_struct(h, g.layer, rank, kWorld, file_size)) return "header: fails validate_balanced_shard_header_v2 checks";
    uint8_t want[kPage];
    const Hdr exp = make_header(g, rank);
    encode_header(exp, want);
    if (std::memcmp(page, want, kPage) != 0)
        return "header: not the canonical encoding for this hash meta (owner/flags/offset/head ranges/tail differ)";
    const uint64_t need = kPage + pages_for(exp.local_rows) * kPage;
    if (file_size != need) return "size " + std::to_string(file_size) + " != expected " + std::to_string(need);
    return "";
}

// ---- Minimal JSON parser (safetensors headers, our manifest) ------------------------------------------------
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    std::string s;  // string value or raw number token
    bool b = false;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;
    const JVal* get(const std::string& key) const {
        for (auto& kv : o) if (kv.first == key) return &kv.second;
        return nullptr;
    }
};
struct JParser {
    const char* p;
    const char* e;
    int depth = 0;
    [[noreturn]] void bad(const char* w) { fail(std::string("JSON parse error: ") + w); }
    void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool eat(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
    void expect(char c) { if (!eat(c)) bad("unexpected character"); }
    uint32_t hex4() {
        if (e - p < 4) bad("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i, ++p) {
            const char c = *p;
            v = v * 16 + (c >= '0' && c <= '9' ? uint32_t(c - '0') : c >= 'a' && c <= 'f' ? uint32_t(c - 'a' + 10)
                          : c >= 'A' && c <= 'F' ? uint32_t(c - 'A' + 10) : (bad("bad hex digit"), 0u));
        }
        return v;
    }
    static void utf8(std::string& s, uint32_t cp) {
        if (cp < 0x80) s += char(cp);
        else if (cp < 0x800) { s += char(0xC0 | cp >> 6); s += char(0x80 | (cp & 63)); }
        else if (cp < 0x10000) { s += char(0xE0 | cp >> 12); s += char(0x80 | (cp >> 6 & 63)); s += char(0x80 | (cp & 63)); }
        else { s += char(0xF0 | cp >> 18); s += char(0x80 | (cp >> 12 & 63)); s += char(0x80 | (cp >> 6 & 63)); s += char(0x80 | (cp & 63)); }
    }
    std::string str() {
        ws();
        if (p >= e || *p != '"') bad("expected string");
        ++p;
        std::string out;
        for (;;) {
            if (p >= e) bad("unterminated string");
            const char c = *p++;
            if (c == '"') return out;
            if (uint8_t(c) < 0x20) bad("control character in string");
            if (c != '\\') { out += c; continue; }
            if (p >= e) bad("unterminated escape");
            switch (const char x = *p++) {
                case '"': case '\\': case '/': out += x; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xDC00 && cp <= 0xDFFF) bad("lone low surrogate");
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (e - p < 6 || p[0] != '\\' || p[1] != 'u') bad("lone high surrogate");
                        p += 2;
                        const uint32_t lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) bad("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: bad("bad escape");
            }
        }
    }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if (size_t(e - p) >= n && std::memcmp(p, w, n) == 0) { p += n; return true; }
        return false;
    }
    JVal value() {
        if (++depth > 64) bad("nesting too deep");
        ws();
        if (p >= e) bad("unexpected end");
        JVal v;
        const char c = *p;
        if (c == '{') {
            ++p;
            v.k = JVal::Obj;
            if (!eat('}')) {
                do { std::string key = str(); expect(':'); v.o.emplace_back(std::move(key), value()); } while (eat(','));
                expect('}');
            }
        } else if (c == '[') {
            ++p;
            v.k = JVal::Arr;
            if (!eat(']')) {
                do v.a.push_back(value()); while (eat(','));
                expect(']');
            }
        } else if (c == '"') {
            v.k = JVal::Str;
            v.s = str();
        } else if (lit("true")) { v.k = JVal::Bool; v.b = true; }
        else if (lit("false")) { v.k = JVal::Bool; }
        else if (lit("null")) { v.k = JVal::Null; }
        else if (c == '-' || (c >= '0' && c <= '9')) {
            const char* s = p;
            while (p < e && *p && (std::strchr("+-.eE", *p) || (*p >= '0' && *p <= '9'))) ++p;
            v.k = JVal::Num;
            v.s.assign(s, p);
        } else {
            bad("unexpected token");
        }
        --depth;
        return v;
    }
};
inline JVal parse_json(const char* d, size_t n) {
    JParser jp{d, d + n};
    JVal v = jp.value();
    jp.ws();
    if (jp.p != jp.e) fail("JSON parse error: trailing data");
    return v;
}
inline uint64_t json_u64(const JVal* v, const std::string& what) {
    if (!v || v->k != JVal::Num || v->s.empty()) fail(what + ": expected non-negative integer");
    uint64_t x = 0;
    for (char c : v->s) {
        if (c < '0' || c > '9') fail(what + ": expected non-negative integer, got " + v->s);
        if (x > (~uint64_t(0) - uint64_t(c - '0')) / 10) fail(what + ": integer overflow");
        x = x * 10 + uint64_t(c - '0');
    }
    return x;
}

// ---- Safetensors source -------------------------------------------------------------------------------------
struct Tensor { std::string dtype; std::vector<uint64_t> shape; uint64_t begin = 0, end = 0; };
inline Tensor tensor_info(const JVal& root, const std::string& name, const std::string& file) {
    const JVal* t = nullptr;
    int hits = 0;
    for (auto& kv : root.o) if (kv.first == name) { t = &kv.second; ++hits; }
    if (hits != 1) fail(file + ": tensor '" + name + "' found " + std::to_string(hits) + " times (want 1)");
    if (t->k != JVal::Obj) fail(file + ": tensor '" + name + "' entry is not an object");
    Tensor out;
    const JVal* dt = t->get("dtype");
    const JVal* sh = t->get("shape");
    const JVal* off = t->get("data_offsets");
    if (!dt || dt->k != JVal::Str || !sh || sh->k != JVal::Arr || !off || off->k != JVal::Arr || off->a.size() != 2)
        fail(file + ": tensor '" + name + "' lacks dtype/shape/data_offsets");
    out.dtype = dt->s;
    for (auto& d : sh->a) out.shape.push_back(json_u64(&d, name + ".shape"));
    out.begin = json_u64(&off->a[0], name + ".data_offsets[0]");
    out.end = json_u64(&off->a[1], name + ".data_offsets[1]");
    if (out.begin > out.end) fail(file + ": tensor '" + name + "' has begin > end");
    return out;
}
struct Src {
    std::string path;
    Fd fd;
    uint64_t file_bytes = 0, w_off = 0, s_off = 0, rows = 0;
};
inline const char* src_file_for(uint32_t layer) {
    return layer == 1 ? "model-00047-of-00048.safetensors" : "model-00048-of-00048.safetensors";
}
inline Src open_src(const std::string& model_dir, const Geo& g) {
    Src s;
    s.path = model_dir + "/" + src_file_for(g.layer);
    s.fd = open_ro(s.path);
    s.file_bytes = fd_size(s.fd.fd, s.path);
    uint8_t lenb[8];
    if (s.file_bytes < 8) fail(s.path + ": too small for safetensors");
    read_full(s.fd.fd, lenb, 8, 0, s.path);
    const uint64_t hlen = get64(lenb);
    if (hlen == 0 || hlen > (256ull << 20) || 8 + hlen > s.file_bytes) fail(s.path + ": bad safetensors header length");
    std::string hdr(hlen, '\0');
    read_full(s.fd.fd, &hdr[0], hlen, 8, s.path);
    const JVal root = parse_json(hdr.data(), hdr.size());
    if (root.k != JVal::Obj) fail(s.path + ": safetensors header is not an object");
    const std::string base = "layers." + std::to_string(g.layer) + ".engram.embed.";
    const Tensor w = tensor_info(root, base + "weight", s.path), sc = tensor_info(root, base + "scale", s.path);
    const uint64_t data0 = 8 + hlen, data_bytes = s.file_bytes - data0;
    if (w.dtype != "F8_E4M3" || sc.dtype != "F8_E8M0") fail(s.path + ": dtypes " + w.dtype + "/" + sc.dtype + " (want F8_E4M3/F8_E8M0)");
    if (w.shape != std::vector<uint64_t>{g.total, kW} || sc.shape != std::vector<uint64_t>{g.total, kS})
        fail(s.path + ": engram shapes do not match hash meta total_rows=" + std::to_string(g.total) + " x 256 / x 8");
    if (w.end - w.begin != g.total * kW || sc.end - sc.begin != g.total * kS || w.end > data_bytes || sc.end > data_bytes)
        fail(s.path + ": engram data_offsets size or bounds mismatch");
    s.w_off = data0 + w.begin;
    s.s_off = data0 + sc.begin;
    s.rows = g.total;
#if defined(__linux__)
    (void)::posix_fadvise(s.fd.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    return s;
}

// ---- Packing ------------------------------------------------------------------------------------------------
// Builds the packed pages for local rows [lr0, lr0 + nrows) of `h` (lr0 must be a multiple of 15).
inline void build_chunk(const Geo& g, const Hdr& h, const Src& s, uint64_t lr0, uint64_t nrows,
                        uint8_t* out, uint8_t* wbuf, uint8_t* sbuf) {
    std::memset(out, 0, pages_for(nrows) * kPage);
    const uint64_t end = lr0 + nrows;
    for (uint32_t i = h.rank; i < kHeads; i += kWorld) {
        const uint64_t hs = h.head_local_start[i], he = hs + g.n[i];
        if (he <= lr0) continue;
        if (hs >= end) break;
        const uint64_t a = std::max(lr0, hs), b = std::min(end, he), cnt = b - a, gid0 = g.g0[i] + (a - hs);
        read_full(s.fd.fd, wbuf, cnt * kW, s.w_off + gid0 * kW, s.path);
        read_full(s.fd.fd, sbuf, cnt * kS, s.s_off + gid0 * kS, s.path);
        drop_cache(s.fd.fd, s.w_off + gid0 * kW, cnt * kW);
        drop_cache(s.fd.fd, s.s_off + gid0 * kS, cnt * kS);
        for (uint64_t k = 0; k < cnt; ++k) {
            const uint64_t j = a - lr0 + k;
            uint8_t* dst = out + (j / kRowsPerPage) * kPage + (j % kRowsPerPage) * kRowBytes;
            std::memcpy(dst, wbuf + k * kW, kW);
            std::memcpy(dst + kW, sbuf + k * kS, kS);
        }
    }
}

struct Opts {
    std::string model_dir, hash_meta, out_dir, v2_dir, v1_dir, v2_file, v1_file;
    std::vector<uint32_t> layers{1, 14}, ranks{0, 1, 2, 3};
    unsigned threads = 4;
    uint64_t samples = 10000, chunk_pages = 4096;  // 16 MiB pages + 15 MiB weights per thread in flight
    uint32_t layer = 0, v2_rank = 0, v1_rank = 0;
    bool force = false, strict_meta = true, quiet = false;
};

struct FileResult {
    uint32_t layer = 0, rank = 0;
    std::string name, sha;
    uint64_t local_rows = 0, pages = 0, bytes = 0, header_fnv = 0;
    double secs = 0;
};

static std::mutex g_log_mu;
#define EV2_LOG(o, ...) do { if (!(o).quiet) { std::lock_guard<std::mutex> lk_(g_log_mu); std::fprintf(stderr, __VA_ARGS__); } } while (0)

inline double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

template <class F> void parallel_jobs(size_t n, unsigned threads, F&& fn) {
    std::atomic<size_t> next{0};
    std::vector<std::string> errs(n);
    auto worker = [&] {
        for (size_t i; (i = next.fetch_add(1)) < n;) {
            try { fn(i); } catch (const std::exception& e) { errs[i] = e.what(); }
        }
    };
    std::vector<std::thread> ts;
    const size_t t = std::max<size_t>(1, std::min<size_t>(threads, n));
    for (size_t i = 0; i < t; ++i) ts.emplace_back(worker);
    for (auto& th : ts) th.join();
    std::string all;
    for (auto& e : errs) if (!e.empty()) all += e + "\n";
    if (!all.empty()) fail(all);
}

// Never overwrite a non-DS41ENG2 file (protects the v1 backup); overwrite a DS41ENG2 file only with --force.
inline void guard_target(const std::string& path, bool force) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        if (errno == ENOENT) return;
        fail_errno("stat " + path);
    }
    uint8_t magic[8] = {};
    if (st.st_size >= 8) { Fd f = open_ro(path); read_full(f.fd, magic, 8, 0, path); }
    if (std::memcmp(magic, kMagic, 8) != 0) fail(path + " exists and is not DS41ENG2 (v1 backup?): refusing to overwrite");
    if (!force) fail(path + " exists; pass --force to overwrite a DS41ENG2 file");
}

inline int open_out(const std::string& p, bool& direct) {
    direct = false;
#if defined(__linux__) && defined(O_DIRECT)
    int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0644);
    if (fd >= 0) { direct = true; return fd; }
    if (errno != EINVAL) fail_errno("open " + p);
#endif
    const int f = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (f < 0) fail_errno("open " + p);
#if defined(__APPLE__)
    (void)::fcntl(f, F_NOCACHE, 1);
#endif
    return f;
}

inline FileResult write_shard(const Opts& o, const Geo& g, uint32_t rank, const Src& s) {
    const auto t0 = std::chrono::steady_clock::now();
    const Hdr h = make_header(g, rank);
    FileResult r;
    r.layer = g.layer; r.rank = rank; r.name = shard_name(g.layer, rank); r.local_rows = h.local_rows;
    r.pages = pages_for(h.local_rows); r.bytes = kPage + r.pages * kPage;
    const std::string path = o.out_dir + "/" + r.name, part = path + ".partial";
    guard_target(path, o.force);
    bool direct = false;
    Fd fd(open_out(part, direct));
    try {
        const uint64_t chunk_rows = o.chunk_pages * kRowsPerPage;
        AlignedBuf hdr(kPage), out(o.chunk_pages * kPage);
        std::vector<uint8_t> wbuf(chunk_rows * kW), sbuf(chunk_rows * kS);
        encode_header(h, hdr.p);
        r.header_fnv = get64(hdr.p + kHdrDigestOff);
        Sha256 sha;
        sha.update(hdr.p, kPage);
        write_full(fd.fd, hdr.p, kPage, 0, part);
        uint64_t next_log = 4ull << 30;
        for (uint64_t lr0 = 0; lr0 < h.local_rows; lr0 += chunk_rows) {
            const uint64_t n = std::min(chunk_rows, h.local_rows - lr0), bytes = pages_for(n) * kPage;
            const uint64_t off = kPage + (lr0 / kRowsPerPage) * kPage;
            build_chunk(g, h, s, lr0, n, out.p, wbuf.data(), sbuf.data());
            sha.update(out.p, bytes);
            write_full(fd.fd, out.p, bytes, off, part);
            if (!direct) drop_cache(fd.fd, off, bytes);
            if (off + bytes >= next_log) {
                next_log += 4ull << 30;
                EV2_LOG(o, "[ev2] %s %.1f/%.1f GiB %.0f MiB/s\n", r.name.c_str(), (off + bytes) / 1073741824.0,
                        r.bytes / 1073741824.0, (off + bytes) / 1048576.0 / std::max(1e-9, secs_since(t0)));
            }
        }
        if (::fsync(fd.fd) != 0) fail_errno("fsync " + part);
        if (fd_size(fd.fd, part) != r.bytes) fail(part + ": size mismatch after write");
        fd.reset();
        if (::rename(part.c_str(), path.c_str()) != 0) fail_errno("rename " + part);
        fsync_dir(o.out_dir);
        const auto d = sha.final();
        r.sha = hex(d.data(), 32);
    } catch (...) {
        fd.reset();
        ::unlink(part.c_str());
        throw;
    }
    r.secs = secs_since(t0);
    EV2_LOG(o, "[ev2] wrote %s rows=%llu bytes=%llu sha256=%s odirect=%d %.1fs\n", r.name.c_str(),
            (unsigned long long)r.local_rows, (unsigned long long)r.bytes, r.sha.c_str(), direct ? 1 : 0, r.secs);
    return r;
}

inline std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += char(c);
    }
    return o + "\"";
}

inline void write_manifest(const Opts& o, const Meta& m, const std::map<uint32_t, Src>& srcs, const std::vector<FileResult>& rs) {
    // The manifest lists only this run's files; run all layers/ranks in one invocation.
    std::ostringstream j;
    j << "{\n  \"format\": \"DS41ENG2\",\n  \"version\": 2,\n  \"world_size\": 4,\n  \"owner_rule\": \"head_flat % 4\",\n"
      << "  \"data_offset_bytes\": 4096,\n  \"rows_per_page\": 15,\n  \"row_bytes\": 264,\n"
      << "  \"tool\": \"tools/engram_v2_repack.cpp\",\n  \"created_unix\": " << std::time(nullptr) << ",\n"
      << "  \"hash_meta\": {\"path\": " << json_str(m.path) << ", \"footer_sha256\": \"" << m.footer_sha
      << "\", \"tables_sha256\": \"" << m.tables_sha << "\"},\n  \"sources\": [";
    bool first = true;
    for (auto& kv : srcs) {
        j << (first ? "\n" : ",\n") << "    {\"layer\": " << kv.first << ", \"path\": " << json_str(kv.second.path)
          << ", \"bytes\": " << kv.second.file_bytes << ", \"rows\": " << kv.second.rows << "}";
        first = false;
    }
    j << "\n  ],\n  \"files\": [";
    for (size_t i = 0; i < rs.size(); ++i) {
        const FileResult& r = rs[i];
        j << (i ? ",\n" : "\n") << "    {\"name\": " << json_str(r.name) << ", \"layer\": " << r.layer << ", \"rank\": " << r.rank
          << ", \"owned_heads\": [";
        for (uint32_t h = r.rank, k = 0; h < kHeads; h += kWorld, ++k) j << (k ? ", " : "") << h;
        j << "], \"local_rows\": " << r.local_rows << ", \"pages\": " << r.pages << ", \"bytes\": " << r.bytes
          << ", \"sha256\": \"" << r.sha << "\", \"header_fnv1a64\": \"" << hex64(r.header_fnv) << "\"}";
    }
    j << "\n  ]\n}\n";
    const std::string text = j.str();
    write_file_atomic(o.out_dir + "/" + kManifestName, text.data(), text.size());
}

inline std::vector<FileResult> run_repack(const Opts& o) {
    if (o.model_dir.empty() || o.hash_meta.empty() || o.out_dir.empty()) fail("--repack needs --model-dir, --hash-meta, --out-dir");
    const Meta m = load_meta(o.hash_meta, o.strict_meta);
    fs::create_directories(o.out_dir);
    std::map<uint32_t, Src> srcs;
    std::map<uint32_t, Geo> geos;
    for (uint32_t L : o.layers) { geos[L] = geo_of(m, L); srcs.emplace(L, open_src(o.model_dir, geos[L])); }
    std::vector<std::pair<uint32_t, uint32_t>> jobs;
    uint64_t need = 0;
    for (uint32_t L : o.layers)
        for (uint32_t r : o.ranks) {
            jobs.emplace_back(L, r);
            need += kPage + pages_for(make_header(geos[L], r).local_rows) * kPage;
            guard_target(o.out_dir + "/" + shard_name(L, r), o.force);  // fail before any write
        }
    struct statvfs sv{};
    if (::statvfs(o.out_dir.c_str(), &sv) == 0 && uint64_t(sv.f_bavail) * sv.f_frsize < need + (1ull << 30))
        fail("not enough free space in " + o.out_dir + ": need " + std::to_string(need) + " bytes + 1 GiB margin");
    EV2_LOG(o, "[ev2] repack %zu files, %.1f GiB, threads=%u, meta tables_sha256=%s\n", jobs.size(), need / 1073741824.0,
            o.threads, m.tables_sha.c_str());
    std::vector<FileResult> rs(jobs.size());
    parallel_jobs(jobs.size(), o.threads, [&](size_t i) {
        rs[i] = write_shard(o, geos[jobs[i].first], jobs[i].second, srcs.at(jobs[i].first));
    });
    write_manifest(o, m, srcs, rs);
    return rs;
}

// ---- Verify against the source safetensors (full, every byte) -----------------------------------------------
inline std::map<std::string, std::string> manifest_shas(const std::string& dir) {
    std::map<std::string, std::string> out;
    const std::string p = dir + "/" + kManifestName;
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) return out;
    const auto d = read_file(p);
    const JVal root = parse_json(reinterpret_cast<const char*>(d.data()), d.size());
    const JVal* files = root.get("files");
    if (!files || files->k != JVal::Arr) fail(p + ": no files array");
    for (auto& f : files->a) {
        const JVal* n = f.get("name");
        const JVal* s = f.get("sha256");
        if (n && s && n->k == JVal::Str && s->k == JVal::Str) out[n->s] = s->s;
    }
    return out;
}

inline std::string verify_src_file(const Opts& o, const Geo& g, uint32_t rank, const Src& s, std::string& sha_out) {
    try {
        const std::string path = o.v2_dir + "/" + shard_name(g.layer, rank);
        Fd fd = open_ro(path);
        const uint64_t fsz = fd_size(fd.fd, path);
        uint8_t page0[kPage];
        if (fsz < kPage) return path + ": shorter than one page";
        read_full(fd.fd, page0, kPage, 0, path);
        const std::string hw = check_header_strict(page0, g, rank, fsz);
        if (!hw.empty()) return path + ": " + hw;
        const Hdr h = make_header(g, rank);
        const uint64_t chunk_rows = o.chunk_pages * kRowsPerPage;
        std::vector<uint8_t> want(o.chunk_pages * kPage), got(o.chunk_pages * kPage), wbuf(chunk_rows * kW), sbuf(chunk_rows * kS);
        Sha256 sha;
        sha.update(page0, kPage);
        for (uint64_t lr0 = 0; lr0 < h.local_rows; lr0 += chunk_rows) {
            const uint64_t n = std::min(chunk_rows, h.local_rows - lr0), bytes = pages_for(n) * kPage;
            const uint64_t off = kPage + (lr0 / kRowsPerPage) * kPage;
            build_chunk(g, h, s, lr0, n, want.data(), wbuf.data(), sbuf.data());
            read_full(fd.fd, got.data(), bytes, off, path);
            drop_cache(fd.fd, off, bytes);
            sha.update(got.data(), bytes);
            if (std::memcmp(want.data(), got.data(), bytes) != 0) {
                size_t b = 0;
                while (want[b] == got[b]) ++b;
                const uint64_t page = lr0 / kRowsPerPage + b / kPage, in = b % kPage;
                return path + ": byte mismatch at file offset " + std::to_string(off + b) + " (data page " + std::to_string(page) +
                       (in >= kPayload ? ", pad byte)" : ", local_row " + std::to_string(page * kRowsPerPage + in / kRowBytes) + ")");
            }
        }
        const auto d = sha.final();
        sha_out = hex(d.data(), 32);
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}

inline bool run_verify_src(const Opts& o) {
    if (o.model_dir.empty() || o.hash_meta.empty() || o.v2_dir.empty()) fail("--verify-src needs --model-dir, --hash-meta, --v2-dir");
    const Meta m = load_meta(o.hash_meta, o.strict_meta);
    std::map<uint32_t, Src> srcs;
    std::map<uint32_t, Geo> geos;
    for (uint32_t L : o.layers) { geos[L] = geo_of(m, L); srcs.emplace(L, open_src(o.model_dir, geos[L])); }
    const auto man = manifest_shas(o.v2_dir);
    std::vector<std::pair<uint32_t, uint32_t>> jobs;
    for (uint32_t L : o.layers) for (uint32_t r : o.ranks) jobs.emplace_back(L, r);
    std::vector<std::string> err(jobs.size()), sha(jobs.size());
    parallel_jobs(jobs.size(), o.threads, [&](size_t i) {
        err[i] = verify_src_file(o, geos[jobs[i].first], jobs[i].second, srcs.at(jobs[i].first), sha[i]);
    });
    bool ok = true;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const std::string name = shard_name(jobs[i].first, jobs[i].second);
        std::string note;
        if (err[i].empty()) {
            auto it = man.find(name);
            if (it == man.end()) note = " manifest=absent";
            else if (it->second == sha[i]) note = " manifest=match";
            else { err[i] = "sha256 differs from manifest " + it->second; }
        }
        ok = ok && err[i].empty();
        if (err[i].empty()) EV2_LOG(o, "[ev2] verify-src %s PASS sha256=%s%s\n", name.c_str(), sha[i].c_str(), note.c_str());
        else EV2_LOG(o, "[ev2] verify-src %s FAIL: %s\n", name.c_str(), err[i].c_str());
    }
    return ok;
}

// ---- Verify against a v1 shard (head boundaries + page straddles + deterministic samples) -------------------
struct PairResult {
    bool ok = false;
    uint64_t segments = 0, inter_rows = 0, rows_checked = 0, v2_pages = 0, v1_pages = 0, mismatches = 0;
    std::string error;
};
struct PageReader {
    int fd;
    std::string path;
    uint64_t data_off, cur = ~uint64_t(0), reads = 0, pad_errors = 0;
    uint8_t page[kPage] = {};
    PageReader(int f, std::string p, uint64_t off) : fd(f), path(std::move(p)), data_off(off) {}
    const uint8_t* row(uint64_t local_row) {
        const uint64_t off = data_off + (local_row / kRowsPerPage) * kPage;
        if (off != cur) {
            read_full(fd, page, kPage, off, path);
            cur = off;
            ++reads;
            if (!all_zero(page + kPayload, kPage - kPayload)) ++pad_errors;
        }
        return page + (local_row % kRowsPerPage) * kRowBytes;
    }
    // Slots past the last row of the final page must be zero.
    bool tail_zero(uint64_t rows) {
        if (rows % kRowsPerPage == 0) return true;
        row(rows - 1);
        return all_zero(page + (rows % kRowsPerPage) * kRowBytes, kPayload - (rows % kRowsPerPage) * kRowBytes);
    }
};

inline PairResult verify_pair(const std::string& v2_path, const std::string& v1_path, const Geo& g, uint32_t v2_rank,
                              uint32_t v1_rank, uint64_t samples) {
    PairResult res;
    try {
        if (v2_rank >= kWorld || v1_rank >= kWorld) fail("ranks must be 0..3");
        Fd f2 = open_ro(v2_path), f1 = open_ro(v1_path);
        const uint64_t s2 = fd_size(f2.fd, v2_path), s1 = fd_size(f1.fd, v1_path);
        uint8_t page0[kPage];
        if (s2 < kPage) fail(v2_path + ": shorter than one page");
        read_full(f2.fd, page0, kPage, 0, v2_path);
        const std::string hw = check_header_strict(page0, g, v2_rank, s2);
        if (!hw.empty()) fail(v2_path + ": " + hw);
        const Hdr h = make_header(g, v2_rank);
        const uint64_t v1s = g.v1_begin(v1_rank), v1e = g.v1_end(v1_rank), v1_rows = v1e - v1s;
        if (s1 < pages_for(v1_rows) * kPage) fail(v1_path + ": smaller than v1 rank " + std::to_string(v1_rank) + " needs");
        uint8_t v1_magic[8] = {};
        read_full(f1.fd, v1_magic, 8, 0, v1_path);
        if (std::memcmp(v1_magic, kMagic, 8) == 0) fail(v1_path + ": is DS41ENG2, not a v1 shard");

        struct Seg { uint32_t head; uint64_t a, b; };
        std::vector<Seg> segs;
        for (uint32_t i = v2_rank; i < kHeads; i += kWorld) {
            const uint64_t a = std::max(g.g0[i], v1s), b = std::min(g.g0[i] + g.n[i], v1e);
            if (a < b) { segs.push_back({i, a, b}); res.inter_rows += b - a; }
        }
        res.segments = segs.size();
        PageReader r2{f2.fd, v2_path, kPage}, r1{f1.fd, v1_path, 0};
        if (!r2.tail_zero(h.local_rows)) fail(v2_path + ": nonzero bytes after the last row");
        if (v1_rows && !r1.tail_zero(v1_rows)) fail(v1_path + ": nonzero bytes after the last row");
        if (segs.empty()) { res.ok = r2.pad_errors == 0 && r1.pad_errors == 0; res.v2_pages = r2.reads; res.v1_pages = r1.reads; return res; }

        std::vector<std::pair<uint64_t, uint32_t>> rows;  // (gid, head)
        for (const Seg& s : segs) {
            const uint64_t len = s.b - s.a;
            for (uint64_t k = 0; k < std::min<uint64_t>(16, len); ++k) { rows.push_back({s.a + k, s.head}); rows.push_back({s.b - 1 - k, s.head}); }
            for (uint64_t k = 0; k < std::min<uint64_t>(3 * kRowsPerPage, len); ++k)
                for (const uint64_t gid : {s.a + k, s.b - 1 - k}) {
                    const uint64_t l2 = h.head_local_start[s.head] + gid - g.g0[s.head], l1 = gid - v1s;
                    const uint64_t m2 = l2 % kRowsPerPage, m1 = l1 % kRowsPerPage;
                    if (m2 == 0 || m2 == kRowsPerPage - 1 || m1 == 0 || m1 == kRowsPerPage - 1) rows.push_back({gid, s.head});
                }
        }
        for (uint64_t i = 0; i < samples; ++i) {
            uint64_t x = splitmix64(0xE16A2ULL * (g.layer + 1) ^ (uint64_t(v2_rank) << 8 | v1_rank) ^ splitmix64(i)) % res.inter_rows;
            for (const Seg& s : segs) {
                if (x < s.b - s.a) { rows.push_back({s.a + x, s.head}); break; }
                x -= s.b - s.a;
            }
        }
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        for (const auto& gr : rows) {
            const uint64_t gid = gr.first;
            const uint32_t hd = gr.second;
            const uint64_t l2 = h.head_local_start[hd] + gid - g.g0[hd], l1 = gid - v1s;
            const uint8_t* a = r2.row(l2);
            const uint8_t* b = r1.row(l1);
            if (std::memcmp(a, b, kRowBytes) != 0) {
                if (res.mismatches++ == 0)
                    res.error = "row mismatch: head " + std::to_string(hd) + " gid " + std::to_string(gid) + " v2_local " +
                                std::to_string(l2) + " v1_local " + std::to_string(l1);
            }
        }
        res.rows_checked = rows.size();
        res.v2_pages = r2.reads;
        res.v1_pages = r1.reads;
        if (r2.pad_errors || r1.pad_errors) {
            if (res.error.empty())
                res.error = "nonzero page padding: v2 pages " + std::to_string(r2.pad_errors) + ", v1 pages " + std::to_string(r1.pad_errors);
        }
        res.ok = res.mismatches == 0 && r2.pad_errors == 0 && r1.pad_errors == 0;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
    }
    return res;
}

inline void print_pair(const Opts& o, uint32_t layer, uint32_t r2, uint32_t r1, const PairResult& p) {
    EV2_LOG(o, "[ev2] verify-v1 L%u v2_rank=%u v1_rank=%u segments=%llu intersect_rows=%llu checked_rows=%llu "
               "pages_v2=%llu pages_v1=%llu mismatches=%llu -> %s%s%s\n",
            layer, r2, r1, (unsigned long long)p.segments, (unsigned long long)p.inter_rows, (unsigned long long)p.rows_checked,
            (unsigned long long)p.v2_pages, (unsigned long long)p.v1_pages, (unsigned long long)p.mismatches,
            p.ok ? "PASS" : "FAIL", p.error.empty() ? "" : ": ", p.error.c_str());
}

inline bool run_verify_all_v1(const Opts& o, const Geo& g) {
    bool ok = true;
    int pairs = 0;
    for (uint32_t r2 = 0; r2 < kWorld; ++r2) {
        const std::string p2 = o.v2_dir + "/" + shard_name(g.layer, r2);
        if (!fs::exists(p2)) continue;
        uint64_t covered = 0;
        int v1_present = 0;
        for (uint32_t r1 = 0; r1 < kWorld; ++r1) {
            const std::string p1 = o.v1_dir + "/" + shard_name(g.layer, r1);
            if (!fs::exists(p1)) continue;
            ++v1_present;
            ++pairs;
            const PairResult p = verify_pair(p2, p1, g, r2, r1, o.samples);
            print_pair(o, g.layer, r2, r1, p);
            ok = ok && p.ok;
            covered += p.inter_rows;
        }
        const uint64_t local = make_header(g, r2).local_rows;
        if (v1_present == int(kWorld)) {
            const bool full = covered == local;
            ok = ok && full;
            EV2_LOG(o, "[ev2] verify-all-v1 L%u v2_rank=%u coverage %llu/%llu rows -> %s\n", g.layer, r2,
                    (unsigned long long)covered, (unsigned long long)local, full ? "FULL" : "GAP");
        }
    }
    if (pairs == 0) { EV2_LOG(o, "[ev2] verify-all-v1: no (v2, v1) file pairs found\n"); return false; }
    return ok;
}

// ---- Self-test ----------------------------------------------------------------------------------------------
inline void truth_row(uint32_t layer, uint64_t gid, uint8_t out[kRowBytes]) {
    uint64_t x = splitmix64(uint64_t(layer) << 48 ^ gid);
    for (size_t i = 0; i < kRowBytes / 8; ++i) { x = splitmix64(x); std::memcpy(out + 8 * i, &x, 8); }
}
inline std::vector<uint8_t> build_meta_bytes(const uint32_t primes[2][kHeads]) {
    std::vector<uint8_t> d(kMetaBytes, 0);
    std::memcpy(d.data(), "DS41EGH1", 8);
    put32(&d[8], 1); put32(&d[12], kMetaVocab); put32(&d[16], 99092); put32(&d[20], 0); put32(&d[24], 1); put32(&d[28], 14);
    for (int k = 0; k < 8; ++k) put64(&d[kMetaTablesOff + 8 * k], splitmix64(k) | 1);
    for (int li = 0; li < 2; ++li) {
        uint32_t acc = 0;
        for (uint32_t h = 0; h < kHeads; ++h) {
            put32(&d[kMetaPrimesOff + 4 * (li * kHeads + h)], primes[li][h]);
            put32(&d[kMetaOffsetsOff + 4 * (li * kHeads + h)], acc);
            acc += primes[li][h];
        }
    }
    Sha256 s;
    s.update(d.data(), kMetaShaOff);
    const auto f = s.final();
    std::memcpy(&d[kMetaShaOff], f.data(), 32);
    return d;
}
inline void write_bytes(const std::string& p, const std::vector<uint8_t>& d) {
    Fd f(::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
    if (f.fd < 0) fail_errno("open " + p);
    if (!d.empty()) write_full(f.fd, d.data(), d.size(), 0, p);
}
inline void write_fixture_safetensors(const std::string& path, uint32_t layer, uint64_t total) {
    const std::string L = std::to_string(layer), base = "layers." + L + ".engram.embed.";
    const uint64_t w0 = 7, w1 = w0 + total * kW, s1 = w1 + total * kS;
    std::string j = "{\"__metadata__\": {\"format\": \"pt\", \"note\": \"esc \\\" \\\\ \\/ \\u00e9 \\ud83d\\ude00 [ { ,\"},\n"
                    "  \"" + base + "decoy\": {\"dtype\": \"U8\", \"shape\": [7], \"data_offsets\": [0, 7]},\n"
                    "  \"" + base + "weight\": {\"dtype\": \"F8_E4M3\", \"shape\": [" + std::to_string(total) +
                    ", 256], \"data_offsets\": [" + std::to_string(w0) + ", " + std::to_string(w1) + "]},\n"
                    "  \"" + base + "scale\" : { \"data_offsets\" : [ " + std::to_string(w1) + " , " + std::to_string(s1) +
                    " ] , \"shape\" : [ " + std::to_string(total) + " , 8 ] , \"dtype\" : \"F8_E8M0\" , \"extra\": [true, false, null, -1.5e3] }\n}";
    while ((j.size() + 8) % 8) j += ' ';
    std::vector<uint8_t> d(8 + j.size() + s1, 0);
    put64(d.data(), j.size());
    std::memcpy(&d[8], j.data(), j.size());
    uint8_t* data = &d[8 + j.size()];
    std::memset(data, 0xAB, w0);
    uint8_t row[kRowBytes];
    for (uint64_t g = 0; g < total; ++g) {
        truth_row(layer, g, row);
        std::memcpy(data + w0 + g * kW, row, kW);
        std::memcpy(data + w1 + g * kS, row + kW, kS);
    }
    write_bytes(path, d);
}
inline void write_fixture_v1(const std::string& path, const Geo& g, uint32_t rank) {
    const uint64_t a = g.v1_begin(rank), b = g.v1_end(rank);
    std::vector<uint8_t> d(pages_for(b - a) * kPage, 0);
    uint8_t row[kRowBytes];
    for (uint64_t gid = a; gid < b; ++gid) {
        const uint64_t l = gid - a;
        truth_row(g.layer, gid, row);
        std::memcpy(&d[l / 15 * 4096 + l % 15 * 264], row, kRowBytes);  // independent spelling of the v1 layout
    }
    write_bytes(path, d);
}
// Builds a fixture tree under dir: model/, engram_hash_meta_1214.bin (non-1214 tables), v1/, out -> v2/.
inline Opts make_fixture(const std::string& dir) {
    uint32_t primes[2][kHeads];
    for (int li = 0; li < 2; ++li) {
        uint32_t c = li == 0 ? 13 : 211;
        for (uint32_t h = 0; h < kHeads; ++h, ++c) {
            for (;; ++c) { bool p = c > 1; for (uint32_t q = 2; q * q <= c; ++q) if (c % q == 0) { p = false; break; } if (p) break; }
            primes[li][h] = c;
        }
    }
    Opts o;
    o.model_dir = dir + "/model";
    o.hash_meta = dir + "/engram_hash_meta_1214.bin";
    o.v1_dir = dir + "/v1";
    o.out_dir = o.v2_dir = dir + "/v2";
    o.strict_meta = false;
    o.chunk_pages = 3;  // 45-row chunks: exercises chunk/head/page straddles
    o.threads = 3;
    o.quiet = true;
    fs::create_directories(o.model_dir);
    fs::create_directories(o.v1_dir);
    write_bytes(o.hash_meta, build_meta_bytes(primes));
    const Meta m = load_meta(o.hash_meta, false);
    for (uint32_t L : {1u, 14u}) {
        const Geo g = geo_of(m, L);
        write_fixture_safetensors(o.model_dir + "/" + src_file_for(L), L, g.total);
        for (uint32_t r = 0; r < kWorld; ++r) write_fixture_v1(o.v1_dir + "/" + shard_name(L, r), g, r);
    }
    return o;
}

inline int self_test() {
    std::string dir = (fs::temp_directory_path() / "ev2_selftest_XXXXXX").string();
    if (!::mkdtemp(dir.data())) fail_errno("mkdtemp");
    int checks = 0;
    auto CHECK = [&](bool c, const std::string& what) { ++checks; if (!c) fail("self-test FAILED: " + what); };
    auto THROWS = [&](auto&& fn, const std::string& what) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        CHECK(threw, what);
    };
    // SHA-256 known answers (FIPS 180-2 B.1/B.2 + empty).
    CHECK(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    CHECK(sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    const char* m448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(sha256_hex(m448, std::strlen(m448)) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 448-bit");

    const Opts o = make_fixture(dir);
    const Meta m = load_meta(o.hash_meta, false);
    THROWS([&] { load_meta(o.hash_meta, true); }, "strict meta rejects non-1214 tables");

    // 1. Repack, then the manifest SHA-256 must match the bytes on disk.
    const auto rs = run_repack(o);
    CHECK(rs.size() == 8, "8 shards written");
    const auto man = manifest_shas(o.out_dir);
    CHECK(man.size() == 8, "manifest lists 8 files");
    for (const auto& r : rs) {
        const auto d = read_file(o.out_dir + "/" + r.name);
        CHECK(sha256_hex(d.data(), d.size()) == r.sha && man.at(r.name) == r.sha, "manifest sha256 == on-disk sha256 " + r.name);
    }
    CHECK(!fs::exists(o.out_dir + "/" + shard_name(1, 0) + ".partial"), "no .partial left behind");

    // 2. Row-by-row equality with the synthetic ground truth + zero pad/tail + exact size + canonical header.
    uint64_t rows_seen[2] = {0, 0};
    for (uint32_t L : {1u, 14u}) {
        const Geo g = geo_of(m, L);
        for (uint32_t r = 0; r < kWorld; ++r) {
            const auto d = read_file(o.out_dir + "/" + shard_name(L, r));
            CHECK(check_header_strict(d.data(), g, r, d.size()).empty(), "strict header " + shard_name(L, r));
            const Hdr h = make_header(g, r);
            std::vector<uint8_t> want(d.size(), 0);
            encode_header(h, want.data());
            uint8_t row[kRowBytes];
            for (uint32_t i = r; i < kHeads; i += kWorld)
                for (uint64_t gid = g.g0[i]; gid < g.g0[i] + g.n[i]; ++gid) {
                    const uint64_t l = h.head_local_start[i] + gid - g.g0[i];
                    truth_row(L, gid, row);
                    std::memcpy(&want[kPage + l / kRowsPerPage * kPage + l % kRowsPerPage * kRowBytes], row, kRowBytes);
                    ++rows_seen[L == 1 ? 0 : 1];
                }
            CHECK(want == d, "byte-exact file vs ground truth " + shard_name(L, r));
        }
        CHECK(rows_seen[L == 1 ? 0 : 1] == g.total, "every global row owned exactly once L" + std::to_string(L));
    }

    // 3. Full verify against the source, then every 4x4 (v2 rank, v1 rank) pair per layer.
    CHECK(run_verify_src(o), "verify-src passes");
    for (uint32_t L : {1u, 14u}) {
        const Geo g = geo_of(m, L);
        uint64_t nonempty = 0;
        for (uint32_t r2 = 0; r2 < kWorld; ++r2) {
            uint64_t covered = 0;
            for (uint32_t r1 = 0; r1 < kWorld; ++r1) {
                const PairResult p = verify_pair(o.v2_dir + "/" + shard_name(L, r2), o.v1_dir + "/" + shard_name(L, r1), g, r2, r1, 300);
                CHECK(p.ok, "verify-v1 pair L" + std::to_string(L) + " " + std::to_string(r2) + "/" + std::to_string(r1) + ": " + p.error);
                covered += p.inter_rows;
                nonempty += p.inter_rows > 0;
            }
            CHECK(covered == make_header(g, r2).local_rows, "v1 shards cover every v2 row");
        }
        CHECK(nonempty >= 8, "fixture exercises many non-empty intersections");
        Opts q = o;
        CHECK(run_verify_all_v1(q, g), "verify-all-v1 passes");
    }

    // 4. Negative cases: each corruption must be detected.
    const Geo g1 = geo_of(m, 1);
    const std::string bad = dir + "/bad";
    fs::create_directories(bad);
    {
        auto d = read_file(o.hash_meta);
        d[kMetaShaOff + 3] ^= 1;
        write_bytes(bad + "/meta", d);
        THROWS([&] { load_meta(bad + "/meta", false); }, "meta SHA-256 footer corruption detected");
    }
    const std::string v2r1 = o.v2_dir + "/" + shard_name(1, 1);
    const auto good = read_file(v2r1);
    auto pair_vs_owner = [&](const std::string& f2, uint32_t gid) {
        return verify_pair(f2, o.v1_dir + "/" + shard_name(1, gid / ((g1.total + 3) / 4)), g1, 1, gid / ((g1.total + 3) / 4), 0);
    };
    {
        auto d = good;
        d[300] ^= 0x40;  // inside head_num_rows, digest now stale
        write_bytes(bad + "/hdr.bin", d);
        Hdr h;
        CHECK(!decode_header(d.data(), h), "header digest corruption rejected by decode");
        CHECK(!pair_vs_owner(bad + "/hdr.bin", uint32_t(g1.g0[5])).ok, "verify-v1 rejects corrupt header");
    }
    {
        Hdr h = make_header(g1, 1);  // shift the head 0 | head 1 boundary by one row, re-sign the digest
        h.head_num_rows[0] += 1; h.head_num_rows[1] -= 1; h.head_global_start[1] += 1;
        h.local_rows -= 1;  // rank 1 owns head 1 first (local start 0); its later heads move down one row
        for (uint32_t i = 5; i < kHeads; i += kWorld) h.head_local_start[i] -= 1;
        auto d = good;
        encode_header(h, d.data());
        Hdr dec;
        CHECK(decode_header(d.data(), dec) && validate_struct(dec, 1, 1, kWorld, d.size()),
              "shifted-boundary header passes the engine's structural validate");
        CHECK(!check_header_strict(d.data(), g1, 1, d.size()).empty(), "shifted-boundary header rejected by strict check");
    }
    CHECK(!check_header_strict(good.data(), g1, 2, good.size()).empty(), "wrong rank rejected");
    CHECK(!check_header_strict(good.data(), geo_of(m, 14), 1, good.size()).empty(), "wrong layer rejected");
    CHECK(!check_header_strict(good.data(), g1, 1, good.size() - kPage).empty(), "truncated file rejected");
    {
        auto d = good;
        const uint64_t l = make_header(g1, 1).head_local_start[5];  // first row of head 5 (a boundary row)
        d[kPage + l / kRowsPerPage * kPage + l % kRowsPerPage * kRowBytes + 17] ^= 1;
        write_bytes(bad + "/row.bin", d);
        const PairResult p = pair_vs_owner(bad + "/row.bin", uint32_t(g1.g0[5]));
        CHECK(!p.ok && p.mismatches == 1, "verify-v1 catches a flipped byte in a head boundary row");
        Opts q = o;
        q.v2_dir = bad;
        fs::copy_file(bad + "/row.bin", bad + "/" + shard_name(1, 1), fs::copy_options::overwrite_existing);
        Src s = open_src(o.model_dir, g1);
        std::string sha;
        CHECK(!verify_src_file(q, g1, 1, s, sha).empty(), "verify-src catches a flipped data byte");
        d = good;
        d[kPage + 4000] = 1;  // pad byte of data page 0
        write_bytes(bad + "/" + shard_name(1, 1), d);
        CHECK(!verify_src_file(q, g1, 1, s, sha).empty(), "verify-src catches nonzero pad");
        CHECK(!pair_vs_owner(bad + "/" + shard_name(1, 1), uint32_t(g1.g0[1])).ok, "verify-v1 catches nonzero pad");
    }
    {
        Opts q = o;  // refuse to overwrite: v1 file in out dir, and existing v2 file without --force
        q.out_dir = o.v1_dir;
        q.layers = {1};
        q.ranks = {0};
        THROWS([&] { run_repack(q); }, "refuses to overwrite a v1 shard");
        q.out_dir = o.out_dir;
        THROWS([&] { run_repack(q); }, "refuses to overwrite DS41ENG2 without --force");
        q.force = true;
        const auto again = run_repack(q);
        CHECK(again.size() == 1 && again[0].sha == man.at(shard_name(1, 0)), "--force rewrite is byte-identical");
    }
    fs::remove_all(dir);
    std::printf("[ev2] SELF-TEST PASS: %d checks (fixture L1 rows=%llu, L14 rows=%llu, chunk=3 pages)\n", checks,
                (unsigned long long)geo_of(m, 1).total, (unsigned long long)geo_of(m, 14).total);
    return 0;
}

// ---- CLI ----------------------------------------------------------------------------------------------------
inline std::vector<uint32_t> parse_list(const std::string& s, uint32_t lo, uint32_t hi, const char* what) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(tok.c_str(), &end, 10);
        if (tok.empty() || *end || v < lo || v > hi) fail(std::string("bad ") + what + " value '" + tok + "'");
        if (std::find(out.begin(), out.end(), uint32_t(v)) == out.end()) out.push_back(uint32_t(v));
    }
    if (out.empty()) fail(std::string("empty ") + what);
    return out;
}

inline int cli(int argc, char** argv) {
    Opts o;
    std::string mode;
    std::map<std::string, std::string> kv;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repack" || a == "--verify-v1" || a == "--verify-all-v1" || a == "--verify-src" || a == "--self-test") {
            if (!mode.empty()) fail("give exactly one mode");
            mode = a;
        } else if (a == "--force") {
            o.force = true;
        } else if (a == "--test-meta") {  // synthetic fixtures only: skip the 1214 CONSTANTS_SHA pin
            o.strict_meta = false;
            std::fprintf(stderr, "[ev2] WARNING: --test-meta skips the 1214 tables SHA-256 pin (fixtures only)\n");
        } else if (a.rfind("--", 0) == 0 && i + 1 < argc) {
            kv[a] = argv[++i];
        } else {
            fail("unknown or incomplete argument: " + a);
        }
    }
    auto take = [&](const char* k, std::string& dst) { auto it = kv.find(k); if (it != kv.end()) { dst = it->second; kv.erase(it); } };
    auto take_u = [&](const char* k, auto& dst, uint64_t lo, uint64_t hi) {
        auto it = kv.find(k);
        if (it == kv.end()) return;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(it->second.c_str(), &end, 10);
        if (it->second.empty() || *end || v < lo || v > hi) fail(std::string("bad value for ") + k);
        dst = static_cast<std::remove_reference_t<decltype(dst)>>(v);
        kv.erase(it);
    };
    std::string s;
    take("--model-dir", o.model_dir); take("--hash-meta", o.hash_meta); take("--out-dir", o.out_dir);
    take("--v2-dir", o.v2_dir); take("--v1-dir", o.v1_dir); take("--v2-file", o.v2_file); take("--v1-file", o.v1_file);
    s.clear(); take("--layers", s); if (!s.empty()) o.layers = parse_list(s, 1, 14, "--layers");
    for (uint32_t L : o.layers) if (L != 1 && L != 14) fail("--layers takes 1 and/or 14");
    s.clear(); take("--ranks", s); if (!s.empty()) o.ranks = parse_list(s, 0, 3, "--ranks");
    take_u("--threads", o.threads, 1, 64);
    take_u("--samples", o.samples, 0, 100000000);
    take_u("--layer", o.layer, 1, 14);
    take_u("--v2-rank", o.v2_rank, 0, 3);
    take_u("--v1-rank", o.v1_rank, 0, 3);
    if (!kv.empty()) fail("unknown option " + kv.begin()->first);

    if (mode == "--self-test") return self_test();
    if (mode == "--repack") { run_repack(o); return 0; }
    if (mode == "--verify-src") return run_verify_src(o) ? 0 : 2;
    if (mode == "--verify-v1" || mode == "--verify-all-v1") {
        if (o.hash_meta.empty() || (o.layer != 1 && o.layer != 14)) fail(mode + " needs --hash-meta and --layer 1|14");
        const Geo g = geo_of(load_meta(o.hash_meta, o.strict_meta), o.layer);
        if (mode == "--verify-all-v1") {
            if (o.v2_dir.empty() || o.v1_dir.empty()) fail("--verify-all-v1 needs --v2-dir and --v1-dir");
            return run_verify_all_v1(o, g) ? 0 : 2;
        }
        if (o.v2_file.empty() || o.v1_file.empty()) fail("--verify-v1 needs --v2-file and --v1-file");
        const PairResult p = verify_pair(o.v2_file, o.v1_file, g, o.v2_rank, o.v1_rank, o.samples);
        print_pair(o, o.layer, o.v2_rank, o.v1_rank, p);
        return p.ok ? 0 : 2;
    }
    std::fprintf(stderr,
                 "usage: engram_v2_repack --self-test\n"
                 "       engram_v2_repack --repack --model-dir D --hash-meta F --out-dir O [--layers 1,14] [--ranks 0,1,2,3] [--threads 4] [--force]\n"
                 "       engram_v2_repack --verify-src --model-dir D --hash-meta F --v2-dir O [--layers ..] [--ranks ..] [--threads 4]\n"
                 "       engram_v2_repack --verify-v1 --v2-file F2 --v1-file F1 --layer L --v2-rank R2 --v1-rank R1 --hash-meta F [--samples 10000]\n"
                 "       engram_v2_repack --verify-all-v1 --v2-dir O --v1-dir V --layer L --hash-meta F [--samples 10000]\n");
    return 1;
}

}  // namespace ev2

#ifndef ENGRAM_V2_REPACK_NO_MAIN
int main(int argc, char** argv) {
    try {
        return ev2::cli(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ev2] ERROR: %s\n", e.what());
        return 1;
    }
}
#endif
