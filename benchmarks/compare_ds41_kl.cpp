// Full 129,280-vocab float64 KL verifier for ds41-fast 4-rank TP4 logit shards.
// Usage: compare_ds41_kl <ref_prefix> <cand_prefix> [label]
// Expects <prefix>_r{0,1,2,3}.f32 with header int32[4] = {S, G, steps, V_local}.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

struct ShardSet {
    int32_t S = 0, G = 0, steps = 0, V_local = 0;
    size_t n_rows = 0;
    std::vector<float> logits[4];
};

static ShardSet load_shards(const std::string& prefix) {
    ShardSet ss{};
    for (int r = 0; r < 4; ++r) {
        std::string p = prefix + "_r" + std::to_string(r) + ".f32";
        std::ifstream f(p, std::ios::binary);
        if (!f.is_open()) {
            std::fprintf(stderr, "FATAL: cannot open %s\n", p.c_str());
            std::exit(2);
        }
        int32_t hdr[4]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] <= 0 || hdr[1] <= 0 || hdr[2] <= 0 || hdr[3] != 129280 / 4) {
            std::fprintf(stderr, "FATAL: invalid shard header on %s\n", p.c_str());
            std::exit(3);
        }
        // Check the exact file length without overflowing a product of untrusted dimensions.
        f.seekg(0, std::ios::end);
        std::streamoff bytes = f.tellg();
        if (bytes < 16) std::exit(3);
        bytes -= 16;
        for (auto dim : hdr) {
            if (bytes % dim) {
                std::fprintf(stderr, "FATAL: wrong shard length on %s\n", p.c_str());
                std::exit(3);
            }
            bytes /= dim;
        }
        if (bytes != sizeof(float)) {
            std::fprintf(stderr, "FATAL: wrong shard length on %s\n", p.c_str());
            std::exit(3);
        }
        f.seekg(16);
        if (r == 0) {
            ss.S = hdr[0]; ss.G = hdr[1]; ss.steps = hdr[2]; ss.V_local = hdr[3];
            ss.n_rows = static_cast<size_t>(ss.S) * ss.G * ss.steps;
        } else if (hdr[0] != ss.S || hdr[1] != ss.G || hdr[2] != ss.steps || hdr[3] != ss.V_local) {
            std::fprintf(stderr, "FATAL: header mismatch on %s\n", p.c_str());
            std::exit(3);
        }
        ss.logits[r].resize(ss.n_rows * static_cast<size_t>(ss.V_local));
        f.read(reinterpret_cast<char*>(ss.logits[r].data()),
               static_cast<std::streamsize>(ss.logits[r].size() * sizeof(float)));
        if (!f) {
            std::fprintf(stderr, "FATAL: short read on %s\n", p.c_str());
            std::exit(4);
        }
    }
    return ss;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <ref_prefix> <cand_prefix> [label]\n", argv[0]);
        return 2;
    }
    const std::string ref_p  = argv[1];
    const std::string cand_p = argv[2];
    const std::string label  = (argc >= 4) ? argv[3] : cand_p;

    ShardSet ref = load_shards(ref_p);
    ShardSet cnd = load_shards(cand_p);
    if (ref.S != cnd.S || ref.G != cnd.G || ref.steps != cnd.steps || ref.V_local != cnd.V_local) {
        std::fprintf(stderr, "FATAL: shape mismatch ref=(%zu,%d) cand=(%zu,%d)\n",
                     ref.n_rows, ref.V_local, cnd.n_rows, cnd.V_local);
        return 3;
    }

    const size_t N = ref.n_rows;
    const int Vl = ref.V_local;
    const int V  = Vl * 4;

    std::vector<double> kls(N, 0.0);
    std::vector<double> r_row(static_cast<size_t>(V));
    std::vector<double> c_row(static_cast<size_t>(V));
    size_t top1_ok = 0;
    double max_abs_diff = 0.0;

    for (size_t i = 0; i < N; ++i) {
        const size_t off = i * static_cast<size_t>(Vl);
        double r_max = -1e300, c_max = -1e300;
        int r_arg = 0, c_arg = 0;
        for (int r = 0; r < 4; ++r) {
            const float* rp = ref.logits[r].data() + off;
            const float* cp = cnd.logits[r].data() + off;
            const int base = r * Vl;
            for (int v = 0; v < Vl; ++v) {
                const double rv = static_cast<double>(rp[v]);
                const double cv = static_cast<double>(cp[v]);
                if (!std::isfinite(rv) || !std::isfinite(cv)) {
                    std::fprintf(stderr, "FATAL: non-finite logit at row %zu\n", i);
                    return 4;
                }
                r_row[static_cast<size_t>(base + v)] = rv;
                c_row[static_cast<size_t>(base + v)] = cv;
                const double ad = std::fabs(rv - cv);
                if (ad > max_abs_diff) max_abs_diff = ad;
                if (rv > r_max) { r_max = rv; r_arg = base + v; }
                if (cv > c_max) { c_max = cv; c_arg = base + v; }
            }
        }
        if (r_arg == c_arg) ++top1_ok;

        double r_sum = 0.0, c_sum = 0.0;
        for (int v = 0; v < V; ++v) {
            r_sum += std::exp(r_row[static_cast<size_t>(v)] - r_max);
            c_sum += std::exp(c_row[static_cast<size_t>(v)] - c_max);
        }
        const double r_lse = r_max + std::log(r_sum);
        const double c_lse = c_max + std::log(c_sum);
        double kl = 0.0;
        for (int v = 0; v < V; ++v) {
            const double log_p = r_row[static_cast<size_t>(v)] - r_lse;
            const double log_q = c_row[static_cast<size_t>(v)] - c_lse;
            const double p = std::exp(log_p);
            kl += p * (log_p - log_q);
        }
        kls[i] = std::max(0.0, kl);
    }

    double sum = 0.0;
    for (double x : kls) sum += x;
    const double mean = sum / static_cast<double>(N);
    double var = 0.0;
    for (double x : kls) { const double d = x - mean; var += d * d; }
    const double sd = std::sqrt(var / static_cast<double>(N > 1 ? N - 1 : 1));
    const double ci95 = 1.96 * sd / std::sqrt(static_cast<double>(N));

    std::vector<double> sorted = kls;
    std::sort(sorted.begin(), sorted.end());
    auto pct = [&](double q) {
        size_t idx = static_cast<size_t>(std::floor(q * static_cast<double>(N - 1)));
        return sorted[std::min(idx, N - 1)];
    };

    std::printf("%-36s rows=%zu V=%d | mean=%.6f (+/-%.6f) med=%.6f p95=%.6f p99=%.6f max=%.6f | top1=%.2f%% max_d=%.5f | %s\n",
        label.c_str(), N, V,
        mean, ci95, pct(0.50), pct(0.95), pct(0.99), sorted.back(),
        100.0 * static_cast<double>(top1_ok) / static_cast<double>(N),
        max_abs_diff,
        (mean <= 0.10 ? "PASS" : "FAIL"));
    return mean <= 0.10 ? 0 : 1;
}
