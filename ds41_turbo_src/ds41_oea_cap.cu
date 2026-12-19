// src/ds41_oea_cap.cu — High-Speed 48-SM Clean-Room OEA_CAP v2 (KL-proxy voting +
// half-shrinkage + deterministic depth weighting), DSpark OEA_CAP, & Concave Dinkelbach.
// Isolated 3s-compile TU; uses static self-resetting L2-resident scratch (100% CUDA Graph safe).

#include "ds41_oea_cap.h"
#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace ds41::oea_cap {

namespace {

constexpr int   kTargetE    = ds41::kNumRoutedExperts;    // 384
constexpr int   kTargetTopK = ds41::kTopK;                // 6
constexpr float kScale      = ds41::kRoutedScalingFactor; // 1.5f
constexpr int   kDraftMaxE  = 128;
constexpr int   kDraftTopK  = 3;

// Zero-initialized static device scratch (~15 KB, stays L2-resident across all 40 layers).
// Every field is either overwritten unconditionally or self-reset to 0 before the next layer!
struct OeaDeviceScratch {
    uint32_t votes[kTargetE];
    uint32_t hot_mask[12];
    float    s6_orig[kMaxTurboRows];
    uint32_t members[8][kTargetE]; // 8 * 32 = 256 rows bitmask
};
__device__ OeaDeviceScratch g_oea_scratch;

// v7 C3 calibration stats (DS41_OEA_ADAPT_STATS > 0 only). Cumulative per layer, never reset.
constexpr int kTauGrid = 14; // tau = 0.30, 0.35, ..., 0.95
struct OeaAdaptStats {
    unsigned long long steps[kNumLayers];
    unsigned long long ueff_sum[kNumLayers];
    unsigned long long cov_q16_sum[kNumLayers];        // vote-mass coverage of the chosen hot set
    unsigned long long ucov_sum[kNumLayers][kTauGrid]; // U_cov(tau_g) before clamping
};
__device__ OeaAdaptStats g_oea_adapt_stats;

inline uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline int parse_env_int(const char* name, int def_val, int lo, int hi) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    int x = std::atoi(v);
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

inline float parse_env_float(const char* name, float def_val, float lo, float hi) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    float x = std::strtof(v, nullptr);
    if (!std::isfinite(x)) return def_val;
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

struct ConcaveCurve {
    float base_ms = 42.0f;
    int   n_seg   = 3;
    int   knots[8]  = {64, 128, 256, 256, 256, 256, 256, 256};
    float slopes[8] = {0.42f, 0.24f, 0.14f, 0.14f, 0.14f, 0.14f, 0.14f, 0.14f};

    float eval(int M) const noexcept {
        if (M <= 0) return base_ms;
        float cost = base_ms;
        int prev = 0;
        for (int i = 0; i < n_seg; ++i) {
            const int hi = knots[i];
            if (M <= prev) break;
            const int span = std::min(M, hi) - prev;
            if (span > 0) cost += slopes[i] * static_cast<float>(span);
            prev = hi;
        }
        if (M > prev && n_seg > 0) {
            cost += slopes[n_seg - 1] * static_cast<float>(M - prev);
        }
        return cost;
    }
};

ConcaveCurve parse_concave_curve() noexcept {
    ConcaveCurve cc{};
    const char* env = std::getenv("DS41_TURBO_CONCAVE");
    if (!env || !*env) return cc;
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0) return cc;
    std::vector<float> vals;
    const char* p = env;
    while (*p) {
        char* end = nullptr;
        float f = std::strtof(p, &end);
        if (end == p) break;
        vals.push_back(f);
        p = end;
        if (*p == ',' || *p == ';' || *p == ' ') ++p;
    }
    if (vals.size() >= 2u) {
        cc.base_ms = std::max(1.0f, vals[0]);
        cc.n_seg = 0;
        size_t idx = 1u;
        while (idx < vals.size() && cc.n_seg < 7) {
            const float sl = std::max(0.01f, vals[idx++]);
            int kn = 256;
            if (idx < vals.size()) {
                kn = std::max(1, std::min(512, static_cast<int>(std::lround(vals[idx++]))));
            }
            cc.slopes[cc.n_seg] = sl;
            cc.knots[cc.n_seg]  = kn;
            ++cc.n_seg;
        }
    }
    return cc;
}

const ConcaveCurve& concave_curve() noexcept {
    static const ConcaveCurve kCurve = parse_concave_curve();
    return kCurve;
}

OeaCapConfig parse_config_once() noexcept {
    OeaCapConfig c{};

    if (const char* env = std::getenv("DS41_OEA_CAP"); env && *env) {
        int u = 0, k0 = c.k0, kp = c.kp;
        int n = std::sscanf(env, "%d,%d,%d", &u, &k0, &kp);
        if (n >= 1 && u >= 6 && u < kTargetE) {
            for (int l = 0; l < kNumLayers; ++l) c.layer_cap[l] = u;
            c.enabled = true;
        }
        if (n >= 2 && k0 >= 1 && k0 <= 6) c.k0 = k0;
        if (n >= 3 && kp >= 6 && kp <= 32) c.kp = kp;
    }

    if (const char* penv = std::getenv("DS41_OEA_CAP_PROFILE"); penv && *penv) {
        static constexpr int kPresetRegU44[40] = {
            48,26,26,35,41,35,36,35,39,51,39,46,43,42,26,37,28,26,34,57,
            38,36,34,47,48,53,48,47,38,35,50,62,53,37,39,42,60,74,86,83
        };
        static constexpr int kPresetRegU48[40] = {
            52,26,26,38,45,38,39,39,43,55,43,50,47,46,27,40,30,26,37,63,
            42,40,37,51,53,59,53,52,42,38,55,68,58,41,42,46,66,82,94,91
        };
        static constexpr int kPresetRegU52[40] = {
            57,28,28,41,49,41,42,42,47,60,47,55,51,50,29,44,33,28,41,68,
            46,43,40,55,57,63,58,56,45,42,59,73,63,44,46,49,71,88,102,99
        };
        static constexpr int kPresetE22[40] = {
            72,72,56,56,56,56,53,53,53,53,53,56,56,56,56,56,61,61,61,61,
            61,61,61,61,61,57,57,57,57,57,60,60,60,60,60,73,73,73,85,85
        };
        const int* preset = nullptr;
        if (std::strcmp(penv, "reg_u44") == 0) preset = kPresetRegU44;
        else if (std::strcmp(penv, "reg_u48") == 0) preset = kPresetRegU48;
        else if (std::strcmp(penv, "reg_u52") == 0) preset = kPresetRegU52;
        else if (std::strcmp(penv, "e22") == 0) preset = kPresetE22;

        if (preset) {
            for (int l = 0; l < kNumLayers; ++l) c.layer_cap[l] = preset[l];
            c.enabled = true;
        } else {
            int vals[kNumLayers]{};
            int cnt = 0;
            const char* p = penv;
            while (*p && cnt < kNumLayers) {
                char* end = nullptr;
                long v = std::strtol(p, &end, 10);
                if (end == p) break;
                vals[cnt++] = static_cast<int>(v);
                p = end;
                if (*p == ',' || *p == ';' || *p == ' ') ++p;
            }
            if (cnt == kNumLayers) {
                c.enabled = false;
                for (int l = 0; l < kNumLayers; ++l) {
                    int u = vals[l];
                    if (u >= 6 && u < kTargetE) {
                        c.layer_cap[l] = u;
                        c.enabled = true;
                    } else {
                        c.layer_cap[l] = 0;
                    }
                }
            } else if (cnt == 1 && vals[0] >= 6 && vals[0] < kTargetE) {
                for (int l = 0; l < kNumLayers; ++l) c.layer_cap[l] = vals[0];
                c.enabled = true;
            }
        }
    }

    c.k0        = parse_env_int("DS41_OEA_K0", c.k0, 1, 6);
    c.vmode     = parse_env_int("DS41_OEA_VMODE", c.vmode, 0, 3);
    c.gamma     = parse_env_float("DS41_OEA_GAMMA", c.gamma, 0.25f, 4.0f);
    c.alpha     = parse_env_float("DS41_OEA_ALPHA", c.alpha, 0.0f, 1.0f);
    c.surv_beta = parse_env_float("DS41_OEA_SURV_BETA", c.surv_beta, 0.0f, 3.0f);
    c.min_m     = parse_env_int("DS41_OEA_MIN_M", c.min_m, 2, 256);

    c.draft_cap   = parse_env_int("DS41_DRAFT_OEA_CAP", 0, 0, kDraftMaxE - 1);
    if (c.draft_cap > 0 && c.draft_cap < kDraftTopK) c.draft_cap = kDraftTopK;
    c.draft_min_m = parse_env_int("DS41_DRAFT_OEA_MIN_M", 32, 4, 256);
    c.draft_hard  = parse_env_int("DS41_DRAFT_OEA_HARD", 1, 0, 1) != 0;

    c.bf16_rs = parse_env_int("DS41_TURBO_BF16_RS", 0, 0, 1) != 0;

    const char* cenv = std::getenv("DS41_TURBO_CONCAVE");
    if (cenv && *cenv && std::strcmp(cenv, "0") != 0 && std::strcmp(cenv, "off") != 0) {
        c.concave_enabled = true;
    } else if (c.enabled && (!cenv || !*cenv)) {
        c.concave_enabled = true;
    }

    c.max_verify_rows = parse_env_int("DS41_TURBO_MAX_ROWS",
        c.enabled ? kMaxTurboRows : 96, 16, kMaxTurboRows);
    c.max_draft_k = parse_env_int("DS41_TURBO_MAX_DRAFT_K", 5, 1, 8);

    // v7 C3: adaptive hot set on top of an active static profile (its caps are the "xF" reference).
    c.adapt_stats_every = parse_env_int("DS41_OEA_ADAPT_STATS", 0, 0, 1 << 20);
    for (int l = 0; l < kNumLayers; ++l) c.ref_cap[l] = c.layer_cap[l];
    if (const char* tenv = std::getenv("DS41_OEA_TAU_MASS");
        c.enabled && tenv && *tenv && std::strcmp(tenv, "0") != 0 && std::strcmp(tenv, "off") != 0) {
        const char* lo_env = std::getenv("DS41_OEA_U_MIN");
        const char* hi_env = std::getenv("DS41_OEA_U_MAX");
        float tau[kNumLayers], lo[kNumLayers], hi[kNumLayers];
        if (parse_layer_values(tenv, c.ref_cap, tau) &&
            parse_layer_values((lo_env && *lo_env) ? lo_env : "x0.80", c.ref_cap, lo) &&
            parse_layer_values((hi_env && *hi_env) ? hi_env : "x1.35", c.ref_cap, hi)) {
            auto to_u = [](float v) { return static_cast<int>(std::max(0.0f, std::min(v, 384.0f)) + 0.5f); };
            for (int l = 0; l < kNumLayers; ++l) {
                if (c.ref_cap[l] <= 0) continue; // uncapped layers stay exact
                const int u_hi = std::max(kTargetTopK, std::min(kTargetE - 1, to_u(hi[l])));
                c.layer_cap[l] = u_hi;           // host grid bound (26_moe.cuh max_active)
                c.u_min[l]     = std::max(kTargetTopK, std::min(u_hi, to_u(lo[l])));
                c.tau_q16[l]   = tau_to_q16(tau[l]);
            }
            c.adaptive = true;
        } else {
            std::fprintf(stderr, "[ds41_turbo] WARNING: DS41_OEA_TAU_MASS/U_MIN/U_MAX malformed -> static profile\n");
        }
    }

    const bool any_turbo = c.enabled || (c.draft_cap > 0) || c.bf16_rs || c.concave_enabled;
    if (any_turbo) {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a_bytes(h, c.layer_cap, sizeof(c.layer_cap));
        h = fnv1a_bytes(h, &c.k0, sizeof(c.k0));
        h = fnv1a_bytes(h, &c.vmode, sizeof(c.vmode));
        h = fnv1a_bytes(h, &c.gamma, sizeof(c.gamma));
        h = fnv1a_bytes(h, &c.alpha, sizeof(c.alpha));
        h = fnv1a_bytes(h, &c.surv_beta, sizeof(c.surv_beta));
        h = fnv1a_bytes(h, &c.min_m, sizeof(c.min_m));
        h = fnv1a_bytes(h, &c.draft_cap, sizeof(c.draft_cap));
        h = fnv1a_bytes(h, &c.draft_min_m, sizeof(c.draft_min_m));
        h = fnv1a_bytes(h, &c.draft_hard, sizeof(c.draft_hard));
        h = fnv1a_bytes(h, &c.bf16_rs, sizeof(c.bf16_rs));
        h = fnv1a_bytes(h, &c.concave_enabled, sizeof(c.concave_enabled));
        h = fnv1a_bytes(h, &c.max_verify_rows, sizeof(c.max_verify_rows));
        h = fnv1a_bytes(h, &c.max_draft_k, sizeof(c.max_draft_k));
        if (c.adaptive) { // v7 C3 (off => v6 digest unchanged)
            h = fnv1a_bytes(h, c.u_min, sizeof(c.u_min));
            h = fnv1a_bytes(h, c.tau_q16, sizeof(c.tau_q16));
        }
        c.digest_u64 = (h == 0ULL) ? 1ULL : h;
    } else {
        c.digest_u64 = 0ULL;
    }
    return c;
}

__device__ __forceinline__ float load_bias_elem(const void* data, uint32_t dtype, int idx) {
    if (!data) return 0.0f;
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

// ============================================================================
// Fast 4-Kernel 48-SM Target 384-Expert Top-6 OEA_CAP v2 + Bitmask CSR (~18 us at M=256!)
// ============================================================================

// Kernel 1: 48-SM parallel per-row Top-7 + KL-proxy voting (4 warps / CTA, 1 warp / row)
__global__ __launch_bounds__(128, 4) void k_oea_vote(
    const float* __restrict__ raw_scores,
    const void*  __restrict__ gate_bias,
    uint32_t bias_dtype,
    const float* __restrict__ row_weights,
    int M, int k0, int vmode, float gamma, float surv_beta
) {
    __shared__ float sm_bias[kTargetE];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kTargetE; i += 128) {
        sm_bias[i] = load_bias_elem(gate_bias, bias_dtype, i);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m = static_cast<int>(blockIdx.x) * 4 + warp;
    if (m >= M) return;

    const float* rs = raw_scores + static_cast<size_t>(m) * kTargetE;
    float r_reg[12];
    float b_reg[12];
    #pragma unroll
    for (int t = 0; t < 12; ++t) {
        const int e = t * 32 + lane;
        const float r = __ldg(rs + e);
        r_reg[t] = r;
        b_reg[t] = r + sm_bias[e];
    }

    uint32_t used_mask = 0u;
    int32_t top_id[7];
    float   top_r[7];
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        float   lb = -1e30f;
        float   lr = 0.0f;
        int32_t le = (1 << 29);
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t];
                const int32_t ce = t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) {
                    lb = cb; lr = r_reg[t]; le = ce;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) {
                lb = ob; lr = or_; le = oe;
            }
        }
        if (le < kTargetE && (le & 31) == lane) used_mask |= (1u << (le >> 5));
        if (lane == 0) {
            top_id[k] = le;
            top_r[k]  = lr;
        }
    }

    if (lane == 0) {
        float s6_sum = 1e-20f;
        #pragma unroll
        for (int k = 0; k < kTargetTopK; ++k) s6_sum += top_r[k];
        g_oea_scratch.s6_orig[m] = s6_sum;

        float row_w = 1.0f;
        if (surv_beta > 0.0f && row_weights != nullptr) {
            const float dj = fmaxf(0.0f, __ldg(row_weights + m));
            row_w = __expf(-surv_beta * dj);
        }
        const float s6_bnd = top_r[6];
        for (int k = 0; k < k0; ++k) {
            const float rk = top_r[k];
            const float p  = rk / s6_sum;
            float sc = p;
            if (vmode == 1) {
                sc = (gamma == 2.0f) ? (p * p) : __powf(fmaxf(0.0f, p), gamma);
            } else if (vmode == 2) {
                const float mg = fmaxf(0.0f, rk - s6_bnd) / s6_sum;
                sc = (gamma == 2.0f) ? (mg * mg) : __powf(mg, gamma);
            } else if (vmode == 3) {
                sc = p * fmaxf(0.0f, __logf((rk + 1e-6f) / (s6_bnd + 1e-6f)));
            }
            int iv = __float2int_rn(sc * row_w * 4096.0f);
            if (iv > 4095) iv = 4095;
            if (iv <= 0 && vmode <= 1) iv = 1;
            if (iv > 0 && top_id[k] >= 0 && top_id[k] < kTargetE) {
                atomicAdd(&g_oea_scratch.votes[top_id[k]], static_cast<uint32_t>(iv));
            }
        }
    }
}

// Kernel 2: 1-CTA deterministic Top-u_cap hot-mask selection + self-reset votes & work_ctr
__global__ __launch_bounds__(384, 1) void k_oea_hot(int u_cap, uint32_t* __restrict__ out_work_ctr) {
    __shared__ uint32_t sm_votes[kTargetE];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 2 && out_work_ctr != nullptr) out_work_ctr[tid] = 0u;
    const uint32_t my_v = g_oea_scratch.votes[tid];
    sm_votes[tid] = my_v;
    g_oea_scratch.votes[tid] = 0u; // self-reset for next layer!
    __syncthreads();

    int rank = 0;
    #pragma unroll 8
    for (int j = 0; j < kTargetE; ++j) {
        const uint32_t ov = sm_votes[j];
        if (ov > my_v || (ov == my_v && j < tid)) ++rank;
    }
    const uint32_t hmask = __ballot_sync(0xFFFFFFFFu, rank < u_cap);
    if (lane == 0) {
        g_oea_scratch.hot_mask[warp] = hmask;
    }
}

// Kernel 2b (v7 C3): Kernel 2 with an adaptive size. Same ranking and tie-break, so u_min == u_max == U
// gives k_oea_hot's mask bit-for-bit. Integer-only => identical on all 4 ranks. ~0.1 us over Kernel 2.
__global__ __launch_bounds__(384, 1) void k_oea_hot_adapt(
    int u_min, int u_max, uint32_t tau_q16, int stats_layer, uint32_t* __restrict__ out_work_ctr
) {
    __shared__ uint32_t sm_votes[kTargetE];
    __shared__ uint32_t sm_cov[12];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 2 && out_work_ctr != nullptr) out_work_ctr[tid] = 0u;
    const uint32_t my_v = g_oea_scratch.votes[tid];
    sm_votes[tid] = my_v;
    g_oea_scratch.votes[tid] = 0u; // self-reset for next layer!
    __syncthreads();

    int rank = 0;
    uint32_t before = 0u, total = 0u; // total <= 256 rows * 6 votes * 4095 < 2^23
    #pragma unroll 8
    for (int j = 0; j < kTargetE; ++j) {
        const uint32_t ov = sm_votes[j];
        total += ov;
        if (ov > my_v || (ov == my_v && j < tid)) { ++rank; before += ov; }
    }
    const uint32_t thr = static_cast<uint32_t>(
        (static_cast<uint64_t>(total) * tau_q16 + (kTauQ16One - 1u)) >> 16);
    const int u_cov = __syncthreads_count(before < thr ? 1 : 0);
    const int u_eff = min(max(u_cov, u_min), u_max);
    const bool hot = rank < u_eff;
    const uint32_t hmask = __ballot_sync(0xFFFFFFFFu, hot);
    if (lane == 0) g_oea_scratch.hot_mask[warp] = hmask;

    if (stats_layer >= 0 && stats_layer < kNumLayers) { // uniform across the block
        uint32_t cov = hot ? my_v : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) cov += __shfl_down_sync(0xFFFFFFFFu, cov, off);
        if (lane == 0) sm_cov[warp] = cov;
        int ucov_g[kTauGrid];
        #pragma unroll
        for (int g = 0; g < kTauGrid; ++g) {
            const uint32_t tq = ((6u + static_cast<uint32_t>(g)) * kTauQ16One + 10u) / 20u;
            const uint32_t tg = static_cast<uint32_t>(
                (static_cast<uint64_t>(total) * tq + (kTauQ16One - 1u)) >> 16);
            ucov_g[g] = __syncthreads_count(before < tg ? 1 : 0);
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t c = 0;
            for (int w = 0; w < 12; ++w) c += sm_cov[w];
            const unsigned long long cq = total ? static_cast<unsigned long long>((c << 16) / total) : 0ull;
            atomicAdd(&g_oea_adapt_stats.steps[stats_layer], 1ull);
            atomicAdd(&g_oea_adapt_stats.ueff_sum[stats_layer], static_cast<unsigned long long>(u_eff));
            atomicAdd(&g_oea_adapt_stats.cov_q16_sum[stats_layer], cq);
            #pragma unroll
            for (int g = 0; g < kTauGrid; ++g) {
                atomicAdd(&g_oea_adapt_stats.ucov_sum[stats_layer][g], static_cast<unsigned long long>(ucov_g[g]));
            }
        }
    }
}

// Kernel 3: 48-SM parallel Top-6 inside hot set + half-shrinkage + bitmask membership
__global__ __launch_bounds__(128, 4) void k_oea_select(
    const float* __restrict__ raw_scores,
    const void*  __restrict__ gate_bias,
    uint32_t bias_dtype,
    int M, float alpha,
    int32_t* __restrict__ out_ids,
    float*   __restrict__ out_weights
) {
    __shared__ uint32_t sm_hot_mask[12];
    __shared__ float    sm_bias[kTargetE];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 12) sm_hot_mask[tid] = g_oea_scratch.hot_mask[tid];
    for (int i = tid; i < kTargetE; i += 128) {
        sm_bias[i] = load_bias_elem(gate_bias, bias_dtype, i);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m = static_cast<int>(blockIdx.x) * 4 + warp;
    if (m >= M) return;

    const float* rs = raw_scores + static_cast<size_t>(m) * kTargetE;
    float r_reg[12];
    float b_reg[12];
    #pragma unroll
    for (int t = 0; t < 12; ++t) {
        if (((sm_hot_mask[t] >> lane) & 1u) != 0u) {
            const int e = t * 32 + lane;
            const float r = __ldg(rs + e);
            r_reg[t] = r;
            b_reg[t] = r + sm_bias[e];
        } else {
            r_reg[t] = 0.0f;
            b_reg[t] = -1e30f;
        }
    }

    uint32_t used_mask = 0u;
    int32_t top_id[kTargetTopK];
    float   top_r[kTargetTopK];
    #pragma unroll
    for (int k = 0; k < kTargetTopK; ++k) {
        float   lb = -1e30f;
        float   lr = 0.0f;
        int32_t le = (1 << 29);
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t];
                const int32_t ce = t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) {
                    lb = cb; lr = r_reg[t]; le = ce;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) {
                lb = ob; lr = or_; le = oe;
            }
        }
        if (le < kTargetE && (le & 31) == lane) used_mask |= (1u << (le >> 5));
        if (lane == 0) {
            top_id[k] = le;
            top_r[k]  = lr;
        }
    }

    if (lane == 0) {
        double sum_picked = 0.0;
        #pragma unroll
        for (int k = 0; k < kTargetTopK; ++k) sum_picked += static_cast<double>(top_r[k]);
        const double s6_orig = static_cast<double>(g_oea_scratch.s6_orig[m]);
        const double a = static_cast<double>(alpha);
        const double denom = a * sum_picked + (1.0 - a) * s6_orig + 1e-20;

        #pragma unroll
        for (int i = 0; i < kTargetTopK; ++i) {
            for (int j = i + 1; j < kTargetTopK; ++j) {
                if (top_id[j] < top_id[i]) {
                    int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                    float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                }
            }
        }
        const int word = m >> 5;
        const uint32_t bit = 1u << (m & 31);
        #pragma unroll
        for (int k = 0; k < kTargetTopK; ++k) {
            const int32_t e = top_id[k];
            const float w = static_cast<float>((static_cast<double>(top_r[k]) / denom) * static_cast<double>(kScale));
            const int p = m * kTargetTopK + k;
            out_ids[p]     = e;
            out_weights[p] = w;
            if (e >= 0 && e < kTargetE) {
                atomicOr(&g_oea_scratch.members[word][e], bit);
            }
        }
    }
}

// Kernel 4: 1-CTA 384-thread bitmask CSR pack + self-reset members (O(cnt) per active expert!)
__global__ __launch_bounds__(384, 1) void k_oea_pack_csr(
    int M,
    const int32_t* __restrict__ out_ids,
    const float*   __restrict__ out_weights,
    int32_t* __restrict__ active_exp,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows,
    float*   __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs,
    uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..383
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_pairs = M * kTargetTopK;

    __shared__ int32_t sm_w_act[12];
    __shared__ int32_t sm_w_off[12];
    __shared__ int32_t sm_n_act;

    uint32_t my_m[8];
    int cnt = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t bits = g_oea_scratch.members[w][tid];
        my_m[w] = bits;
        if (bits != 0u) {
            g_oea_scratch.members[w][tid] = 0u; // self-reset for next layer!
            cnt += __popc(bits);
        }
    }
    const int is_act = (cnt > 0) ? 1 : 0;

    int p_act = is_act, p_off = cnt;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int va = __shfl_up_sync(0xFFFFFFFFu, p_act, s);
        const int vo = __shfl_up_sync(0xFFFFFFFFu, p_off, s);
        if (lane >= s) { p_act += va; p_off += vo; }
    }
    if (lane == 31) {
        sm_w_act[warp] = p_act;
        sm_w_off[warp] = p_off;
    }
    __syncthreads();

    if (warp == 0) {
        int wa = (lane < 12) ? sm_w_act[lane] : 0;
        int wo = (lane < 12) ? sm_w_off[lane] : 0;
        #pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, wa, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, wo, s);
            if (lane >= s) { wa += va; wo += vo; }
        }
        if (lane < 12) {
            sm_w_act[lane] = wa;
            sm_w_off[lane] = wo;
        }
        if (lane == 11) {
            sm_n_act = wa;
            expert_offs[0] = 0;
            out_num_active[0] = wa;
        }
    }
    __syncthreads();

    const int ba = (warp > 0) ? sm_w_act[warp - 1] : 0;
    const int bo = (warp > 0) ? sm_w_off[warp - 1] : 0;
    const int act_idx  = ba + p_act - is_act;
    const int excl_off = bo + p_off - cnt;
    const int n_act    = sm_n_act;

    if (is_act) {
        active_exp[act_idx]      = tid;
        expert_offs[act_idx + 1] = excl_off + cnt;
    }
    if (tid >= n_act) {
        active_exp[tid]      = 0;
        expert_offs[tid + 1] = n_pairs;
    }

    if (is_act) {
        int dst = excl_off;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t bits = my_m[w];
            while (bits) {
                const int b = __ffs(bits) - 1;
                bits &= (bits - 1u);
                const int m = (w << 5) + b;
                const int base = m * kTargetTopK;
                int found_k = 0;
                #pragma unroll
                for (int k = 0; k < kTargetTopK; ++k) {
                    if (out_ids[base + k] == tid) found_k = k;
                }
                expert_rows[dst]       = m;
                pair_rw[dst]           = out_weights[base + found_k];
                tok_to_pairs[base + found_k] = dst;
                if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(found_k);
                ++dst;
            }
        }
    }
}

// ============================================================================
// 1-CTA DSpark 128-Expert Top-3 OEA_CAP + Canonical CSR Kernel (256 threads)
// ============================================================================
__global__ __launch_bounds__(256, 1) void k_dspark_router_topk3_oea_cap_csr(
    const float* __restrict__ raw_scores,
    const void*  __restrict__ gate_bias,
    uint32_t bias_dtype,
    int M, int E, int u_cap, bool hard_cap,
    int32_t* __restrict__ out_ids,
    float*   __restrict__ out_weights,
    int32_t* __restrict__ active_exp,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows,
    float*   __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs,
    uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active,
    uint32_t* __restrict__ out_work_ctr
) {
    if (blockIdx.x != 0) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float    sm_bias[kDraftMaxE];
    __shared__ uint32_t sm_votes[kDraftMaxE];
    __shared__ uint32_t sm_hot_mask[4];
    __shared__ float    sm_s3_orig[kMaxTurboRows];
    __shared__ int32_t  sm_eids[kMaxTurboRows * kDraftTopK];
    __shared__ float    sm_rw[kMaxTurboRows * kDraftTopK];
    __shared__ unsigned sm_members[8][kDraftMaxE];
    __shared__ int32_t  sm_cursor[kDraftMaxE];

    if (tid < E) {
        sm_bias[tid]  = load_bias_elem(gate_bias, bias_dtype, tid);
        sm_votes[tid] = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm_members[j][tid] = 0u;
    }
    if (tid < 4) sm_hot_mask[tid] = 0u;
    if (tid < 2 && out_work_ctr != nullptr) out_work_ctr[tid] = 0u;
    __syncthreads();

    const int n_tiles = (E + 31) >> 5;
    for (int m = wid; m < M; m += 8) {
        const float* rs = raw_scores + static_cast<size_t>(m) * E;
        float r_reg[4], b_reg[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int e = t * 32 + lane;
            if (e < E) {
                const float r = __ldg(rs + e);
                r_reg[t] = r;
                b_reg[t] = r + sm_bias[e];
            } else {
                r_reg[t] = 0.0f;
                b_reg[t] = -1e30f;
            }
        }
        uint32_t used_mask = 0u;
        int32_t top_id[kDraftTopK];
        float   top_r[kDraftTopK];
        #pragma unroll
        for (int k = 0; k < kDraftTopK; ++k) {
            float   lb = -1e30f, lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tiles && (used_mask & (1u << t)) == 0u) {
                    const int ce = t * 32 + lane;
                    if (ce < E) {
                        const float cb = b_reg[t];
                        if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < E && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
        }
        if (lane == 0) {
            const float s3 = top_r[0] + top_r[1] + top_r[2] + 1e-20f;
            sm_s3_orig[m] = s3;
            for (int k = 0; k < 2; ++k) {
                int iv = max(1, min(4095, __float2int_rn((top_r[k] / s3) * 4096.0f)));
                if (top_id[k] >= 0 && top_id[k] < E) {
                    atomicAdd(&sm_votes[top_id[k]], static_cast<uint32_t>(iv));
                }
            }
        }
    }
    __syncthreads();

    if (tid < E) {
        const uint32_t my_v = sm_votes[tid];
        int rank = 0;
        for (int j = 0; j < E; ++j) {
            const uint32_t ov = sm_votes[j];
            if (ov > my_v || (ov == my_v && j < tid)) ++rank;
        }
        if (rank < u_cap) {
            atomicOr(&sm_hot_mask[tid >> 5], 1u << (tid & 31));
        }
    }
    __syncthreads();

    for (int m = wid; m < M; m += 8) {
        const float* rs = raw_scores + static_cast<size_t>(m) * E;
        float r_reg[4], b_reg[4], b_all[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int e = t * 32 + lane;
            if (e < E) {
                const float r = __ldg(rs + e);
                const float b = r + sm_bias[e];
                r_reg[t] = r;
                b_all[t] = b;
                const bool is_hot = ((sm_hot_mask[t] >> lane) & 1u) != 0u;
                b_reg[t] = is_hot ? b : -1e30f;
            } else {
                r_reg[t] = 0.0f;
                b_all[t] = -1e30f;
                b_reg[t] = -1e30f;
            }
        }
        uint32_t used_mask = 0u;
        int32_t top_id[kDraftTopK];
        float   top_r[kDraftTopK];
        #pragma unroll
        for (int k = 0; k < kDraftTopK; ++k) {
            const bool pick_exact = (!hard_cap && k == 0);
            float   lb = -1e30f, lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tiles && (used_mask & (1u << t)) == 0u) {
                    const int ce = t * 32 + lane;
                    if (ce < E) {
                        const float cb = pick_exact ? b_all[t] : b_reg[t];
                        if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < E && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
        }
        if (lane == 0) {
            const double sum_p = static_cast<double>(top_r[0]) + static_cast<double>(top_r[1]) + static_cast<double>(top_r[2]);
            const double denom = 0.5 * sum_p + 0.5 * static_cast<double>(sm_s3_orig[m]) + 1e-20;
            #pragma unroll
            for (int i = 0; i < kDraftTopK; ++i) {
                for (int j = i + 1; j < kDraftTopK; ++j) {
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < kDraftTopK; ++k) {
                const float w = static_cast<float>((static_cast<double>(top_r[k]) / denom) * static_cast<double>(kScale));
                sm_eids[m * kDraftTopK + k] = top_id[k];
                sm_rw[m * kDraftTopK + k]   = w;
                if (out_ids != nullptr)     out_ids[m * kDraftTopK + k] = top_id[k];
                if (out_weights != nullptr) out_weights[m * kDraftTopK + k] = w;
            }
        }
    }
    __syncthreads();

    const int n_pairs = M * kDraftTopK;
    for (int i = tid; i < n_pairs; i += 256) {
        const int e = sm_eids[i], m = i / kDraftTopK;
        if (unsigned(e) < unsigned(E)) atomicOr(&sm_members[m >> 5][e], 1u << (m & 31));
    }
    __syncthreads();

    if (wid == 0) {
        int carry = 0;
        if (lane == 0) expert_offs[0] = 0;
        for (int base = 0; base < E; base += 32) {
            const int e = base + lane;
            int count = 0;
            if (e < E) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) count += __popc(sm_members[j][e]);
            }
            int sum = count + ((count != 0) << 16);
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int prev = __shfl_up_sync(0xFFFFFFFFu, sum, d);
                if (lane >= d) sum += prev;
            }
            sum += carry;
            if (count) {
                const int end = sum & 65535, active = sum >> 16;
                sm_cursor[e] = end - count;
                active_exp[active - 1] = e;
                expert_offs[active] = end;
            }
            carry = __shfl_sync(0xFFFFFFFFu, sum, 31);
        }
        const int active = carry >> 16;
        if (lane == 0) *out_num_active = active;
        for (int i = active + lane; i < E; i += 32) {
            active_exp[i] = 0;
            expert_offs[i + 1] = carry & 65535;
        }
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += 256) {
        const int e = sm_eids[i], m = i / kDraftTopK;
        if (unsigned(e) >= unsigned(E)) continue;
        int dst = sm_cursor[e];
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (j < (m >> 5)) dst += __popc(sm_members[j][e]);
        }
        dst += __popc(sm_members[m >> 5][e] & ((1u << (m & 31)) - 1u));
        expert_rows[dst] = m;
        pair_rw[dst]     = sm_rw[i];
        tok_to_pairs[i]  = dst;
        if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % kDraftTopK);
    }
}

} // namespace

const OeaCapConfig& config() noexcept {
    static const OeaCapConfig kCfg = parse_config_once();
    return kCfg;
}

int max_draft_k_for_slots(int active_slots, int base_k_cap) noexcept {
    const auto& c = config();
    if (active_slots <= 1) return base_k_cap;
    const int avail = std::max(0, c.max_verify_rows - active_slots);
    const int per_slot = (active_slots > 0) ? (avail / active_slots) : 0;
    return std::max(0, std::min({base_k_cap, c.max_draft_k, std::max(1, per_slot)}));
}

void log_startup_banner(int rank) noexcept {
    const auto& c = config();
    if (c.digest_u64 == 0ULL) return;
    if (rank != 0) return;
    int sum_u = 0, min_u = 384, max_u = 0, n_on = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        if (c.layer_cap[l] > 0) {
            sum_u += c.layer_cap[l];
            min_u = std::min(min_u, c.layer_cap[l]);
            max_u = std::max(max_u, c.layer_cap[l]);
            ++n_on;
        }
    }
    const double mean_u = (n_on > 0) ? (static_cast<double>(sum_u) / static_cast<double>(kNumLayers)) : 384.0;
    const auto& cc = concave_curve();
    std::fprintf(stderr,
        "[ds41_turbo] rank=0 OEA_CAP_V2_FAST ACTIVE (layers=%d/40 meanU=%.2f [%d..%d] k0=%d vmode=%d gamma=%.2f alpha=%.2f surv_beta=%.2f min_m=%d) "
        "draft_cap=%d(min_m=%d,hard=%d) bf16_rs=%d concave=%d(base=%.1f,max_rows=%d,max_k=%d) digest=0x%016llx [C1=0-ULP EXACT]\n",
        n_on, mean_u, (n_on > 0 ? min_u : 384), max_u,
        c.k0, c.vmode, c.gamma, c.alpha, c.surv_beta, c.min_m,
        c.draft_cap, c.draft_min_m, c.draft_hard ? 1 : 0,
        c.bf16_rs ? 1 : 0, c.concave_enabled ? 1 : 0, cc.base_ms,
        c.max_verify_rows, c.max_draft_k,
        static_cast<unsigned long long>(c.digest_u64));
    if (c.adaptive) {
        int lo_min = 384, lo_max = 0, hi_min = 384, hi_max = 0;
        uint32_t t_min = kTauQ16One, t_max = 0u;
        for (int l = 0; l < kNumLayers; ++l) {
            if (c.ref_cap[l] <= 0) continue;
            lo_min = std::min(lo_min, c.u_min[l]);     lo_max = std::max(lo_max, c.u_min[l]);
            hi_min = std::min(hi_min, c.layer_cap[l]); hi_max = std::max(hi_max, c.layer_cap[l]);
            t_min = std::min(t_min, c.tau_q16[l]);     t_max = std::max(t_max, c.tau_q16[l]);
        }
        std::fprintf(stderr,
            "[ds41_turbo] rank=0 OEA_ADAPT ACTIVE (mass-coverage tau=[%.4f..%.4f] U_min=[%d..%d] U_max=[%d..%d]; "
            "meanU above is U_max) stats_every=%d\n",
            t_min / 65536.0, t_max / 65536.0, lo_min, lo_max, hi_min, hi_max, c.adapt_stats_every);
    }
}

std::vector<int> allocate_concave_dinkelbach(
    const std::vector<std::vector<float>>& surv_probs,
    const std::vector<int32_t>& remaining_tokens,
    int max_spec_k_cap,
    int max_rows_cap,
    double lambda_tok_per_ms,
    bool snap_canonical_bucket
) {
    const size_t B = surv_probs.size();
    std::vector<int> out_ks(B, 0);
    if (B == 0u || max_spec_k_cap <= 0) return out_ks;

    const int B_int = static_cast<int>(B);
    const int cap_rows = std::max(B_int, std::min(max_rows_cap, kMaxTurboRows));

    struct Cand { float p; int slot; int depth; };
    std::vector<Cand> cands;
    cands.reserve(B * static_cast<size_t>(max_spec_k_cap));

    for (size_t s = 0; s < B; ++s) {
        const auto& sp = surv_probs[s];
        const int rem = (s < remaining_tokens.size()) ? std::max<int>(0, remaining_tokens[s] - 1) : max_spec_k_cap;
        const int kmax = std::min({static_cast<int>(sp.size()), max_spec_k_cap, rem});
        float prev_p = 1.0f;
        for (int j = 0; j < kmax; ++j) {
            float pj = std::max(0.0f, std::min(prev_p, sp[static_cast<size_t>(j)]));
            prev_p = pj;
            cands.push_back(Cand{pj, static_cast<int>(s), j});
        }
    }

    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.p != b.p) return a.p > b.p;
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.slot < b.slot;
    });

    const int max_add = std::min(static_cast<int>(cands.size()), cap_rows - B_int);
    const auto& cc = concave_curve();
    const bool use_lambda = (lambda_tok_per_ms > 0.05 && std::isfinite(lambda_tok_per_ms));

    double best_score = -1e30;
    int    best_add   = 0;
    double cum_e      = static_cast<double>(B_int);

    for (int add = 0; add <= max_add; ++add) {
        if (add > 0) cum_e += static_cast<double>(cands[static_cast<size_t>(add - 1)].p);
        const int M = B_int + add;
        if (snap_canonical_bucket && add > 0 && add < max_add) {
            if (!ds41::runtime::is_canonical_decode_bucket(M)) continue;
        }
        const int M_exec = snap_canonical_bucket
            ? std::max(M, ds41::runtime::next_canonical_decode_bucket(M))
            : M;
        const double cost_ms = static_cast<double>(cc.eval(M_exec > 0 ? M_exec : M));
        const double score = use_lambda
            ? (cum_e - lambda_tok_per_ms * cost_ms)
            : (cum_e / std::max(1.0, cost_ms));
        if (score > best_score) {
            best_score = score;
            best_add   = add;
        }
    }

    for (int i = 0; i < best_add; ++i) {
        out_ks[static_cast<size_t>(cands[static_cast<size_t>(i)].slot)] += 1;
    }
    return out_ks;
}

void update_lambda_ema(double& lambda_ema, int emitted_tokens, double step_ms) noexcept {
    if (emitted_tokens <= 0 || step_ms < 1.0 || !std::isfinite(step_ms)) return;
    const double cur = static_cast<double>(emitted_tokens) / step_ms;
    if (lambda_ema <= 0.0) lambda_ema = cur;
    else lambda_ema = 0.85 * lambda_ema + 0.15 * cur;
}

void launch_router_topk6_oea_cap_csr(
    const float* d_raw_scores,
    const void*  d_gate_bias,
    uint32_t     bias_dtype,
    const float* d_row_weights,
    int32_t*     d_out_ids,
    float*       d_out_weights,
    int32_t*     d_active_exp,
    int32_t*     d_expert_offs,
    int32_t*     d_expert_rows,
    float*       d_pair_rw,
    int32_t*     d_tok_to_pairs,
    uint8_t*     d_pair_slot,
    int32_t*     d_out_num_active,
    uint32_t*    d_out_work_ctr,
    int          M,
    int          layer_id,
    int          u_cap,
    cudaStream_t stream
) {
    if (M <= 0 || M > kMaxTurboRows) return;
    const auto& c = config();
    if ((c.adaptive || c.adapt_stats_every > 0) && layer_id >= 0 && layer_id < kNumLayers) {
        // v7 C3: u_cap arrives as layer_cap(layer_id) == U_max (the caller's max_active bound).
        launch_router_topk6_oea_cap_csr_ex(
            d_raw_scores, d_gate_bias, bias_dtype, d_row_weights, d_out_ids, d_out_weights,
            d_active_exp, d_expert_offs, d_expert_rows, d_pair_rw, d_tok_to_pairs, d_pair_slot,
            d_out_num_active, d_out_work_ctr, M, layer_id, u_cap, stream,
            c.adaptive ? c.u_min[layer_id] : u_cap,
            c.adaptive ? c.tau_q16[layer_id] : 0u,
            c.adapt_stats_every > 0 ? layer_id : -1);
        return;
    }
    const int eff_u = std::max(kTargetTopK, std::min(kTargetE, u_cap));
    const int grid_m = (M + 3) / 4;
    k_oea_vote<<<grid_m, 128, 0, stream>>>(
        d_raw_scores, d_gate_bias, bias_dtype, d_row_weights,
        M, c.k0, c.vmode, c.gamma, c.surv_beta);
    k_oea_hot<<<1, kTargetE, 0, stream>>>(eff_u, d_out_work_ctr);
    k_oea_select<<<grid_m, 128, 0, stream>>>(
        d_raw_scores, d_gate_bias, bias_dtype,
        M, c.alpha, d_out_ids, d_out_weights);
    k_oea_pack_csr<<<1, kTargetE, 0, stream>>>(
        M, d_out_ids, d_out_weights,
        d_active_exp, d_expert_offs, d_expert_rows, d_pair_rw,
        d_tok_to_pairs, d_pair_slot, d_out_num_active);
}

void launch_router_topk6_oea_cap_csr_ex(
    const float* d_raw_scores, const void* d_gate_bias, uint32_t bias_dtype, const float* d_row_weights,
    int32_t* d_out_ids, float* d_out_weights, int32_t* d_active_exp, int32_t* d_expert_offs,
    int32_t* d_expert_rows, float* d_pair_rw, int32_t* d_tok_to_pairs, uint8_t* d_pair_slot,
    int32_t* d_out_num_active, uint32_t* d_out_work_ctr, int M, int /*layer_id*/, int u_cap,
    cudaStream_t stream, int u_min, uint32_t tau_q16, int stats_layer
) {
    if (M <= 0 || M > kMaxTurboRows) return;
    const auto& c = config();
    const int u_hi = std::max(kTargetTopK, std::min(kTargetE, u_cap));
    const int u_lo = std::max(kTargetTopK, std::min(u_hi, u_min));
    const int grid_m = (M + 3) / 4;
    k_oea_vote<<<grid_m, 128, 0, stream>>>(
        d_raw_scores, d_gate_bias, bias_dtype, d_row_weights,
        M, c.k0, c.vmode, c.gamma, c.surv_beta);
    k_oea_hot_adapt<<<1, kTargetE, 0, stream>>>(
        u_lo, u_hi, std::min(tau_q16, kTauQ16One), stats_layer, d_out_work_ctr);
    k_oea_select<<<grid_m, 128, 0, stream>>>(
        d_raw_scores, d_gate_bias, bias_dtype,
        M, c.alpha, d_out_ids, d_out_weights);
    k_oea_pack_csr<<<1, kTargetE, 0, stream>>>(
        M, d_out_ids, d_out_weights,
        d_active_exp, d_expert_offs, d_expert_rows, d_pair_rw,
        d_tok_to_pairs, d_pair_slot, d_out_num_active);
}

void maybe_log_adaptive_stats(int rank, bool force) noexcept {
    const auto& c = config();
    if (c.adapt_stats_every <= 0 || rank != 0) return;
    static unsigned long long calls = 0;
    ++calls;
    if (!force && (calls % static_cast<unsigned long long>(c.adapt_stats_every)) != 0ull) return;
    OeaAdaptStats h{};
    if (cudaMemcpyFromSymbol(&h, g_oea_adapt_stats, sizeof(h)) != cudaSuccess) return;
    for (int l = 0; l < kNumLayers; ++l) {
        if (h.steps[l] == 0ull) continue;
        const double n = static_cast<double>(h.steps[l]);
        char grid[256];
        int off = 0;
        for (int g = 0; g < kTauGrid && off < static_cast<int>(sizeof(grid)) - 8; ++g) {
            off += std::snprintf(grid + off, sizeof(grid) - static_cast<size_t>(off), "%s%.2f",
                                 g ? "," : "", static_cast<double>(h.ucov_sum[l][g]) / n);
        }
        std::fprintf(stderr,
            "[ds41_oea_stats] call=%llu L=%02d steps=%llu ref=%d umin=%d umax=%d tau=%.4f ueff=%.3f cov=%.5f "
            "ucov@0.30:0.05:0.95=%s\n",
            calls, l, h.steps[l], c.ref_cap[l], c.adaptive ? c.u_min[l] : c.layer_cap[l], c.layer_cap[l],
            c.adaptive ? c.tau_q16[l] / 65536.0 : 0.0,
            static_cast<double>(h.ueff_sum[l]) / n,
            static_cast<double>(h.cov_q16_sum[l]) / (65536.0 * n), grid);
    }
}

int debug_hot_adapt(const uint32_t* h_votes, int u_min, int u_max, uint32_t tau_q16,
                    uint32_t h_mask_out[12], int stats_layer) {
    if (cudaMemcpyToSymbol(g_oea_scratch, h_votes, kTargetE * sizeof(uint32_t)) != cudaSuccess) return -1;
    k_oea_hot_adapt<<<1, kTargetE>>>(u_min, u_max, tau_q16, stats_layer, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return -1;
    OeaDeviceScratch h{};
    if (cudaMemcpyFromSymbol(&h, g_oea_scratch, sizeof(h)) != cudaSuccess) return -1;
    int n = 0;
    for (int w = 0; w < 12; ++w) {
        h_mask_out[w] = h.hot_mask[w];
        n += __builtin_popcount(h.hot_mask[w]);
    }
    return n;
}

void launch_dspark_router_topk3_oea_cap_csr(
    const float* d_raw_scores,
    const void*  d_gate_bias,
    uint32_t     bias_dtype,
    int32_t*     d_out_ids,
    float*       d_out_weights,
    int32_t*     d_active_exp,
    int32_t*     d_expert_offs,
    int32_t*     d_expert_rows,
    float*       d_pair_rw,
    int32_t*     d_tok_to_pairs,
    uint8_t*     d_pair_slot,
    int32_t*     d_out_num_active,
    uint32_t*    d_out_work_ctr,
    int          M,
    int          E,
    int          u_cap,
    cudaStream_t stream
) {
    if (M <= 0 || M > kMaxTurboRows || E <= 0 || E > kDraftMaxE) return;
    const auto& c = config();
    const int eff_u = std::max(kDraftTopK, std::min(E, u_cap));
    k_dspark_router_topk3_oea_cap_csr<<<1, 256, 0, stream>>>(
        d_raw_scores, d_gate_bias, bias_dtype, M, E, eff_u, c.draft_hard,
        d_out_ids, d_out_weights, d_active_exp, d_expert_offs,
        d_expert_rows, d_pair_rw, d_tok_to_pairs, d_pair_slot,
        d_out_num_active, d_out_work_ctr);
}

} // namespace ds41::oea_cap
