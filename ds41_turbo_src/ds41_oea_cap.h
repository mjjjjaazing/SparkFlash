#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
#endif

namespace ds41::oea_cap {

inline constexpr int kNumLayers    = 40;
inline constexpr int kMaxTurboRows = 256;

struct OeaCapConfig {
    bool     enabled = false;                // true if any layer_cap[l] > 0
    int      layer_cap[kNumLayers]{};        // 0 = exact (lossless), else U_l in [6..384]
    int      k0 = 2;                         // voting depth (top-k0 experts per token cast votes)
    int      kp = 16;                        // reserved candidate depth
    int      vmode = 3;                      // 0=mass, 1=p^gamma, 2=margin^gamma, 3=kl_proxy p*log(s/s6)
    float    gamma = 1.0f;                   // vote exponent for vmode 1/2
    float    alpha = 0.40f;                  // half-shrinkage blend: denom = alpha*sum_picked + (1-alpha)*s6_orig
    float    surv_beta = 0.0f;               // survival-weight exponent w_r^beta (0=uniform)
    int      min_m = 9;                      // apply only when !all_same_slot && M >= min_m
    int      draft_cap = 0;                  // DSpark 128-expert OEA cap (0=off, e.g. 32)
    int      draft_min_m = 32;               // DSpark OEA cap min M_d
    bool     draft_hard = true;              // DSpark hard cap vs soft top-1 protect
    bool     bf16_rs = false;                // opt-in BF16 Round-1 ReduceScatter for multi-stream M >= min_m
    bool     concave_enabled = false;        // opt-in concave Dinkelbach multi-stream row allocator
    int      max_verify_rows = 256;          // verify row budget cap (<= 256)
    int      max_draft_k = 5;                // max per-slot draft depth at multi-stream
    // v7 C3 adaptive mass-coverage hot set (DS41_OEA_TAU_MASS). Off => every field below is inert.
    bool     adaptive = false;               // U_eff = clamp(U_cov(tau_q16[l]), u_min[l], layer_cap[l])
    int      ref_cap[kNumLayers]{};          // static profile caps (layer_cap[l] holds U_max when adaptive)
    int      u_min[kNumLayers]{};            // adaptive lower bound
    uint32_t tau_q16[kNumLayers]{};          // coverage target, 65536 = all vote mass
    int      adapt_stats_every = 0;          // DS41_OEA_ADAPT_STATS (0 = off)
    uint64_t digest_u64 = 0ULL;              // 0 when ALL turbo knobs are OFF (lossless default!)
};

// Cached immutable process config (parsed once from env vars).
const OeaCapConfig& config() noexcept;

inline bool enabled() noexcept { return config().enabled; }
inline int  layer_cap(int layer_id) noexcept {
    if (layer_id < 0 || layer_id >= kNumLayers) return 0;
    return config().layer_cap[layer_id];
}
inline int  min_m() noexcept { return config().min_m; }
inline bool bf16_rs_enabled_for_elems(size_t num_elems, bool solo_step) noexcept {
    const auto& c = config();
    if (!c.bf16_rs || solo_step) return false;
    return num_elems >= static_cast<size_t>(c.min_m) * 5120u;
}
inline int  dspark_cap() noexcept { return config().draft_cap; }
inline int  dspark_min_m() noexcept { return config().draft_min_m; }
inline bool concave_enabled() noexcept { return config().concave_enabled; }
inline int  max_verify_rows() noexcept { return config().max_verify_rows; }
inline uint64_t digest_u64() noexcept { return config().digest_u64; }

// Effective per-slot draft depth ceiling for multi-stream turbo steps.
int max_draft_k_for_slots(int active_slots, int base_k_cap) noexcept;

// Print concise startup banner when any turbo knob is active.
void log_startup_banner(int rank) noexcept;

// ---- v7 C3: adaptive mass-coverage hot set ----------------------------------------------------
inline constexpr uint32_t kTauQ16One = 65536u;

inline uint32_t tau_to_q16(float tau) noexcept {
    if (!(tau > 0.0f)) return 0u;  // NaN and <= 0
    if (tau >= 1.0f) return kTauQ16One;
    return static_cast<uint32_t>(tau * 65536.0f + 0.5f);
}

// Host mirror of k_oea_hot_adapt (bit-exact). Experts rank by (votes desc, id asc). U_cov is the
// shortest ranked prefix whose vote mass reaches ceil(tau * total): total == 0 gives 0, tau == 1
// gives the number of experts with votes > 0. Returns clamp(U_cov, u_min, u_max), u_min <= u_max.
inline int adaptive_u_eff_ref(const uint32_t* votes, int n, int u_min, int u_max, uint32_t tau_q16) noexcept {
    uint64_t total = 0;
    for (int j = 0; j < n; ++j) total += votes[j];
    const uint64_t thr = (total * tau_q16 + (kTauQ16One - 1u)) >> 16;
    int u_cov = 0;
    for (int e = 0; e < n; ++e) {
        uint64_t before = 0;
        for (int j = 0; j < n; ++j) {
            if (votes[j] > votes[e] || (votes[j] == votes[e] && j < e)) before += votes[j];
        }
        if (before < thr) ++u_cov;
    }
    return u_cov < u_min ? u_min : (u_cov > u_max ? u_max : u_cov);
}

// Parse "v" | "v0,...,v39" | "xF" (F * ref[l]) into out[40]. Any other shape returns false.
inline bool parse_layer_values(const char* s, const int* ref, float* out) noexcept {
    if (!s || !*s) return false;
    if (*s == 'x' || *s == 'X') {
        char* end = nullptr;
        const float f = std::strtof(s + 1, &end);
        if (end == s + 1 || *end != '\0' || !(f > 0.0f && f < 1e6f)) return false;
        for (int l = 0; l < kNumLayers; ++l) out[l] = f * static_cast<float>(ref[l]);
        return true;
    }
    float v[kNumLayers];
    int n = 0;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        const float f = std::strtof(p, &end);
        if (end == p || n == kNumLayers || !(f > -1e6f && f < 1e6f)) return false;
        v[n++] = f;
        p = end;
        if (*p == ',' || *p == ';') ++p;
        else if (*p != '\0') return false;
    }
    if (n != 1 && n != kNumLayers) return false;
    for (int l = 0; l < kNumLayers; ++l) out[l] = v[n == 1 ? 0 : l];
    return true;
}

// Same contract as launch_router_topk6_oea_cap_csr with an explicit hot-set rule. u_cap is U_max and
// must equal the caller's max_active grid bound. u_min == u_cap reproduces the static U = u_cap hot
// set bit-for-bit (any tau). stats_layer in [0, 40) also accumulates calibration stats for that layer.
void launch_router_topk6_oea_cap_csr_ex(
    const float* d_raw_scores, const void* d_gate_bias, uint32_t bias_dtype, const float* d_row_weights,
    int32_t* d_out_ids, float* d_out_weights, int32_t* d_active_exp, int32_t* d_expert_offs,
    int32_t* d_expert_rows, float* d_pair_rw, int32_t* d_tok_to_pairs, uint8_t* d_pair_slot,
    int32_t* d_out_num_active, uint32_t* d_out_work_ctr, int M, int layer_id, int u_cap,
    cudaStream_t stream, int u_min, uint32_t tau_q16, int stats_layer = -1);

// Rank-0 [ds41_oea_stats] lines every DS41_OEA_ADAPT_STATS calls (or now if force). Synchronous
// device read: use in calibration runs only.
void maybe_log_adaptive_stats(int rank, bool force = false) noexcept;

// Test hook: load votes[384], run k_oea_hot_adapt once, return |hot set| and its 384-bit mask.
int debug_hot_adapt(const uint32_t* h_votes, int u_min, int u_max, uint32_t tau_q16,
                    uint32_t h_mask_out[12], int stats_layer = -1);

// Concave Dinkelbach multi-stream prefix row allocator (lives in src/ds41_oea_cap.cu).
std::vector<int> allocate_concave_dinkelbach(
    const std::vector<std::vector<float>>& surv_probs,
    const std::vector<int32_t>& remaining_tokens,
    int max_spec_k_cap,
    int max_rows_cap,
    double lambda_tok_per_ms,
    bool snap_canonical_bucket
);

// Update rank-0 concave lambda EMA (tokens / ms) after a multi-stream decode step.
void update_lambda_ema(double& lambda_ema, int emitted_tokens, double step_ms) noexcept;

// Target 384-expert Top-6 OEA_CAP v2 + Canonical CSR Packer (1-CTA, CUDA-Graph safe, 0 spills).
// Matches `rt_router_topk6_pack_csr_fused_kernel` CSR contract with `out_num_active[0] <= u_cap`.
void launch_router_topk6_oea_cap_csr(
    const float* d_raw_scores,
    const void*  d_gate_bias,
    uint32_t     bias_dtype,
    const float* d_row_weights,     // [M] device floats (inside DecodeMetaSlab), nullable
    int32_t*     d_out_ids,         // [M, 6] ascending expert IDs
    float*       d_out_weights,     // [M, 6]
    int32_t*     d_active_exp,      // [384] ascending active expert IDs
    int32_t*     d_expert_offs,     // [385]
    int32_t*     d_expert_rows,     // [M * 6]
    float*       d_pair_rw,         // [M * 6]
    int32_t*     d_tok_to_pairs,    // [M * 6]
    uint8_t*     d_pair_slot,       // [M * 6] nullable
    int32_t*     d_out_num_active,  // [1]
    uint32_t*    d_out_work_ctr,    // [2] reset to {0, 0}
    int          M,
    int          layer_id,
    int          u_cap,
    cudaStream_t stream
);

// DSpark 128-expert Top-3 OEA_CAP + Canonical CSR Packer (1-CTA, CUDA-Graph safe).
void launch_dspark_router_topk3_oea_cap_csr(
    const float* d_raw_scores,      // [M, E] (E <= 128)
    const void*  d_gate_bias,       // [E]
    uint32_t     bias_dtype,
    int32_t*     d_out_ids,         // [M, 3] nullable
    float*       d_out_weights,     // [M, 3] nullable
    int32_t*     d_active_exp,      // [E]
    int32_t*     d_expert_offs,     // [E + 1]
    int32_t*     d_expert_rows,     // [M * 3]
    float*       d_pair_rw,         // [M * 3]
    int32_t*     d_tok_to_pairs,    // [M * 3]
    uint8_t*     d_pair_slot,       // [M * 3] nullable
    int32_t*     d_out_num_active,  // [1]
    uint32_t*    d_out_work_ctr,    // [2] reset to {0, 0}
    int          M,
    int          E,
    int          u_cap,
    cudaStream_t stream
);

} // namespace ds41::oea_cap
