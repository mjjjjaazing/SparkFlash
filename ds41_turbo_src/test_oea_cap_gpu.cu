// tests/test_oea_cap_gpu.cu — Standalone GB10 verification for src/ds41_oea_cap.cu
// Verifies: |union| <= u_cap, ascending IDs, exact CSR invariants, alpha=0.40 half-shrinkage,
// DSpark 128-expert OEA_CAP, Concave Dinkelbach allocator, and microsecond latency on GB10.

#include "ds41_oea_cap.h"
#include "ds41_config.h"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

#define CHECK_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static uint64_t verify_target_case(int M, int u_cap, int u_min = 0, float tau = -1.0f) {
    // v7 C3: tau < 0 => env-configured launcher (static here); else explicit adaptive hot set.
    auto launch_tgt = [&](auto... a) {
        if (tau < 0.0f) ds41::oea_cap::launch_router_topk6_oea_cap_csr(a...);
        else ds41::oea_cap::launch_router_topk6_oea_cap_csr_ex(a..., u_min, ds41::oea_cap::tau_to_q16(tau));
    };
    constexpr int E = 384;
    constexpr int K = 6;
    std::vector<float> h_raw(M * E);
    std::vector<float> h_bias(E);
    std::vector<float> h_rw(M);
    uint32_t rng = 0x12345678u ^ static_cast<uint32_t>(M * 31 + u_cap);
    auto next_f = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) / static_cast<float>(1u << 24);
    };
    for (int e = 0; e < E; ++e) h_bias[e] = (next_f() - 0.5f) * 0.2f;
    for (int m = 0; m < M; ++m) {
        h_rw[m] = static_cast<float>(m % 6);
        for (int e = 0; e < E; ++e) {
            h_raw[m * E + e] = 0.05f + next_f() * 2.5f;
        }
    }

    float *d_raw = nullptr, *d_bias = nullptr, *d_rw = nullptr, *d_out_w = nullptr, *d_pair_rw = nullptr;
    int32_t *d_out_ids = nullptr, *d_act = nullptr, *d_offs = nullptr, *d_rows = nullptr, *d_t2p = nullptr, *d_nact = nullptr;
    uint8_t *d_pslot = nullptr;
    uint32_t *d_wctr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ids, M * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_w, M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_offs, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_rows, M * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pair_rw, M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_t2p, M * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pslot, M * K * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_nact, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wctr, 2 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    uint32_t sentinel[2] = {777u, 888u};
    CHECK_CUDA(cudaMemcpy(d_wctr, sentinel, sizeof(sentinel), cudaMemcpyHostToDevice));

    launch_tgt(
        d_raw, d_bias, ds41::pack::DTYPE_F32, d_rw,
        d_out_ids, d_out_w, d_act, d_offs, d_rows, d_pair_rw,
        d_t2p, d_pslot, d_nact, d_wctr, M, 0, u_cap, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    int32_t nact = 0;
    uint32_t wctr[2] = {1u, 1u};
    std::vector<int32_t> out_ids(M * K), act(E), offs(E + 1), rows(M * K), t2p(M * K);
    std::vector<float> out_w(M * K), prw(M * K);
    std::vector<uint8_t> pslot(M * K);
    CHECK_CUDA(cudaMemcpy(&nact, d_nact, sizeof(nact), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(wctr, d_wctr, sizeof(wctr), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_ids.data(), d_out_ids, out_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_w.data(), d_out_w, out_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(act.data(), d_act, act.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(offs.data(), d_offs, offs.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(rows.data(), d_rows, rows.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(prw.data(), d_pair_rw, prw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(t2p.data(), d_t2p, t2p.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(pslot.data(), d_pslot, pslot.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    if (wctr[0] != 0u || wctr[1] != 0u) { std::fprintf(stderr, "FAIL work_ctr not zeroed\n"); std::exit(2); }
    if (nact < K || nact > u_cap) { std::fprintf(stderr, "FAIL nact=%d outside [%d,%d]\n", nact, K, u_cap); std::exit(2); }
    if (offs[0] != 0 || offs[nact] != M * K || offs[E] != M * K) {
        std::fprintf(stderr, "FAIL offs mismatch: offs[0]=%d offs[nact]=%d offs[E]=%d\n", offs[0], offs[nact], offs[E]);
        std::exit(2);
    }
    std::set<int> act_set;
    for (int i = 0; i < nact; ++i) {
        if (i > 0 && act[i] <= act[i - 1]) { std::fprintf(stderr, "FAIL active_exp not strictly ascending\n"); std::exit(2); }
        act_set.insert(act[i]);
        for (int p = offs[i]; p < offs[i + 1]; ++p) {
            int m = rows[p];
            int s = pslot[p];
            if (m < 0 || m >= M || s < 0 || s >= K) { std::fprintf(stderr, "FAIL bad row/slot\n"); std::exit(2); }
            if (out_ids[m * K + s] != act[i]) { std::fprintf(stderr, "FAIL CSR eid mismatch\n"); std::exit(2); }
            if (t2p[m * K + s] != p) { std::fprintf(stderr, "FAIL tok_to_pairs mismatch\n"); std::exit(2); }
            if (std::fabs(prw[p] - out_w[m * K + s]) > 1e-6f) { std::fprintf(stderr, "FAIL pair_rw mismatch\n"); std::exit(2); }
        }
    }
    for (int m = 0; m < M; ++m) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = out_ids[m * K + k];
            if (!act_set.count(e)) { std::fprintf(stderr, "FAIL eid not in active_exp\n"); std::exit(2); }
            if (k > 0 && e <= out_ids[m * K + k - 1]) { std::fprintf(stderr, "FAIL row eids not ascending\n"); std::exit(2); }
            if (!std::isfinite(out_w[m * K + k]) || out_w[m * K + k] <= 0.0f) {
                std::fprintf(stderr, "FAIL non-positive weight %f\n", out_w[m * K + k]); std::exit(2);
            }
            wsum += out_w[m * K + k];
        }
        // Exact per-row analytic upper bound for biased-ranking / unbiased-norm OEA:
        // k_oea_vote ranks Top-6 by biased score (r_e + b_e) and sums unbiased S6_orig = sum r_e;
        // k_oea_select ranks Top-6 inside the hot set by (r_e + b_e) and sums unbiased S_pick = sum r_e.
        // Evicting expert i for j satisfies r_j + b_j <= r_i + b_i => r_j - r_i <= b_i - b_j <= delta_b,
        // where delta_b = max(h_bias) - min(h_bias). Summing over K=6 gives S_pick <= S6_orig + 6*delta_b,
        // so with alpha = 0.40 half-shrinkage and delta = 6*delta_b / S6_orig:
        //   wsum = 1.5 * S_pick / (alpha*S_pick + (1-alpha)*S6_orig) <= 1.5 * (1 + delta) / (1 + alpha*delta).
        double bias_min = h_bias[0], bias_max = h_bias[0];
        for (int e = 1; e < E; ++e) {
            if (h_bias[e] < bias_min) bias_min = h_bias[e];
            if (h_bias[e] > bias_max) bias_max = h_bias[e];
        }
        const double delta_b = bias_max - bias_min;
        int orig_idx[E];
        for (int e = 0; e < E; ++e) orig_idx[e] = e;
        std::nth_element(orig_idx, orig_idx + K, orig_idx + E, [&](int a, int b) {
            const float ba = h_raw[m * E + a] + h_bias[a];
            const float bb = h_raw[m * E + b] + h_bias[b];
            return (ba != bb) ? (ba > bb) : (a < b);
        });
        double s6_orig_ref = 0.0;
        for (int k = 0; k < K; ++k) s6_orig_ref += static_cast<double>(h_raw[m * E + orig_idx[k]]);
        const double delta = (6.0 * delta_b) / (s6_orig_ref + 1e-20);
        const double alpha_ref = 0.40;
        const double wsum_upper = 1.5 * (1.0 + delta) / (1.0 + alpha_ref * delta) + 1e-4;
        if (static_cast<double>(wsum) > wsum_upper || wsum < 0.2f) {
            std::fprintf(stderr, "FAIL row %d wsum=%f out of range\n", m, wsum); std::exit(2);
        }
    }

    // Time 100 iterations on GB10
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < 10; ++i) {
        launch_tgt(
            d_raw, d_bias, ds41::pack::DTYPE_F32, d_rw,
            d_out_ids, d_out_w, d_act, d_offs, d_rows, d_pair_rw,
            d_t2p, d_pslot, d_nact, d_wctr, M, 0, u_cap, nullptr);
    }
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < 100; ++i) {
        launch_tgt(
            d_raw, d_bias, ds41::pack::DTYPE_F32, d_rw,
            d_out_ids, d_out_w, d_act, d_offs, d_rows, d_pair_rw,
            d_t2p, d_pslot, d_nact, d_wctr, M, 0, u_cap, nullptr);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    std::printf("[PASS] target M=%3d u_cap=%3d u_min=%3d tau=%5.2f -> n_active=%3d latency=%.2f us\n",
                M, u_cap, u_min, tau, nact, ms * 10.0f);
    uint64_t h = 14695981039346656037ULL; // v7 C3: output digest for the static-equivalence check
    auto mix = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    };
    mix(&nact, sizeof(nact));
    mix(out_ids.data(), out_ids.size() * sizeof(int32_t));
    mix(out_w.data(), out_w.size() * sizeof(float));
    mix(act.data(), static_cast<size_t>(nact) * sizeof(int32_t));
    mix(offs.data(), offs.size() * sizeof(int32_t));
    mix(rows.data(), rows.size() * sizeof(int32_t));
    mix(prw.data(), prw.size() * sizeof(float));
    mix(t2p.data(), t2p.size() * sizeof(int32_t));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_raw); cudaFree(d_bias); cudaFree(d_rw); cudaFree(d_out_ids); cudaFree(d_out_w);
    cudaFree(d_act); cudaFree(d_offs); cudaFree(d_rows); cudaFree(d_pair_rw);
    cudaFree(d_t2p); cudaFree(d_pslot); cudaFree(d_nact); cudaFree(d_wctr);
    return h;
}

static void verify_dspark_case(int M, int u_cap) {
    constexpr int E = 128;
    constexpr int K = 3;
    std::vector<float> h_raw(M * E), h_bias(E);
    uint32_t rng = 0xabcdef01u ^ static_cast<uint32_t>(M * 17 + u_cap);
    auto next_f = [&]() { rng = rng * 1664525u + 1013904223u; return static_cast<float>(rng >> 8) / static_cast<float>(1u << 24); };
    for (int e = 0; e < E; ++e) h_bias[e] = (next_f() - 0.5f) * 0.1f;
    for (int i = 0; i < M * E; ++i) h_raw[i] = 0.05f + next_f() * 2.0f;

    float *d_raw, *d_bias, *d_out_w, *d_prw;
    int32_t *d_ids, *d_act, *d_offs, *d_rows, *d_t2p, *d_nact;
    uint8_t *d_ps; uint32_t *d_wc;
    CHECK_CUDA(cudaMalloc(&d_raw, M * E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bias, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, M * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_w, M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_offs, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_rows, M * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_prw, M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_t2p, M * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ps, M * K * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_nact, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wc, 2 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_raw, h_raw.data(), M * E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    ds41::oea_cap::launch_dspark_router_topk3_oea_cap_csr(
        d_raw, d_bias, ds41::pack::DTYPE_F32,
        d_ids, d_out_w, d_act, d_offs, d_rows, d_prw, d_t2p, d_ps, d_nact, d_wc,
        M, E, u_cap, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t nact = 0;
    CHECK_CUDA(cudaMemcpy(&nact, d_nact, sizeof(nact), cudaMemcpyDeviceToHost));
    if (nact < K || nact > u_cap) { std::fprintf(stderr, "FAIL dspark nact=%d\n", nact); std::exit(3); }
    std::printf("[PASS] dspark M=%3d u_cap=%3d -> n_active=%2d\n", M, u_cap, nact);
    cudaFree(d_raw); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_out_w);
    cudaFree(d_act); cudaFree(d_offs); cudaFree(d_rows); cudaFree(d_prw);
    cudaFree(d_t2p); cudaFree(d_ps); cudaFree(d_nact); cudaFree(d_wc);
}

int main() {
    setenv("DS41_OEA_CAP_PROFILE", "reg_u44", 1);
    setenv("DS41_OEA_ALPHA", "0.40", 1);
    setenv("DS41_DRAFT_OEA_CAP", "32", 1);
    ds41::oea_cap::log_startup_banner(0);

    verify_target_case(16, 26);
    verify_target_case(64, 44);
    verify_target_case(160, 44);
    verify_target_case(256, 44);
    verify_target_case(256, 86);
    verify_dspark_case(64, 32);
    verify_dspark_case(160, 32);
    verify_dspark_case(256, 32);

    // Concave Dinkelbach allocator sanity check at C=32
    std::vector<std::vector<float>> surv(32, {0.82f, 0.68f, 0.55f, 0.43f, 0.32f});
    std::vector<int32_t> rem(32, 512);
    auto ks = ds41::oea_cap::allocate_concave_dinkelbach(surv, rem, 5, 256, 0.70, true);
    int tot = 32;
    for (int k : ks) tot += k;
    std::printf("[PASS] concave C32 (lambda=0.70): total_rows=%d (avg K=%.2f)\n", tot, (tot - 32) / 32.0);
    if (tot < 96 || tot > 256) { std::fprintf(stderr, "FAIL concave tot=%d\n", tot); return 4; }
    // ---- v7 C3: adaptive hot set -----------------------------------------------------------------
    {
        std::vector<uint32_t> v(384, 0u);
        auto run = [&](const char* name, int u_min, int u_max, float tau, int expect) {
            uint32_t mask[12]{};
            const uint32_t tq = ds41::oea_cap::tau_to_q16(tau);
            const int got = ds41::oea_cap::debug_hot_adapt(v.data(), u_min, u_max, tq, mask, 0);
            const int ref = ds41::oea_cap::adaptive_u_eff_ref(v.data(), 384, u_min, u_max, tq);
            std::vector<int> order(384);
            for (int e = 0; e < 384; ++e) order[e] = e;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; });
            bool mask_ok = true;
            for (int r = 0; r < 384; ++r) {
                const int e = order[r];
                if ((((mask[e >> 5] >> (e & 31)) & 1u) != 0u) != (r < ref)) mask_ok = false;
            }
            if (got != ref || (expect >= 0 && got != expect) || !mask_ok) {
                std::fprintf(stderr, "FAIL adapt %s: got=%d ref=%d expect=%d mask_ok=%d\n",
                             name, got, ref, expect, int(mask_ok));
                std::exit(6);
            }
            std::printf("[PASS] adapt %-30s u_eff=%3d\n", name, got);
        };
        for (int e = 0; e < 8; ++e) v[e * 41] = 4000u - 100u * static_cast<uint32_t>(e);
        run("concentrated8 tau=1.0", 6, 64, 1.0f, 8);
        run("concentrated8 tau=1.0 umin=24", 24, 64, 1.0f, 24);
        run("concentrated8 tau=0.5", 6, 64, 0.5f, -1);
        std::fill(v.begin(), v.end(), 0u);
        for (int e = 0; e < 256; ++e) v[e] = 100u;
        run("uniform256 tau=0.25", 6, 383, 0.25f, 64);
        run("uniform256 tau=1.0 umax=72", 6, 72, 1.0f, 72);
        run("uniform256 tau=1.0", 6, 383, 1.0f, 256);
        run("umin==umax=52 tau=0.10", 52, 52, 0.10f, 52);
        run("umin==umax=52 tau=1.0", 52, 52, 1.0f, 52);
        for (int e = 0; e < 384; ++e) v[e] = (e % 3 == 0) ? 7u : 0u; // 128 tied experts
        run("ties128 tau=0.5", 6, 383, 0.5f, 64);
        std::fill(v.begin(), v.end(), 0u);
        run("zero votes", 30, 60, 0.9f, 30);

        // Pinned adaptive (u_min == u_max == U, any tau) must be bitwise identical to static k_oea_hot.
        const int cases[3][2] = {{64, 44}, {192, 57}, {256, 102}};
        for (const auto& cs : cases) {
            const uint64_t hs = verify_target_case(cs[0], cs[1]);
            const uint64_t hp = verify_target_case(cs[0], cs[1], cs[1], 0.0f);
            if (hs != hp) { std::fprintf(stderr, "FAIL static-equivalence M=%d U=%d\n", cs[0], cs[1]); return 7; }
            std::printf("[PASS] static-equivalence M=%3d U=%3d digest=%016llx\n",
                        cs[0], cs[1], static_cast<unsigned long long>(hs));
        }
        verify_target_case(256, 102, 40, 0.60f);
        verify_target_case(192, 57, 46, 0.60f);
        verify_target_case(64, 57, 46, 1.0f);
        verify_target_case(16, 57, 46, 0.30f);
    }
    std::printf("ALL OEA_CAP GPU & ALLOCATOR TESTS PASSED!\n");
    return 0;
}
