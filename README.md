# ds41-fast v7.1: DeepSeek-V4.1-Flash on a 4x DGX Spark switchless ring

`ds41-fast v7.1` is a patch set for [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) that serves DeepSeek-V4.1-Flash across four NVIDIA DGX Spark (GB10, `sm_121a`) nodes. The nodes are cabled as a switchless dual-rail ConnectX-7 RoCEv2 ring, using [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet`) as the transport.

It ships two arms from one binary:

- **Lossless (default):** exact expert routing with no capping. It is the KL reference (`0.000000`) in the table below.
- **Turbo (opt-in by env flags):** caps the routed-expert union in multi-row decode steps for higher multi-stream throughput. It is lossy there, with KL measured below. Single-stream (C1) warm outputs match Lossless (`7/7` hash parity in the published suite).

| Component | Version |
| --- | --- |
| Upstream base | `knapcio/ds41-fast` `7f86bde4d4106ec057ce978b172d81ee25f5d32c` (`v0.7.9` line) |
| Transport | `christopherowen/dgx-spark-networking` `435fbe96f8707efa9ff0fa8c89f87ace888d992d` (`v0.9.3`) |
| Patch | [`patches/ds41-fast-v7-upstream-7f86bde4.diff`](patches/ds41-fast-v7-upstream-7f86bde4.diff) (52 files: 45 modified, 7 added) |

## What v7.1 adds over upstream v0.7.9

1. **Adaptive mass-coverage OEA cap and Turbo mode.** The OEA cap limits the union of routed experts that a multi-row decode step activates.
   - The per-step adaptive hot set (`k_oea_hot_adapt`: 0 spills, 48 regs, `+70 ns`) picks, per layer, the smallest expert set that covers a target share of router vote mass (`DS41_OEA_TAU_MASS`). That set is clamped to `[U_min, U_max]` (`DS41_OEA_U_MIN=x0.35`, `DS41_OEA_U_MAX=x1.35`, fitted on `val32`).
   - On `M=256` full-vocab float64 KL (`129,280` vocab), `cal32` mean KL is `0.086424` (`ci95 +-0.016280`, `top1 91.50%`) and `val32` mean KL is `0.060948` (`ci95 +-0.009381`, `top1 93.55%`). Against the earlier v6 static profile (`val32 0.058673`, `cal32 0.099415`), `cal32` mean KL drops `-0.0130` (within `cal32` `ci95 +-0.01628`) while `val32` mean KL rises `+0.0023`.
   - Turbo also enables a BF16 round-1 ReduceScatter, a DSpark draft expert cap, and a concave multi-stream row allocator.
2. **C5 decode cliff fixes for `M=129..256`** (`DS41_V7_M256_CLIFF_FIX=1`). All four preserve exact outputs and add `0 B` of VRAM:
   - `F1`: decode steps skip prefill's `13 MiB` persisting-L2 pre-arm. At `M=176`: `attn_kv_idx_flash` `-5.91 ms/step`, `routed_moe` `-1.49 ms/step`.
   - `F2`: 64-row chunked certified INT8 LM head up to `M=256`. At `M=176`: `lm_head` `-1.71 ms/step`.
   - `F3`: `M_INNER` grid transpose on the DSpark INT8 head for draft rows `> 128`. `dspark_head` `-0.40 ms/step`.
   - `F4`: caps `DS41_MHC_SIDE_STREAM` to `M <= 16` (`DS41_MHC_SIDE_STREAM_MAX_M=16`), keeping the C1 win while removing C8..C64 DRAM contention.
3. **Wide-Copy `K=63` and the OpenAI `prediction` API.**
   - The copy drafter goes up to 63 draft tokens (`M=64`) per step (`DS41_COPY_MAX=63`).
   - `ds41-serve` accepts `prediction: {"type":"content","content":"..."}` on chat completions, seeding the copy drafter through `ds41_engine_set_prediction` (capped at 65,536 tokens). It is opt-in per request and only drafts, so greedy outputs match (`3/3`) and seeded stochastic outputs match (`1/1`), with invalid inputs returning HTTP `400`.
4. **Fused GLP-27 folding in Mode-4 ping-pong prefill** (`DS41_PREFILL_GLP_PP=1`, `DS41_PREFILL_GLP_FUSED_FOLD=1`). The FFN post-update and the next layer's GLP entry fold run as one launch. Balanced prefill chunking (`DS41_PREFILL_BALANCED_CHUNKS=1`) runs a long prompt as near-equal chunks (outputs are not bitwise identical to unbalanced chunking).
5. **Balanced-v2 Engram sharding.** Engram tables are repacked into `DS41ENG2` (`2+2+2` heads per rank, `55.9%` symmetric cache hit across all 4 ranks). The repacker and byte-exact verifier is [`tools/engram_v2_repack.cpp`](tools/engram_v2_repack.cpp).
6. **Production serving compatibility (`v7.1`).**
   - **API key authentication (`--api-key-file` / `--api-key`):** protects `/v1/*` and `/metrics` with constant-time Bearer (case-insensitive scheme per RFC 7235, plus Anthropic `x-api-key` on `/v1/messages`) checked on the request headers before reading request bodies, with a 64 KiB cap on `--api-key-file`, while keeping `GET /health` unauthenticated.
   - **Dual served model IDs from one process:** `--steered-model-name` (GLP-27 steered) and `--stock-model-name` (stock unsteered) share one loaded model with per-request GLP masks and isolated prefix-cache namespaces.
   - **Target-distribution sampling, penalties, and logprobs:** nucleus `top_p < 1.0` and `top_k` sampling at `temperature > 0`, `presence_penalty`, and target-distribution `logprobs` / `top_logprobs` (logsumexp normalized in FP64 on verified target logits, returned as FP32; never drafter logits; runs on a `K=0` exact sub-step so non-exact requests stay on the standard fast path).
   - **Extended client parameters:** `reasoning_effort` read from both top-level and `chat_template_kwargs` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`, or integer `0..=100`) and `max_tokens` up to `65,536`.
   - **Analytic OEA GPU self-test bound:** `tests/test_oea_cap_gpu.cu` validates the exact per-row analytic upper bound `1.5 * (1 + delta) / (1 + alpha * delta)` (with `1e-4` FP32 tolerance) under biased router ranking with unbiased weight normalization.

The patch also includes:

- An offline, dev-only full-vocabulary KL harness (`DS41_KL_EVAL_LIST`), with bounds, header, payload-alignment, and write-error validation.
- Startup digest agreement covering the wide-copy `K` and the OEA configuration, so ranks with mismatched builds refuse to start.

## Benchmarks

Every number below comes directly from [`results/v7_benchmarks_summary.json`](results/v7_benchmarks_summary.json), measured on 4x DGX Spark at `-lgc 0,2200` with `packet_seq_err_abs_delta=0`.

- **v6 Turbo (same-session reference)** is `v6_turbo_reference` in `results/v7_benchmarks_summary.json`.
- **Benchmarked env configuration:** GLP-27 (`alpha=0.65`), native vision (`1/1`), Anthropic `/v1/messages`, 1M context (`DS41_KV_TOKENS=8388608`, or `16777216` for 65,536-token headroom), and `DS41_PREFIX_PARK=1`.
- Percentages in the table are relative to `v6_turbo_reference` in the same JSON file.

| Track | Metric | v6 Turbo (JSON ref) | **v7 Lossless Default** | **v7 Turbo** | Notes / Parity (from JSON) |
| --- | --- | ---: | ---: | ---: | --- |
| Prefill (`shootout`) | `10.7K / 42.5K / 85.1K` | - | **`11,100.4 / 13,504.4 / 14,236.3 tok/s`** | **`11,107.2 / 13,535.2 / 14,217.8 tok/s`** | Needle pass/total: Lossless `1/1, 1/1, 0/1`; Turbo `1/1, 0/1, 1/1`; sanity substring `1/2` both |
| Prefill (`ab_cold_prefill` mean) | `10.7K / 85.1K` | `10,369.7 / 14,081.9` | **`10,349.1 / 14,077.3 tok/s`** | **`10,367.8 / 14,079.2 tok/s`** | Needle pass/total: v6 `1/2, 1/2`; Lossless `1/2, 1/2`; Turbo `1/2, 2/2` |
| Cached 23.4K Prefix-Park (`ab_cached`) | Warm TTFT mean | `20.55 ms` | **`23.78 ms`** (shootout `24.58 ms`, `74.52x`) | **`21.92 ms`** (shootout `24.23 ms`, `75.88x`) | `hash_match 2/2` on all three |
| C1 Decode (`c1_warm_decode_tps`) | `math_482 / prose_512 / code_512` | `104.38 / 65.68 / 90.23` | **`109.01 / 68.59 / 93.52 tok/s`** | **`108.99 / 68.61 / 93.10 tok/s`** | `c1_repeat_hash_match 7/7`, `c1_warm_hash_match_vs_v6_turbo 7/7` |
| C1 Decode (`c1_warm_decode_tps`) | `code_1536 / struct_512 / code_lru` | `109.52 / 88.24 / 134.69` | **`112.81 / 91.15 / 137.97 tok/s`** | **`112.68 / 91.68 / 137.98 tok/s`** | `+2.4%..+3.9%` over v6 ref |
| C1 Wide-Copy Edit (`K=63`) | `c1_edit` (`K=63`, no pred) | `289.96` (`K=31`) | **`334.83 tok/s`** (`+15.5%`) | **`334.14 tok/s`** (`+15.2%`) | `prediction`: greedy `3/3`, seeded `1/1`, invalid HTTP `400` |
| Multi-stream (`bench_steady 1024`) | `C8` steady (e2e) | `302.13 (279.05)` | `212.40 (202.75)` | **`411.87 (369.92)`** (`+36.3%` steady) | `50.54 tok/s/user` median |
| Multi-stream (`bench_steady 1024`) | `C16` steady (e2e) | `457.04 (419.11)` | `293.46 (275.98)` | **`537.61 (500.81)`** (`+17.6%` steady) | `33.66 tok/s/user` median |
| Multi-stream (`bench_steady 1024`) | `C32` steady (e2e) | `700.26 (621.65)` | `361.72 (344.42)` | **`788.97 (697.93)`** (`+12.7%` steady) | `23.60 tok/s/user` median |
| Multi-stream (`bench_steady 1024`) | `C64` steady (e2e) | `1,003.05 (908.76)` | - | **`1,103.01 (1,002.35)`** (`+10.0%` steady) | `16.91 tok/s/user` median |
| Quality & KL (`129,280`-vocab f64) | `val32` / `cal32` (`M=256`) | - | `0.000000` (reference) | **`0.060948 / 0.086424`** (`ci95 +-0.0094 / +-0.0163`) | `top1 93.55% / 91.50%`, `gate32 32/32` @ `644.89 tok/s` |
| Multi-batch KL (`cal32` split) | `M=32 / 64 / 128` | - | `0.000000` (reference) | **`0.022550 / 0.018349 / 0.044404`** (`ci95 +-0.0115 / +-0.0057 / +-0.0123`) | `top1 98.44% / 98.05% / 94.92%` |

## Runtime flags

**Shared v7 flags (Lossless default arm, enabled by `scripts/launch_ds41.example.sh --arm lossless`):**

```bash
-e DS41_V7_M256_CLIFF_FIX=1 -e DS41_PREFILL_GLP_PP=1 -e DS41_PREFILL_GLP_FUSED_FOLD=1 \
-e DS41_PREFILL_BALANCED_CHUNKS=1 -e DS41_C1_GREEDY_FLOOR_MS=29.2 -e DS41_C1_GREEDY_SLOPE_MS=2.4 \
-e DS41_COPY_MAX=63 -e DS41_LPT_SPLIT_SHARED_OVERLAP=0 -e DS41_ENGRAM_DRAFT_PREFETCH_L14=1
```

**Turbo arm (`scripts/launch_ds41.example.sh --arm turbo`) adds:**

```bash
-e DS41_OEA_CAP_PROFILE=reg_u52 -e DS41_OEA_VMODE=3 -e DS41_OEA_K0=2 -e DS41_OEA_ALPHA=0.40 \
-e DS41_OEA_SURV_BETA=0.0 -e DS41_TURBO_BF16_RS=1 -e DS41_DRAFT_OEA_CAP=32 \
-e DS41_TURBO_CONCAVE=46,0.90,64,0.28,128,0.28,256 -e DS41_OEA_U_MIN=x0.35 -e DS41_OEA_U_MAX=x1.35 \
-e DS41_OEA_TAU_MASS=0.8602,0.6919,0.7914,0.7975,0.8631,0.8548,0.8675,0.8443,0.8494,0.8761,0.9259,0.8342,0.8468,0.8444,0.6447,0.6713,0.7592,0.7600,0.8203,0.8544,0.7904,0.7679,0.8242,0.7803,0.8726,0.9380,0.9397,0.8613,0.8726,0.8393,0.8926,0.9390,0.8817,0.8149,0.7962,0.7942,0.8998,0.9211,0.9500,0.9460
```

`DS41_OEA_TAU_MASS` holds one coverage target per layer (40 values). `tools/calibrate_concave_v7.py` does two fits:

- `DS41_TURBO_CONCAVE`, from measured decode step times.
- `DS41_OEA_TAU_MASS` lists, from `DS41_OEA_ADAPT_STATS=1` logs (default `--u-min x0.35`, `--u-max x1.35`).

## Build

Prerequisites:

- 4x DGX Spark (GB10) with CUDA 13 and `libibverbs`.
- A switchless RoCEv2 ring (see `nodes-ring4.example.json`).
- Docker, for the Rust frontend build.

```bash
# 1. Upstream source at the exact base commit, then the v7.1 patch
git clone https://github.com/knapcio/ds41-fast.git ds41-fast-v7
git -C ds41-fast-v7 checkout 7f86bde4d4106ec057ce978b172d81ee25f5d32c
git -C ds41-fast-v7 apply --check "$PWD/spark-ds41-v7-public/patches/ds41-fast-v7-upstream-7f86bde4.diff"
git -C ds41-fast-v7 apply "$PWD/spark-ds41-v7-public/patches/ds41-fast-v7-upstream-7f86bde4.diff"

# 2. sparknet transport at the tested commit (Apache-2.0, not redistributed here)
git clone https://github.com/christopherowen/dgx-spark-networking.git
git -C dgx-spark-networking checkout 435fbe96f8707efa9ff0fa8c89f87ace888d992d
export SPARKNET_DIR="$PWD/dgx-spark-networking"

# 3. Engine library (build/libds41_fast.so) and mock library
cd ds41-fast-v7
make -j16 lib-cuda SPARKNET_DIR="$SPARKNET_DIR"
make build/libds41_mock.so

# 4. ds41-serve frontend (front/target/release/ds41-serve)
# Pin rust:1-slim-bookworm by digest in production CI environments.
# Four upstream tests assert pre-v7.1 restrictions that v7.1 intentionally lifts:
#   - openai_sampling_and_truncated_thinking_match_across_transports (expects 400 on top_p<1 at T>0)
#   - test_pass44b_anthropic_parity_and_thinking_blocks (expects 400 on top_p<1 at T>0)
#   - test_pass5c_top_p_top_k_rejection_and_prometheus_metrics (expects 400 on top_p<1 at T>0)
#   - test_pass44c_review_fixes (expects max_tokens=64000 clamped to 32768)
# All 10 new v7.1 tests (8 gate2::* + logprobs_reordered_by_end_early + test_v7_prediction_parse)
# and all other upstream tests pass.
docker run --rm -u "$(id -u):$(id -g)" -e CARGO_HOME=/tmp/cargo \
  -v "$PWD:/src" -w /src/front rust:1-slim-bookworm \
  bash -c "cargo test gate2 && cargo test logprobs_reordered_by_end_early && cargo test test_v7_prediction_parse && cargo build --release"
```

Do not use `--split-compile` with `nvcc 13.0.88`.

The OEA cap GPU self-test is a standalone binary with no Makefile target. Build it on a GB10 node after `make lib-cuda`:

```bash
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
  tests/test_oea_cap_gpu.cu build/ds41_oea_cap.o -o build/test_oea_cap_gpu && ./build/test_oea_cap_gpu
```

## Run

[`scripts/launch_ds41.example.sh`](scripts/launch_ds41.example.sh) starts all four ranks in parallel with `--arm lossless` (default) or `--arm turbo`. All endpoints come from env vars or flags (`HOSTS`, `RING_PEERS`, `MODEL_DIR`, `DS41_RUN_DIR`, `VERBS`, `GLP_PATH`, `API_KEY_FILE`). Run `--dry-run` first to print the commands without executing them.

- `DS41_RUN_DIR` holds `ds41-serve`, `libds41_fast.so` and your ring map as `nodes-ring4.local.json`.
- Pass `--api-key-file /path/to/keyfile` (mounted read-only into rank 0) instead of passing `--api-key` on the command line so secrets stay out of `ps` and container metadata.
- Start the ring map from [`nodes-ring4.example.json`](nodes-ring4.example.json). It is an example 4-node switchless layout: ranks `rank0..rank3`, two ConnectX-7 devices per cable, and example point-to-point subnets `10.40.x.0/24` and `10.41.x.0/24`. Replace the names, device names and subnets with your own cabling. Check it before use with `python3 -m sparknet.cli topology validate nodes-ring4.local.json --transport oneshot-ring4`, run in the `sparknet` checkout.
- `*.local.json` is git-ignored, so host-specific maps stay out of the repository.

## Repository layout

| Path | Contents |
| --- | --- |
| `patches/ds41-fast-v7-upstream-7f86bde4.diff` | The v7.1 patch against upstream `7f86bde4` |
| `patches/UPSTREAM_BASE.txt` | Exact upstream and `sparknet` commits |
| `ds41_turbo_src/` | Copies of the three OEA cap files the patch adds (`ds41_oea_cap.h`, `ds41_oea_cap.cu`, `test_oea_cap_gpu.cu`), for reading without applying the patch |
| `tools/` | Turbo allocator calibration (`calibrate_concave_v7.py`) and the balanced-v2 Engram repacker (`engram_v2_repack.cpp`) |
| `benchmarks/` | Steady-state, shootout, prefill A/B, KL comparison, gate32 and smoke-test clients |
| `scripts/launch_ds41.example.sh` | Parameterized 4-rank example launcher (`--arm lossless|turbo`, `--api-key-file`) |
| `scripts/verify_public_release.py` | Offline release hygiene gate (supports optional git-ignored `release-denylist.local.json`) |
| `results/v7_benchmarks_summary.json` | Aggregate benchmark and KL numbers |
| `nodes-ring4.example.json` | Example switchless ring map |
| `LICENSE`, `NOTICE`, `LICENSES/` | Licensing and third-party attribution |

## Attribution and prerequisites

- **ds41-fast** by its contributors ([`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)), MIT. The patch modifies and extends it. Its license is kept verbatim in [`LICENSES/ds41-fast-MIT.txt`](LICENSES/ds41-fast-MIT.txt).
- **dgx-spark-networking** ([`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)), Apache-2.0. An external build dependency (`SPARKNET_DIR`), not redistributed here.
- **Not included:** DeepSeek-V4.1-Flash model weights (packed for ds41-fast) and the optional GLP steering vectors. Obtain them from their publishers under their own terms.

See [`NOTICE`](NOTICE) for details. Our additions are MIT-licensed ([`LICENSE`](LICENSE)).
