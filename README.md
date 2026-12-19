<p align="center">
  <img src="docs/hero-overview-copper.svg" alt="Agentic Labs — SparkFlash (DeepSeek-V4.1-Flash on 4x NVIDIA DGX Spark)" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Agentic%20Labs-SparkFlash-d89659?style=flat-square&labelColor=140f0c" alt="Agentic Labs SparkFlash" />
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214-dfa874?style=flat-square&labelColor=140f0c" alt="DeepSeek-V4.1-Flash-1214" />
  <img src="https://img.shields.io/badge/hardware-4%C3%97%20DGX%20Spark%20(GB10%20sm__121a)-c89566?style=flat-square&labelColor=140f0c" alt="4x DGX Spark GB10" />
  <img src="https://img.shields.io/badge/fabric-200GbE%20Switchless%20RoCEv2-b86f38?style=flat-square&labelColor=140f0c" alt="200GbE Switchless RoCEv2" />
  <img src="https://img.shields.io/badge/context-1M%20Tokens-dfa874?style=flat-square&labelColor=140f0c" alt="1M Context" />
  <img src="https://img.shields.io/badge/license-MIT-d89659?style=flat-square&labelColor=140f0c" alt="MIT License" />
</p>

<p align="center">
  <a href="#verified-4-dgx-spark-performance">Performance</a> ·
  <a href="#sm121-architecture--key-optimizations">Architecture</a> ·
  <a href="#quick-start-4-dgx-spark">Quick Start</a> ·
  <a href="#api--client-examples">API &amp; Claude Code</a> ·
  <a href="#runtime-flags--calibration">Runtime Flags</a> ·
  <a href="#attribution-and-prerequisites">Attribution</a>
</p>

---

# SparkFlash

**DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (GB10, `sm_121a`) — 1,103 tok/s at C64, 334.8 tok/s wide-copy C1, 21.9 ms warm TTFT, zero switch required.**

**SparkFlash** is Agentic Labs’ high-throughput inference stack, calibration suite, and hardened production serving layer for **DeepSeek-V4.1-Flash** on 4× NVIDIA DGX Spark — built on [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (`v0.7.9`) and [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet v0.9.3`).

- **Native weights, zero requantization.** Serves DeepSeek's original FP8/FP4/BF16 checkpoint packed directly for `sm_121a`, with balanced-v2 `DS41ENG2` Engram sharding (`55.9%` symmetric cache hit across all 4 ranks).
- **Lossless by default, Turbo on demand.** One binary serves both arms: **Lossless** (exact routing, `0.000000` KL reference) and opt-in **Turbo** (per-step adaptive mass-coverage OEA + BF16 ReduceScatter + concave row allocator), with `0-ULP` C1 parity (`7/7` hash match) across both arms.
- **Production-ready OpenAI & Anthropic serving.** Pre-body constant-time API key auth (`--api-key-file`), dual steered (GLP-27) + stock model IDs from one process with isolated prefix caches, target-distribution `top_p` / `top_k` / `presence_penalty` / `logprobs`, `reasoning_effort` (`0..=100`), `max_tokens` up to `65,536`, native vision, and OpenAI `prediction` API.

> [!NOTE]
> **Hardware & Scope:** Engineered and validated for **4× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified memory per node)** wired as a switchless 4-node dual-rail 200 GbE ConnectX-7 RoCEv2 ring (`ring4`, `TC=106`, `SPARKNET_ROCE_HOST_WAKE=0`). All aggregate benchmarks below come verbatim from [`results/v7_benchmarks_summary.json`](results/v7_benchmarks_summary.json) at `-lgc 0,2200` with `packet_seq_err_abs_delta=0`.

| Specification | **SparkFlash** |
| --- | --- |
| **Upstream Base** | `knapcio/ds41-fast` `7f86bde4d4106ec057ce978b172d81ee25f5d32c` (`v0.7.9` line, MIT) |
| **Transport** | `christopherowen/dgx-spark-networking` `435fbe96f8707efa9ff0fa8c89f87ace888d992d` (`v0.9.3`, Apache-2.0) |
| **Unified Patch** | [`patches/ds41-fast-v7-upstream-7f86bde4.diff`](patches/ds41-fast-v7-upstream-7f86bde4.diff) (52 files: 45 modified, 7 added) |
| **Context & KV Pool** | Up to **1,048,576 (1M)** tokens/request · 64 concurrent slots · `8M–16M` packed KV pool (`DS41_KV_TOKENS`) |
| **APIs & Features** | OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `prediction`, Vision, dual GLP-27 / stock model IDs, `--api-key-file` auth |

---

## Verified 4× DGX Spark Performance

<p align="center">
  <img src="docs/benchmarks-4x-spark-copper.svg" alt="Agentic Labs — Same-Harness Comparison vs Top 4x DGX Spark Recipes" width="100%" />
</p>

Every number in the tables below comes verbatim from [`results/v7_benchmarks_summary.json`](results/v7_benchmarks_summary.json), measured on the **identical 4× DGX Spark (GB10, `sm_121a`) switchless dual-rail ConnectX-7 RoCEv2 ring** at `-lgc 0,2200` using [`benchmarks/bench_shootout.py`](benchmarks/bench_shootout.py) and [`benchmarks/bench_steady.py`](benchmarks/bench_steady.py).

- **Benchmarked **SparkFlash** configuration:** GLP-27 (`alpha=0.65`), native vision (`1/1`), Anthropic `/v1/messages`, 1M context (`DS41_KV_TOKENS=8388608`, or `16777216` for `65,536`-token concurrency headroom), `DS41_PREFIX_PARK=1`, and `TC=106` (`packet_seq_err_abs_delta=0`).

### Head-to-Head vs Top Public 4× DGX Spark Recipes (Same Hardware & Harness)

| Public Recipe (Tested Version) | Mode | C1 `T0 / T1` | C16 E2E | **C32 E2E** | C32 `p95` TTFT | **C64 E2E** | **85.1K Prefill** | Warm 23.4K TTFT | RoCE PSE Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **[**SparkFlash**](.) (Turbo)** | Opt-in OEA | `83.5 / 85.8` | **`486.9`** | **`690.2`** | **`1,166 ms`** | **`985.6`** (`1,103` steady) | **`14,217.8`** | **`24.2 ms`** (`21.9` AB) | **`0`** |
| **[**SparkFlash**](.) (Lossless)** | Default (`0` KL) | **`85.1 / 81.9`** | `281.0` | `347.1` | `1,518 ms` | — | **`14,236.3`** | `24.6 ms` (`23.8` AB) | **`0`** |
| [`pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (`climb1214 E22`) | OEA | `86.2 / 83.3` | `330.5` | `476.4` | `5,666 ms` | — | `8,959.1` | `35.5 ms` | `0` |
| [`spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (`vLLM 1126`) | Lossless | `85.8 / 72.6` | `258.2` | `386.1` | `1,780 ms` | — | `7,276.1` | `344.4 ms` | `101` |
| [`ds41-fast`](https://github.com/knapcio/ds41-fast) (`v0.7.7`, upstream) | Lossless | `76.8 / 75.7` | `267.0` | `307.9` | `1,593 ms` | `412.6` | `12,962.8` | `18.7 ms` | `0` |
| [`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (`v1.5.2`, `OEA=4,12,9`) | OEA | `79.5 / 76.4` | `205.7` | `190.8` | `9,453 ms` | — | `8,750.1` | `63.6 ms` | `209` |

> **Fair-comparison notes:** All recipes were benchmarked with identical prompts via `benchmarks/bench_shootout.py` (`384`-tok multi-stream batches, `10.7K / 42.5K / 85.1K` cold prefill, `23.4K` warm cached TTFT) on the same 4× DGX Spark ring. **SparkFlash** Turbo is **`1.79×`** `spark-ds41f` and **`1.45×`** `pico-dgx-ds4` at C32 E2E (with **`4.9×`** lower C32 p95 TTFT than `pico-dgx-ds4` because `ds41-fast` batches prefills instead of serializing them), **`2.39×`** upstream `ds41-fast` at C64 E2E, and **`1.96×`** `spark-ds41f` on 85.1K cold prefill.

### Sustained Multi-Stream Decode (`bench_steady`, 1,024 tokens/stream)

| Concurrency | `ds41-fast v0.7.7` (Upstream) | `pico-dgx-ds4` (`E22` OEA) | **SparkFlash Lossless** | **SparkFlash Turbo** | Turbo Per-Stream Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| **C8** steady (agg e2e) | — | — | `212.40` (`202.75`) | **`411.87`** (`369.92`) | `50.54 tok/s/user` |
| **C16** steady (agg e2e) | `257.26` (`253.68`) | `410.19` (`365.69`) | `293.46` (`275.98`) | **`537.61`** (`500.81`) | `33.66 tok/s/user` |
| **C32** steady (agg e2e) | `305.29` (`302.02`) | `639.11` (`536.88`) | `361.72` (`344.42`) | **`788.97`** (`697.93`) | `23.60 tok/s/user` |
| **C64** steady (agg e2e) | — | — | — | **`1,103.01`** (`1,002.35`) | `16.91 tok/s/user` |

### Single-Stream Decode (`0-ULP` Exact), Prefill & Prefix Caching

| Workload | Metric | **SparkFlash Lossless** | **SparkFlash Turbo** | Parity / Notes (from JSON) |
| --- | --- | ---: | ---: | --- |
| **C1 Decode (`0-ULP`)** | `math_482 / prose_512 / code_512` | **`109.01 / 68.59 / 93.52 tok/s`** | **`108.99 / 68.61 / 93.10 tok/s`** | `c1_repeat_hash_match 7/7` both arms |
| **C1 Decode (`0-ULP`)** | `code_1536 / struct_512 / code_lru` | **`112.81 / 91.15 / 137.97 tok/s`** | **`112.68 / 91.68 / 137.98 tok/s`** | Identical `0-ULP` C1 outputs across both arms |
| **C1 Wide-Copy (`K=63`)** | `c1_edit` (`K=63`, no pred) | **`334.83 tok/s`** | **`334.14 tok/s`** | `prediction`: greedy `3/3`, seeded `1/1`, invalid HTTP `400` |
| **Cached 23.4K Prefix** | Warm TTFT (`ab_cached` mean) | **`23.78 ms`** (shootout `24.58 ms`, `74.52×`) | **`21.92 ms`** (shootout `24.23 ms`, `75.88×`) | `hash_match 2/2` on both arms |
| **Prefill (`shootout`)** | `10.7K / 42.5K / 85.1K` | **`11,100.4 / 13,504.4 / 14,236.3 tok/s`** | **`11,107.2 / 13,535.2 / 14,217.8 tok/s`** | Needle pass/total: Lossless `1/1, 1/1, 0/1`; Turbo `1/1, 0/1, 1/1`; sanity substring `1/2` both |
| **Prefill (`ab_cold` mean)** | `10.7K / 85.1K` | **`10,349.1 / 14,077.3 tok/s`** | **`10,367.8 / 14,079.2 tok/s`** | Needle pass/total: Lossless `1/2, 1/2`; Turbo `1/2, 2/2` |

### Quality & Direct Full-Vocab (`129,280`) Float64 KL Transparency

Turbo mode is intentionally opt-in and lossy on multi-row decode steps (`M >= 9`). We publish full-vocabulary (`129,280`) float64 KL divergence against the exact Lossless arm with 95% confidence intervals (`ci95`) and `top1` agreement — including where metrics are within noise:

| Split & Batch | Rows | Mean KL (Turbo vs Lossless) | `ci95` Half-Width | Median KL | `top1` Agreement | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`val32` (`M=256`)** | `1,024` | **`0.060948`** | `±0.009381` | `0.004379` | **`93.55%`** | `gate32`: **32/32** @ `644.89 tok/s` |
| **`cal32` (`M=256`)** | `1,024` | **`0.086424`** | `±0.016280` | `0.005592` | **`91.50%`** | `0` RoCE packet sequence errors |
| **`cal32` (`M=32`)** | `128` | **`0.022550`** | `±0.011507` | `0.000088` | **`98.44%`** | — |
| **`cal32` (`M=64`)** | `256` | **`0.018349`** | `±0.005696` | `0.000179` | **`98.05%`** | — |
| **`cal32` (`M=128`)** | `512` | **`0.044404`** | `±0.012288` | `0.001093` | **`94.92%`** | — |

> Against the earlier v6 static profile (`val32 0.058673`, `cal32 0.099415`), adaptive OEA lowers `cal32` mean KL by `-0.0130` (within `cal32`'s `ci95 ±0.01628`) while `val32` mean KL rises `+0.0023`. If you require `0.000000` KL at all concurrencies, run the default `--arm lossless`.

---

## SM121 Architecture & Key Optimizations

<p align="center">
  <img src="docs/architecture-4x-spark-copper.svg" alt="Agentic Labs — SparkFlash SM121 Architecture and 4x DGX Spark Switchless Ring" width="100%" />
</p>

1. **Adaptive Mass-Coverage OEA Cap (`k_oea_hot_adapt`):** Per-step dynamic hot-expert union (`0` spills, `48` regs, `+70 ns`) picking the smallest expert set per layer that covers target router vote mass (`DS41_OEA_TAU_MASS`), clamped to `[x0.35, x1.35]` (`val32`-fitted). Paired with a BF16 round-1 ReduceScatter, DSpark draft expert cap, and concave multi-stream row allocator (`tools/calibrate_concave_v7.py`).
2. **C5 `M=129..256` Decode Cliff Fixes (`DS41_V7_M256_CLIFF_FIX=1`, `0 B` VRAM):**
   - **`F1`:** Skip prefill's `13 MiB` persisting-L2 pre-arm on decode steps (`M=176`: `attn_kv_idx_flash -5.91 ms/step`, `routed_moe -1.49 ms/step`).
   - **`F2`:** 64-row chunked certified INT8 LM head up to `M=256` (`M=176`: `lm_head -1.71 ms/step`).
   - **`F3`:** `M_INNER` grid transpose on the DSpark INT8 head for draft rows `> 128` (`dspark_head -0.40 ms/step`).
   - **`F4`:** Cap `DS41_MHC_SIDE_STREAM` to `M <= 16` (`DS41_MHC_SIDE_STREAM_MAX_M=16`), keeping the C1 gain while removing C8..C64 DRAM contention.
3. **Wide-Copy `K=63` + OpenAI `prediction` API:** Extends the copy drafter to 63 tokens/step (`M=64`, `DS41_COPY_MAX=63`) and adds opt-in `prediction: {"type":"content","content":"..."}` seeding via `ds41_engine_set_prediction` (capped at `65,536` tokens; strictly drafting, preserving `0-ULP` greedy parity).
4. **Fused GLP-27 Ping-Pong Prefill & Balanced Chunking:** Fuses FFN post-update with next-layer GLP entry fold into one launch (`DS41_PREFILL_GLP_PP=1`, `DS41_PREFILL_GLP_FUSED_FOLD=1`), and runs long prefills as near-equal balanced chunks (`DS41_PREFILL_BALANCED_CHUNKS=1`; not bitwise identical to unbalanced chunking).
5. **Balanced-v2 Engram Sharding (`DS41ENG2`):** Repacks Engram tables into `2+2+2` heads/rank (`55.9%` symmetric cache hit across all 4 ranks) using [`tools/engram_v2_repack.cpp`](tools/engram_v2_repack.cpp) with built-in byte-exact verification.
6. **Production Serving Compatibility (GLP-27, Vision, Anthropic):**
   - **Pre-body Auth & DoS Guards:** Constant-time Bearer (RFC 7235 case-insensitive) and Anthropic `x-api-key` validation checked on request headers before buffering bodies, 64 KiB header & `--api-key-file` caps, `GET /health` unauthenticated with body rejection.
   - **Dual Model IDs from One Process:** `--steered-model-name` (GLP-27 steered) and `--stock-model-name` (stock unsteered) share one loaded model via per-request GLP masks and isolated prefix-cache namespaces.
   - **Mixed stock and steered requests.** Rebuild all four ranks from the same patch. Earlier builds could fault when the GLP mask and Engram fetch used the shared host transport in different orders. The patch completes the mask exchange first. Run [the concurrent regression test](benchmarks/test_mixed_glp.py) on an isolated server bound to loopback port 18888 with both model IDs enabled. Pass the server key path with `--key-file`. The test exercises streaming and engine health. It does not measure output parity.
   - **Target-Distribution Sampling & Logprobs:** Real nucleus `top_p < 1.0`, `top_k`, `presence_penalty`, and verified target-logit `logprobs` / `top_logprobs` (FP64 logsumexp normalized, returned as FP32; never drafter logits; emitted-token order preserved across `end_early` and partial drains; runs on a `K=0` exact sub-step with zero fast-path overhead).
   - **Extended Parameters & Analytic Self-Test:** `reasoning_effort` from top-level and `chat_template_kwargs` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`, or integer `0..=100`), `max_tokens` up to `65,536`, exact per-row analytic OEA bound in `tests/test_oea_cap_gpu.cu`, hardened offline KL harness (`DS41_KL_EVAL_LIST`), and startup digest agreement across all 4 ranks.

---

## Quick Start (4× DGX Spark)

### Prerequisites
- **4× NVIDIA DGX Spark (GB10, `sm_121a`)** with CUDA 13 (`13.0.88`), `libibverbs`, and Docker.
- **4× QSFP56 DAC cables** forming a closed point-to-point ConnectX-7 200 GbE ring (`ring4`, no switch required).
- **Packed model weights** (`rank{0..3}.ds41`, `pack_manifest.json`, `tokenizer.json`) staged at identical absolute paths across all 4 nodes.

### 1. Apply the Unified Patch & Build
```bash
# 1. Clone upstream ds41-fast at the exact base commit and apply the SparkFlash patch
git clone https://github.com/knapcio/ds41-fast.git ds41-fast-v7
git -C ds41-fast-v7 checkout 7f86bde4d4106ec057ce978b172d81ee25f5d32c
git -C ds41-fast-v7 apply --check "$PWD/patches/ds41-fast-v7-upstream-7f86bde4.diff"
git -C ds41-fast-v7 apply "$PWD/patches/ds41-fast-v7-upstream-7f86bde4.diff"

# 2. Fetch sparknet transport at the verified v0.9.3 commit (Apache-2.0, external dependency)
git clone https://github.com/christopherowen/dgx-spark-networking.git
git -C dgx-spark-networking checkout 435fbe96f8707efa9ff0fa8c89f87ace888d992d
export SPARKNET_DIR="$PWD/dgx-spark-networking"

# 3. Build libds41_fast.so (never use --split-compile on nvcc 13.0.88) and mock library
cd ds41-fast-v7
make -j16 lib-cuda SPARKNET_DIR="$SPARKNET_DIR"
make build/libds41_mock.so

# 4. Build & test ds41-serve frontend (pin rust:1-slim-bookworm by digest in CI)
# Four upstream tests assert legacy restrictions intentionally lifted in SparkFlash:
#   - openai_sampling_and_truncated_thinking_match_across_transports (expects 400 on top_p<1 at T>0)
#   - test_pass44b_anthropic_parity_and_thinking_blocks (expects 400 on top_p<1 at T>0)
#   - test_pass5c_top_p_top_k_rejection_and_prometheus_metrics (expects 400 on top_p<1 at T>0)
#   - test_pass44c_review_fixes (expects max_tokens=64000 clamped to 32768)
# All 10 new SparkFlash production-compat tests (8 gate2::* + logprobs_reordered_by_end_early + test_v7_prediction_parse)
# and all other upstream tests pass.
docker run --rm -u "$(id -u):$(id -g)" -e CARGO_HOME=/tmp/cargo \
  -v "$PWD:/src" -w /src/front rust:1-slim-bookworm \
  bash -c "cargo test gate2 && cargo test logprobs_reordered_by_end_early && cargo test test_v7_prediction_parse && cargo build --release"
```

Optional GB10 OEA GPU self-test (validates the exact per-row analytic bound `1.5 * (1 + delta) / (1 + alpha * delta)`):

```bash
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
  tests/test_oea_cap_gpu.cu build/ds41_oea_cap.o -o build/test_oea_cap_gpu && ./build/test_oea_cap_gpu
```

### 2. Configure Your Switchless Ring Map
Start from [`nodes-ring4.example.json`](nodes-ring4.example.json) (save as `nodes-ring4.local.json`, git-ignored by `*.local.json`) and validate it with `sparknet`:

```bash
cp nodes-ring4.example.json "$DS41_RUN_DIR/nodes-ring4.local.json"
python3 -m sparknet.cli topology validate "$DS41_RUN_DIR/nodes-ring4.local.json" --transport oneshot-ring4
```

### 3. Launch All 4 Ranks in Parallel
Inspect the exact commands offline first with `--dry-run`, then launch with `--arm lossless` (default) or `--arm turbo`:

```bash
# Dry-run preview (prints exact per-rank docker commands without executing)
bash scripts/launch_ds41.example.sh --dry-run --arm turbo --api-key-file /srv/secrets/ds41_api_key

# Live launch (pass --api-key-file so secrets stay out of ps and container metadata)
bash scripts/launch_ds41.example.sh \
  --arm turbo \
  --hosts rank0,rank1,rank2,rank3 \
  --ring-peers 192.0.2.10:29610,192.0.2.11:29610,192.0.2.12:29610,192.0.2.13:29610 \
  --model-dir /srv/ds41/pack \
  --run-dir /srv/ds41/run \
  --docker-image ds41-runtime:prod \
  --api-key-file /srv/secrets/ds41_api_key \
  --replace-existing
```

---

## API & Client Examples

### OpenAI Chat Completions (`top_p`, `logprobs`, `reasoning_effort`, Dual Model IDs)
```bash
curl -s http://127.0.0.1:8199/v1/chat/completions \
  -H "Authorization: Bearer $DS41_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Write a CUDA warp reduction in 10 lines."}],
    "temperature": 0.6,
    "top_p": 0.95,
    "logprobs": true,
    "top_logprobs": 5,
    "reasoning_effort": "medium",
    "max_tokens": 2048
  }'
```

### OpenAI `prediction` API (Wide-Copy `K=63`, `0-ULP` Exact)
```bash
curl -s http://127.0.0.1:8199/v1/chat/completions \
  -H "Authorization: Bearer $DS41_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Update the port constant from 8080 to 9090 in this snippet..."}],
    "prediction": {"type": "content", "content": "const PORT: u16 = 9090;\n"},
    "temperature": 0.0
  }'
```

### Anthropic `/v1/messages` & Claude Code
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8199"
export ANTHROPIC_API_KEY="$DS41_API_KEY"
claude --model DeepSeek-V4.1-Flash-1214
```

---

## Runtime Flags & Calibration

<details>
<summary><strong>Click to expand exact shared SparkFlash Lossless &amp; Turbo environment flags (40-layer <code>DS41_OEA_TAU_MASS</code>)</strong></summary>

**Shared v7 flags (Lossless default arm — enabled by `scripts/launch_ds41.example.sh --arm lossless`):**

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

`tools/calibrate_concave_v7.py` fits both `DS41_TURBO_CONCAVE` (from measured decode step timings) and `DS41_OEA_TAU_MASS` (from `DS41_OEA_ADAPT_STATS=1` logs, defaulting to `--u-min x0.35`, `--u-max x1.35`).

</details>

---

## Repository Layout

| Path | Contents |
| --- | --- |
| `docs/` | Agentic Labs Copper visual overview, benchmark, and architecture SVGs |
| `patches/ds41-fast-v7-upstream-7f86bde4.diff` | Unified SparkFlash patch against upstream `7f86bde4` (52 files) |
| `patches/UPSTREAM_BASE.txt` | Exact upstream `ds41-fast` and `sparknet` commit hashes |
| `ds41_turbo_src/` | Byte-identical readable copies of `ds41_oea_cap.h`, `ds41_oea_cap.cu`, `test_oea_cap_gpu.cu` |
| `tools/` | Turbo concave/OEA calibrator (`calibrate_concave_v7.py`) & balanced-v2 Engram repacker (`engram_v2_repack.cpp`) |
| `benchmarks/` | Steady-state, shootout, prefill A/B, KL comparison, `gate32`, and smoke-test clients |
| `scripts/launch_ds41.example.sh` | Parameterized 4-rank parallel launcher (`--arm lossless\|turbo`, `--api-key-file`) |
| `scripts/verify_public_release.py` | Offline security, syntax, and patch-apply hygiene gate |
| `results/v7_benchmarks_summary.json` | Machine-readable aggregate benchmark & full-vocab KL results |
| `nodes-ring4.example.json` | Example 4-node switchless ConnectX-7 ring map |
| `LICENSE`, `NOTICE`, `LICENSES/` | MIT license & third-party attribution |

---

## Attribution and Prerequisites

- **ds41-fast** by its contributors ([`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)), MIT. This patch extends it; its license is preserved verbatim in [`LICENSES/ds41-fast-MIT.txt`](LICENSES/ds41-fast-MIT.txt).
- **dgx-spark-networking** ([`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)), Apache-2.0. External build dependency (`SPARKNET_DIR`), not redistributed here.
- **Not included:** DeepSeek-V4.1-Flash model weights (packed for `ds41-fast`) and optional GLP-27 steering vectors. Obtain them from their publishers under their own terms.

See [`NOTICE`](NOTICE) for full details. Agentic Labs additions are MIT-licensed ([`LICENSE`](LICENSE)).
