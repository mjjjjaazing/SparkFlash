# SparkFlash

[![SparkFlash v9 for DeepSeek V4.1 Flash. 1,277 steady aggregate tok/s in Turbo with 64 streams of 1,024 tokens; 89.71 tok/s Lossless C1](docs/hero-overview-copper.svg)](docs/performance.md)

I built SparkFlash to serve **DeepSeek V4.1 Flash 1214 on four NVIDIA DGX Sparks** connected in a switchless ring. The release includes the patch, launcher, benchmark clients, calibration tools and measured results. It builds on [ds41-fast](https://github.com/knapcio/ds41-fast) and [dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking).

**v9** rebases SparkFlash onto ds41-fast v0.9.0 (`2e98b754`) compiled with side-by-side **CUDA 13.5.79 (`PTX 9.1/9.2`)** on existing driver `580.178.04` (pinned runtime `libcublasLt 13.1.1.3`) and `sparknet v0.8.0`. On the same 1,024-token workload, **v9 Lossless** jumped **`+20.50%` at C32** (`370.28 → 446.18` steady tok/s, `-577 ms` p95 TTFT) and **`+22.30%` at C64** (`444.29 → 543.37`), while **v9 Turbo** reached **`1,277.03` steady tok/s** (`1,150.13` end-to-end) at C64 and **`15,840.7 tok/s`** cold 85K prefill. On fixed-length 256-token Sonar 1.1.0, **v9 Lossless** reached **`89.71` greedy C1** (`+7.63%` vs v8) and **`89.45` sampled1** (`+8.04%` vs v8), while matching stock `v0.9.0` **bit-for-bit (`0` bit diffs across `266,833,920` logits)**.

[Build and launch](#quick-start) · [Performance](docs/performance.md) · [Quality and reliability](docs/quality.md) · [Reproduction guide](docs/reproduce.md) · [v9 data](results/v9_benchmarks_summary.json) · [v8 data](results/v8_benchmarks_summary.json)

## Choose a mode

**Lossless** is the default. It keeps exact routing and matched unmodified stock `ds41-fast v0.9.0` bit for bit (`0` bit diffs across `266,833,920` logits at `M=4, 64, 96, 256` and `9/9` full SHA-256 single-stream parity). **Turbo** trades output repeatability for concurrent throughput through adaptive expert selection, BF16 reduce-scatter and a BF16 prefill path. Choose the mode at launch. GLP-27 steering is a separate per-request option (recommended on Lossless).

| 4 × GB10 · 1,024 output tokens per stream | v8 Lossless | **v9 Lossless** | v9 LL vs v8 | v8 Turbo (mean) | **v9 Turbo** | v9 Turbo vs v8 |
|---|---:|---:|---:|---:|---:|---:|
| 8 streams, steady aggregate | 214.19 | **223.26** | +4.23% | 421.21 | **425.08** | +0.92% |
| 16 streams, steady aggregate | 293.60 | **309.58** | +5.44% | 599.95 | **606.19** | +1.04% |
| 32 streams, steady aggregate | 370.28 | **446.18** | **+20.50%** | 842.47 | **887.32** | **+5.32%** |
| 64 streams, steady aggregate | 444.29 | **543.37** | **+22.30%** | 1,218.70 | **1,277.03** | **+4.79%** |
| 64 streams, end to end | 438.46 | **521.44** | +18.93% | 1,097.61 | **1,150.13** | +4.79% |
| 64 streams, median per stream | 6.92 | **8.44** | | 18.37 | **19.43** | |
| Cold prefill, 85K tokens | 14,315.2 | **15,064.6** | +5.23% | 15,029.2 | **15,840.7** | +5.40% |
| First token, repeated 23.4K prompt | 20.84 ms | **11.82 ms** | −43.3% | 18.40 ms | **11.69 ms** | −36.5% |

Rates are tokens/s. v9 Lossless and v9 Turbo are single runs on 21 December 2026 on the same four Sparks; v8 Turbo is the two-run mean from 20 December 2026. All 16 ConnectX-7 `packet_seq_err` counters remained `0` across every run. [Performance study](docs/performance.md) · [Recompute the numbers](scripts/check_results.py)

On fixed-length 256-token **Sonar 1.1.0** (`60 s` warm-up + `300 s × 10` windows, pre-cooled `41–46 °C`, `1,410` requests, `0` failed, `0` numerical faults, `16/16` `packet_seq_err = 0`), **v9 Lossless** measured:

| Sonar 1.1.0 (256 tokens, fixed length) | v8 Lossless | **v9 Lossless** | Change vs v8 | v9 TTFT p50 | v9 TPOT p50 |
|---|---:|---:|---:|---:|---:|
| `c1` greedy (`T=0`) | 83.35 | **89.71 ± 2.22** | **+7.63%** | 67.25 ms | 11.320 ms |
| `sampled1` (`T=1`) | 82.79 | **89.45 ± 2.28** | **+8.04%** | 67.07 ms | 11.260 ms |
| `c8` greedy (`T=0`) | 199.60 | **199.62 ± 1.84** | +0.01% | 143.08 ms | 40.294 ms |
| `c16` greedy (`T=0`) | 255.79 | **258.38 ± 1.71** | +1.01% | 179.65 ms | 62.769 ms |
| `c32` greedy (`T=0`) | 318.16 | **343.98 ± 2.01** | **+8.12%** | 243.38 ms | 93.175 ms |

## Same workload, v8 versus v9

[![Turbo steady aggregate at 8 to 64 streams of 1,024 tokens, v8 against v9](docs/benchmarks-4x-spark-copper.svg)](results/v9_benchmarks_summary.json)

Both builds ran the same client with 1,024 output tokens per stream on the same four Sparks. Every batch completed all streams with `16/16` ConnectX-7 `packet_seq_err` counters unchanged at `0`. [v9 data](results/v9_benchmarks_summary.json) · [v8 data](results/v8_benchmarks_summary.json)

## Quality

[![Lossless and Turbo throughput and full-vocabulary KL](docs/quality-copper.svg)](docs/quality.md)

We compared all 129,280 logits per position in float64 against unmodified stock `ds41-fast v0.9.0`. **v9 Lossless** matched stock `v0.9.0` with **zero bit differences (`0-ULP`) across all `266,833,920` evaluated logits** (`M=4`, `M=64`, `M=96` GLP-OFF, `M=96` GLP-ON, `M=256`): mean KL `0.000000`, top-1 agreement `100.00%`, max logit diff `0.00000`. Single-stream parity matched `9/9` full SHA-256 outputs against unmodified `v0.9.0` (`6` greedy + `3` sampled, thinking ON/OFF) and `14/14` across v9 Lossless and v9 Turbo. **v9 Turbo** measured `0.060948` mean KL on `val32 M=256` (`<= 0.061` gate) and `0.009241` on `TP-1` 2×14K prefill (`<= 0.02` gate). [Quality methods and caveats](docs/quality.md)

v9 Lossless passed `32/32` verifiable tasks, `12/12` mixed stock+steered GLP (`distinct=True`), Vision (`Red`), and `5/5` Gate-2 checks. v9 Turbo passed `32/32` verifiable tasks; keep GLP steering on Lossless (Turbo mixed-GLP hits a split-graph Engram staging error on layer 1).

## Architecture

![Four DGX Sparks in a switchless ring](docs/architecture-4x-spark-copper.svg)

- **Model.** Native FP8, FP4 and BF16 tensors packed for GB10. No extra weight quantization. Weights, tokenizer and optional GLP vectors are separate downloads.
- **Fabric.** Four ranks on four 128 GB GB10 systems, with direct ConnectX-7 links, RoCEv2, traffic class 106 and SparkNet 0.8.0.
- **Toolchain.** Compiled with side-by-side CUDA `13.5.79` (`PTX 9.1/9.2`, `--cudart=static -gencode arch=compute_121a,code=sm_121a`) and pinned runtime `libcublasLt 13.1.1.3` on existing driver `580.178.04`.
- **Capacity.** Configured for up to 1,048,576 tokens per request, 64 slots sharing a 16,777,216-token KV pool, and 10,240 MiB Engram RAM cache per rank.
- **Interfaces.** OpenAI chat completions, Anthropic messages, optional native Vision, GLP-27 steering, target logprobs and OpenAI prediction-assisted editing.

### What v9 changes

- **Rebase & CUDA 13.5.79.** Rebased onto `ds41-fast v0.9.0` (`2e98b754`, 99 files) with side-by-side CUDA `13.5.79` (`PTX 9.1/9.2`) producing 5 native `sm_121a` cubins (`0` PTX fallback, `27,412` LDGSTS / `0` odd descriptors, `0` increased spills).
- **C1 decode & speculation (0-ULP).** Enables `v0.9.0`'s `DS41_C1_MOE_PDL_REDASYNC=1` + `DS41_DSPARK_MOE_M3_PDL=1` + `DS41_P38A_WAIT_PDL=1` + `DS41_KV_WRITE_SIDE_STREAM=1` + `DS41_MHC_SHARDED=1`, stacked with C1 `wq_b` head L2 prefetch (`DS41_V81_L2PF_C1=0x2`), DSpark AR-wait L2 prefetch (`DS41_V81_DSPARK_C1=0x3`), calibrated greedy floor/slope (`26.5` / `2.15 ms`), and `DS41_C1_C2T_CALIB=1` (`MAX_FORKS=4`).
- **Batch Lossless decode (0-ULP).** Decouples the Lossless concave auction (`48,1.50,48,1.05,64,0.75,128,0.55,256`, `MAX_ROWS=128`) from OEA and adds `M=65..96` CTA wave-order bijection (`DS41_V81_WOB_WAVE_ORDER=1`), raising Lossless C32 steady by `+20.5%` and C64 steady by `+22.3%` over v8.
- **Lossless prefill (0-ULP).** Enables `DS41_PREFILL_PAIRED_32K_W1W3=1`, `DS41_W2_DECOUPLED_TX=2` (`+10.4%` at 42.5K cold prefill), and `DS41_PF_SCRATCH=1` (`-864 MiB/rank` scratch, raising Engram cache to `10,240 MiB`).
- **Strict Turbo isolation.** Relocates `kFwdFlagIsPrefill` from bit 23 to bit 27 (clearing `kFwdFlagPaired32k`), preserving adaptive OEA (`reg_u52`), BF16 reduce-scatter, `W2_SUPER`, and `TP-1`/`TP-1M` prefill strictly under `--arm turbo`.

## Quick start

Run the build on a Spark or a compatible ARM64 CUDA build host. You need four configured Sparks, a working switchless RoCE ring, CUDA 13.5.79 side-by-side (or CUDA 13.0), libibverbs development files, Docker, GNU timeout, SSH aliases and a trusted local runtime image with the CUDA and verbs libraries. The release provides a source patch. Supply your own runtime image.

Start in the root of this repository. Prepare the checkpoint separately using the [pinned upstream packing instructions](https://github.com/knapcio/ds41-fast/blob/2e98b75474b2ee64442a08812d5720d884ecd0fc/docs/running.md). Match the model, tokenizer, Engram shards, transport and topology on every rank.

### 1. Build on the pinned sources

Use a separate build directory so the release tree stays clean.

```bash
export SPARKFLASH_ROOT="$PWD"
mkdir -p ../sparkflash-build
cd ../sparkflash-build
git clone https://github.com/knapcio/ds41-fast.git ds41-fast-v9
git -C ds41-fast-v9 checkout 2e98b75474b2ee64442a08812d5720d884ecd0fc
git -C ds41-fast-v9 apply --check "$SPARKFLASH_ROOT/patches/ds41-fast-v9-upstream-2e98b754.diff"
git -C ds41-fast-v9 apply "$SPARKFLASH_ROOT/patches/ds41-fast-v9-upstream-2e98b754.diff"

# 2. Fetch sparknet transport at the verified v0.8.0 commit (Apache-2.0, external dependency)
git clone https://github.com/christopherowen/dgx-spark-networking.git
git -C dgx-spark-networking checkout af9b91502e7208d1e9d18947d6cac061193f450e
export SPARKNET_DIR="$PWD/dgx-spark-networking"

# 3. Build libds41_fast.so (never use --split-compile; optional CUDA_HOME for side-by-side CUDA 13.5.79)
cd ds41-fast-v9
make -j4 lib-cuda SPARKNET_DIR="$SPARKNET_DIR"
make build/libds41_mock.so
CI=1 make test-host

docker run --rm -u "$(id -u):$(id -g)" -e CARGO_HOME=/tmp/cargo \
  -v "$PWD:/src" -w /src/front rust:1-slim-bookworm \
  bash -ec "cargo build --release"
export ENGINE_DIR="$PWD"
cd "$SPARKFLASH_ROOT"
```

All host test suites (`CI=1 make test-host`, including `test_startup_agree_host` and `test_shipped_defaults_host`) passed on `v9`. In `cargo test`, `126/132` tests pass; the 6 differences are the upstream assertions that intentionally reject `top_p`, `top_k`, and `max_tokens > 32768`, which SparkFlash's Gate-2 API layer enables.

### 2. Stage the runtime

On **each** node, stage the built server and library in the same absolute directory. Use a fresh directory that does not contain a running installation. Set the paths and host aliases for your cluster.

```bash
export DS41_RUN_DIR=/srv/ds41/run
export MODEL_DIR=/srv/ds41/pack
# On the build host, with an empty staging directory
mkdir -p "$DS41_RUN_DIR"
cp "$ENGINE_DIR/build/libds41_fast.so" "$ENGINE_DIR/front/target/release/ds41-serve" "$DS41_RUN_DIR/"
cp nodes-ring4.example.json "$DS41_RUN_DIR/nodes-ring4.local.json"
```

Edit the map for your HCA names and subnets, then distribute the same files to the other nodes. With SparkNet installed, validate it with `python3 -m sparknet.cli topology validate "$DS41_RUN_DIR/nodes-ring4.local.json" --transport oneshot-ring4`. Check that each rank can read its own pack, the manifest, tokenizer and auxiliary tables. Compare the SHA-256 of the staged library and server on all four ranks with [the build record](results/build.json) if you built from the same inputs.

### 3. Preview and launch

```bash
bash scripts/launch_ds41.example.sh --dry-run --arm lossless
bash scripts/launch_ds41.example.sh --dry-run --arm turbo
```

The example hostnames, documentation IPs and runtime image are placeholders. For live use, supply four comma-separated SSH aliases in `HOSTS`, four corresponding control addresses with ports in `RING_PEERS`, a preloaded image in `DOCKER_IMAGE` and an existing protected rank-0 key file path in `API_KEY_FILE`. Adjust `VERBS` for the network adapters. The launcher binds HTTP to rank 0 loopback. It requires host networking, host IPC, GPU device access and `/dev/cpu_dma_latency`.

```bash
: "${HOSTS:?Set four rank aliases}" "${RING_PEERS:?Set the real ring peers}"
: "${DOCKER_IMAGE:?Set a local runtime image}" "${API_KEY_FILE:?Set the key file path}"
export HOSTS RING_PEERS DOCKER_IMAGE API_KEY_FILE
bash scripts/launch_ds41.example.sh --arm lossless --container-name sparkflash
```

Use `--arm turbo` for the approximate mode. To reproduce the dual-model setup, add all of the following options to the launch command. Use an existing vector path present on every node. Omit these options for the stock text-only server.

```bash
--glp-path "$GLP_PATH" --arg --vision \
  --arg --steered-model-name --arg DeepSeek-V4.1-Flash-1214 \
  --arg --stock-model-name --arg deepseek-v4.1-flash
```

Check `/health`, then authenticated `/v1/models` and a completion on rank 0. The examples below use the steered ID. For stock-only deployments use the advertised model ID, normally `deepseek-v4.1-flash-1214`. Keep credentials outside the repository. Do not use `--replace-existing` on a live installation. It force-removes matching containers.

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

### OpenAI `prediction` API (Wide-Copy `K=63`, greedy or sampled)
```bash
curl -s http://127.0.0.1:8199/v1/chat/completions \
  -H "Authorization: Bearer $DS41_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Update the port constant from 8080 to 9090 in this snippet..."}],
    "prediction": {"type": "content", "content": "const PORT: u16 = 9090;\n"},
    "temperature": 1.0,
    "seed": 42
  }'
```

A `prediction.type` other than `content` returns HTTP 400.

### Anthropic `/v1/messages` & Claude Code
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8199"
export ANTHROPIC_API_KEY="$DS41_API_KEY"
claude --model DeepSeek-V4.1-Flash-1214
```

---

## Runtime Flags & Calibration

<details>
<summary><strong>Click to expand the v9 Lossless &amp; Turbo environment flags (40-layer <code>DS41_OEA_TAU_MASS</code>)</strong></summary>

**Shared flags (both arms, enabled by `scripts/launch_ds41.example.sh`):**

```bash
-e DS41_BATCH_INVARIANT_EXACT=1 -e DS41_HOST_WFET=1 -e DS41_PF_SCRATCH=1 \
-e DS41_C1_MOE_PDL_REDASYNC=1 -e DS41_DSPARK_MOE_M3_PDL=1 \
-e DS41_KV_WRITE_SIDE_STREAM=1 -e DS41_MHC_SHARDED=1 \
-e DS41_PREFILL_PAIRED_32K_W1W3=1 -e DS41_P38A_WAIT_PDL=1 \
-e DS41_C1_C2T_CALIB=1 -e DS41_C1_TREE_MAX_FORKS=4 \
-e DS41_C1_GREEDY_FLOOR_MS=26.5 -e DS41_C1_GREEDY_SLOPE_MS=2.15 \
-e DS41_V7_M256_CLIFF_FIX=1 -e DS41_PREFILL_GLP_FUSED_FOLD=1 \
-e DS41_PREFILL_BALANCED_CHUNKS=1 -e DS41_COPY_MAX=63 -e DS41_ENGRAM_DRAFT_PREFETCH_L14=1 \
-e DS41_V8_MHC_N24=2 -e DS41_V8_FLASH_SLICE=64 -e DS41_V8_ROUTER_WIDE=1 \
-e DS41_V8_INT8_HEAD_WREUSE=1 -e DS41_V8_F2B_CERT_HEAD=1 -e DS41_SHARD_QKV_MAX_M=128 \
-e DS41_V8_WOB_T128=1 -e DS41_V8_WOB_T128_MIN_M=65 -e DS41_V8_QB_T128=1 -e DS41_V8_QB_T128_MIN_M=65 \
-e DS41_V8_WOA_T128=1 -e DS41_V8_W1W3_CONC=1 -e DS41_V8_RSQRT_CERT_MASK=0x3 \
-e DS41_V8_WIDE_COPY_T1=1 -e DS41_V8_AR_M256=0x3 -e DS41_V8_AR_M256_MIN_M=64 \
-e DS41_V8_DSPARK_TURBO_MASK=0x3 -e DS41_V8_DSPARK_FAST_MASK=0x3 \
-e DS41_V81_L2PF_C1=0x2 -e DS41_V81_DSPARK_C1=0x3 -e DS41_V81_WOB_WAVE_ORDER=1
```

**Lossless arm (`--arm lossless`, default) adds:**

```bash
-e DS41_W2_DECOUPLED_TX=2 -e DS41_V8_M256_MASK=0x01 -e DS41_V8_MIDM_CLIFFS_MASK=0x4 \
-e DS41_V8_MIDM_GATE_PF_MAX_M=63 -e DS41_V8_PREFILL_V2_MASK=0x2 \
-e DS41_TURBO_CONCAVE=48,1.50,48,1.05,64,0.75,128,0.55,256 -e DS41_TURBO_MAX_ROWS=128
```

**Turbo arm (`--arm turbo`) adds instead:**

```bash
-e DS41_W2_DECOUPLED_TX=0 \
-e DS41_OEA_CAP_PROFILE=reg_u52 -e DS41_OEA_VMODE=3 -e DS41_OEA_K0=2 -e DS41_OEA_ALPHA=0.40 \
-e DS41_OEA_SURV_BETA=0.0 -e DS41_TURBO_BF16_RS=1 -e DS41_DRAFT_OEA_CAP=32 \
-e DS41_TURBO_CONCAVE=46,0.90,64,0.28,128,0.28,256 -e DS41_OEA_U_MIN=x0.35 -e DS41_OEA_U_MAX=x1.35 \
-e DS41_OEA_TAU_MASS=0.8602,0.6919,0.7914,0.7975,0.8631,0.8548,0.8675,0.8443,0.8494,0.8761,0.9259,0.8342,0.8468,0.8444,0.6447,0.6713,0.7592,0.7600,0.8203,0.8544,0.7904,0.7679,0.8242,0.7803,0.8726,0.9380,0.9397,0.8613,0.8726,0.8393,0.8926,0.9390,0.8817,0.8149,0.7962,0.7942,0.8998,0.9211,0.9500,0.9460 \
-e DS41_V8_M256_MASK=0x09 -e DS41_V8_W2_SUPER=2 -e DS41_V8_W2_SUPER_PF=0 \
-e DS41_V8_W2_SUPER_MIN_M=160 -e DS41_V8_MIDM_CLIFFS_MASK=0x7 -e DS41_V8_MIDM_GATE_PF_MAX_M=63 \
-e DS41_TURBO_PREFILL=1 -e DS41_V8_PREFILL_V2_MASK=0x3
```

The launcher is the source of truth. If this list and `scripts/launch_ds41.example.sh` disagree, trust the launcher. `tools/calibrate_concave_v7.py` fits both `DS41_TURBO_CONCAVE` (from measured decode step timings) and `DS41_OEA_TAU_MASS` (from `DS41_OEA_ADAPT_STATS=1` logs, defaulting to `--u-min x0.35`, `--u-max x1.35`).

</details>

---

## Repository Layout

| Path | Contents |
| --- | --- |
| `docs/` | Performance, quality and reproduction papers plus four SVG cards |
| `patches/ds41-fast-v9-upstream-2e98b754.diff` | Unified SparkFlash v9 patch against upstream `2e98b754` (99 files) |
| `patches/UPSTREAM_BASE.txt` | Exact upstream `ds41-fast`, `sparknet`, and CUDA 13.5.79 toolchain pins |
| `ds41_turbo_src/` | Byte-identical readable copies of `ds41_oea_cap.h`, `ds41_oea_cap.cu`, `test_oea_cap_gpu.cu` |
| `tools/` | Turbo concave/OEA calibrator (`calibrate_concave_v7.py`) & balanced-v2 Engram repacker (`engram_v2_repack.cpp`) |
| `benchmarks/` | Steady-state, shootout, prefill A/B, KL comparison, `gate32`, and smoke-test clients |
| `scripts/launch_ds41.example.sh` | Parameterized 4-rank parallel launcher (`--arm lossless\|turbo`, `--api-key-file`) |
| `scripts/check_results.py` | Offline arithmetic check for v7, v8, and v9 results and the source manifest |
| `scripts/verify_public_release.py` | Offline security, syntax, and patch-apply hygiene gate |
| `results/v9_benchmarks_summary.json` | v9 Lossless & Turbo 1,024-token steady, Sonar 1.1.0, prefill, 0-ULP KL and quality gates |
| `results/v8_benchmarks_summary.json` | Historical v7.1 anchor, two v8 Turbo runs, v8 Lossless, KL and quality gates |
| `results/` | Also the historical v7 256-token trials, fingerprints, 384-token comparison and 1,024-token v7 summary |
| `nodes-ring4.example.json` | Example 4-node switchless ConnectX-7 ring map |
| `LICENSE`, `NOTICE`, `LICENSES/` | MITNC-1.0 and third-party attribution |

---

## License and attribution

Agentic Labs publishes its original SparkFlash contributions under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). This source-available license excludes Anthropic and related parties as defined in Section 2. Independent users may choose their own tools under Section 2(c). Third-party components retain their original licenses.

- **ds41-fast** by its contributors ([`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)), MIT. This patch extends it. See its original license in [`LICENSES/ds41-fast-MIT.txt`](LICENSES/ds41-fast-MIT.txt).
- **dgx-spark-networking** ([`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)), Apache-2.0. External build dependency (`SPARKNET_DIR`), not redistributed here.
- **Separate downloads.** DeepSeek-V4.1-Flash model weights (packed for `ds41-fast`) and optional GLP-27 steering vectors. Obtain them from their publishers under their own terms.

See [`NOTICE`](NOTICE) for third-party attribution and license scope.
