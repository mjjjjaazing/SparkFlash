# SparkFlash

[![SparkFlash v8 for DeepSeek V4.1 Flash. 1,219 steady aggregate tok/s in Turbo with 64 streams of 1,024 tokens](docs/hero-overview-copper.svg)](docs/performance.md)

I built SparkFlash to serve **DeepSeek V4.1 Flash 1214 on four NVIDIA DGX Sparks** connected in a switchless ring. The release includes the patch, launcher, benchmark clients, calibration tools and measured results. It builds on [ds41-fast](https://github.com/knapcio/ds41-fast) and [dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking).

**v8** rebases SparkFlash onto ds41-fast v0.8.0 and adds new decode, draft and prefill kernels. On the same 1,024-token workload, v8 Turbo raised steady aggregate throughput by 8.23% to 11.74% over v7.1 Turbo at 8 to 64 streams. v8 Lossless produced the same logits as the Lossless reference at every compared position.

[Build and launch](#quick-start) · [Performance](docs/performance.md) · [Quality and reliability](docs/quality.md) · [Reproduction guide](docs/reproduce.md) · [v8 data](results/v8_benchmarks_summary.json)

## Choose a mode

**Lossless** is the default. It keeps exact routing and matched the Lossless reference bit for bit on the evaluated decode samples. **Turbo** trades output repeatability for concurrent throughput through adaptive expert selection, BF16 reduce-scatter and a BF16 prefill path. Choose the mode at launch. GLP-27 steering is a separate per-request option.

| 4 × GB10 · 1,024 output tokens per stream | v7.1 Turbo | v8 Lossless | v8 Turbo | v8 Turbo change |
|---|---:|---:|---:|---:|
| 8 streams, steady aggregate | 389.18 | 214.19 | 421.21 | +8.23% |
| 16 streams, steady aggregate | 536.92 | 293.60 | 599.95 | +11.74% |
| 32 streams, steady aggregate | 764.86 | 370.28 | 842.47 | +10.15% |
| 64 streams, steady aggregate | 1,108.38 | 444.29 | **1,218.70** | **+9.95%** |
| 64 streams, end to end | 994.39 | 438.46 | 1,097.61 | +10.38% |
| 64 streams, median per stream | 16.76 | 6.92 | 18.37 | |
| Cold prefill, 85,076 tokens | 14,051.3 | 14,315.2 | **15,029.2** | +6.96% |
| First token, repeated 23,437-token prompt | 22.17 ms | 20.84 ms | 18.40 ms | −17.0% |

Rates are tokens/s. v7.1 and v8 Lossless are single runs. v8 Turbo is the mean of two runs on the same day and hardware. Read the replicate spread and burst latency in the [performance study](docs/performance.md). [Recompute the numbers](scripts/check_results.py)

Single-stream greedy decode did not change. Six of seven C1 prompts moved by 0.32% or less in Turbo. The copy-friendly greedy edit fell 2.46%. The gain at one stream is for **sampled** edits with a prediction: at temperature 1.0, the same request ran at 456.76 tok/s with a prediction and 191.74 tok/s without, 2.38 times faster, with an identical output hash.

The 1,249 tok/s headline of the earlier release came from a [256-token study](results/matched.json) of v7. That is a different workload. Do not compare it with the 1,024-token numbers above.

## Same workload, v7.1 versus v8

[![Turbo steady aggregate at 8 to 64 streams of 1,024 tokens, v7.1 against v8](docs/benchmarks-4x-spark-copper.svg)](results/v8_benchmarks_summary.json)

Both builds ran the same client with 1,024 output tokens per stream on the same four Sparks on 20 December 2026. Every batch completed all streams. Packet sequence error counters did not change in any of these runs. [v8 data](results/v8_benchmarks_summary.json)

Burst first-token latency improved at 16 and 32 streams and did not at 64. The C32 median fell from 1,268.2 ms to 536.0 and 519.3 ms. At C64 the v8 medians were 1,534.5 and 1,048.7 ms against 995.7 ms for v7.1. See [burst arrival](docs/performance.md#first-token-under-burst).

## Quality

[![Lossless and Turbo throughput and full-vocabulary KL](docs/quality-copper.svg)](docs/quality.md)

We compared all 129,280 logits per position in float64. v8 Lossless matched the Lossless reference exactly at M=256 and M=64: mean KL 0.000000, top-1 agreement 100.00%, largest logit difference 0.00000. v8 Turbo also matched an earlier v8 Turbo build run with the v8 kernel flags off, exactly, at M=256. Against Lossless, v8 Turbo measured 0.060948 on val32 and 0.086424 on the cal32 holdout. Both are below the 0.10 gate. [Quality methods and caveats](docs/quality.md)

Turbo passed 32/32 short numeric tasks, a 97,701-token two-hop needle and a Vision check. Both arms passed 16 of 17 compatibility checks. The failed check is a long multi-turn reasoning round trip. [Details](docs/quality.md#compatibility-suite)

## Architecture

![Four DGX Sparks in a switchless ring](docs/architecture-4x-spark-copper.svg)

- **Model.** Native FP8, FP4 and BF16 tensors packed for GB10. No extra weight quantization. Weights, tokenizer and optional GLP vectors are separate downloads.
- **Fabric.** Four ranks on four 128 GB GB10 systems, with direct ConnectX-7 links, RoCEv2, traffic class 106 and SparkNet 0.9.3.
- **Capacity.** The server is configured for up to 1,048,576 tokens per request and 64 slots sharing a finite KV pool. This is a configuration ceiling. The v8 tests used prompts up to 97,701 tokens.
- **Interfaces.** OpenAI chat completions, Anthropic messages, optional native Vision, GLP-27 steering, target logprobs and OpenAI prediction-assisted editing.

### What v8 changes

- **Rebase.** The patch applies to ds41-fast v0.8.0 at `88644c2f`.
- **Pipelined ring all-reduce.** Large decode batches split the ring reduction into four row waves. GPU blocks wait per row instead of per step. This is bit-exact.
- **MoE kernels.** Sparse and dense expert projections run concurrently. A fused second-projection kernel serves Turbo batches of 160 rows or more. The draft model reuses the target's expert kernels. All three are bit-exact. The fused kernel runs only in Turbo.
- **Certified rsqrt.** A float-float reciprocal square root avoids the slow FP64 pipe on GB10. A certificate check falls back to the exact path when needed. This is bit-exact.
- **Turbo prefill.** Long prompts use BF16 reduce-scatter in the second expert projection. A second path serves batches of shorter prompts. A 4 ms admission slide lets burst arrivals share a prefill. Both paths are approximate and have their own KL gate of 0.02.
- **Sampled wide copy.** Copy-assisted drafting of up to 63 tokens now also runs at temperature above zero. Verification keeps the sampled output identical.
- **Mid-size batches.** Turbo drops the older all-reduce path above 32 rows so batches of 33 to 96 rows use BF16 reduce-scatter and the new ring path. This is approximate and covered by the M=64 KL check.

## Quick start

Run the build on a Spark or a compatible ARM64 CUDA build host. You need four configured Sparks, a working switchless RoCE ring, CUDA 13, libibverbs development files, Docker, GNU timeout, SSH aliases and a trusted local runtime image with the CUDA and verbs libraries. The release provides a source patch. Supply your own runtime image.

Start in the root of this repository. Prepare the checkpoint separately using the [pinned upstream packing instructions](https://github.com/knapcio/ds41-fast/blob/88644c2fb8aa88f8f4bbeaf0432fc846b30971bd/docs/running.md). Match the model, tokenizer, Engram shards, transport and topology on every rank.

### 1. Build on the pinned sources

Use a separate build directory so the release tree stays clean.

```bash
export SPARKFLASH_ROOT="$PWD"
mkdir -p ../sparkflash-build
cd ../sparkflash-build
git clone https://github.com/knapcio/ds41-fast.git ds41-fast-v8
git -C ds41-fast-v8 checkout 88644c2fb8aa88f8f4bbeaf0432fc846b30971bd
git -C ds41-fast-v8 apply --check "$SPARKFLASH_ROOT/patches/ds41-fast-v8-upstream-88644c2f.diff"
git -C ds41-fast-v8 apply "$SPARKFLASH_ROOT/patches/ds41-fast-v8-upstream-88644c2f.diff"

# 2. Fetch sparknet transport at the verified v0.9.3 commit (Apache-2.0, external dependency)
git clone https://github.com/christopherowen/dgx-spark-networking.git
git -C dgx-spark-networking checkout 435fbe96f8707efa9ff0fa8c89f87ace888d992d
export SPARKNET_DIR="$PWD/dgx-spark-networking"

# 3. Build libds41_fast.so (never use --split-compile on nvcc 13.0.88) and mock library
cd ds41-fast-v8
make -j4 lib-cuda SPARKNET_DIR="$SPARKNET_DIR"
make build/libds41_mock.so

docker run --rm -u "$(id -u):$(id -g)" -e CARGO_HOME=/tmp/cargo \
  -v "$PWD:/src" -w /src/front rust:1-slim-bookworm \
  bash -ec "cargo test v8pv2 && cargo test gate2 && cargo test logprobs_reordered_by_end_early && cargo test test_v7_prediction_parse && cargo build --release"
export ENGINE_DIR="$PWD"
cd "$SPARKFLASH_ROOT"
```

The v8 build record covers `cargo test v8pv2` (1 passed, 0 failed). The other three filters carry over from v7. Their result on the v8 frontend is not part of this record. The earlier full upstream Rust run had four failures involving sampling and token limits. The [test report](docs/quality.md#known-frontend-test-failures) lists them.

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
<summary><strong>Click to expand the v8 Lossless &amp; Turbo environment flags (40-layer <code>DS41_OEA_TAU_MASS</code>)</strong></summary>

**Shared flags (both arms, enabled by `scripts/launch_ds41.example.sh`):**

```bash
-e DS41_V7_M256_CLIFF_FIX=1 -e DS41_PREFILL_GLP_FUSED_FOLD=1 \
-e DS41_PREFILL_BALANCED_CHUNKS=1 -e DS41_C1_GREEDY_FLOOR_MS=29.2 -e DS41_C1_GREEDY_SLOPE_MS=2.4 \
-e DS41_COPY_MAX=63 -e DS41_LPT_SPLIT_SHARED_OVERLAP=0 -e DS41_ENGRAM_DRAFT_PREFETCH_L14=1 \
-e DS41_V8_MHC_N24=2 -e DS41_V8_FLASH_SLICE=64 -e DS41_V8_ROUTER_WIDE=1 \
-e DS41_V8_INT8_HEAD_WREUSE=1 -e DS41_V8_F2B_CERT_HEAD=1 -e DS41_SHARD_QKV_MAX_M=128 \
-e DS41_V8_WOB_T128=1 -e DS41_V8_WOB_T128_MIN_M=65 -e DS41_V8_QB_T128=1 -e DS41_V8_QB_T128_MIN_M=65 \
-e DS41_V8_WOA_T128=1 -e DS41_V8_W1W3_CONC=1 -e DS41_V8_RSQRT_CERT_MASK=0x3 \
-e DS41_V8_WIDE_COPY_T1=1 -e DS41_V8_AR_M256=0x3 -e DS41_V8_AR_M256_MIN_M=64 \
-e DS41_V8_DSPARK_TURBO_MASK=0x3 -e DS41_V8_DSPARK_FAST_MASK=0x3
```

**Lossless arm (`--arm lossless`, default) adds:**

```bash
-e DS41_V8_M256_MASK=0x01 -e DS41_V8_MIDM_CLIFFS_MASK=0x4 \
-e DS41_V8_MIDM_GATE_PF_MAX_M=63 -e DS41_V8_PREFILL_V2_MASK=0x2
```

**Turbo arm (`--arm turbo`) adds instead:**

```bash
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
| `patches/ds41-fast-v8-upstream-88644c2f.diff` | Unified SparkFlash patch against upstream `88644c2f` (83 files) |
| `patches/UPSTREAM_BASE.txt` | Exact upstream `ds41-fast` and `sparknet` commit hashes |
| `ds41_turbo_src/` | Byte-identical readable copies of `ds41_oea_cap.h`, `ds41_oea_cap.cu`, `test_oea_cap_gpu.cu` |
| `tools/` | Turbo concave/OEA calibrator (`calibrate_concave_v7.py`) & balanced-v2 Engram repacker (`engram_v2_repack.cpp`) |
| `benchmarks/` | Steady-state, shootout, prefill A/B, KL comparison, `gate32`, and smoke-test clients |
| `scripts/launch_ds41.example.sh` | Parameterized 4-rank parallel launcher (`--arm lossless\|turbo`, `--api-key-file`) |
| `scripts/check_results.py` | Offline arithmetic check for the v7 and v8 results and the source manifest |
| `scripts/verify_public_release.py` | Offline security, syntax, and patch-apply hygiene gate |
| `results/v8_benchmarks_summary.json` | v7.1 anchor, two v8 Turbo runs, v8 Lossless, KL and quality gates |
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
