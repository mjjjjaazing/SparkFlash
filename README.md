# SparkFlash

[![SparkFlash for DeepSeek V4.1 Flash. 1,249 aggregate tok/s in Turbo with 64 streams](docs/hero-overview-copper.svg)](docs/performance.md)

I built SparkFlash to serve **DeepSeek V4.1 Flash 1214 on four NVIDIA DGX Sparks** connected in a switchless ring. The release includes the patch, launcher, benchmark clients, calibration tools and measured results. It builds on [ds41-fast](https://github.com/knapcio/ds41-fast) and [dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking).

[Build and launch](#quick-start) · [Performance](docs/performance.md) · [Quality and reliability](docs/quality.md) · [Reproduction guide](docs/reproduce.md) · [Trial data](results/matched.json)

## Choose a mode

**Lossless** is the default. It keeps exact routing. **Turbo** trades output repeatability for concurrent throughput through adaptive expert selection and BF16 reduce-scatter. Choose the mode at launch. GLP-27 steering is a separate per-request option. With the optional vector loaded, two model IDs share one set of weights and use separate prefix caches.

| 4 × GB10 · 256 output tokens per stream | Lossless | Turbo |
|---|---:|---:|
| Single-stream decode | 91.25 tok/s | 91.80 tok/s |
| 16 streams, steady aggregate | 331.98 tok/s | 615.79 tok/s |
| 32 streams, steady aggregate | 389.31 tok/s | 900.53 tok/s |
| 64 streams, steady aggregate | Untested | **1,248.71 tok/s** |
| 64 streams, end to end | Untested | 1,036.83 tok/s |
| 64 streams, median per stream | Untested | 19.18 tok/s |
| Cold prefill, about 85K tokens | 14,114 tok/s | 14,133 tok/s |
| Time to first token, full 85K hit | 29.14 ms | 28.31 ms |

These are medians of three trials per configuration. Solo decode averages prose, code and structured generation within each trial. The steady measure estimates aggregate throughput while all streams are active. End-to-end throughput includes the wait for output. [Methods, ranges and limits](docs/performance.md) · [Recompute the numbers](scripts/check_results.py)

The **1,103 tok/s** figure in the earlier [1,024-token runs](results/v7_benchmarks_summary.json) is a different workload and build. Comparing it with 1,249 does not measure a speedup. At C16 the new build had lower end-to-end throughput than its predecessor in this comparison. See the [matched results](docs/performance.md).

## What we measured

[![C32 time to finish 12,288 output tokens on the same hardware](docs/benchmarks-4x-spark-copper.svg)](results/comparison.json)

In an earlier 384-token comparison, SparkFlash Turbo finished in **17.80 seconds**, fastest among five tested recipes at C32. Pico E22 took 25.79 seconds. Each engine saw the same prompt templates with different salts. Quality modes and software versions differed. These runs predate the mixed GLP fix. [Comparison data](results/comparison.json)

[![Lossless and Turbo throughput and output repeatability](docs/quality-copper.svg)](docs/quality.md)

Both modes passed the 32 short numeric tasks. All 12 mixed stock and steered Lossless outputs matched their solo references. In standard Turbo, 0 of 12 did. This measures exact text agreement on three prompts. The full-vocabulary comparison used stock, unsteered inference. [Quality methods and caveats](docs/quality.md) · [Results](results/quality.json)

## Architecture

![Four DGX Sparks in a switchless ring](docs/architecture-4x-spark-copper.svg)

- **Model.** Native FP8, FP4 and BF16 tensors packed for GB10. No extra weight quantization. Weights, tokenizer and optional GLP vectors are separate downloads.
- **Fabric.** Four ranks on four 128 GB GB10 systems, with direct ConnectX-7 links, RoCEv2, traffic class 106 and SparkNet 0.9.3.
- **Capacity.** The server is configured for up to 1,048,576 tokens per request and 64 slots sharing a finite KV pool. This is a configuration ceiling. The release tests used prompts up to about 85K tokens.
- **Interfaces.** OpenAI chat completions, Anthropic messages, optional native Vision, GLP-27 steering, target logprobs and OpenAI prediction-assisted editing.
- **Mixed GLP fix.** All ranks finish the steering mask exchange before launching background Engram communication. Rebuild all ranks together. See the [fault trace and regression design](docs/quality.md).

### What the patch changes

- **Adaptive routing.** Turbo limits the union of active experts per layer and step. It picks a set that covers a calibrated fraction of routing votes, subject to lower and upper bounds. The table of 40 target values is in [runtime flags](#runtime-flags--calibration).
- **Decode and prefill.** The patch changes cache policy during decode, splits certified INT8 head work into 64-row chunks and limits the mHC side stream to small batches. It also fuses GLP prefill operations and balances prompt chunks. Changing the chunk split can change numerical results.
- **Copy-assisted editing.** The drafter can propose up to 63 tokens from text that is likely to repeat. The server verifies proposals. The earlier **334.8 tok/s** figure applies to a copy-friendly edit, not general code generation.
- **Engram.** The balanced layout assigns two heads from each of three groups to every rank. Build the [repacker](tools/engram_v2_repack.cpp) from the instructions in its header and use its source verifier on a new output directory before switching shard sets.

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
  bash -ec "cargo test gate2 && cargo test logprobs_reordered_by_end_early && cargo test test_v7_prediction_parse && cargo build --release"
export ENGINE_DIR="$PWD"
cd "$SPARKFLASH_ROOT"
```

These are selected compatibility tests. The earlier full upstream Rust run had four failures involving sampling and token limits. The [test report](docs/quality.md) lists them. Avoid `--split-compile` on nvcc 13.0.88.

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

Edit the map for your HCA names and subnets, then distribute the same files to the other nodes. With SparkNet installed, validate it with `python3 -m sparknet.cli topology validate "$DS41_RUN_DIR/nodes-ring4.local.json" --transport oneshot-ring4`. Check that each rank can read its own pack, the manifest, tokenizer and auxiliary tables.

### 3. Preview and launch

```bash
bash scripts/launch_ds41.example.sh --dry-run --arm lossless
bash scripts/launch_ds41.example.sh --dry-run --arm turbo
```

The example hostnames, documentation IPs and runtime image are placeholders. For live use, supply four comma-separated SSH aliases in `HOSTS`, four corresponding control addresses with ports in `RING_PEERS`, a preloaded image in `DOCKER_IMAGE` and an existing protected rank-0 key file path in `API_KEY_FILE`. Adjust `VERBS` for the network adapters. The launcher binds HTTP to rank 0 loopback. It requires host networking, host IPC and GPU device access.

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

### OpenAI `prediction` API (Wide-Copy `K=63`)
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

**Shared flags (both arms, set by `scripts/launch_ds41.example.sh`):**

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

**Lossless arm (default, `--arm lossless`) adds:**

```bash
-e DS41_V8_M256_MASK=0x01 -e DS41_V8_MIDM_CLIFFS_MASK=0x4 \
-e DS41_V8_MIDM_GATE_PF_MAX_M=63 -e DS41_V8_PREFILL_V2_MASK=0x2
```

**Turbo arm (`scripts/launch_ds41.example.sh --arm turbo`) adds:**

```bash
-e DS41_OEA_CAP_PROFILE=reg_u52 -e DS41_OEA_VMODE=3 -e DS41_OEA_K0=2 -e DS41_OEA_ALPHA=0.40 \
-e DS41_OEA_SURV_BETA=0.0 -e DS41_TURBO_BF16_RS=1 -e DS41_DRAFT_OEA_CAP=32 \
-e DS41_TURBO_CONCAVE=46,0.90,64,0.28,128,0.28,256 -e DS41_OEA_U_MIN=x0.35 -e DS41_OEA_U_MAX=x1.35 \
-e DS41_OEA_TAU_MASS=0.8602,0.6919,0.7914,0.7975,0.8631,0.8548,0.8675,0.8443,0.8494,0.8761,0.9259,0.8342,0.8468,0.8444,0.6447,0.6713,0.7592,0.7600,0.8203,0.8544,0.7904,0.7679,0.8242,0.7803,0.8726,0.9380,0.9397,0.8613,0.8726,0.8393,0.8926,0.9390,0.8817,0.8149,0.7962,0.7942,0.8998,0.9211,0.9500,0.9460 \
-e DS41_V8_M256_MASK=0x09 -e DS41_V8_W2_SUPER=2 -e DS41_V8_W2_SUPER_PF=0 -e DS41_V8_W2_SUPER_MIN_M=160 \
-e DS41_V8_MIDM_CLIFFS_MASK=0x7 -e DS41_V8_MIDM_GATE_PF_MAX_M=63 \
-e DS41_TURBO_PREFILL=1 -e DS41_V8_PREFILL_V2_MASK=0x3
```

`tools/calibrate_concave_v7.py` fits both `DS41_TURBO_CONCAVE` (from measured decode step timings) and `DS41_OEA_TAU_MASS` (from `DS41_OEA_ADAPT_STATS=1` logs, defaulting to `--u-min x0.35`, `--u-max x1.35`).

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
| `scripts/verify_public_release.py` | Offline security, syntax, and patch-apply hygiene gate |
| `results/` | Current trials, response fingerprints, historical 384-token comparison and earlier aggregate summary |
| `nodes-ring4.example.json` | Example 4-node switchless ConnectX-7 ring map |
| `LICENSE`, `NOTICE`, `LICENSES/` | MIT license & third-party attribution |

---

## Attribution and Prerequisites

- **ds41-fast** by its contributors ([`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)), MIT. This patch extends it. See its original license in [`LICENSES/ds41-fast-MIT.txt`](LICENSES/ds41-fast-MIT.txt).
- **dgx-spark-networking** ([`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking)), Apache-2.0. External build dependency (`SPARKNET_DIR`), not redistributed here.
- **Separate downloads.** DeepSeek-V4.1-Flash model weights (packed for `ds41-fast`) and optional GLP-27 steering vectors. Obtain them from their publishers under their own terms.

See [`NOTICE`](NOTICE) for full details. Agentic Labs additions are MIT-licensed ([`LICENSE`](LICENSE)).
