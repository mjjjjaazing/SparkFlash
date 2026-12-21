# Reproducing the SparkFlash tests

**SparkFlash v9 | Methods and demonstration record | 21 December 2026 | Agentic Labs**

## Check the published evidence offline

Start in the SparkFlash repository root. The first command checks the v7 trials, the v8 summary, the v9 summary and the source manifest. For v9 it recomputes all steady and prefill rates, deltas against v8, Sonar 1.1.0 request sums, all 266,833,920-logit bitwise 0-ULP KL checks, and quality gates. The second runs the source hygiene check. These commands do not contact the Sparks.

```bash
python3 -B scripts/check_results.py
python3 -B scripts/verify_public_release.py
```

To check patch application, pass the path to a separate clean checkout of ds41-fast at `2e98b75474b2ee64442a08812d5720d884ecd0fc`. The verifier applies its check to a temporary copy. It requires the Git metadata from a clone.

```bash
python3 -B scripts/verify_public_release.py \
  --upstream-snapshot "$CLEAN_DS41_FAST"
```

### Data dictionary

| Publication file | What it contains |
|---|---|
| results/v9_benchmarks_summary.json | v9 Lossless & Turbo 1,024-token steady, Sonar 1.1.0 fixed-length 256, cold prefill A/B, 0-ULP KL and quality gates |
| results/v8_benchmarks_summary.json | Historical v7.1 anchor, two v8 Turbo runs and their mean, v8 Lossless, prefill, prediction, KL and quality gates |
| results/build.json | Pins, hashes and verification counts for v9 (plus v8 and v7 historical records) |
| results/matched.json | Historical v7 256-token solo, batch, cold, warm and mixed observations |
| results/quality.json | Historical v7 fingerprints, task pass flags, retrieval, KL statistics |
| results/comparison.json | One historical C32 batch per recipe and mode |
| results/demos.json | Bounded workflow outcomes and timing definitions |
| results/v7_benchmarks_summary.json | Earlier v7 aggregate suite with other output budgets |

In the v8 summary, `c8` to `c64` name concurrency, the number of requests in flight. M names rows passed to a model computation. These are different units. Keys under `cold_prefill` are actual prompt token counts. `v8_vs_v71_pct` holds percent changes rounded to two decimals. An unmeasured cell is absent, never a zero.

### What these files cannot reconstruct

The release excludes prompts from user sessions, raw streams, machine addresses, secrets, logit shards and model data. The v8 summary holds one row per batch, not per stream. You can recompute rates, means and changes, but stream event times and full KL distributions require new captures.

**Evidence.** [Release manifest](../results/build.json) · [Source checks](../scripts/verify_public_release.py)

---

## Reproduce the v8 speed runs

Use the [build and launch instructions](../README.md#quick-start) to start v8 on a dedicated four-node ring. Record the model ID the client detects. Keep the port local. Set DS41_KEY_FILE to the path of the same protected key the server reads. Lock GPU clocks the same way on every rank and record them.

### One arm per clean start

Run on rank 0. Start the arm, warm it, then run the steady client. Use new filenames for each run. Do not share the server with other workloads.

```bash
export URL=http://127.0.0.1:8199
export ARM=turbo
python3 -B benchmarks/bench_steady.py --url "$URL" --arm "$ARM" \
  --api-key-file "$DS41_KEY_FILE" --concurrencies 8,16,32,64 \
  --max-tokens 1024 --out "$ARM-steady-1.json"
python3 -B benchmarks/ab_c1_prefill.py --url "$URL" --arm "$ARM" \
  --api-key-file "$DS41_KEY_FILE" --include-v6-c1 \
  --prefill-lens 8192,32768,65536 --out "$ARM-ab.json"
```

Repeat the steady client for a second Turbo run. Restart with `--arm lossless` and repeat once. To compare against v7.1, build the earlier release at its pinned commit and run the same commands on the same day.

The prefill lengths are requested sizes. The reported prompt sizes were 10,678, 42,489 and 85,076 tokens. The A/B client also runs seven warmed C1 prompts and a repeated 23,437-token prompt.

### Reading a row

The steady client counts completion tokens from server usage and rejects incomplete batches. Record wall time, the common window, total output, steady rate, end-to-end rate and per-stream median. Keep a second record of engine flags, library and server hashes, start temperatures, clocks and fabric counters.

Burst first-token latency at C64 varied between runs on the same build. Report every run, not the best one.

**Evidence.** [Steady client](../benchmarks/bench_steady.py) · [Prefill and C1 client](../benchmarks/ab_c1_prefill.py) · [Published rows](../results/v8_benchmarks_summary.json)

---

## Check v8 output and compatibility

With the same deployment, run the numeric gate, the Vision and Anthropic smoke tests and the mixed stream regression.

```bash
python3 -B benchmarks/verifiable_gate_32.py --url "$URL" \
  --model DeepSeek-V4.1-Flash-1214 --max-tokens 1536 \
  --api-key-file "$DS41_KEY_FILE" --out "$ARM-tasks.json"
python3 -B benchmarks/smoke_vision_and_c1.py "$URL" "$ARM-vision.json" \
  --api-key-file "$DS41_KEY_FILE"
python3 -B benchmarks/smoke_anthropic.py "$URL" --api-key-file "$DS41_KEY_FILE"
python3 -B benchmarks/test_mixed_glp.py --key-file "$DS41_KEY_FILE" --rounds 8
```

The mixed stream harness targets port 18888. Run it only on a disposable deployment on that port, with recovery access. Turbo used 8 rounds and Lossless 4. The numeric gate accepts 32/32. The 97,701-token needle and the 17-request compatibility suite are not part of this release. The quality study describes what they check.

**Evidence.** [Gate](../benchmarks/verifiable_gate_32.py) · [Mixed stream regression](../benchmarks/test_mixed_glp.py)

---

## Recreate the v8 distribution tests

Follow the [v7 procedure below](#recreate-the-distribution-test) to generate sequences, launch four offline ranks and collect shards. For v8, collect these candidate and reference pairs with the same sequence files.

| Candidate | Reference | Rows per step | Steps |
|---|---|---:|---:|
| v8 Lossless | Lossless reference | 8 | 4 |
| v8 Lossless | Lossless reference | 2 | 16 |
| v8 Turbo | v8 Turbo, v8 kernel flags off | 8 | 4 |
| v8 Turbo | Lossless reference | 8 | 4 |
| v8 Turbo | Lossless reference | 2 | 16 |

Rows per step are per sequence. With 32 sequences, 8 rows give M=256 and 2 rows give M=64. Set `DS41_KL_EVAL_ROWS` and `DS41_KL_EVAL_STEPS` to match on both sides of each pair. A mismatched layout compares different positions and produces a meaningless KL. One such run in our record returned 20.598150.

The prefill comparisons need long sequences: two of 14,208 tokens and four of 4,096 tokens, with GLP loaded and the Turbo prefill path on and off. Expect 64 and 128 rows. Gate Lossless and flags-off pairs on exactly zero, decode Turbo on a mean of 0.10 and prefill Turbo on 0.02.

```bash
python3 -B benchmarks/compare_ds41_kl.py \
  --ref "$WORK/$SPLIT-lossless" --cand "$WORK/$SPLIT-v8-turbo"
```

**Evidence.** [Comparator](../benchmarks/compare_ds41_kl.py) · [Sequence generator](../benchmarks/gen_kl_seqs.py)

---

## Historical v7 series

The sections below reproduce the v7 256-token matched study, its controls and the release film. Keep their results in separate tables from v8.

### Reproduce the speed trials

Use the [build and launch instructions](../README.md#quick-start) to start the fixed engine on a dedicated four-node ring. Pass the GLP and Vision options for the matched client. Verify both model IDs with the model listing on rank 0. Keep the port local. Set DS41_KEY_FILE to the path to the same protected key the server reads.

#### One mode per clean start

Run on rank 0. Set the mode on the server before using the matching client label. Use a fresh cache and new filenames for each run. Turbo reaches 64 concurrent requests and can occupy every slot. Do not share the server with other workloads during the run.

```bash
export URL=http://127.0.0.1:8199
export MODE=lossless
python3 -B benchmarks/matched.py --url "$URL" \\
  --api-key-file "$DS41_KEY_FILE" --arm "$MODE" \\
  --out "$MODE-timing.json"
```

Restart in Turbo mode and set MODE to turbo before repeating. The client sends one 64-token warm-up per model ID, then three trials. Each trial runs the three steered solo categories, three cold/repeated pairs and homogeneous batches at C16 and C32. Turbo adds C64. The optional single mixed-ID batch in the data is outside the timing medians.

#### Reading a row

The client counts completion tokens from server usage. The underlying streaming helpers fall back to text chunk counts when usage is absent. Use the same server with usage enabled. The matched runner rejects unexpected output counts, incomplete common windows and cache-state mismatches. Early stopping can invalidate a timing run.

Record wall time, common-window length, total output, steady rate, batch rate and median stream rate. Keep a second record of engine flags, hashes, start temperatures, clocks, errors and fabric counters. Repeat boots in both orders to investigate small differences.

**Evidence.** [Matched runner](../benchmarks/matched.py) · [Published observations](../results/matched.json)

---

### Check output and compatibility

With the same isolated fixed deployment, run the output controls after timing. The controls send the same three parity prompts separately and concurrently. The Turbo pass repeats the pairs with target logprobs. Then each long prompt runs at 32 and 512 tokens. Inspect visible text counts and exact answers separately from reasoning.

```bash
python3 -B benchmarks/output_controls.py --url "$URL" \\
  --arm "$MODE" --api-key-file "$DS41_KEY_FILE" \\
  --out "$MODE-controls.json"
python3 -B benchmarks/verifiable_gate_32.py --url "$URL" \\
  --model DeepSeek-V4.1-Flash-1214 --max-tokens 1536 \\
  --api-key-file "$DS41_KEY_FILE" --out "$MODE-tasks.json"
```

The numeric gate accepts 32/32. The output controls collect observations and do not silently classify a changed Turbo answer as a wrong answer. Compare the returned fingerprints with the matching solo reference. Collect enough output to answer before scoring retrieval.

#### Recreate the mixed-stream regression

Use the same dual-ID configuration on a disposable deployment with port 18888. Run on rank 0. The original vulnerable library can fault, so use only the fixed patch and keep recovery access. The harness stops on incomplete streams, invalid overlap or failed health.

```bash
python3 -B benchmarks/test_mixed_glp.py \\
  --key-file "$DS41_KEY_FILE" --rounds 12
```

#### Compare earlier output budgets

For the C32 historical scenario use bench_shootout.py with --concurrencies 32 and --batch-tokens 384. For the long generation run use bench_steady.py with --concurrencies 16,32,64 and --max-tokens 1024. Both clients require --url, --arm and --out. Add --api-key-file for authentication. Use the same hardware, model and prompt templates. Keep these runs in separate tables.

**Evidence.** [Retrieval and hash controls](../benchmarks/output_controls.py) · [Gate](../benchmarks/verifiable_gate_32.py)

---

### Recreate the distribution test

This is a separate four-rank diagnostic job. Keep raw trajectories and FP32 shards local. Use the stock model with no GLP vector. First run a Lossless server, then collect a fresh set of trajectories with gen_kl_seqs.py. Install the Python tokenizers package for packing and NumPy for comparison.

```bash
python3 -B benchmarks/gen_kl_seqs.py --collect-url "$URL" \\
  --api-key-file "$DS41_KEY_FILE" --tokenizer "$MODEL_DIR/tokenizer.json" \\
  --jsonl "$WORK/trajectories.jsonl" --pack-dir "$WORK/sequences"
```

Use a new private WORK directory. The generator assigns even-indexed sequences to cal32 and odd ones to val32. Use exactly the same files on every rank and in both modes. Regenerating trajectories can change the results.

#### Four offline launches

Run Lossless and Turbo separately for each split. Use the four-rank launch settings with a read-only mount of the generated directory at /klseqs and a separate writable /save mount. The example serving launcher does not add these mounts. Adapt its dry-run output for a disposable diagnostic container on each rank. Set these variables on every rank, changing the split and output prefix each time.

```text
DS41_KL_EVAL_LIST=/klseqs/val32.list
DS41_KL_EVAL_OUT=/save/val32-lossless
DS41_KL_EVAL_ROWS=8    DS41_KL_EVAL_STEPS=4
DS41_SPEC_K=0          DS41_PREFIX_PARK=0
DS41_KV_TOKENS=8388608 DS41_ENGRAM_CACHE_MIB=4096
```

Every rank exits after writing one shard. Collect all four shards per prefix into the same local directory. Reject missing or mismatched rows. For each of val32 and cal32, set SPLIT and run the comparator. Check the printed mean against 0.10 for both splits.

```bash
python3 -B benchmarks/compare_ds41_kl.py \\
  --ref "$WORK/$SPLIT-lossless" --cand "$WORK/$SPLIT-turbo"
```

**Evidence.** [Sequence generator](../benchmarks/gen_kl_seqs.py) · [Comparator](../benchmarks/compare_ds41_kl.py)

---

### What the release film demonstrates

The release film uses a real Pi session, a design brief and edited browser recordings. It is not a continuous benchmark. The visualizer host provides the canvas, timing and precomputed audio features. DeepSeek generated the drawing function.

| Demonstration | Observed outcome |
|---|---|
| Single-agent Pi write | 155 lines of JavaScript, 2,343 output tokens |
| Write call | 18.205 seconds across the response stream |
| Vision | Identified $196 instead of $98 for two $49 tickets |
| Code repair | Four checkout tests passed after the edit |
| Browser | Two and eight aligned checkout verifications |
| SQL workers, C32 | 30 passed initially, two after clarification |
| SQL workers, C64 | 64 reports passed six checks each in 14.43 s |

The write time measures the interval from the first to last response event at the local bridge. It excludes prompt entry, reading the brief, the syntax check and rendering. We compared the saved visualizer file byte for byte with the write tool arguments. The screen was cropped and graded for release.

#### Limits of the agent evidence

The ticket site used fictional data and no payment. The browser harness supplied page state and executed the model's selected clicks. The operator passed the Vision diagnosis to Pi. Multiple tab clips were aligned at checkout. The GLP example is a selected pair from several prompts. Some prompts produced identical responses.

The SQL run used one constrained terminal runner with parallel workers and eight report types across eight cities. It checked SELECT queries on six seeded databases. The C64 run started with the fee rule clarified after two C32 errors. Do not infer repository-scale coding speed, independent Pi sessions or a standardized benchmark from this demo.

**Evidence.** [Demonstration summary](../results/demos.json) · [Quality study](quality.md)
