# Reproducing the SparkFlash tests

**SparkFlash | Methods and demonstration record | 20 December 2026 | Agentic Labs**

## Check the published evidence offline

Start in the SparkFlash repository root. The first command checks output fingerprints, reported rates, the mean KL gate and the source manifest. The second runs the source hygiene check. These commands do not contact the Sparks.

```bash
python3 -B scripts/check_results.py
python3 -B scripts/verify_public_release.py
```

To check patch application, pass the path to a separate clean checkout of ds41-fast at the pinned base. The verifier applies its check to a temporary copy. It requires the Git metadata from a clone.

```bash
python3 -B scripts/verify_public_release.py \\
  --upstream-snapshot "$CLEAN_DS41_FAST"
```

### Data dictionary

| Publication file | What it contains |
|---|---|
| results/build.json | Pins, hashes and deployment verification |
| results/matched.json | Solo, batch, cold, warm and mixed observations |
| results/quality.json | Fingerprints, task pass flags, retrieval, KL statistics |
| results/comparison.json | One historical C32 batch per recipe and mode |
| results/demos.json | Bounded workflow outcomes and timing definitions |
| results/v7_benchmarks_summary.json | Earlier aggregate suite with other output budgets |

The matched records use old and new to distinguish builds before and after the GLP ordering fix. The mode suffix identifies the server arm. C denotes requests in flight. M denotes rows passed to a model computation. These are different units. An unmeasured cell is never a zero.

### What these files cannot reconstruct

The release excludes prompts from user sessions, raw streams, machine addresses, secrets, logit shards and model data. The public data contains per-trial observations. You can recalculate medians and end-to-end rates, but the original stream event times and full KL distributions require new captures.

**Evidence.** [Release manifest](../results/build.json) · [Source checks](../scripts/verify_public_release.py)

---

## Reproduce the speed trials

Use the [build and launch instructions](../README.md#quick-start) to start the fixed engine on a dedicated four-node ring. Pass the GLP and Vision options for the matched client. Verify both model IDs with the model listing on rank 0. Keep the port local. Set DS41_KEY_FILE to the path to the same protected key the server reads.

### One mode per clean start

Run on rank 0. Set the mode on the server before using the matching client label. Use a fresh cache and new filenames for each run. Turbo reaches 64 concurrent requests and can occupy every slot. Do not share the server with other workloads during the run.

```bash
export URL=http://127.0.0.1:8199
export MODE=lossless
python3 -B benchmarks/matched.py --url "$URL" \\
  --api-key-file "$DS41_KEY_FILE" --arm "$MODE" \\
  --out "$MODE-timing.json"
```

Restart in Turbo mode and set MODE to turbo before repeating. The client sends one 64-token warm-up per model ID, then three trials. Each trial runs the three steered solo categories, three cold/repeated pairs and homogeneous batches at C16 and C32. Turbo adds C64. The optional single mixed-ID batch in the data is outside the timing medians.

### Reading a row

The client counts completion tokens from server usage. The underlying streaming helpers fall back to text chunk counts when usage is absent. Use the same server with usage enabled. The matched runner rejects unexpected output counts, incomplete common windows and cache-state mismatches. Early stopping can invalidate a timing run.

Record wall time, common-window length, total output, steady rate, batch rate and median stream rate. Keep a second record of engine flags, hashes, start temperatures, clocks, errors and fabric counters. Repeat boots in both orders to investigate small differences.

**Evidence.** [Matched runner](../benchmarks/matched.py) · [Published observations](../results/matched.json)

---

## Check output and compatibility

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

### Recreate the mixed-stream regression

Use the same dual-ID configuration on a disposable deployment with port 18888. Run on rank 0. The original vulnerable library can fault, so use only the fixed patch and keep recovery access. The harness stops on incomplete streams, invalid overlap or failed health.

```bash
python3 -B benchmarks/test_mixed_glp.py \\
  --key-file "$DS41_KEY_FILE" --rounds 12
```

### Compare earlier output budgets

For the C32 historical scenario use bench_shootout.py with --concurrencies 32 and --batch-tokens 384. For the long generation run use bench_steady.py with --concurrencies 16,32,64 and --max-tokens 1024. Both clients require --url, --arm and --out. Add --api-key-file for authentication. Use the same hardware, model and prompt templates. Keep these runs in separate tables.

**Evidence.** [Retrieval and hash controls](../benchmarks/output_controls.py) · [Gate](../benchmarks/verifiable_gate_32.py)

---

## Recreate the distribution test

This is a separate four-rank diagnostic job. Keep raw trajectories and FP32 shards local. Use the stock model with no GLP vector. First run a Lossless server, then collect a fresh set of trajectories with gen_kl_seqs.py. Install the Python tokenizers package for packing and NumPy for comparison.

```bash
python3 -B benchmarks/gen_kl_seqs.py --collect-url "$URL" \\
  --api-key-file "$DS41_KEY_FILE" --tokenizer "$MODEL_DIR/tokenizer.json" \\
  --jsonl "$WORK/trajectories.jsonl" --pack-dir "$WORK/sequences"
```

Use a new private WORK directory. The generator assigns even-indexed sequences to cal32 and odd ones to val32. Use exactly the same files on every rank and in both modes. Regenerating trajectories can change the results.

### Four offline launches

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

## What the release film demonstrates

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

### Limits of the agent evidence

The ticket site used fictional data and no payment. The browser harness supplied page state and executed the model's selected clicks. The operator passed the Vision diagnosis to Pi. Multiple tab clips were aligned at checkout. The GLP example is a selected pair from several prompts. Some prompts produced identical responses.

The SQL run used one constrained terminal runner with parallel workers and eight report types across eight cities. It checked SELECT queries on six seeded databases. The C64 run started with the fee rule clarified after two C32 errors. Do not infer repository-scale coding speed, independent Pi sessions or a standardized benchmark from this demo.

**Evidence.** [Demonstration summary](../results/demos.json) · [Quality study](quality.md)
