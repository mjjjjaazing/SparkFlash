# Throughput and latency on four DGX Sparks

**SparkFlash | Performance study | 20 December 2026 | Agentic Labs**

## How fast is one request?

DeepSeek V4.1 Flash 1214 generated **91.80 tokens/s** in the single-stream Turbo test. With 64 requests in flight, it delivered **1,248.71 tokens/s combined** during simultaneous generation. A typical stream in that batch ran at 19.18 tokens/s. Choose a concurrency level based on how long an individual user can wait.

### Test design

We tested four 128 GB GB10 systems in a switchless 200 GbE RoCEv2 ring. A client on the coordinator used the loopback HTTP endpoint. We ran the original and fixed library in each mode with the same prompts, 64 server slots, a 16,777,216-token shared KV pool and GLP-27 at 0.65. The main workload requested the steered ID. The separate stock KL test used no steering.

Each configuration received warm-up requests followed by three trials at temperature zero. Each trial included one 256-token generation for each category below. We averaged the three category rates within each trial, then took the median of those three means.

| Solo decode, tok/s | Lossless | Turbo |
|---|---:|---:|
| Prose, submarine cables | 75.24 | 75.19 |
| Code, Python LSM tree | 96.22 | 97.84 |
| Structured output, JSON | 102.30 | 102.36 |
| Median of trial means | **91.25** | **91.80** |

The code prompt asks for a full implementation but the test ends at the token budget. These values measure generation speed. They say nothing about whether the generated program runs. The 334.8 tok/s edit result in the older series used a copy-friendly workload and cannot stand in for solo generation.

**Evidence.** [Trial data](../results/matched.json) · [Client](../benchmarks/matched.py) · [Quality study](quality.md)

---

## What happens at 64 streams?

The client submitted 64 requests through a thread pool. Each produced 256 tokens, yielding 16,384 output tokens per batch. Three trials completed at every reported concurrency. C64 Lossless was outside this run.

| Mode | Streams | Steady | End to end | Per stream |
|---|---:|---:|---:|---:|
| Lossless | 16 | 331.98 | 295.00 | 20.95 |
| Lossless | 32 | 389.31 | 356.78 | 11.97 |
| Turbo | 16 | 615.79 | 508.12 | 39.57 |
| Turbo | 32 | 900.53 | 739.85 | 28.46 |
| Turbo | 64 | **1,248.71** | **1,036.83** | **19.18** |

Rates are tokens/s. Steady and end-to-end columns are aggregate. The right column is the median of three within-batch median decode rates. Each stream uses its own first-output and completion times.

### The three C64 Turbo batches

| Trial | Wall, s | Common window, s | Steady tok/s | End to end |
|---|---:|---:|---:|---:|
| 1 | 15.899 | 9.871 | 1,248.71 | 1,030.52 |
| 2 | 15.802 | 10.332 | 1,240.14 | 1,036.83 |
| 3 | 15.744 | 10.676 | 1,259.02 | 1,040.63 |

The common window starts at the last stream's first text chunk and stops at the first stream's completion. The client weights each stream's chunks by its output token count divided by its chunk count. Uneven chunk sizes introduce estimation error. End-to-end throughput is the total output divided by client wall time, including submission and final completion. In trial 2, 16,384 / 15.802 gives about 1,037 tok/s.

A separate mixed-ID batch reached 1,269.59 steady and 1,057.45 end to end at C64. This single observation is excluded from the three-trial result.

**Evidence.** [Per-batch measurements](../results/matched.json) · [Streaming estimator](../benchmarks/bench_steady.py)

---

## Reading a prompt twice

We generated seeded filler with a passphrase near 63% of the word sequence. Requested sizes approximate token counts. The table uses actual token counts reported by the model. Each cold request reported zero cached tokens. The immediate repeat reported a full prefix hit.

| Mode | Input tokens | Cold tok/s | Cold TTFT | Warm TTFT |
|---|---:|---:|---:|---:|
| Lossless | 10,688 | 10,615 | 1,007 ms | 9.14 ms |
| Lossless | 42,503 | 13,597 | 3,132 ms | 17.85 ms |
| Lossless | 85,070 | 14,114 | 6,027 ms | 29.14 ms |
| Turbo | 10,688 | 10,652 | 1,003 ms | 8.02 ms |
| Turbo | 42,503 | 13,595 | 3,132 ms | 17.08 ms |
| Turbo | 85,070 | **14,133** | **6,019 ms** | **28.31 ms** |

Time to first token (TTFT) runs from request submission to the first nonempty text or reasoning chunk. Cold tok/s divides input tokens by that elapsed time. It includes server and client overhead. We took the median independently for each column.

### Why some material shows 28.99 ms

| Turbo trial | Input | Cold TTFT | Full hit | Cold tok/s |
|---|---:|---:|---:|---:|
| 1 | 85,067 | 6,036.97 ms | 27.76 ms | 14,091 |
| 2 | 85,070 | 6,019.33 ms | 28.99 ms | 14,133 |
| 3 | 85,104 | 6,003.76 ms | 28.31 ms | 14,175 |

Trial 2 gives a roughly 208-fold first-token latency ratio on an identical repeated prompt. The median full-hit result is 28.31 ms. Similar prompts, partial cache hits and fresh sessions may behave differently. All nine cold/warm output fingerprints matched in each mode. A separate visible-answer test was necessary to check retrieval.

**Evidence.** [Raw timing fields](../results/matched.json) · [Visible-answer audit](quality.md)

---

## Comparing five recipes

We ran a separate historical comparison on the same hardware before the mixed steering fix. Each batch used 32 streams, temperature zero, 384 generated tokens per stream and the same prompt templates. Per-run salts changed the exact inputs. The input totals ranged from 3,236 to 3,255 tokens. Each row represents one complete batch.

| Configuration | Time, s | Total tok/s | p95 TTFT | PSE |
|---|---:|---:|---:|---:|
| SparkFlash Turbo | 17.803 | 690.22 | 1,166 ms | 0 |
| pico E22 | 25.792 | 476.42 | 5,666 ms | 0 |
| spark-ds41f 1126 | 31.829 | 386.07 | 1,780 ms | 101 |
| SparkFlash Lossless | 35.406 | 347.06 | 1,518 ms | 0 |
| ds41-fast 0.7.7 | 39.904 | 307.94 | 1,593 ms | 0 |
| MiaAI 1.5.2 | 64.401 | 190.80 | 9,453 ms | 209 |

Five recipes yield six rows because we tested two SparkFlash modes. Turbo completed 12,288 tokens 7.989 seconds sooner than pico E22 and delivered 1.45 times its aggregate rate. Among the lossless rows, spark-ds41f had the highest aggregate rate. Its 386.07 tok/s exceeded our 347.06 tok/s. The reported p95 uses the harness's sorted index, floor of 0.95 times 31.

### What the ranking covers

Pico E22, MiaAI and our Turbo mode used approximate routing. There is no matched cross-engine quality score. PSE is the absolute change in packet sequence error counters across each full run, not an attribution to a particular batch. Two runs had nonzero counts. The timing table cannot isolate transport effects or establish a universal winner.

The separate earlier 1,024-token steady test reached 1,103.01 aggregate tok/s in Turbo at C64. Both the build and output length changed in the 256-token study. Do not treat the gap as a speedup.

**Evidence.** [Batch totals](../results/comparison.json) · [Earlier summary](../results/v7_benchmarks_summary.json) · [Harness](../benchmarks/bench_shootout.py)

---

## Did the GLP fix change speed?

We changed the order of the GLP mask exchange relative to Engram prefetch. The matched runs used the original and fixed libraries with the same server executable. Rates below use the same 256-token workload. A positive change means more tokens per second.

| Workload | Original | Fixed | Change |
|---|---:|---:|---:|
| Lossless solo | 91.78 | 91.25 | −0.57% |
| Lossless C16 steady | 331.88 | 331.98 | +0.03% |
| Lossless C16 end to end | 305.37 | 295.00 | −3.39% |
| Lossless C32 steady | 391.22 | 389.31 | −0.49% |
| Turbo solo | 91.74 | 91.80 | +0.07% |
| Turbo C16 steady | 610.54 | 615.79 | +0.86% |
| Turbo C16 end to end | 531.28 | 508.12 | −4.36% |
| Turbo C32 steady | 887.77 | 900.53 | +1.44% |
| Turbo C32 end to end | 750.99 | 739.85 | −1.48% |
| Turbo C64 steady | 1,252.19 | 1,248.71 | −0.28% |
| Turbo C64 end to end | 1,024.13 | 1,036.83 | +1.24% |

C16 end-to-end throughput declined in all three pairs for both modes. The previous Turbo comparison moved in the opposite direction. A change in the common decode rate alone cannot explain the difference. More runs should separate prompt processing, scheduling and the last streams to finish.

We used one engine start per configuration, in order of original Lossless, fixed Lossless, fixed Turbo and original Turbo. GPU starting temperatures differed. The first Lossless run started at 46–52 °C and the second at 57–59 °C. These measurements do not establish causality or a fresh noise floor. Cold prefill medians changed by less than 0.75% across the measured lengths.

**Evidence.** [Matched trials](../results/matched.json) · [Library identifiers](../results/build.json) · [Reproduction guide](reproduce.md)
