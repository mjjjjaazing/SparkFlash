# Throughput and latency on four DGX Sparks

**SparkFlash v9 | Performance study | 21 December 2026 | Agentic Labs**

## How much faster is v9?

Rebasing onto `ds41-fast v0.9.0` (`2e98b754`) compiled with side-by-side **CUDA 13.5.79 (`PTX 9.1/9.2`)** and stacking our verified Lossless concave auction, `M=65..96` CTA wave-ordering, C1 `wq_b`/DSpark L2 prefetch, and `PAIRED_32K + W2_DECOUPLED_TX=2` prefill raised **both** Lossless and Turbo across single-stream decode, concurrent steady throughput, and cold prefill on the same four DGX Sparks.

### 1,024-token steady throughput (`v9` vs `v8`)

| C | v8 Lossless steady | **v9 Lossless steady** | v9 LL change | v8 Turbo mean | **v9 Turbo steady** | v9 Turbo change |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 214.19 | **223.26** | +4.23% | 421.21 | **425.08** | +0.92% |
| 16 | 293.60 | **309.58** | +5.44% | 599.95 | **606.19** | +1.04% |
| 32 | 370.28 | **446.18** | **+20.50%** | 842.47 | **887.32** | **+5.32%** |
| 64 | 444.29 | **543.37** | **+22.30%** | 1,218.70 | **1,277.03** | **+4.79%** |

| C | v9 LL end to end | v9 LL p95 TTFT | v9 Turbo end to end | v9 Turbo p95 TTFT | v9 Turbo med/stream |
|---:|---:|---:|---:|---:|---:|
| 8 | 214.29 | 593.7 ms | 376.96 | 600.6 ms | 52.75 |
| 16 | 295.03 | 490.5 ms | 554.36 | 475.7 ms | 37.84 |
| 32 | 418.00 | **951.1 ms** | 800.59 | 911.5 ms | 27.50 |
| 64 | 521.44 | 2,097.6 ms | **1,150.13** | 1,832.7 ms | 19.43 |

At C64, v9 Turbo delivered **1,277.03 tok/s steady** and **1,150.13 tok/s end-to-end**, with `16/16` ConnectX-7 `packet_seq_err` counters unchanged at `0`.

### Fixed-length 256-token Sonar 1.1.0 (`v9` Lossless)

Pre-cooled `41–46 °C`, `60 s` warm-up + `300 s × 10` windows, thinking off, GLP off, EOS masked (`1,410` requests, `0` failed, `0` numerical faults, `16/16` `packet_seq_err = 0`).

| Case | v8 Lossless | **v9 Lossless** | Change vs v8 | TTFT p50 | TPOT p50 |
|---|---:|---:|---:|---:|---:|
| `c1` (`T=0`) | 83.35 | **89.71 ± 2.22** | **+7.63%** | 67.25 ms | 11.320 ms |
| `sampled1` (`T=1`) | 82.79 | **89.45 ± 2.28** | **+8.04%** | 67.07 ms | 11.260 ms |
| `c8` (`T=0`) | 199.60 | **199.62 ± 1.84** | +0.01% | 143.08 ms | 40.294 ms |
| `c16` (`T=0`) | 255.79 | **258.38 ± 1.71** | +1.01% | 179.65 ms | 62.769 ms |
| `c32` (`T=0`) | 318.16 | **343.98 ± 2.01** | **+8.12%** | 243.38 ms | 93.175 ms |

### Cold prefill and repeated prefix (`v9`)

| Prompt | v8 Lossless | **v9 Lossless** | v8 Turbo | **v9 Turbo** |
|---|---:|---:|---:|---:|
| ~10.7K cold | 9,841.0 | **10,270.0** | 10,223.3 | **10,525.9** |
| ~42.5K cold | 13,604.2 | **14,301.0** | 14,169.6 | **14,935.4** |
| ~85.1K cold | 14,315.2 | **15,064.6** | 15,029.2 | **15,840.7** |
| 23.4K cached warm TTFT | 20.84 ms | **11.82 ms** | 18.40 ms | **11.69 ms** |

In a controlled 3-way Lossless prefill A/B with fixed nonce, enabling `DS41_W2_DECOUPLED_TX=2 + DS41_PREFILL_PAIRED_32K_W1W3=1` raised `42.5K` cold prefill from `12,993.1` to **`14,344.7 tok/s`** (`+10.4%`) and `85.1K` to **`15,116.7 tok/s`** (`3/3` needles, bit-identical SHAs across arms).

**Evidence.** [v9 summary](../results/v9_benchmarks_summary.json) · [Streaming client](../benchmarks/bench_steady.py) · [Prefill client](../benchmarks/ab_c1_prefill.py) · [Arithmetic check](../scripts/check_results.py)

---

## Historical v8 series

### How much faster was v8?

On the same 1,024-token workload, v8 Turbo produced **1,218.70 tokens/s combined** at 64 streams. v7.1 Turbo produced 1,108.38 tokens/s. That is 9.95% more. The gain was 8.23% to 11.74% at 8, 16, 32 and 64 streams. A typical stream at C64 ran at 18.37 tokens/s, up from 16.76.

### Test design

We tested four 128 GB GB10 systems in a switchless 200 GbE RoCEv2 ring, with GPU clocks capped at 2,200 MHz. A client on the coordinator used the loopback HTTP endpoint. Each batch sent C requests at temperature zero and asked for 1,024 output tokens each. All streams reached the limit.

We ran v7.1 Turbo once and v8 Turbo twice, all on 20 December 2026. v8 Lossless ran once. The v8 Turbo figure is the plain mean of the two runs. Steady throughput counts tokens in the common window while every stream is generating. End-to-end throughput is total output divided by client wall time.

| C | v7.1 Turbo steady | v8 Turbo run 1 | v8 Turbo run 2 | v8 Turbo mean | Change |
|---:|---:|---:|---:|---:|---:|
| 8 | 389.18 | 412.73 | 429.70 | 421.21 | +8.23% |
| 16 | 536.92 | 591.68 | 608.21 | 599.95 | +11.74% |
| 32 | 764.86 | 842.62 | 842.32 | 842.47 | +10.15% |
| 64 | 1,108.38 | 1,230.75 | 1,206.66 | **1,218.70** | **+9.95%** |

| C | v7.1 Turbo end to end | v8 Turbo mean end to end | Change | v8 Lossless steady | v8 Lossless end to end |
|---:|---:|---:|---:|---:|---:|
| 8 | 344.54 | 376.62 | +9.31% | 214.19 | 203.03 |
| 16 | 497.91 | 539.00 | +8.25% | 293.60 | 278.87 |
| 32 | 689.43 | 767.38 | +11.31% | 370.28 | 352.77 |
| 64 | 994.39 | 1,097.61 | +10.38% | 444.29 | 438.46 |

Rates are tokens/s. The two v8 Turbo runs differed by up to 4.0% of their mean, at C8, and by 2.0% at C64. Every v8 Turbo run was above v7.1 at every concurrency. v7.1 has one run, so we cannot give its spread.

At C64, v8 Lossless delivered 444.29 tokens/s steady, 36% of v8 Turbo. Lossless keeps every routed expert. Choose it when you need repeatable output.

**Evidence.** [v8 summary](../results/v8_benchmarks_summary.json) · [Streaming client](../benchmarks/bench_steady.py) · [Arithmetic check](../scripts/check_results.py)

---

## First token under burst

All requests in a batch arrive at once. The first token waits for the whole burst to be prefilled. v8 adds a 4 ms admission slide so close arrivals can share one prefill.

| C | v7.1 p50 | v8 run 1 p50 | v8 run 2 p50 | v8 Lossless p50 | v7.1 p95 | v8 run 1 p95 | v8 run 2 p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 561.1 | 601.6 | 621.9 | 615.7 | 562.1 | 601.9 | 623.0 |
| 16 | 504.8 | 468.8 | 466.4 | 498.1 | 505.2 | 469.3 | 468.5 |
| 32 | 1,268.2 | 536.0 | 519.3 | 519.8 | 1,270.2 | 955.8 | 943.4 |
| 64 | 995.7 | 1,534.5 | 1,048.7 | 1,674.9 | 2,060.1 | 2,044.8 | 2,102.2 |

Times are milliseconds. C32 improved most: the v7.1 median of 1,268.2 ms fell to 536.0 and 519.3 ms. C16 improved by 36 to 38 ms. C8 got slower by 40 to 61 ms. At C64 v8 did not improve. Its medians were 1,534.5 and 1,048.7 ms against 995.7 ms, and its 95th percentiles were 2,044.8 and 2,102.2 ms against 2,060.1 ms.

The C64 result depends on how the 64 arrivals split into prefill groups. A development build with the same prefill path reached a C64 median of 711.4 ms and a 95th percentile of 1,448.2 ms in one run. Its steady throughput was 1,159.56 tokens/s. That build is not the released one, and we could not reproduce the split in the two final runs. Treat C64 burst latency as unresolved.

**Evidence.** [Per-run TTFT](../results/v8_benchmarks_summary.json)

---

## Reading a long prompt

We sent seeded filler prompts of 10,678, 42,489 and 85,076 tokens with no cached prefix. Rate is input tokens divided by time to first token. Each arm ran each prompt once.

| Input tokens | v7.1 Turbo | v8 Lossless | v8 Turbo | Turbo change |
|---:|---:|---:|---:|---:|
| 10,678 | 9,687.1 | 9,841.0 | 10,223.3 | +5.54% |
| 42,489 | 13,302.4 | 13,604.2 | 14,169.6 | +6.52% |
| 85,076 | 14,051.3 | 14,315.2 | **15,029.2** | **+6.96%** |

Rates are tokens/s. At 85,076 tokens, v8 Turbo reached its first token in 5,660.73 ms against 6,054.66 ms for v7.1. v8 Lossless was 1.59% to 2.27% faster than v7.1 Turbo with exact arithmetic.

A later v8 Turbo pass sent the same three sizes again, also with no cached tokens. It measured 11,706.3, 14,815.6 and 15,218.0 tokens/s. The engine had already run the first pass. This second pass has no v7.1 counterpart from the same day.

The prefill client also checks whether a short answer contains an inserted passphrase. It reads a capped output and is not a retrieval score. Use the 97,701-token needle in the [quality study](quality.md#long-context-and-interfaces) instead.

### Repeating a 23,437-token prompt

| Arm | Cold first token | Repeat first token | Ratio |
|---|---:|---:|---:|
| v7.1 Turbo | 1,891.41 ms | 22.17 ms | 85.31 |
| v8 Lossless | 1,822.09 ms | 20.84 ms | 87.43 |
| v8 Turbo | 1,775.84 ms | **18.40 ms** | **96.51** |

The repeat returned the same output hash as the cold request in every arm. v8 Turbo cut the repeat time by 17.0%.

**Evidence.** [Prefill and cache rows](../results/v8_benchmarks_summary.json) · [Client](../benchmarks/ab_c1_prefill.py)

---

## One request at a time

Greedy single-stream decode did not change. We warmed each server, then ran seven prompts at temperature zero.

| Prompt | v7.1 Turbo | v8 Turbo | Change | v8 Lossless |
|---|---:|---:|---:|---:|
| Math, short answer | 111.28 | 111.44 | +0.14% | 109.30 |
| Prose, 512 tokens | 68.24 | 68.41 | +0.25% | 68.51 |
| Code, 512 tokens | 92.58 | 92.61 | +0.03% | 92.77 |
| Code, 1,536 tokens | 112.35 | 112.20 | −0.13% | 112.46 |
| Structured, 512 tokens | 91.59 | 91.30 | −0.32% | 91.19 |
| Code, no reasoning | 137.46 | 137.10 | −0.26% | 137.32 |
| Copy-friendly edit | 333.29 | 325.08 | −2.46% | 338.23 |

Rates are tokens/s, one run each. All seven output hashes were identical across v7.1 Turbo, v8 Turbo and v8 Lossless. The edit drop comes with fewer accepted tokens per step in v8 Turbo, 23.724 against 24.571.

### Sampled edits with a prediction

v8 extends copy-assisted drafting to temperature above zero. We sent one edit request at temperature 1.0 with seed 42, once without and once with the expected text as an OpenAI `prediction`.

| v8 Turbo, temperature 1.0 | Tokens | Steps | Tokens per step | tok/s |
|---|---:|---:|---:|---:|
| No prediction | 119 | 17 | 7.0 | 191.74 |
| With prediction | 119 | 5 | 23.8 | **456.76** |

The prediction made the request 2.38 times faster. Both outputs had the same hash. This is one request with a prediction that matches the output well. A poor prediction gives little or no gain.

With greedy decoding, the same edit ran at 325.1 tokens/s without a prediction and 510.49 tokens/s when the prediction was the exact answer. All four greedy variants returned the same hash. An invalid prediction type returned HTTP 400.

**Evidence.** [Prediction rows](../results/v8_benchmarks_summary.json) · [C1 client](../benchmarks/ab_c1_prefill.py)

---

## 384-token batches

The shootout client ran one v8 Turbo batch at each of 8, 16 and 32 streams with 384 output tokens per stream.

| C | Wall, s | Total tok/s | Median per stream | p50 TTFT | p95 TTFT |
|---:|---:|---:|---:|---:|---:|
| 8 | 8.160 | 376.46 | 54.08 | 605.05 ms | 606.29 ms |
| 16 | 11.232 | 547.02 | 39.07 | 466.93 ms | 470.09 ms |
| 32 | 16.547 | 742.61 | 26.77 | 509.03 ms | 1,416.29 ms |

The historical v7 comparison below used the same C32 shape and recorded 17.803 s for SparkFlash Turbo. That was a different day and build, with other prompt salts. We did not rerun the other recipes on v8.

**Evidence.** [Shootout rows](../results/v8_benchmarks_summary.json) · [Harness](../benchmarks/bench_shootout.py)

---

## Historical v7 series

The sections below describe v7 and its GLP fix. They used 256 output tokens per stream and three trials per configuration. Do not compare these numbers with the 1,024-token v8 results above.

### How fast is one request?

DeepSeek V4.1 Flash 1214 generated **91.80 tokens/s** in the single-stream Turbo test. With 64 requests in flight, it delivered **1,248.71 tokens/s combined** during simultaneous generation. A typical stream in that batch ran at 19.18 tokens/s. Choose a concurrency level based on how long an individual user can wait.

#### Test design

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

### What happens at 64 streams?

The client submitted 64 requests through a thread pool. Each produced 256 tokens, yielding 16,384 output tokens per batch. Three trials completed at every reported concurrency. C64 Lossless was outside this run.

| Mode | Streams | Steady | End to end | Per stream |
|---|---:|---:|---:|---:|
| Lossless | 16 | 331.98 | 295.00 | 20.95 |
| Lossless | 32 | 389.31 | 356.78 | 11.97 |
| Turbo | 16 | 615.79 | 508.12 | 39.57 |
| Turbo | 32 | 900.53 | 739.85 | 28.46 |
| Turbo | 64 | **1,248.71** | **1,036.83** | **19.18** |

Rates are tokens/s. Steady and end-to-end columns are aggregate. The right column is the median of three within-batch median decode rates. Each stream uses its own first-output and completion times.

#### The three C64 Turbo batches

| Trial | Wall, s | Common window, s | Steady tok/s | End to end |
|---|---:|---:|---:|---:|
| 1 | 15.899 | 9.871 | 1,248.71 | 1,030.52 |
| 2 | 15.802 | 10.332 | 1,240.14 | 1,036.83 |
| 3 | 15.744 | 10.676 | 1,259.02 | 1,040.63 |

The common window starts at the last stream's first text chunk and stops at the first stream's completion. The client weights each stream's chunks by its output token count divided by its chunk count. Uneven chunk sizes introduce estimation error. End-to-end throughput is the total output divided by client wall time, including submission and final completion. In trial 2, 16,384 / 15.802 gives about 1,037 tok/s.

A separate mixed-ID batch reached 1,269.59 steady and 1,057.45 end to end at C64. This single observation is excluded from the three-trial result.

**Evidence.** [Per-batch measurements](../results/matched.json) · [Streaming estimator](../benchmarks/bench_steady.py)

---

### Reading a prompt twice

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

#### Why some material shows 28.99 ms

| Turbo trial | Input | Cold TTFT | Full hit | Cold tok/s |
|---|---:|---:|---:|---:|
| 1 | 85,067 | 6,036.97 ms | 27.76 ms | 14,091 |
| 2 | 85,070 | 6,019.33 ms | 28.99 ms | 14,133 |
| 3 | 85,104 | 6,003.76 ms | 28.31 ms | 14,175 |

Trial 2 gives a roughly 208-fold first-token latency ratio on an identical repeated prompt. The median full-hit result is 28.31 ms. Similar prompts, partial cache hits and fresh sessions may behave differently. All nine cold/warm output fingerprints matched in each mode. A separate visible-answer test was necessary to check retrieval.

**Evidence.** [Raw timing fields](../results/matched.json) · [Visible-answer audit](quality.md)

---

### Comparing five recipes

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

#### What the ranking covers

Pico E22, MiaAI and our Turbo mode used approximate routing. There is no matched cross-engine quality score. PSE is the absolute change in packet sequence error counters across each full run, not an attribution to a particular batch. Two runs had nonzero counts. The timing table cannot isolate transport effects or establish a universal winner.

The separate earlier 1,024-token steady test reached 1,103.01 aggregate tok/s in Turbo at C64. Both the build and output length changed in the 256-token study. Do not treat the gap as a speedup.

**Evidence.** [Batch totals](../results/comparison.json) · [Earlier summary](../results/v7_benchmarks_summary.json) · [Harness](../benchmarks/bench_shootout.py)

---

### Did the GLP fix change speed?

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
