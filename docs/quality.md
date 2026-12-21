# Output quality and reliability

**SparkFlash v9 | Quality study | 21 December 2026 | Agentic Labs**

## v9 Lossless exactness and separated Turbo gates

We evaluated all 129,280 logits per position in float64 AND checked exact `uint32` IEEE-754 bit equality (`bit_diffs`) against unmodified stock `ds41-fast v0.9.0` (`2e98b754`) built with the same CUDA 13.5.79 toolchain.

| Comparison (vs unmodified stock `v0.9.0`) | Rows | Logits | Mean KL | Max KL | Top-1 | Bit diffs | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| v9 Lossless, M=4 | 16 | 2,068,480 | **0.000000** | 0.000000 | 100.00% | **0** | Pass |
| v9 Lossless, M=64 | 256 | 33,095,680 | **0.000000** | 0.000000 | 100.00% | **0** | Pass |
| v9 Lossless, M=96 (GLP-OFF, `WOB_WAVE_ORDER=1`) | 384 | 49,643,520 | **0.000000** | 0.000000 | 100.00% | **0** | Pass |
| v9 Lossless, M=96 (GLP-ON, `WOB_WAVE_ORDER=1`) | 384 | 49,643,520 | **0.000000** | 0.000000 | 100.00% | **0** | Pass |
| v9 Lossless, M=256 | 1,024 | 132,382,720 | **0.000000** | 0.000000 | 100.00% | **0** | Pass |
| v9 Turbo, `val32`, M=256 | 1,024 | 132,382,720 | **0.060948** | 1.305714 | 93.55% | — | Pass (≤ 0.061) |
| v9 Turbo prefill, `TP-1` 2 × 14K | 8 | 1,034,240 | **0.009241** | 0.039943 | 100.00% | — | Pass (≤ 0.02) |

Across **`266,833,920` tested Lossless logits**, v9 Lossless produced **zero bit differences (`0-ULP`)**.

### v9 functional, parity and build gates

| Check | v9 Lossless | v9 Turbo |
|---|---|---|
| Single-stream C1 SHA-256 vs unmodified stock `v0.9.0` (6 greedy + 3 sampled, thinking ON/OFF) | **9/9** | — |
| Cross-arm C1 SHA-256 parity (v9 Lossless vs v9 Turbo) | **14/14** | **14/14** |
| Concurrent short numeric tasks (`verifiable_gate_32`) | **32/32** (10.88 s) | **32/32** |
| Mixed stock and steered GLP (`mixed_glp_12`) | **12/12** (`distinct=True`) | Known split-graph Engram staging error on layer 1 — keep GLP on Lossless |
| Vision & Gate-2 API suite (Anthropic tools, logprobs, seeded `top_p`, forced tools, 64K tokens) | **Pass (1/1, 5/5)** | — |
| SASS / spill / fabric gates | `5` native `sm_121a` cubins (`0` PTX), `27,412` LDGSTS / `0` odd UR, `0` increased spills, `0 B` modified hot-kernel spills, `16/16` RoCE `packet_seq_err = 0` | Same binary & fabric |

**Evidence.** [v9 summary](../results/v9_benchmarks_summary.json) · [Build manifest](../results/build.json) · [Arithmetic check](../scripts/check_results.py)

---

## Historical v8 series

### Exact routing or approximate routing?

Start with Lossless when a workflow needs repeatable text. Try Turbo when aggregate throughput matters and you can score the results. At 32 streams of 1,024 tokens, v8 Turbo produced 842.47 steady tok/s versus 370.28 for v8 Lossless.

| Test on the v8 builds | Lossless | Turbo |
|---|---:|---:|
| Full-vocabulary KL against Lossless reference, val32 | 0.000000 | 0.060948 |
| Full-vocabulary KL against Lossless reference, cal32 | Untested | 0.086424 |
| C1 output hashes equal to v7.1 Turbo | 7/7 | 7/7 |
| Concurrent short numeric tasks | Untested | 32/32 |
| 97,701-token two-hop needle | Untested | 1/1 |
| Mixed stock and steered batches completed | 8/8 | 12/12 |
| Compatibility suite | 16/17 | 16/17 |

These rows answer different questions. KL measures how far each next-token distribution moved. The hash row checks byte agreement on seven single-stream prompts. The task, needle and mixed rows check answers and stream completion. A changed answer can still be correct.

**Evidence.** [v8 summary](../results/v8_benchmarks_summary.json) · [Throughput study](performance.md)

---

## Full-vocabulary distribution check

We compared next-token distributions at the same teacher-forced positions. Each comparison concatenated four FP32 shards and evaluated all 129,280 logits in float64. KL divergence is in nats, with the reference as the first distribution. Decode comparisons used no GLP vector. The prefill comparisons used GLP.

| Comparison | Rows | Mean | Median | 95th pct | 99th pct | Maximum | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lossless vs reference, val32, M=256 | 1,024 | **0.000000** | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.00% |
| Lossless vs reference, val32, M=64 | 1,024 | **0.000000** | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.00% |
| Turbo vs flags-off Turbo, val32, M=256 | 1,024 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.00% |
| Turbo vs flags-off Turbo, cal32, M=256 | 1,024 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.00% |
| Turbo vs Lossless, val32, M=256 | 1,024 | 0.060948 | 0.004379 | 0.333275 | 0.934480 | 1.305714 | 93.55% |
| Turbo vs Lossless, cal32, M=256 | 1,024 | 0.086424 | 0.005592 | 0.399111 | 1.067628 | 3.862542 | 91.50% |
| Turbo vs Lossless, val32, M=64 | 1,024 | 0.069084 | 0.004234 | 0.304247 | 0.910574 | 2.639887 | 92.77% |
| Flags-off Turbo vs Lossless, val32, M=64 | 1,024 | 0.067847 | 0.004567 | 0.298624 | 0.843161 | 2.013765 | 92.77% |
| Turbo prefill, 2 × 14,208 tokens | 64 | 0.006394 | 0.002015 | 0.022904 | 0.046774 | 0.060692 | 100.00% |
| Turbo prefill, 4 × 4,096 tokens | 128 | 0.011173 | 0.000858 | 0.049107 | 0.074138 | 0.219893 | 96.88% |

M is the number of rows in one model step. Decode comparisons used 32 sequences. At M=256 that is eight rows per sequence for four steps. At M=64 it is 16 steps. Both give 1,024 positions.

### What the zeros mean

v8 Lossless matched the stored Lossless reference shards at every position, with a largest logit difference of 0.00000. The new Lossless kernels are bit-exact on this sample. The flags-off Turbo reference shards came from an earlier v8 Turbo build run with the v8 kernel flags turned off. At M=256, turning them on changed nothing. There, the Turbo drift against Lossless comes from adaptive routing and BF16 reduce-scatter, not from the new v8 kernels.

M=64 is different. v8 Turbo sends batches of 33 to 96 rows through BF16 reduce-scatter, which is approximate. Its mean KL against Lossless was 0.069084, against 0.067847 for flags-off Turbo in an earlier run on the same sequences. Top-1 agreement was 92.77% in both.

### Gates

| Comparison | Gate | Result |
|---|---:|---|
| Lossless vs reference | 0 exactly | Pass |
| Turbo vs flags-off Turbo | 0 exactly | Pass |
| Turbo vs Lossless, decode, each split | mean ≤ 0.10 | Pass |
| Turbo prefill, each shape | mean ≤ 0.02 | Pass |

The gate is on each mean, not on the worst position. Individual positions in Turbo moved much more. The cal32 maximum was 3.862542. The val32 Turbo mean equals the v7 value to six decimal places. The median and tails differ slightly.

The first comparison of the 2 × 14,208 prefill used a different row layout from its reference: 2 rows for 32 steps against 8 rows for 4 steps. The positions did not line up. It returned a mean of 20.598150 and 12.50% top-1. We discarded it and reran with the matching 8-row, 4-step layout. Both results are in the data.

### Interpretation

The adaptive profile used val32 during fitting. Both splits have been inspected during development. Treat these as regression checks. A new held-out sample would be needed for a generalization claim. The prefill comparisons have 64 and 128 rows and say nothing about prompts of other lengths.

**Evidence.** [KL statistics](../results/v8_benchmarks_summary.json) · [Comparator](../benchmarks/compare_ds41_kl.py) · [Generation method](../benchmarks/gen_kl_seqs.py)

---

## Repeatability across builds

We ran seven warmed single-stream prompts at temperature zero on v7.1 Turbo, v8 Turbo and v8 Lossless. All seven output hashes matched across the three builds. This checks single-request decoding only. It does not exercise adaptive routing under concurrency.

The sampled edit test sent one request at temperature 1.0 with seed 42, with and without a prediction. Both outputs had the same hash. Copy-assisted drafting changed the speed, not the sampled text.

**Evidence.** [Prediction and C1 rows](../results/v8_benchmarks_summary.json)

---

## Long context and interfaces

| Check on v8 Turbo | Result |
|---|---|
| 32 concurrent short numeric tasks | 32/32 in 7.467 s |
| Two-hop needle in 97,701 tokens | Correct code in 6.57 s |
| Vision, solid color image | Correct, 228 prompt tokens |
| Anthropic messages with thinking and tool use | Pass on both arms |

The needle test asks for a code that requires two lookups in a long prompt. One prompt is a single sample. We did not test retrieval at other lengths or positions on v8.

### Mixed steering

The mixed stream regression ran on both v8 arms. Turbo completed 12 of 12 batches with 30 streams. Lossless completed 8 of 8 batches with 22 streams. Each batch required overlapping output, a finish reason, usage, stream termination and a healthy engine. This checks that the GLP fix from v7 still holds. It does not compare output text.

### Compatibility suite

The suite sends 17 requests that exercise authentication, both model IDs, sampling options, reasoning effort, long outputs, logprobs, tools, Anthropic messages, Vision and a long multi-turn session. Both v8 arms passed 16 of 17. v7.1 passed 17 of 17.

The failed check sends a long document, then a follow-up turn that repeats the first answer and its reasoning. It requires more than 4,000 cached prompt tokens on the second turn and the right four digits. v8 reused 3,968 cached tokens on both arms. v7.1 reused 9,197. Lossless still answered correctly. Turbo returned an empty answer. Prefix reuse across multi-turn sessions is lower in v8, and long multi-turn Turbo answers need more testing.

**Evidence.** [Gate counts](../results/v8_benchmarks_summary.json) · [Mixed stream regression](../benchmarks/test_mixed_glp.py) · [Task definitions](../benchmarks/verifiable_gate_32.py)

---

## Build checks

All four ranks ran the same library and server, checked by SHA-256. The ring host test made 922,174,068 checks with no failures. The row-wave host test covered 224 all-reduce operations in 1,065,774 checks with no bit differences. The certified rsqrt GPU test had no failing checks. The SASS gate found no unsafe odd descriptors in 23,479 LDGSTS instructions. The frontend test `v8pv2` passed.

**Evidence.** [Build record](../results/build.json)

---

## Historical v7 series

The sections below describe the v7 build, its GLP fix and the 256-token matched study. They used different builds and settings from the v8 results above.

### Exact routing or approximate routing?

Start with Lossless when a workflow needs repeatable text. Try Turbo when aggregate throughput matters and you can score the results. At 32 streams, Turbo produced 900.53 aggregate steady tok/s versus 389.31 for Lossless. The cost of this speed depends on the workload.

| Test on the fixed builds | Lossless | Turbo |
|---|---:|---:|
| Concurrent short numeric tasks | 32/32 | 32/32 |
| Solo fingerprints versus original build | 15/15 | 15/15 |
| Same model ID, two requests versus solo | 12/12 | 0/12 |
| Stock and steered together versus solo | 12/12 | 0/12 |
| Mixed with logprobs enabled versus solo | Untested | 12/12 |
| Exact visible passphrase, 512-token limit | 9/9 | 9/9 |

These rows answer different questions. The first checks answers. The next four compare text fingerprints. The last checks exact visible retrieval on repeated prompts. A changed answer can still be correct.

#### What changes in Turbo

Turbo uses a per-layer expert budget that adapts to router vote mass, with a calibrated range and BF16 reduce-scatter. The two modes share model weights. Multiple requests can change which experts execute. The comparisons below measure the combined configuration. They do not isolate the effect of any one kernel.

#### The task score

The local gate sends 32 short prompts concurrently at temperature zero. It checks an expected number from the last line, with fallbacks to the full answer and, if content is empty, the reasoning field. It does not evaluate arbitrary programs, open-ended writing or long conversations. This is a local regression gate, not a standardized intelligence score.

**Evidence.** [Task definitions](../benchmarks/verifiable_gate_32.py) · [Per-task results](../results/quality.json) · [Throughput study](performance.md)

---

### Full-vocabulary distribution check

We compared the fixed stock Turbo distribution with fixed stock Lossless at the same teacher-forced positions. Neither arm loaded a GLP vector. The measured quantity is KL divergence in nats, computed as the sum over tokens of the Lossless probability times the natural log of its probability ratio to Turbo.

| Statistic | val32 | cal32 |
|---|---:|---:|
| Mean KL | **0.060948** | **0.086424** |
| Median KL | 0.004403 | 0.005641 |
| 95th percentile | 0.333930 | 0.402138 |
| 99th percentile | 0.957496 | 1.098576 |
| Maximum | 1.305714 | 3.862542 |
| Top-1 agreement | 93.555% | 91.504% |
| 95% interval, lower | 0.047087 | 0.061715 |
| 95% interval, upper | 0.075580 | 0.116419 |

Each split used 32 sequences, eight rows per sequence and four steps. That yields 256 rows per step and 1,024 evaluated positions. We concatenated four FP32 shards of 32,320 vocabulary entries and evaluated all 129,280 logits in float64. The comparator resampled 32 sequence means 4,000 times with seed zero. It reports percentile intervals at 2.5% and 97.5%.

#### Interpretation

Both sample means passed the 0.10 limit. The upper endpoint for cal32 exceeds 0.10. Individual divergences were sometimes much larger than the mean. The gate is on each split mean, not on the worst token, the confidence bound or a free-running answer.

The adaptive profile used val32 during fitting. Both splits have been inspected during development. Treat this as a regression check. A new held-out sample would be needed for a generalization claim. Earlier comparison tables used different interval calculations. Use the paired bootstrap shown here for this build.

**Evidence.** [Stock KL results](../results/quality.json) · [Comparator](../benchmarks/compare_ds41_kl.py) · [Generation method](../benchmarks/gen_kl_seqs.py)

---

### Steering and cache isolation

GLP-27 applies a supplied vector to activations in 27 layers at inference time. The tested strength was 0.65. The stock and steered IDs share weights while selecting different masks and prefix-cache namespaces. The release includes the mechanism. Obtain any steering vector separately.

#### Pair controls

We used one prose, one code and one structured prompt. Each was sent to each model alone and in two concurrent requests. Homogeneous pairs used two copies of the same ID. Mixed pairs ran in both submission orders. Each comparison used 128 output tokens and temperature zero. The test required overlap between response streams.

| Pair configuration | Outputs matching solo |
|---|---:|
| Original Turbo, homogeneous | 0/12 |
| Fixed Turbo, homogeneous | 0/12 |
| Fixed Turbo, mixed | 0/12 |
| Fixed Turbo, homogeneous with logprobs | 12/12 |
| Fixed Turbo, mixed with logprobs | 12/12 |
| Fixed Lossless, homogeneous | 12/12 |
| Fixed Lossless, mixed | 12/12 |

The original mixed path can crash, so we excluded it from this parity run. The ordinary Turbo difference also appears without mixed steering. Enabling target logprobs selects another decode path. These controls narrow the source of the difference but cannot establish whether steering also contributes.

#### Exactly what matched

The client concatenated reasoning, a newline, three hyphens, another newline and visible text. We compared the first 16 hexadecimal digits of SHA-256. The 15 solo checks comprised nine 256-token category runs and six 128-token model-specific runs. A matching fingerprint supports byte agreement for these outputs only. It does not show zero numerical error in internal logits.

**Evidence.** [Fingerprints and overlap](../results/quality.json) · [Mixed stream regression](../benchmarks/test_mixed_glp.py)

---

### Why the first retrieval score misled us

A speed probe inserted one synthetic passphrase into seeded text at 63% of the word sequence. We used three lengths, approximately 10.7K, 42.5K and 85.1K tokens, with three seeds per length. The earlier helper searched the last 160 characters of visible text or, when empty, reasoning. That fallback could count a match before the user received any answer.

| Fixed mode | Output cap | Visible | Exact | Length stop |
|---|---:|---:|---:|---:|
| Lossless | 32 | 0/9 | 0/9 | 9/9 |
| Lossless | 512 | 9/9 | 9/9 | 0/9 |
| Turbo | 32 | 0/9 | 0/9 | 9/9 |
| Turbo | 512 | 9/9 | 9/9 | 0/9 |

The legacy check recorded 3/9 in each mode. We repeated the prompts and scored only the trimmed visible answer. With 32 tokens, generation stopped during reasoning. With 512, every response returned exactly the requested passphrase. The second pass reused prompts and could benefit from cached prefixes. We did not establish cold retrieval accuracy at 512 tokens, at arbitrary insertion positions or at one million tokens.

#### A different test for Vision

We supplied a screenshot from a local ticket demo. The model identified a displayed total of $196 and correctly inferred that two $49 tickets should cost $98. The operator passed this finding into a Pi coding session. Pi modified the pricing function and four unit tests passed. A browser retest showed $98. This demonstrates one end-to-end workflow. We did not compare image and text throughput.

The separate browser replay checked two and eight prepared bags. The model selected controls from supplied page state. The browser harness performed the clicks. The demonstrations used fictional orders and stopped before payment.

**Evidence.** [Visible answer counts and finish reasons](../results/quality.json) · [Workflow record](../results/demos.json)

---

### The mixed-request fault

A stock and a steered request overlapped. Both emitted a first chunk and the four-rank engine failed while staging Engram rows for layer 1. The coordinator stayed up but reported a fault. A diagnostic rebuild reproduced the failure and recorded the host collective sequence.

| Ranks | Exchange 24 | Exchange 25 |
|---|---|---|
| 0 and 3 | Engram counts | GLP mask |
| 1 and 2 | GLP mask | Engram counts |

A process-local mutex serialized calls on each machine, but it did not ensure that machines picked the same operation. Both messages could occupy 16 bytes. The repair completes the mixed mask exchange before launching background Engram communication. For mixed prefill the coordinator sends the forward command first.

#### Regression and deployment

The fixed library completed 16/16 batches and 38/38 streams. We tested 12 mixed pairs, two homogeneous control pairs, one group of eight and one mixed logprobs pair. Each batch required nonempty content, usage, a finish reason, stream termination, overlap and a healthy backend. Separate mixed batches completed at 32 and 64 streams in Turbo and 32 in Lossless.

We verified the loaded library on all four ranks and replayed the original pair after promotion. Both streams completed. Health, model listing and a completion passed on the backend and proxy. This is point-in-time evidence, not an uptime guarantee.

#### Known frontend test failures

The earlier Rust suite reported four failures tied to changed sampling and token limits. The selected compatibility tests in the quick start do not run the whole suite. The affected names are listed below.

- `openai_sampling_and_truncated_thinking_match_across_transports`
- `test_pass44b_anthropic_parity_and_thinking_blocks`
- `test_pass5c_top_p_top_k_rejection_and_prometheus_metrics`
- `test_pass44c_review_fixes`

**Evidence.** [Build and verification record](../results/build.json) · [Reproduction guide](reproduce.md)
