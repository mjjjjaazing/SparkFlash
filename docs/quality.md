# Output quality and reliability

**SparkFlash | Quality study | 20 December 2026 | Agentic Labs**

## Exact routing or approximate routing?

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

### What changes in Turbo

Turbo uses a per-layer expert budget that adapts to router vote mass, with a calibrated range and BF16 reduce-scatter. The two modes share model weights. Multiple requests can change which experts execute. The comparisons below measure the combined configuration. They do not isolate the effect of any one kernel.

### The task score

The local gate sends 32 short prompts concurrently at temperature zero. It checks an expected number from the last line, with fallbacks to the full answer and, if content is empty, the reasoning field. It does not evaluate arbitrary programs, open-ended writing or long conversations. This is a local regression gate, not a standardized intelligence score.

**Evidence.** [Task definitions](../benchmarks/verifiable_gate_32.py) · [Per-task results](../results/quality.json) · [Throughput study](performance.md)

---

## Full-vocabulary distribution check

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

### Interpretation

Both sample means passed the 0.10 limit. The upper endpoint for cal32 exceeds 0.10. Individual divergences were sometimes much larger than the mean. The gate is on each split mean, not on the worst token, the confidence bound or a free-running answer.

The adaptive profile used val32 during fitting. Both splits have been inspected during development. Treat this as a regression check. A new held-out sample would be needed for a generalization claim. Earlier comparison tables used different interval calculations. Use the paired bootstrap shown here for this build.

**Evidence.** [Stock KL results](../results/quality.json) · [Comparator](../benchmarks/compare_ds41_kl.py) · [Generation method](../benchmarks/gen_kl_seqs.py)

---

## Steering and cache isolation

GLP-27 applies a supplied vector to activations in 27 layers at inference time. The tested strength was 0.65. The stock and steered IDs share weights while selecting different masks and prefix-cache namespaces. The release includes the mechanism. Obtain any steering vector separately.

### Pair controls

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

### Exactly what matched

The client concatenated reasoning, a newline, three hyphens, another newline and visible text. We compared the first 16 hexadecimal digits of SHA-256. The 15 solo checks comprised nine 256-token category runs and six 128-token model-specific runs. A matching fingerprint supports byte agreement for these outputs only. It does not show zero numerical error in internal logits.

**Evidence.** [Fingerprints and overlap](../results/quality.json) · [Mixed stream regression](../benchmarks/test_mixed_glp.py)

---

## Why the first retrieval score misled us

A speed probe inserted one synthetic passphrase into seeded text at 63% of the word sequence. We used three lengths, approximately 10.7K, 42.5K and 85.1K tokens, with three seeds per length. The earlier helper searched the last 160 characters of visible text or, when empty, reasoning. That fallback could count a match before the user received any answer.

| Fixed mode | Output cap | Visible | Exact | Length stop |
|---|---:|---:|---:|---:|
| Lossless | 32 | 0/9 | 0/9 | 9/9 |
| Lossless | 512 | 9/9 | 9/9 | 0/9 |
| Turbo | 32 | 0/9 | 0/9 | 9/9 |
| Turbo | 512 | 9/9 | 9/9 | 0/9 |

The legacy check recorded 3/9 in each mode. We repeated the prompts and scored only the trimmed visible answer. With 32 tokens, generation stopped during reasoning. With 512, every response returned exactly the requested passphrase. The second pass reused prompts and could benefit from cached prefixes. We did not establish cold retrieval accuracy at 512 tokens, at arbitrary insertion positions or at one million tokens.

### A different test for Vision

We supplied a screenshot from a local ticket demo. The model identified a displayed total of $196 and correctly inferred that two $49 tickets should cost $98. The operator passed this finding into a Pi coding session. Pi modified the pricing function and four unit tests passed. A browser retest showed $98. This demonstrates one end-to-end workflow. We did not compare image and text throughput.

The separate browser replay checked two and eight prepared bags. The model selected controls from supplied page state. The browser harness performed the clicks. The demonstrations used fictional orders and stopped before payment.

**Evidence.** [Visible answer counts and finish reasons](../results/quality.json) · [Workflow record](../results/demos.json)

---

## The mixed-request fault

A stock and a steered request overlapped. Both emitted a first chunk and the four-rank engine failed while staging Engram rows for layer 1. The coordinator stayed up but reported a fault. A diagnostic rebuild reproduced the failure and recorded the host collective sequence.

| Ranks | Exchange 24 | Exchange 25 |
|---|---|---|
| 0 and 3 | Engram counts | GLP mask |
| 1 and 2 | GLP mask | Engram counts |

A process-local mutex serialized calls on each machine, but it did not ensure that machines picked the same operation. Both messages could occupy 16 bytes. The repair completes the mixed mask exchange before launching background Engram communication. For mixed prefill the coordinator sends the forward command first.

### Regression and deployment

The fixed library completed 16/16 batches and 38/38 streams. We tested 12 mixed pairs, two homogeneous control pairs, one group of eight and one mixed logprobs pair. Each batch required nonempty content, usage, a finish reason, stream termination, overlap and a healthy backend. Separate mixed batches completed at 32 and 64 streams in Turbo and 32 in Lossless.

We verified the loaded library on all four ranks and replayed the original pair after promotion. Both streams completed. Health, model listing and a completion passed on the backend and proxy. This is point-in-time evidence, not an uptime guarantee.

### Known frontend test failures

The earlier Rust suite reported four failures tied to changed sampling and token limits. The selected compatibility tests in the quick start do not run the whole suite. The affected names are listed below.

- `openai_sampling_and_truncated_thinking_match_across_transports`
- `test_pass44b_anthropic_parity_and_thinking_blocks`
- `test_pass5c_top_p_top_k_rejection_and_prometheus_metrics`
- `test_pass44c_review_fixes`

**Evidence.** [Build and verification record](../results/build.json) · [Reproduction guide](reproduce.md)
