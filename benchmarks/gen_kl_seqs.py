#!/usr/bin/env python3
"""
Generate 64 diverse on-policy DeepSeek-V4.1-Flash-1214 trajectories (32 cal + 32 val)
from a live lossless OpenAI-compatible server, tokenize each prompt+response using the
model's tokenizer.json (--pack-dir requires tokenizers).
Explicit --collect-url writes raw trajectories to JSONL. Keep this dataset private.
"""
import argparse
import concurrent.futures
import json
import os
import struct
import sys
import time
import urllib.request

from bench_shootout import add_client_options, client_settings, json_headers, open_request

PROMPTS = [
    # --- Prose & technical explanation (12) ---
    ("prose", "Explain why TCP BBRv2 behaves differently from CUBIC over high-BDP satellite links with random 1% packet loss. Give concrete queue-depth intuition and cover fairness."),
    ("prose", "Compare the historical causes and fiscal outcomes of the 1997 Asian financial crisis in Thailand versus South Korea, focusing on reserve adequacy and corporate debt maturity."),
    ("prose", "Describe how mammalian circadian rhythms synchronize to light via melanopsin-expressing retinal ganglion cells, the suprachiasmatic nucleus, and peripheral clock genes."),
    ("prose", "Write a clear engineering memo explaining the trade-offs between Raft and Paxos for a 5-node metadata store handling 20k writes/sec across three availability zones."),
    ("prose", "Explain how piezoelectric quartz oscillators maintain sub-ppm frequency stability, what causes aging and temperature drift, and how an OCXO compensates for both."),
    ("prose", "Discuss the architectural differences between Gothic flying buttresses and Romanesque barrel vaults, and how each shifts lateral thrust into the foundations."),
    ("prose", "Write an analytical essay on how containerization in the 1960s reshaped port geography, inland rail networks, and inventory management practices worldwide."),
    ("prose", "Explain the physics of evaporative cooling in desert climates, why wet-bulb temperature limits human thermoregulation, and how staged indirect coolers improve comfort."),
    ("prose", "Summarize the mechanics of double-entry bookkeeping from Luca Pacioli to modern ERP systems, showing why trial balances catch transposition errors only indirectly."),
    ("prose", "Explain how CRISPR-Cas9 ribonucleoproteins locate a target spacer, unwind the R-loop, and trigger either NHEJ or HDR repair pathways in mammalian cells."),
    ("prose", "Write a crisp technical postmortem template for a cascading DNS outage caused by a misconfigured negative-cache TTL during a region failover."),
    ("prose", "Describe how ocean thermohaline circulation redistributes heat from the tropics to the North Atlantic and what freshwater perturbations could dampen overturning."),
    # --- Python / C++ / Rust / CUDA code (16) ---
    ("code", "Implement a thread-safe lock-free SPSC ring buffer in C++20 with acquire/release atomics, cache-line padding to prevent false sharing, and bulk push/pop methods."),
    ("code", "Write a clean Python 3.11 implementation of a persistent (immutable) red-black tree supporting insert, lookup, and in-order iteration with full type annotations."),
    ("code", "Write a Rust module implementing an async-free HTTP/1.1 chunked transfer-encoding streaming parser as a zero-allocation state machine with unit tests."),
    ("code", "Write a CUDA kernel and host wrapper for a numerically stable row-wise log-softmax on BF16 input producing FP32 output using warp shuffles and vectorized loads."),
    ("code", "Implement Dijkstra's shortest-path algorithm with a custom 4-ary min-heap and decrease-key handle table in C++20, avoiding lazy duplicates."),
    ("code", "Write a Python library for deterministic streaming quantile estimation using the t-digest algorithm with merging and bounded centroid count."),
    ("code", "Write a Rust zero-copy B-tree leaf page serializer/deserializer over a fixed 4096-byte aligned buffer with slotted offsets, prefix compression, and CRC32C checks."),
    ("code", "Implement a compact interval tree in Python supporting insert, delete, point query, and overlap query, plus a brute-force randomized verifier."),
    ("code", "Write a C++20 coroutine-free coroutine-like task scheduler using a Chase-Lev work-stealing deque with explicit epoch-based array reclamation."),
    ("code", "Write a CUDA tiled matrix transpose with +1 shared-memory padding for arbitrary non-multiple-of-32 dimensions and vectorized uint4 fast path."),
    ("code", "Write a Python recursive-descent parser and bytecode VM for a tiny arithmetic and let-binding language with lexical scoping and closures."),
    ("code", "Implement an LRU-K (K=2) buffer pool replacement policy in C++20 with O(log N) eviction, pinning/unpinning, and eviction-eligibility flags."),
    ("code", "Write a Rust implementation of Myers' O(ND) diff algorithm returning minimal edit scripts with patience-style unique-line anchoring."),
    ("code", "Write a Python script using only stdlib that parses ELF64 headers, section tables, and dynamic symbol tables, printing exported functions with sizes."),
    ("code", "Implement a SIMD-friendly (NEON or portable C++20) UTF-8 validator and codepoint counter using the Lemire-Keiser lookup-table DFA approach."),
    ("code", "Write a CUDA parallel exclusive prefix sum (Blelloch scan) supporting up to 16M uint32 elements via decoupled look-back or 3-phase recursion."),
    # --- JSON / SQL / YAML / structured (12) ---
    ("struct", "Design a PostgreSQL schema and 5 complex analytical queries (using CTEs, window functions, and partial indexes) for a multi-tenant time-series billing ledger."),
    ("struct", "Produce a complete OpenAPI 3.1 JSON specification for a distributed job-queue service supporting idempotent submit, lease heartbeat, dead-letter replay, and batch cancel."),
    ("struct", "Write a production Kubernetes YAML manifest set (Deployment, HPA, PDB, NetworkPolicy, ServiceMonitor) for a stateful-cache sidecar proxy with strict securityContext."),
    ("struct", "Given a fleet of 120 GPU nodes, write a DuckDB SQL pipeline computing p50/p95/p99 job queue wait, GPU utilization weighted by node-hours, and weekly SLA breaches."),
    ("struct", "Author a strict JSON Schema (draft 2020-12) describing a DAG workflow configuration with conditional edges, retry backoff policies, secret refs, and resource limits."),
    ("struct", "Write an event-sourced SQLite schema (with triggers preventing mutation of committed rows) and snapshot-compaction SQL for a warehouse inventory system."),
    ("struct", "Generate a complete Terraform HCL configuration (with variables, locals, and outputs) for a multi-AZ VPC, private subnets, NAT gateways, and VPC flow logs."),
    ("struct", "Create a structured incident runbook in YAML for diagnosing high RoCEv2 packet_seq_err, PFC pause storms, and ECN marking imbalances on ConnectX-7 NICs."),
    ("struct", "Write a GraphQL schema and corresponding PostgreSQL query plan analysis for a code-review platform with nested threads, diff hunks, and cursor pagination."),
    ("struct", "Produce a detailed JSON dataset of 15 realistic synthetic European freight rail corridors with distances, electrification voltage, gauge, bottleneck tunnel, and capacity."),
    ("struct", "Write a GitHub Actions workflow YAML with matrix builds, Rust sccache, SLSA provenance attestation, SBOM generation, and staged canary deployment."),
    ("struct", "Design a ClickHouse MergeTree DDL with materialized views and TTL tiering for ingesting 2M HTTP access logs/sec and serving 99th-percentile latency dashboards."),
    # --- Math & formal reasoning (12) ---
    ("math", "Prove that the sum of the reciprocals of the primes diverges, first using Euler's product expansion with rigor, and then sketch Erdos's elementary counting proof."),
    ("math", "Derive the KKT optimality conditions for the water-filling problem: minimize sum_i x_i subject to sum_i a_i * x_i^{-b_i} <= C and l_i <= x_i <= u_i, with a_i, b_i > 0."),
    ("math", "Prove that every finite-dimensional real symmetric matrix admits an orthonormal eigenbasis, and use this to derive the Courant-Fischer min-max theorem."),
    ("math", "Compute the exact closed-form integral of log(1 + x^2) / (1 + x^2) from 0 to infinity using Feynman's differentiation under the integral sign, justifying every step."),
    ("math", "Prove that the chromatic polynomial of a finite graph G is indeed a polynomial of degree |V|, monic, with alternating signs, and evaluate it for the cycle graph C_n."),
    ("math", "Derive Dinkelbach's algorithm for fractional programming max f(x)/g(x) (g(x) > 0), prove monotonicity of lambda_k and superlinear convergence under mild assumptions."),
    ("math", "Show using martingale theory and Doob's optional stopping theorem the exact ruin probability and expected duration of a biased 1D random walk with absorbing barriers."),
    ("math", "Prove Sylow's three theorems cleanly, then apply them to prove that no group of order 30, 56, or 132 is simple."),
    ("math", "Derive the Cramer-Rao lower bound for an unbiased estimator and verify whether the sample variance attains it for a Gaussian with unknown mean and variance."),
    ("math", "Compute the asymptotic number of derangements D_n, prove the recurrence D_n = (n-1)(D_{n-1} + D_{n-2}), and compute the exact limit of P(no fixed points)."),
    ("math", "Prove that for any probability distributions P, Q on a finite alphabet, KL(P||Q) >= 0 with equality iff P=Q, and prove Pinsker's inequality KL(P||Q) >= 2 * TV(P,Q)^2."),
    ("math", "Analyze the spectral radius and convergence rate of Gauss-Seidel versus Jacobi iteration on the 1D discrete Poisson matrix of size n x n."),
    # --- Agentic / debugging / refactoring (12) ---
    ("agent", "You observe a Linux server where CUDA inference suddenly dropped 2.2x in prefill throughput while GPU clocks stayed at 2190 MHz and temperatures fell 6C. Walk through your exact diagnostic plan."),
    ("agent", "A distributed 4-node RoCEv2 ring hangs after 85 seconds of idle time with status timeout 0x5, even though active traffic passes 900M checks. Describe the hypotheses and commands to isolate it."),
    ("agent", "Review this bug report: `ptxas` at `-O3 --split-compile 8` causes `Xid 13 Illegal Instruction Parameter` only for `M in [33, 64]`, while `M=31` passes. How do you construct a minimal reproducer?"),
    ("agent", "Plan a zero-downtime migration of a 1.2 TB PostgreSQL table from `int4` primary keys to `int8` under 8,000 TPS, including dual-write triggers, backfill throttling, and rollback steps."),
    ("agent", "You are refactoring a 40,000-line monolithic CUDA `.cu` file that takes 12 minutes to compile into clean `.cu` translation units with 4-second incremental links. Detail the exact ABI boundary and risks."),
    ("agent", "An A/B benchmark reports +1.8% throughput on a single run, while two identical runs differ by 0.9%. Design a statistically valid multi-boot measurement protocol with variance decomposition."),
    ("agent", "A Go microservice leaks 40 MB/hour of RSS while `pprof` heap `inuse_space` stays flat at 180 MB. List the five most likely root causes and how to distinguish each in production."),
    ("agent", "Design a deterministic integration test harness for a speculative-decoding LLM server that verifies both 0-ULP greedy equivalence and TVD=0 stochastic equivalence at T=1.0."),
    ("agent", "You must cut an embedded Rust binary from 1.4 MB to under 384 KB on Cortex-M4 without losing panic diagnostics. Lay out a ranked sequence of Cargo, linker, and code-level changes."),
    ("agent", "A Kafka consumer group enters a perpetual rebalance storm every 45 seconds when a single downstream shard slows down. Diagnose `max.poll.interval.ms` vs `session.timeout.ms` and propose fixes."),
    ("agent", "Write a step-by-step security review checklist for an OpenAI-compatible HTTP proxy that accepts base64 images, API keys, and streaming SSE connections from untrusted browsers."),
    ("agent", "An automated nightly deploy broke prefix-cache isolation between two steered model variants sharing one KV pool. Design the cache-namespace key, startup agreement hash, and regression test."),
]
assert len(PROMPTS) == 64

def write_npy_i32(path, arr):
    shape_str = f"({len(arr)},)"
    hdr = f"{{'descr': '<i4', 'fortran_order': False, 'shape': {shape_str}, }}".encode("ascii")
    # Pad so 10 + len(hdr) is divisible by 64 (ending with '\n')
    pad = (64 - ((10 + len(hdr) + 1) % 64)) % 64
    hdr_full = hdr + b" " * pad + b"\n"
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(hdr_full)))
        f.write(hdr_full)
        f.write(struct.pack(f"<{len(arr)}i", *arr))

def fetch_one(url, api_key, model, idx, cat, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a thorough, precise technical expert. Answer in detail."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=json_headers(api_key),
    )
    t0 = time.monotonic()
    with open_request(req, timeout=240) as r:
        res = json.loads(r.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg = res["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    text = prompt + "\n\n" + (reasoning + "\n" if reasoning else "") + content
    return {
        "idx": idx,
        "cat": cat,
        "prompt": prompt,
        "reasoning": reasoning,
        "content": content,
        "full_text": text,
        "usage": res.get("usage", {}),
        "wall_s": round(dt, 3),
    }

def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--collect-url", help="Collect raw model trajectories into --jsonl from this base URL")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--jsonl", default="kl_trajectories_64.jsonl")
    ap.add_argument("--pack-dir", help="Output dir for seq_XX/tokens.npy + cal32.list + val32.list")
    ap.add_argument("--tokenizer", help="Path to tokenizer.json")
    ap.add_argument("--prefix-for-list", default="/klseqs", help="Container path prefix in .list files")
    ap.add_argument("--eval-tokens", type=int, default=64, help="Keep >= prompt + eval_tokens per seq")
    add_client_options(ap)
    args = ap.parse_args()

    if args.collect_url:
        args.collect_url, api_key = client_settings(ap, args, args.collect_url)
        t0 = time.monotonic()
        rows = [None] * len(PROMPTS)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {
                ex.submit(fetch_one, args.collect_url, api_key, args.model, i, cat, p, args.max_tokens): i
                for i, (cat, p) in enumerate(PROMPTS)
            }
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                rows[i] = fut.result()
                done += 1
                if done % 8 == 0 or done == len(PROMPTS):
                    print(f"[collect] {done}/{len(PROMPTS)} in {time.monotonic()-t0:.1f}s", flush=True)
        with open(args.jsonl, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[collect] wrote {args.jsonl} ({len(rows)} trajectories)")

    if args.pack_dir:
        if not args.tokenizer:
            sys.exit("--pack-dir requires --tokenizer")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)
        with open(args.jsonl, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        os.makedirs(args.pack_dir, exist_ok=True)
        cal_lines, val_lines = [], []
        # Interleave even -> cal32, odd -> val32 so every category is split 50/50!
        for r in rows:
            idx = r["idx"]
            p_ids = tok.encode(
                f"<｜begin▁of▁sentence｜>You are a thorough, precise technical expert. Answer in detail."
                f"<｜User｜>{r['prompt']}<｜Assistant｜>",
                add_special_tokens=False,
            ).ids
            gen_txt = (f"<think>\n{r['reasoning']}\n</think>\n" if r["reasoning"] else "") + r["content"]
            g_ids = tok.encode(gen_txt, add_special_tokens=False).ids
            ids = p_ids + g_ids
            # Start teacher-forcing 16 tokens into generation (or right after prompt if short),
            # leaving at least eval_tokens (64) so steps=4..8, batch_rows=8 always fits.
            ctx = len(p_ids) + min(24, max(0, len(g_ids) - args.eval_tokens))
            if len(ids) - ctx < args.eval_tokens:
                ctx = max(16, len(ids) - args.eval_tokens)
            assert len(ids) >= ctx + args.eval_tokens, f"seq {idx} too short: {len(ids)} vs {ctx}+{args.eval_tokens}"
            sdir = os.path.join(args.pack_dir, f"seq_{idx:02d}")
            os.makedirs(sdir, exist_ok=True)
            write_npy_i32(os.path.join(sdir, "tokens.npy"), ids)
            line = f"{args.prefix_for_list}/seq_{idx:02d} {ctx} {len(ids)}"
            if idx % 2 == 0:
                cal_lines.append(line)
            else:
                val_lines.append(line)
        with open(os.path.join(args.pack_dir, "cal32.list"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(cal_lines) + "\n")
        with open(os.path.join(args.pack_dir, "val32.list"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(val_lines) + "\n")
        print(f"[pack] wrote {len(cal_lines)} cal + {len(val_lines)} val seqs in {args.pack_dir}")

if __name__ == "__main__":
    main()
