#!/usr/bin/env python3
"""Replay the three fixed-prompt speed trials on an isolated SparkFlash server."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import statistics
import time

import bench_shootout as shoot
import bench_steady as steady


def prompts(count, trial):
    return [
        f"[trial {trial} stream {i} concurrency {count} mix 0] "
        + steady.TEMPLATES[i % len(steady.TEMPLATES)]
        + f" Write at least 800 words and include worked example #{i+200}."
        for i in range(count)
    ]


def cold_prompt(size, trial):
    needle = f"ORION-{size}-RUN{trial}"
    filler = shoot._make_filler(seed=size + 17 + trial, target_tokens=size, needle=needle)
    return (f"[cold={trial}-{size}] Read the following log and return ONLY the vault verification passphrase."
            f"\n\n{filler}\n\nVault verification passphrase:")


def batch(url, key, model, count, trial):
    items = prompts(count, trial)
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        results = list(pool.map(lambda p: steady.stream_one(url, key, model, p, 256, 0.0, 70), items))
    wall = time.perf_counter() - start
    if not all(r["ok"] and r["t_first"] is not None and r["completion_tokens"] == 256 for r in results):
        raise RuntimeError(f"Incomplete C{count} batch. No rate reported.")
    left = max(r["t_first"] for r in results)
    right = min(r["t_end"] for r in results)
    if right - left <= 0.5:
        raise RuntimeError("Insufficient simultaneous decode time.")
    weighted = sum(r["tok_per_chunk"] * sum(left < t <= right for t in r["chunk_times"])
                   for r in results)
    return dict(kind="batch", rep=trial, c=count, mixed=False, tokens=count * 256,
                wall=wall, e2e=count * 256 / wall, steady=weighted / (right - left),
                window=right - left, median=statistics.median(r["decode_tps"] for r in results))


def run(url, key, model, stock, arm):
    def ask(prompt, budget, name=model):
        r = shoot._stream_chat(url, key, name, prompt, budget, 0.0, 60)
        if not r["ok"] or r["completion_tokens"] <= 0:
            raise RuntimeError("Incomplete completion.")
        return r

    for name in (model, stock):
        ask("Count from one to a hundred.", 64, name)
    for rep in range(3):
        for cat, prompt in shoot.C1_PROMPTS:
            r = ask(f"[trial {rep} {cat}] " + prompt, 256)
            if r["completion_tokens"] != 256 or r["cached_tokens"] != 0:
                raise RuntimeError("Expected 256 output tokens and no prefix hit.")
            yield dict(kind="decode", rep=rep, cat=cat, **{
                k: r[k] for k in ("cached_tokens", "prompt_tokens", "completion_tokens",
                                  "ttft_ms", "decode_tps", "content_sha256")})
        for n in (8192, 32768, 65536):
            prompt = cold_prompt(n, rep)
            cold, warm = ask(prompt, 32), ask(prompt, 32)
            size = cold["prompt_tokens"]
            if not size or cold["cached_tokens"] != 0 or warm["cached_tokens"] != size:
                raise RuntimeError("Unexpected cache state. Restart with an empty isolated cache.")
            yield dict(kind="prefill", rep=rep, n=n, tokens=size, cached=0,
                       ttft=cold["ttft_ms"], tps=size * 1000 / cold["ttft_ms"],
                       warm=warm["ttft_ms"], hit=warm["cached_tokens"],
                       same=cold["content_sha256"] == warm["content_sha256"])
        for count in ((16, 32, 64) if arm == "turbo" else (16, 32)):
            yield batch(url, key, model, count, rep)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--url", required=True)
    parser.add_argument("--arm", choices=("lossless", "turbo"), required=True,
                        help="Labels the running server and selects load. Does not change server mode.")
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--stock", default="deepseek-v4.1-flash")
    parser.add_argument("--out", type=Path, required=True)
    shoot.add_client_options(parser)
    args = parser.parse_args()
    url, key = shoot.client_settings(parser, args, args.url)
    if args.out.exists():
        parser.error("Choose a new output file.")
    observations = []
    for r in run(url, key, args.model, args.stock, args.arm):
        observations.append(r)
        print(json.dumps(r), flush=True)
    with args.out.open("x") as f:
        json.dump({"arm": args.arm, "observations": observations}, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
