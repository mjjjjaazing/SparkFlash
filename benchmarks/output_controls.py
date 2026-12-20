#!/usr/bin/env python3
"""Compare output fingerprints and visible retrieval on an isolated dual-ID server."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import time
import urllib.request

import bench_shootout as shoot
from matched import cold_prompt


def visible(url, key, model, prompt, limit, answer):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": limit, "stream": True}
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 json.dumps(body).encode(), shoot.json_headers(key))
    content, reasoning = [], []
    finish = None
    with shoot.open_request(req, timeout=60) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            for choice in json.loads(line[5:]).get("choices", []):
                delta = choice.get("delta", {})
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("Missing stream terminator.")
    if finish not in ("stop", "length"):
        raise RuntimeError("Unexpected finish reason.")
    text = "".join(content)
    return dict(cap=limit, finish=finish, visible=len(text), reason_chars=len("".join(reasoning)),
                exact=text.strip() == answer, contains=answer in text)


def run(url, key, stock, glp, turbo):
    records = []
    for category, template in shoot.C1_PROMPTS:
        prompt = "[parity] " + template

        def stream(name, extra):
            start = time.monotonic()
            r = shoot._stream_chat(url, key, name, prompt, 128, 0.0, 30, extra)
            if not r["ok"] or r["completion_tokens"] != 128:
                raise RuntimeError("Incomplete 128-token output.")
            return start + r["ttft_ms"] / 1000, time.monotonic(), r["content_sha256"]

        solo = {name: stream(name, {})[2] for name in (stock, glp)}
        for logprobs in ([False, True] if turbo else [False]):
            extra = dict(logprobs=True, top_logprobs=2) if logprobs else {}
            for models in [(stock, stock), (glp, glp), (glp, stock), (stock, glp)]:
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    pair = list(pool.map(lambda name: stream(name, extra), models))
                overlap = min(r[1] for r in pair) - max(r[0] for r in pair)
                if overlap <= 0:
                    raise RuntimeError("No simultaneous output.")
                records.append(dict(kind="pair", category=category, logprobs=logprobs,
                                    modes=["stock" if m == stock else "glp" for m in models],
                                    hashes=[r[2] for r in pair], overlap_s=overlap,
                                    matches=[r[2] == solo[m] for m, r in zip(models, pair)]))
    for rep in range(3):
        for size in (8192, 32768, 65536):
            for limit in (32, 512):
                counts = visible(url, key, glp, cold_prompt(size, rep), limit, f"ORION-{size}-RUN{rep}")
                records.append(dict(kind="retrieve", rep=rep, n=size, **counts))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--url", required=True)
    parser.add_argument("--arm", choices=("lossless", "turbo"), required=True)
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--stock", default="deepseek-v4.1-flash")
    parser.add_argument("--out", type=Path, required=True)
    shoot.add_client_options(parser)
    args = parser.parse_args()
    base, token = shoot.client_settings(parser, args, args.url)
    if args.model == args.stock or args.out.exists():
        parser.error("Use two distinct model IDs and a fresh output path.")
    records = run(base, token, args.stock, args.model, args.arm == "turbo")
    with args.out.open("x") as f:
        json.dump(records, f, indent=2, allow_nan=False)
        f.write("\n")
    for limit in (32, 512):
        hits = sum(r["exact"] for r in records if r.get("cap") == limit)
        print(f"{limit} tokens: {hits}/9 exact visible answers")
