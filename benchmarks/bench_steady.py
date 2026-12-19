#!/usr/bin/env python3
"""Steady-state concurrent decode benchmark & full RoCE QoS/PFC telemetry probe.

Unlike bursty `max_tokens=384` runs where serialized TTFT (e.g. 32 x 185ms = 5.9s)
dominates `agg_e2e_tps`, this script measures:
  1. `agg_e2e_tps`: total_completion_tokens / total_wall_s (includes TTFT).
  2. `steady_window_tps`: tokens emitted in [t_all_first_tok, t_first_done] divided
     by (t_first_done - t_all_first_tok), when all C streams are simultaneously decoding.
  3. `per_stream_decode_median_tps`: median of (comp_tok - 1) / (t_end - t_first_tok).
  4. Optional SSH deltas for `packet_seq_err`, `out_of_sequence`, `roce_adp_retrans`,
     `rp_cnp_handled`, plus `ethtool -S` `rx_prio{0,3}_bytes`, `rx_prio{0,3}_buf_discard`,
     and `rx_prio3_pause` / `tx_prio3_pause`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from bench_shootout import add_client_options, client_settings, open_request, safe_error, telemetry_hosts


TEMPLATES = [
    "Explain the thermodynamics, compressor-stage aerodynamics, and cooling-passage metallurgy of a high-bypass turbofan engine, covering intake diffusion through nozzle expansion with worked equations.",
    "Write a thorough C++20 implementation and correctness proof of a lock-free multi-producer single-consumer ring buffer with cache-line padding, acquire-release ordering, and batch dequeue.",
    "Design a PostgreSQL schema, isolation strategy, and query plan for a multi-tenant double-entry ledger supporting idempotent transfers, FX lots, audit snapshots, and trial balances.",
    "Analyze Byzantine fault tolerance in HotStuff versus Tendermint, covering view-change complexity, pacemaker liveness, locking rules, responsive commits, and pipelined QC chaining.",
    "Write a complete Rust streaming BPE tokenizer and decoder with UTF-8 boundary buffering, special-token provenance tracking, and zero-copy slice borrowing.",
    "Compare 193nm immersion, 13.5nm EUV, and High-NA EUV lithography across source power, stochastic defects, pellicle transmission, anamorphic demagnification, and overlay budgets.",
    "Describe a modern NVMe SSD controller including FTL mapping, SLC caching, wear leveling, LDPC decoding, GC write amplification, PLP, and ZNS namespaces.",
    "Draft a detailed RFC migrating a monolithic HTTP gateway to a split-process architecture over Unix domain sockets with backpressure, graceful drain, and cancellation.",
]


def snapshot_net(hosts: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not hosts:
        return out
    script = r"""
set -euo pipefail
nvidia-smi --query-gpu=temperature.gpu,clocks.gr,power.draw,clocks_event_reasons.active --format=csv,noheader 2>/dev/null || echo "err"
for dev in /sys/class/infiniband/*; do
  [ -d "$dev/ports/1/hw_counters" ] || continue
  d=$(basename "$dev")
  for k in packet_seq_err out_of_sequence roce_adp_retrans rp_cnp_handled np_cnp_sent; do
    v=$(cat "$dev/ports/1/hw_counters/$k" 2>/dev/null || echo -1)
    echo "IB $d.$k $v"
  done
done
for iface in enp1s0f0np0 enP2p1s0f0np0 enp1s0f1np1 enP2p1s0f1np1; do
  ethtool -S "$iface" 2>/dev/null | awk -v i="$iface" '
    $1 ~ /^(rx|tx)_prio[03]_(bytes|buf_discard|pause):$/ {
      k=$1; sub(/:$/, "", k); print "ETH " i "." k " " $2
    }' || true
done
"""

    def probe(h: str) -> tuple[str, dict[str, Any]]:
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", h, "timeout", "10", "bash", "-s"],
            input=script,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        info: dict[str, Any] = {"gpu": lines[0] if lines else "", "ib": {}, "eth": {}}
        for ln in lines[1:]:
            parts = ln.split()
            if len(parts) != 3:
                continue
            tag, key, val = parts
            try:
                iv = int(val)
            except ValueError:
                iv = -1
            if tag == "IB":
                info["ib"][key] = iv
            elif tag == "ETH":
                info["eth"][key] = iv
        return h, info

    with cf.ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        for h, info in pool.map(probe, hosts):
            out[h] = info
    return out


def diff_net(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    totals: dict[str, int] = {}
    nonzero_pse: dict[str, int] = {}
    for h, po in post.items():
        pr = pre.get(h, {})
        for sec in ("ib", "eth"):
            for k, v in po.get(sec, {}).items():
                bv = pr.get(sec, {}).get(k, -1)
                if bv >= 0 and v >= 0:
                    d = v - bv
                    metric = k.split(".", 1)[1]
                    totals[metric] = totals.get(metric, 0) + d
                    if metric in ("packet_seq_err", "rx_prio0_buf_discard", "rx_prio3_buf_discard") and d != 0:
                        nonzero_pse[f"{h}:{k}"] = d
    return {"totals": totals, "nonzero_drops": nonzero_pse}


def stream_one(url: str, api_key: str, model: str, prompt: str, max_tokens: int, temp: float, timeout: float) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers, method="POST")
    t0 = time.perf_counter()
    chunk_times: list[float] = []
    usage: dict[str, Any] = {}
    err: str | None = None
    try:
        with open_request(req, timeout=timeout) as resp:
            for raw in resp:
                ln = raw.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data:"):
                    continue
                payload = ln[5:].strip()
                if not payload or payload == "[DONE]":
                    if payload == "[DONE]":
                        break
                    continue
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj.get("usage"), dict) and obj["usage"]:
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if (delta.get("content") or "") or (delta.get("reasoning_content") or "") or (delta.get("reasoning") or ""):
                        chunk_times.append(time.perf_counter())
    except Exception as exc:
        err = safe_error(exc)
    if not chunk_times and not err:
        err = "empty stream"
    t_end = time.perf_counter()
    comp = int(usage.get("completion_tokens") or len(chunk_times))
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    t_first = chunk_times[0] if chunk_times else None
    gen_s = (t_end - t_first) if t_first is not None else 0.0
    dec_tps = ((comp - 1) / gen_s) if (comp > 1 and gen_s > 0) else 0.0
    # Weight each SSE chunk equally by (comp / len(chunk_times)) when counting steady-window tokens.
    tok_per_chunk = (comp / len(chunk_times)) if chunk_times else 0.0
    return {
        "ok": err is None,
        "error": err,
        "t0": t0,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_ms": round(((t_first - t0) if t_first else (t_end - t0)) * 1000.0, 2),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp,
        "sse_chunks": len(chunk_times),
        "tok_per_chunk": tok_per_chunk,
        "decode_tps": dec_tps,
        "chunk_times": chunk_times,
    }


def detect_model(url: str, api_key: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url.rstrip("/") + "/v1/models", headers=headers)
    with open_request(req, timeout=10) as resp:
        return str(json.loads(resp.read().decode())["data"][0]["id"])


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="")
    add_client_options(ap, telemetry=True)
    ap.add_argument("--concurrencies", default="16,32")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    args.url, api_key = client_settings(ap, args, args.url)
    hosts = telemetry_hosts(ap, args)
    model = args.model or detect_model(args.url, api_key)
    nonce = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]

    pre = snapshot_net(hosts)
    # 1 warmup
    stream_one(args.url, api_key, model, f"Reply OK ({nonce}-w).", 8, 0.0, 60.0)

    rows = []
    for c in concs:
        prompts = [
            f"[steady={nonce} c={c} i={i:02d} s={hashlib.sha1(f'{nonce}-{c}-{i}'.encode()).hexdigest()[:8]}] "
            + TEMPLATES[i % len(TEMPLATES)]
            + f" Write at least 800 words and include worked example #{200 + i}."
            for i in range(c)
        ]
        b_pre = snapshot_net(hosts)
        t0 = time.perf_counter()
        res = []
        with cf.ThreadPoolExecutor(max_workers=c) as pool:
            futs = [pool.submit(stream_one, args.url, api_key, model, p, args.max_tokens, args.temperature, args.timeout) for p in prompts]
            for f in cf.as_completed(futs):
                res.append(f.result())
        wall = time.perf_counter() - t0
        b_post = snapshot_net(hosts)
        b_diff = diff_net(b_pre, b_post)

        ok = [r for r in res if r["ok"] and r["t_first"] is not None]
        tot_comp = sum(r["completion_tokens"] for r in ok)
        agg_e2e = tot_comp / wall if wall > 0 else 0.0

        # Steady window: all ok streams active [max(t_first), min(t_end)]
        steady_tps = None
        steady_s = 0.0
        steady_toks = 0.0
        if len(ok) == c and c > 0:
            ws = max(r["t_first"] for r in ok)
            we = min(r["t_end"] for r in ok)
            if we > ws + 0.5:
                steady_s = we - ws
                for r in ok:
                    cnt = sum(1 for t in r["chunk_times"] if ws < t <= we)
                    steady_toks += cnt * r["tok_per_chunk"]
                steady_tps = steady_toks / steady_s

        ttfts = sorted(r["ttft_ms"] for r in ok)
        decs = sorted(r["decode_tps"] for r in ok)
        row = {
            "concurrency": c,
            "max_tokens": args.max_tokens,
            "ok": len(ok),
            "wall_s": round(wall, 3),
            "total_completion_tokens": tot_comp,
            "agg_e2e_tps": round(agg_e2e, 2),
            "steady_window_s": round(steady_s, 3),
            "steady_window_tokens": round(steady_toks, 1),
            "steady_window_tps": round(steady_tps, 2) if steady_tps is not None else None,
            "per_stream_decode_med_tps": round(statistics.median(decs), 2) if decs else 0.0,
            "per_stream_decode_p10_tps": round(decs[int(0.10 * (len(decs) - 1))], 2) if decs else 0.0,
            "ttft_p50_ms": round(ttfts[int(0.50 * (len(ttfts) - 1))], 1) if ttfts else None,
            "ttft_p95_ms": round(ttfts[int(0.95 * (len(ttfts) - 1))], 1) if ttfts else None,
            "net_totals": b_diff["totals"],
            "nonzero_drops": b_diff["nonzero_drops"],
            "first_error": next((r["error"] for r in res if not r["ok"]), None),
        }
        rows.append(row)
        print(
            f"[steady] C{c:<2d} ok={len(ok)}/{c} agg_e2e={row['agg_e2e_tps']:7.2f} "
            f"steady={row['steady_window_tps']} ({row['steady_window_s']}s) "
            f"med={row['per_stream_decode_med_tps']:5.2f} ttft_p50={row['ttft_p50_ms']}ms "
            f"ttft_p95={row['ttft_p95_ms']}ms pse={b_diff['totals'].get('packet_seq_err')} "
            f"p0_drop={b_diff['totals'].get('rx_prio0_buf_discard')} "
            f"p3_drop={b_diff['totals'].get('rx_prio3_buf_discard')} "
            f"p3_pause={b_diff['totals'].get('rx_prio3_pause')} "
            f"p3_bytes={b_diff['totals'].get('rx_prio3_bytes')}",
            flush=True,
        )

    post = snapshot_net(hosts)
    out = {
        "schema": "spark-steady-v1",
        "arm": args.arm,
        "model": model,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": rows,
        "net_delta_total": diff_net(pre, post),
        "gpu_post": {h: post[h]["gpu"] for h in hosts},
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(out, indent=2) + "\n"
    p.write_text(blob)
    print(f"[steady] WROTE {p} sha256={hashlib.sha256(blob.encode()).hexdigest()[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
