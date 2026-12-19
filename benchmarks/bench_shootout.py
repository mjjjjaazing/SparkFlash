#!/usr/bin/env python3
"""Same-harness 4x DGX Spark benchmark & telemetry shoot-out runner.

Stdlib-only Python 3.10+. Sends identical deterministic prompt sets (salted per
run with an opaque nonce so cold runs never collide with cached prefixes) to any
OpenAI-compatible `/v1/chat/completions` endpoint, optionally captures per-rank GPU temp,
clock, throttle, and `packet_seq_err` deltas over SSH, and writes a
JSON receipt plus SHA-256 checksum. Never prints API keys.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import ipaddress
import re
import urllib.parse
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # Do not forward credentials to a redirect target.


_http = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def open_request(req, timeout):
    try:
        return _http.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        # Never include the response body, headers, URL or reason phrase.
        exc.close()
        raise urllib.error.HTTPError("", exc.code, "request failed", {}, None) from None


def safe_error(exc):
    return f"HTTP {exc.code}" if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__


def add_client_options(ap, telemetry=False):
    auth = ap.add_mutually_exclusive_group()
    auth.add_argument("--api-key", help="Bearer token (prefer OPENAI_API_KEY to avoid process listings)")
    auth.add_argument("--api-key-file", help="File containing a bearer token")
    ap.add_argument("--allow-insecure-http", action="store_true",
                    help="Permit sending a bearer token in cleartext off loopback")
    if telemetry:
        ap.add_argument("--telemetry-hosts", default="", metavar="HOST,...",
                        help="Opt in to SSH telemetry for these hosts (disabled by default)")


def client_settings(ap, args, url):
    key = args.api_key
    if args.api_key_file:
        key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    if key is None:
        key = os.getenv("BENCH_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        ap.error("invalid base URL")
    if parts.scheme not in ("http", "https") or not host or re.search(r"[\s%\\]", host):
        ap.error("expected an HTTP(S) base URL")
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if key and parts.scheme == "http" and not local and not args.allow_insecure_http:
        ap.error("Bearer token would travel over unencrypted HTTP. Use HTTPS or --allow-insecure-http.")
    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority += f":{port}"
    # A base URL is a server plus optional path prefix. Drop all URL credentials.
    base = urllib.parse.urlunsplit((parts.scheme, authority, parts.path.rstrip("/"), "", ""))
    return base, key


def telemetry_hosts(ap, args):
    hosts = [h.strip() for h in args.telemetry_hosts.split(",") if h.strip()]
    if any(not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@:-]*", h) for h in hosts):
        ap.error("invalid SSH telemetry host")
    return hosts


def json_headers(key):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers

WORDS = (
    "amber cedar flint harbor ivory jasper kelp linden marble nectar ochre pine "
    "quartz river slate timber umber velvet willow yarrow zenith alpha bravo delta "
    "epoch fiber gamma helix index joule kappa lumen matrix nexus omega prism "
    "quanta radix sigma theta umbra vector xenon yield zeta anvil brook crest "
    "drift ember forge glade haven inlet knoll ledge marsh notch orbit perch "
    "ridge shoal spire talon vale wisp"
).split()

C1_PROMPTS = [
    ("prose", "Write a clear, detailed essay explaining how submarine fiber-optic cables are engineered, laid across abyssal plains, powered by repeaters, and repaired when damaged by trawlers or earthquakes."),
    ("code", "Write a complete, single-file Python 3.11 implementation of an LSM-tree key-value store with an in-memory memtable, write-ahead log, sorted string tables on disk, bloom filters, leveled compaction, and tombstone handling. Include thorough docstrings."),
    ("structured", "Produce a comprehensive JSON design specification for an air-traffic-control telemetry pipeline covering ingest schemas, schema evolution, partitioning, backpressure, anomaly rules, alerting tiers, retention, and disaster recovery."),
]

BATCH_TEMPLATES = [
    "Explain the thermodynamics, compressor-stage aerodynamics, and cooling-passage metallurgy of a high-bypass turbofan engine, starting from intake diffusion through nozzle expansion.",
    "Implement a lock-free single-producer single-consumer ring buffer in C++20 with cache-line padding, acquire-release memory ordering, batch enqueue/dequeue, and a concise correctness argument.",
    "Design a PostgreSQL schema and SQL query plan for a multi-tenant double-entry ledger supporting idempotent transfers, multi-currency FX lots, audit snapshots, and point-in-time trial balances.",
    "Analyze the Byzantine fault tolerance guarantees of HotStuff versus Tendermint, focusing on view-change message complexity, pacemaker liveness, locking rules, and pipelined commit latency.",
    "Write a Rust module implementing a streaming BPE tokenizer decoder with UTF-8 boundary buffering, special-token provenance tracking, and zero-copy slice borrowing where possible.",
    "Compare optical lithography at 193nm immersion versus 13.5nm EUV and High-NA EUV across source power, stochastic defects, pellicle transmission, anamorphic demagnification, and overlay budgets.",
    "Describe the architecture of a modern NVMe SSD controller including FTL mapping, SLC caching, wear leveling, LDPC error correction, garbage collection write amplification, and ZNS namespaces.",
    "Draft a thorough engineering RFC for migrating a monolithic HTTP gateway to a split-process design over Unix domain sockets with backpressure, graceful drain, and deterministic request cancellation.",
]

SANITY_PROMPTS = [
    ("math_482", "Compute 17 * 23 + 91 step by step and finish with the exact integer.", "482"),
    ("code_pow2", "Write a concise C++20 function uint32_t next_pow2(uint32_t x) returning the smallest power of two >= x (1 for 0).", "next_pow2"),
]


def _make_filler(seed: int, target_tokens: int, needle: str, needle_frac: float = 0.63) -> str:
    rng = random.Random(seed)
    # ~1.3 tokens per short English word + punctuation -> conservative word count.
    n_words = max(64, int(target_tokens * 0.78))
    chunks: list[str] = []
    needle_idx = int(n_words * needle_frac)
    for i in range(n_words):
        if i == needle_idx:
            chunks.append(f" [RECORD: The vault verification passphrase is {needle}.] ")
        if i % 16 == 0:
            chunks.append(f"S{i // 16:04d}:")
        chunks.append(WORDS[rng.randrange(len(WORDS))])
        if i % 16 == 15:
            chunks.append(".")
    return " ".join(chunks)


def _snapshot_telemetry(hosts: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not hosts:
        return out

    def probe(h: str) -> tuple[str, dict[str, Any]]:
        script = r"""
set -euo pipefail
nvidia-smi --query-gpu=temperature.gpu,clocks.gr,power.draw,clocks_event_reasons.active --format=csv,noheader 2>/dev/null || echo "err"
for p in /sys/class/infiniband/*/ports/*; do
  [ -d "$p/hw_counters" ] || continue
  dev=$(basename "$(dirname "$(dirname "$p")")")
  pn=$(basename "$p")
  pse=$(cat "$p/hw_counters/packet_seq_err" 2>/dev/null || echo -1)
  echo "CTR $dev:$pn $pse"
done
free -m | awk 'NR==2{print "MEM used=" $3 " avail=" $7}'
"""
        try:
            proc = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", h, "timeout", "10", "bash", "-s"],
                input=script,
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
        except Exception as exc:
            return h, {"error": safe_error(exc)}
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        info: dict[str, Any] = {"raw_gpu": lines[0] if lines else "", "packet_seq_err": {}}
        if lines and "," in lines[0]:
            parts = [p.strip() for p in lines[0].split(",")]
            if len(parts) >= 4:
                info["temp_c"] = parts[0]
                info["clock_mhz"] = parts[1]
                info["power_w"] = parts[2]
                info["throttle"] = parts[3]
        for ln in lines[1:]:
            if ln.startswith("CTR "):
                _, name, val = ln.split(None, 2)
                try:
                    info["packet_seq_err"][name] = int(val)
                except ValueError:
                    info["packet_seq_err"][name] = -1
            elif ln.startswith("MEM "):
                info["mem"] = ln[4:]
        return h, info

    with cf.ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        for h, info in pool.map(probe, hosts):
            out[h] = info
    return out


def _diff_pse(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    deltas: dict[str, dict[str, int]] = {}
    total = 0
    for h, p_info in post.items():
        b_info = pre.get(h, {})
        b_ctr = b_info.get("packet_seq_err", {})
        p_ctr = p_info.get("packet_seq_err", {})
        hd: dict[str, int] = {}
        for k, v in p_ctr.items():
            if k in b_ctr and b_ctr[k] >= 0 and v >= 0:
                d = v - b_ctr[k]
                hd[k] = d
                total += abs(d)
        deltas[h] = hd
    return {"total_abs_delta": total if any(deltas.values()) else None, "per_host": deltas}


def _stream_chat(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    extra_body: dict[str, Any] | None = None,
    expected: str | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    itls: list[float] = []
    chunks_with_text = 0
    text_parts: list[str] = []
    reason_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    err_msg: str | None = None

    try:
        with open_request(req, timeout=timeout) as resp:
            for raw in resp:
                ln = raw.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data:"):
                    continue
                payload = ln[5:].strip()
                if payload == "[DONE]":
                    break
                if not payload:
                    continue
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj.get("usage"), dict) and obj["usage"]:
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or ""
                    rpiece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if piece or rpiece:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        elif last_tok_t is not None:
                            itls.append((now - last_tok_t) * 1000.0)
                        last_tok_t = now
                        chunks_with_text += 1
                        if piece:
                            text_parts.append(piece)
                        if rpiece:
                            reason_parts.append(rpiece)
    except Exception as exc:
        err_msg = safe_error(exc)
    if not chunks_with_text and not err_msg:
        err_msg = "empty stream"

    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
    gen_s = (t_end - first_tok_t) if first_tok_t is not None else 0.0
    comp_tok = int(usage.get("completion_tokens") or chunks_with_text)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tok = ptd.get("cached_tokens")
    full_text = "".join(text_parts)
    full_reason = "".join(reason_parts)
    decode_tps = ((comp_tok - 1) / gen_s) if (comp_tok > 1 and gen_s > 0) else (comp_tok / wall_s if wall_s > 0 else 0.0)
    return {
        "ok": err_msg is None,
        "error": err_msg,
        "wall_s": round(wall_s, 4),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "gen_s": round(gen_s, 4),
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "sse_chunks": chunks_with_text,
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(comp_tok / wall_s, 2) if wall_s > 0 else 0.0,
        "itl_p50_ms": round(statistics.median(itls), 2) if itls else None,
        "itl_p95_ms": round(sorted(itls)[int(0.95 * (len(itls) - 1))], 2) if itls else None,
        "itl_max_ms": round(max(itls), 2) if itls else None,
        "finish_reason": finish_reason,
        "content_sha256": hashlib.sha256((full_reason + "\n---\n" + full_text).encode("utf-8")).hexdigest()[:16],
        # Preserve the original 160-character scoring window without exporting text.
        "contains_expected": expected in (full_text or full_reason)[-160:] if expected else None,
    }


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(s[int(p * (len(s) - 1))], 2)


def _detect_model(base_url: str, api_key: str) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    with open_request(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data") or []
    if not items:
        raise RuntimeError("no models returned by /v1/models")
    return str(items[0]["id"])


def run_batch(
    base_url: str,
    api_key: str,
    model: str,
    conc: int,
    max_tokens: int,
    temperature: float,
    run_nonce: str,
    timeout: float,
) -> dict[str, Any]:
    prompts = [
        f"[run={run_nonce} stream={i:02d} salt={hashlib.sha1(f'{run_nonce}-{conc}-{i}'.encode()).hexdigest()[:10]}] "
        + BATCH_TEMPLATES[i % len(BATCH_TEMPLATES)]
        + f" Include a concrete numerical example numbered #{100 + i}."
        for i in range(conc)
    ]
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [
            pool.submit(_stream_chat, base_url, api_key, model, p, max_tokens, temperature, timeout)
            for p in prompts
        ]
        for fut in cf.as_completed(futs):
            results.append(fut.result())
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in results if r["ok"]]
    tot_comp = sum(r["completion_tokens"] for r in ok_res)
    tot_prompt = sum(r["prompt_tokens"] for r in ok_res)
    cached_vals = [r["cached_tokens"] for r in ok_res if r["cached_tokens"] is not None]
    return {
        "concurrency": conc,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "ok": len(ok_res),
        "errors": len(results) - len(ok_res),
        "first_error": next((r["error"] for r in results if not r["ok"]), None),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_prompt,
        "total_cached_tokens": sum(cached_vals) if cached_vals else None,
        "total_completion_tokens": tot_comp,
        "agg_e2e_tps": round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0,
        "per_stream_decode_median_tps": round(statistics.median(r["decode_tps"] for r in ok_res), 2) if ok_res else 0.0,
        "per_stream_decode_mean_tps": round(statistics.mean(r["decode_tps"] for r in ok_res), 2) if ok_res else 0.0,
        "ttft_p50_ms": _pct([r["ttft_ms"] for r in ok_res], 0.50),
        "ttft_p95_ms": _pct([r["ttft_ms"] for r in ok_res], 0.95),
        "itl_p95_max_ms": max((r["itl_p95_ms"] for r in ok_res if r["itl_p95_ms"] is not None), default=None),
    }


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False, description="Same-harness 4-Spark shoot-out benchmark")
    ap.add_argument("--arm", required=True, help="Short label for this engine arm (e.g. turbo)")
    ap.add_argument("--url", required=True, help="Base URL, e.g. http://127.0.0.1:8199")
    ap.add_argument("--model", default="", help="Model ID (auto-detected if omitted)")
    add_client_options(ap, telemetry=True)
    ap.add_argument("--concurrencies", default="8,16,32", help="Comma-separated batch concurrencies")
    ap.add_argument("--prefill-lens", default="8192,32768,65536", help="Comma-separated target cold prefill token counts")
    ap.add_argument("--c1-tokens", type=int, default=512)
    ap.add_argument("--batch-tokens", type=int, default=384)
    ap.add_argument("--c1-repeats", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    args.url, api_key = client_settings(ap, args, args.url)
    hosts = telemetry_hosts(ap, args)
    model = args.model or _detect_model(args.url, api_key)
    run_nonce = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    plens = [int(x) for x in args.prefill_lens.split(",") if x.strip()]

    print(f"[shootout] arm={args.arm} url={args.url} model={model} nonce={run_nonce}", flush=True)
    pre_tel = _snapshot_telemetry(hosts)
    for h, info in pre_tel.items():
        print(f"  pre  {h}: temp={info.get('temp_c')}C clk={info.get('clock_mhz')} pwr={info.get('power_w')} {info.get('mem','')}", flush=True)

    # Warmup (2 tiny prompts)
    for w in range(2):
        _stream_chat(args.url, api_key, model, f"Reply with OK ({run_nonce}-w{w}).", 8, 0.0, 60.0)

    # 1. Sanity & T=0 determinism (2 repeats each)
    sanity: list[dict[str, Any]] = []
    for name, prompt, expect in SANITY_PROMPTS:
        r1 = _stream_chat(args.url, api_key, model, prompt, 256, 0.0, args.timeout, expected=expect)
        r2 = _stream_chat(args.url, api_key, model, prompt, 256, 0.0, args.timeout)
        det = r1["ok"] and r2["ok"] and r1["content_sha256"] == r2["content_sha256"]
        hit = r1["ok"] and r1["contains_expected"]
        sanity.append({"name": name, "deterministic": det, "contains_expect": hit, "r1": r1, "r2": r2})
        print(f"  sanity {name}: det={det} expect={hit} tok={r1['completion_tokens']} tps={r1['decode_tps']} ttft={r1['ttft_ms']}ms", flush=True)

    # 2. C1 decode across prose/code/structured (T=0 and T=1.0)
    c1_rows: list[dict[str, Any]] = []
    for temp in (0.0, 1.0):
        for rep in range(args.c1_repeats):
            for cat, prompt in C1_PROMPTS:
                salted = f"[nonce={run_nonce}-t{temp}-r{rep}-{cat}] {prompt}"
                r = _stream_chat(args.url, api_key, model, salted, args.c1_tokens, temp, args.timeout)
                r["category"] = cat
                r["temperature"] = temp
                r["repeat"] = rep
                c1_rows.append(r)
                print(f"  c1 T={temp} {cat:10s} r{rep}: ok={r['ok']} tok={r['completion_tokens']} dec={r['decode_tps']:6.2f} e2e={r['e2e_tps']:6.2f} ttft={r['ttft_ms']:6.1f}ms cached={r['cached_tokens']}", flush=True)

    # 3. Cold prefill + needle + cached repeat
    prefill_rows: list[dict[str, Any]] = []
    for plen in plens:
        needle = f"ORION-{plen}-{run_nonce[-6:]}"
        filler = _make_filler(seed=plen + 17, target_tokens=plen, needle=needle)
        prompt = f"[cold={run_nonce}-{plen}] Read the following log and return ONLY the vault verification passphrase.\n\n{filler}\n\nVault verification passphrase:"
        r = _stream_chat(args.url, api_key, model, prompt, 32, 0.0, args.timeout, expected=needle)
        toks = r["prompt_tokens"] if r["ok"] else 0
        ttft_s = max(r["ttft_ms"] / 1000.0, 1e-4)
        pf_tps = round(toks / ttft_s, 1)
        needle_ok = r["ok"] and r["contains_expected"]
        prefill_rows.append({
            "target_tokens": plen,
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_ms": r["ttft_ms"],
            "prefill_tps": pf_tps,
            "needle_ok": needle_ok,
            "ok": r["ok"],
            "error": r["error"],
        })
        print(f"  prefill {plen:6d}: ok={r['ok']} ptok={r['prompt_tokens']} cached={r['cached_tokens']} ttft={r['ttft_ms']:8.1f}ms tps={pf_tps:8.1f} needle={needle_ok}", flush=True)

    # 4. Cached TTFT (18K exact repeat)
    cached_row: dict[str, Any] = {}
    if plens:
        needle_c = f"VEGA-18K-{run_nonce[-6:]}"
        filler_c = _make_filler(seed=18017, target_tokens=18000, needle=needle_c)
        p_cold = f"[cachetest={run_nonce}] Read the log and return ONLY the vault verification passphrase.\n\n{filler_c}\n\nPassphrase:"
        rc1 = _stream_chat(args.url, api_key, model, p_cold, 16, 0.0, args.timeout)
        rc2 = _stream_chat(args.url, api_key, model, p_cold, 16, 0.0, args.timeout)
        cached_row = {
            "target_tokens": 18000,
            "cold_ttft_ms": rc1["ttft_ms"],
            "cold_cached_tokens": rc1["cached_tokens"],
            "warm_ttft_ms": rc2["ttft_ms"],
            "warm_cached_tokens": rc2["cached_tokens"],
            "prompt_tokens": rc2["prompt_tokens"],
            "speedup": round(rc1["ttft_ms"] / rc2["ttft_ms"], 2) if rc2["ttft_ms"] > 0 else None,
            "parity": rc1["ok"] and rc2["ok"] and rc1["content_sha256"] == rc2["content_sha256"],
        }
        print(f"  cached 18K: cold={rc1['ttft_ms']}ms warm={rc2['ttft_ms']}ms speedup={cached_row['speedup']}x cached={rc2['cached_tokens']} parity={cached_row['parity']}", flush=True)

    # 5. Concurrent decode batches (T=0.0)
    batch_rows: list[dict[str, Any]] = []
    for c in concs:
        br = run_batch(args.url, api_key, model, c, args.batch_tokens, 0.0, run_nonce, args.timeout)
        batch_rows.append(br)
        print(f"  batch C{c:<2d}: ok={br['ok']}/{c} agg_e2e={br['agg_e2e_tps']:7.2f} strm_med={br['per_stream_decode_median_tps']:5.2f} ttft_p50={br['ttft_p50_ms']}ms cached={br['total_cached_tokens']} wall={br['wall_s']}s", flush=True)
        if br["first_error"]:
            print(f"    err: {br['first_error']}", flush=True)

    post_tel = _snapshot_telemetry(hosts)
    pse_delta = _diff_pse(pre_tel, post_tel)
    print(f"  post packet_seq_err total_abs_delta={pse_delta['total_abs_delta']}", flush=True)

    c1_t0 = [r["decode_tps"] for r in c1_rows if r["ok"] and r["temperature"] == 0.0]
    c1_t1 = [r["decode_tps"] for r in c1_rows if r["ok"] and r["temperature"] == 1.0]
    summary = {
        "c1_t0_mean_decode_tps": round(statistics.mean(c1_t0), 2) if c1_t0 else None,
        "c1_t1_mean_decode_tps": round(statistics.mean(c1_t1), 2) if c1_t1 else None,
        "c1_t0_by_cat": {r["category"]: r["decode_tps"] for r in c1_rows if r["ok"] and r["temperature"] == 0.0 and r["repeat"] == 0},
        "batch_agg_e2e_tps": {f"c{b['concurrency']}": b["agg_e2e_tps"] for b in batch_rows},
        "prefill_tps": {f"{p['target_tokens']}": p["prefill_tps"] for p in prefill_rows},
        "cached_18k_ttft_ms": cached_row.get("warm_ttft_ms"),
        "packet_seq_err_abs_delta": pse_delta["total_abs_delta"],
        "sanity_all_det": all(s["deterministic"] for s in sanity),
    }

    receipt = {
        "schema": "spark-shootout-v1",
        "harness": "benchmarks/bench_shootout.py",
        "arm": args.arm,
        "note": args.note,
        "url": args.url,
        "model": model,
        "run_nonce": run_nonce,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "telemetry_pre": pre_tel,
        "telemetry_post": post_tel,
        "packet_seq_err_delta": pse_delta,
        "summary": summary,
        "sanity": sanity,
        "c1": c1_rows,
        "prefill": prefill_rows,
        "cached": cached_row,
        "batches": batch_rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(receipt, indent=2) + "\n"
    out_path.write_text(blob, encoding="utf-8")
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    print(f"[shootout] WROTE {out_path} sha256={digest}", flush=True)
    print(f"[shootout] SUMMARY {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
