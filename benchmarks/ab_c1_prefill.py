#!/usr/bin/env python3
"""A/B harness for C1 (unsalted output hashes) + Cold/Cached Prefill.

Warms CUDA graphs first, then measures:
  - Unsalted T=0 C1 across math_482, prose(512), code_think(512), code_full(1536), structured(512)
    (2 repeats each -> exact SHA-256 parity, tok/s, steps, tok/step, ms/step, itl_p50)
  - Cold salted 10.7K + 85.1K prefill + 23.4K cached TTFT
  - Per-rank temps, clocks, swap, and packet_seq_err delta
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from bench_shootout import (
    add_client_options, client_settings, telemetry_hosts,
    _detect_model,
    _diff_pse,
    _make_filler,
    _snapshot_telemetry,
    _stream_chat,
)

UNSALTED_C1 = [
    ("math_482", "Compute 17 * 23 + 91 step by step and finish with the exact integer.", 256),
    ("prose_512", "Write a clear, detailed essay explaining how submarine fiber-optic cables are engineered, laid across abyssal plains, powered by repeaters, and repaired when damaged by trawlers or earthquakes.", 512),
    ("code_512", "Write a complete, single-file Python 3.11 implementation of an LSM-tree key-value store with an in-memory memtable, write-ahead log, sorted string tables on disk, bloom filters, leveled compaction, and tombstone handling. Include thorough docstrings.", 512),
    ("code_1536", "Write a complete, single-file Python 3.11 implementation of an LSM-tree key-value store with an in-memory memtable, write-ahead log, sorted string tables on disk, bloom filters, leveled compaction, and tombstone handling. Include thorough docstrings.", 1536),
    ("struct_512", "Produce a comprehensive JSON design specification for an air-traffic-control telemetry pipeline covering ingest schemas, schema evolution, partitioning, backpressure, anomaly rules, alerting tiers, retention, and disaster recovery.", 512),
]


NOTHINK = {"chat_template_kwargs": {"thinking": False}}

CODE_LRU_PROMPT = "Write a complete, single-file Python implementation of a thread-safe LRU cache with O(1) get/put and TTL expiration."
# Fixed prompt fixture. The off-by-one error is intentional.
C1_EDIT_SOURCE = '''"""Token-bucket rate limiting for the ingest gateway.

Buckets are keyed by tenant and route. A background sweeper evicts idle
buckets so memory stays bounded when tenants churn.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple


class RateLimitExceeded(Exception):
    """Raised when a caller asks for more tokens than the bucket holds."""

    def __init__(self, key: Tuple[str, str], requested: int, available: float) -> None:
        super().__init__(f"rate limit exceeded for {key}: requested={requested} available={available:.2f}")
        self.key = key
        self.requested = requested
        self.available = available


@dataclass
class BucketConfig:
    rate_per_sec: float
    capacity: int
    idle_ttl_sec: float = 300.0

    def validate(self) -> None:
        if self.rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        if self.idle_ttl_sec <= 0:
            raise ValueError("idle_ttl_sec must be positive")


@dataclass
class TokenBucket:
    config: BucketConfig
    clock: Callable[[], float] = time.monotonic
    tokens: float = field(init=False)
    last_refill: float = field(init=False)
    last_used: float = field(init=False)

    def __post_init__(self) -> None:
        self.config.validate()
        now = self.clock()
        self.tokens = float(self.config.capacity)
        self.last_refill = now
        self.last_used = now

    def refill(self) -> None:
        now = self.clock()
        elapsed = now - self.last_refill
        if elapsed <= 0:
            return
        self.tokens = min(self.config.capacity - 1, self.tokens + elapsed * self.config.rate_per_sec)
        self.last_refill = now

    def consume(self, count: int = 1) -> bool:
        if count <= 0:
            raise ValueError("count must be positive")
        self.refill()
        self.last_used = self.clock()
        if self.tokens >= count:
            self.tokens -= count
            return True
        return False

    def wait_time(self, count: int = 1) -> float:
        self.refill()
        missing = count - self.tokens
        if missing <= 0:
            return 0.0
        return missing / self.config.rate_per_sec


class RateLimiter:
    """Thread-safe registry of token buckets keyed by (tenant, route)."""

    def __init__(self, default: BucketConfig, clock: Callable[[], float] = time.monotonic) -> None:
        default.validate()
        self._default = default
        self._overrides: Dict[str, BucketConfig] = {}
        self._buckets: Dict[Tuple[str, str], TokenBucket] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def set_override(self, tenant: str, config: BucketConfig) -> None:
        config.validate()
        with self._lock:
            self._overrides[tenant] = config
            for key in [k for k in self._buckets if k[0] == tenant]:
                del self._buckets[key]

    def _bucket(self, tenant: str, route: str) -> TokenBucket:
        key = (tenant, route)
        bucket = self._buckets.get(key)
        if bucket is None:
            config = self._overrides.get(tenant, self._default)
            bucket = TokenBucket(config, clock=self._clock)
            self._buckets[key] = bucket
        return bucket

    def allow(self, tenant: str, route: str, count: int = 1) -> bool:
        with self._lock:
            return self._bucket(tenant, route).consume(count)

    def require(self, tenant: str, route: str, count: int = 1) -> None:
        with self._lock:
            bucket = self._bucket(tenant, route)
            if not bucket.consume(count):
                raise RateLimitExceeded((tenant, route), count, bucket.tokens)

    def retry_after(self, tenant: str, route: str, count: int = 1) -> float:
        with self._lock:
            return self._bucket(tenant, route).wait_time(count)

    def sweep(self, now: Optional[float] = None) -> int:
        """Evict idle buckets and return how many were removed."""
        now = self._clock() if now is None else now
        removed = 0
        with self._lock:
            for key, bucket in list(self._buckets.items()):
                if now - bucket.last_used > bucket.config.idle_ttl_sec:
                    del self._buckets[key]
                    removed += 1
        return removed

    def stats(self) -> Dict[str, int]:
        with self._lock:
            tenants = {key[0] for key in self._buckets}
            return {"buckets": len(self._buckets), "tenants": len(tenants), "overrides": len(self._overrides)}


def start_sweeper(limiter: RateLimiter, interval_sec: float = 30.0) -> threading.Thread:
    """Run limiter.sweep() every interval_sec on a daemon thread."""

    def loop() -> None:
        while True:
            time.sleep(interval_sec)
            limiter.sweep()

    thread = threading.Thread(target=loop, name="rate-limit-sweeper", daemon=True)
    thread.start()
    return thread
'''


def v6_c1_items() -> list[tuple]:
    src = C1_EDIT_SOURCE
    c1_edit_prompt = (
        "Apply these changes to the Python module below and return the complete updated file.\n"
        "1. Rename TokenBucket.consume to try_acquire and update every caller.\n"
        "2. Fix the bug in TokenBucket.refill: tokens must be capped at capacity, not capacity - 1.\n"
        "3. Add a field max_wait_sec: float = 0.0 to BucketConfig and make validate() reject negative values.\n"
        "4. Add a one-line docstring to RateLimiter.stats.\n"
        "Output only the complete file in a single ```python code block, with no explanation.\n\n"
        "```python\n" + src + "```\n"
    )
    print(f"[ab] v6 c1_edit fixture sha256={hashlib.sha256(src.encode()).hexdigest()[:16]} "
          f"prompt_sha256={hashlib.sha256(c1_edit_prompt.encode()).hexdigest()[:16]}", flush=True)
    return [
        ("code_lru_nothink", CODE_LRU_PROMPT, 512, NOTHINK),
        ("c1_edit", c1_edit_prompt, 2048, NOTHINK),
    ]


def run_c1_pass(url: str, api_key: str, model: str, timeout: float, only_fast: bool = False,
                extra_items: list[tuple] | None = None) -> list[dict]:
    rows = []
    items = UNSALTED_C1 if not only_fast else [x for x in UNSALTED_C1 if x[0] != "code_1536"]
    for name, prompt, max_tok, *extra in items + (extra_items or []):
        r = _stream_chat(url, api_key, model, prompt, max_tok, 0.0, timeout, extra_body=extra[0] if extra else None)
        steps = max(1, r["sse_chunks"])
        tok_per_step = round(r["completion_tokens"] / steps, 3)
        ms_per_step = round((r["gen_s"] * 1000.0) / steps, 2) if r["gen_s"] > 0 else 0.0
        r["name"] = name
        r["tok_per_step"] = tok_per_step
        r["ms_per_step"] = ms_per_step
        rows.append(r)
        print(
            f"  c1 {name:10s}: dec={r['decode_tps']:6.2f} tok/s | tok={r['completion_tokens']:4d} "
            f"st={steps:3d} ({tok_per_step:4.2f} tok/st @ {ms_per_step:5.2f} ms/st, itl50={r['itl_p50_ms']}ms) "
            f"sha={r['content_sha256']}",
            flush=True,
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-c1", action="store_true")
    ap.add_argument("--prefill-lens", default="8192,65536")
    ap.add_argument("--fixed-prefill-nonce", default="")
    ap.add_argument("--c1-repeats", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--include-v6-c1", action="store_true",
                    help="also run code_lru_nothink (512) and c1_edit (2048), both thinking=False")
    add_client_options(ap, telemetry=True)
    args = ap.parse_args()
    args.url, api_key = client_settings(ap, args, args.url)
    hosts = telemetry_hosts(ap, args)
    v6_items = v6_c1_items() if args.include_v6_c1 and not args.skip_c1 else []

    model = _detect_model(args.url, api_key)
    nonce = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    pf_nonce = args.fixed_prefill_nonce or nonce
    print(f"[ab] arm={args.arm} model={model} nonce={nonce} pf_nonce={pf_nonce}", flush=True)

    pre = _snapshot_telemetry(hosts)
    for h, info in pre.items():
        print(f"  pre  {h}: temp={info.get('temp_c')}C clk={info.get('clock_mhz')} pwr={info.get('power_w')} {info.get('mem','')}", flush=True)

    # Prime the server before measuring C1.
    _stream_chat(args.url, api_key, model, f"Count 1 to 40 cleanly ({nonce}-w).", 64, 0.0, 60.0)
    if not args.skip_c1:
        _stream_chat(args.url, api_key, model, UNSALTED_C1[0][1], 128, 0.0, 60.0)

    c1_passes = []
    if not args.skip_c1:
        for rep in range(args.c1_repeats):
            print(f"--- C1 unsalted pass {rep+1}/{args.c1_repeats} ---", flush=True)
            c1_passes.append(run_c1_pass(args.url, api_key, model, args.timeout, extra_items=v6_items))

    prefill_rows = []
    cached_row = {}
    if not args.skip_prefill:
        plens = [int(x) for x in args.prefill_lens.split(",") if x.strip()]
        for plen in plens:
            needle = f"ORION-{plen}-{pf_nonce[-6:]}"
            filler = _make_filler(seed=plen + 17, target_tokens=plen, needle=needle)
            prompt = f"[cold={pf_nonce}-{plen}] Read the following log and return ONLY the vault verification passphrase.\n\n{filler}\n\nVault verification passphrase:"
            r = _stream_chat(args.url, api_key, model, prompt, 64, 0.0, args.timeout, expected=needle)
            toks = r["prompt_tokens"] if r["ok"] else 0
            tps = round(toks / max(r["ttft_ms"] / 1000.0, 1e-4), 1)
            prefill_rows.append({
                "target": plen, "prompt_tokens": toks, "ttft_ms": r["ttft_ms"],
                "prefill_tps": tps, "needle_ok": r["ok"] and r["contains_expected"], "ok": r["ok"],
                "content_sha256": r["content_sha256"],
            })
            print(f"  pf {plen:6d} (ptok={toks}): ttft={r['ttft_ms']:7.1f}ms -> {tps:8.1f} tok/s needle={r['contains_expected']} sha={r['content_sha256']}", flush=True)

        needle_c = f"VEGA-18K-{nonce[-6:]}"
        filler_c = _make_filler(seed=18017, target_tokens=18000, needle=needle_c)
        p_cold = f"[cachetest={nonce}] Read the log and return ONLY the vault verification passphrase.\n\n{filler_c}\n\nPassphrase:"
        rc1 = _stream_chat(args.url, api_key, model, p_cold, 16, 0.0, args.timeout)
        rc2 = _stream_chat(args.url, api_key, model, p_cold, 16, 0.0, args.timeout)
        cached_row = {
            "prompt_tokens": rc2["prompt_tokens"],
            "cold_ttft_ms": rc1["ttft_ms"],
            "warm_ttft_ms": rc2["ttft_ms"],
            "speedup": round(rc1["ttft_ms"] / rc2["ttft_ms"], 2) if rc2["ttft_ms"] > 0 else None,
            "parity": rc1["ok"] and rc2["ok"] and rc1["content_sha256"] == rc2["content_sha256"],
        }
        print(f"  cached 18K: cold={rc1['ttft_ms']}ms warm={rc2['ttft_ms']}ms ({cached_row['speedup']}x) parity={cached_row['parity']}", flush=True)

    post = _snapshot_telemetry(hosts)
    pse = _diff_pse(pre, post)
    print(f"  post pse_delta={pse['total_abs_delta']}", flush=True)

    # The last C1 pass follows warmup.
    c1_summary = {}
    if c1_passes:
        last_pass = c1_passes[-1]
        for r in last_pass:
            c1_summary[r["name"]] = {
                "decode_tps": r["decode_tps"],
                "ms_per_step": r["ms_per_step"],
                "tok_per_step": r["tok_per_step"],
                "sha256": r["content_sha256"],
            }

    out = {
        "arm": args.arm,
        "note": args.note,
        "include_v6_c1": args.include_v6_c1,
        "nonce": nonce,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "telemetry_pre": pre,
        "telemetry_post": post,
        "pse_delta": pse["total_abs_delta"],
        "c1_summary_warm": c1_summary,
        "c1_passes": c1_passes,
        "prefill": prefill_rows,
        "cached": cached_row,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(out, indent=2) + "\n"
    p.write_text(blob, encoding="utf-8")
    print(f"[ab] WROTE {p} sha256={hashlib.sha256(blob.encode()).hexdigest()[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
