#!/usr/bin/env python3
"""Verify native Vision (16x16 red PNG -> 'red') and record 3-prompt C1 SHA-256 hashes."""
from __future__ import annotations

import base64
import hashlib
import json
import struct
import argparse
import urllib.request

from bench_shootout import add_client_options, client_settings, json_headers, open_request
import zlib


def make_solid_png_b64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    row = bytes(rgb) * width
    for _ in range(height):
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw)))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def post_json(api_key: str, url: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=json_headers(api_key),
        method="POST",
    )
    with open_request(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


C1_PROMPTS = [
    ("math", "Prove whether 2027 is prime and compute 2027 * 13 + 7 step by step."),
    ("code", "Write a clean Python function for Dijkstra's shortest path using heapq with type annotations."),
    ("prose", "Explain in three concise paragraphs why LPDDR5X memory bandwidth governs decode latency on unified-memory GPUs."),
]


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("base_url")
    ap.add_argument("out_path")
    ap.add_argument("model", nargs="?", default="deepseek-v4.1-flash")
    add_client_options(ap)
    args = ap.parse_args()
    base_url, api_key = client_settings(ap, args, args.base_url)
    model = args.model
    out_path = args.out_path
    # 1. Native Vision smoke test (solid red 16x16 PNG)
    b64 = make_solid_png_b64(16, 16, (255, 0, 0))
    vis_resp = post_json(
        api_key,
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": "What single dominant color is this image? Reply with one word."},
                    ],
                }
            ],
        },
    )
    vis_msg = vis_resp["choices"][0]["message"]
    vis_text = (vis_msg.get("content") or "") + " " + (vis_msg.get("reasoning_content") or "")
    vis_ok = "red" in vis_text.lower()
    print(f"[vision] ok={vis_ok} usage={vis_resp.get('usage')}")

    # 2. C1 greedy 128-token hashes across 3 diverse prompts
    c1_results = {}
    for name, prompt in C1_PROMPTS:
        r = post_json(
            api_key,
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        m = r["choices"][0]["message"]
        full = (m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or "")
        h = hashlib.sha256(full.encode("utf-8")).hexdigest()[:16]
        usage = r.get("usage", {})
        c1_results[name] = {
            "sha256_16": h,
            "completion_tokens": usage.get("completion_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "text_len": len(full),
        }
        print(f"[c1_hash] {name:6s} sha256={h} comp_tok={usage.get('completion_tokens')} len={len(full)}")

    out = {"vision": {"ok": vis_ok}, "c1": c1_results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path}")
    return 0 if vis_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
