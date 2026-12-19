#!/usr/bin/env python3
"""Quick smoke test for Anthropic /v1/messages endpoint."""
from __future__ import annotations

import json
import argparse
import urllib.request

from bench_shootout import add_client_options, client_settings, json_headers, open_request


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("base_url")
    ap.add_argument("model", nargs="?", default="deepseek-v4.1-flash")
    add_client_options(ap)
    args = ap.parse_args()
    base_url, api_key = client_settings(ap, args, args.base_url)
    model = args.model
    url = base_url + "/v1/messages"
    body = {
        "model": model,
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Compute 17 * 23 + 91 and reply with only the integer."}],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={**json_headers(api_key), "anthropic-version": "2023-06-01"},
        method="POST",
    )
    with open_request(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    blocks = data.get("content") or []
    txt = " ".join(b.get("text", "") for b in blocks if isinstance(b, dict))
    ok = "482" in txt
    print(f"anthropic /v1/messages: ok={ok} stop={data.get('stop_reason')} usage={data.get('usage')}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
