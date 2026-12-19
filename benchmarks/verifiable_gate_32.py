#!/usr/bin/env python3
"""
Live C=32 verifiable quality gate (32 distinct deterministic math/logic/code/format tasks
fired concurrently so OEA_CAP activates across all 32 streams).
"""
import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request

from bench_shootout import add_client_options, client_settings, json_headers, open_request, safe_error

TASKS = [
    ("m01", "Compute 347 * 89 + 1523. Put the final integer on the last line.", "32406"),
    ("m02", "Compute 1024 * 67 - 4891. Put the final integer on the last line.", "63717"),
    ("m03", "What is the remainder when 7^100 is divided by 13? Put the final integer on the last line.", "9"),
    ("m04", "How many positive divisors does 360 have? Put the final integer on the last line.", "24"),
    ("m05", "Find gcd(462, 1071). Put the final integer on the last line.", "21"),
    ("m06", "Compute C(12, 5) = 12 choose 5. Put the final integer on the last line.", "792"),
    ("m07", "Sum of the first 50 positive integers (1 + 2 + ... + 50). Put the final integer on the last line.", "1275"),
    ("m08", "Sum of squares 1^2 + 2^2 + ... + 15^2. Put the final integer on the last line.", "1240"),
    ("m09", "Convert hexadecimal 0x1A3F to decimal. Put the final integer on the last line.", "6719"),
    ("m10", "Convert binary 110101101 to decimal. Put the final integer on the last line.", "429"),
    ("m11", "Solve 13x - 47 = 161 for x. Put the final integer on the last line.", "16"),
    ("m12", "What is the 15th Fibonacci number (with F_1=1, F_2=1, F_3=2)? Put the final integer on the last line.", "610"),
    ("m13", "Compute lcm(28, 36, 45). Put the final integer on the last line.", "1260"),
    ("m14", "What is 2^16 - 3^9? Put the final integer on the last line.", "45853"),
    ("m15", "How many distinct permutations of the letters in MISSISSIPPI? Put the final integer on the last line.", "34650"),
    ("m16", "Compute the determinant of [[3, 5], [7, 19]]. Put the final integer on the last line.", "22"),
    ("m17", "If f(x) = 3x^3 - 2x + 7, what is f'(4)? Put the final integer on the last line.", "142"),
    ("m18", "How many prime numbers are strictly between 50 and 100? Put the final integer on the last line.", "10"),
    ("m19", "What is the smallest positive integer n such that 3n ≡ 1 (mod 17)? Put the final integer on the last line.", "6"),
    ("m20", "A rectangle has perimeter 68 and area 273. What is its longer side? Put the final integer on the last line.", "21"),
    ("c01", "In Python: `print(sum(x*x for x in range(1, 10) if x % 2 == 1))`. Exact integer output on last line.", "165"),
    ("c02", "In Python: `a=[3,1,4,1,5,9,2,6]; print(sum(sorted(a)[2:6]))`. Exact integer output on last line.", "14"),
    ("c03", "In Python: `print(len(set('abracadabra') | set('alacazam')))`. Exact integer output on last line.", "8"),
    ("c04", "In Python: `x=1; [x:=x*2+1 for _ in range(5)]; print(x)`. Exact integer output on last line.", "63"),
    ("c05", "In Python: `print(sum(int(c) for c in str(2**20)))`. Exact integer output on last line.", "31"),
    ("c06", "In Python: `d={i:i%3 for i in range(12)}; print(sum(k for k,v in d.items() if v==2))`. Exact integer on last line.", "26"),
    ("c07", "In Python: `print((0b101101 & 0b011101) | 0b100010)`. Exact decimal integer on last line.", "47"),
    ("c08", "In Python: `print(sum(i for i in range(1, 50) if i%3==0 or i%5==0))`. Exact integer on last line.", "543"),
    ("l01", "Three boxes hold 1, 2, 3 apples. You double box A, move 2 from C to B, then multiply all by 5. Total apples? Integer on last line.", "35"),
    ("l02", "A train travels 180 km at 60 km/h and 180 km at 90 km/h. What is its average speed in km/h? Integer on last line.", "72"),
    ("l03", "In a tournament of 23 players (single elimination, no ties), how many matches are played to crown a champion? Integer on last line.", "22"),
    ("l04", "How many trailing zeros does 100! (100 factorial) have in base 10? Integer on last line.", "24"),
]
assert len(TASKS) == 32

# Self-verify expected answers where easy at import time:
assert 347 * 89 + 1523 == 32406
assert 1024 * 67 - 4891 == 63717
assert pow(7, 100, 13) == 9
assert 2**16 - 3**9 == 45853
assert 3 * 19 - 5 * 7 == 22
assert 9 * 16 - 2 == 142
assert (3 * 6) % 17 == 1
assert (21 + 13) * 2 == 68 and 21 * 13 == 273
assert sum(x * x for x in range(1, 10) if x % 2 == 1) == 165
assert sum(sorted([3, 1, 4, 1, 5, 9, 2, 6])[2:6]) == 14
assert len(set("abracadabra") | set("alacazam")) == 8
assert sum(int(c) for c in str(2**20)) == 31
assert sum(k for k in range(12) if k % 3 == 2) == 26
assert ((0b101101 & 0b011101) | 0b100010) == 47
assert sum(i for i in range(1, 50) if i % 3 == 0 or i % 5 == 0) == 543
assert (2 + 4 + 1) * 5 == 35
assert 360 // (3 + 2) == 72

def run_one(url, api_key, model, tid, prompt, want, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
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
    try:
        with open_request(req, timeout=240) as r:
            res = json.loads(r.read().decode("utf-8"))
        dt = time.monotonic() - t0
        msg = res["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        if not text:
            text = (msg.get("reasoning_content") or "").strip()
        nums = re.findall(r"-?\d[\d,]*", text.splitlines()[-1] if text.splitlines() else "")
        if not nums:
            nums = re.findall(r"-?\d[\d,]*", text)
        got = nums[-1].replace(",", "") if nums else ""
        toks = res.get("usage", {}).get("completion_tokens", 0)
        return {"id": tid, "ok": got == want, "want": want, "got": got, "toks": toks, "wall_s": round(dt, 3)}
    except Exception as e:
        return {"id": tid, "ok": False, "want": want, "got": f"ERR:{safe_error(e)}", "toks": 0, "wall_s": round(time.monotonic() - t0, 3)}

def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--out", help="Optional JSON receipt")
    add_client_options(ap)
    args = ap.parse_args()
    args.url, api_key = client_settings(ap, args, args.url)

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        res = list(ex.map(lambda x: run_one(args.url, api_key, args.model, x[0], x[1], x[2], args.max_tokens), TASKS))
    wall = time.monotonic() - t0
    passed = sum(1 for r in res if r["ok"])
    tot_tok = sum(r["toks"] for r in res)
    tps = tot_tok / wall if wall > 0 else 0.0
    print(f"[gate32] {passed}/32 PASS | tokens={tot_tok} wall={wall:.2f}s agg_e2e={tps:.1f} tok/s")
    for r in res:
        if not r["ok"]:
            print(f"  FAIL {r['id']}: want={r['want']} got={r['got']} toks={r['toks']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"passed": passed, "total": 32, "tokens": tot_tok, "wall_s": round(wall, 3), "agg_e2e_tps": round(tps, 2), "tasks": res}, fh, indent=2)
    sys.exit(0 if passed == 32 else 1)

if __name__ == "__main__":
    main()
