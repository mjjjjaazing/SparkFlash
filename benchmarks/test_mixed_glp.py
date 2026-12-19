"""Opt-in live test for a disposable four-rank server. Old builds can fault."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import threading
import time
import urllib.request

MODELS = ("deepseek-v4.1-flash", "DeepSeek-V4.1-Flash-1214")
PROMPT = "Explain a race condition with two robots and one pizza. No intro. At most 35 words."


def batch(key, ids, prompt, exact=False):
    gate = threading.Barrier(len(ids))

    def request(model):
        body = dict(model=model, messages=[dict(role="user", content=prompt)],
                    stream=True, stream_options={"include_usage": True},
                    max_tokens=120, temperature=0, thinking={"type": "disabled"},
                    chat_template_kwargs={"enable_thinking": False})
        if exact:
            body.update(logprobs=True, top_logprobs=2)
        req = urllib.request.Request("http://127.0.0.1:18888/v1/chat/completions",
                                     json.dumps(body).encode(),
                                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        gate.wait(timeout=5)
        times, parts = [], []
        finish = usage = done = False
        with urllib.request.urlopen(req, timeout=20) as res:
            for line in res:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    done = True
                    break
                msg = json.loads(line[5:])
                if msg.get("usage"):
                    usage = msg["usage"]["completion_tokens"] > 0
                for c in msg.get("choices", []):
                    if c.get("finish_reason"):
                        finish = c["finish_reason"] in ("stop", "length")
                    content = c.get("delta", {}).get("content")
                    if content:
                        times.append(time.monotonic())
                        parts.append(content)
        if not (finish and done and usage and times):
            raise RuntimeError(f"incomplete stream: chunks={len(times)} finish={finish} usage={usage} done={done}")
        return times[0], times[-1], "".join(parts)

    with concurrent.futures.ThreadPoolExecutor(len(ids)) as pool:
        results = list(pool.map(request, ids))
    overlap = min(r[1] for r in results) - max(r[0] for r in results)
    if overlap <= 0:
        raise RuntimeError("no concurrent output")
    with urllib.request.urlopen("http://127.0.0.1:18888/health", timeout=3) as response:
        if json.load(response)["status"] != "ok":
            raise RuntimeError("engine fault")
    print(f"PASS streams={len(ids)} overlap={overlap:.3f}s exact={exact}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--rounds", default=8, type=int, choices=range(1, 21))
    args = parser.parse_args()
    key = args.key_file.read_text().strip()
    for i in range(args.rounds):
        prompt = PROMPT if i < 2 else PROMPT + f" Use robot names A{i} and B{i}."
        batch(key, MODELS[::(-1 if i % 2 else 1)], prompt)
    for model in MODELS:
        batch(key, (model, model), PROMPT)
    batch(key, MODELS * 4, PROMPT)
    batch(key, MODELS, PROMPT, exact=True)
