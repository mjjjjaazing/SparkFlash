#!/usr/bin/env python3
"""Check published SparkFlash aggregates from sanitized trial data. No network."""
import hashlib
import json
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / name).read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    matched = read("matched.json")
    quality = read("quality.json")
    ref = quality["arms"]["newlossless"]
    for arm in ("oldlossless", "newlossless", "oldturbo", "newturbo"):
        published = matched["trial_medians"][arm]
        obs = [r for r in matched["observations"] if r["arm"] == arm]
        scores = quality["arms"][arm]

        def pick(kind, **filters):
            return [r for r in obs if r["kind"] == kind and
                    all(r[k] == v for k, v in filters.items())]

        def check(metric, values):
            require(len(values) == 3 and round(median(values), 4) == published[metric],
                    f"{arm} {metric} median")

        decode = pick("decode")
        require(len(decode) == 9 and all(r["completion_tokens"] == 256 and
                r["cached_tokens"] == 0 for r in decode), arm + " solo")
        check("c1", [mean(r["decode_tps"] for r in pick("decode", rep=i)) for i in range(3)])
        for cat in ("code", "prose", "structured"):
            check(cat, [r["decode_tps"] for r in pick("decode", cat=cat)])
        for n in (8192, 32768, 65536):
            rows = pick("prefill", n=n)
            for r in rows:
                require(r["hit"] == r["tokens"] and r["cached"] == 0 and r["same"],
                        arm + " cache flags")
                require(abs(r["tokens"] * 1000 / r["ttft"] - r["tps"]) < 0.01,
                        arm + " prefill rate")
            for key in ("ttft", "warm", "tps", "tokens"):
                check(f"p{n}_{key}", [r[key] for r in rows])
        for r in pick("batch"):
            require(r["tokens"] == r["c"] * 256 and r["window"] > .5 and
                    abs(r["tokens"] / r["wall"] - r["e2e"]) < .01, arm + " throughput")
        for count in ((16, 32, 64) if arm.endswith("turbo") else (16, 32)):
            rows = pick("batch", c=count, mixed=False)
            for key in ("steady", "e2e", "median"):
                check(f"c{count}_{key}", [r[key] for r in rows])
        require(len(scores["task_results"]) == scores["tasks"] == 32 and
                sum(scores["task_results"].values()) == scores["passed_tasks"] == 32,
                arm + " numeric task results")
        require(scores["solo"] == ref["solo"] and len(scores["solo"]) == 6 and
                scores["decode"] == ref["decode"] and len(scores["decode"]) == 9,
                arm + " solo fingerprints")
        groups = {}
        for pair in scores["pairs"]:
            require(pair["overlap_s"] > 0 and len(pair["modes"]) == len(pair["output_hashes"]) == 2,
                    arm + " expected overlapping pair")
            group = "mixed" if len(set(pair["modes"])) == 2 else "same"
            if pair["logprobs"]:
                group += "_logprobs"
            counts = groups.setdefault(group, [0, 0])
            for mode, value in zip(pair["modes"], pair["output_hashes"]):
                counts[0] += int(value == scores["solo"][pair["task"] + "_" + mode])
                counts[1] += 1
        require(groups == scores["match_counts"], arm + " parity counts")
        if arm.startswith("new"):
            for budget in (32, 512):
                rows = [r for r in scores["retrieval"] if r["cap"] == budget]
                require(len(rows) == 9 and sum(r["exact"] for r in rows) ==
                        (0 if budget == 32 else 9), arm + " visible retrieval")
        print(arm, "C1", published["c1"], "C32 steady", published["c32_steady"],
              "C32 end-to-end", published["c32_e2e"], "hash matches", groups)

    for split in ("val32", "cal32"):
        q = quality["stock_kl"][split]
        require(q["ci95"][0] <= q["mean"] <= q["ci95"][1] and 0 <= q["mean"] <= .10,
                split + " reported mean KL or interval")
    comparison = read("comparison.json")
    require(len(comparison["recipes"]) == 6, "five recipes plus Lossless control")
    for r in comparison["recipes"]:
        require(r["total_completion_tokens"] == 12288 and
                abs(12288 / r["wall_s"] - r["agg_e2e_tps"]) < .04, r["recipe"])
    manifest = read("build.json")
    for file, digest in manifest["source_sha256"].items():
        require(hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == digest, file)
    print("PASS: arithmetic, output fingerprints and source hashes. No GPU or logits replay.")


if __name__ == "__main__":
    verify()
