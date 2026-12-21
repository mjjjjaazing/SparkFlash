#!/usr/bin/env python3
"""Check published SparkFlash aggregates from sanitized trial data. No network."""
import hashlib
import json
import math
import re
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
    verify_v8(read("v8_benchmarks_summary.json"))
    verify_v9(read("v9_benchmarks_summary.json"), read("v8_benchmarks_summary.json"))
    manifest = read("build.json")
    for file, digest in manifest["source_sha256"].items():
        require(hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == digest, file)
    print("PASS: arithmetic, output fingerprints and source hashes. No GPU or logits replay.")


def numeric(data):
    if isinstance(data, dict) and data:
        return all(re.fullmatch(r"[a-z0-9_]+", k) and numeric(v) for k, v in data.items())
    return type(data) is int or (type(data) is float and math.isfinite(data))


def pct(new, old):
    return round(100 * (new / old - 1), 2)


def verify_v8(v8):
    require(numeric(v8), "v8 summary must hold only finite numbers")
    tokens = v8["workload"]["max_tokens_steady"]
    runs = {k: v8[k]["steady_1024"] for k in
            ("v71_turbo_anchor", "v8_turbo_rep1", "v8_turbo_rep2", "v8_lossless")}
    for name, rows in runs.items():
        require(sorted(rows) == ["c16", "c32", "c64", "c8"], name + " concurrencies")
        for c, r in rows.items():
            n = int(c[1:])
            require(r["ok"] == n and r["max_tokens"] == tokens and
                    r["total_completion_tokens"] == n * tokens, f"{name} {c} token count")
            require(abs(r["total_completion_tokens"] / r["wall_s"] - r["agg_e2e_tps"]) < .05,
                    f"{name} {c} end-to-end rate")
            require(0 < r["steady_window_s"] < r["wall_s"] and r["ttft_p50_ms"] <= r["ttft_p95_ms"],
                    f"{name} {c} window and TTFT order")
    mean = v8["v8_turbo_mean"]["steady_1024"]
    for c, row in mean.items():
        for key, value in row.items():
            pair = (runs["v8_turbo_rep1"][c][key], runs["v8_turbo_rep2"][c][key])
            require(round(sum(pair) / 2, 3) == value, f"v8 Turbo mean {c} {key}")
    anchor = v8["v71_turbo_anchor"]
    deltas = v8["v8_vs_v71_pct"]
    for c, row in deltas["turbo_mean_steady_1024"].items():
        for key, value in row.items():
            require(pct(mean[c][key], anchor["steady_1024"][c][key]) == value, f"delta {c} {key}")
    for arm, label in (("v8_turbo_ab", "turbo_cold_prefill"), ("v8_lossless", "lossless_cold_prefill")):
        for n, value in deltas[label].items():
            require(pct(v8[arm]["cold_prefill"][n]["prefill_tps"],
                        anchor["cold_prefill"][n]["prefill_tps"]) == value, f"{label} {n}")
    for arm in ("v71_turbo_anchor", "v8_turbo_ab", "v8_lossless"):
        require(sorted(v8[arm]["cold_prefill"]) == sorted(anchor["cold_prefill"]), arm + " prompt sizes")
        for n, r in v8[arm]["cold_prefill"].items():
            require(abs(int(n) * 1000 / r["ttft_ms"] - r["prefill_tps"]) < .1, f"{arm} {n} prefill rate")
        cached = v8[arm]["cached_prefix"]
        require(abs(cached["cold_ttft_ms"] / cached["warm_ttft_ms"] - cached["speedup"]) < .01,
                arm + " cached speedup")
        require(v8[arm]["packet_seq_err_delta"] == 0, arm + " packet sequence errors")
    require(pct(v8["v8_turbo_ab"]["cached_prefix"]["warm_ttft_ms"],
                anchor["cached_prefix"]["warm_ttft_ms"]) == deltas["turbo_cached_warm_ttft"],
            "cached warm TTFT delta")
    for k, value in deltas["turbo_c1_warm_decode"].items():
        require(pct(v8["v8_turbo_ab"]["c1_warm_decode_tps"][k],
                    anchor["c1_warm_decode_tps"][k]) == value, "C1 delta " + k)
    shoot = v8["v8_shootout"]
    require(shoot["packet_seq_err_delta"] == 0, "shootout packet sequence errors")
    for n, r in shoot["second_cold_prefill"].items():
        require(r["cached_tokens"] == 0 and abs(int(n) * 1000 / r["ttft_ms"] - r["prefill_tps"]) < .1,
                "second cold prefill " + n)
    for c, r in shoot["batches_384"].items():
        require(r["ok"] == int(c[1:]) and r["total_completion_tokens"] == 384 * r["ok"] and
                abs(r["total_completion_tokens"] / r["wall_s"] - r["agg_e2e_tps"]) < .05, "shootout " + c)
    pred = v8["v8_prediction"]
    require(pred["greedy_edit_hash_match"] == 1 and pred["bad_prediction_http_status"] == 400,
            "prediction parity and validation")
    sampled = pred["sampled_t1_seed42"]
    require(sampled["hash_match"] == 1 and sampled["with_prediction"]["completion_tokens"] ==
            sampled["without_prediction"]["completion_tokens"], "sampled edit parity")
    for row in list(pred["greedy_edit"].values()) + [sampled["with_prediction"], sampled["without_prediction"]]:
        require(abs(row["completion_tokens"] / row["steps"] - row["tok_per_step"]) < .01, "tokens per step")
    kl = v8["v8_kl"]
    for name, q in kl.items():
        require(q["vocab"] == v8["workload"]["kl_vocab"] and
                q["median"] <= q["p95"] <= q["p99"] <= q["max"], name + " KL order")
    for name in ("lossless_vs_reference_val32_m256", "lossless_vs_reference_val32_m64",
                 "turbo_vs_tbase_val32_m256", "turbo_vs_tbase_cal32_m256"):
        q = kl[name]
        require(q["mean"] == q["max"] == q["max_logit_diff"] == 0.0 and q["top1_pct"] == 100.0 and
                q["rows"] == 1024 and q["pass"] == 1, name + " exact")
    for name in ("turbo_vs_lossless_val32_m256", "turbo_vs_lossless_cal32_m256", "turbo_vs_lossless_val32_m64",
                 "turbo_flags_off_vs_lossless_val32_m64"):
        require(0 < kl[name]["mean"] <= .10 and kl[name]["rows"] == 1024 and kl[name]["pass"] == 1,
                name + " decode KL gate")
    for name in ("tp1_prefill_2x14208_matched", "tp1m_prefill_4x4096"):
        require(0 < kl[name]["mean"] <= .02 and kl[name]["pass"] == 1, name + " prefill KL gate")
    require(kl["tp1_prefill_2x14208_mismatched_layout"]["pass"] == 0, "rejected layout stays published")
    gates = v8["v8_quality_gates"]
    for name in ("verifiable_gate_32", "needle_98k", "vision"):
        require(gates[name]["passed"] == gates[name]["total"], name)
    require(gates["anthropic"]["turbo_passed"] == gates["anthropic"]["lossless_passed"] ==
            gates["anthropic"]["total_per_arm"], "Anthropic messages")
    compat = gates["compat_suite"]
    require(compat["turbo_passed"] <= compat["total_per_arm"] and
            compat["lossless_passed"] <= compat["total_per_arm"], "compat counts")
    for arm, row in gates["mixed_glp"].items():
        require(row["batches_passed"] == row["batches"], "mixed GLP " + arm)
    require(gates["cross_arm_c1_sha"]["matched"] == gates["cross_arm_c1_sha"]["total"] ==
            len(anchor["c1_warm_decode_tps"]), "cross-arm C1 hashes")
    c64 = mean["c64"]
    print("v8 Turbo C64 steady", c64["steady_window_tps"], "end-to-end", c64["agg_e2e_tps"],
          "vs v7.1", deltas["turbo_mean_steady_1024"]["c64"], "Lossless KL",
          kl["lossless_vs_reference_val32_m256"]["mean"], "compat", compat)


def verify_v9(v9, v8):
    require(numeric(v9), "v9 summary must hold only finite numbers")
    tokens = v9["workload"]["max_tokens_steady"]
    for arm in ("v9_lossless", "v9_turbo"):
        rows = v9[arm]["steady_1024"]
        require(sorted(rows) == ["c16", "c32", "c64", "c8"], arm + " concurrencies")
        for c, r in rows.items():
            n = int(c[1:])
            require(r["ok"] == n and r["max_tokens"] == tokens and
                    r["total_completion_tokens"] == n * tokens, f"{arm} {c} token count")
            require(abs(r["total_completion_tokens"] / r["wall_s"] - r["agg_e2e_tps"]) < .05,
                    f"{arm} {c} end-to-end rate")
            require(0 < r["steady_window_s"] < r["wall_s"] and r["ttft_p50_ms"] <= r["ttft_p95_ms"],
                    f"{arm} {c} window and TTFT order")
        for n, r in v9[arm]["cold_prefill"].items():
            require(abs(int(n) * 1000 / r["ttft_ms"] - r["prefill_tps"]) < .1, f"{arm} {n} prefill rate")
        cached = v9[arm]["cached_prefix"]
        require(abs(cached["cold_ttft_ms"] / cached["warm_ttft_ms"] - cached["speedup"]) < .02 and
                cached["parity"] == 1, arm + " cached prefix")
        require(v9[arm]["packet_seq_err_delta"] == 0 and v9[arm]["roce_ports_verified"] == 16,
                arm + " RoCE telemetry")
    for c in ("c8", "c16", "c32", "c64"):
        for key in ("steady_window_tps", "agg_e2e_tps"):
            require(pct(v9["v9_lossless"]["steady_1024"][c][key],
                        v8["v8_lossless"]["steady_1024"][c][key]) ==
                    v9["v9_vs_v8_pct"]["lossless_steady_1024"][c][key], f"v9 lossless delta {c} {key}")
            require(pct(v9["v9_turbo"]["steady_1024"][c][key],
                        v8["v8_turbo_mean"]["steady_1024"][c][key]) ==
                    v9["v9_vs_v8_pct"]["turbo_vs_v8_mean_steady_1024"][c][key], f"v9 turbo delta {c} {key}")
    sonar = v9["sonar_110_fixed_256"]
    require(sonar["packet_seq_err_delta"] == 0 and sonar["roce_ports_verified"] == 16 and
            sonar["total_failed"] == 0, "v9 sonar telemetry")
    total_reqs = 0
    for case, row in sonar["v9_lossless"].items():
        total_reqs += row["reqs"]
        require(row["failed"] == 0 and row["numerical_faults"] == 0, "sonar " + case)
        require(pct(row["output_tps"], sonar["v8_lossless_ref"][case]) ==
                v9["v9_vs_v8_pct"]["sonar_lossless_vs_v8"][case], "sonar delta " + case)
    require(total_reqs == sonar["total_reqs"], "sonar request sum")
    kl = v9["v9_kl"]
    total_exact_logits = 0
    for name, q in kl.items():
        require(q["vocab"] == v9["workload"]["kl_vocab"] and
                q["median"] <= q["p95"] <= q["p99"] <= q["max"], name + " KL order")
        if name.startswith("lossless_vs_stock_v090_"):
            require(q["mean"] == q["max"] == q["max_logit_diff"] == 0.0 and
                    q["top1_pct"] == 100.0 and q["bit_diffs"] == 0 and
                    q["total_logits"] == q["rows"] * q["vocab"] and q["pass"] == 1,
                    name + " exact 0-ULP")
            total_exact_logits += q["total_logits"]
    require(total_exact_logits == 266833920, "v9 total 0-ULP logit count")
    require(0 < kl["turbo_vs_stock_v090_m256"]["mean"] <= .061 and
            kl["turbo_vs_stock_v090_m256"]["pass"] == 1, "v9 turbo M256 KL gate")
    require(0 < kl["turbo_prefill_tp1_2x14k"]["mean"] <= .02 and
            kl["turbo_prefill_tp1_2x14k"]["pass"] == 1, "v9 turbo prefill KL gate")
    gates = v9["v9_quality_gates"]
    for name in ("lossless_verifiable_gate_32", "turbo_verifiable_gate_32", "lossless_mixed_glp_12",
                 "lossless_vision", "lossless_gate2", "prod_dual_port_checks"):
        require(gates[name]["passed"] == gates[name]["total"], "v9 gate " + name)
    for name in ("stock_v090_c1_sha256_parity", "cross_arm_c1_sha256_parity"):
        require(gates[name]["matched"] == gates[name]["total"], "v9 parity " + name)
    print("v9 Lossless Sonar C1", sonar["v9_lossless"]["c1"]["output_tps"],
          "S1", sonar["v9_lossless"]["sampled1"]["output_tps"],
          "C32 steady", v9["v9_lossless"]["steady_1024"]["c32"]["steady_window_tps"],
          "v9 Turbo C64 steady", v9["v9_turbo"]["steady_1024"]["c64"]["steady_window_tps"],
          "0-ULP logits", total_exact_logits)


if __name__ == "__main__":
    verify()
