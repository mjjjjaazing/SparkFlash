#!/usr/bin/env python3
"""Compute exact full-129,280-vocab float64 KL(P_ref || P_cand) directly from
ds41-fast 4-rank FP32 logit shards (`<base>_r{0..3}.f32`) with paired sequence bootstrap 95% CI."""
import argparse
import os
import struct


def load_full_logits(base_prefix: str):
    import numpy as np

    shards = []
    meta = None
    for r in range(4):
        path = f"{base_prefix}_r{r}.f32"
        with open(path, "rb") as f:
            hdr = struct.unpack("<4i", f.read(16))
            S, G, T, V_loc = hdr
            if min(S, G, T) <= 0 or V_loc != 129280 // 4:
                raise ValueError(f"invalid shard dimensions on rank {r}")
            if os.fstat(f.fileno()).st_size != 16 + S * G * T * V_loc * 4:
                raise ValueError(f"wrong shard length on rank {r}")
            if meta is None:
                meta = (S, G, T)
            elif meta != (S, G, T):
                raise ValueError(f"metadata mismatch on rank {r}")
            arr = np.fromfile(f, dtype="<f4").reshape(T * S * G, V_loc)
            shards.append(arr)
    full = np.concatenate(shards, axis=1)  # [N, 129280]
    return meta, full


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--ref", required=True, help="Reference lossless shard prefix (without _rN.f32)")
    ap.add_argument("--cand", required=True, help="Candidate turbo shard prefix (without _rN.f32)")
    ap.add_argument("--label", default="ds41-turbo")
    args = ap.parse_args()
    import numpy as np

    (S, G, T), ref = load_full_logits(args.ref)
    (S2, G2, T2), cand = load_full_logits(args.cand)
    if (S, G, T) != (S2, G2, T2) or ref.shape != cand.shape:
        ap.error("shard shape mismatch")
    N, V = ref.shape

    kls = np.empty(N, dtype=np.float64)
    top1_eq = 0
    chunk = 64
    for i in range(0, N, chunk):
        r64 = ref[i:i+chunk].astype(np.float64)
        c64 = cand[i:i+chunk].astype(np.float64)
        if not (np.isfinite(r64).all() and np.isfinite(c64).all()):
            ap.error("non-finite logits")
        r64 -= np.max(r64, axis=1, keepdims=True)
        c64 -= np.max(c64, axis=1, keepdims=True)
        lse_r = np.log(np.sum(np.exp(r64), axis=1, keepdims=True))
        lse_c = np.log(np.sum(np.exp(c64), axis=1, keepdims=True))
        lp_r = r64 - lse_r
        lp_c = c64 - lse_c
        p_r = np.exp(lp_r)
        kl = np.sum(p_r * (lp_r - lp_c), axis=1)
        kls[i:i+chunk] = np.maximum(0.0, kl)
        top1_eq += int(np.sum(np.argmax(r64, axis=1) == np.argmax(c64, axis=1)))

    # Sequence-clustered bootstrap 95% CI
    seq_means = np.zeros(S, dtype=np.float64)
    for st in range(T):
        for s in range(S):
            off = (st * S + s) * G
            seq_means[s] += np.mean(kls[off:off+G])
    seq_means /= float(T)
    rng = np.random.default_rng(0)
    boots = np.mean(seq_means[rng.integers(0, S, size=(4000, S))], axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    mean_kl = float(np.mean(kls))
    med_kl  = float(np.median(kls))
    p95_kl  = float(np.percentile(kls, 95))
    p99_kl  = float(np.percentile(kls, 99))
    max_kl  = float(np.max(kls))
    top1    = 100.0 * top1_eq / N
    verdict = "PASS" if mean_kl <= 0.10 else "FAIL"
    print(
        f"[ds41-kl] {args.label:28s} V={V} rows={N} ({S}x{G}x{T}) "
        f"mean={mean_kl:.6f} med={med_kl:.6f} p95={p95_kl:.6f} p99={p99_kl:.6f} max={max_kl:.6f} "
        f"top1={top1:.3f}% ci95=[{ci_lo:.6f},{ci_hi:.6f}] -> {verdict}"
    )
    return int(mean_kl > 0.10)


if __name__ == "__main__":
    raise SystemExit(main())
