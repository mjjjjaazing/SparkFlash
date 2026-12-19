#!/usr/bin/env python3
"""
calibrate_concave_v7.py - fit DS41_TURBO_CONCAVE from measured step times; derive adaptive-OEA tau lists.

concave   Fit a continuous, concave, piecewise-linear step-cost curve cost(M) to rank-0
          `[ds41_prof] rank=0 DECODE(16st avg, M=.., out=../st) total=..ms | draft=.. ... fwd=..` windows
          (DS41_PROFILE_STEP=1, graphs ON, one bench_steady concurrency per log) and print the engine string.
          It then replays the engine allocator (allocate_concave_dinkelbach mirror + lambda EMA fixed point)
          per concurrency under the old and the new curve, judging both against the fitted curve, and prints
          predicted tok/s. Engine fact used: once lambda_ema > 0.05 the allocator maximises
          E[tokens] - lambda * cost(M), so base_ms cancels; only slopes and knots move the decision.

            calibrate_concave_v7.py concave --log 8:c8.log --log 16:c16.log --log 32:c32.log --log 64:c64.log \
                --old 46,0.90,64,0.28,128,0.28,256

oea-tau   Turn `[ds41_oea_stats]` lines (DS41_OEA_ADAPT_STATS=1 on the static reg_u52 profile, KL harness
          and/or bench_steady) into DS41_OEA_TAU_MASS lists whose mean U_cov matches budget * static cap per
          layer on the logged batch mix.

            calibrate_concave_v7.py oea-tau --stats kl_val32_r0.log --stats kl_cal32_r0.log --budgets 1.00,1.04,1.08

--self-test  synthetic checks of the curve mirror, fit, allocator, acceptance solve and tau interpolation.
"""
import argparse
import itertools
import math
import random
import re
import sys

# ---- engine mirrors (src/ds41_oea_cap.cu, include/ds41_decode_graph.hpp) --------------------------
CANON = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 80, 96,
         112, 128, 144, 160, 176, 192, 224, 256]
MAX_ROWS = 256
DEFAULT_CURVE = (42.0, [(0.42, 64), (0.24, 128), (0.14, 256)])


def parse_curve(s):
    """Mirror of parse_concave_curve(): returns (base_ms, [(slope, knot), ...])."""
    if not s or s in ("1", "on"):
        return DEFAULT_CURVE
    vals = []
    for tok in re.split(r"[,; ]", s.strip()):
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            break
    if len(vals) < 2:
        return DEFAULT_CURVE
    base, segs, i = max(1.0, vals[0]), [], 1
    while i < len(vals) and len(segs) < 7:
        sl = max(0.01, vals[i])
        i += 1
        kn = 256
        if i < len(vals):
            kn = max(1, min(512, int(math.floor(vals[i] + 0.5))))
            i += 1
        segs.append((sl, kn))
    return base, segs


def curve_eval(curve, m):
    """Mirror of ConcaveCurve::eval()."""
    base, segs = curve
    if m <= 0:
        return base
    cost, prev = base, 0
    for sl, kn in segs:
        if m <= prev:
            break
        span = min(m, kn) - prev
        if span > 0:
            cost += sl * span
        prev = kn
    if m > prev and segs:
        cost += segs[-1][0] * (m - prev)
    return cost


def curve_str(curve):
    base, segs = curve
    parts = [f"{base:.2f}"]
    for sl, kn in segs:
        parts += [f"{sl:.4f}", str(kn)]
    return ",".join(parts)


def next_canon(m):
    if m <= 0 or m > CANON[-1]:
        return 0
    return next(b for b in CANON if m <= b)


def turbo_k_cap(b, base_k=5, max_draft_k=5, max_rows=MAX_ROWS):
    """Mirror of max_draft_k_for_slots() for active_slots >= 2."""
    per_slot = max(0, max_rows - b) // b
    return max(0, min(base_k, max_draft_k, max(1, per_slot)))


def allocate(surv, remaining, k_cap, max_rows, lam, curve, snap=True):
    """Mirror of allocate_concave_dinkelbach(): returns (ks, M, E[tokens])."""
    b = len(surv)
    ks = [0] * b
    if b == 0 or k_cap <= 0:
        return ks, b, float(b)
    cap_rows = max(b, min(max_rows, MAX_ROWS))
    cands = []
    for s, sp in enumerate(surv):
        rem = max(0, remaining[s] - 1)
        prev = 1.0
        for j in range(min(len(sp), k_cap, rem)):
            pj = max(0.0, min(prev, sp[j]))
            prev = pj
            cands.append((pj, s, j))
    cands.sort(key=lambda c: (-c[0], c[2], c[1]))
    max_add = min(len(cands), cap_rows - b)
    use_lam = lam > 0.05 and math.isfinite(lam)
    best, best_add, cum = -1e30, 0, float(b)
    for add in range(max_add + 1):
        if add > 0:
            cum += cands[add - 1][0]
        m = b + add
        if snap and 0 < add < max_add and m not in CANON:
            continue
        m_exec = max(m, next_canon(m)) if snap else m
        cost = curve_eval(curve, m_exec if m_exec > 0 else m)
        score = cum - lam * cost if use_lam else cum / max(1.0, cost)
        if score > best:
            best, best_add = score, add
    for i in range(best_add):
        ks[cands[i][1]] += 1
    e = b + sum(c[0] for c in cands[:best_add])
    return ks, b + best_add, e


def steady_state(b, accept, k_cap, curve_used, curve_true, overhead_ms, steps=400):
    """Engine lambda EMA (0.85/0.15) fixed point. Returns (M_exec, E[tok/step], step_ms, tok/s)."""
    surv = [[accept ** (j + 1) for j in range(k_cap)] for _ in range(b)]
    rem = [1 << 20] * b
    lam, hist = 0.0, []
    for _ in range(steps):
        _, m, e = allocate(surv, rem, k_cap, MAX_ROWS, lam, curve_used)
        m_exec = max(m, next_canon(m))
        t = overhead_ms + curve_eval(curve_true, m_exec)
        cur = e / t
        lam = cur if lam <= 0.0 else 0.85 * lam + 0.15 * cur
        hist.append((m_exec, e, t))
    tail = hist[-50:]  # average a possible 2-cycle
    m_avg = sum(h[0] for h in tail) / len(tail)
    e_avg = sum(h[1] for h in tail) / len(tail)
    t_avg = sum(h[2] for h in tail) / len(tail)
    return m_avg, e_avg, t_avg, 1000.0 * e_avg / t_avg


def solve_accept(tokens_per_slot, drafts_per_slot):
    """Geometric per-depth acceptance a with 1 + sum_{j=1..d} a^j == tokens_per_slot (fractional d)."""
    d = max(0.0, drafts_per_slot)
    n = int(d)

    def emitted(a):
        return 1.0 + sum(a ** j for j in range(1, n + 1)) + (d - n) * a ** (n + 1)

    if tokens_per_slot <= 1.0:
        return 0.0
    lo, hi = 0.0, 0.999
    if emitted(hi) <= tokens_per_slot:
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if emitted(mid) < tokens_per_slot else (lo, mid)
    return 0.5 * (lo + hi)


# ---- profile log parsing --------------------------------------------------------------------------
PROF_RE = re.compile(
    r"rank=0 DECODE\((\d+)st avg, M=([\d.]+), out=([\d.]+)/st\) total=([\d.]+)ms \| "
    r"draft=([\d.]+) snap=([\d.]+) fwd=([\d.]+) trunc=([\d.]+) ctrl=([\d.]+) fin=([\d.]+)")


GRAPH_RE = re.compile(r"gcap=(\d+)\s+geager=(\d+)")


def read_prof(path, metric, min_m, keep_capture=False):
    rows = []
    dropped_cap = 0
    with open(path, errors="replace") as f:
        for line in f:
            mt = PROF_RE.search(line)
            if not mt:
                continue
            st, m, out, total, draft, snap, fwd, trunc, ctrl, fin = map(float, mt.groups())
            if out <= 0.0 or m < min_m:
                continue
            if not keep_capture:
                gm = GRAPH_RE.search(line)
                if gm and (int(gm.group(1)) + int(gm.group(2)) > 0):
                    dropped_cap += 1
                    continue
            y = {"total": total, "nodraft": total - draft, "fwd": fwd}[metric]
            rows.append({"w": st, "M": m, "out": out, "total": total, "y": y})
    if dropped_cap:
        print(f"# {path}: dropped {dropped_cap} capture/eager windows (gcap+geager > 0); kept {len(rows)}",
              file=sys.stderr)
    return rows


# ---- concave piecewise-linear fit (pure Python weighted least squares) ---------------------------
def solve_linear(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_hinge(pts, knots):
    """y = b + s0*M + sum_k d_k*max(0, M-k). Returns (coef, weighted SSE) or None."""
    feats = [[1.0, p["M"]] + [max(0.0, p["M"] - k) for k in knots] for p in pts]
    q = len(feats[0])
    ata = [[sum(p["w"] * f[i] * f[j] for p, f in zip(pts, feats)) for j in range(q)] for i in range(q)]
    aty = [sum(p["w"] * f[i] * p["y"] for p, f in zip(pts, feats)) for i in range(q)]
    coef = solve_linear(ata, aty)
    if coef is None:
        return None
    sse = sum(p["w"] * (p["y"] - sum(c * x for c, x in zip(coef, f))) ** 2 for p, f in zip(pts, feats))
    return coef, sse


def fit_curve(pts, cand_knots, max_knots=3):
    """Best-BIC concave fit; returns (curve, rmse_ms, knots)."""
    n = len(pts)
    wsum = sum(p["w"] for p in pts)
    best = None
    for nk in range(0, max_knots + 1):
        for knots in itertools.combinations(sorted(cand_knots), nk):
            if any(sum(p["M"] < k for p in pts) < 2 or sum(p["M"] > k for p in pts) < 2 for k in knots):
                continue
            if n <= nk + 2:
                continue
            r = fit_hinge(pts, knots)
            if r is None:
                continue
            coef, sse = r
            slopes = [coef[1]]
            for d in coef[2:]:
                slopes.append(slopes[-1] + d)
            if min(slopes) < 0.01 or any(d > 1e-9 for d in coef[2:]) or coef[0] < 1.0:
                continue  # engine needs base >= 1, slope >= 0.01; concave = non-increasing slopes
            bic = n * math.log(max(sse / wsum, 1e-12)) + (nk + 2) * math.log(n)
            if best is None or bic < best[0]:
                segs = [(s, k) for s, k in zip(slopes, list(knots) + [256])]
                best = (bic, (coef[0], segs), math.sqrt(sse / wsum), knots)
    if best is None:
        raise SystemExit("FAIL no concave fit with base >= 1 and slopes >= 0.01; check the data")
    return best[1], best[2], best[3]


# ---- subcommands ----------------------------------------------------------------------------------
def cmd_concave(a):
    old = parse_curve(a.old)
    per_b, pts = {}, []
    for spec in a.log:
        b_str, path = spec.split(":", 1)
        rows = read_prof(path, a.metric, a.min_m, keep_capture=a.keep_capture)
        if not rows:
            print(f"WARNING {path}: no usable [ds41_prof] DECODE windows", file=sys.stderr)
            continue
        per_b[int(b_str)] = rows
        pts += rows
    for spec in a.points or []:
        with open(spec) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    v = [float(x) for x in line.replace(",", " ").split()]
                    pts.append({"w": v[2] if len(v) > 2 else 1.0, "M": v[0], "y": v[1], "out": 0.0, "total": v[1]})
    if len(pts) < 4:
        raise SystemExit("FAIL need >= 4 (M, ms) windows; run bench_steady C8..C64 with DS41_PROFILE_STEP=1")
    m_lo, m_hi = min(p["M"] for p in pts), max(p["M"] for p in pts)
    cands = [int(k) for k in a.knots.split(",")] if a.knots != "auto" else [k for k in CANON if m_lo < k < m_hi]
    new, rmse, knots = fit_curve(pts, cands, a.max_knots)
    print(f"# windows={len(pts)} M=[{m_lo:.1f}..{m_hi:.1f}] metric={a.metric} knots={list(knots)} rmse={rmse:.3f} ms")
    if m_hi < 192:
        print(f"# WARNING: no data above M={m_hi:.0f}; C32 runs up to M=192 and C64 up to 256 (extrapolated)")
    print(f"# old: {curve_str(old)}  cost(64/128/192/256) = "
          + "/".join(f"{curve_eval(old, m):.1f}" for m in (64, 128, 192, 256)))
    print(f"# new: {curve_str(new)}  cost(64/128/192/256) = "
          + "/".join(f"{curve_eval(new, m):.1f}" for m in (64, 128, 192, 256)))
    print(f"DS41_TURBO_CONCAVE={curve_str(new)}")

    print("\n#  B  Kcap  accept  ovh_ms | old: M     tok/s | new: M     tok/s |  gain  | measured tok/s")
    for b in sorted(per_b):
        rows = per_b[b]
        w = sum(r["w"] for r in rows)
        m_avg = sum(r["w"] * r["M"] for r in rows) / w
        out_avg = sum(r["w"] * r["out"] for r in rows) / w
        tot_avg = sum(r["w"] * r["total"] for r in rows) / w
        ovh = tot_avg - sum(r["w"] * r["y"] for r in rows) / w
        acc = a.accept if a.accept is not None else solve_accept(out_avg / b, m_avg / b - 1.0)
        k = turbo_k_cap(b, a.base_k, a.max_draft_k)
        mo, _, _, to = steady_state(b, acc, k, old, new, ovh)
        mn, _, _, tn = steady_state(b, acc, k, new, new, ovh)
        print(f"{b:4d} {k:4d}  {acc:6.3f} {ovh:7.2f} | {mo:6.1f} {to:8.1f} | {mn:6.1f} {tn:8.1f} | "
              f"{100.0 * (tn / to - 1.0):+5.2f}% | {1000.0 * out_avg / tot_avg:8.1f}")
    print("# accept = geometric per-depth acceptance solved from the log's out/st and M/B (identical slots);"
          " gain = re-fit only, judged against the new curve.")


STATS_RE = re.compile(
    r"\[ds41_oea_stats\] call=(\d+) L=(\d+) steps=(\d+) ref=(\d+) umin=(\d+) umax=(\d+) tau=([\d.]+) "
    r"ueff=([\d.]+) cov=([\d.]+) ucov@0\.30:0\.05:0\.95=([\d.,]+)")
TAU_GRID = [0.30 + 0.05 * g for g in range(14)]


def read_stats(paths):
    """Last (cumulative) line per layer per file, combined across files weighted by steps."""
    agg = {}
    for path in paths:
        last = {}
        with open(path, errors="replace") as f:
            for line in f:
                mt = STATS_RE.search(line)
                if mt:
                    g = mt.groups()
                    last[int(g[1])] = (int(g[2]), int(g[3]), float(g[8]), [float(x) for x in g[9].split(",")])
        for lid, (steps, ref, cov, grid) in last.items():
            if lid not in agg:
                agg[lid] = [0, ref, 0.0, [0.0] * len(grid)]
            s = agg[lid]
            s[0] += steps
            s[2] += steps * cov
            s[3] = [x + steps * y for x, y in zip(s[3], grid)]
    return {lid: (s[0], s[1], s[2] / s[0], [x / s[0] for x in s[3]]) for lid, s in agg.items() if s[0] > 0}


def tau_for_target(grid_u, target):
    """Interpolate tau with mean U_cov(tau) == target on (0,0) + 0.30..0.95 grid. Returns (tau, flag)."""
    xs = [0.0] + TAU_GRID
    ys = [0.0] + grid_u
    if target >= ys[-1]:
        return xs[-1], "U_cov(0.95) below target: U_max/U_min clamps decide"
    for i in range(1, len(xs)):
        if target <= ys[i]:
            y0, y1 = ys[i - 1], ys[i]
            t = 0.0 if y1 <= y0 else (target - y0) / (y1 - y0)
            return xs[i - 1] + t * (xs[i] - xs[i - 1]), ""
    return xs[-1], ""


def cmd_oea_tau(a):
    st = read_stats(a.stats)
    if not st:
        raise SystemExit("FAIL no [ds41_oea_stats] lines (run with DS41_OEA_ADAPT_STATS=1 on the static profile)")
    if any(abs(TAU_GRID[i] - x) > 1e-9 for i, x in enumerate([0.30 + 0.05 * g for g in range(14)])):
        raise SystemExit("FAIL tau grid mismatch")
    print("#  L  ref  steps   cov@ref  U_cov(0.30 .. 0.95)")
    for lid in sorted(st):
        steps, ref, cov, grid = st[lid]
        print(f"# {lid:2d} {ref:4d} {steps:6d}  {cov:7.4f}  " + " ".join(f"{u:5.1f}" for u in grid))
    for f in [float(x) for x in a.budgets.split(",")]:
        taus, flags = [], 0
        for lid in range(40):
            if lid not in st or st[lid][1] <= 0:
                taus.append(1.0)  # uncapped or unseen layer: ignored by the engine parser (ref_cap 0)
                continue
            t, flag = tau_for_target(st[lid][3], f * st[lid][1])
            flags += bool(flag)
            taus.append(t)
        name = f"adapt_m{int(round(f * 100))}"
        print(f"\n# {name}: mean U_cov == {f:.2f} x static cap per layer on this batch mix"
              f"{f' ({flags} layers clamp-bound)' if flags else ''}")
        print(f"-e DS41_OEA_TAU_MASS={','.join(f'{t:.4f}' for t in taus)} "
              f"-e DS41_OEA_U_MIN={a.u_min} -e DS41_OEA_U_MAX={a.u_max}")


# ---- self-test ------------------------------------------------------------------------------------
def self_test():
    v6 = parse_curve("46,0.90,64,0.28,128,0.28,256")
    assert v6 == (46.0, [(0.90, 64), (0.28, 128), (0.28, 256)])
    assert abs(curve_eval(v6, 256) - (46 + 57.6 + 17.92 + 35.84)) < 1e-9
    assert curve_eval(v6, 0) == 46.0 and abs(curve_eval(v6, 300) - curve_eval(v6, 256) - 0.28 * 44) < 1e-9
    assert parse_curve("on") == DEFAULT_CURVE and parse_curve("50,0.3") == (50.0, [(0.3, 256)])
    assert curve_str(v6) == "46.00,0.9000,64,0.2800,128,0.2800,256"

    # fit recovers a known two-segment curve from noisy 16-step windows
    truth = (40.0, [(0.80, 64), (0.25, 256)])
    rng = random.Random(0)
    pts = [{"w": 16, "M": float(m), "y": curve_eval(truth, m) * (1 + rng.uniform(-0.005, 0.005))}
           for m in (16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256) for _ in range(3)]
    fit, rmse, knots = fit_curve(pts, [k for k in CANON if 16 < k < 256])
    assert knots == (64,), knots
    assert abs(fit[1][0][0] - 0.80) < 0.03 and abs(fit[1][1][0] - 0.25) < 0.02 and abs(fit[0] - 40.0) < 1.5, fit
    assert rmse < 1.0

    # allocator: per-slot prefixes, row budget, canonical snapping, lambda vs ratio mode
    surv = [[0.82, 0.68, 0.55, 0.43, 0.32]] * 32
    ks, m, e = allocate(surv, [512] * 32, 5, 256, 0.70, DEFAULT_CURVE)
    assert 96 <= m <= 256 and m in CANON and sum(ks) == m - 32 and max(ks) <= 5, (m, ks)
    ks0, m0, _ = allocate(surv, [512] * 32, 5, 256, 0.0, DEFAULT_CURVE)
    assert m0 in CANON and sum(ks0) == m0 - 32
    # base_ms cancels in lambda mode: shifting base never changes the allocation
    shifted = (DEFAULT_CURVE[0] + 30.0, DEFAULT_CURVE[1])
    assert allocate(surv, [512] * 32, 5, 256, 0.70, shifted)[0] == ks
    # uniform cost scaling with lambda scaled inversely leaves the allocation unchanged
    scaled = (DEFAULT_CURVE[0] * 0.9, [(s * 0.9, k) for s, k in DEFAULT_CURVE[1]])
    assert allocate(surv, [512] * 32, 5, 256, 0.70 / 0.9, scaled)[0] == ks
    assert turbo_k_cap(8) == 5 and turbo_k_cap(32) == 5 and turbo_k_cap(64) == 3

    # acceptance solve round trip
    for acc, d in ((0.7, 5.0), (0.5, 3.0), (0.85, 2.5)):
        n = int(d)
        tok = 1 + sum(acc ** j for j in range(1, n + 1)) + (d - n) * acc ** (n + 1)
        assert abs(solve_accept(tok, d) - acc) < 1e-6
    assert solve_accept(1.0, 5.0) == 0.0

    # steady state: a curve with steeper slopes admits fewer rows
    m_flat = steady_state(32, 0.7, 5, truth, truth, 5.0)[0]
    m_steep = steady_state(32, 0.7, 5, (40.0, [(1.6, 64), (0.5, 256)]), truth, 5.0)[0]
    assert m_steep <= m_flat, (m_steep, m_flat)

    # tau interpolation
    grid = [10 + 4 * g for g in range(14)]  # U_cov(0.30) = 10 ... U_cov(0.95) = 62
    t, flag = tau_for_target(grid, 30.0)
    assert abs(t - 0.55) < 1e-9 and not flag
    assert tau_for_target(grid, 5.0)[0] == 0.15
    assert tau_for_target(grid, 70.0)[1]
    line = ("[ds41_oea_stats] call=1 L=07 steps=4 ref=42 umin=42 umax=42 tau=0.0000 ueff=42.000 cov=0.61000 "
            "ucov@0.30:0.05:0.95=" + ",".join(f"{u:.2f}" for u in grid))
    assert STATS_RE.search(line)
    prof = ("[ds41_prof] rank=0 DECODE(16st avg, M=150.5, out=60.25/st) total=140.00ms | draft=6.00 snap=0.10 "
            "fwd=120.00 trunc=0.50 ctrl=0.20 fin=0.30(n=3) | ar(n=1.0)")
    g = PROF_RE.search(prof).groups()
    assert float(g[1]) == 150.5 and float(g[6]) == 120.0
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("concave", help="fit DS41_TURBO_CONCAVE from [ds41_prof] DECODE windows")
    c.add_argument("--log", action="append", default=[], metavar="B:PATH",
                   help="rank-0 log of a graphed turbo run at concurrency B (DS41_PROFILE_STEP=1)")
    c.add_argument("--points", action="append", metavar="FILE", help="extra 'M ms [weight]' lines")
    c.add_argument("--metric", choices=("nodraft", "fwd", "total"), default="nodraft",
                   help="cost the allocator can change (default total-draft: drafts are paid before allocation)")
    c.add_argument("--min-m", type=float, default=9.0, help="drop windows below the OEA min_m")
    c.add_argument("--knots", default="auto", help="'auto' (canonical buckets inside the data) or e.g. 64,128")
    c.add_argument("--max-knots", type=int, default=3)
    c.add_argument("--old", default="46,0.90,64,0.28,128,0.28,256", help="current DS41_TURBO_CONCAVE")
    c.add_argument("--accept", type=float, help="override the per-depth acceptance solved from each log")
    c.add_argument("--base-k", type=int, default=5, help="DS41_SPEC_K")
    c.add_argument("--max-draft-k", type=int, default=5, help="DS41_TURBO_MAX_DRAFT_K")
    c.add_argument("--keep-capture", action="store_true", help="keep windows with gcap+geager > 0 (default: drop)")
    t = sub.add_parser("oea-tau", help="DS41_OEA_TAU_MASS lists from [ds41_oea_stats] lines")
    t.add_argument("--stats", action="append", required=True, metavar="PATH")
    t.add_argument("--budgets", default="1.00,1.04,1.08", help="mean U_cov / static cap, per layer")
    t.add_argument("--u-min", default="x0.35")
    t.add_argument("--u-max", default="x1.35")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.cmd == "concave":
        cmd_concave(a)
    elif a.cmd == "oea-tau":
        cmd_oea_tau(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
