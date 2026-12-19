#!/usr/bin/env python3
"""
Exact discrete convex water-filling optimizer for 40-layer OEA_CAP profiles.

Input JSON format:
{
  "base_u": 64,
  "base_kl": 0.085,
  "layers": [
    {"layer": 0, "points": [[24, 0.012], [40, 0.005], [64, 0.0], [96, -0.002]]},
    ...
  ]
}
where each point is [U_l, delta_KL_l] relative to base_u (or absolute KL_l when U_other = 384).
Fits a monotone convex curve per layer (power law a*U^-b + c, or piecewise-linear convex hull
interpolation) and solves exact marginal-gain greedy water-filling for a list of target mean Us
or target total KL budgets.
"""
import argparse
import json
import math
import sys


def fit_layer_curve(points, u_min=16, u_max=160):
    """
    Given [(U, kl), ...] (sorted ascending by U), return kl_hat(U) for integer U in [u_min, u_max].
    Uses monotone log-log power-law fit between adjacent measured anchors (or extrapolated gently),
    then enforces discrete convexity (non-increasing marginal reduction -dKL/dU) via lower convex hull.
    """
    pts = sorted((int(u), float(v)) for u, v in points)
    # Deduplicate same U by mean
    dedup = []
    for u, v in pts:
        if dedup and dedup[-1][0] == u:
            dedup[-1] = (u, 0.5 * (dedup[-1][1] + v))
        else:
            dedup.append((u, v))
    pts = dedup

    # Shift to positive baseline if relative deltas contain negatives
    min_v = min(v for _, v in pts)
    shift = (1e-5 - min_v) if min_v <= 0 else 0.0
    spts = [(u, max(1e-7, v + shift)) for u, v in pts]

    # Enforce monotone non-increasing in U
    for i in range(1, len(spts)):
        if spts[i][1] > spts[i - 1][1]:
            spts[i] = (spts[i][0], spts[i - 1][1])

    def eval_raw(u):
        if len(spts) == 1:
            return spts[0][1]
        # Find bracketing segment
        if u <= spts[0][0]:
            u0, y0 = spts[0]
            u1, y1 = spts[1]
        elif u >= spts[-1][0]:
            u0, y0 = spts[-2]
            u1, y1 = spts[-1]
        else:
            for i in range(len(spts) - 1):
                if spts[i][0] <= u <= spts[i + 1][0]:
                    u0, y0 = spts[i]
                    u1, y1 = spts[i + 1]
                    break
        # Log-log power-law interpolation y = a * u^(-b), clamped exponent in [0.25, 3.0]
        if y0 > y1 > 1e-7 and u1 > u0:
            b = math.log(y0 / y1) / math.log(u1 / u0)
            b = max(0.25, min(3.0, b))
            a = y0 * (u0 ** b)
            return a * (u ** (-b))
        # Flat fallback
        t = (u - u0) / max(1, (u1 - u0))
        return max(1e-7, y0 + t * (y1 - y0))

    vals = {u: eval_raw(u) for u in range(u_min, u_max + 1)}
    # Enforce discrete convexity via lower convex hull of (u, vals[u])
    hull = []
    for u in range(u_min, u_max + 1):
        y = vals[u]
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            # Cross product <= 0 means middle point is above the chord -> pop it
            if (x2 - x1) * (y - y1) - (y2 - y1) * (u - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append((u, y))
    # Linearly interpolate hull
    out = {}
    hi = 0
    for u in range(u_min, u_max + 1):
        while hi + 1 < len(hull) and hull[hi + 1][0] < u:
            hi += 1
        x1, y1 = hull[hi]
        if x1 == u or hi + 1 >= len(hull):
            out[u] = y1 - shift
        else:
            x2, y2 = hull[hi + 1]
            t = (u - x1) / (x2 - x1)
            out[u] = (y1 + t * (y2 - y1)) - shift
    return out


def optimize_for_sum_u(curves, target_sum_u, u_min=16, u_max=160):
    """Exact greedy allocation for convex separable sum_l f_l(U_l) subject to sum U_l == target_sum_u."""
    L = len(curves)
    u = [u_min] * L
    rem = int(round(target_sum_u)) - L * u_min
    if rem < 0:
        raise ValueError(f"target_sum_u {target_sum_u} < {L * u_min}")
    for _ in range(rem):
        best_l = -1
        best_gain = -1e30
        for l in range(L):
            if u[l] >= u_max:
                continue
            gain = curves[l][u[l]] - curves[l][u[l] + 1]
            if gain > best_gain:
                best_gain = gain
                best_l = l
        if best_l < 0:
            break
        u[best_l] += 1
    est_kl = sum(curves[l][u[l]] for l in range(L))
    return u, est_kl


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--input", help="JSON file with 40-layer sensitivity measurements")
    ap.add_argument("--u-min", type=int, default=20)
    ap.add_argument("--u-max", type=int, default=128)
    ap.add_argument("--means", default="36,40,44,48,52,56,60.9", help="Comma-separated target mean U values")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        # Synthetic U-shaped sensitivity: edges 3x steeper than middle
        curves = []
        for l in range(40):
            w = 3.0 if (l < 3 or l >= 37) else (1.5 if (l < 8 or l >= 33) else 1.0)
            pts = [(24, w * 0.008), (48, w * 0.0025), (80, w * 0.0009)]
            curves.append(fit_layer_curve(pts, 16, 128))
        u, est = optimize_for_sum_u(curves, int(round(48 * 40)), 16, 128)
        assert len(u) == 40 and sum(u) == 48 * 40
        assert u[0] > u[15] and u[39] > u[15]
        print(f"SELF-TEST PASS: mean={sum(u)/40:.2f} min={min(u)} max={max(u)} est_kl={est:.5f}")
        return

    with open(args.input, encoding="utf-8") as fh:
        data = json.load(fh)
    layers = sorted(data["layers"], key=lambda x: x["layer"])
    assert len(layers) == 40, f"expected 40 layers, got {len(layers)}"
    curves = [fit_layer_curve(x["points"], args.u_min, args.u_max) for x in layers]
    base_kl = data.get("base_kl", 0.0)
    base_u = data.get("base_u")
    base_sum = sum(curves[l][base_u] for l in range(40)) if base_u else 0.0

    for m_str in args.means.split(","):
        m = float(m_str.strip())
        u, est = optimize_for_sum_u(curves, int(round(m * 40)), args.u_min, args.u_max)
        pred_kl = base_kl + (est - base_sum) if base_u else est
        prof = ",".join(str(x) for x in u)
        print(f"mean_U={sum(u)/40:5.2f} min={min(u):2d} max={max(u):3d} pred_KL={pred_kl:.5f} | {prof}")


if __name__ == "__main__":
    main()
