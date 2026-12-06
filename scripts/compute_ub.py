#!/usr/bin/env python3
"""Compute mathematically certified Kulkarni-Kiyavash fractional-transversal dual upper bounds
for q-ary s-deletion codes D_q(n, s) via primal-dual Mirror Ascent / subgradient averaging.

For any strictly positive vector w in R^{q^(n-s)}_{>0}, weak LP duality guarantees:
  D_q(n, s) <= floor( sum_y w_y / min_{x in [q]^n} sum_{y in D_s(x)} w_y ).

We certify the bound with conservative float64 numerical safety margin:
  UB = floor( sum(w) / (min_x(A @ w) * (1.0 - 1e-11)) ).
Exact integer/float verification is performed against every word x in [q]^n.
"""

import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np


def build_incidence_edges(q: int, n: int, s: int):
    """Return unique (row_x, col_y) incidence pairs as sorted uint32 numpy arrays."""
    N = q ** n
    M = q ** (n - s)
    keep_tuples = []
    for del_pos in itertools.combinations(range(n), s):
        dset = set(del_pos)
        keep_tuples.append(tuple(i for i in range(n) if i not in dset))

    # Vectorized extraction of digits for all x in [0, N)
    xs = np.arange(N, dtype=np.uint32)
    digits = np.empty((N, n), dtype=np.uint32)
    tmp = xs.copy()
    for pos in range(n - 1, -1, -1):
        digits[:, pos] = tmp % q
        tmp //= q

    k_len = len(keep_tuples)
    # Build subwords for all deletion masks: shape (N, k_len)
    sub_mat = np.empty((N, k_len), dtype=np.uint32)
    weights = np.array([q ** (n - s - 1 - idx) for idx in range(n - s)], dtype=np.uint32)
    for m_idx, ks in enumerate(keep_tuples):
        sub_mat[:, m_idx] = (digits[:, list(ks)] * weights).sum(axis=1)

    # Sort each row and mask out duplicate subwords inside each D_s(x)
    sub_mat.sort(axis=1)
    unique_mask = np.ones_like(sub_mat, dtype=bool)
    if k_len > 1:
        unique_mask[:, 1:] = sub_mat[:, 1:] != sub_mat[:, :-1]

    row_x = np.repeat(xs, k_len)[unique_mask.ravel()]
    col_y = sub_mat.ravel()[unique_mask.ravel()]
    return N, M, row_x, col_y


def certify_bound(N: int, row_x: np.ndarray, col_y: np.ndarray, w: np.ndarray):
    """Compute exact min-coverage and conservative certified floor UB."""
    w_pos = np.maximum(w.astype(np.float64), 1e-15)
    cov = np.bincount(row_x, weights=w_pos[col_y], minlength=N)
    min_cov = float(cov.min())
    total_w = float(w_pos.sum())
    ratio = total_w / min_cov
    safe_ratio = total_w / (min_cov * (1.0 - 1e-11))
    ub = int(np.floor(safe_ratio))
    return ub, ratio, safe_ratio, min_cov, total_w


def solve_dual_ub(q: int, n: int, s: int, steps: int = 800):
    t0 = time.time()
    N, M, row_x, col_y = build_incidence_edges(q, n, s)

    # Check uniform baseline w = 1
    w_unif = np.ones(M, dtype=np.float64)
    best_ub, best_ratio, best_safe, _, _ = certify_bound(N, row_x, col_y, w_unif)
    best_w = w_unif.copy()

    # Smooth Mirror-Ascent / Exponentiated-Gradient with averaged iterates
    # Start near inverse-degree or uniform
    deg_y = np.bincount(col_y, minlength=M).astype(np.float64)
    w = (deg_y.mean() / np.maximum(deg_y, 1.0))
    w *= (M / w.sum())
    w_avg = w.copy()

    # Best-of-multi-schedule dual optimization:
    # Phase A: subgradient mirror ascent directly on min_x (Aw)_x (Polyak-like schedule)
    # Phase B: softmax-smoothed saddle updates with annealing inverse temperature beta
    for t in range(1, steps + 1):
        cov = np.bincount(row_x, weights=w[col_y], minlength=N)
        min_c = cov.min()

        if t <= steps // 2:
            # Annealed soft-min gradient
            frac = t / (steps // 2)
            beta = 4.0 + 40.0 * (frac ** 2)
            shifted = -(cov - min_c) * beta
            q_vec = np.exp(np.maximum(shifted, -60.0))
            q_vec /= q_vec.sum()
            grad_y = np.bincount(col_y, weights=q_vec[row_x], minlength=M)
            eta = 0.8 / np.sqrt(t + 1.0)
        else:
            # Sharp subgradient on near-tight bottleneck rows + Polyak averaging
            thresh = min_c + 1e-6 * (cov.mean() - min_c) + 0.02 * (1.0 - (t - steps // 2) / (steps - steps // 2))
            tight_mask = cov <= thresh
            q_vec = tight_mask.astype(np.float64)
            q_sum = q_vec.sum()
            if q_sum <= 0:
                q_vec = (cov <= min_c * (1.0 + 1e-9)).astype(np.float64)
                q_sum = q_vec.sum()
            q_vec /= q_sum
            grad_y = np.bincount(col_y, weights=q_vec[row_x], minlength=M)
            eta = 0.45 / np.sqrt(t - steps // 2 + 4.0)

        g_max = grad_y.max()
        if g_max > 0:
            w *= np.exp(np.clip(eta * (grad_y / g_max), -5.0, 5.0))
            w = np.maximum(w, 1e-12 * M)
            w *= (M / w.sum())

        if t > steps // 4:
            alpha = 2.0 / (t - steps // 4 + 2.0)
            w_avg = (1.0 - alpha) * w_avg + alpha * w

        if (t % 25 == 0) or (t == steps):
            for cand in (w, w_avg):
                ub, ratio, safe_r, _, _ = certify_bound(N, row_x, col_y, cand)
                if ratio < best_ratio:
                    best_ub = ub
                    best_ratio = ratio
                    best_safe = safe_r
                    best_w = cand.copy()

    # Exact final re-verification of best_w
    ub_chk, ratio_chk, safe_chk, min_cov_chk, total_w_chk = certify_bound(N, row_x, col_y, best_w)
    assert ub_chk == best_ub
    dt = time.time() - t0
    return {
        "q": q,
        "n": n,
        "s": s,
        "N": int(N),
        "M": int(M),
        "nnz": int(len(row_x)),
        "certified_ub": int(ub_chk),
        "dual_lp_ratio": round(ratio_chk, 6),
        "safe_ratio": round(safe_chk, 6),
        "min_ball_weight": round(min_cov_chk, 9),
        "total_weight": round(total_w_chk, 6),
        "elapsed_s": round(dt, 2),
    }


def main():
    if len(sys.argv) >= 2:
        out_path = Path(sys.argv[1])
    else:
        out_path = Path(__file__).resolve().parent.parent / "results" / "dna_dual_ub.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for n in (4, 5, 6, 7, 8):
        steps = 800 if n <= 7 else 600
        res = solve_dual_ub(4, n, 2, steps=steps)
        results.append(res)
        print(
            f"q={res['q']} n={res['n']} s={res['s']} | N={res['N']} M={res['M']} "
            f"| LP_dual_ratio={res['dual_lp_ratio']:.4f} | certified_UB={res['certified_ub']} "
            f"({res['elapsed_s']:.2f}s)",
            flush=True,
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved certified dual bounds to {out_path}")


if __name__ == "__main__":
    main()
