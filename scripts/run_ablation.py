#!/usr/bin/env python3
"""Controlled cold-start 20-seed ablation harness with anytime trajectories for solver_s3."""

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

DONE_RE = re.compile(
    r"DONE \| n=(\d+) s=3 \| best_size=(\d+) \| best_total_d3=(\d+) \| "
    r"bls_cycles=(\d+) \| lns_calls=(\d+) \| avg_LNS_F=([0-9.]+) \| "
    r"elites=(\d+) \| elapsed=([0-9.]+)s"
)

BEST_RE = re.compile(
    r"\[NEW BEST\] t=([0-9.]+)s n=(\d+) s=3 size=(\d+) total_d3=(\d+)"
)


def eval_curve(trace, grid):
    out = []
    for tg in grid:
        best = 0
        for t, sz in trace:
            if t <= tg + 1e-9 and sz > best:
                best = sz
        out.append(best)
    return out


def main():
    root_dir = Path(__file__).resolve().parent.parent
    solver = str(root_dir / "bin" / "solver_s3")
    verifier = str(root_dir / "scripts" / "verify_del.py")
    tmp_root = str(root_dir / "results_ablation_tmp")
    out_json = str(root_dir / "results" / "ablation_summary.json")

    if os.path.exists(tmp_root):
        shutil.rmtree(tmp_root)
    os.makedirs(tmp_root, exist_ok=True)

    seeds_20 = [101 * k for k in range(1, 21)]
    runs = []
    modes = ["full", "no_sym", "no_lns", "no_xover"]
    schedule = {
        17: {
            "seconds": 12,
            "seeds": seeds_20,
            "grid": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0],
            "target_threshold": 60,
        },
        18: {
            "seconds": 20,
            "seeds": seeds_20,
            "grid": [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0],
            "target_threshold": 86,
        },
    }

    total_runs = sum(len(cfg["seeds"]) * len(modes) for cfg in schedule.values())
    done_runs = 0

    for n, cfg in schedule.items():
        seconds = cfg["seconds"]
        grid = cfg["grid"]
        seeds = cfg["seeds"]
        for mode in modes:
            for seed_off in seeds:
                run_dir = os.path.join(tmp_root, f"n{n}_{mode}_s{seed_off}")
                os.makedirs(run_dir, exist_ok=True)
                cmd = [solver, str(n), str(seconds), "24", run_dir, "", mode, str(seed_off)]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
                m = DONE_RE.search(proc.stdout)
                if not m:
                    raise RuntimeError(f"Failed to parse DONE line for {cmd}:\n{proc.stdout}")
                best_size = int(m.group(2))
                best_vol = int(m.group(3))
                bls_cycles = int(m.group(4))
                lns_calls = int(m.group(5))
                avg_lns_f = float(m.group(6))
                elapsed = float(m.group(8))

                trace = []
                for bm in BEST_RE.finditer(proc.stdout):
                    trace.append([float(bm.group(1)), int(bm.group(3))])

                latest_file = os.path.join(run_dir, f"latest_s3_n{n}.txt")
                vproc = subprocess.run(
                    [sys.executable, verifier, "2", str(n), "3", latest_file],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert "VERIFIED OK" in vproc.stdout

                curve = eval_curve(trace, grid)
                rec = {
                    "n": n,
                    "seconds": seconds,
                    "mode": mode,
                    "seed_offset": seed_off,
                    "best_size": best_size,
                    "best_total_d3": best_vol,
                    "bls_cycles": bls_cycles,
                    "lns_calls": lns_calls,
                    "avg_LNS_F": avg_lns_f,
                    "elapsed_s": elapsed,
                    "trace": trace,
                    "grid_sizes": curve,
                }
                runs.append(rec)
                done_runs += 1
                print(
                    f"[ABL {done_runs:3d}/{total_runs}] n={n} t={seconds}s mode={mode:8s} seed={seed_off:4d} "
                    f"-> size={best_size} vol={best_vol} cycles={bls_cycles} lns={lns_calls} ({elapsed:.2f}s) VERIFIED OK",
                    flush=True,
                )

    summary = {
        "threads": 24,
        "total_runs_verified": len(runs),
        "schedule": {str(n): cfg for n, cfg in schedule.items()},
        "runs": runs,
        "aggregates": {},
    }
    for n, cfg in schedule.items():
        grid = cfg["grid"]
        thresh = cfg["target_threshold"]
        summary["aggregates"][str(n)] = {}
        for mode in modes:
            sub = [r for r in runs if r["n"] == n and r["mode"] == mode]
            sizes = [r["best_size"] for r in sub]
            vols = [r["best_total_d3"] for r in sub]
            cyc = [r["bls_cycles"] for r in sub]
            n_seeds = len(sub)
            succ_cnt = sum(1 for s in sizes if s >= thresh)
            grid_mean = []
            grid_std = []
            for gi in range(len(grid)):
                vals = [r["grid_sizes"][gi] for r in sub]
                grid_mean.append(round(statistics.mean(vals), 4))
                grid_std.append(round(statistics.pstdev(vals), 4))
            agg = {
                "n_seeds": n_seeds,
                "sizes": sizes,
                "mean_size": round(statistics.mean(sizes), 4),
                "std_size": round(statistics.pstdev(sizes), 4),
                "min_size": min(sizes),
                "max_size": max(sizes),
                "target_threshold": thresh,
                "success_count": succ_cnt,
                "success_rate_pct": round(100.0 * succ_cnt / n_seeds, 2),
                "mean_vol": round(statistics.mean(vols), 2),
                "mean_cycles": round(statistics.mean(cyc), 1),
                "time_grid": grid,
                "grid_mean": grid_mean,
                "grid_std": grid_std,
            }
            if n == 18:
                beat_cnt = sum(1 for s in sizes if s > 81)
                agg["beat_funsearch_count"] = beat_cnt
                agg["beat_funsearch_pct"] = round(100.0 * beat_cnt / n_seeds, 2)
            summary["aggregates"][str(n)][mode] = agg

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"Saved {len(runs)} verified ablation runs -> {out_json}")


if __name__ == "__main__":
    main()
