#!/usr/bin/env python3
"""Controlled cold-start multi-seed ablation harness for solver_s3."""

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


def main():
    root_dir = Path(__file__).resolve().parent.parent
    solver = str(root_dir / "bin" / "solver_s3")
    verifier = str(root_dir / "scripts" / "verify_del.py")
    tmp_root = str(root_dir / "results_ablation_tmp")
    out_json = str(root_dir / "results" / "ablation_summary.json")

    if os.path.exists(tmp_root):
        shutil.rmtree(tmp_root)
    os.makedirs(tmp_root, exist_ok=True)

    runs = []
    modes = ["full", "no_sym", "no_lns", "no_xover"]
    seeds = [101, 202, 303]
    lengths = [15, 16]
    seconds = 12

    for n in lengths:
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

                latest_file = os.path.join(run_dir, f"latest_s3_n{n}.txt")
                vproc = subprocess.run(
                    [sys.executable, verifier, "2", str(n), "3", latest_file],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert "VERIFIED OK" in vproc.stdout

                rec = {
                    "n": n,
                    "mode": mode,
                    "seed_offset": seed_off,
                    "best_size": best_size,
                    "best_total_d3": best_vol,
                    "bls_cycles": bls_cycles,
                    "lns_calls": lns_calls,
                    "avg_LNS_F": avg_lns_f,
                    "elapsed_s": elapsed,
                }
                runs.append(rec)
                print(
                    f"[ABL] n={n} mode={mode:8s} seed={seed_off} -> size={best_size} "
                    f"vol={best_vol} cycles={bls_cycles} lns={lns_calls} ({elapsed:.2f}s) VERIFIED OK",
                    flush=True,
                )

    summary = {"seconds_per_run": seconds, "threads": 24, "seeds": seeds, "runs": runs, "aggregates": {}}
    for n in lengths:
        summary["aggregates"][str(n)] = {}
        for mode in modes:
            sub = [r for r in runs if r["n"] == n and r["mode"] == mode]
            sizes = [r["best_size"] for r in sub]
            vols = [r["best_total_d3"] for r in sub]
            cyc = [r["bls_cycles"] for r in sub]
            summary["aggregates"][str(n)][mode] = {
                "sizes": sizes,
                "mean_size": round(statistics.mean(sizes), 4),
                "std_size": round(statistics.pstdev(sizes), 4),
                "min_size": min(sizes),
                "max_size": max(sizes),
                "mean_vol": round(statistics.mean(vols), 2),
                "mean_cycles": round(statistics.mean(cyc), 1),
            }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"Saved ablation summary to {out_json}")


if __name__ == "__main__":
    main()
