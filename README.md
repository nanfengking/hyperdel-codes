# HyperDel: Zero-Adjacency Bipartite Hypergraph Search for Multi-Deletion Codes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20 / OpenMP](https://img.shields.io/badge/Standard-C%2B%2B20%20%2F%20OpenMP-00599C.svg)](Makefile)
[![Codebooks](https://img.shields.io/badge/Codebooks-21%20Verified-brightgreen.svg)](#independent-verification)

**HyperDel** is an open-source C++20/OpenMP solver suite and independently verified codebook archive for $q$-ary $s$-deletion error-correcting codes $D_q(n, s)$, focusing on **binary three-deletion codes $D_2(n, 3)$** and **quaternary DNA two-deletion codes $D_4(n, 2)$**.

---

## Overview

Finding the maximum cardinality $D_q(n, s)$ of a length-$n$ $q$-ary $s$-deletion-correcting code is equivalent to solving the Maximum Independent Set (MIS) problem on the confusability graph $G_{q,n,s} = (\Sigma_q^n, E)$, where two codewords $u \neq v$ conflict if and only if their $s$-deletion balls intersect ($\mathcal{D}_s(u) \cap \mathcal{D}_s(v) \neq \emptyset$, equivalently $\mathrm{LCS}(u, v) \ge n - s$). Because $G_{q,n,s}$ grows extraordinarily dense at moderate block lengths—reaching **12.56 billion edges** at $n = 19$ for $D_2(n, 3)$—explicit-graph Integer Linear Programming (ILP) solvers exhaust $1\text{ TB}$ RAM by $n = 17$, and general-purpose MIS solvers time out within $48\text{ h}$ by $n = 18$.

HyperDel avoids materializing the confusability adjacency matrix altogether by representing conflicts implicitly as the two-hop square of a sparse bipartite deletion hypergraph $\mathcal{H}_{q,n,s} = (\Sigma_q^n, \Sigma_q^{n-s}, \mathcal{E}_H)$ (`uint16_t` subsequences paired with `uint32_t` Levenshtein constant-degree supersequence lists). Combined with:

1. **Lossless automorphism-quotient reductions**: Klein-four ($V_4$) reversal/complement reductions and binary complement folding ($q = 2$), plus a hierarchical cyclic-shift quotient lifting chain $Z_4 \to Z_2 \to \text{Full}$ ($q = 4$).
2. **Exact incremental Breakout Local Search (BLS)**: Lock-free, per-thread $O(1)$ doubly-linked tightness-list maintenance over the two-hop bipartite hypergraph without edge storage.
3. **Gated Tomita BBMC Large Neighborhood Search (LNS)**: Exact branch-and-bound local re-optimization triggered when the search stagnates within bounded conflict windows.
4. **Structural recombination**: Zero-conflict $c + s + 1$ Hamming-weight seam crossovers and exact König maximum-bipartite-matching crossovers between elite codebooks.

For $D_2(19, 3)$ ($|V| = 524{,}288$ vertices, $|E| = 12{,}561{,}952{,}625$ implicit conflict edges), this formulation compresses peak resident memory to **1.64 GiB Peak RSS** and completes search in **180 s** on a 24-thread CPU.

---

## Summary of Verified Bounds

### 1. Binary Three-Deletion Codes $D_2(n, 3)$ ($n = 14\text{--}19$)

Comparison against all exact, heuristic, explicit algebraic, and LLM-guided evolutionary baselines benchmarked in **Weindel & Heckel (TMLR 2026, arXiv:2504.00613, Table 2)** under $48\text{ h}$ / $1\text{ TB}$ compute limits:

| Length $n$ | Implicit Edges $\|E\|$ | Prior Best (TMLR 2026) | **HyperDel (Verified)** | Gain | Vol. Coverage | Codebook |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **14** | 49,323,673 | 22 (OnlineMIS 48h; FunSearch 20) | **23** | **+1** | 850 / 2,048 (41.50%) | [D2_n14_s3_size23.txt](codebooks/binary_s3/D2_n14_s3_size23.txt) |
| **15** | 156,457,518 | 30 (OnlineMIS 48h; FunSearch 28) | **31** | **+1** | 1,283 / 4,096 (31.32%) | [D2_n15_s3_size31.txt](codebooks/binary_s3/D2_n15_s3_size31.txt) |
| **16** | 484,191,170 | 42 (OnlineMIS 48h; FunSearch 39) | **44** | **+2** | 2,154 / 8,192 (26.29%) | [D2_n16_s3_size44.txt](codebooks/binary_s3/D2_n16_s3_size44.txt) |
| **17** | 1,464,031,621 | 60 (OnlineMIS 48h; ILP >1 TB OOM) | **61** | **+1** | 3,991 / 16,384 (24.36%) | [D2_n17_s3_size61.txt](codebooks/binary_s3/D2_n17_s3_size61.txt) |
| **18** | 4,331,830,631 | 81 (FunSearch; OnlineMIS >48h t/o) | **86** | **+5** | 6,608 / 32,768 (20.17%) | [D2_n18_s3_size86.txt](codebooks/binary_s3/D2_n18_s3_size86.txt) |
| **19** | 12,561,952,625 | — (ILP OOM / MIS t/o) | **124** | *New* | 11,687 / 65,536 (17.83%) | [D2_n19_s3_size124.txt](codebooks/binary_s3/D2_n19_s3_size124.txt) |

Calibration runs over $n = 8\text{--}13$ recover the known exact/best-known sizes `4, 5, 6, 8, 12, 16` in [codebooks/binary_s3/](codebooks/binary_s3/).

### 2. Quaternary DNA Two-Deletion Codes $D_4(n, 2)$ ($n = 4\text{--}8$)

Each codebook over $\Sigma_4 = \{\text{A}, \text{C}, \text{G}, \text{T}\}$ enforces strict two-deletion ball disjointness ($\mathrm{LCS}(u, v) \le n - 3$, Levenshtein edit distance $\ge 6$), paired with mathematically certified Kulkarni–Kiyavash fractional-transversal dual LP upper bounds computed by [scripts/compute_ub.py](scripts/compute_ub.py):

| Length $n$ | $4^n$ | Greedy Baseline | **HyperDel (Verified)** | Vol. Coverage | Certified Dual UB | Status | Codebook |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **4** | 256 | — | **6** | 16 / 16 (100.00%) | **6** (ratio 6.0046) | **Proven Optimal** | [D4_n4_s2_size6.txt](codebooks/dna_s2/D4_n4_s2_size6.txt) |
| **5** | 1,024 | — | **12** | 56 / 64 (87.50%) | **13** (ratio 13.1821) | Gap $\le 1$ | [D4_n5_s2_size12.txt](codebooks/dna_s2/D4_n5_s2_size12.txt) |
| **6** | 4,096 | 20 | **28** | 172 / 256 (67.19%) | **33** (ratio 33.5936) | $+8$ over greedy | [D4_n6_s2_size28.txt](codebooks/dna_s2/D4_n6_s2_size28.txt) |
| **7** | 16,384 | 62 | **66** | 686 / 1,024 (66.99%) | **88** (ratio 88.0127) | $+4$ over greedy | [D4_n7_s2_size66.txt](codebooks/dna_s2/D4_n7_s2_size66.txt) |
| **8** | 65,536 | — | **160** | 2,300 / 4,096 (56.15%) | **252** (ratio 252.3240) | Peak RSS 93.1 MiB | [D4_n8_s2_size160.txt](codebooks/dna_s2/D4_n8_s2_size160.txt) |

### 3. Binary Two-Deletion Codes $D_2(n, 2)$ ($n = 15\text{--}18$)

Archived under [codebooks/binary_s2/](codebooks/binary_s2/) are HyperDel's verified constructions of sizes **136, 216, 342, 562** for $n = 15\text{--}18$. At $n = 16$, `216` improves upon the TMLR 2026 academic baseline (`215`); for completeness, public benchmark agents on EinsteinArena (`nightshift-dc16`) currently hold higher best-known values at $n = 16, 17, 18$ (`220, 349, 567`).

### 4. Scaling, Memory Footprint, and Ablation Analysis

![Scaling and memory comparison for binary 3-deletion codes](results/figures/fig1_scaling_comparison.png)

![Component ablation and Hamming weight anatomy](results/figures/fig2_ablation_and_structure.png)

---

## Independent Verification

All 21 codebooks in [codebooks/](codebooks/) can be independently audited in ~2 seconds using a standalone Python 3 verifier ([scripts/verify_del.py](scripts/verify_del.py)) that performs no hypergraph or solver logic:

1. **Syntax & uniqueness**: Verifies uniform block length $n$, alphabet membership ($\{0, 1\}$ or $\{\text{A}, \text{C}, \text{G}, \text{T}\}$), and strict codeword uniqueness.
2. **Exact deletion-ball disjointness**: Enumerates all $\binom{n}{s}$ index combinations (`itertools.combinations(range(n), s)`) for every codeword and asserts zero collisions in $\Sigma_q^{n-s}$.
3. **Exact pairwise LCS & edit distance**: Computes exact $O(n^2)$ DP $\mathrm{LCS}(u, v)$ for all unordered pairs $\{u, v\} \subseteq \mathcal{C}$ and confirms $\max \mathrm{LCS}(u, v) \le n - s - 1$.

Verify the entire archive at once:

```bash
make verify
```

Or verify an individual codebook directly:

```bash
python3 scripts/verify_del.py 2 19 3 codebooks/binary_s3/D2_n19_s3_size124.txt
python3 scripts/verify_del.py 4 8 2 codebooks/dna_s2/D4_n8_s2_size160.txt
```

---

## Building and Reproducing Results

### Prerequisites

- **C++ toolchain**: `g++` with C++20 and OpenMP support (`-O3 -march=native -fopenmp -std=c++20`)
- **Python 3**: Standard library for `verify_del.py` and `run_ablation.py`; `numpy` for `compute_ub.py`; `numpy` + `matplotlib` for `analyze_and_plot.py`

### Compile & Run Solvers

```bash
make
```

This compiles three zero-warning binaries under `bin/`:

```bash
# Binary 3-deletion solver: <n> <seconds> [threads=24] [out_dir=results_s3] [seed_dir=""] [mode=full] [seed_offset=0]
./bin/solver_s3 18 180 24 results_s3 "" full 1

# Quaternary DNA 2-deletion solver (SYM_Z4 -> SYM_Z2 -> Full): <n> <seconds> [threads=24] [out_dir=results_dna_d2] [seed_dir=""]
./bin/solver_dna_d2 7 60 24 results_dna_d2

# Binary 2-deletion hypergraph solver: <n> <seconds> [threads=24] [out_dir=results_hyper] [seed_dir=""]
./bin/solver_s2_hyper 17 120 24 results_hyper
```

### Certify Dual Upper Bounds, Run Ablations, & Regenerate Figures

```bash
# Compute certified Kulkarni-Kiyavash fractional-transversal dual UBs for D_4(n, 2), n=4..8
python3 scripts/compute_ub.py

# Run 24-run controlled 12s cold-start component ablation (full, no_sym, no_xover, no_lns)
python3 scripts/run_ablation.py

# Recompute codebook statistics and regenerate figures under results/figures/
python3 scripts/analyze_and_plot.py
```

---

## Repository Structure

```text
hyperdel-codes/
├── src/
│   ├── solver_s3.cpp          # Binary s=3 zero-adjacency hypergraph solver (n <= 19, ablation modes)
│   ├── solver_dna_d2.cpp      # Quaternary DNA s=2 solver with Z_4 -> Z_2 -> Full quotient lifting
│   └── solver_s2_hyper.cpp    # Binary s=2 zero-adjacency hypergraph solver
├── codebooks/
│   ├── binary_s3/             # Verified D_2(n, 3) codebooks for n = 8..19
│   ├── dna_s2/                # Verified D_4(n, 2) codebooks for n = 4..8
│   └── binary_s2/             # Verified D_2(n, 2) codebooks for n = 15..18
├── scripts/
│   ├── verify_del.py          # Standalone exhaustive deletion-ball & DP-LCS verifier
│   ├── verify_all.sh          # Batch verification suite executed by `make verify`
│   ├── compute_ub.py          # Kulkarni-Kiyavash dual LP upper-bound certifier
│   ├── run_ablation.py        # Multi-seed controlled cold-start ablation harness
│   └── analyze_and_plot.py    # Codebook structural analyzer & figure generator
├── results/
│   ├── ablation_summary.json  # Logged 24-run ablation benchmark metrics
│   ├── codebook_stats.json    # Volume coverage, symmetry, run-length, and weight histograms
│   ├── dna_dual_ub.json       # Certified dual LP bounds and safety margins for D_4(4..8, 2)
│   └── figures/               # Vector PDF and 300-DPI PNG benchmark plots
├── Makefile
└── LICENSE
```

---

## Citation

```bibtex
@software{jin2026hyperdel,
  author  = {Jin, Zhenting},
  title   = {HyperDel: Zero-Adjacency Bipartite Hypergraph Search for Multi-Deletion Codes},
  year    = {2026},
  url     = {https://github.com/nanfengking/hyperdel-codes}
}
```

## License & Contact

Released under the [MIT License](LICENSE).

For correspondence regarding algorithms, codebooks, or independent verification, contact Zhenting Jin (College of Electronic Science and Engineering, Jilin University) at `jinzt1924@mails.jlu.edu.cn`.
