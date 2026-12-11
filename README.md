# HyperDel: Zero-Adjacency Bipartite Hypergraph Search for Multi-Deletion Codes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20 / OpenMP](https://img.shields.io/badge/Standard-C%2B%2B20%20%2F%20OpenMP-00599C.svg)](Makefile)
[![Codebooks](https://img.shields.io/badge/Codebooks-29%20Verified-brightgreen.svg)](#independent-verification)

**HyperDel** is an open-source C++20/OpenMP solver suite, orbit-symmetrized dual LP certifier, and independently verified codebook archive for $q$-ary $s$-deletion error-correcting codes $D_q(n, s)$, covering **binary three-deletion codes $D_2(n, 3)$ ($n = 8\text{--}20$)**, **unconstrained quaternary DNA two-deletion codes $D_4(n, 2)$ ($n = 4\text{--}9$)**, **biologically constrained DNA two-deletion codes $D_4^{\mathrm{bio}}(n, 2)$ ($n = 4\text{--}9$)**, and **binary two-deletion codes $D_2(n, 2)$ ($n = 15\text{--}18$)**.

---

## Overview

Determining the maximum cardinality $D_q(n, s)$ of a length-$n$ $q$-ary $s$-deletion-correcting code reduces to solving the Maximum Independent Set (MIS) problem on the confusability graph $G_{q,n,s} = (X, E)$, where two codewords $u \neq v \in X \subseteq \Sigma_q^n$ conflict if and only if their $s$-deletion balls intersect ($\mathcal{D}_s(u) \cap \mathcal{D}_s(v) \neq \emptyset$, equivalently $\mathrm{LCS}(u, v) \ge n - s$). Because $G_{q,n,s}$ grows rapidly dense—reaching **$35.76 \times 10^9$ edges** ($266.4~\text{GiB}$ explicit CSR edge array alone) at $n = 20$ for $D_2(n, 3)$—explicit-graph Integer Linear Programming (ILP) solvers exhaust $1~\text{TB}$ RAM by $n = 17$, and general-purpose MIS solvers time out within $48~\text{h}$ by $n = 18$.

HyperDel avoids materializing adjacency lists by indexing conflicts implicitly as the two-hop square of a sparse bipartite deletion hypergraph $\mathcal{H}_{q,n,s} = (X, Y, \mathcal{E}_H)$ (`uint16_t` or `uint32_t` forward deletion balls paired with reverse Levenshtein constant-degree supersequence lists). Combined with:

1. **Lossless automorphism-quotient lifting**: Klein-four ($V_4 \to \mathrm{Comp} \to \mathrm{Full}$) for binary $s=3$, cyclic-shift lifting ($Z_4 \to Z_2 \to \mathrm{Full}$) for unconstrained DNA $s=2$, and constraint-preserving DNA symmetry lifting ($V_4^{\mathrm{DNA}} = \langle W, R \rangle \to \langle W \rangle \to \mathrm{Full}_{\mathrm{bio}}$) under homopolymer run-length $\ell_{\max}(x) \le 2$ and balanced GC content $w_{\mathrm{GC}}(x) \in [\lfloor n/2\rfloor, \lceil n/2\rceil]$ (whereas cyclic shift $Z_4 = \langle S \rangle$ breaks GC balance).
2. **Exact incremental Breakout Local Search (BLS)**: OpenMP workers maintaining exact two-hop blocker counts $\tau(v)$ and unique-blocker XOR registers $\mathrm{xor\_nb}[v]$ in $O(1)$ per hypergraph incidence without edge arrays.
3. **Subproblem-size-gated Tomita BBMC Large Neighborhood Search (LNS)**: Exact branch-and-bound LNS executed exclusively on compact residual subproblems ($|F| \le 256$, $25{,}000$-node cap) to eliminate tail search stalls.
4. **Unified structural crossovers**: Zero-conflict $c + s + 1$ $q$-ary $A$-weight seam crossovers and exact polynomial-time K\"onig maximum-bipartite-matching crossovers between elite codebooks.
5. **Orbit-symmetrized dual LP upper-bound certification**: Fast C++20/OpenMP solver ([`src/certify_ub.cpp`](src/certify_ub.cpp)) for Fazeli–Vardy–Yaakobi orbit-reduced Kulkarni–Kiyavash fractional transversals verified in `long double` precision.

For $D_2(20, 3)$ ($|V| = 1{,}048{,}576$ vertices, $|E| = 35{,}757{,}202{,}993$ implicit conflict edges), HyperDel compresses peak memory footprint to **$5.71~\text{GiB}$ Peak RSS** ($46.6\times$ below the explicit $266.4~\text{GiB}$ CSR edge array) and reaches size **$185$** in $180.15~\text{s}$.

---

## Summary of Verified Bounds

### 1. Binary Three-Deletion Codes $D_2(n, 3)$ ($n = 14\text{--}20$)

Comparison against all exact, heuristic, explicit algebraic, and LLM-guided evolutionary baselines benchmarked in Weindel & Heckel (TMLR 2026) under $48~\text{h}$ / $1~\text{TB}$ limits, alongside HyperDel's certified dual LP upper bounds:

| Length $n$ | Implicit Edges $\|E\|$ | Prior Best (TMLR 2026) | **HyperDel LB** | **Dual UB** (Ratio) | Vol. Coverage | Codebook |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **14** | 49,323,673 | 22 (OnlineMIS 48h; FunSearch 20) | **23** | **38** (38.64) | 850 / 2,048 (41.50%) | [`D2_n14_s3_size23.txt`](codebooks/binary_s3/D2_n14_s3_size23.txt) |
| **15** | 156,457,518 | 30 (OnlineMIS 48h; FunSearch 28) | **31** | **61** (61.75) | 1,283 / 4,096 (31.32%) | [`D2_n15_s3_size31.txt`](codebooks/binary_s3/D2_n15_s3_size31.txt) |
| **16** | 484,191,170 | 42 (OnlineMIS 48h; FunSearch 39) | **44** | **99** (100.00) | 2,154 / 8,192 (26.29%) | [`D2_n16_s3_size44.txt`](codebooks/binary_s3/D2_n16_s3_size44.txt) |
| **17** | 1,464,031,621 | 60 (OnlineMIS 48h; ILP >1 TB OOM) | **61** | **164** (164.27) | 3,991 / 16,384 (24.36%) | [`D2_n17_s3_size61.txt`](codebooks/binary_s3/D2_n17_s3_size61.txt) |
| **18** | 4,331,830,631 | 81 (FunSearch; OnlineMIS >48h t/o) | **88** | **274** (274.30) | 6,992 / 32,768 (21.34%) | [`D2_n18_s3_size88.txt`](codebooks/binary_s3/D2_n18_s3_size88.txt) |
| **19** | 12,561,952,625 | — (ILP OOM / MIS t/o) | **129** | **464** (464.06) | 12,024 / 65,536 (18.35%) | [`D2_n19_s3_size129.txt`](codebooks/binary_s3/D2_n19_s3_size129.txt) |
| **20** | 35,757,202,993 | — (ILP OOM / MIS t/o) | **185** | **791** (791.10) | 20,397 / 131,072 (15.56%) | [`D2_n20_s3_size185.txt`](codebooks/binary_s3/D2_n20_s3_size185.txt) |

Measured solver Peak RSS (`/usr/bin/time -v`): `0.83 GiB` at $n = 18$, `1.64 GiB` at $n = 19$, and `5.71 GiB` at $n = 20$ ($12$ threads). Calibration runs over $n = 8\text{--}13$ recover sizes `4, 5, 6, 8, 12, 16` under [`codebooks/binary_s3/`](codebooks/binary_s3/).

### 2. Unconstrained & Bio-Constrained DNA Two-Deletion Codes ($q = 4, s = 2, n = 4\text{--}9$)

Every quaternary codebook over $\Sigma_4 = \{\text{A}, \text{C}, \text{G}, \text{T}\}$ enforces strict two-deletion ball disjointness ($\mathrm{LCS}(u, v) \le n - 3$). Biologically constrained codebooks ($D_4^{\mathrm{bio}}$) additionally enforce maximum homopolymer run length $\ell_{\max}(x) \le 2$ and balanced GC count $w_{\mathrm{GC}}(x) \in [\lfloor n/2\rfloor, \lceil n/2\rceil]$:

| $n$ | Unconstrained $D_4(n,2)$ LB | Dual UB (Ratio) | Vol.% | Unconstrained Codebook | Bio $|X_{\mathrm{bio}}|$ | Bio $D_4^{\mathrm{bio}}(n,2)$ LB | Bio Dual UB (Ratio) | Bio Vol.% | Bio Codebook |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **4** | **6$^\star$** | **6** (6.000) | 100.00 | [`D4_n4_s2_size6.txt`](codebooks/dna_s2/D4_n4_s2_size6.txt) | 96 | **4$^\star$** | **4** (4.000) | 100.00 | [`D4_n4_s2_size4.txt`](codebooks/dna_bio_s2/D4_n4_s2_size4.txt) |
| **5** | **12** | **13** (13.164) | 87.50 | [`D4_n5_s2_size12.txt`](codebooks/dna_s2/D4_n5_s2_size12.txt) | 592 | **8$^\star$** | **8** (8.731) | 75.00 | [`D4_n5_s2_size8.txt`](codebooks/dna_bio_s2/D4_n5_s2_size8.txt) |
| **6** | **28** | **33** (33.398) | 67.19 | [`D4_n6_s2_size28.txt`](codebooks/dna_s2/D4_n6_s2_size28.txt) | 1,160 | **16** | **19** (19.817) | 53.12 | [`D4_n6_s2_size16.txt`](codebooks/dna_bio_s2/D4_n6_s2_size16.txt) |
| **7** | **66** | **87** (87.755) | 66.99 | [`D4_n7_s2_size66.txt`](codebooks/dna_s2/D4_n7_s2_size66.txt) | 7,568 | **40** | **58** (58.676) | 48.05 | [`D4_n7_s2_size40.txt`](codebooks/dna_bio_s2/D4_n7_s2_size40.txt) |
| **8** | **160** | **251** (251.602) | 56.15 | [`D4_n8_s2_size160.txt`](codebooks/dna_s2/D4_n8_s2_size160.txt) | 14,696 | **87** | **135** (135.856) | 35.50 | [`D4_n8_s2_size87.txt`](codebooks/dna_bio_s2/D4_n8_s2_size87.txt) |
| **9** | **408** | **776** (776.329) | 45.92 | [`D4_n9_s2_size408.txt`](codebooks/dna_s2/D4_n9_s2_size408.txt) | 98,784 | **234** | **452** (452.749) | 32.20 | [`D4_n9_s2_size234.txt`](codebooks/dna_bio_s2/D4_n9_s2_size234.txt) |

$^\star$Proven exact optimal ($\mathrm{LB} = \text{Certified Dual UB}$): $D_4(4, 2) = 6$, $D_4^{\mathrm{bio}}(4, 2) = 4$, and $D_4^{\mathrm{bio}}(5, 2) = 8$. Peak RSS at $n = 9$ measures `351.8 MiB` (unconstrained) and `140.6 MiB` (bio-constrained).

### 3. Binary Two-Deletion Codes $D_2(n, 2)$ ($n = 15\text{--}18$)

Archived under [`codebooks/binary_s2/`](codebooks/binary_s2/) are HyperDel's verified constructions of sizes **`136, 216, 342, 562`** for $n = 15\text{--}18$ (`216` surpasses the TMLR 2026 baseline `215` at $n = 16$; specialized multi-day $s=2$ search agents reach `220, 349, 567` on $n = 16\text{--}18$).

### 4. Controlled Cold-Start Ablation ($32/32$ Runs Verified)

Controlled cold-start component ablation logged in [`results/ablation_summary.json`](results/ablation_summary.json) ($24$ OpenMP threads):

| Variant | $n=17$ ($1.46\text{B } E$, $5$ Seeds $\times 25\text{s}$) | $n=17$ Range | $n=17$ Cycles | $n=18$ ($4.33\text{B } E$, $3$ Seeds $\times 40\text{s}$) | $n=18$ Range | $n=18$ Cycles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full** | **$60.00 \pm 0.00$** | 60–60 | 11,847 | $85.67 \pm 0.47$ | 85–86 | 4,808 |
| No Sym ($G = \{\mathrm{id}\}$) | $59.20 \pm 0.40$ | 59–60 | 25,079 | $84.33 \pm 0.47$ | 84–85 | 14,183 |
| No Xover | $59.80 \pm 0.40$ | 59–60 | 17,905 | $85.67 \pm 0.47$ | 85–86 | 9,996 |
| No LNS | **$60.00 \pm 0.00$** | 60–60 | 16,022 | **$86.00 \pm 1.41$** | 84–87 | 5,499 |

### 5. Benchmark Visualizations

![Scaling and memory comparison for binary 3-deletion codes](results/figures/fig1_scaling_comparison.png)

![Anytime convergence ablation and DNA dual bounds](results/figures/fig2_ablation_and_structure.png)

---

## Independent Verification

All 29 codebooks in [`codebooks/`](codebooks/) can be independently audited using the standalone Python 3 verifier ([`scripts/verify_del.py`](scripts/verify_del.py)), which contains zero hypergraph or solver logic:

1. **Syntax & constraints**: Verifies uniform block length $n$, alphabet membership, strict uniqueness, and (when enabled) `--max-run L` and `--gc-balanced` biochemical rules.
2. **Exact deletion-ball disjointness**: Enumerates all $\binom{n}{s}$ subsequences for every codeword and asserts zero collisions in $\Sigma_q^{n-s}$.
3. **Exact pairwise LCS & edit distance**: Computes $O(n^2)$ DP $\mathrm{LCS}(u, v)$ across pairs and confirms $\max_{u \neq v} \mathrm{LCS}(u, v) \le n - s - 1$.

Verify all 29 codebooks in one command:

```bash
make verify
```

Or verify individual codebooks directly:

```bash
python3 scripts/verify_del.py 2 20 3 codebooks/binary_s3/D2_n20_s3_size185.txt
python3 scripts/verify_del.py 4 9 2 codebooks/dna_s2/D4_n9_s2_size408.txt
python3 scripts/verify_del.py 4 9 2 --max-run 2 --gc-balanced codebooks/dna_bio_s2/D4_n9_s2_size234.txt
```

---

## Building and Reproducing Results

### Prerequisites

- **C++ toolchain**: `g++` with C++20 and OpenMP support (`-O3 -march=native -fopenmp -std=c++20 -Wall -Wextra`)
- **Python 3**: Standard library for `verify_del.py` and `run_ablation.py`; `numpy` + `matplotlib` for `analyze_and_plot.py`

### Compile & Run Solvers

```bash
make
```

This compiles five zero-warning binaries under `bin/`:

```bash
# Binary 3-deletion solver (n <= 19; use solver_s3_n20 for n=20 with uint32_t subsequence IDs):
#   <n> <seconds> [threads=24] [out_dir=results_s3] [seed_dir=""] [mode=full] [seed_offset=0]
./bin/solver_s3 18 180 24 results_s3 "" full 1
./bin/solver_s3_n20 20 180 12 results_s3_n20 "" no_lns 1

# Quaternary DNA 2-deletion solver:
#   <n> <seconds> [threads=24] [out_dir=results_dna_d2] [seed_dir=""] [mode=unconstrained|bio]
./bin/solver_dna_d2 9 90 24 results_dna_d2 "" unconstrained
./bin/solver_dna_d2 9 90 24 results_dna_bio "" bio

# Binary 2-deletion hypergraph solver: <n> <seconds> [threads=24] [out_dir=results_hyper] [seed_dir=""]
./bin/solver_s2_hyper 17 120 24 results_hyper

# Orbit-symmetrized Kulkarni-Kiyavash dual LP certifier:
#   <mode: binary_s3|dna_s2|dna_bio_s2> <n_min> <n_max> <steps> <threads> [out_json]
./bin/certify_ub binary_s3 14 20 1500 24 results/binary_s3_dual_ub.json
./bin/certify_ub dna_s2 4 9 2000 24 results/dna_dual_ub.json
./bin/certify_ub dna_bio_s2 4 9 2000 24 results/dna_bio_dual_ub.json
```

### Run Controlled Ablation & Regenerate Figures

```bash
# Execute 32-run cold-start component ablation (n=17,18; full, no_sym, no_xover, no_lns)
python3 scripts/run_ablation.py

# Recompute structural metrics and regenerate PDF/PNG figures under results/figures/
python3 scripts/analyze_and_plot.py
```

---

## Repository Structure

```text
hyperdel-codes/
├── src/
│   ├── solver_s3.cpp          # Binary s=3 zero-adjacency solver (n <= 20 via HYPERDEL_SUB32, ablation modes)
│   ├── solver_dna_d2.cpp      # DNA s=2 solver (unconstrained Z_4->Z_2->Full and bio V_4^DNA-><W>->Full_bio)
│   ├── solver_s2_hyper.cpp    # Binary s=2 zero-adjacency hypergraph solver
│   └── certify_ub.cpp         # Orbit-symmetrized Kulkarni-Kiyavash dual LP upper-bound certifier
├── codebooks/
│   ├── binary_s3/             # Verified D_2(n, 3) codebooks for n = 8..20
│   ├── dna_s2/                # Verified D_4(n, 2) codebooks for n = 4..9
│   ├── dna_bio_s2/            # Verified D_4^bio(n, 2) codebooks for n = 4..9 (l_max <= 2, balanced GC)
│   └── binary_s2/             # Verified D_2(n, 2) codebooks for n = 15..18
├── scripts/
│   ├── verify_del.py          # Standalone exhaustive deletion-ball, constraint, & DP-LCS verifier
│   ├── verify_all.sh          # Batch verification suite across all 29 codebooks (`make verify`)
│   ├── compute_ub.py          # Reference Python dual LP script (superseded at scale by src/certify_ub.cpp)
│   ├── run_ablation.py        # Multi-seed controlled cold-start ablation harness (32 runs)
│   └── analyze_and_plot.py    # Codebook structural analyzer & publication figure generator
├── results/
│   ├── ablation_summary.json  # Logged 32-run ablation metrics and anytime traces
│   ├── binary_s3_dual_ub.json # Certified dual LP bounds for D_2(14..20, 3)
│   ├── dna_dual_ub.json       # Certified dual LP bounds for D_4(4..9, 2)
│   ├── dna_bio_dual_ub.json   # Certified dual LP bounds for D_4^bio(4..9, 2)
│   ├── codebook_stats.json    # Volume coverage, symmetry, run-length, and GC metrics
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

For correspondence regarding algorithms, codebooks, or independent verification, contact Zhenting Jin (College of Electronic Science and Engineering, Jilin University) at `jinzt1924@mails.jlu.edu.cn` or `jlu2233jin@gmail.com`.
