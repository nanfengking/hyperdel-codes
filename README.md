# HyperDel: Zero-Adjacency Bipartite Hypergraph Search for Multi-Deletion Codes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20 / OpenMP](https://img.shields.io/badge/Standard-C%2B%2B20%20%2F%20OpenMP-00599C.svg)](Makefile)
[![Codebooks](https://img.shields.io/badge/Codebooks-29%20Verified-brightgreen.svg)](#independent-verification)
[![Certificates](https://img.shields.io/badge/Integer%20Certificates-19%20Verified-blue.svg)](#independent-verification)

**HyperDel** is an open-source C++20/OpenMP solver suite, pure-integer dual LP certifier, and independently verified codebook archive for $q$-ary $s$-deletion error-correcting codes $D_q(n, s)$, covering **binary three-deletion codes $D_2(n, 3)$ ($n = 8\text{--}20$)**, **unconstrained quaternary DNA two arbitrary-deletion codes $D_4(n, 2)$ ($n = 4\text{--}9$)**, **biologically constrained DNA two arbitrary-deletion codes $D_4^{\mathrm{bio}}(n, 2)$ ($n = 4\text{--}9$)**, and **binary two-deletion codes $D_2(n, 2)$ ($n = 15\text{--}18$)**.

---

## Overview

Determining the maximum cardinality $D_q(n, s)$ of a length-$n$ $q$-ary $s$-deletion-correcting code reduces to solving the Maximum Independent Set (MIS) problem on the confusability graph $G_{q,n,s} = (X, E)$, where two codewords $u \neq v \in X \subseteq \Sigma_q^n$ conflict if and only if their $s$-deletion balls intersect ($\mathcal{D}_s(u) \cap \mathcal{D}_s(v) \neq \emptyset$, equivalently $\mathrm{LCS}(u, v) \ge n - s$). Because $G_{q,n,s}$ grows rapidly dense—reaching **$35.76 \times 10^9$ edges** ($266.4~\text{GiB}$ explicit CSR edge array alone) at $n = 20$ for $D_2(n, 3)$—explicit-graph Integer Linear Programming (ILP) solvers exhaust $1~\text{TB}$ RAM by $n = 17$, and general-purpose MIS solvers time out within $48~\text{h}$ by $n = 18$.

HyperDel avoids materializing adjacency lists by indexing conflicts implicitly as the two-hop square of a sparse bipartite deletion hypergraph $\mathcal{H}_{q,n,s} = (X, Y, \mathcal{E}_H)$ (`uint16_t` or `uint32_t` forward deletion balls paired with reverse Levenshtein constant-degree supersequence lists). Combined with:

1. **Lossless automorphism-quotient lifting**: Klein-four ($V_4 \to \mathrm{Comp} \to \mathrm{Full}$) for binary $s=3$, cyclic-shift lifting ($Z_4 \to Z_2 \to \mathrm{Full}$) for unconstrained DNA $s=2$, and constraint-preserving DNA symmetry lifting ($V_4^{\mathrm{DNA}} = \langle W, R \rangle \to \langle W \rangle \to \mathrm{Full}_{\mathrm{bio}}$) under homopolymer run-length $\ell_{\max}(x) \le 2$ and balanced GC content $w_{\mathrm{GC}}(x) \in [\lfloor n/2\rfloor, \lceil n/2\rceil]$ (whereas cyclic shift $Z_4 = \langle S \rangle$ violates GC balance).
2. **Exact incremental Breakout Local Search (BLS)**: OpenMP workers maintaining exact two-hop blocker counts $\tau(v) = |I \cap N_2(v)|$ over $F = \{v \in X \setminus I : \tau(v) = 0\}$ and unique-blocker XOR registers $\mathrm{xor\_nb}[v]$ in $O(1)$ per hypergraph incidence without edge arrays.
3. **Subproblem-size-gated Tomita BBMC Large Neighborhood Search (LNS)**: Exact branch-and-bound LNS executed exclusively on compact residual subproblems ($|F| \le 256$, $25{,}000$-node cap) to eliminate tail search stalls.
4. **Unified structural crossovers**: Zero-conflict $c + s + 1$ $q$-ary $A$-weight seam crossovers and exact polynomial-time K\"onig maximum-bipartite-matching crossovers between elite codebooks.
5. **Exact integer dual LP upper-bound certification**: Orbit-symmetrized Kulkarni–Kiyavash fractional transversals ([`src/certify_ub.cpp`](src/certify_ub.cpp)) quantized into reduced non-negative integers $a_y \in \mathbb{Z}_{\ge 0}$, proving upper bounds without floating-point rounding uncertainty via exact integer double counting:
   $$D \le \left\lfloor \frac{\sum_{y \in Y} a_y}{B} \right\rfloor, \qquad B \triangleq \min_{x \in X_{\mathrm{act}}} \sum_{y \in \mathcal{D}_s(x)} a_y > 0.$$

For $D_2(20, 3)$ ($|V| = 1{,}048{,}576$ vertices, $|E| = 35{,}757{,}202{,}993$ implicit conflict edges), HyperDel compresses peak memory footprint to **$5.71~\text{GiB}$ Peak RSS** ($46.6\times$ below the explicit $266.4~\text{GiB}$ CSR edge array) and constructs size **$185$** in $180.15~\text{s}$.

---

## Summary of Verified Bounds

### 1. Binary Three-Deletion Codes $D_2(n, 3)$ ($n = 14\text{--}20$)

Comparison against all exact, heuristic, explicit algebraic, and LLM-guided evolutionary baselines benchmarked in Weindel & Heckel (TMLR 2026) under $48~\text{h}$ / $1~\text{TB}$ limits, alongside HyperDel's exact integer dual LP upper bounds:

| Length $n$ | Implicit Edges $\|E\|$ | Prior Best (TMLR 2026) | **HyperDel LB** | **Integer Dual UB** (Ratio) | Vol. Coverage | Codebook & Certificate |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **14** | 49,323,673 | 22 (OnlineMIS 48h; FunSearch 20) | **23** | **38** (38.505) | 850 / 2,048 (41.50%) | [`D2_n14_s3_size23.txt`](codebooks/binary_s3/D2_n14_s3_size23.txt) · [`cert`](certificates/D2_n14_s3_ub38.json) |
| **15** | 156,457,518 | 30 (OnlineMIS 48h; FunSearch 28) | **31** | **61** (61.540) | 1,283 / 4,096 (31.32%) | [`D2_n15_s3_size31.txt`](codebooks/binary_s3/D2_n15_s3_size31.txt) · [`cert`](certificates/D2_n15_s3_ub61.json) |
| **16** | 484,191,170 | 42 (OnlineMIS 48h; FunSearch 39) | **44** | **99** (99.716) | 2,154 / 8,192 (26.29%) | [`D2_n16_s3_size44.txt`](codebooks/binary_s3/D2_n16_s3_size44.txt) · [`cert`](certificates/D2_n16_s3_ub99.json.gz) |
| **17** | 1,464,031,621 | 60 (OnlineMIS 48h; ILP >1 TB OOM) | **61** | **163** (163.891) | 3,991 / 16,384 (24.36%) | [`D2_n17_s3_size61.txt`](codebooks/binary_s3/D2_n17_s3_size61.txt) · [`cert`](certificates/D2_n17_s3_ub163.json.gz) |
| **18** | 4,331,830,631 | 81 (FunSearch; OnlineMIS >48h t/o) | **88** | **273** (273.788) | 6,992 / 32,768 (21.34%) | [`D2_n18_s3_size88.txt`](codebooks/binary_s3/D2_n18_s3_size88.txt) · [`cert`](certificates/D2_n18_s3_ub273.json.gz) |
| **19** | 12,561,952,625 | — (open in TMLR 2026) | **129** | **464** (464.059) | 12,024 / 65,536 (18.35%) | [`D2_n19_s3_size129.txt`](codebooks/binary_s3/D2_n19_s3_size129.txt) · [`cert`](certificates/D2_n19_s3_ub464.json.gz) |
| **20** | 35,757,202,993 | — (open in TMLR 2026) | **185** | **791** (791.100) | 20,397 / 131,072 (15.56%) | [`D2_n20_s3_size185.txt`](codebooks/binary_s3/D2_n20_s3_size185.txt) · [`cert`](certificates/D2_n20_s3_ub791.json.gz) |

On all open lengths $n = 14\text{--}18$, the pure-integer dual LP bounds **`38, 61, 99, 163, 273`** match exact published LP upper bounds. Archived frontier witnesses `88, 129, 185` come from logged cold-start `no_lns` runs (`seed=101`; $45.1~\text{s}$, $90.1~\text{s}$, and $180.2~\text{s}$), and the 20-seed `full` ablation sweep also achieved peak size **`89`** on $D_2(18, 3)$ in $20~\text{s}$ (`seed=1414`); full CLI provenance is recorded in [`experiments/frontier_provenance.json`](experiments/frontier_provenance.json). Measured solver Peak RSS (`/usr/bin/time -v`): `0.83 GiB` ($n = 18$), `1.64 GiB` ($n = 19$), and `5.71 GiB` ($n = 20$, $12$ threads). Calibration runs ($n = 8\text{--}13$) recover `4, 5, 6, 8, 12, 16` under [`codebooks/binary_s3/`](codebooks/binary_s3/).

### 2. Unconstrained & Bio-Constrained DNA Two Arbitrary-Deletion Codes ($q = 4, s = 2, n = 4\text{--}9$)

Every quaternary codebook over $\Sigma_4 = \{\text{A}, \text{C}, \text{G}, \text{T}\}$ enforces strict disjointness under **two arbitrary deletions** ($\mathrm{LCS}(u, v) \le n - 3$, strictly stronger than burst-deletion models). Biologically constrained codebooks ($D_4^{\mathrm{bio}}$) additionally enforce maximum homopolymer run length $\ell_{\max}(x) \le 2$ and balanced GC count $w_{\mathrm{GC}}(x) \in [\lfloor n/2\rfloor, \lceil n/2\rceil]$:

| $n$ | Unconstrained LB | Integer Dual UB (Ratio) | Vol.% | Unconstrained Files | Bio $\|X_{\mathrm{bio}}\|$ | Bio LB | Bio Integer Dual UB (Ratio) | Bio Vol.% | Bio Files |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **4** | **6$^\star$** | **6** (6.000) | 100.00 | [`code`](codebooks/dna_s2/D4_n4_s2_size6.txt) · [`cert`](certificates/D4_n4_s2_ub6.json) | 96 | **4$^\star$** | **4** (4.000) | 100.00 | [`code`](codebooks/dna_bio_s2/D4_n4_s2_size4.txt) · [`cert`](certificates/D4_bio_n4_s2_ub4.json) |
| **5** | **12** | **13** (13.162) | 87.50 | [`code`](codebooks/dna_s2/D4_n5_s2_size12.txt) · [`cert`](certificates/D4_n5_s2_ub13.json) | 592 | **8$^\star$** | **8** (8.731) | 75.00 | [`code`](codebooks/dna_bio_s2/D4_n5_s2_size8.txt) · [`cert`](certificates/D4_bio_n5_s2_ub8.json) |
| **6** | **28** | **33** (33.373) | 67.19 | [`code`](codebooks/dna_s2/D4_n6_s2_size28.txt) · [`cert`](certificates/D4_n6_s2_ub33.json) | 1,160 | **16** | **19** (19.821) | 53.12 | [`code`](codebooks/dna_bio_s2/D4_n6_s2_size16.txt) · [`cert`](certificates/D4_bio_n6_s2_ub19.json) |
| **7** | **66** | **87** (87.724) | 66.99 | [`code`](codebooks/dna_s2/D4_n7_s2_size66.txt) · [`cert`](certificates/D4_n7_s2_ub87.json) | 7,568 | **40** | **58** (58.639) | 48.05 | [`code`](codebooks/dna_bio_s2/D4_n7_s2_size40.txt) · [`cert`](certificates/D4_bio_n7_s2_ub58.json) |
| **8** | **160** | **251** (251.582) | 56.15 | [`code`](codebooks/dna_s2/D4_n8_s2_size160.txt) · [`cert`](certificates/D4_n8_s2_ub251.json) | 14,696 | **87** | **135** (135.827) | 35.50 | [`code`](codebooks/dna_bio_s2/D4_n8_s2_size87.txt) · [`cert`](certificates/D4_bio_n8_s2_ub135.json) |
| **9** | **408** | **776** (776.329) | 45.92 | [`code`](codebooks/dna_s2/D4_n9_s2_size408.txt) · [`cert`](certificates/D4_n9_s2_ub776.json.gz) | 98,784 | **234** | **452** (452.749) | 32.20 | [`code`](codebooks/dna_bio_s2/D4_n9_s2_size234.txt) · [`cert`](certificates/D4_bio_n9_s2_ub452.json.gz) |

$^\star$Exact optimality certificates with zero floating-point arithmetic ($\mathrm{LB} = \lfloor \sum a_y / B \rfloor$):
- $D_4(4, 2) = 6$ (reproducing the known optimum of Chee, Ge, & Ling, *SIAM J. Discrete Math.*, 2010): $\sum a_y = 6{,}000{,}381{,}124$, $B = 1{,}000{,}000{,}000$ ([`D4_n4_s2_ub6.json`](certificates/D4_n4_s2_ub6.json))
- $D_4^{\mathrm{bio}}(4, 2) = 4$: $\sum a_y = 9{,}597{,}218{,}004$, $B = 2{,}399{,}304{,}501$ ([`D4_bio_n4_s2_ub4.json`](certificates/D4_bio_n4_s2_ub4.json))
- $D_4^{\mathrm{bio}}(5, 2) = 8$: $\sum a_y = 27{,}430{,}868{,}712$, $B = 3{,}141{,}773{,}328$ ([`D4_bio_n5_s2_ub8.json`](certificates/D4_bio_n5_s2_ub8.json))

Peak RSS at $n = 9$ measures `351.8 MiB` (unconstrained) and `140.6 MiB` (bio-constrained).

### 3. Binary Two-Deletion Codes $D_2(n, 2)$ ($n = 15\text{--}18$)

Archived under [`codebooks/binary_s2/`](codebooks/binary_s2/) are HyperDel's verified constructions of sizes **`136, 216, 342, 562`** for $n = 15\text{--}18$ (`216` surpasses the TMLR 2026 baseline `215` at $n = 16$; specialized multi-day $s=2$ search agents reach `220, 349, 567` on $n = 16\text{--}18$).

### 4. Controlled 20-Seed Cold-Start Ablation ($160/160$ Runs Verified)

Controlled 20-seed component ablation logged in [`results/ablation_summary.json`](results/ablation_summary.json) ($24$ OpenMP threads, $160$ verified runs):

| Variant | $n=17$ ($12\text{s}$, $20$ Seeds) | Peak | SR ($\ge 60$) | Cycles | $n=18$ ($20\text{s}$, $20$ Seeds) | Peak | SR ($\ge 86$) | Cycles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full** | $59.75 \pm 0.43$ | 60 | 75.0% | 4,285 | **$85.80 \pm 1.25$** | **89** | **70.0%** | 1,292 |
| No Sym ($G = \{\mathrm{id}\}$) | $59.10 \pm 0.62$ | 60 | 25.0% | 11,810 | $84.30 \pm 0.56$ | 85 | 0.0% | 6,902 |
| No Xover | $59.30 \pm 0.84$ | 60 | 55.0% | 6,831 | $85.10 \pm 1.14$ | 88 | 35.0% | 2,284 |
| No LNS | **$59.85 \pm 0.48$** | **61** | **80.0%** | 5,722 | $85.65 \pm 0.91$ | 88 | **70.0%** | 1,810 |

All 80 runs at $n = 18$ surpass the FunSearch baseline (`81`, 100%).

### 5. Benchmark Visualizations

![Scaling and memory comparison for binary 3-deletion codes](results/figures/fig1_scaling_comparison.png)

![20-seed anytime convergence ablation and DNA integer dual bounds](results/figures/fig2_ablation_and_structure.png)

---

## Independent Verification

HyperDel separates search/optimization from verification completely:

1. **Codebooks ([`scripts/verify_del.py`](scripts/verify_del.py))**: Audits alphabet membership, optional `--max-run L` and `--gc-balanced` rules, strict uniqueness, exact $\binom{n}{s}$ deletion-ball disjointness, and exact $O(n^2)$ DP $\max_{u \neq v}\mathrm{LCS}(u,v) \le n - s - 1$ across all 29 codebooks.
2. **Exact Integer Dual Certificates ([`scripts/verify_dual_cert.py`](scripts/verify_dual_cert.py) & [`src/verify_dual_cert.cpp`](src/verify_dual_cert.cpp))**: Two zero-floating-point, solver-independent verifiers (one pure Python standard library arbitrary-precision `int`, zero NumPy/floats; one standalone C++20/OpenMP binary sharing zero headers with `certify_ub.cpp`). Both exhaustively check every candidate codeword $x \in X_{\mathrm{act}}$ (up to $2^{20}$ binary and $4^9$ DNA words) and confirm $\sum_y a_y = \text{sum\_a}$, $\min_{x} \sum_{y \in \mathcal{D}_s(x)} a_y = B > 0$, and $\lfloor \text{sum\_a} / B \rfloor = \text{UB}$.

Verify all **29 codebooks and 19 exact integer certificates** in one command:

```bash
make verify
```

Or run standalone verifiers directly:

```bash
# Verify individual codebooks
python3 scripts/verify_del.py 2 20 3 codebooks/binary_s3/D2_n20_s3_size185.txt
python3 scripts/verify_del.py 4 9 2 codebooks/dna_s2/D4_n9_s2_size408.txt
python3 scripts/verify_del.py 4 9 2 --max-run 2 --gc-balanced codebooks/dna_bio_s2/D4_n9_s2_size234.txt

# Verify exact optimality proofs with pure-Python zero-float verifier
python3 scripts/verify_dual_cert.py certificates/D4_n4_s2_ub6.json certificates/D4_bio_n4_s2_ub4.json certificates/D4_bio_n5_s2_ub8.json

# Verify compressed large certificates via standalone C++ exact-integer verifier
gzip -dc certificates/D2_n20_s3_ub791.json.gz | ./bin/verify_dual_cert -
```

---

## Building and Reproducing Results

### Prerequisites

- **C++ toolchain**: `g++` with C++20 and OpenMP support (`-O3 -march=native -fopenmp -std=c++20 -Wall -Wextra`); a standard [`Makefile`](Makefile) (verified locally with zero warnings) and [`CMakeLists.txt`](CMakeLists.txt) are both provided.
- **Python 3**: Standard library only for `verify_del.py`, `verify_dual_cert.py`, and `run_ablation.py`; `numpy` + `matplotlib` for `analyze_and_plot.py`.

### Compile & Run Solvers

```bash
make
```

This compiles six zero-warning binaries under `bin/`:

```bash
# Binary 3-deletion solver (n <= 19; use solver_s3_n20 for n=20 with uint32_t subsequence IDs):
#   <n> <seconds> [threads=24] [out_dir=results_s3] [seed_dir=""] [mode=full] [seed_offset=0]
./bin/solver_s3 18 45 24 results_s3 "" no_lns 101
./bin/solver_s3_n20 20 180 12 results_s3_n20 "" no_lns 101

# Quaternary DNA 2-deletion solver:
#   <n> <seconds> [threads=24] [out_dir=results_dna_d2] [seed_dir=""] [mode=unconstrained|bio]
./bin/solver_dna_d2 9 90 24 results_dna_d2 "" unconstrained
./bin/solver_dna_d2 9 75 24 results_dna_bio "" bio

# Binary 2-deletion hypergraph solver: <n> <seconds> [threads=24] [out_dir=results_hyper] [seed_dir=""]
./bin/solver_s2_hyper 17 120 24 results_hyper

# Orbit-symmetrized integer dual LP certifier + export certificates/:
#   <mode: binary_s3|dna_s2|dna_bio_s2> <n_min> <n_max> <steps> <threads> [out_json] [cert_dir]
./bin/certify_ub binary_s3 14 20 1500 24 results/binary_s3_dual_ub.json certificates
./bin/certify_ub dna_s2 4 9 2000 24 results/dna_dual_ub.json certificates
./bin/certify_ub dna_bio_s2 4 9 2000 24 results/dna_bio_dual_ub.json certificates
```

### Run 20-Seed Ablation & Regenerate Figures

```bash
# Execute 160-run 20-seed cold-start component ablation (n=17,18; full, no_sym, no_xover, no_lns)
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
│   ├── certify_ub.cpp         # Orbit-symmetrized dual LP optimizer & exact integer certificate exporter
│   └── verify_dual_cert.cpp   # Solver-independent zero-float C++ exact-integer certificate verifier
├── certificates/              # 19 exact integer dual certificates (.json and .json.gz)
├── codebooks/
│   ├── binary_s3/             # Verified D_2(n, 3) codebooks for n = 8..20
│   ├── dna_s2/                # Verified D_4(n, 2) codebooks for n = 4..9
│   ├── dna_bio_s2/            # Verified D_4^bio(n, 2) codebooks for n = 4..9 (l_max <= 2, balanced GC)
│   └── binary_s2/             # Verified D_2(n, 2) codebooks for n = 15..18
├── experiments/
│   └── frontier_provenance.json # Exact binaries, flags, seeds, thread counts, & Peak RSS provenance
├── scripts/
│   ├── verify_del.py          # Standalone exhaustive deletion-ball, constraint, & DP-LCS codebook verifier
│   ├── verify_dual_cert.py    # Pure-Python arbitrary-precision integer dual certificate verifier
│   ├── verify_all.sh          # Master verification suite across all 29 codebooks & 19 certificates
│   ├── compute_ub.py          # Reference Python dual LP script (superseded at scale by src/certify_ub.cpp)
│   ├── run_ablation.py        # 20-seed controlled cold-start ablation harness (160 verified runs)
│   └── analyze_and_plot.py    # Codebook structural analyzer & publication figure generator
├── results/
│   ├── ablation_summary.json  # Logged 160-run 20-seed ablation metrics and anytime traces
│   ├── binary_s3_dual_ub.json # Integer certified dual bounds for D_2(14..20, 3)
│   ├── dna_dual_ub.json       # Integer certified dual bounds for D_4(4..9, 2)
│   ├── dna_bio_dual_ub.json   # Integer certified dual bounds for D_4^bio(4..9, 2)
│   ├── codebook_stats.json    # Volume coverage, symmetry, run-length, and GC metrics
│   └── figures/               # Vector PDF and 300-DPI PNG benchmark plots
├── CMakeLists.txt
├── CITATION.cff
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
  version = {1.0.1},
  url     = {https://github.com/nanfengking/hyperdel-codes}
}
```

## License & Contact

Released under the [MIT License](LICENSE).

For correspondence regarding algorithms, codebooks, or independent verification, contact Zhenting Jin (College of Electronic Science and Engineering and College of Integrated Circuits, Jilin University) at `jinzt1924@mails.jlu.edu.cn` or `jlu2233jin@gmail.com`.
