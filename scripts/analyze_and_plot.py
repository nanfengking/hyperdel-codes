#!/usr/bin/env python3
"""Analyze all verified codebooks in hyperdel-codes/ and generate benchmark figures.

Computes structural statistics (deletion ball sizes, packing density, Hamming weight
distribution, complement/reversal/WC/Z4 symmetry fractions, homopolymer runs, GC balance)
into results/codebook_stats.json and renders vector PDF + 300 DPI PNG figures into
results/figures/.
"""

import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_codebook(path: Path):
    words = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            words.append(s.split()[0])
    return words


def max_run_length(w: str) -> int:
    if not w:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(w)):
        if w[i] == w[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def complement_word(w: str, q: int) -> str:
    if q == 2:
        return w.translate(str.maketrans("01", "10"))
    return w.translate(str.maketrans("ACGT", "TGCA"))


def ball_sizes(words, n: int, s: int):
    keep_masks = [
        tuple(i for i in range(n) if i not in set(comb))
        for comb in itertools.combinations(range(n), s)
    ]
    sizes = []
    for w in words:
        b = {"".join(w[i] for i in ks) for ks in keep_masks}
        sizes.append(len(b))
    return sizes


def analyze_all():
    records = []
    fname_re = re.compile(r"^D(\d+)_n(\d+)_s(\d+)_size(\d+)\.txt$")
    for subdir in ("binary_s3", "dna_s2", "dna_bio_s2", "binary_s2"):
        d = ROOT_DIR / "codebooks" / subdir
        if not d.exists():
            continue
        for p in sorted(d.glob("D*_n*_s*_size*.txt")):
            m = fname_re.match(p.name)
            if not m:
                continue
            q, n, s, expected_k = map(int, m.groups())
            words = load_codebook(p)
            assert len(words) == expected_k, f"{p}: {len(words)} != {expected_k}"
            wset = set(words)

            bsz = ball_sizes(words, n, s)
            total_vol = sum(bsz)
            subspace = q ** (n - s)
            comp_paired = sum(1 for w in words if complement_word(w, q) in wset and complement_word(w, q) != w)
            rev_paired = sum(1 for w in words if w[::-1] in wset and w[::-1] != w)
            runs = [max_run_length(w) for w in words]

            rec = {
                "category": subdir,
                "file": str(p.relative_to(ROOT_DIR)),
                "q": q,
                "n": n,
                "s": s,
                "size": len(words),
                "total_ds_vol": total_vol,
                "subspace_size": subspace,
                "packing_pct": round(100.0 * total_vol / subspace, 2),
                "min_ball": min(bsz),
                "avg_ball": round(total_vol / len(words), 2),
                "max_ball": max(bsz),
                "complement_paired_words": comp_paired,
                "complement_paired_pct": round(100.0 * comp_paired / len(words), 2),
                "reversal_paired_words": rev_paired,
                "avg_max_run": round(sum(runs) / len(words), 2),
                "global_max_run": max(runs),
            }
            if q == 2:
                wt_hist = Counter(w.count("1") for w in words)
                rec["weight_hist"] = {str(k): wt_hist[k] for k in sorted(wt_hist)}
            else:
                z2_map = str.maketrans("ACGT", "GTAC")
                z2_paired = sum(1 for w in words if w.translate(z2_map) in wset)
                s1_map = str.maketrans("ACGT", "CGTA")
                z4_closed = sum(1 for w in words if w.translate(s1_map) in wset)
                gc_counts = [w.count("C") + w.count("G") for w in words]
                rec["z2_paired_words"] = z2_paired
                rec["z2_paired_pct"] = round(100.0 * z2_paired / len(words), 2)
                rec["z4_closed_words"] = z4_closed
                rec["z4_closed_pct"] = round(100.0 * z4_closed / len(words), 2)
                rec["wc_paired_words"] = comp_paired
                rec["wc_paired_pct"] = round(100.0 * comp_paired / len(words), 2)
                rec["gc_min"] = min(gc_counts)
                rec["gc_max"] = max(gc_counts)
            records.append(rec)

    records.sort(key=lambda r: (r["category"], r["n"]))
    out_json = ROOT_DIR / "results" / "codebook_stats.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"Analyzed {len(records)} codebooks -> {out_json}")
    for r in records:
        if r["category"] == "binary_s3" and r["n"] >= 14:
            print(
                f"  D_2({r['n']},3) size={r['size']} vol={r['total_ds_vol']}/{r['subspace_size']} "
                f"({r['packing_pct']}%) comp_paired={r['complement_paired_words']}/{r['size']} "
                f"({r['complement_paired_pct']}%)"
            )
        elif r["category"] == "dna_s2":
            print(
                f"  D_4({r['n']},2) size={r['size']} vol={r['total_ds_vol']}/{r['subspace_size']} "
                f"({r['packing_pct']}%) z2_paired={r['z2_paired_pct']}% z4={r['z4_closed_pct']}%"
            )
        elif r["category"] == "dna_bio_s2":
            print(
                f"  D_4^bio({r['n']},2) size={r['size']} vol={r['total_ds_vol']}/{r['subspace_size']} "
                f"({r['packing_pct']}%) run<={r['global_max_run']} gc={r['gc_min']}..{r['gc_max']} "
                f"wc={r['wc_paired_pct']}%"
            )
    return records


def load_ub_map(filename: str):
    with open(ROOT_DIR / "results" / filename, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return {int(r["n"]): int(r["certified_ub"]) for r in rows}


def make_figures(stats_records):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.labelsize": 8.3,
        "axes.titlesize": 8.8,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig_dir = ROOT_DIR / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bin_ub = load_ub_map("binary_s3_dual_ub.json")
    dna_ub = load_ub_map("dna_dual_ub.json")
    bio_ub = load_ub_map("dna_bio_dual_ub.json")

    # ------------------------------------------------------------------
    # Figure 1: (a) D_2(n,3) Bounds n=14..20; (b) Edges vs Memory
    # ------------------------------------------------------------------
    ns = np.array([14, 15, 16, 17, 18, 19, 20])
    stat_s3 = {r["n"]: r for r in stats_records if r["category"] == "binary_s3"}
    ours_s3 = np.array([stat_s3[int(n)]["size"] for n in ns])
    ubs_s3 = np.array([bin_ub[int(n)] for n in ns])

    ns_pub = np.array([14, 15, 16, 17, 18])
    explicit_26 = np.array([8, 9, 11, 15, 16])
    fun_best = np.array([20, 28, 39, 57, 81])
    onlinemis_x = np.array([14, 15, 16, 17])
    onlinemis_y = np.array([22, 30, 42, 60])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.875, bottom=0.18, wspace=0.27)

    ax1.semilogy(ns, ubs_s3, "v:", color="#7d3c98", lw=1.4, ms=4.2, label="Certified Dual LP UB")
    ax1.semilogy(ns, ours_s3, "o-", color="#c0392b", lw=2.0, ms=5.2, zorder=5, label="HyperDel LB (Ours)")
    ax1.semilogy(ns_pub, fun_best, "d--", color="#d35400", lw=1.3, ms=4.0, label="FunSearch best (TMLR 2026)")
    ax1.semilogy(onlinemis_x, onlinemis_y, "^-.", color="#2980b9", lw=1.3, ms=4.2, label="OnlineMIS (48h)")
    ax1.semilogy(ns_pub, explicit_26, "s--", color="#7f8c8d", lw=1.1, ms=3.8, label="Explicit baseline")

    for n_val, y_val, ub_val in zip(ns, ours_s3, ubs_s3):
        ax1.text(n_val, y_val * 1.15, str(y_val), ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold", color="#922b21")
        ax1.text(n_val, ub_val * 1.12, str(ub_val), ha="center", va="bottom",
                 fontsize=6.3, color="#6c3483")

    ax1.annotate("OnlineMIS t/o @18\nILP OOM (>1TB) @17", xy=(17, 60), xytext=(17.15, 25.0),
                 fontsize=6.0, color="#2471a3",
                 arrowprops=dict(arrowstyle="->", color="#2471a3", lw=0.75))

    ax1.set_title("(a) Binary 3-Deletion Bounds $D_2(n, 3)$ ($n=14$–$20$)")
    ax1.set_xlabel("Block length $n$")
    ax1.set_ylabel("Code size / Upper bound (log)")
    ax1.set_xticks(ns)
    ax1.set_ylim(5.2, 2400)
    ax1.grid(True, which="major", linestyle=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=5.8)

    # Panel (b): Graph scale |E| vs Memory (up to n=20, 35.76B edges)
    edges = np.array([
        49323673, 156457518, 484191170, 1464031621, 4331830631, 12561952625, 35757202993
    ], dtype=float)
    csr_edge_gib = (8.0 * edges) / (1024.0 ** 3)
    super_cnt = np.array([1 + n + n * (n - 1) // 2 + n * (n - 1) * (n - 2) // 6 for n in ns], dtype=float)
    num_y = np.array([2 ** (n - 3) for n in ns], dtype=float)
    bpi = np.array([6.0 if n <= 19 else 8.0 for n in ns], dtype=float)
    hyper_idx_gib = (bpi * num_y * super_cnt) / (1024.0 ** 3)

    ax2.loglog(edges, csr_edge_gib, "s--", color="#2c3e50", lw=1.45, ms=4.0,
               label=r"Explicit CSR edges only ($8|E|$ B)")
    ax2.loglog(edges, hyper_idx_gib, "o-", color="#16a085", lw=1.7, ms=4.3,
               label=r"Implicit Hypergraph index (6–8 B/inc.)")

    meas_e = np.array([4331830631.0, 12561952625.0, 35757202993.0])
    meas_rss_gib = np.array([
        865336.0 / (1024.0 ** 2),
        1719644.0 / (1024.0 ** 2),
        5988584.0 / (1024.0 ** 2),
    ])
    ax2.scatter(meas_e, meas_rss_gib, marker="*", s=90, color="#c0392b", zorder=6,
                label="Measured Peak RSS (n=18–20)")

    ax2.axhline(1024.0, color="#8e44ad", linestyle=":", lw=1.05)
    ax2.text(5.2e7, 1280.0, "1 TB ILP limit (OOM at n=17)", fontsize=6.2, color="#7d3c98")
    ax2.axhline(15.0, color="#7f8c8d", linestyle="--", lw=0.9, alpha=0.85)
    ax2.text(5.2e7, 19.2, "15 GiB workstation RAM", fontsize=6.2, color="#555555")

    ax2.annotate("0.83 GiB\n(n=18)", xy=(meas_e[0], meas_rss_gib[0]), xytext=(3.0e8, 0.32),
                 fontsize=6.2, color="#922b21", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.8))
    ax2.annotate("1.64 GiB\n(n=19)", xy=(meas_e[1], meas_rss_gib[1]), xytext=(8.5e8, 2.2),
                 fontsize=6.2, color="#922b21", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.8))
    ax2.annotate("5.71 GiB\n(n=20)", xy=(meas_e[2], meas_rss_gib[2]), xytext=(5.5e9, 3.8),
                 fontsize=6.2, color="#922b21", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.8))

    ax2.set_title("(b) Hypergraph Compression vs. Explicit Edges")
    ax2.set_xlabel("Conflict graph edge count $|E|$")
    ax2.set_ylabel("Memory footprint (GiB)")
    ax2.set_ylim(0.002, 5500.0)
    ax2.set_xlim(3.5e7, 6.0e10)
    ax2.grid(True, which="major", linestyle=":", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.1)

    fig.savefig(fig_dir / "fig1_scaling_comparison.pdf")
    fig.savefig(fig_dir / "fig1_scaling_comparison.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) 5-Seed Anytime Convergence n=17; (b) DNA Primal vs Dual
    # ------------------------------------------------------------------
    with open(ROOT_DIR / "results" / "ablation_summary.json", "r", encoding="utf-8") as f:
        abl = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.875, bottom=0.18, wspace=0.27)

    modes = ["full", "no_sym", "no_xover", "no_lns"]
    labels = {
        "full": "HyperDel Full",
        "no_sym": "No Sym ($G=\\{\\mathrm{id}\\}$)",
        "no_xover": "No Crossover",
        "no_lns": "No Deep-LNS",
    }
    colors = {
        "full": "#c0392b",
        "no_sym": "#2980b9",
        "no_xover": "#16a085",
        "no_lns": "#8e44ad",
    }
    styles = {"full": "-", "no_sym": "--", "no_xover": "-.", "no_lns": ":"}
    markers = {"full": "o", "no_sym": "s", "no_xover": "^", "no_lns": "d"}

    agg18 = abl["aggregates"]["18"]
    min_y = 120.0
    max_y = 87.5
    for mode in modes:
        tg = np.array(agg18[mode]["time_grid"], dtype=float)
        gm = np.array(agg18[mode]["grid_mean"], dtype=float)
        gs = np.array(agg18[mode]["grid_std"], dtype=float)
        mask = gm > 0.0
        tg, gm, gs = tg[mask], gm[mask], gs[mask]
        min_y = min(min_y, float(np.min(gm - gs)))
        max_y = max(max_y, float(np.max(gm + gs)))
        ax1.plot(
            tg, gm,
            linestyle=styles[mode], marker=markers[mode], ms=3.5, lw=1.7 if mode == "full" else 1.35,
            color=colors[mode], label=f"{labels[mode]} ({agg18[mode]['mean_size']:.2f})",
            zorder=5 if mode == "full" else 3,
        )
        ax1.fill_between(tg, gm - gs, gm + gs, color=colors[mode], alpha=0.11)

    ax1.axhline(81.0, color="#d35400", linestyle=":", lw=1.2, alpha=0.90, label="FunSearch best (81)")
    ax1.set_title("(a) 20-Seed Convergence at $D_2(18, 3)$ (4.33B E)")
    ax1.set_xlabel("Wall-clock time (s)")
    ax1.set_ylabel("Mean verified size $|C|$")
    ax1.set_xlim(0.0, float(max(agg18["full"]["time_grid"])) + 0.5)
    ax1.set_ylim(min(76.5, math.floor(min_y) - 0.8), max(87.6, max_y + 0.8))
    ax1.grid(True, linestyle=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=5.9)

    # Panel (b): Unconstrained vs Biologically Constrained DNA D_4(n,2) (n=4..9)
    ns_dna = np.array([4, 5, 6, 7, 8, 9])
    stat_dna = {r["n"]: r for r in stats_records if r["category"] == "dna_s2"}
    stat_bio = {r["n"]: r for r in stats_records if r["category"] == "dna_bio_s2"}

    lb_dna = np.array([stat_dna[int(n)]["size"] for n in ns_dna])
    ub_dna = np.array([dna_ub[int(n)] for n in ns_dna])
    lb_bio = np.array([stat_bio[int(n)]["size"] for n in ns_dna])
    ub_bio = np.array([bio_ub[int(n)] for n in ns_dna])

    ax2.semilogy(ns_dna, ub_dna, "v:", color="#2c3e50", lw=1.4, ms=4.2, label="Unconstrained Dual UB")
    ax2.semilogy(ns_dna, lb_dna, "o-", color="#2980b9", lw=1.8, ms=4.8, label="Unconstrained $D_4(n,2)$ LB")
    ax2.semilogy(ns_dna, ub_bio, "^:", color="#922b21", lw=1.3, ms=4.0, label="Bio Dual UB ($\\ell\\leq 2$, GC-bal.)")
    ax2.semilogy(ns_dna, lb_bio, "s-", color="#16a085", lw=1.8, ms=4.5, label="Bio $D_4^{\\mathrm{bio}}(n,2)$ LB")

    # Mark exact optimality points where LB == Dual UB
    opt_x = [4, 4, 5]
    opt_y = [lb_dna[0], lb_bio[0], lb_bio[1]]
    ax2.scatter(opt_x, opt_y, marker="*", s=95, color="#f39c12", edgecolors="#222222", lw=0.6, zorder=7,
                label="Proven Exact ($\\mathrm{LB}=\\mathrm{UB}$)")

    for n_v, y_d, y_b in zip(ns_dna, lb_dna, lb_bio):
        if n_v == 9:
            ax2.text(n_v - 0.16, y_d * 0.96, str(y_d), ha="right", va="top",
                     fontsize=6.2, fontweight="bold", color="#1f618d")
        elif n_v >= 5:
            ax2.text(n_v - 0.24, y_d * 1.12, str(y_d), ha="center", va="bottom",
                     fontsize=6.2, fontweight="bold", color="#1f618d")
        if n_v >= 6:
            ax2.text(n_v + 0.10, y_b * 0.78, str(y_b), ha="center", va="top",
                     fontsize=6.2, fontweight="bold", color="#117a65")

    ax2.set_title("(b) DNA $D_4(n, 2)$: Unconstrained vs. Bio")
    ax2.set_xlabel("DNA strand length $n$")
    ax2.set_ylabel("Code size / Certified Dual UB (log)")
    ax2.set_xticks(ns_dna)
    ax2.set_xlim(3.75, 9.35)
    ax2.set_ylim(2.5, 1300.0)
    ax2.grid(True, which="major", linestyle=":", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=5.8)

    fig.savefig(fig_dir / "fig2_ablation_and_structure.pdf")
    fig.savefig(fig_dir / "fig2_ablation_and_structure.png", dpi=300)
    plt.close(fig)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    stats = analyze_all()
    make_figures(stats)
