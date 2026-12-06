#!/usr/bin/env python3
"""Analyze all verified codebooks in hyperdel-codes/ and generate benchmark figures.

Computes structural statistics (deletion ball sizes, packing density, Hamming weight
distribution, complement/reversal symmetry fractions, max homopolymer run length)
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
    for subdir in ("binary_s3", "dna_s2", "binary_s2"):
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
                # Z2 involution S^2: A<->G (0<->2), C<->T (1<->3)
                z2_map = str.maketrans("ACGT", "GTAC")
                z2_paired = sum(1 for w in words if w.translate(z2_map) in wset)
                rec["z2_paired_words"] = z2_paired
                rec["z2_paired_pct"] = round(100.0 * z2_paired / len(words), 2)
                # Z4 cyclic shift S^1: A->C->G->T->A
                s1_map = str.maketrans("ACGT", "CGTA")
                z4_closed = sum(1 for w in words if w.translate(s1_map) in wset)
                rec["z4_closed_words"] = z4_closed
                rec["z4_closed_pct"] = round(100.0 * z4_closed / len(words), 2)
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
                f"({r['packing_pct']}%) z2_paired={r['z2_paired_words']}/{r['size']} "
                f"({r['z2_paired_pct']}%) z4_closed={r['z4_closed_words']}/{r['size']} ({r['z4_closed_pct']}%)"
            )
    return records


def make_figures(stats_records):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig_dir = ROOT_DIR / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: (a) D_2(n,3) lower-bound comparison; (b) Edges vs Memory
    # ------------------------------------------------------------------
    ns = np.array([14, 15, 16, 17, 18, 19])
    stat_by_n = {r["n"]: r for r in stats_records if r["category"] == "binary_s3"}
    ours = np.array([stat_by_n[int(n)]["size"] for n in ns])

    ns_pub = np.array([14, 15, 16, 17, 18])
    explicit_26 = np.array([8, 9, 11, 15, 16])
    fun_s3 = np.array([20, 25, 37, 53, 78])
    fun_best = np.array([20, 28, 39, 57, 81])
    onlinemis_x = np.array([14, 15, 16, 17])
    onlinemis_y = np.array([22, 30, 42, 60])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.17, wspace=0.27)

    ax1.plot(ns_pub, explicit_26, "s--", color="#7f8c8d", lw=1.2, ms=4.0, label="Explicit [Helberg/26]")
    ax1.plot(ns_pub, fun_s3, "^--", color="#e67e22", lw=1.3, ms=4.3, label="FunSearch ($s=3$)")
    ax1.plot(ns_pub, fun_best, "d:", color="#d35400", lw=1.4, ms=4.3, label="FunSearch (best)")
    ax1.plot(onlinemis_x, onlinemis_y, "o-.", color="#2980b9", lw=1.4, ms=4.6, label="OnlineMIS (48h)")
    ax1.plot(ns, ours, "o-", color="#c0392b", lw=2.1, ms=5.6, zorder=5, label="HyperDel (Ours)")

    ax1.annotate("OnlineMIS\n>48h t/o @18", xy=(17, 60), xytext=(15.35, 73),
                 fontsize=6.6, color="#2471a3",
                 arrowprops=dict(arrowstyle="->", color="#2471a3", lw=0.8))

    for n_val, y_val in zip(ns, ours):
        dy = 3.8
        dx = -0.15 if n_val == 19 else 0.0
        ax1.text(n_val + dx, y_val + dy, str(y_val), ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color="#922b21")

    ax1.set_title("(a) Binary 3-Deletion Code Sizes $D_2(n, 3)$")
    ax1.set_xlabel("Block length $n$")
    ax1.set_ylabel("Verified codebook size $|C|$")
    ax1.set_xticks(ns)
    ax1.set_ylim(0, 142)
    ax1.grid(True, linestyle=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd")

    # Panel (b): Graph scale |E| vs Memory
    edges = np.array([49323673, 156457518, 484191170, 1464031621, 4331830631, 12561952625], dtype=float)
    csr_edge_gib = (8.0 * edges) / (1024.0 ** 3)
    super_cnt = np.array([1 + n + n * (n - 1) // 2 + n * (n - 1) * (n - 2) // 6 for n in ns], dtype=float)
    num_y = np.array([2 ** (n - 3) for n in ns], dtype=float)
    hyper_idx_gib = (6.0 * num_y * super_cnt) / (1024.0 ** 3)

    ax2.loglog(edges, csr_edge_gib, "s--", color="#2c3e50", lw=1.5, ms=4.3,
               label=r"Explicit CSR edges only ($8|E|$ B)")
    ax2.loglog(edges, hyper_idx_gib, "o-", color="#16a085", lw=1.8, ms=4.6,
               label=r"Implicit Hypergraph index ($6|Y|c_s$ B)")

    meas_e = np.array([4331830631.0, 12561952625.0])
    meas_rss_gib = np.array([865336.0 / (1024.0 ** 2), 1719644.0 / (1024.0 ** 2)])
    ax2.scatter(meas_e, meas_rss_gib, marker="*", s=95, color="#c0392b", zorder=6,
                label="Measured Peak RSS (n=18, 19)")

    ax2.axhline(1024.0, color="#8e44ad", linestyle=":", lw=1.1)
    ax2.text(5.2e7, 1220.0, "1 TB ILP limit (OOM at n=17)", fontsize=6.6, color="#7d3c98")
    ax2.axhline(16.0, color="#7f8c8d", linestyle="--", lw=0.9, alpha=0.8)
    ax2.text(5.2e7, 20.0, "16 GiB workstation RAM", fontsize=6.6, color="#555555")

    ax2.annotate("0.83 GiB\n(n=18)", xy=(meas_e[0], meas_rss_gib[0]), xytext=(5.5e8, 0.35),
                 fontsize=6.7, color="#922b21", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.85))
    ax2.annotate("1.64 GiB\n(n=19, 12.56B E)", xy=(meas_e[1], meas_rss_gib[1]), xytext=(1.55e9, 4.2),
                 fontsize=6.7, color="#922b21", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.85))

    ax2.set_title("(b) Hypergraph Compression vs. Explicit Edges")
    ax2.set_xlabel("Conflict graph edge count $|E|$")
    ax2.set_ylabel("Memory footprint (GiB)")
    ax2.set_ylim(0.002, 4500.0)
    ax2.grid(True, which="major", linestyle=":", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#dddddd")

    fig.savefig(fig_dir / "fig1_scaling_comparison.pdf")
    fig.savefig(fig_dir / "fig1_scaling_comparison.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) 12s Ablation; (b) Weight & Symmetry of D_2(18, 3)
    # ------------------------------------------------------------------
    with open(ROOT_DIR / "results" / "ablation_summary.json", "r", encoding="utf-8") as f:
        abl = json.load(f)

    modes = ["full", "no_sym", "no_xover", "no_lns"]
    mode_labels = ["Full", "No Sym", "No Xover", "No LNS"]
    m15 = [abl["aggregates"]["15"][m]["mean_size"] for m in modes]
    s15 = [abl["aggregates"]["15"][m]["std_size"] for m in modes]
    m16 = [abl["aggregates"]["16"][m]["mean_size"] for m in modes]
    s16 = [abl["aggregates"]["16"][m]["std_size"] for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.17, wspace=0.27)

    x = np.arange(len(modes))
    width = 0.34
    b1 = ax1.bar(x - width / 2, m15, width, yerr=s15, capsize=3, color="#2980b9", alpha=0.88, label="$n=15$ (12s)")
    b2 = ax1.bar(x + width / 2, m16, width, yerr=s16, capsize=3, color="#c0392b", alpha=0.90, label="$n=16$ (12s)")

    ax1.axhline(30.0, color="#2471a3", linestyle="--", lw=0.9, alpha=0.85, label="OnlineMIS 48h ($n=15$)")
    ax1.axhline(42.0, color="#922b21", linestyle=":", lw=1.0, alpha=0.90, label="OnlineMIS 48h ($n=16$)")

    for rect, val in list(zip(b1, m15)) + list(zip(b2, m16)):
        ax1.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.75,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=6.5, color="#222222")

    ax1.set_title("(a) Cold-Start Component Ablation (3 Seeds, 12s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels)
    ax1.set_ylabel("Mean verified size $|C|$")
    ax1.set_ylim(26, 53.0)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.4, frameon=True, framealpha=0.94, edgecolor="#dddddd")

    # Panel (b): Weight distribution of D_2(18, 3) size=86
    s18 = stat_by_n[18]
    wh = s18["weight_hist"]
    ws = np.arange(0, 19)
    cnts = np.array([wh.get(str(w), 0) for w in ws], dtype=float)
    binom = np.array([math.comb(18, int(w)) / (2 ** 18) * s18["size"] for w in ws])

    ax2.bar(ws, cnts, width=0.72, color="#16a085", alpha=0.85, label="Observed ($|C|=86$)")
    ax2.plot(ws, binom, "o--", color="#2c3e50", lw=1.2, ms=3.0, label="Binomial baseline")

    ax2.text(
        0.025, 0.965,
        f"Comp. pairs: {s18['complement_paired_words']}/{s18['size']} ({s18['complement_paired_pct']:.0f}%)\n"
        f"Vol.: {s18['packing_pct']:.2f}% (avg $|D_3|={s18['avg_ball']:.1f}$)",
        transform=ax2.transAxes, va="top", ha="left", fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9f9", edgecolor="#cccccc")
    )

    ax2.set_title("(b) Hamming Weight Anatomy of $D_2(18, 3)$")
    ax2.set_xlabel("Hamming weight $w(x)$")
    ax2.set_ylabel("Codeword count")
    ax2.set_xticks(np.arange(0, 19, 2))
    ax2.set_ylim(0, 23.2)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=6.2, frameon=True, framealpha=0.94, edgecolor="#dddddd")

    fig.savefig(fig_dir / "fig2_ablation_and_structure.pdf")
    fig.savefig(fig_dir / "fig2_ablation_and_structure.png", dpi=300)
    plt.close(fig)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    stats = analyze_all()
    make_figures(stats)
