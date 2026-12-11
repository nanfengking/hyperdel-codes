#!/usr/bin/env python3
"""Independent verifier for q-ary s-deletion-correcting codes D_q(n, s).

Checks:
1. Non-empty codebook, uniform word length n, valid alphabet for q in {2, 4},
   and strictly distinct codewords.
2. Exact s-deletion ball disjointness via itertools.combinations(range(n), s)
   over all length-(n-s) subsequences, plus total packing volume.
3. Exact pairwise O(n^2) DP LCS <= n - s - 1 for every unordered pair (u, v).
4. Optional biological synthesis checks for DNA codes:
   --max-run <L>   : maximum homopolymer run length <= L
   --gc-balanced   : balanced GC count in [floor(n/2), ceil(n/2)]

Usage:
  python3 verify_del.py <q> <n> <s> <codebook_file> [--max-run L] [--gc-balanced]
"""

import argparse
import itertools
import sys


def normalize_word(raw: str, q: int, n: int, line_no: int) -> str:
    w = raw.strip()
    if len(w) != n:
        raise ValueError(f"Line {line_no}: expected length {n}, got {len(w)} ({w!r})")
    if q == 2:
        if any(c not in ("0", "1") for c in w):
            raise ValueError(f"Line {line_no}: invalid binary character in {w!r}")
        return w
    if q == 4:
        up = w.upper()
        if all(c in ("A", "C", "G", "T") for c in up):
            return up
        if all(c in ("0", "1", "2", "3") for c in up):
            trans = str.maketrans("0123", "ACGT")
            return up.translate(trans)
        raise ValueError(f"Line {line_no}: invalid 4-ary character in {w!r}")
    raise ValueError(f"Unsupported alphabet size q={q}; expected 2 or 4")


def dp_lcs(a: str, b: str) -> int:
    """Exact O(n^2) dynamic-programming Longest Common Subsequence length."""
    n = len(a)
    m = len(b)
    prev = [0] * (m + 1)
    for i in range(n):
        ai = a[i]
        curr = [0] * (m + 1)
        for j in range(m):
            if ai == b[j]:
                curr[j + 1] = prev[j] + 1
            else:
                v1 = prev[j + 1]
                v2 = curr[j]
                curr[j + 1] = v1 if v1 >= v2 else v2
        prev = curr
    return prev[m]


def max_homopolymer_run(w: str) -> int:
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


def verify(q: int, n: int, s: int, path: str, max_run=None, gc_balanced: bool = False) -> None:
    if q not in (2, 4):
        raise ValueError(f"q must be 2 or 4, got {q}")
    if s < 1 or s >= n:
        raise ValueError(f"Need 1 <= s < n, got n={n}, s={s}")
    if gc_balanced and q != 4:
        raise ValueError("--gc-balanced requires q=4 DNA alphabet")

    words = []
    seen_words = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tok = stripped.split()[0]
            w = normalize_word(tok, q, n, line_no)
            if w in seen_words:
                raise AssertionError(
                    f"Duplicate codeword {w} at line {line_no} (first at line {seen_words[w]})"
                )
            seen_words[w] = line_no
            words.append(w)

    if not words:
        raise AssertionError(f"Empty codebook in {path}")

    # Optional biological synthesis constraints
    obs_max_run = 0
    gc_min = n
    gc_max = 0
    lo_gc = n // 2
    hi_gc = (n + 1) // 2
    for idx, w in enumerate(words):
        mr = max_homopolymer_run(w)
        if mr > obs_max_run:
            obs_max_run = mr
        if max_run is not None and mr > max_run:
            raise AssertionError(
                f"Homopolymer run violation: word[{idx}]={w} has max_run={mr} > {max_run}"
            )
        if gc_balanced:
            gc = w.count("C") + w.count("G")
            if gc < gc_min:
                gc_min = gc
            if gc > gc_max:
                gc_max = gc
            if gc < lo_gc or gc > hi_gc:
                raise AssertionError(
                    f"GC balance violation: word[{idx}]={w} has GC={gc} not in [{lo_gc}, {hi_gc}]"
                )

    # 1. Exact s-deletion ball disjointness
    sub_owner = {}
    total_vol = 0
    keep_masks = []
    for del_pos in itertools.combinations(range(n), s):
        del_set = set(del_pos)
        keep_masks.append(tuple(i for i in range(n) if i not in del_set))

    for idx, w in enumerate(words):
        ball = set()
        for keeps in keep_masks:
            sub = "".join(w[i] for i in keeps)
            ball.add(sub)
        total_vol += len(ball)
        for sub in ball:
            if sub in sub_owner:
                other = sub_owner[sub]
                raise AssertionError(
                    f"Deletion-ball collision on {sub!r} between word[{other}]={words[other]} "
                    f"and word[{idx}]={w}"
                )
            sub_owner[sub] = idx

    # 2. Exact pairwise O(n^2) DP LCS check
    max_allowed_lcs = n - s - 1
    max_observed_lcs = 0
    k = len(words)
    for i in range(k):
        wi = words[i]
        for j in range(i + 1, k):
            l = dp_lcs(wi, words[j])
            if l > max_observed_lcs:
                max_observed_lcs = l
            if l > max_allowed_lcs:
                raise AssertionError(
                    f"LCS violation: word[{i}]={wi}, word[{j}]={words[j]} have "
                    f"LCS={l} > {max_allowed_lcs}"
                )

    total_subspace = (q ** (n - s))
    min_del_dist = 2 * (n - max_observed_lcs) if k > 1 else 2 * n
    bio_info = ""
    if max_run is not None:
        bio_info += f" max_run={obs_max_run}<={max_run}"
    if gc_balanced:
        bio_info += f" gc={gc_min}..{gc_max}"
    print(
        f"q={q} n={n} s={s} size={k} total_ds_vol={total_vol}/{total_subspace} "
        f"({100.0 * total_vol / total_subspace:.2f}%) max_lcs={max_observed_lcs}<={max_allowed_lcs} "
        f"min_edit_dist={min_del_dist}{bio_info} VERIFIED OK"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent verifier for q-ary s-deletion codes.")
    parser.add_argument("q", type=int, help="Alphabet size (2 or 4)")
    parser.add_argument("n", type=int, help="Block length n")
    parser.add_argument("s", type=int, help="Deletion count s")
    parser.add_argument("codebook_file", help="Path to codebook file")
    parser.add_argument("--max-run", type=int, default=None, help="Enforce max homopolymer run length <= L")
    parser.add_argument("--gc-balanced", action="store_true", help="Enforce balanced GC count in [floor(n/2), ceil(n/2)]")
    args = parser.parse_args()
    verify(args.q, args.n, args.s, args.codebook_file, max_run=args.max_run, gc_balanced=args.gc_balanced)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
