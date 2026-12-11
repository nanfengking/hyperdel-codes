#!/usr/bin/env python3
"""
Completely solver-independent, pure-integer dual LP certificate verifier.

Reads integer dual weights a[0..M-1] from JSON (.json or .json.gz), enumerates
every candidate codeword x in X (checking bio constraints independently when
enabled), constructs each exact s-deletion ball D_s(x), and verifies in
arbitrary-precision Python integer arithmetic (zero floats, zero NumPy):
  1. a[y] >= 0 for all y in Sigma_q^{n-s}, len(a) == q^(n-s)
  2. sum_a == sum(a)
  3. min_{x in X} sum_{y in D_s(x)} a[y] == B > 0
  4. D_q(n, s) <= floor(sum_a / B) == certified_ub
"""

import argparse
import gzip
import itertools
import json
import sys
from pathlib import Path


def open_cert(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_valid_bio_digits(digits: list[int], max_run: int) -> bool:
    n = len(digits)
    gc = 0
    run = 0
    prev = -1
    for d in digits:
        if d == 1 or d == 2:
            gc += 1
        if d == prev:
            run += 1
            if run > max_run:
                return False
        else:
            prev = d
            run = 1
    return (n // 2) <= gc <= ((n + 1) // 2)


def verify_certificate(path: Path) -> None:
    cert = open_cert(path)
    q = cert["q"]
    n = cert["n"]
    s = cert["s"]
    bio = bool(cert.get("bio", False))
    max_run = cert.get("max_run")
    if max_run is None:
        max_run = 2
    n_active_expected = cert["N_active"]
    m_expected = cert["M_subseq"]
    b_expected = cert["B"]
    sum_expected = cert["sum_a"]
    ub_expected = cert["certified_ub"]
    a = cert["a"]

    for field_name, val in [
        ("q", q), ("n", n), ("s", s), ("N_active", n_active_expected),
        ("M_subseq", m_expected), ("B", b_expected), ("sum_a", sum_expected),
        ("certified_ub", ub_expected),
    ]:
        if not isinstance(val, int) or isinstance(val, bool):
            raise ValueError(f"{path}: field {field_name} must be exact integer, got {val!r}")

    if q ** (n - s) != m_expected:
        raise ValueError(f"{path}: M_subseq mismatch {m_expected} != {q ** (n - s)}")
    if not isinstance(a, list) or len(a) != m_expected:
        raise ValueError(f"{path}: length of 'a' ({len(a) if isinstance(a, list) else 'non-list'}) != {m_expected}")

    sum_a = 0
    for idx, val in enumerate(a):
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ValueError(f"{path}: a[{idx}]={val!r} is not a non-negative integer")
        sum_a += val

    if sum_a != sum_expected:
        raise ValueError(f"{path}: sum_a mismatch {sum_a} != {sum_expected}")
    if b_expected <= 0:
        raise ValueError(f"{path}: B must be > 0, got {b_expected}")
    if sum_a // b_expected != ub_expected:
        raise ValueError(f"{path}: floor(sum_a / B) = {sum_a // b_expected} != certified_ub {ub_expected}")

    del_combs = [frozenset(c) for c in itertools.combinations(range(n), s)]
    kept_positions = [[k for k in range(n) if k not in comb] for comb in del_combs]

    total_words = q ** n
    active_count = 0
    min_ball = None

    for x in range(total_words):
        tmp = x
        digits_rev = [0] * n
        for pos in range(n - 1, -1, -1):
            tmp, rem = divmod(tmp, q)
            digits_rev[pos] = rem

        if bio:
            if q != 4:
                raise ValueError(f"{path}: bio mode requires q=4, got q={q}")
            if not is_valid_bio_digits(digits_rev, max_run):
                continue

        active_count += 1
        subseqs = set()
        for kp in kept_positions:
            y = 0
            for idx in kp:
                y = y * q + digits_rev[idx]
            subseqs.add(y)

        ball_sum = 0
        for y in subseqs:
            ball_sum += a[y]

        if min_ball is None or ball_sum < min_ball:
            min_ball = ball_sum

    if active_count != n_active_expected:
        raise ValueError(f"{path}: active_count {active_count} != N_active {n_active_expected}")
    if min_ball != b_expected:
        raise ValueError(f"{path}: min_ball {min_ball} != B {b_expected}")
    if sum_a // min_ball != ub_expected:
        raise ValueError(f"{path}: floor(sum_a / min_ball) != {ub_expected}")

    print(
        f"CERT VERIFIED OK (PY EXACT INT): {path.name} q={q} n={n} s={s} bio={bio} "
        f"N={active_count} M={m_expected} sum_a={sum_a} B={min_ball} UB={ub_expected}"
    )


def main():
    parser = argparse.ArgumentParser(description="Independent pure-integer dual LP certificate verifier.")
    parser.add_argument("cert_files", nargs="+", type=Path, help="Certificate .json or .json.gz files")
    args = parser.parse_args()
    for p in args.cert_files:
        try:
            verify_certificate(p)
        except Exception as exc:
            print(f"CERTIFICATION VERIFICATION FAILED: {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
