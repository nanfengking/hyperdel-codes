#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERIFIER="$ROOT_DIR/scripts/verify_del.py"

count=0
verify_dir() {
    local dir="$1"
    shift
    if [[ ! -d "$dir" ]]; then
        return 0
    fi
    shopt -s nullglob
    local files=("$dir"/D*_n*_s*_size*.txt)
    shopt -u nullglob
    for f in "${files[@]}"; do
        local base
        base="$(basename "$f")"
        if [[ "$base" =~ ^D([0-9]+)_n([0-9]+)_s([0-9]+)_size([0-9]+)\.txt$ ]]; then
            local q="${BASH_REMATCH[1]}"
            local n="${BASH_REMATCH[2]}"
            local s="${BASH_REMATCH[3]}"
            local expected_sz="${BASH_REMATCH[4]}"
            local out
            out="$(python3 "$VERIFIER" "$q" "$n" "$s" "$f" "$@")"
            echo "$out"
            if [[ "$out" != *"size=${expected_sz} "* ]] || [[ "$out" != *"VERIFIED OK"* ]]; then
                echo "ERROR: verification mismatch for $f" >&2
                exit 1
            fi
            count=$((count + 1))
        else
            echo "WARNING: skipping unrecognized filename $f" >&2
        fi
    done
}

echo "=== Verifying Binary 3-Deletion Codebooks D_2(n, 3) ==="
verify_dir "$ROOT_DIR/codebooks/binary_s3"
echo "=== Verifying Quaternary DNA 2-Deletion Codebooks D_4(n, 2) ==="
verify_dir "$ROOT_DIR/codebooks/dna_s2"
echo "=== Verifying Biologically Constrained DNA 2-Deletion Codebooks D_4^bio(n, 2) ==="
verify_dir "$ROOT_DIR/codebooks/dna_bio_s2" --max-run 2 --gc-balanced
echo "=== Verifying Binary 2-Deletion Codebooks D_2(n, 2) ==="
verify_dir "$ROOT_DIR/codebooks/binary_s2"

if [[ "$count" -eq 0 ]]; then
    echo "ERROR: no codebooks found to verify!" >&2
    exit 1
fi
echo "ALL $count CODEBOOKS PASSED INDEPENDENT VERIFICATION!"
