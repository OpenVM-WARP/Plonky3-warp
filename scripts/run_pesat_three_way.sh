#!/usr/bin/env bash
# Three-way Boolean-PESAT benchmark: independent WHIR proofs, WARP accumulation
# with one terminal WHIR proof, and recursive aggregation with upstream
# Plonky3-recursion over a WHIR PCS. All lanes prove Booleanity of N committed
# vectors of length 2^k over KoalaBear.
#
# The first two lanes run from this repository (`warp/benches/sumcheck.rs`,
# mode P3_WARP_PESAT_COMPARE). The recursive lane runs from a checkout of
# https://github.com/Plonky3/Plonky3-recursion that contains
# `recursion/examples/boolean_aggregation.rs`; pass its path in UPSTREAM_DIR.
# Lanes run one after the other so that they do not share cores.
#
# Environment:
#   OUT_DIR        output directory for JSONL rows (default: target/bench-json/pesat)
#   UPSTREAM_DIR   Plonky3-recursion checkout (recursive lane skipped if unset)
#   K_LIST         comma-separated log sizes (default: 8,12,16)
#   N_LIST         comma-separated instance counts (default: 8,15,22,29,36,43,50,57,64)
#   ARITY          WARP fan-in (default: 8)
#   SECURITY       WHIR security level in bits (default: 32)
#   ITERS, WARMUP  samples for the two native lanes (default: 5, 1)
#   REC_SAMPLES    samples for the recursive lane (default: 3)
#   THREADS        Rayon threads (default: number of cores)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/target/bench-json/pesat}"
K_LIST="${K_LIST:-8,12,16}"
N_LIST="${N_LIST:-8,15,22,29,36,43,50,57,64}"
ARITY="${ARITY:-8}"
SECURITY="${SECURITY:-32}"
ITERS="${ITERS:-5}"
WARMUP="${WARMUP:-1}"
REC_SAMPLES="${REC_SAMPLES:-3}"
THREADS="${THREADS:-$(nproc)}"

mkdir -p "$OUT_DIR"
NATIVE_JSON="$OUT_DIR/native-lanes.jsonl"
REC_JSON="$OUT_DIR/recursive-upstream.jsonl"

# Same code generation settings as the upstream `optimized` profile.
export RUSTFLAGS="-Ctarget-cpu=native"
export CARGO_PROFILE_BENCH_LTO=thin

echo "== native lanes (independent WHIR, WARP) -> $NATIVE_JSON"
(
  cd "$ROOT"
  CARGO_TARGET_DIR="$ROOT/target/native" \
  P3_WARP_PESAT_COMPARE=1 \
  P3_WARP_PESAT_JSON="$NATIVE_JSON" \
  P3_WARP_SUMCHECK_K="$K_LIST" \
  P3_WARP_SUMCHECK_N="$N_LIST" \
  P3_WARP_ARITY="$ARITY" \
  P3_WHIR_SECURITY_LEVEL="$SECURITY" \
  P3_WARP_WHIR_ROOT_COMPARE_ITERS="$ITERS" \
  P3_WARP_WHIR_ROOT_COMPARE_WARMUP="$WARMUP" \
  RAYON_NUM_THREADS="$THREADS" \
  cargo bench --locked -p p3-warp --features recursive-parallel --bench sumcheck
)

if [[ -z "${UPSTREAM_DIR:-}" ]]; then
  echo "UPSTREAM_DIR unset: recursive lane skipped"
  exit 0
fi

echo "== recursive lane (upstream Plonky3-recursion, WHIR PCS) -> $REC_JSON"
(
  cd "$UPSTREAM_DIR"
  CARGO_TARGET_DIR="$UPSTREAM_DIR/target/native" \
  cargo build --locked --profile optimized -p p3-recursion --features parallel \
    --example boolean_aggregation
  BIN="$UPSTREAM_DIR/target/native/optimized/examples/boolean_aggregation"
  IFS=',' read -ra KS <<<"$K_LIST"
  IFS=',' read -ra NS <<<"$N_LIST"
  for k in "${KS[@]}"; do
    for n in "${NS[@]}"; do
      # One recursion layer verifying all N inner proofs: the final verifier
      # key then pins the Boolean AIR, k and N.
      "$BIN" --log-size "$k" --num-proofs "$n" --aggregation-arity "$n" \
        --security-level "$SECURITY" --samples "$REC_SAMPLES" --threads "$THREADS" \
        --json "$REC_JSON" >/dev/null || echo "FAILED k=$k n=$n"
    done
  done
)
