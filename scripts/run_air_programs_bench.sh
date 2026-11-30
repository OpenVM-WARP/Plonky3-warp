#!/usr/bin/env bash
# Compare independent WHIR, terminal WARP, and (optionally) upstream recursive
# WHIR on N instances of the same AIR. Run on an idle machine: lanes are sequential.
#
# Environment:
#   OUT_DIR        JSONL directory (default: target/bench-json/air-programs)
#   UPSTREAM_DIR   Plonky3-recursion checkout with the air_aggregation example
#   HEIGHTS        comma-separated program:log_height pairs
#   N_LIST         comma-separated instance counts, each ARITY + q*(ARITY-1)
#   ARITY          WARP fan-in (default: 8)
#   SECURITY       WHIR security target in bits (default: 32)
#   ITERS, WARMUP  native measured and warmup iterations (defaults: 5, 1)
#   REC_SAMPLES    recursive measured iterations (default: 3)
#   THREADS        Rayon threads (default: number of cores)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/target/bench-json/air-programs}"
HEIGHTS="${HEIGHTS:-boolean:12,boolean:16,fibonacci:12,poseidon2:10,keccak:5,keccak:8}"
N_LIST="${N_LIST:-8,15,22,29,36,43,50,57,64}"
ARITY="${ARITY:-8}"
SECURITY="${SECURITY:-32}"
ITERS="${ITERS:-5}"
WARMUP="${WARMUP:-1}"
REC_SAMPLES="${REC_SAMPLES:-3}"
THREADS="${THREADS:-$(nproc)}"
PROGRAMS="${P3_AIR_BENCH_PROGRAMS-boolean,fibonacci,poseidon2,keccak}"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
NATIVE_JSON="$OUT_DIR/native-lanes.jsonl"
REC_JSON="$OUT_DIR/recursive-upstream.jsonl"

export RUSTFLAGS="-Ctarget-cpu=native"
export CARGO_PROFILE_BENCH_LTO=thin
export CARGO_TARGET_DIR="$ROOT/target/native"

echo "== native lanes (independent WHIR, WARP) -> $NATIVE_JSON"
(
  cd "$ROOT"
  P3_AIR_BENCH_PROGRAMS="$PROGRAMS" \
  P3_AIR_BENCH_HEIGHTS="$HEIGHTS" \
  P3_AIR_BENCH_N="$N_LIST" \
  P3_AIR_BENCH_JSON="$NATIVE_JSON" \
  P3_AIR_BENCH_ITERS="$ITERS" \
  P3_AIR_BENCH_WARMUP="$WARMUP" \
  P3_WARP_ARITY="$ARITY" \
  P3_WHIR_SECURITY_LEVEL="$SECURITY" \
  RAYON_NUM_THREADS="$THREADS" \
  cargo bench --locked -p p3-warp --features recursive-parallel --bench air_programs
)

if [[ -z "${UPSTREAM_DIR:-}" ]]; then
  echo "UPSTREAM_DIR unset: recursive lane skipped"
  exit 0
fi

echo "== recursive lane (upstream Plonky3-recursion, WHIR PCS) -> $REC_JSON"
(
  cd "$UPSTREAM_DIR"
  export CARGO_TARGET_DIR="$PWD/target/native"
  cargo build --locked --profile optimized -p p3-recursion --features parallel \
    --example air_aggregation
  BIN="$CARGO_TARGET_DIR/optimized/examples/air_aggregation"
  IFS=',' read -ra POINTS <<<"${HEIGHTS//[[:space:]]/}"
  IFS=',' read -ra NS <<<"${N_LIST//[[:space:]]/}"
  SELECTED=",${PROGRAMS//[[:space:]]/},"
  for point in "${POINTS[@]}"; do
    program="${point%:*}"
    [[ "$SELECTED" == *",$program,"* ]] || continue
    h="${point#*:}"
    for n in "${NS[@]}"; do
      (( 10#$n >= 10#$ARITY && (10#$n - 10#$ARITY) % (10#$ARITY - 1) == 0 )) || continue
      "$BIN" --air "$program" --log-height "$h" --num-proofs "$n" --aggregation-arity "$n" \
        --security-level "$SECURITY" --samples "$REC_SAMPLES" --threads "$THREADS" \
        --json "$REC_JSON" >/dev/null || echo "FAILED $program $h $n"
    done
  done
)
