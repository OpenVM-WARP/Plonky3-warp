#!/usr/bin/env bash
set -euo pipefail

K="${P3_RECURSIVE_COMPARE_K:-${P3_WARP_SUMCHECK_K:-12}}"
N="${P3_RECURSIVE_COMPARE_N:-${P3_WARP_SUMCHECK_N:-36}}"
ITERS="${P3_RECURSIVE_COMPARE_ITERS:-${P3_WHIR_RECURSIVE_COMPARE_ITERS:-1}}"
WARMUP="${P3_RECURSIVE_COMPARE_WARMUP:-${P3_WHIR_RECURSIVE_COMPARE_WARMUP:-0}}"
OUT_DIR="${P3_RECURSIVE_COMPARE_OUT_DIR:-warp/target/bench-json/recursive-whir-fri}"

FRI_LOG_BLOWUP="${P3_FRI_RECURSIVE_LOG_BLOWUP:-2}"
FRI_MAX_LOG_ARITY="${P3_FRI_RECURSIVE_MAX_LOG_ARITY:-2}"
FRI_LOG_FINAL_POLY_LEN="${P3_FRI_RECURSIVE_LOG_FINAL_POLY_LEN:-6}"
FRI_QUERY_POW_BITS="${P3_FRI_RECURSIVE_QUERY_POW_BITS:-15}"
FRI_SECURITY="${P3_FRI_RECURSIVE_SECURITY:-124}"

mkdir -p "$OUT_DIR"

echo "== Recursive WHIR vs recursive FRI workload comparison =="
echo "k=$K N=$N iters=$ITERS warmup=$WARMUP"
echo "logs: $OUT_DIR"
echo

echo "== WHIR recursive lane =="
P3_WHIR_RECURSIVE_ONLY=1 \
P3_WHIR_SOUNDNESS="${P3_WHIR_SOUNDNESS:-ld}" \
P3_WHIR_REQUIRE_FULL_SOUNDNESS="${P3_WHIR_REQUIRE_FULL_SOUNDNESS:-1}" \
P3_WHIR_RECURSIVE_COMPARE_ITERS="$ITERS" \
P3_WHIR_RECURSIVE_COMPARE_WARMUP="$WARMUP" \
P3_WARP_SUMCHECK_K="$K" \
P3_WARP_SUMCHECK_N="$N" \
cargo bench -p p3-warp --features recursive-parallel --bench sumcheck \
  2>&1 | tee "$OUT_DIR/recursive-whir.log"

echo
echo "== FRI recursive lane =="
(
  cd ../Plonky3-recursion
  cargo run --release -p p3-recursion \
    --features p3-circuit-prover/parallel \
    --example recursive_whir_workload -- \
    --k "$K" \
    --n "$N" \
    --iters "$ITERS" \
    --warmup "$WARMUP" \
    --log-blowup "$FRI_LOG_BLOWUP" \
    --max-log-arity "$FRI_MAX_LOG_ARITY" \
    --log-final-poly-len "$FRI_LOG_FINAL_POLY_LEN" \
    --query-pow-bits "$FRI_QUERY_POW_BITS" \
    --security-level "$FRI_SECURITY"
) 2>&1 | tee "$OUT_DIR/recursive-fri.log"

echo
echo "== Done =="
echo "WHIR log: $OUT_DIR/recursive-whir.log"
echo "FRI log:  $OUT_DIR/recursive-fri.log"
