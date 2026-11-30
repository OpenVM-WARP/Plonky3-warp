# WARP + WHIR benchmark data — 2026-11-29

Machine: AMD Ryzen 9 7945HX3D, 16 cores, 62 GB RAM. Toolchain on the benchmark machine: `rustc 1.96.0 (ac68faa20 2026-05-25)`. Builds use `RUSTFLAGS="-Ctarget-cpu=native"`, `CARGO_PROFILE_BENCH_LTO=thin` and `--locked`. Native runs use `target/native` in this fork; the upstream examples use `target/native` in their own checkout and upstream's `optimized` profile. Lanes/commands run sequentially, with 16 Rayon threads. There are no deployment-security claims for these 32-bit parameters.

`boolean/` contains the Boolean PESAT grid and its three-way summary. `air-programs/` contains the AIR grid, its summary, and the rendered measurements and relation metadata. The last occurrence of a native `(program, log_height, n, lane)` wins: the four Boolean AIR height-12 points were rerun, and both the earlier and replacement rows are preserved. `arity/` contains the two native comparison exports from a separate arity sweep; filter to the WARP lanes for arity-specific rows.

## Commands

Run from the fork root. `UPSTREAM_DIR` is an absolute path to [Plonky3-recursion](https://github.com/Plonky3/Plonky3-recursion) at `3a69ba6`, with [both example drivers](../../../scripts/plonky3-recursion/) copied into its `recursion/examples/`. Use fresh output directories because the drivers append JSONL.

```sh
export UPSTREAM_DIR="$(cd ../Plonky3-recursion-whir && pwd)"

OUT_DIR="$PWD/target/bench-json/pesat-repro" K_LIST=8,12,16 \
  N_LIST=8,15,22,29,36,43,50,57,64 ARITY=8 SECURITY=32 \
  ITERS=15 WARMUP=2 REC_SAMPLES=3 THREADS=16 \
  bash scripts/run_pesat_three_way.sh

OUT_DIR="$PWD/target/bench-json/air-repro" \
  HEIGHTS=boolean:12,boolean:16,fibonacci:12,fibonacci:16,poseidon2:10,poseidon2:12,keccak:5,keccak:8 \
  N_LIST=8,22,36,64 ARITY=8 SECURITY=32 ITERS=5 WARMUP=1 REC_SAMPLES=3 THREADS=16 \
  bash scripts/run_air_programs_bench.sh
```

For the replacement Boolean AIR rows, repeat the AIR runner with `UPSTREAM_DIR=` and `HEIGHTS=boolean:12` and the same other settings and output directory. For the five AIR points that exceed upstream WHIR's one-layer domain capacity, append the two-layer runs (fan-in 16):

```sh
out="$PWD/target/bench-json/air-repro/recursive-upstream.jsonl"
for point in 'poseidon2 12 64' 'keccak 5 36' 'keccak 5 64' 'keccak 8 36' 'keccak 8 64'; do
  set -- $point
  "$UPSTREAM_DIR/target/native/optimized/examples/air_aggregation" \
    --air "$1" --log-height "$2" --num-proofs "$3" --aggregation-arity 16 \
    --security-level 32 --samples 3 --threads 16 --json "$out"
done
```

The arity experiment held `N=64` and the WHIR and WARP query parameters fixed. Both benches require `N = a + q(a - 1)` for a nonnegative integer `q`, so arities 16 and 32 are not valid at `N=64`. Paths below are absolute because Cargo runs the benches from the package directory.

```sh
export RUSTFLAGS="-Ctarget-cpu=native" CARGO_PROFILE_BENCH_LTO=thin
export CARGO_TARGET_DIR="$PWD/target/native" RAYON_NUM_THREADS=16
out="$PWD/target/bench-json/arity-repro"
mkdir -p "$out"
for a in 8 64; do
  P3_WARP_PESAT_COMPARE=1 P3_WARP_PESAT_JSON="$out/boolean-arity.jsonl" \
    P3_WARP_SUMCHECK_K=12,16 P3_WARP_SUMCHECK_N=64 P3_WARP_ARITY="$a" \
    P3_WHIR_SECURITY_LEVEL=32 P3_WARP_WHIR_ROOT_COMPARE_ITERS=5 \
    P3_WARP_WHIR_ROOT_COMPARE_WARMUP=1 \
    cargo bench --locked -p p3-warp --features recursive-parallel --bench sumcheck
done
for a in 8 64; do
  P3_AIR_BENCH_HEIGHTS=fibonacci:16,poseidon2:10,keccak:8 P3_AIR_BENCH_N=64 \
    P3_WARP_ARITY="$a" P3_WHIR_SECURITY_LEVEL=32 P3_AIR_BENCH_ITERS=5 \
    P3_AIR_BENCH_WARMUP=1 P3_AIR_BENCH_JSON="$out/air-arity.jsonl" \
    cargo bench --locked -p p3-warp --features recursive-parallel --bench air_programs
done
```

## JSON field glossary

- `lane`: native independent WHIR (`independent_whir_boolean`, `independent_whir_air`), WARP with a WHIR terminal proof (`warp_terminal`, `warp_terminal_air`), or upstream recursive STARK over WHIR (`recursive_stark_whir_upstream`). The AIR independent STARK lane is recorded in the recursive rows' `base_*` fields, not as a separate JSONL row.
- `n`: input instances. `k`: log₂ Boolean witness length (also log₂ trace height in upstream AIR rows); `log_height`: log₂ AIR height. `trace_width`, `log_width`, `num_constraints`, `num_public_values`, `pesat_degree` and `row_degree` describe the AIR's main width, log₂ padded main width, per-row constraints, public arity, PESAT and row degrees.
- `prove_ns`, `verify_ns`: medians for the whole batch. Other `*_ns` fields are phase timings in nanoseconds. `*_stats_ns`, when present, are min/median/mean/max/standard deviation over measured samples. Phase medians need not sum to the total median. Recursive verification splits into proof decoding (`verify_decode_ns`) and proof verification (`verify_only_ns`); native verification uses in-memory proofs.
- `proof_bytes`: serialized proof payload for the batch (all independent proofs, all WARP steps plus terminal proof, or the final recursive proof). `per_proof_bytes_*`, `base_proof_bytes` and `final_proof_bytes` provide size detail; they are not public statement or verifier-key sizes.
- `arity`, `steps`, `s`, `t`: WARP fan-in, step count, out-of-domain samples and shift-query count per step. `rs_layout` identifies the message layout. `accumulation_prove_ns` and `terminal_prove_ns` split proving; `step_replay_verify_ns` and `terminal_verify_ns` split verification. `step_times_ns` breaks down the accumulation steps. `terminal_root_proof_bytes` counts only the terminal opening proof. Boolean rows also give `steps_bytes`, `terminal_bytes` (including the finalizer reduction), and `final_instance_bytes` (not part of `proof_bytes`).
- `base_prove_ns`, `base_verify_ns`, `base_proof_bytes_total`: independent STARK over WHIR proving, verification and total serialized size for all inner proofs, when recorded. `aggregation_ns` measures recursion beyond base proving; `agg_prepare_ns`, `agg_witness_ns`, `agg_circuit_prove_ns` are recursion phases. `aggregation_self_check_ns_excluded` is separately accounted verification by the prover. `num_layers` and `aggregation_arity` describe the recursive tree. `public_values_handling` records how inner AIR public values enter the recursion circuit.
- `security_level`, `whir_soundness`/`soundness`, `log_inv_rate`/`log_blowup`, `folding_factor`/`whir_folding_factor`, `pow_bits`: WHIR target, proximity regime, inverse rate exponent, folding factor and grinding bits. `first_round_domain_reduction` is an upstream WHIR PCS parameter. `samples`, `warmup`, `threads`: measured iterations, untimed iterations (when recorded) and Rayon threads.
- `peak_rss_kib`: process high-water mark in KiB, not memory allocated exclusively to a proof. Native AIR measures one cumulative value across both lanes and prior points in that benchmark process; upstream recursive invocations are separate processes. Native Boolean does not emit RSS.
- The summary JSONs are renderer outputs keyed by benchmark point; they expose the per-lane metrics used for the rendered comparisons. Raw JSONL is the source of truth.
