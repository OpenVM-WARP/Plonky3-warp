# Phase A: delegated weight and faster accumulation proving

[Tables and comparisons](phase-a.md) · [Summary JSON](phase-a-summary.json) · [Boolean rows](boolean.jsonl) · [AIR rows](air.jsonl) · [Machine state](machine.txt) · [Wall seconds](wall-seconds)

The native measurements use fork commit `a3536fb9`, on an AMD Ryzen 9 7945HX3D (16 cores, 32 hardware threads). At startup, the load averages were 0.56 / 1.10 / 2.32 and 51 GiB of RAM was available; the process check found no other running benchmarks. Wall time includes the two native benchmark builds and the sequential grid, not summary generation. No recursive or independent STARK measurements were rerun: the comparisons use the [archived arity sweep](../arity-sweep/), on the same machine with the same compiler flags. See the [result tables](phase-a.md) for sample counts for the archived rows.

## Reproduction

Run from the fork root on an idle machine. Each process measures the independent WHIR and WARP lanes on shared witnesses; each lane has five measured iterations and one warmup. The output repeats independent WHIR where a WARP setting is repeated; Table A uses only the WHIR row from the one-step delegation-on process. The `arity` and `mle_delegation` tags on independent rows describe the companion WARP invocation, not the independent protocol.

```bash
set -euo pipefail
uptime
pattern='(^|/)(air_programs|sumcheck|[^ /]*_aggregation)(-[0-9a-f]+)?( |$)'
if pgrep -af "$pattern"; then exit 1; fi
export RUSTFLAGS=-Ctarget-cpu=native CARGO_PROFILE_BENCH_LTO=thin
export CARGO_TARGET_DIR=$PWD/target/native RAYON_NUM_THREADS=16
export P3_WHIR_SECURITY_LEVEL=32 P3_WARP_OOD=52 P3_WARP_SHIFT_QUERIES=75
export P3_WARP_RS_LAYOUT=whir-boolean
out=$PWD/target/bench-json/phase-a-2026-11-29
mkdir -p "$out"
if [[ -e $out/boolean.jsonl || -e $out/air.jsonl ]]; then exit 1; fi
started=$(date +%s)
{ uptime; lscpu; free -h; } > "$out/machine.txt"
cargo bench --locked -p p3-warp --features recursive-parallel \
    --bench sumcheck --bench air_programs --no-run --message-format=json > "$out/build.json"
exe() {
    jq -r --arg name "$1" \
        'select(.reason=="compiler-artifact" and .target.name==$name and .executable and (.target.kind|index("bench"))) | .executable' \
        "$out/build.json"
}
bool=$(exe sumcheck)
air=$(exe air_programs)
(
    cd warp
    for point in boolean:8 boolean:12 boolean:16 fibonacci:12 fibonacci:16 poseidon2:10 poseidon2:12 keccak:5 keccak:8; do
        relation=${point%:*}
        size=${point#*:}
        for cfg in 8:8:1 16:16:1 32:32:1 64:64:1 64:64:0 64:8:1; do
            IFS=: read -r n arity delegation <<< "$cfg"
            export P3_WARP_ARITY=$arity P3_WARP_MLE_DELEGATION=$delegation
            tmp=$out/point.jsonl
            rm -f "$tmp"
            if [[ $relation == boolean ]]; then
                dest=boolean
                P3_WARP_PESAT_COMPARE=1 P3_WARP_PESAT_JSON="$tmp" \
                    P3_WARP_SUMCHECK_K="$size" P3_WARP_SUMCHECK_N="$n" \
                    P3_WARP_WHIR_ROOT_COMPARE_ITERS=5 P3_WARP_WHIR_ROOT_COMPARE_WARMUP=1 "$bool"
            else
                dest=air
                P3_AIR_BENCH_PROGRAMS="$relation" P3_AIR_BENCH_HEIGHTS="$point" \
                    P3_AIR_BENCH_N="$n" P3_AIR_BENCH_ITERS=5 \
                    P3_AIR_BENCH_WARMUP=1 P3_AIR_BENCH_JSON="$tmp" "$air"
            fi
            jq -ce --argjson arity "$arity" --argjson delegation "$delegation" \
                '. + {arity:$arity,mle_delegation:$delegation}' "$tmp" >> "$out/$dest.jsonl"
        done
    done
)
echo $(($(date +%s)-started)) > "$out/wall-seconds"
uptime >> "$out/machine.txt"
cp "$out"/{boolean.jsonl,air.jsonl,machine.txt,wall-seconds} warp/bench-results/2026-11-29/phase-a/
```

Timings are medians for the full batch. Native verification uses in-memory proofs; archived recursive verification includes final-proof decoding. The root proof bytes in Table B measure the terminal root opening proof including the delegation payload when enabled; total bytes additionally include the rest of the terminal proof and the accumulation step. The 32-bit per-round settings (`s = 52`, `t = 75`) are not deployment parameters; the [soundness tables](../soundness/) give end-to-end estimates.
