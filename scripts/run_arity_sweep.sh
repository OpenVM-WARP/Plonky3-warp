#!/usr/bin/env bash
# Sequential native/recursive arity sweep; run on an idle workstation.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
upstream=$(cd "${UPSTREAM_DIR:-../Plonky3-recursion-whir}" && pwd)
out=${OUT_DIR:-$PWD/target/bench-json/arity-sweep-$(date +%F)}

uptime
pattern='(^|/)(air_programs|sumcheck|[^ /]*_aggregation)(-[0-9a-f]+)?( |$)'
if pgrep -af "$pattern"; then
    echo 'Benchmark processes are already running; inspect those PIDs before starting.' >&2
    exit 1
fi
mkdir -p "$out"
out=$(cd "$out" && pwd)
for name in boolean-native boolean-recursive air-native air-recursive; do
    if [[ -e "$out/$name.jsonl" ]]; then
        echo "Use a fresh output directory: $out/$name.jsonl exists" >&2
        exit 1
    fi
done
for name in boolean-native boolean-recursive air-native air-recursive; do
    touch "$out/$name.jsonl"
done

export RUSTFLAGS='-Ctarget-cpu=native' CARGO_PROFILE_BENCH_LTO=thin
export CARGO_TARGET_DIR="$PWD/target/native" RAYON_NUM_THREADS=16
export P3_WHIR_SECURITY_LEVEL=32
printf 'phase\telapsed_seconds\n' > "$out/phase-times.tsv"
phase_start=$SECONDS
work=$(mktemp -d "$out/.point.XXXXXX")
trap 'rm -rf -- "$work"' EXIT

command_log() {
    printf '+ ' >&2
    printf '%q ' "$@" >&2
    printf '\n' >&2
}

phase_end() {
    local elapsed=$((SECONDS - phase_start))
    printf '%s\t%d\n' "$1" "$elapsed" >> "$out/phase-times.tsv"
    printf 'PHASE %s: %ss\n' "$1" "$elapsed"
    phase_start=$SECONDS
}

native_bin() {
    local bench=$1
    local -a cmd=(cargo bench --locked -p p3-warp --features recursive-parallel --bench "$bench" --no-run --message-format=json)
    command_log "${cmd[@]}"
    "${cmd[@]}" | python3 -c '
import json, sys
name = sys.argv[1]
(exe,) = [m["executable"] for m in map(json.loads, sys.stdin)
          if m["reason"] == "compiler-artifact" and m["target"]["name"] == name
          and "bench" in m["target"]["kind"] and m.get("executable")]
print(exe)' "$bench"
}

upstream_bin() {
    local name=$1 binary="$upstream/target/native/optimized/examples/$1"
    if [[ ! -x "$binary" ]]; then
        local -a cmd=(cargo build --locked --profile optimized -p p3-recursion --features parallel --example "$name")
        (cd "$upstream"; export CARGO_TARGET_DIR="$PWD/target/native"; command_log "${cmd[@]}"; "${cmd[@]}") >&2
    fi
    printf '%s\n' "$binary"
}

boolean_native=$(native_bin sumcheck)
air_native=$(native_bin air_programs)
boolean_recursive=$(upstream_bin boolean_aggregation)
air_recursive=$(upstream_bin air_aggregation)
phase_end setup

failure() {
    local file=$1 lane=$2 relation=$3 size=$4 n=$5 fan=$6 samples=$7 status=$8 attempt=$9
    python3 - "$file" "$lane" "$relation" "$size" "$n" "$fan" "$samples" "$status" "$attempt" "$work/point.log" <<'PY'
import json, pathlib, sys
file, lane, relation, size, n, fan, samples, status, attempt, log = sys.argv[1:]
row = dict(status="failed", relation=relation, size=int(size), n=int(n),
           lane=lane, samples=0, requested_samples=int(samples), exit_status=int(status),
           attempt=attempt, error=pathlib.Path(log).read_text(errors="replace"))
row["arity" if lane == "native" else "aggregation_arity"] = int(fan)
with open(file, "a") as out:
    print(json.dumps(row), file=out)
PY
    printf 'FAIL %s %s size=%s N=%s fan-in=%s exit=%s (%s)\n' "$lane" "$relation" "$size" "$n" "$fan" "$status" "$attempt"
    tail -n 15 "$work/point.log"
}

native_point() {
    local relation=$1 size=$2 n=$3 arity=$4 samples=$5 destination=$6
    local -a cmd
    if [[ $relation == boolean ]]; then
        cmd=(env P3_WARP_PESAT_COMPARE=1 P3_WARP_PESAT_JSON="$destination"
             P3_WARP_SUMCHECK_K="$size" P3_WARP_SUMCHECK_N="$n" P3_WARP_ARITY="$arity"
             P3_WARP_WHIR_ROOT_COMPARE_ITERS="$samples" P3_WARP_WHIR_ROOT_COMPARE_WARMUP=1 "$boolean_native")
    else
        cmd=(env P3_AIR_BENCH_PROGRAMS="$relation" P3_AIR_BENCH_HEIGHTS="$relation:$size"
             P3_AIR_BENCH_N="$n" P3_WARP_ARITY="$arity" P3_AIR_BENCH_ITERS="$samples"
             P3_AIR_BENCH_WARMUP=1 P3_AIR_BENCH_JSON="$destination" "$air_native")
    fi
    command_log "${cmd[@]}"
    (cd "$root/warp"; "${cmd[@]}") > "$work/point.log" 2>&1
}

native_grid() {
    local family=$1 relation size n a point samples status
    shift
    local file="$out/$family-native.jsonl"
    for point; do
        relation=${point%:*}
        size=${point#*:}
        for n in 64 32 16 8; do
            for a in 2 4 8 "$n"; do
                (( n >= a && (n - a) % (a - 1) == 0 )) || continue
                samples=5
                # Pilot only the potentially slow 63-step chains; its measurements are not pooled.
                if (( n == 64 && a == 2 )); then
                    : > "$work/pilot.jsonl"
                    if native_point "$relation" "$size" "$n" "$a" 1 "$work/pilot.jsonl"; then
                        if python3 - "$work/pilot.jsonl" <<'PY'
import json, sys
rows = list(map(json.loads, open(sys.argv[1])))
assert [r["lane"].split("_")[0] for r in rows] in (["independent", "warp"], ["warp", "independent"])
ns = max(row["prove_ns"] + row["verify_ns"] for row in rows)
print(f"PILOT max lane time {ns / 1e9:.3f}s")
sys.exit(0 if ns > 20_000_000_000 else 1)
PY
                        then
                            samples=3
                            printf 'REDUCTION native %s size=%s N=%s arity=%s samples=3 (pilot exceeded 20s)\n' "$relation" "$size" "$n" "$a"
                        fi
                    else
                        status=$?
                        failure "$file" native "$relation" "$size" "$n" "$a" 1 "$status" pilot
                    fi
                fi
                : > "$work/native.jsonl"
                if native_point "$relation" "$size" "$n" "$a" "$samples" "$work/native.jsonl"; then
                    # The independent row itself does not report the enclosing WARP arity.
                    python3 - "$work/native.jsonl" "$file" "$a" <<'PY'
import json, sys
source, dest, arity = sys.argv[1:]
with open(dest, "a") as out:
    for line in open(source):
        row = json.loads(line)
        row["run_arity"] = int(arity)
        print(json.dumps(row, separators=(",", ":")), file=out)
PY
                else
                    status=$?
                    failure "$file" native "$relation" "$size" "$n" "$a" "$samples" "$status" measured
                fi
                if (( a == n )); then break; fi
            done
        done
    done
    phase_end "$family-native"
}

recursive_point() {
    local relation=$1 size=$2 n=$3 fan=$4 samples=$5 file=$6
    local -a cmd=(systemd-run --user --scope -p MemoryMax=50G -p MemorySwapMax=0)
    if [[ $relation == boolean ]]; then
        cmd+=("$boolean_recursive" --log-size "$size")
    else
        cmd+=("$air_recursive" --air "$relation" --log-height "$size")
    fi
    cmd+=(--num-proofs "$n" --aggregation-arity "$fan" --security-level 32 --samples "$samples" --threads 16 --json "$file")
    command_log "${cmd[@]}"
    "${cmd[@]}" > "$work/point.log" 2>&1
}

recursive_grid() {
    local family=$1 relation size n fan point samples status capacity
    shift
    local file="$out/$family-recursive.jsonl"
    for point; do
        relation=${point%:*}
        size=${point#*:}
        for n in 64 32 16 8; do
            for fan in 2 8 "$n"; do
                samples=3
                if (( fan == 2 && n >= 32 )); then
                    samples=1
                    printf 'REDUCTION recursive %s size=%s N=%s fan-in=2 samples=1 (time budget)\n' "$relation" "$size" "$n"
                fi
                if recursive_point "$relation" "$size" "$n" "$fan" "$samples" "$file"; then
                    :
                else
                    status=$?
                    capacity=false
                    if grep -q FoldedDomainExceedsCapacity "$work/point.log"; then capacity=true; fi
                    failure "$file" recursive "$relation" "$size" "$n" "$fan" "$samples" "$status" measured
                    if (( fan == n && n > 16 )) && $capacity; then
                        printf 'FALLBACK %s size=%s N=%s fan-in=16\n' "$relation" "$size" "$n"
                        if recursive_point "$relation" "$size" "$n" 16 3 "$file"; then
                            :
                        else
                            status=$?
                            failure "$file" recursive "$relation" "$size" "$n" 16 3 "$status" fallback
                        fi
                    fi
                fi
                if (( fan == n )); then break; fi
            done
        done
    done
    phase_end "$family-recursive"
}

boolean=(boolean:16 boolean:12 boolean:8)
air=(keccak:8 poseidon2:12 fibonacci:16 poseidon2:10 keccak:5 fibonacci:12)
native_grid boolean "${boolean[@]}"
native_grid air "${air[@]}"
recursive_grid boolean "${boolean[@]}"
recursive_grid air "${air[@]}"
