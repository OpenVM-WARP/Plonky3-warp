#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
out_dir="${P3_WHIR_WARP_BENCH_OUT:-target/whir-warp-recursive/$timestamp}"
grid_k="${P3_WHIR_WARP_GRID_K:-8,12,16}"
grid_n="${P3_WHIR_WARP_GRID_N:-8,16,32}"
arities="${P3_WHIR_WARP_ARITIES:-2,4,8}"
timing_iters="${P3_WHIR_WARP_TIMING_ITERS:-5}"
timing_warmup="${P3_WHIR_WARP_TIMING_WARMUP:-1}"
phase_iters="${P3_WHIR_WARP_PHASE_ITERS:-1}"
phase_warmup="${P3_WHIR_WARP_PHASE_WARMUP:-0}"
cargo_features="${P3_WHIR_WARP_FEATURES:-recursive-parallel}"
cargo_profile="${P3_WHIR_WARP_CARGO_PROFILE:-bench}"

if (( timing_iters < 5 )); then
    echo "P3_WHIR_WARP_TIMING_ITERS must be at least 5 for reported runs" >&2
    exit 2
fi

if (( timing_warmup < 1 )); then
    echo "P3_WHIR_WARP_TIMING_WARMUP must be at least 1 for reported runs" >&2
    exit 2
fi

mkdir -p "$out_dir"

python3 - "$out_dir/metadata.json" <<'PY'
import json
import os
import pathlib
import platform
import subprocess
import sys
from datetime import datetime, timezone

out = pathlib.Path(sys.argv[1])
repo = pathlib.Path.cwd()

def run(cmd):
    try:
        completed = subprocess.run(
            cmd,
            cwd=repo,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return {
            "command": cmd,
            "returncode": completed.returncode,
            "output": completed.stdout.strip(),
        }
    except OSError as err:
        return {"command": cmd, "returncode": None, "output": str(err)}

def read(path):
    try:
        return pathlib.Path(path).read_text()
    except OSError:
        return None

env_keys = [
    "CARGO_PROFILE_BENCH_DEBUG",
    "RAYON_NUM_THREADS",
    "RUSTFLAGS",
    "P3_WHIR_WARP_GRID_K",
    "P3_WHIR_WARP_GRID_N",
    "P3_WHIR_WARP_ARITIES",
    "P3_WHIR_WARP_TIMING_ITERS",
    "P3_WHIR_WARP_TIMING_WARMUP",
    "P3_WHIR_WARP_PHASE_ITERS",
    "P3_WHIR_WARP_PHASE_WARMUP",
    "P3_WHIR_WARP_FEATURES",
    "P3_WHIR_SECURITY_LEVEL",
    "P3_WARP_SHIFT_QUERIES",
    "P3_WARP_OOD",
    "P3_WARP_RS_LAYOUT",
]

metadata = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "repo": str(repo),
    "platform": {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    },
    "os_release": read("/etc/os-release"),
    "cpuinfo": read("/proc/cpuinfo"),
    "meminfo": read("/proc/meminfo"),
    "environment": {key: os.environ.get(key) for key in env_keys},
    "commands": {
        "git_rev_parse_head": run(["git", "rev-parse", "HEAD"]),
        "git_status_short": run(["git", "status", "--short"]),
        "git_diff_stat": run(["git", "diff", "--stat"]),
        "rustc_version_verbose": run(["rustc", "-Vv"]),
        "cargo_version_verbose": run(["cargo", "-Vv"]),
        "uname": run(["uname", "-a"]),
        "lscpu": run(["lscpu"]),
        "free": run(["free", "-h"]),
    },
}

out.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
PY

benchmark_jsonls=()
native_jsonls=()
tamper_log=""

split_csv() {
    local raw="$1"
    local -n out_ref="$2"
    IFS=',' read -r -a out_ref <<< "$raw"
}

valid_for_arity() {
    local n="$1"
    local arity="$2"
    (( n >= arity && (n - arity) % (arity - 1) == 0 ))
}

sweep_n_for_arity() {
    case "$1" in
        2) echo "${P3_WHIR_WARP_SWEEP_N_A2:-8,16,32}" ;;
        4) echo "${P3_WHIR_WARP_SWEEP_N_A4:-7,16,31}" ;;
        8) echo "${P3_WHIR_WARP_SWEEP_N_A8:-8,15,29}" ;;
        *) echo "$grid_n" ;;
    esac
}

run_one() {
    local mode="$1"
    local arity="$2"
    local k="$3"
    local n="$4"
    local iters="$5"
    local warmup="$6"
    local with_phases="$7"
    local prefix="$out_dir/${mode}-a${arity}-k${k}-n${n}"
    local recursive_json="$prefix.recursive.jsonl"
    local native_json="$prefix.native.jsonl"
    local stdout_log="$prefix.stdout.log"
    local stderr_log="$prefix.stderr.log"

    echo "running $mode arity=$arity k=$k N=$n iters=$iters warmup=$warmup"

    local -a env_args=(
        "P3_WHIR_RECURSIVE_COMPARE=1"
        "P3_WHIR_RECURSIVE_COMPARE_ITERS=$iters"
        "P3_WHIR_RECURSIVE_COMPARE_WARMUP=$warmup"
        "P3_WARP_SUMCHECK_K=$k"
        "P3_WARP_SUMCHECK_N=$n"
        "P3_WARP_ARITY=$arity"
        "P3_WHIR_RECURSIVE_JSON=$recursive_json"
    )

    if [[ "$with_phases" == "1" ]]; then
        env_args+=(
            "P3_WHIR_RECURSIVE_PHASES=1"
            "P3_WHIR_NATIVE_PHASES=1"
            "P3_WHIR_NATIVE_JSON=$native_json"
        )
        native_jsonls+=("$native_json")
    fi

    benchmark_jsonls+=("$recursive_json")
    env "${env_args[@]}" cargo bench -p p3-warp --features "$cargo_features" --bench sumcheck \
        >"$stdout_log" 2>"$stderr_log"
}

run_grid() {
    local mode="$1"
    local arity="$2"
    local k_csv="$3"
    local n_csv="$4"
    local iters="$5"
    local warmup="$6"
    local with_phases="$7"
    local -a ks
    local -a ns
    split_csv "$k_csv" ks
    split_csv "$n_csv" ns
    for k in "${ks[@]}"; do
        k="${k//[[:space:]]/}"
        for n in "${ns[@]}"; do
            n="${n//[[:space:]]/}"
            if valid_for_arity "$n" "$arity"; then
                run_one "$mode" "$arity" "$k" "$n" "$iters" "$warmup" "$with_phases"
            else
                echo "skipping invalid WARP shape mode=$mode arity=$arity k=$k N=$n" \
                    >>"$out_dir/skipped-shapes.log"
            fi
        done
    done
}

if [[ "${P3_WHIR_WARP_SKIP_TAMPER:-0}" != "1" ]]; then
    tamper_log="$out_dir/tamper.stderr.log"
    echo "running malicious tamper smoke"
    env \
        P3_WHIR_RECURSIVE_MALICIOUS_TESTS=1 \
        P3_WARP_SUMCHECK_K=2 \
        P3_WARP_SUMCHECK_N=3 \
        P3_WARP_ARITY=2 \
        cargo bench -p p3-warp --features "$cargo_features" --bench sumcheck \
        >"$out_dir/tamper.stdout.log" 2>"$tamper_log"
fi

run_grid "phase" 2 "$grid_k" "$grid_n" "$phase_iters" "$phase_warmup" 1
run_grid "headline" 2 "$grid_k" "$grid_n" "$timing_iters" "$timing_warmup" 0

split_csv "$arities" arity_values
for arity in "${arity_values[@]}"; do
    arity="${arity//[[:space:]]/}"
    if [[ "$arity" == "2" ]]; then
        continue
    fi
    run_grid "sweep" "$arity" "$grid_k" "$(sweep_n_for_arity "$arity")" \
        "$timing_iters" "$timing_warmup" 0
done

report_args=(
    "--out-dir" "$out_dir"
    "--metadata" "$out_dir/metadata.json"
)

for path in "${benchmark_jsonls[@]}"; do
    report_args+=("--benchmark-jsonl" "$path")
done

for path in "${native_jsonls[@]}"; do
    report_args+=("--native-jsonl" "$path")
done

if [[ -n "$tamper_log" ]]; then
    report_args+=("--tamper-log" "$tamper_log")
fi

python3 scripts/report_recursive_whir_warp.py "${report_args[@]}"

echo "wrote benchmark artifacts to $out_dir"
