# WARP + WHIR arity sweep

[Markdown tables](arity-sweep.md) · [LaTeX tables](arity-sweep.tex) · [Summary JSON](arity-sweep-summary.json) · [Figures](figures/)

## Reproducing the measurements

Run from the Plonky3 fork root on an idle machine, with the [previously documented upstream checkout and driver sources](../README.md#commands). The full expanded invocation of every point is in [run.log](run.log), in chronological order.

```sh
export UPSTREAM_DIR="$(cd ../Plonky3-recursion-whir && pwd)"
export OUT_DIR="$PWD/target/bench-json/arity-sweep-$(date +%F)"
mkdir -p "$OUT_DIR"
set -o pipefail
bash scripts/run_arity_sweep.sh 2>&1 | tee "$OUT_DIR/run.log"
p=warp/bench-results/2026-11-29/arity-sweep
mkdir -p "$p"
cp "$OUT_DIR"/{boolean-native,boolean-recursive,air-native,air-recursive}.jsonl "$p/"
cp "$OUT_DIR"/{run.log,phase-times.tsv} "$p/"
PYTHONDONTWRITEBYTECODE=1 python3 scripts/summarize_arity_sweep.py "$p"
```

The runner sets `RUSTFLAGS=-Ctarget-cpu=native`, `CARGO_PROFILE_BENCH_LTO=thin`, `CARGO_TARGET_DIR=$PWD/target/native`, `RAYON_NUM_THREADS=16` and `P3_WHIR_SECURITY_LEVEL=32`. It resolves each native binary with `cargo bench --locked -p p3-warp --features recursive-parallel --bench <bench> --no-run --message-format=json` and invokes it from `warp/`, as Cargo does. It uses the upstream checkout's `target/native/optimized/examples` binaries; if missing, it builds them from that checkout with `cargo build --locked --profile optimized -p p3-recursion --features parallel --example <example>` and that checkout's own `CARGO_TARGET_DIR=$PWD/target/native`. Every recursive invocation uses `systemd-run --user --scope -p MemoryMax=50G -p MemorySwapMax=0` with `--security-level 32 --threads 16`.

## Measurements and sample counts

Commands run sequentially. The selected WARP arities satisfy `N = a + q(a - 1)` for integer `q >= 0`. Arity 4 is measured where valid and is included in the JSON.
Every successful native row reports measured `samples`, one warmup, and the enclosing `run_arity`. For arity 2 at `N = 64` the runner first takes a separate one-warmup, one-sample pilot; if the slower lane's prove plus verify time exceeds 20 s, it takes three rather than five measured samples. The pilots are logged but are not pooled with measured runs.
Recursive points use three samples except fan-in 2 at `N >= 32` (one sample to stay within the time budget).

- Native sample reductions: poseidon2 12 at N=64, arity 2; keccak 8 at N=64, arity 2.
- No sizes were dropped.
- The independent WHIR reference is the row from the arity-`N` run. The summary records the range of medians over all independent rows for the same point, both as an absolute value and relative to the reference.
- Prove time includes base proving plus aggregation for the upstream recursive lane. The native lanes use sumcheck arithmetization; the recursive lane uses STARK arithmetization with a WHIR PCS on upstream's newer Plonky3 release.
- Proof bytes are serialized payload only: the sum of independent proofs, all WARP step proofs plus the terminal proof, or just the final recursive proof (not its base proofs). Upstream recursive verification includes decoding; native verification uses in-memory proofs.
- The native lanes share witnesses. Recursive Boolean uses its own deterministic seed formula and samples `u32` rather than `u64`; it matches shape and distribution, not the individual vectors. The amount of proving work does not depend on individual Boolean values. Native AIR mirrors the upstream input generation; cross-checkout witness bytes were not compared.
- WARP used `s = 52`, `t = 75` throughout; the soundness bound was not re-derived per arity. The upstream multi-layer example does not pin child circuits, and recursion does not expose the inner public values even in the single-layer case. The 32-bit target is not for deployment.

## Wall time

| Phase | Seconds |
| --- | ---: |
| setup | 0 |
| boolean-native | 71 |
| air-native | 1865 |
| boolean-recursive | 443 |
| air-recursive | 1541 |
| **Total through benchmark collection** | **3920** |

## Failures and fallback

Raw JSONL failure rows have `samples = 0`, the requested count, exit status, and the full command output in `error`.

- poseidon2 12, N=64, recursive fan-in 64 (measured, 3 requested): `WHIR parameters are valid for the committed arity: InvalidConfig(FoldedDomainExceedsCapacity { log_folded_domain_size: 25, max_log_domain_size: 24 })` → fan-in 16 succeeded.
- keccak 5, N=64, recursive fan-in 64 (measured, 3 requested): `WHIR parameters are valid for the committed arity: InvalidConfig(FoldedDomainExceedsCapacity { log_folded_domain_size: 25, max_log_domain_size: 24 })` → fan-in 16 succeeded.
- keccak 8, N=32, recursive fan-in 32 (measured, 3 requested): `WHIR parameters are valid for the committed arity: InvalidConfig(FoldedDomainExceedsCapacity { log_folded_domain_size: 25, max_log_domain_size: 24 })` → fan-in 16 succeeded.
- keccak 8, N=64, recursive fan-in 64 (measured, 3 requested): `WHIR parameters are valid for the committed arity: InvalidConfig(FoldedDomainExceedsCapacity { log_folded_domain_size: 26, max_log_domain_size: 24 })` → fan-in 16 succeeded.

Charts show only true one-layer runs on the recursive batch series; fan-in 16 fallbacks are not plotted as one-layer results.

## Recursive peak RSS

Process high-water marks per invocation, not WARP RSS or memory exclusive to proofs:

| Actual fan-in | Peak RSS (KiB) | Successful points |
| ---: | ---: | ---: |
| 2 | 2,257,212–2,982,672 | 36 |
| 8 | 1,555,008–11,097,912 | 36 |
| 16 | 2,780,332–15,028,452 | 13 |
| 32 | 5,261,112–20,144,304 | 8 |
| 64 | 10,793,220–20,449,540 | 6 |
