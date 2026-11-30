# `p3-warp`: WARP accumulation with a WHIR terminal proof

`p3-warp` accumulates polynomial satisfiability (PESAT) instances using WARP over a Reed–Solomon code shared with WHIR. A single WHIR-backed root proof decides the last accumulator; the verifier still replays the accumulation steps. For the protocol and analysis, see the report [*A WHIR-Backed Succinct Root Proof for WARP Accumulation*](docs/warp-whir-root-proof.pdf) (short version, with the proofs of the soundness theorem in the full version) and its companion note on AIR finalizers.

## Design in brief

- **One code and one commitment per accumulator.** With `ReedSolomonEncoding::WhirBoolean`, the PESAT witness is the Boolean table WHIR runs its sumchecks over. The Merkle tree uses WHIR's first-round leaf layout. A WARP shift query opens a leaf and recombines its `2^k0` entries, where `k0` is the first-round folding factor in bits, to recover one codeword position. The terminal proof reuses that same encoding and commitment.
- **Accumulation.** Each step implements WARP Construction 10.4. `V_ACC` replays the step transcript and authenticates all shift-query openings against Merkle paths. These openings are not terminal root claims.
- **Terminal proof.** The finalizer reduces the last accumulator's bundled PESAT equation to `MsgMle` (message MLE) and, for AIR, `MsgNextRow` (cyclic next-row MLE). These are batched with `Mle(alpha)` (codeword MLE). A root sumcheck reduces the batch to a single residual opening authenticated by one WHIR proof against the accumulator commitment.
- **Relations.** `BooleanPesat` checks pointwise Booleanity. `AirPesat` wraps a Plonky3 AIR with base-field constraints over a two-row window, public values, and optional preprocessed and periodic columns. Only the public values form the explicit instance; the main trace is the witness. The PESAT degree is the AIR degree in the main trace and public values, treating selectors and fixed columns as row constants. The terminal row reduction instead counts the degrees of the row-varying selectors and fixed columns, with public values fixed.
- **Composition.** `BooleanTerminalFinalizer` and `AirTerminalFinalizer` implement `TerminalFinalizer`. `WarpTerminalSystem` proves and verifies the chain of step proofs followed by the selected finalizer's terminal proof.

The benchmarked relations have the following main width `W`, constraint count per row `J`, PESAT degree `d_z`, and row degree `d_row` ([relation data](bench-results/2026-11-29/air-programs/air-programs-relations.tex)):

| Relation | W | J | d_z | d_row |
| --- | ---: | ---: | ---: | ---: |
| Boolean | 1 | 1 | 2 | 2 |
| Fibonacci | 2 | 5 | 1 | 2 |
| Poseidon2 | 164 | 148 | 3 | 3 |
| Keccak | 2,633 | 3,182 | 3 | 3 |

## Usage sketch

Adapted from the [AIR terminal tests](src/terminal/air_tests.rs). The caller supplies a matching WHIR PCS, MMCS, DFT, challenger and `WarpTerminalConfig`. Convert traces with `pesat.witness_from_trace(&trace)` and group witnesses and their expected public values by accumulation step (`&[]` is allowed for relations without public values).

```rust,ignore
let pesat = AirPesat::<F, EF, _>::new(air, log_height, num_public, description.to_vec())?;
let code = ReedSolomonCode::new_whir_boolean(
    pesat.log_width() + log_height, log_inv_rate, pcs.initial_folding_factor(), dft,
);
let finalizer = AirTerminalFinalizer::new(TerminalRootSystem::new(&pcs, &code), &pesat);
let system = WarpTerminalSystem::with_finalizer(&mmcs, &pcs, &code, finalizer, config);
let (instance, proof) = system.prove(&challenger(), &witnesses, &explicit)?;
assert_eq!(system.verify(&challenger(), &proof, &explicit)?, instance);
```

## Benchmarks

KoalaBear with a quartic extension and Poseidon2-16, WHIR at a 32-bit Johnson-bound target, rate 1/2, folding factor 4, no proof of work, and 16 Rayon threads. WARP uses arity 8 except in the arity sweep, with `s = 52` out-of-domain samples and `t = 75` shift queries per step. The 32-bit target is a benchmark setting, not a deployment setting. Times are medians; cells are **prove ms / verify ms / proof bytes** for the entire batch. See the [raw data and measurement definitions](bench-results/2026-11-29/).

The native lanes are independent sumcheck-based WHIR proofs and WARP plus one terminal WHIR proof; they use identical witnesses and bind the same public values. The independent STARK lane (AIR table only) reports the upstream recursive driver's base-proof measurements before aggregation. The recursive lane uses upstream Plonky3-recursion's newer Plonky3 release, STARK arithmetization over a WHIR PCS, and includes final-proof decoding in verification time. Its outer statement does not expose inner commitments or AIR public values. Thus, even on the corresponding input workloads, the recursive and native lanes do not expose identical statements. Five AIR points require two recursive layers (fan-in 16) because a single layer exceeds upstream WHIR's folded-domain capacity; the other recursive points use one layer.

### Boolean PESAT

`k` is the log₂ witness length. `N` is the number of instances. Selected rows from the Boolean grid:

| k | N | Independent WHIR | Recursive STARK/WHIR | WARP + WHIR |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 1.299 / 1.381 / 82,113 | 428.419 / 7.951 / 257,077 | 1.287 / 1.002 / 50,857 |
| 8 | 64 | 10.729 / 11.085 / 655,588 | 4,410.945 / 8.266 / 310,330 | 11.532 / 11.241 / 622,979 |
| 12 | 8 | 9.276 / 5.489 / 362,544 | 960.027 / 7.834 / 277,367 | 6.233 / 2.076 / 109,084 |
| 12 | 64 | 72.281 / 43.863 / 2,902,663 | 9,420.957 / 8.551 / 328,059 | 46.959 / 15.976 / 873,381 |
| 16 | 8 | 55.398 / 8.136 / 541,834 | 1,055.075 / 8.101 / 276,823 | 50.633 / 3.899 / 143,729 |
| 16 | 64 | 458.710 / 65.017 / 4,336,870 | 10,292.531 / 8.603 / 329,308 | 455.218 / 21.873 / 1,100,740 |

### AIR programs

`h` is the log₂ trace height. † marks two recursion layers; the other two-layer points in the full grid are both Keccak heights at `N = 36`.

| Program | h | N | Independent WHIR | Independent STARK/WHIR | Recursive STARK/WHIR | WARP + WHIR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| boolean | 12 | 8 | 11.000 / 6.224 / 367,325 | 11.953 / 9.437 / 322,240 | 943.848 / 7.982 / 277,367 | 6.950 / 2.112 / 109,505 |
| boolean | 12 | 64 | 98.704 / 50.018 / 2,936,788 | 87.625 / 68.716 / 2,563,136 | 9,451.361 / 8.470 / 328,059 | 48.249 / 15.938 / 873,644 |
| boolean | 16 | 8 | 57.931 / 9.366 / 547,680 | 72.065 / 14.993 / 586,376 | 1,041.361 / 8.287 / 276,823 | 57.696 / 4.213 / 144,736 |
| boolean | 16 | 64 | 482.682 / 72.238 / 4,380,125 | 574.851 / 116.459 / 4,697,633 | 10,504.674 / 8.603 / 329,308 | 471.628 / 21.404 / 1,101,776 |
| fibonacci | 12 | 8 | 16.219 / 6.460 / 399,378 | 11.664 / 9.800 / 344,856 | 943.361 / 8.069 / 277,687 | 10.087 / 2.308 / 116,238 |
| fibonacci | 12 | 64 | 141.905 / 52.043 / 3,192,328 | 96.056 / 74.272 / 2,748,928 | 9,552.981 / 8.560 / 328,475 | 85.372 / 16.954 / 930,925 |
| fibonacci | 16 | 8 | 105.823 / 11.270 / 582,486 | 82.532 / 15.801 / 617,256 | 1,105.595 / 7.941 / 275,895 | 111.717 / 6.744 / 151,700 |
| fibonacci | 16 | 64 | 817.622 / 80.032 / 4,662,511 | 669.717 / 123.413 / 4,933,019 | 10,574.155 / 8.432 / 329,052 | 1,009.989 / 24.549 / 1,158,397 |
| poseidon2 | 10 | 8 | 209.542 / 11.457 / 662,530 | 56.141 / 15.000 / 525,120 | 1,062.628 / 8.514 / 278,903 | 180.245 / 8.880 / 160,969 |
| poseidon2 | 10 | 64 | 1,450.769 / 90.860 / 5,301,540 | 441.761 / 111.713 / 4,199,328 | 10,462.463 / 8.672 / 329,149 | 1,682.483 / 27.400 / 1,167,298 |
| poseidon2 | 12 | 8 | 592.389 / 14.173 / 771,489 | 196.024 / 18.598 / 684,264 | 1,641.291 / 7.740 / 280,503 | 666.040 / 27.855 / 180,746 |
| poseidon2 | 12 | 64 | 4,747.225 / 105.961 / 6,168,625 | 1,672.813 / 139.831 / 5,468,000 | 14,290.214 / 8.028 / 291,524 † | 6,447.610 / 48.068 / 1,283,845 |
| keccak | 5 | 8 | 185.790 / 29.135 / 1,478,814 | 99.901 / 53.370 / 1,664,672 | 2,635.026 / 8.022 / 292,282 | 108.224 / 7.894 / 259,716 |
| keccak | 5 | 64 | 1,535.454 / 230.141 / 11,831,499 | 768.682 / 415.243 / 13,309,630 | 19,189.962 / 8.211 / 293,123 † | 909.090 / 25.838 / 1,218,315 |
| keccak | 8 | 8 | 1,109.688 / 31.183 / 1,625,766 | 273.814 / 61.444 / 1,868,760 | 3,768.141 / 8.318 / 296,922 | 754.686 / 29.122 / 287,461 |
| keccak | 8 | 64 | 8,687.481 / 252.153 / 13,002,648 | 2,113.917 / 461.783 / 14,937,152 | 28,397.117 / 7.996 / 292,643 † | 6,840.455 / 50.442 / 1,389,706 |

### Arity experiment (`N = 64`)

Both benches require `N = a + q(a - 1)` for nonnegative integer `q`, so of the candidate arities only 8 and 64 are valid. Peak RSS, where available, is the cumulative high-water mark of the whole AIR benchmark process, including the independent lane and earlier points, not WARP-only memory.

| Relation | k or h | Arity | Steps | Prove (ms) | Verify (ms) | Proof (bytes) | Step replay (ms) | Terminal verify (ms) | Terminal root (bytes) | Peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boolean PESAT | 12 | 8 | 9 | 50.941 | 15.782 | 873,390 | 14.689 | 1.091 | 63,290 | — |
| Boolean PESAT | 12 | 64 | 1 | 14.918 | 2.686 | 130,891 | 1.576 | 1.109 | 63,480 | — |
| Boolean PESAT | 16 | 8 | 9 | 431.019 | 21.000 | 1,100,749 | 18.310 | 2.688 | 85,624 | — |
| Boolean PESAT | 16 | 64 | 1 | 193.905 | 4.658 | 165,978 | 1.915 | 2.708 | 85,779 | — |
| fibonacci | 16 | 8 | 9 | 1,016.191 | 24.438 | 1,158,397 | 19.684 | 4.219 | 89,948 | 357,132 |
| fibonacci | 16 | 64 | 1 | 438.814 | 6.851 | 174,469 | 2.089 | 4.776 | 90,154 | 757,216 |
| poseidon2 | 10 | 8 | 9 | 1,706.935 | 30.503 | 1,167,298 | 21.048 | 9.387 | 88,916 | 647,360 |
| poseidon2 | 10 | 64 | 1 | 760.442 | 11.503 | 183,167 | 2.316 | 9.186 | 88,968 | 1,332,600 |
| keccak | 8 | 8 | 9 | 7,019.877 | 52.369 | 1,389,706 | 22.201 | 28.768 | 102,262 | 1,552,348 |
| keccak | 8 | 64 | 1 | 2,938.086 | 30.128 | 309,887 | 2.238 | 27.889 | 102,184 | 4,814,076 |

### Findings

Ratios and crossovers below cover all measured points in the original grids, not just the rows shown above. Those grids use WARP's arity-8 chained configuration; the [arity sweep below](#arity-sweep-batch-fan-in-8-incremental) also measures one-step and binary chains.

- **Proving versus recursion.** Recursive proving took 20.84–405.71× as long as WARP on Boolean PESAT and 2.12–195.89× on AIR. Recursive proof sizes and verifier times varied much less than prover time: 257,077–330,075 bytes and 7.720–8.643 ms on Boolean PESAT, and 275,895–329,308 bytes and 7.740–8.672 ms on AIR.
- **Where recursion wins.** In the Boolean grid, the first tested `N` with smaller recursive proofs was 36, 22, 22 for `k = 8, 12, 16`, respectively; the first with faster recursive verification was 50, 36, 22. On AIR, the recursive proof was smaller from the tested `N = 22` onward for all relations. Recursive verification was already faster at `N = 8` for both Poseidon2 heights and Keccak `h = 8`; the crossover was `N = 36` for Boolean and Fibonacci `h = 12`, and `N = 22` for the remaining AIR points.
- **Versus independent sumcheck-based WHIR.** Independent/WARP ratios (prove, verify, bytes) were 0.89–1.71×, 0.98–3.03×, 1.05–3.94× on Boolean PESAT, and 0.74–2.10×, 0.51–8.91×, 3.35–9.71× on AIR. Ratios below 1 favor independent WHIR. WARP proofs were smaller at every point in both grids.
- **Wide traces.** Independent STARK base proving took less time than either native lane on Poseidon2 and Keccak. Independent WHIR/STARK prove-time ratios were 2.82–3.73× for Poseidon2 and 1.86–4.17× for Keccak; WARP/STARK ratios were 3.21–4.14× and 1.08–3.24×, respectively. The cause of the gap was not profiled; these are different implementations and arithmetizations.
- **Terminal cost.** The terminal root opening proof was 17,821–85,786 bytes on Boolean PESAT. On AIR it was 63,403–85,888 bytes (Boolean), 67,403–90,061 (Fibonacci), 88,817–102,278 (Poseidon2) and 84,164–102,364 (Keccak). The full terminal prover, including the finalizer reduction, took 1.77–24.31% of Boolean PESAT proving time and 1.98–21.87%, 1.52–20.84%, 1.38–16.78% and 2.23–24.59% on those same AIRs, respectively.
- **Arity.** At fixed `N = 64`, arity 64 succeeded for all five points and cut the chain from 9 steps to 1. Relative to the one-step run, arity-8 proof size was 4.48–6.67×, total verify time 1.74–5.88×, step-replay time 9.09–9.92×, and prove time 2.22–3.41×. The terminal opening proof size changed by at most 0.30%; terminal verification limited the total speedup on Keccak. The one-step AIR runs had 2.06–3.10× the process peak RSS of the arity-8 runs.

### Arity sweep (batch, fan-in 8, incremental)

WARP arity `a` is the number of inputs per accumulation step; after the first step, one input is the previous accumulator. Recursive fan-in `A` is the maximum number of child proofs per node. The [full sweep](bench-results/2026-11-29/arity-sweep/) compares one WARP step with one recursion layer (marking any fallback), arity 8 with fan-in 8 where both exist, and a binary WARP chain with binary recursive aggregation.

At `N = 64`, cells are **prove ms / verify ms / proof bytes** for the full batch:

| Relation | k or h | WARP 64 | WARP 2 | Recursive 64 | Recursive 2 | Independent WHIR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| boolean | 16 | 190.232 / 4.625 / 165,978 | 1,711.858 / 138.595 / 7,366,980 | 10,460.566 / 8.492 / 329,308 | 24,392.469 / 7.787 / 260,766 | 442.355 / 64.536 / 4,336,870 |
| fibonacci | 16 | 457.025 / 6.711 / 174,469 | 3,661.969 / 144.998 / 7,751,774 | 10,622.237 / 8.444 / 329,052 | 24,192.208 / 7.803 / 261,568 | 741.595 / 78.545 / 4,662,511 |
| poseidon2 | 10 | 732.749 / 9.151 / 183,167 | 6,178.488 / 153.090 / 7,767,061 | 10,471.479 / 8.655 / 329,149 | 24,566.854 / 7.966 / 259,615 | 1,523.612 / 90.250 / 5,301,540 |
| keccak | 8 | 2,941.854 / 29.507 / 309,887 | 24,258.173 / 185.058 / 8,631,007 | 28,375.938 / 7.957 / 292,643 † | 43,538.435 / 7.740 / 260,320 | 8,693.682 / 250.106 / 13,002,648 |

Ratio ranges below are in **prove / verify / bytes** order; each range uses every measured pair that supports it.

- **Batch (recursive / WARP; includes marked fan-in 16 fallbacks):** 2.44–1,777.91× / 0.26–7.63× / 0.93–5.10×.
- **Incremental (recursive fan-in 2 / WARP arity 2):** 1.29–315.61× / 0.04–0.89× / 0.03–0.57×. Recursive timings at `N ≥ 32` are single samples.
- **Fan-in 8 (recursive / WARP):** 2.25–564.17× / 0.16–7.63× / 0.22–5.05×.
- **One-step WARP / independent WHIR:** 0.18–1.25× / 0.04–2.04× / 0.02–0.62×.
- **Binary WARP cost per added step:** 68,851–134,625 bytes and 1.260–2.518 ms of verification, estimated from the 7- and 63-step endpoints.
- **Independent WHIR noise indicator:** 0.2%–39.7% / 0.1%–14.0% / 0.0% across configurations, measured as (max − min) across repeated run medians divided by the arity-`N` reference.
- **Fixed parameters:** WARP kept `s = 52` and `t = 75` at every arity; the soundness bound was not re-derived per arity. The WHIR security target is 32 bits, not a deployment setting.
- **Recursive statement:** The upstream multi-layer example does not pin child circuits, and the single- and multi-layer examples do not expose inner public values. Native and recursive measurements compare input workloads, not identical outer statements.
- **Witnesses:** The native lanes share witnesses. Recursive Boolean uses its own generator for the same shape and distribution, not identical vectors; the amount of proving work does not depend on individual Boolean values. AIR input generation mirrors the upstream examples, but witness bytes were not compared across checkouts.
- **Recursive fallback (†):** poseidon2 12 at N=64; keccak 5 at N=64; keccak 8 at N=32; keccak 8 at N=64 exceeded the one-layer folded-domain capacity and used fan-in 16 instead. The one-layer chart series omits these points.

### After the delegated weight and prover optimisations

For the WHIR table layout, the prover sends the residual coefficient for the `Mle(alpha)` weight and proves it with a sumcheck over the bits of the code position. For each delegated claim, the verifier checks this weight in `O(m log n)` field work, where `m` is the number of message-index bits and `n` is the codeword length. The accumulation prover uses base-field arithmetic for fresh instances, packed kernels, and single-pass out-of-domain evaluations.

At `N = 64` (one WARP step, delegation on), cells are **prove ms / verify ms / proof bytes**, except the independent STARK column (prove ms). † marks archived recursive fan-in 16 instead of 64. Sample counts across the [full grid](bench-results/2026-11-29/phase-a/phase-a.md): five each for current WARP, archived WARP, and independent WHIR; three each for archived recursion and independent STARK.

| Relation | k or h | WARP + WHIR | Recursive (archived) | STARK prove ms (archived) |
| --- | ---: | ---: | ---: | ---: |
| boolean | 16 | 83.322 / 2.665 / 169,659 | 10,460.566 / 8.492 / 329,308 | — |
| fibonacci | 16 | 218.232 / 3.828 / 178,481 | 10,622.237 / 8.444 / 329,052 | 675.285 |
| poseidon2 | 10 | 252.201 / 3.775 / 187,647 | 10,471.479 / 8.655 / 329,149 | 450.926 |
| poseidon2 | 12 | 1,000.255 / 4.225 / 208,664 | 14,124.141 / 8.065 / 291,524 † | 1,555.177 |
| keccak | 5 | 165.223 / 5.859 / 286,058 | 19,093.864 / 8.304 / 293,123 † | 796.035 |
| keccak | 8 | 1,130.678 / 6.802 / 315,233 | 28,375.938 / 7.957 / 292,643 † | 2,140.111 |

- **WARP proving:** Archived one-step WARP took 0.99–2.91× as long as current WARP.
- **Recursion:** Archived recursive / current WARP ratios were 5.36–2,281.60× (prove), 1.17–9.28× (verify), and 0.91–4.98× (bytes). Recursion never won on prove or verify time; it produced smaller proofs only for Keccak `h = 8` at `N = 32` and `64`.
- **Independent STARK:** Current WARP took 0.56–1.79× as long to prove Poseidon2 and 0.21–1.48× as long to prove Keccak, down from 3.21–4.14× and 1.08–3.24× in the original arity-8 grid, respectively.
- **Delegation:** At `N = 64`, changes ranged from a 4.81% increase to a 92.33% reduction in terminal verify time and from a 0.20% increase to an 84.89% reduction in total verify time. Both increases were at Boolean `k = 8`.

Recursive and independent STARK numbers are archived from the earlier sweep on the same machine with the same compiler flags; neither lane was rerun. The parameters are still the 32-bit per-round benchmark setting, with `s = 52` and `t = 75`. The [soundness note](../scripts/warp_soundness.py) and [tables](bench-results/2026-11-29/soundness/) give only single-digit to low-double-digit bits end to end at a `2^20` query budget, so these timings compare relative costs only.

## Limitations and open items

- The complete proof includes every accumulation step, so its size and the verifier's step-replay work are linear in the number of steps at fixed arity and relation size. Only the terminal proof is independent of the chain length.
- For the WHIR table layout, the verifier's linear work to check the `Mle(alpha)` residual is delegated to the prover by default. Other layouts still require verifier field work linear in the codeword length.
- Table-form WHIR soundness is taken from the source protocol and is not re-derived here.
- Lookups, multi-table statements, and chains mixing different AIRs are not covered.
- There is no in-circuit `V_ACC`, so the implementation does not yet provide recursive or IVC composition.
- The in-fork recursive WHIR lane in `circuit-prover/` is experimental. It has known gaps in the outer-proof table alphabet and binding the prover-supplied verifier circuit shape. It is not used for any result above.
- The 32-bit per-round benchmark parameters are not for deployment. See the [soundness tables](bench-results/2026-11-29/soundness/) for end-to-end bounds at different query budgets.

## Reproducing

Clone the upstream recursive baseline beside this checkout, pin it, and install the two checked-in drivers:

```sh
git clone https://github.com/Plonky3/Plonky3-recursion ../Plonky3-recursion-whir
git -C ../Plonky3-recursion-whir checkout 3a69ba6
cp scripts/plonky3-recursion/{boolean_aggregation,air_aggregation}.rs \
  ../Plonky3-recursion-whir/recursion/examples/
```

Use [`run_pesat_three_way.sh`](../scripts/run_pesat_three_way.sh) and [`run_air_programs_bench.sh`](../scripts/run_air_programs_bench.sh) with the [recorded settings and commands](bench-results/2026-11-29/README.md), including separate commands for the two-layer points and arity sweep. To render the archived results from the fork root:

```sh
p=warp/bench-results/2026-11-29
python3 scripts/render_pesat_three_way_figures.py \
  --native "$p/boolean/native-lanes.jsonl" --recursive "$p/boolean/recursive-upstream.jsonl" \
  --out-dir target/pesat-figures
python3 scripts/render_air_programs_figures.py \
  --native "$p/air-programs/native-lanes.jsonl" --recursive "$p/air-programs/recursive-upstream.jsonl" \
  --out-dir target/air-figures
```
