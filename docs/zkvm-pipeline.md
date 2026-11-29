# WARP for zkVM Aggregation — Engineering Plan

> **Status update.** This is now a historical planning note. The exploratory
> Plonky3 hand-written root-verifier AIR path has been removed from `p3-warp`.
> The active integration direction is to reuse the zkVM AIR/SWIRL artifacts
> exposed by `stark-backend`, and feed WARP with pre-committed segment data
> instead of reimplementing verifier AIRs inside this crate.
>
> **Scope note.** This document is the **generic Plonky3-side WARP engineering
> plan**. For the OpenVM-2.0-specific feasibility assessment (which scopes
> against the actual SWIRL stack, GKR-LogUp, and `stark-backend` interfaces),
> see `Openvm.pdf` in the repository root. That document is more concrete on
> the integration interfaces; this one is more concrete on what the WARP
> *primitive* needs and how to extend it. Treat them as companions.

## Goal

Replace the **recursive WHIR aggregation** layer in a typical zkVM pipeline
with **WARP accumulation**, ending in a single proof that can be wrapped in a
SNARK (e.g., halo2) for on-chain verification.

```
Current pipeline:
    zkVM execution
        → N segment WHIR proofs
        → recursive WHIR aggregation (each step verifies prior proof in-circuit)
        → 1 final WHIR proof
        → halo2 wrap
        → on-chain verifier

Proposed pipeline:
    zkVM execution
        → N segment WITNESSES (no per-segment proof)
        → WARP accumulation (N cheap steps)
        → 1 root decider STARK + N small WARP-step proofs
        → recursive WARP-step-verifier AIR (compresses chain → 1 proof)
        → halo2 wrap
        → on-chain verifier
```

The key insight: **the N segment WHIR proofs disappear entirely**. WARP folds
the segment witnesses directly. What was an `O(N)`-of-full-STARK-proofs
problem becomes an `O(N)`-of-tiny-WARP-step-proofs problem, and the full STARK
work is replaced by linear-time accumulation.

---

## Why this is faster than recursive WHIR

For each segment:
- **Recursive WHIR step**: produce a full WHIR proof of the segment + verify
  the prior WHIR proof in-circuit. The "in-circuit verifier" is a STARK with
  Poseidon2-as-AIR + sumcheck-as-AIR + STIR-queries-as-AIR — typically
  **5–10× the cost of a base WHIR proof**.
- **WARP step**: a sumcheck + a Merkle commit on stacked codewords. Linear in
  `n`, no in-circuit verifier. Roughly **1× a base WHIR proof's cost**.

So WARP is ~5–10× faster per segment on the off-chain prover. For a 1M-cycle
program in 64K-cycle segments (`N = 16`), that's a **5–10× total prover
speedup** at the aggregation step.

The engineering trade-off: WARP shifts the "in-circuit verifier" cost from
**per-step** (every recursive WHIR step needs one) to **once at the end** (a
single recursive WARP-step-verifier-AIR over the whole chain). Because the
WARP-step verifier is much smaller than the WHIR verifier (~3-5K constraints
vs. ~50K), this once-at-the-end cost is much smaller than `N ×` per-step
verifier cost.

---

## Architecture

```
                                        ┌─────────────────────────────────┐
                                        │  N segment witnesses (off-chain)│
                                        └────────────────┬────────────────┘
                                                         │
                                                         ▼
                                ┌───────────────────────────────────────┐
                                │  WARP accumulation (N steps)           │
                                │  WarpProver::prove × N                 │
                                │                                        │
                                │  Output:                               │
                                │   - 1 final accumulator (rt,α,µ,β,η)   │
                                │   - N step proofs (small)              │
                                └───┬───────────────────────────┬────────┘
                                    │                           │
                                    ▼                           ▼
                ┌────────────────────────────┐   ┌────────────────────────────┐
                │  Root decider wrap (TODO)  │   │  WARP-step-verifier AIR    │
                │                            │   │  (TODO)                    │
                │  Proves the FINAL          │   │                            │
                │  accumulator's decider     │   │  An AIR that, given        │
                │  checks against rt.        │   │   prior_acc.x,             │
                │                            │   │   step_proof,              │
                │  Without this, halo2 would │   │   new_acc.x,               │
                │  need (f, w) as witness    │   │  re-runs WarpVerifier      │
                │  + an in-circuit RS-encode │   │  in-AIR. Verifies one      │
                │  (FFT) check. Infeasible.  │   │  link of the chain.        │
                └─────────────┬──────────────┘   └─────────────┬──────────────┘
                              │                                │
                              └────────────┬───────────────────┘
                                           ▼
                            ┌───────────────────────────────┐
                            │  Chain aggregator (TODO)      │
                            │                               │
                            │  Either:                      │
                            │   (a) Flat AIR with N copies  │
                            │       of step-verifier-AIR    │
                            │       + the root decider      │
                            │       proof's verifier         │
                            │       → 1 STARK.              │
                            │   (b) PCD recursion: chain    │
                            │       small AIRs.             │
                            └─────────────┬─────────────────┘
                                          ▼
                            ┌───────────────────────────────┐
                            │  halo2 SNARK wrap (Standard)  │
                            │                               │
                            │  Verifies the 1 final STARK   │
                            │  in BN254. Standard           │
                            │  Plonky3↔BN254 wrapping.      │
                            └─────────────┬─────────────────┘
                                          ▼
                            ┌───────────────────────────────┐
                            │  On-chain verifier            │
                            │  (smart contract, ~250K gas)  │
                            └───────────────────────────────┘
```

---

## Single-new-Merkle-per-step (paper-sanctioned variant of Construction 10.4)

Per WARP Construction 10.4 (lines 3683-3754), the prover does **two new
`MT.Commit` calls per fold step**:

- Step 2(c): `(rt_0, td_0) := MT.Commit((f_1, ..., f_ℓ_1))` — fresh stacked.
- Step 3(f): `(rt, td) := MT.Commit(f)` — merged output.

The arkworks reference does both (verified at `../ZK/warp/src/lib.rs:328`
and `:423`); our Plonky3 implementation matches.

These two commits **cannot** be combined into a single tree because of
Fiat–Shamir sequencing: `rt` depends on the merged `f`, which depends on
the §6.3 sumcheck, which depends on `τ`, which is sampled only after
`rt_0` is observed.

But the **second** commit (the merged-output commit) is unavoidable because
future fold steps will open it. The **first** commit (the fresh-stacked
commit) is only there because the protocol assumes raw witnesses as input
and has to commit *something* to the fresh codewords before sampling `τ`.

The WARP paper itself acknowledges a variant in the proof of Theorem 10.3
(lines 3911-3915):

> *"...the accumulation prover commits to the `ℓ_1` encoded witnesses
> via a single Merkle commitment with alphabet `F^ℓ_1` (by stacking the
> encoded witnesses), INSTEAD OF with `ℓ_1` Merkle commitments with
> alphabet `F`. Hence, the accumulation proof contains `t` authentication
> paths to this single Merkle commitment, as well as `t` authentication
> paths to the Merkle commitments in the `ℓ_2` input accumulators."*

So Construction 10.4 supports two interchangeable "shapes" for the fresh
inputs:
- (a) one stacked Merkle commit of alphabet `F^ℓ_1` — what the protocol
      writes down, what arkworks does, what we do.
- (b) `ℓ_1` separate Merkle commits of alphabet `F` — equally valid under
      Theorem 10.3.

**For pre-committed inputs (OpenVM segments, batched STARK proofs, any
upstream that produces RS-code commitments)**, shape (b) is the natural
fit — and crucially, **the `ℓ_1` commitments already exist**. WARP's fold
step doesn't need to build a new one. It just consumes them. That drops the
per-step prover work from "two new Merkle trees" to **one new Merkle tree**
(only `rt` for the merged output).

### What our current Plonky3 `WarpProver::prove` does

Per WARP step, two Merkle trees:
1. **`rt_0`** — F-stacked fresh codewords (`width = ℓ_1`, `height = n`).
   Used for shift-query openings *in this step*.
2. **`rt_merged`** — EF-merged codeword (`width = D` after flattening,
   `height = n`). Used for shift-query openings in *future* steps.

These are FS-sequential (`rt_merged` depends on the §6.3 sumcheck output
which depends on `τ` which depends on `rt_0` observation), so they can't
be combined into one tree with the current protocol order. The samply
profile shows Merkle as **~66% of WARP step CPU time**, so this matters.

### The OpenVM-style optimisation

In an OpenVM-style integration, **the fresh codewords are already
committed by the per-segment SWIRL pipeline** — each segment's `R_main_i`
is the same kind of object as our `rt_0` (Merkle root over an RS
codeword). So in OpenVM, `rt_0` is **not built by WARP at all**; the
prover just *uses* the segments' existing `R_main_i` commitments.

That eliminates one of the two trees per step, dropping per-step Merkle
work by **~50%**. WARP step prover would go from `47 ms → ~30 ms` at
`k = 4096` based on the profile breakdown.

### How to apply this in generic Plonky3

**Yes — it's an API change to `WarpProver::prove`** that switches our
implementation from shape (a) to shape (b) when inputs are pre-committed.
Today the signature is:

```rust
fn prove(challenger, fresh_witnesses: &[Vec<F>],
         prior_accumulators: &[Accumulator]) -> (Accumulator, WarpProof)
```

A "pre-committed inputs" variant would take:

```rust
fn prove_with_committed(
    challenger,
    fresh_committed: &[CommittedCodeword<F, MT>],   // (codeword, prover_data)
    prior_accumulators: &[Accumulator],
) -> (Accumulator, WarpProofWithoutFreshRoot)
```

where `CommittedCodeword` carries the codeword bytes + the `MT::ProverData`
needed to open shift queries against an externally-existing Merkle root.
The output proof drops the `rt_0` field (it equals the input commitments).

For the zkVM use case this is the natural shape — segments arrive
pre-committed by the SWIRL pipeline. For toy use (raw witnesses), the
existing API still works.

**Effort estimate**: ~150-200 LOC refactor in `WarpProver::prove`,
`WarpVerifier::verify`, and `WarpProof`. Plus an `OpenVmAdapter` that
bridges OpenVM's `R_main` + `StackedPcsData` into `CommittedCodeword`.
This corresponds to OpenVM's **A-Code-2** deliverable (per-segment output
→ WARP twin-constrained RS instance adapter, ~1-2 weeks).

This is a **clean Plonky3-side win that's worth doing regardless of OpenVM
integration**, since any pipeline that pre-commits its inputs (e.g., a
batch of pre-existing STARK proofs being aggregated) gets the 50% Merkle
saving for free.

---

## The per-step `VACC` requirement (and how to compress it)

WARP's verifier interface is `VACC(acc_i.x, x, acc_{i+1}.x, pf_{i+1})` —
**there is a per-step proof `pf` that must be checked** alongside `DACC` on
the final accumulator. From the WARP paper's knowledge-soundness statement:

> *"if `VACC(acc_i.x, x, acc_{i+1}.x, pf) = 1` AND `DACC(acc_{i+1}) = 1`,
> then the extractor outputs witnesses (w, acc_i.w) such that..."*

Both conditions are required. `DACC` alone gives you "the final accumulator
is internally consistent" — it does **not** give you "the chain that
produced it was valid". A malicious prover could hand-craft an arbitrary
`(rt, α, µ, β, η)` tuple and feed it to `DACC`; without checking each
step's `pf`, nothing prevents this.

So for `N` accumulated segments the proof obligations are:

```
N − 1 step VACC checks + 1 DACC at the root
```

For a **succinct verifier** (one externally-visible proof) these have to be
compressed. Two options:

### Option A — Flat root-verification AIR (recommended for bounded `N`)

One AIR set wrapping:
- `N − 1` copies of the WARP-step-`VACC` sub-circuit.
  Each copy verifies `(acc_i.x, acc_{i+1}.x, pf_{i+1})`. The trace links each
  step's output `acc_{i+1}.x` to the next step's input `acc_i.x`.
- 1 copy of the `DACC` sub-circuit on the final accumulator.

Total: `~N × (per-step-verifier constraints) + (decider constraints)`.

For `N = 150` and `~3-5K` constraints per `VACC`: `~600-750K` constraints
plus the decider's `~15-25` AIRs. Same order of magnitude as the existing
39-AIR root recursion circuit in OpenVM, just summed once instead of run
`N − 1` times. Wrapped by **one** SWIRL/STARK proof — that's the artifact
the halo2 wrap consumes.

This matches OpenVM's bounded-`N` segment count (`SegmentationLimits`) and
is the natural choice. The per-`VACC` cost is dominated by:
- §6.3 sumcheck verifier (degree-`D` round-poly Lagrange checks, `log_2 ℓ`
  rounds).
- §7.2 OOD + shift-query Merkle verification (`t × log n` Poseidon2 perms).
- §8.2 sumcheck verifier (`log_2 n` rounds × degree-2 evals).
- Final scalar consistency check.

### Option B — PCD-style accumulation of `VACC`s (unbounded `N`)

Each fold step's `PACC` *additionally* proves the prior step's `pf_i` would
`VACC`-accept. Standard accumulation-in-an-accumulation pattern (Halo,
ProtoStar). Final: one `DACC` proof at the root, no chain to verify
externally.

More work to design and prove sound. Useful only if `N` is unbounded
(arbitrary-length program execution). For zkVM use cases where `N` is
bounded by `SegmentationLimits`, Option A is simpler and equivalent in
externally-visible artifact shape.

### Why this is still a win vs recursive WHIR

The chain `VACC` requirement is **not** specific to WARP — every
accumulation scheme has it. The architectural advantage of WARP comes from
the **per-step verifier being tiny**:

```
                                  per-step verifier   N × per-step (final wrap)
Recursive WHIR/SWIRL (current):   ~50K constraints    149 × 50K ≈ 7.5M
                                  (Poseidon2-as-AIR
                                   + sumcheck-AIR
                                   + STIR-AIR)

WARP step VACC (new):             ~3-5K constraints   149 × 4K ≈ 600K
                                  (sumcheck + Merkle  → one bundled AIR set
                                   paths + scalar)      → one SWIRL proof
```

So the chain `VACC` checks survive into WARP, but they're **~10⁴× smaller
each** than the recursive WHIR equivalents — and the final wrap is one
bundled proof instead of `N` recursive proofs.

---

## Why we still need a root finalizer (revised)

**Can we have the WARP decider directly inside the halo2 wrapper?** No, not
practically. Here's why.

The WARP decider checks four things on `(acc.x, acc.w) = ((rt,α,µ,β,η), (f,w))`:

1. `rt == MerkleRoot(f)`
2. `f̂(α) == µ`
3. `Pb(β, w) == η`
4. `f == C(w)` (RS encoding)

A naive halo2 implementation that recomputes everything from `(f, w)`
literally would be infeasible — the `f == C(w)` check alone needs an
`O(n log n)` FFT-in-circuit (~500M BN254 constraints at production size,
vs. halo2's practical ~33M cap). **But that's not the natural WARP decider
design**, and the OpenVM doc (§11.3) makes this correction clearly:

> *"Earlier drafts flagged 'in-circuit NTT at n ~ 2²⁴ expands to ~16M
> constraints' as a major risk, assuming the decider literally recomputes
> `C(w)` in-circuit. **That is not the natural WARP decider design.**
> WARP's accumulator takes RS proximity spot-check queries at every fold,
> and distance preservation ensures the final accumulated `f` is δ-close
> to a valid codeword with high probability. The decider just needs
> point-wise spot-check consistency. Total: `O(λ · log n)` constraints."*

So the spot-check decider components are:

| Decider component | Cost in BabyBear AIR constraints |
|---|---|
| Spot-check `f[q] = C(w)` at `O(λ)` random positions | `O(λ · log n)` (one MLE-eval per query) |
| Merkle path verification per spot-check | `O(λ · log n)` Poseidon2 perms |
| `f̂(α) == µ` MLE evaluation | `O(log n)` |
| Bundled PESAT evaluation | `O(|p̂|)` |
| Merkle consistency for `R_main` + cached roots | `O(log n)` per root |
| Public-value marshalling | small |

Total: estimated **15-25 AIRs**, comparable in size to OpenVM's existing
39-AIR root recursion circuit. Wrappable in **one** SWIRL/STARK proof.

### So is the old `WhirFinalizer` needed?

**For OpenVM-scale production**: not in the form we built it. The natural
architecture is:

1. WARP accumulates segments → final accumulator state `(R_main, α, µ, P_b)`.
2. **Decider AIR set** (15-25 AIRs) verifies the spot-check + MLE +
   PESAT + Merkle checks against this state.
3. **Chain `VACC` AIR set** (`N − 1` copies × ~3-5K constraints each)
   verifies each fold step's `pf`.
4. ONE SWIRL/STARK proof wraps `(decider AIR set + chain VACC AIR set)`.
5. WHIR is used **once** as the PCS inside that SWIRL proof.

In this design the root finalizer is the **decider AIR set** plus the
SWIRL/WHIR-backed STARK wrap. The old Plonky3-side `WhirFinalizer`
prototype took a different approach: it committed `ŵ` to WHIR directly and
ran sumcheck bridges to reduce `f̂(α) = µ` and `Pb(β, w) = η` to opening
claims on `ŵ`. That is not a sound WARP finalizer as written because the
WHIR commitment is fresh and does not prove against the accumulator's
existing `rt`. It has therefore been removed from the public crate surface.

So: **WHIR is needed once, at the root, as the PCS inside the SWIRL proof
that wraps the decider AIR set.** It is not needed per-segment, not needed
per-fold, and not needed in the form the removed `WhirFinalizer` used it.

**For toy/research-scale prototypes**: use `WitnessFinalizer`, which is
linear-size but sound because the verifier re-runs the exact decider checks
on the transmitted `(f, w)`. A future succinct finalizer must be
precommitted: its proof has to bind to `acc.instance.rt` rather than create
a new unrelated WHIR commitment.

---

## What needs to be built — three concrete deliverables

### Deliverable 1: WARP-step-verifier-AIR

An AIR that re-runs `WarpVerifier::verify` in-AIR, attesting that one
accumulation step was valid. Specifically:

**Public inputs**:
- `prior_acc.x` (one or zero `AccumulatorInstance`s — `ℓ_2` of them).
- `fresh_count = ℓ_1` (number of fresh witnesses in this step).
- Per-fresh `µ_i` (the `f̂_i(0)` value, public).
- `new_acc.x` (the resulting accumulator instance).

**Witness**:
- The full step proof: sumcheck round polys (§6.3 + §8.2), OOD answers,
  shift-query Merkle openings, fresh codeword Merkle openings.

**AIR constraints**:
- Replay the Fiat-Shamir transcript (Poseidon2 hash chain).
- Verify §6.3 sumcheck rounds (degree-D round polys, Lagrange checks).
- Verify §7.2 OOD-sample consistency.
- Verify §7.2 shift-query Merkle paths (Poseidon2 verification).
- Verify §8.2 sumcheck rounds (degree-2).
- Final-scalar consistency check: `eq*(α) · µ = ...`.

**Estimated size**: per step, ~3-5K BabyBear AIR constraints.

**Reuses Plonky3 primitives**:
- `p3_poseidon2_air` — Poseidon2-as-AIR for the FS transcript and Merkle
  paths.
- A "sumcheck-verifier AIR" — likely needs to be written, but small
  (degree-2 sumcheck at log_n rounds is straightforward).
- The existing `WarpVerifier` Rust code is the spec; the AIR mirrors its
  steps.

**Estimated effort**: 2-3 weeks of focused engineering.

---

### Deliverable 2: Chain Aggregator AIR

Combine `N` invocations of the WARP-step-verifier-AIR + 1 invocation of the
root decider AIR into **one STARK**. Two implementation
strategies:

**(a) Flat AIR (simpler)**

One big AIR with `N` "step-verifier" sections + 1 "finalizer-verifier"
section. The trace links them: the `new_acc.x` of step `k` becomes the
`prior_acc.x` of step `k+1`.

- Trace size: `N × (per-step trace) + finalizer-verifier trace`.
- For `N = 16`, per-step ~5K constraints: total ~80-100K constraints.
- For `N = 100`: ~500K constraints. Still manageable.

This is the natural choice if `N` is bounded and known at compile time.

**(b) PCD recursion (more scalable)**

Each "wrapper step" is a small AIR that verifies one WARP step + the prior
wrapper's STARK proof. Recursive STARK chain.

- Per-wrapper-step constraint count: `WARP-step-verifier (~5K) +
  inner-STARK-verifier (~30K) ≈ 35K`.
- Total work: `N × 35K = O(N × 35K)` aggregator work. (Note: the inner
  STARK verifier is unavoidable in PCD.)
- Output: 1 final wrapper STARK.

Trade-off: PCD scales to arbitrary `N` but each step pays the inner STARK
verifier cost. For modest `N` (≤ 100), the flat AIR is faster.

**Recommendation**: start with (a) flat AIR for the zkVM use case (segments
are bounded per program), keep (b) as future work if needed.

---

### Deliverable 3: halo2 wrap (mostly standard)

Wrap the final aggregator STARK in a halo2 SNARK over BN254. This involves:

- A halo2 circuit implementing the STARK verifier (sumcheck, FRI/WHIR query
  verification, Poseidon2-over-BabyBear-in-BN254).
- Field emulation for BabyBear in BN254 (each BabyBear op is 5-20 BN254
  constraints).

This is **the same problem the recursive WHIR pipeline already solves** —
both pipelines need a "STARK verifier in halo2" final wrap. The structure of
the wrap is identical; only the inner STARK differs (ours is the chain
aggregator, theirs is a recursive WHIR).

Plonky3 already has Poseidon2 implementations and sumcheck verifier
patterns. Building the halo2 wrap is well-trodden ground; multiple zkVM
projects (RISC-Zero, SP1, Plonky3-based) have done it. Estimated effort:
2-4 weeks if starting fresh, less if reusing existing patterns.

---

## Engineering Roadmap

| Phase | Deliverable | Effort | Dependencies |
|---|---|---|---|
| 0 | WARP accumulation + Plonky3 prototype (DONE) | — | — |
| 0.5 | `prove_with_committed` API refactor (single-Merkle-per-step) | 1 week | — |
| 1 | WARP-step-`VACC` AIR | 2-3 weeks | Plonky3 AIR, Poseidon2-AIR |
| 2 | Spot-check decider AIR set | 4-6 weeks | Plonky3 AIR, sumcheck-AIR, MLE-eval-AIR |
| 3 | Root-verification AIR (flat: N copies of (1) + (2)) | 1 week | (1) + (2) |
| 4 | SWIRL/STARK proof of (3) | 1 week | (3) — uses WHIR once as PCS |
| 5 | Halo2 wrap of (4) | 2-4 weeks | (4), Plonky3↔BN254 patterns |
| 6 | End-to-end zkVM integration | 2-3 weeks | (5), zkVM AIR |

**Total: ~12-18 weeks of focused engineering** to get from current state to
a production-ready WARP-based zkVM aggregation pipeline.

**For OpenVM-specific scoping**, see `Openvm.pdf` §15 (Updated Project
Timeline) — it maps these same deliverables onto OpenVM's `stark-backend`
and `openvm-recursion-circuit` interfaces with finer-grained `C-Math-*` and
`A-Code-*` items.

For comparison, building the equivalent **recursive WHIR pipeline from
scratch** (which Plonky3 doesn't ship) would require:

- WHIR-verifier-as-AIR: ~50K constraints, ~6+ months engineering (Poseidon2
  + STIR-queries-as-AIR + sumcheck-verifier-AIR + Merkle-path-AIR + careful
  field emulation).
- Recursive STARK aggregation orchestration: ~1-2 months.
- halo2 wrap: same 2-4 weeks.

So the WARP pipeline is **~3-5× less engineering work** than the
equivalent recursive WHIR pipeline, on top of being faster at runtime.

---

## Open Questions

1. **Field for the aggregator STARK**: BabyBear (matches the segments) or
   Goldilocks (potentially faster Merkle)? Trade-off: field-emulation cost
   in halo2 vs. sumcheck efficiency.
2. **Flat AIR vs. PCD recursion** for the chain aggregator — depends on the
   maximum expected `N` and the cost of the inner STARK verifier in
   Plonky3's setup.
3. **Cap on `ℓ`**: bigger `ℓ` per WARP step amortises step-fixed cost
   better, but each step's working set scales linearly. For zkVM with
   `k = 2^20`, `ℓ = 8` or `16` is likely the sweet spot (per the bench).
4. **Succinct root-finalizer design**: the removed `WhirFinalizer` created a
   fresh WHIR commitment, so the replacement must instead prove decider
   checks against `acc.instance.rt`. The recommended path is a decider AIR set
   wrapped once with SWIRL/WHIR; an alternative precommitted WHIR adapter is
   research work and must preserve that binding.

---

## Soundness Notes

The chain of WARP step proofs is FS-bound: each step's challenges are
derived from the prior accumulator's instance. Knowledge soundness of the
overall accumulation comes from the combined soundness of:

1. Each WARP step's verifier (sumcheck + Merkle openings).
2. The root decider AIR/STARK (final accumulator checks against `rt`).
3. The chain aggregator (re-runs all step-verifiers in-AIR).

The aggregator AIR + root decider together attest that the entire
accumulation chain was valid and the final accumulator's decider check
passes. Halo2 wraps this single attestation. The on-chain verifier checks
**one halo2 proof** that compresses the entire `N`-segment program execution.

No new cryptographic assumptions vs. recursive WHIR — both rely on
Fiat-Shamir + sumcheck + RS-code soundness. The difference is purely
in the **aggregation strategy**: WARP uses linear-time accumulation +
end-of-chain verification, recursive WHIR uses per-step in-circuit
verification.

---

## TL;DR

To get a **single proof per zkVM program execution wrapped in halo2** using
WARP instead of recursive WHIR, we need three new pieces on top of the
already-implemented WARP accumulation:

1. **WARP-step-verifier-AIR** (~3-5K constraints/step, 2-3 weeks).
2. **Chain aggregator** combining `N` step-verifiers + the root decider
   verifier (~1 week, flat AIR).
3. **Halo2 wrap** of the aggregator STARK (~2-4 weeks, standard pattern).

The old `WhirFinalizer` should stay dropped. A root finalizer is still
unavoidable, but it should be a decider AIR/STARK or a future precommitted
WHIR proof that binds to the accumulator root.

Net result: a **5-10× faster off-chain prover** than recursive WHIR for the
same zkVM aggregation work, with a halo2 wrap of comparable size, built with
~3-5× less new engineering (because the WARP-step verifier is much smaller
than the WHIR verifier in-AIR).
