# WHIR-Backed WARP Root Proof

## Status and Novelty

This note documents the proof path implemented in `p3-warp` for the benchmark
named:

```text
WHIR-backed WARP root vs N full WHIR PCS comparison
```

The construction is best described as a **Plonky3-native transparent
succinct proof for a WARP accumulation transcript**, built by composing two
paper-backed ingredients:

- WARP's accumulation verifier and final decider structure from `WARP.txt`,
  especially Construction 10.4.
- WHIR's compiler idea from Sigma IOPs to constrained Reed-Solomon proximity
  proofs from `WHIR.txt`, especially Section 2.2 and Section 7.

It is not a theorem stated verbatim in either paper. The novel engineering
piece is the specialization that records WARP `VACC`/`DACC` algebraic oracle
obligations and compiles them into one direct batched linear-Sigma reduction,
then binds the residual opening with WHIR. The soundness argument is therefore
a composition argument: WARP gives the accumulation relation, the root IOP
recorder preserves the verifier obligations, the linear-Sigma reduction is
Fiat-Shamir bound, and WHIR supplies the constrained-RS/proximity opening
soundness.

Do not market this as a new cryptographic theorem without an independent
paper proof. It is a paper-compatible protocol construction and a concrete
implementation suitable for experiments and further review.

## Goal

Given `N` segment witnesses, prove in one transparent proof that:

1. every WARP accumulation step verifier check `VACC` accepts;
2. the final WARP decider/finalizer check `DACC` accepts;
3. all oracle claims made by these checks are bound to committed RS oracles.

The verifier should not receive the long accumulated witness or the full
native decider witness. It should verify a succinct transcript plus WHIR
opening/proximity evidence.

## Paper Anchors

From `WARP.txt`:

- An accumulation scheme is `(PACC, VACC, DACC)`: the prover updates an
  accumulator, `VACC` checks each update using only public instance parts, and
  `DACC` decides the final accumulator.
- Construction 10.4 specifies WARP in the random oracle model. The prover
  commits to fresh encoded witnesses, runs the constrained-code accumulation
  sumchecks, commits to the folded output, derives OOD and shift queries, and
  emits the final accumulator plus proof.
- The proof of Theorem 10.3 explicitly relies on the WARP IOR, Merkle
  extraction, and Fiat-Shamir security. It also highlights the stacked fresh
  commitment optimization: fresh encoded witnesses may be committed as one
  batched Merkle object rather than many independent roots.

From `WHIR.txt`:

- Section 2.2 describes compiling Sigma IOPs into IOPs by sending RS encodings
  of polynomial messages and using constrained-RS proximity tests.
- The same section states the relevant composition principle: completeness and
  soundness follow from the Sigma IOP and the multi-constrained RS IOPP.
- Section 7 gives optimized compilers using one constrained-RS test for linear
  Sigma IOPs, and a sumcheck step to linearize more general Sigma IOP queries.
- WHIR provides the constrained-RS/proximity proof layer used to bind the final
  residual opening to committed oracles.

## Implemented Protocol Shape

The implemented root proof is centered around:

- `NativeWarpWhirRootProofSystem::prove`
- `NativeWarpWhirRootProofSystem::verify`
- the direct batched path `try_prove_direct_batched_root`
- the benchmark builder `build_warp_whir_root_bundle`

The root proof has four conceptual stages.

### 1. Run WARP and Record the Root IOP

The prover runs the WARP accumulation chain normally. Instead of treating
`VACC` and `DACC` as opaque Rust checks, the code records every oracle
obligation they create:

```text
oracle id
oracle field: base or extension
commitment metadata
opening point
claimed value
```

Fresh segment messages are committed through a WHIR message-domain PCS.
When possible, all fresh base messages are placed under one shared
multi-column MMCS/WHIR root. Each logical WARP oracle is still transcript-bound
with `(root, column, width)`, so swapping columns changes the Fiat-Shamir
input.

Accumulator and finalizer oracles stay separately committed. Packing them into
an earlier shared root would be unsound because they depend on challenges
sampled after earlier commitments.

### 2. Check the Recorded Claims Against the Witness

Before producing a proof, the prover checks that every recorded claim is true
for its witness values. This is not a soundness assumption; it prevents the
honest prover path from proving an inconsistent transcript and keeps later
errors localized.

Verifier soundness does not rely on this local check. The verifier reconstructs
the public commitments and claims and replays the same reductions.

### 3. Direct Batched Linear-Sigma Reduction

For all touched WARP root oracles, the prover constructs compact linear-Sigma
statements. Each statement expresses the WARP claim as a linear constraint on
the committed message polynomial:

```text
sum_b a_j(b) * f_j(b) = sigma_j
```

The direct batched reduction samples Fiat-Shamir challenges and combines all
statements into one virtual opening claim:

```text
g(r) = v

where g = sum_j rho_j * f_j
```

The verifier can recompute the same `rho_j`, point `r`, and value `v` from the
public commitments, public WARP claims, and the reduction proof. If any WARP
claim is changed, the virtual opening claim changes and verification fails.

### 4. WHIR Binds the Residual Opening

The final virtual opening is proved with WHIR:

```text
open_grouped_batched_deferred(
    grouped committed oracles,
    r,
    v
)
```

This proof does not create an uncommitted virtual root for `g`. Instead, WHIR's
initial query layer opens the original roots and recombines the opened rows
with the Fiat-Shamir coefficients. For shared fresh roots, one MMCS batch
opening authenticates all opened columns for a queried row.

The verifier calls:

```text
verify_batched_deferred(grouped roots, r, v, whir_proof)
```

which checks the WHIR transcript, Merkle/MMCS openings, and recombination.

## Transcript Order

The proof relies on the following binding order:

1. Public WARP commitments and claim metadata are absorbed.
2. The compact batched root reduction samples its challenges.
3. The reduction emits one residual opening claim.
4. WHIR proves that this residual opening is consistent with the already
   absorbed roots.

For shared fresh roots, the shared commitment itself is created without
sampling OOD points. OOD sampling occurs only when the virtual polynomial is
known during the grouped opening. This avoids binding a root to challenges for
the wrong polynomial.

Accumulator roots are not globally pre-packed with fresh roots, because their
messages are challenge-dependent. They must be committed only after the WARP
state that defines them is fixed.

## Soundness Sketch

Assume:

- the WARP implementation faithfully implements the RS/twin-constrained
  `VACC` and `DACC` checks;
- the challenger is modeled as Fiat-Shamir/ROM with domain separation;
- the MMCS has the expected binding/extraction property;
- WHIR's constrained-RS/proximity and batched opening checks are sound for the
  chosen parameters;
- the base field / extension field parameters meet the WARP and WHIR security
  requirements.

Then an accepting proof implies:

1. The verifier reconstructed a well-formed WARP root transcript. Duplicate
   oracle ids, unknown oracle ids, wrong field tags, wrong lengths, and trailing
   proof objects are rejected.
2. The compact batched reduction is valid. Therefore the public WARP oracle
   claims reduce to a single residual claim for a Fiat-Shamir-random virtual
   polynomial.
3. WHIR verifies that the residual claim is consistent with committed RS
   oracles. A prover cannot change the residual value without either breaking
   the linear-Sigma reduction or opening committed oracles inconsistently.
4. The recorded WARP claims include all `VACC` and final `DACC` obligations.
   Therefore accepting the root proof means the full WARP chain and final
   decider accepted, except with the combined soundness errors of WARP, WHIR,
   MMCS binding, and Fiat-Shamir.

This is why checking only the final native decider would be insufficient: a
malicious prover could fake prior folding steps and provide a final object that
passes a local check. The root proof prevents that by proving the entire chain
of verifier obligations, not just the terminal object.

## What This Proves and What It Does Not Prove

This proof is succinct with respect to the long WARP witnesses and codewords:
the verifier checks a transparent proof and a small number of WHIR/MMCS
openings instead of reading the full folded witness.

It is not:

- a Halo2/onchain proof;
- a proof of a zkVM AIR execution by itself;
- a replacement for the upstream segment relation unless the segment witnesses
  are the relation being accumulated;
- a peer-reviewed new cryptographic theorem.

For the intended zkVM aggregation use case, the clean target comparison is:

```text
N segment proofs + recursive aggregation
    versus
N segment witnesses/commitments + WARP root proof + final wrapper
```

The current benchmark compares against `N` full WHIR PCS proofs without
recursive aggregation. That is useful as a lower-bound baseline for WHIR, but
it is not the full recursive zkVM aggregation cost.

## Test Coverage

The current targeted tests cover:

- honest WARP root proof verification;
- rejection of tampered WARP step proofs;
- rejection of tampered finalizer proofs;
- rejection of tampered fresh commitments;
- rejection of tampered step accumulator instances;
- rejection of tampered finalizer terminal values;
- rejection of bad accumulator opening claims;
- rejection of changed shared-root columns;
- rejection of wrong shared WHIR batching coefficients.

Useful commands:

```text
cargo test -p p3-warp --features parallel root_proof
cargo test -p p3-warp --features parallel whir_native_root
cargo test -p p3-warp --features parallel whir_warp_finalizer
cargo test -p p3-whir test_whir_shared_base_batched_deferred_end_to_end
```

## Benchmark Interpretation

The canonical research-grade project report is the LaTeX document
`docs/warp-whir-root-proof.tex`.

In the benchmark table:

- `WHIR lane` is `N` full WHIR PCS commit/open proofs plus verifications.
- `WARP lane` is one WARP root proof for all steps plus finalizer obligations.
- `WHIR opens = 1` means the direct batched root path was used: all WARP root
  claims were reduced to one WHIR batched residual opening.

Seeing WARP prove time around `1.4x-1.6x` of `N` independent WHIR PCS proofs is
coherent. This baseline does not include recursive WHIR aggregation, so it is
already favorable to the WHIR side for the final zkVM target.
