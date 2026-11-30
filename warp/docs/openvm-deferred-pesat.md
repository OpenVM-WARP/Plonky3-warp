# OpenVM Deferred-Verifier PESAT Boundary

This note fixes the integration boundary between OpenVM deferred segment
proofs and the Plonky3 WARP machinery.

## What WARP Should Accumulate

WARP accumulates PESAT source instances. For OpenVM, the source instance should
not be the raw VM trace and should not be the list of deferred opening claims
alone. The source relation is:

```text
R_OpenVM-deferred-algebraic-verifier
```

One fresh WARP instance corresponds to one OpenVM segment and proves that there
exists an accepting non-PCS algebraic verifier transcript for that segment.

The WARP accumulator should therefore take externally committed fresh
codewords whose messages encode the PESAT witness for one segment:

```text
w_s =
  GKR/LogUp proof messages,
  batch-constraint proof messages,
  stacking-reduction proof messages,
  auxiliary low-degree variables needed to keep verifier equations
  constant-degree.
```

The verifier-visible explicit PESAT instance is:

```text
x_s =
  segment id / ordering data,
  vk digest and segment public values,
  trace metadata and commitment descriptors,
  Fiat-Shamir challenges or low-degree challenge auxiliaries,
  deferred opening claims O_s = {(commitment, column, point, value)}.
```

This is why `ExternalCommittedCodeword::explicit_instance` exists: externally
committed source codewords need to bind `x_s` into the WARP transcript and into
`beta = (tau, x_s)`. The root API to use is the externally committed batched
path:

```text
WarpRootProver::prove_external_linear_chain_accumulator_batched
WarpRootVerifier::verify_external_linear_chain_accumulator_batched
```

For arity 8, the linear chain schedule is:

```text
step 0: 8 fresh
step i>0: 7 fresh + 1 prior accumulator
```

## What the PESAT Constraints Check

The PESAT system is a fixed constant-degree polynomial system:

```text
p_OpenVM-defer(x_s, w_s) = 0
```

It is the arithmetization of the native verifier function
`verify_deferred_segment_algebraic`, not of WHIR or Merkle verification.

Concretely it checks:

- proof shape and public metadata consistency;
- transcript-derived algebraic challenges, represented with low-degree
  auxiliary constraints where needed;
- GKR/LogUp verifier equations;
- batch-constraint verifier equations;
- stacked-reduction verifier equations;
- the claim-interface equations ensuring the deferred opening values in
  `O_s` are exactly the values used by the terminal algebraic checks.

High-degree verifier expressions, such as equality-polynomial products, must
not be expanded naively in all challenge variables. Use one of:

- fixed challenge coefficients in the concrete instance;
- auxiliary recurrence variables such as `e_{i+1} = e_i * l_i`;
- precomputed linear coefficients in `x_s`, with the outer transcript binding
  their derivation.

## What Stays Outside PESAT

The following are not part of `p_OpenVM-defer`:

- Merkle authentication;
- hash/serialization checks;
- Fiat-Shamir byte-level derivation;
- WHIR verification;
- authentication of the deferred opening claims against committed OpenVM
  trace/codeword tables.

Those are handled by the root linear-opening layer. In the current OpenVM
prototype this is represented by `prove_openvm_warp_root` and
`verify_openvm_warp_root`, which compile deferred claims into a WHIR-backed
linear-sigma opening proof. That path authenticates:

```text
forall (a, t, v) in O_s: f_a(t) = v.
```

## Composition Claim

An accepted OpenVM WARP proof should mean:

```text
WARP accepts all p_OpenVM-defer(x_s, w_s) = 0 instances
AND the WHIR root proof authenticates every deferred opening in all O_s
AND OpenVM segment continuity/public-value checks accept.
```

Soundness is therefore the composition of WARP soundness for the deferred
algebraic-verifier PESAT, WHIR/root opening soundness, OpenVM's algebraic
reduction soundness, and the BCS/MMCS/Fiat-Shamir assumptions.

