# Sound plan to close the UD-regime end-to-end proof gaps

This plan supersedes the earlier versions.  It is intentionally conservative
with respect to `WARP.txt` and `WHIR.txt`: it closes only the gaps that are
actually closed by the source papers plus deterministic transcript/commitment
bookkeeping, and it leaves the remaining obligations explicit.

## Executive conclusion

In the unique-decoding (UD) regime, WHIR closes the **preselection/list
adaptivity** gap because the nearby constrained-RS codeword is unique.  It does
**not** prove full table/codeword equality.  Therefore the end-to-end theorem
must not delete exactness/alphabet/finalizer obligations globally.

The sound theorem we should implement is:

> **UD opened-shift theorem.**  WARP still runs its native OOD/MLE machinery:
> the OOD answers \(\nu_1,\ldots,\nu_s\), the batched multilinear-claim
> sumcheck, and the carried accumulator target \(\mu=\widehat f(\alpha)\) stay
> inside the source-WARP transcript and are charged to WARP's
> \(\kappa_{\mathrm{ACC}}\).  The projected source-WARP transcript still
> contains valid WARP shift-query leaf openings.  The root layer reuses those
> authenticated values and proves the corresponding WHIR linear/index claims.
> For those opened positions, full-table exactness can be replaced by a
> deterministic **queried-agreement** lemma.  The theorem remains conditional on
> terminal-finalizer soundness and on any base-field alphabet mechanism needed
> for base witnesses.  MLE claims introduced by the root or finalizer layer
> beyond WARP's native OOD/MLE claims are outside this theorem unless a separate
> protocol proves them.

This gives a research-grade UD theorem without pretending that WHIR proximity
implies exact committed-table equality.  The load-bearing implementation check
is that the root/finalizer layer records no MLE claims beyond WARP-native
claims.  The theorem below should be used only after that condition has been
verified for the concrete construction.

## Source facts used

### WHIR

- WHIR unique decoding uses the strict half-distance regime:
  \[
    \delta < \delta_C/2.
  \]
  WHIR Lemma 4.10 proves mutual correlated agreement in this regime, and the
  proof uses \(|\Lambda(C,f,\delta)|\le 1\) because \(\delta<\delta_C/2\).
- For \(\RS[\K,L,m]\), the relative distance is \(1-\rho\), where
  \(\rho=2^m/|L|\).  Thus the root UD condition is
  \[
    \delta < (1-\rho)/2.
  \]
- WHIR proximity gives a unique nearby constrained-RS codeword in UD.  It does
  not imply the committed table equals that codeword at every coordinate.

### WARP

- WARP `V_ACC` opens the committed oracle table at the shift-query positions.
  In Construction 10.4, the verifier checks Merkle openings under the relevant
  root and uses the opened values to derive the shift-query values in the
  second sumcheck.
- WARP's codeword-batching step also includes OOD MLE answers
  \(\nu_1,\ldots,\nu_s\) at non-Boolean points and the carried output
  \(\mu=\widehat f(\alpha)\).  These are structural WARP claims; they are not
  removed by the root layer and remain covered by WARP's own IOR soundness
  terms inside \(\kappa_{\mathrm{ACC}}\).  More precisely, WARP
  Theorem~10.3 is applied to the projected source-WARP transcript whose
  \(IOR_{\mathrm{WARP}}\) includes Construction~8.2's OOD/multilinear-claim
  batching rounds; those RBR/Fiat--Shamir losses are part of
  \(\kappa_{\mathrm{ACC}}\), not a new root-layer agreement term.
- In WARP's formalism, an in-domain index opening is the Boolean-point special
  case of an MLE claim:
  \[
    u(x)=\widehat u(\mathrm{binary}(x)).
  \]
  We separate `RsCodewordIndex(x)` only because WARP additionally authenticates
  the table leaf at \(x\) by MMCS, while a general OOD MLE point has no such
  leaf opening.
- WARP Theorem 10.3 is applied only after a projected execution is a valid
  source-WARP transcript with valid commitment/opening objects.  In particular,
  any source-WARP shift opening used in the theorem must still be present in, or
  deterministically reconstructible from, the projected transcript.
- WARP Definition 10.2 uses a relaxed decider for knowledge soundness, but this
  does not remove the need for the projected verifier transcript to use values
  that are actually opened from the committed tables.
- WARP Construction 10.4 displays a beta-coordinate order that differs from
  the PESAT evaluation order used elsewhere.  A fixed coordinate permutation is
  harmless algebraically if the byte encoding is fixed by the protocol.
- WARP's Fiat--Shamir loss is internal to \(\kappa_{\mathrm{ACC}}\).  Any
  additional Fiat--Shamir loss for the root/WHIR transcript is a separate term
  \(\kappa_{\FS}^{\mathrm{root}}\), and the transcripts must be domain
  separated.

## Main mathematical corrections

### 1. Use strict UD radius

Replace any weak boundary condition
\[
  \delta \le (1-\rho)/2
\]
with the strict WHIR-compatible condition
\[
  \delta < (1-\rho)/2.
\]

Add or keep:

```latex
\begin{definition}[Unique-decoding root regime]
\label{def:root-ud-regime}
The root proof is in the unique-decoding regime if the WHIR proximity
parameter satisfies
\[
  \delta < \frac{\delta(C)}2 = \frac{1-\rho}{2},
  \qquad \rho=\frac{2^m}{|L_{\mathrm{root}}|}.
\]
The relevant \(\delta\)-agreement list for each committed root oracle has size
at most one.  The WHIR mutual-correlated-agreement hypotheses for this
unique-decoding use are supplied by WHIR Lemma~4.10 and Corollary~4.11 rather
than the Johnson/list-decoding conjectural regime; any source-theorem list-size
parameter not governed by this unique-decoding condition must be stated
separately.
\end{definition}
```

### 2. Keep the UD preselection lemma

This part is source-grounded and should remain:

```latex
\begin{lemma}[Unique decoding fixes the root codeword]
\label{lem:ud-preselection}
In the unique-decoding root regime,
\[
  \epsilon_{\mathsf{preselect}}=0.
\]
\end{lemma}
```

Proof idea: for each committed table, the \(\delta\)-list has size at most one.
The WHIR-selected codeword is therefore determined by the table and public
parameters, not by later root batching challenges.

### 3. Do not delete exactness globally

Do **not** claim:

```text
WHIR UD + WARP relaxed decider => R_exact is unnecessary.
```

That is false.  WHIR UD gives uniqueness of the nearby codeword, not equality
between the committed table \(f\) and the extracted codeword \(\cw\).  A WARP
Merkle opening authenticates \(f[x]\), while a WHIR root linear claim may prove
\(\cw[x]\).  These can differ unless a bridge ties them together.

The correct replacement is narrower: **opened-position queried agreement**.

### 4. Replace full-table exactness only for opened shift/index claims

Add a deterministic bridge for WARP shift/index claims at positions that WARP
already opens under the same root.  This does not remove WARP's native OOD MLE
claims, and it does not eliminate the source-WARP shift opening object needed
for the projection to WARP Theorem~10.3; it only proves that the WHIR linear
claim uses the same shift-query leaf value that WARP already authenticates.

```latex
\begin{definition}[Opened-shift root relation]
\label{def:opened-shift-root-relation}
The opened-shift root relation records the WARP shift-query claims
\(\mathsf{RsCodewordIndex}(x)\) for positions \(x\) that appear as WARP
shift-query positions and are authenticated by the same MMCS opening under the
same root used by the WARP verifier replay.  Such a claim is the
WARP \(\mathsf{Mle}(\mathrm{binary}(x))\) constraint specialized to a Boolean
point and backed by an actual Merkle/MMCS leaf opening.

WARP-native OOD MLE answers \(\nu_1,\ldots,\nu_s\), the multilinear-claim
batching sumcheck, and the carried target \(\mu=\widehat f(\alpha)\) remain in
the source-WARP transcript and are handled by WARP Theorem~10.3 through
\(\kappa_{\mathrm{ACC}}\).  They are not re-proved by the root opened-shift
relation.  Additional root/finalizer MLE claims not present in WARP's native
transcript are outside this relation.
\end{definition}
```

Add the interface invariant:

```latex
\begin{definition}[Shared MMCS opening invariant]
\label{def:shared-mmcs-opening}
For every recorded \(\mathsf{RsCodewordIndex}(x)\) claim, the value used by the
root proof is the same field element authenticated by WARP \(V_{\mathrm{ACC}}\)
under the same MMCS root and the same leaf position \(x\).
\end{definition}
```

Then prove:

```latex
\begin{lemma}[Queried agreement for opened shift claims]
\label{lem:index-agreement}
Assume the shared MMCS opening invariant and condition on the complement of the
MMCS binding/extraction failure event.  For every recorded opened-shift claim,
the committed table value and the WHIR-extracted codeword value agree at that
queried position:
\[
  f_j[x] = \cw_j[x].
\]
\end{lemma}
```

Proof idea:

- WARP verifies an MMCS opening of \(f_j[x]\) under \(rt_j\).
- The root proof uses that same authenticated value as the target of the
  index claim.
- The root linear proof proves \(\cw_j[x]\) equals that target.
- MMCS binding prevents two different authenticated values for the same root
  and position.

This discharges the index part of the old exact-codeword requirement without a
new statistical term, for the opened shift positions only.  It does **not**
prove full-table equality and it does **not** apply to WARP OOD points that are
not opened table leaves.

### 5. Keep WARP-native OOD/MLE claims inside \(\kappa_{\mathrm{ACC}}\)

Do **not** add a generic `mle-agree` lemma.  Sampling agreement at a few
in-domain points does not prove an arbitrary codeword-MLE claim
\[
  \widehat{\cw}(z)=y.
\]

For this plan, distinguish two classes of MLE claims.

1. **WARP-native OOD/MLE claims.**  These include the OOD answers
   \(\nu_1,\ldots,\nu_s\), the second WARP multilinear-claim batching
   sumcheck, and the carried accumulator target \(\mu=\widehat f(\alpha)\).
   They are part of the source-WARP transcript and are covered by WARP
   Theorem~10.3 because the projected transcript contains WARP's own
   Construction~8.2 OOD/multilinear-claim batching subprotocol.  Hence their
   soundness loss is already included in \(\kappa_{\mathrm{ACC}}\).  The root
   layer does not replace them and does not add an `epsilon_agree` term for
   them.

2. **Non-WARP-native MLE claims.**  These are any additional MLE claims
   introduced by the root layer or by a finalizer beyond WARP's native
   transcript.  They are not covered by the opened-shift queried-agreement
   bridge.

If future work wants non-WARP-native MLE claims, it needs a separate protocol
proving one of the following:

- actual openings sufficient to bind the claimed MLE value to the committed
  table;
- a PCS/IOP argument for the MLE claim;
- full exact table/codeword equality;
- or another formally proved bridge with its own error term.

Do not include a Version-G theorem with an `epsilon_agree` sampling bound until
such a protocol exists.  The main theorem below assumes the root/finalizer
layer introduces no non-WARP-native MLE claims.  This is the main construction
audit item: for the concrete protocol, point to the section that enumerates the
recorded root/finalizer claims and check that each MLE claim is WARP-native, or
else move it outside the theorem.

### 6. Keep base-field alphabet as an explicit obligation

Do **not** claim typed base commitments alone make
\(\epsilon_{\mathsf{alphabet}}=0\).

Typed base commitments prove the committed table entries lie in \(\F\).  They
do not, by themselves, prove that the WHIR-extracted \(\K_{\mathrm{root}}\)
message is the scalar extension of an \(\F\)-message, unless the extracted
codeword is sufficiently identified with the typed table.

For the opened-shift theorem, keep:

```latex
\epsilon_{\mathsf{alphabet}}
```

unless the paper adds a real alphabet/subfield lemma.  A valid future alphabet
lemma may use one of:

- full exact table/codeword equality with a typed \(\F\)-valued table;
- an \(\F\)-linear decoder/projection plus enough \(\F\)-valued constraints to
  force the extracted message into \(\F^k\);
- an explicit subfield proof.

The opened-shift queried-agreement lemma does not discharge
\(\epsilon_{\mathsf{alphabet}}\): it only identifies opened table leaves with
their WHIR linear/index targets.  Alphabet soundness is a statement about the
extracted message or full codeword, not only the opened shift positions.

### 7. Keep finalizer soundness modular

Do **not** state a generic PESAT finalizer theorem.  WARP PESAT is an arbitrary
constant-degree polynomial family; a generic \(m_{\mathrm{PESAT}}\)-round
sumcheck over constraint indices is not automatically a complete finalizer.

Keep a modular finalizer definition:

```latex
\begin{definition}[Finalizer soundness error]
\label{def:finalizer-error}
\(\epsilon_{\mathrm{FIN}}\) is the soundness error of the configured finalizer
for the terminal \(D_{\mathrm{ACC}}\) relation
\[
  (rt,td)=\mathsf{MT.Commit}(\cw),\qquad
  \cw=C(\msg),\qquad
  \widehat\cw(\alpha)=\mu,\qquad
  P_b(\beta,\msg)=\eta.
\]
For a concrete finalizer, \(\epsilon_{\mathrm{FIN}}\) must be proved from that
finalizer's sumcheck, PCS/opening, Fiat--Shamir, and relation-specific
soundness terms.
\end{definition}
```

A concrete Boolean/PESAT finalizer can be added later only after defining the
specific relation, evaluation protocol, and message-opening mechanism.

### 8. Fix one Fiat-Shamir schedule; do not prove no-loss equivalence

Do **not** claim that the prover-side and verifier-side WARP schedules are
equivalent with no loss because \(\mu_i\) is determined by the oracle.  In the
ROM, a challenge depending on \(\mu_i\) versus not depending on \(\mu_i\) is a
real schedule difference.

Use one fixed schedule as the protocol convention.  The safest wording is:

```latex
\begin{remark}[Fiat--Shamir schedule convention]
\label{rem:fs-convention}
The protocol fixes a single WARP Fiat--Shamir order and both prover and
verifier use that order.  WARP Theorem~10.3 is invoked for this fixed
transcript convention.  If an implementation uses a different ordering of
\(rt_0\), \((\mu_i)_i\), and \((\tau_i)_i\), a separate ROM schedule lemma is
required.
\end{remark}
```

If the code uses the prover-side order, state that order.  If the code uses the
verifier-side order, state that order.  Do not try to support both without a
formal ROM lemma.  Also state that WARP's Fiat--Shamir loss remains inside
\(\kappa_{\mathrm{ACC}}\), while
\(\kappa_{\FS}^{\mathrm{root}}(t_{\FS}^{\mathrm{root}})\) covers only the
additional root/WHIR Fiat--Shamir transcript, under an explicit domain
separation convention.

### 9. Keep \(\Pi_\beta\) as an algebraic transport lemma only

The beta permutation is valid algebraically:

```latex
\begin{lemma}[\(\Pi_\beta\) transport preserves PESAT equations]
\label{lem:pibeta}
Let \(\Pi_\beta(\tau,x)=(x,\tau)\).  Define
\[
  P_b^{\mathrm{int}}((\tau,x),w)
  =
  P_b^{\mathrm{WARP}}(\Pi_\beta(\tau,x),w).
\]
Applying \(\Pi_\beta\) consistently to fresh \(\beta_i\), to the interpolated
\(\widehat B(I)\), and to the terminal \(\beta\) preserves all PESAT and
terminal-decider equations.
\end{lemma}
```

Also add:

```latex
\begin{remark}[Beta byte encoding]
The algebraic permutation does not make the Fiat--Shamir byte strings equal.
The protocol fixes one byte encoding for \(\beta\); the permutation is used
only when comparing the internal notation to WARP's displayed coordinate
order.
\end{remark}
```

## Correct main theorem to implement

Implement the restricted opened-shift theorem as the main end-to-end theorem:

```latex
\begin{theorem}[End-to-end WARP/WHIR knowledge soundness in the UD opened-shift regime]
\label{thm:e2e-opened-shift}
Assume:
\begin{enumerate}
  \item the unique-decoding root regime
  \(\delta < (1-\rho)/2\);
  \item the opened-shift root relation of
  Definition~\ref{def:opened-shift-root-relation};
  \item the shared MMCS opening invariant of
  Definition~\ref{def:shared-mmcs-opening};
  \item the projected source-WARP transcript contains valid source-WARP
  commitment/opening objects for the shift queries used by
  \(\kappa_{\mathrm{ACC}}\);
  \item the root/finalizer layer introduces no MLE claims beyond WARP's native
  OOD MLE answers, multilinear-claim batching, and carried accumulator target
  (this is a concrete construction invariant, not a consequence of WARP or
  WHIR);
  \item the fixed WARP Fiat--Shamir schedule of
  Remark~\ref{rem:fs-convention};
  \item the beta-coordinate convention of Lemma~\ref{lem:pibeta};
  \item the base-field alphabet condition with error
  \(\epsilon_{\mathsf{alphabet}}\);
  \item the configured terminal finalizer has soundness error
  \(\epsilon_{\mathrm{FIN}}\).
\end{enumerate}
Then the system is straightline knowledge-sound for the projected WARP
accumulation chain under WARP's relaxed decider \(\widehat D_{\mathrm{ACC}}\),
with
\[
\begin{aligned}
  \epsilon_{\mathrm{e2e}}
  \le\;&
  \epsilon_{\mathrm{alg\text{-}root}}
  +
  \sum_i(\epsilon_i^{\mathrm{out,\Sigma}}+\epsilon_i^{\mathrm{piop}})
  +
  \epsilon^{\mathrm{com}}
  +
  \sum_i\epsilon_i^{\mathrm{prx}}(\delta)\\
  &+
  \kappa_{\mathrm{MMCS}}(\sigma_{\mathrm{MT}},\mathsf{mmcs}_{\mathrm{root}})
  +
  \kappa_{\FS}^{\mathrm{root}}(t_{\FS}^{\mathrm{root}})
  +
  \epsilon_{\mathsf{alphabet}}
  +
  \epsilon_{\mathrm{FIN}}
  +
  \kappa_{\mathrm{ACC}}.
\end{aligned}
\]
No \(\epsilon_{\mathsf{preselect}}\) term appears by
Lemma~\ref{lem:ud-preselection}.  No full-table
\(\epsilon_{\mathsf{exact}}\) term appears for opened shift claims because
Lemma~\ref{lem:index-agreement} supplies queried agreement at the exact WARP
opened positions.  WARP-native OOD MLE claims are handled by
\(\kappa_{\mathrm{ACC}}\) because they remain in WARP's source
Construction~8.2/10.4 transcript; non-WARP-native MLE claims are not covered by
this theorem.  The term
\(\kappa_{\FS}^{\mathrm{root}}(t_{\FS}^{\mathrm{root}})\) applies only to the
additional root/WHIR transcript and is separate from WARP's internal
Fiat--Shamir term inside \(\kappa_{\mathrm{ACC}}\).
\end{theorem}
```

This theorem is narrower than the earlier attempted full theorem, but it is
sound with respect to WARP and WHIR.

## Implementation order in the LaTeX

1. Replace the UD regime definition with the strict-radius version.
2. Keep the UD preselection lemma.
3. Add the opened-shift root relation and shared-MMCS opening invariant.
4. Add the queried-agreement lemma for opened shift/index claims.
5. Remove any generic `mle-agree` or Version-G theorem.
6. Keep finalizer soundness modular.
7. Keep alphabet soundness explicit unless a real alphabet proof is added.
8. Replace FS equivalence language with a single fixed schedule convention.
9. Keep beta transport as algebraic only, plus a byte-encoding remark.
10. Replace the end-to-end theorem by the UD opened-shift theorem above.
11. Add a short construction audit paragraph proving that the implemented
    root/finalizer layer satisfies the "no non-WARP-native MLE claims"
    hypothesis, or explicitly list any such claims as outside the theorem.

## What remains outside this plan

- Non-WARP-native MLE claims introduced by the root or finalizer layer.
- Full exact table/codeword equality.
- Automatic base-field alphabet extraction from typed commitments alone.
- Generic PESAT finalizer soundness.
- Johnson/list-decoding mode.

Each of these can be future work, but none should be silently claimed from
WARP or WHIR.
