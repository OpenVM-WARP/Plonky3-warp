#!/usr/bin/env python3
"""WARP/WHIR algebraic error and classical ROM query-budget accounting."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

P = (1 << 31) - (1 << 24) + 1
LOG_P = math.log2(P)
MODES = ("source-jb", "proved-jb", "fork-jb")
MODE_LABELS = ("Source JB (conditional)", "Proved JB (MCA Thm 4.6)", "Fork JB (estimate)")
ARITIES = (2, 4, 8, 16, 32, 64)
BUDGET = 1 << 20
ARCHIVE = Path(__file__).resolve().parents[1] / "warp/bench-results/2026-11-29"
RAW_FILES = (
    "boolean/native-lanes.jsonl", "air-programs/native-lanes.jsonl",
    "arity/boolean-arity.jsonl", "arity/air-arity.jsonl",
    "arity-sweep/boolean-native.jsonl", "arity-sweep/air-native.jsonl",
)


def bits(error):
    return max(0.0, -math.log2(error)) if error else math.inf


def proximity_delta(rate, mode):
    if mode == "source-ud":
        # Strict nominal UD radius required by WHIR Corollary 4.11.
        return math.nextafter((1 - rate) / 2, 0)
    return 1 - math.sqrt(rate) * 1.05


def list_size(dimension, n, delta, mode):
    """RS and any block interleaving: same distance, so same Johnson bound."""
    b = (dimension - 1) / n
    if delta < (1 - b) / 2:
        return 1
    if mode == "fork-jb":
        return math.ceil(10 * n / dimension)
    a = math.ceil((1 - delta) * n) / n
    if a * a <= b:
        raise ValueError("no finite Johnson bound at the supplied delta")
    # For L agreement sets of exactly a*n points, Cauchy-Schwarz gives
    # L*a^2 <= a + (L-1)*b, by bounding each pairwise intersection by b*n.
    return math.floor((a - b) / (a * a - b))


def mca_numerator(dimension, n, delta, mode, arity=2):
    """Numerator of the strong proximity generator error, before division by |E|."""
    if arity == 1:
        return 0
    rho = dimension / n
    if mode == "source-ud":
        if not 0 < delta < (1 - rho) / 2:
            raise ValueError("delta must lie strictly below the source nominal UD radius")
        return (arity - 1) * n  # WHIR Corollary 4.11
    if mode == "proved-jb":
        b = (dimension - 1) / n
        if dimension == 1:
            # Constant code: on a candidate agreement set pin one point; some
            # other point differs in an input, and a nonzero degree-(arity-1)
            # polynomial must vanish. Union bound over pairs of points.
            return (arity - 1) * n * (n - 1) // 2
        eta = 1 - math.sqrt(b) - delta
        if eta <= 0:
            raise ValueError("delta must lie strictly below the exact Johnson radius")
        # BCSS Theorem 4.6, not the ordinary CA bound of Theorem 1.5.
        w = max(math.ceil(math.sqrt(b) / eta), 3) + 0.5
        return (arity - 1) * ((2 * w**5 + 3 * w * delta * b) / (3 * b**1.5) * n
                              + w / math.sqrt(b))
    eta = math.sqrt(rho) / 20
    if mode == "source-jb":
        eta = min(1 - math.sqrt(rho) - delta, eta)
        if eta <= 0:
            raise ValueError("delta must lie strictly below the source nominal Johnson radius")
        return (arity - 1) * dimension**2 / (2 * eta)**7  # WHIR Conjecture 4.12(1)
    if delta != proximity_delta(rho, "fork-jb"):
        raise ValueError("fork estimator only models its fixed Johnson radius")
    return (arity - 1) * 2 * 10.5**5 * n / (3 * rho**1.5)


def ood_error(size, degree, field, samples):
    if size <= 1:
        return 0.0
    return math.comb(size, 2) * (degree / field)**samples


def ood_error_bits(size, degree, field, samples):
    if size <= 1:
        return math.inf
    return max(0.0, samples * math.log2(field / degree) - math.log2(math.comb(size, 2)))


def shift_pass_density(delta, n=None):
    """Source density, or a bound for the fork's low-bit KoalaBear sampler."""
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if n is None:
        return 1 - delta
    if n >= P:
        raise ValueError("codeword length exceeds the KoalaBear bit sampler's range")
    passing = n - math.floor(delta * n) - 1  # distance > delta
    base, heavy = divmod(P, n)
    return (passing * base + min(passing, heavy)) / P


def shift_queries(target, delta, n=None):
    density = shift_pass_density(delta, n)
    return math.ceil(target / -math.log2(density)) if density else 1


def minimal_ood(target, size, degree, field):
    if size <= 1:
        return 0
    ratio = math.log2(field / degree)
    if ratio <= 0:
        raise ValueError("out-of-domain samples cannot offset this field/degree ratio")
    return max(1, math.ceil((target + math.log2(math.comb(size, 2))) / ratio))


def power_two_at_least(n):
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True)
class Shape:
    m: int                     # log2 message length
    log_n: int                 # log2 codeword length
    degree: int                # PESAT degree
    log_M: int                 # log2 padded constraint count
    height: int                # log2 row count (m for native Boolean)
    columns: int = 0           # log2 padded width
    row_degree: int = 2
    air: bool = False

    @property
    def rate(self):
        return 2.0**(self.m - self.log_n)


def warp_terms(l1, l2, shape, delta, mode, field, s, t, *, biased=True):
    """One entry per error or group of identical RBR errors (WARP Theorem 9.1)."""
    l = l1 + l2
    log_l = l.bit_length() - 1
    r = 1 + s + t
    if l < 2 or l != 1 << log_l or r != power_two_at_least(r):
        raise ValueError("arity ≥ 2 and 1+s+t must both be powers of two")
    if min(l1, l2, s, t) < 0:
        raise ValueError("negative counts are invalid")
    n, dimension = 1 << shape.log_n, 1 << shape.m
    if not 0 < delta < 1 - (dimension - 1) / n:
        raise ValueError("delta must be strictly below the code distance")
    L = list_size(dimension, n, delta, mode)
    mca = mca_numerator(dimension, n, delta, mode) / field
    D = 1 + max(shape.log_n + 1, shape.log_M + shape.degree)
    terms = {
        "fresh PESAT (parallel)": shape.log_M * L / field if l1 else 0,
        "twin zerocheck": (log_l + 1) * L / field,
        "OOD codeword selection": ood_error(L, shape.log_n, field, s),
        "shift queries": shift_pass_density(delta, n if biased else None)**t,
        "evaluation zerocheck": (r.bit_length() - 1) * L / field,
        "evaluation sumcheck": 2 * L / field,
    }
    for j in range(1, log_l + 1):
        # The same L bounds every interleaving of this RS code. The round
        # contains l/2^j binary combinations with a shared challenge.
        terms[f"twin fold {j}"] = D * L / field + (l >> j) * mca
    return terms


def fold_schedule(m, factor=4):
    schedule = []
    while not schedule or m > 6:
        k = min(factor, m)
        schedule.append(k)
        m -= k
    return schedule


def fork_ood_samples(m, b, security, field_bits):
    """The Rust OOD scheduler (used for the actual schedule in all JB columns)."""
    L_bits = math.log2(10) + b
    for samples in range(1, 64):
        if 1 + samples * (field_bits - m) - 2 * L_bits >= security:
            return samples
    raise ValueError("WHIR commitment or stage OOD sampling cannot reach its target")


def whir_terms(shape, mode, field, security, factor=4, delta=None):
    """One-slot residual WHIR, under the report's source-to-root transcript map.

    Uses the no-grinding fork schedule; source columns apply source per-round
    coefficients to that schedule, retaining the general shift bound even
    if the actual implementation opens the whole folded domain.
    """
    m = shape.m
    b = shape.log_n - m
    schedule = fold_schedule(m, factor)
    stage = []
    terms = {}
    field_bits = math.ceil(math.log2(field))
    fork_field = 1 << field_bits
    for i, k in enumerate(schedule):
        n, dimension = 1 << (m + b), 1 << m
        rate = 2.0**-b
        d_i = delta if i == 0 and delta is not None else proximity_delta(rate, mode)
        L = list_size(dimension, n, d_i, mode)
        if mode != "source-ud":
            samples = fork_ood_samples(m, b, security, field_bits)
        else:
            samples = 0
        t = shift_queries(security, d_i)
        if i == 0:
            terms["Sigma OOD"] = (L * L / 2 * (dimension / fork_field)**samples if mode == "fork-jb"
                                  else ood_error(L, dimension, field, samples))
            terms["Sigma residual decision/one slot"] = 0.0
            terms["CRS batch"] = L / field
        else:
            t_prev, delta_prev = stage[-1]
            terms[f"WHIR OOD {i}"] = (L * L / 2 * (dimension / fork_field)**samples if mode == "fork-jb"
                                     else ood_error(L, dimension, field, samples))
            shift = (1 - delta_prev)**t_prev
            if mode == "fork-jb":
                terms[f"WHIR shift {i}"] = max(shift, 2 * (t_prev + samples) * L / fork_field)
            else:
                terms[f"WHIR shift {i}"] = shift + (t_prev + samples) * L / field
        for j in range(1, k + 1):
            if mode == "fork-jb":
                # Rust estimates folding at the stage rate/domain, using 2L
                # and max (not a union bound) to derive grinding difficulty.
                g = mca_numerator(dimension, n, d_i, mode) / fork_field
                terms[f"WHIR fold {i}.{j}"] = max(g, 2 * L / fork_field)
            else:
                prev_list = list_size(dimension >> (j - 1), n >> (j - 1), d_i, mode)
                g = mca_numerator(dimension >> j, n >> j, d_i, mode) / field
                terms[f"WHIR fold {i}.{j}"] = g + 3 * prev_list / field
        stage.append((t, d_i))
        m -= k
        b += k - 1
    final_t, final_delta = stage[-1]
    terms["WHIR final shift"] = (1 - final_delta)**final_t
    if m:
        terms["WHIR final direct-send sumcheck"] = (2 / fork_field if mode == "fork-jb"
                                                  else 3 / field)
    # Sumchecks (including direct-send remainder), 2 challenges per transition,
    # final shift, and 4 for Sigma/CRS front end (conservative round count).
    return terms, shape.m + 2 * (len(schedule) - 1) + 5, stage


def chain_bound(shape, l1, l2, steps, mode, field, s, t, security, budget,
                root_budget=None, extra_error=0.0, factor=4, delta=None):
    """The first step has the specified shape; later steps replace one fresh
    input by the previous accumulator if the first step has no accumulator.
    """
    if steps < 1 or budget < 0 or (root_budget is not None and root_budget < 0):
        raise ValueError("invalid chain length or oracle budget")
    root_budget = budget if root_budget is None else root_budget
    d = proximity_delta(shape.rate, mode) if delta is None else delta
    first = warp_terms(l1, l2, shape, d, mode, field, s, t)
    later = warp_terms(l1 - (l2 == 0), max(1, l2), shape, d, mode, field, s, t)
    rounds = (l1 + l2).bit_length() - 1 + shape.log_n + 4
    warp = (budget + rounds) * (max(first.values()) + (steps - 1) * max(later.values()))
    root_terms, whir_rounds, schedule = whir_terms(shape, mode, field, security, factor, d)
    L = list_size(1 << shape.m, 1 << shape.log_n, d, mode)
    root_terms.update({
        "root batch and sumcheck": 2 * L / field,  # ≤3 claims on one commitment
        "finalizer row sumcheck": (shape.row_degree + 1) * L / field,
        "finalizer column compression": shape.columns * L / field,
    })
    root_rounds = 2 + shape.m + whir_rounds + shape.height + shape.air
    root = (root_budget + root_rounds) * max(root_terms.values())
    return first, root_terms, warp, root, warp + root + extra_error, schedule


def field_ceiling(shape, arity, steps, mode, field, budget):
    """Algebraic ceiling of this bound, not an attack or optimality claim."""
    d = proximity_delta(shape.rate, mode)
    w = warp_terms(arity, 0, shape, d, mode, field, 1, 126)
    del w["shift queries"], w["OOD codeword selection"], w["evaluation zerocheck"]
    r, k, _ = whir_terms(shape, mode, field, 32)
    r = {name: error for name, error in r.items() if "fold " in name}
    w_name = max(w, key=w.get)
    r_name = max(r, key=r.get)
    w_value = steps * (budget + arity.bit_length() - 1 + shape.log_n + 4) * w[w_name]
    r_value = (budget + 2 + shape.m + k + shape.height + shape.air) * r[r_name]
    return bits(w_value + r_value), w_name if w_value >= r_value else r_name


def recommend(shape, arity, steps, mode, ext, target, budget):
    """Keep rate 1/2 and use no PoW; reserve one quarter for omitted ROM terms."""
    field = P**ext
    delta = proximity_delta(shape.rate, mode)
    log_l = arity.bit_length() - 1
    _, whir_rounds, _ = whir_terms(shape, mode, field, 32)
    warp_target = target + math.log2(4 * steps * (budget + log_l + shape.log_n + 4))
    root_target = target + math.ceil(math.log2(4 * (budget + 2 + shape.m + whir_rounds
                                                     + shape.height + shape.air)))
    L = list_size(1 << shape.m, 1 << shape.log_n, delta, mode)
    s = minimal_ood(warp_target, L, shape.log_n, field)
    # Use the conservative analytic density, not the gain from integer rounding.
    t_min = shift_queries(warp_target, delta)
    t = power_two_at_least(1 + s + t_min) - 1 - s
    _, _, _, _, total, _ = chain_bound(
        shape, arity, 0, steps, mode, field, s, t, root_target, budget,
        extra_error=2.0**(-target - 2),
    )
    # The code's cap is checked independently of the source soundness bound.
    whir_no_pow = True
    if mode == "source-ud":
        m, b = shape.m, shape.log_n - shape.m
        for k in fold_schedule(m):
            whir_no_pow &= root_target <= math.ceil(math.log2(field)) - (m + b)
            m -= k
            b += k - 1
    return s, t_min, t, root_target, total <= 2.0**-target and whir_no_pow


def measured(archive):
    rows = set()
    for name in RAW_FILES:
        for entry in (archive / name).read_text().splitlines():
            x = json.loads(entry)
            if x.get("lane") not in {"warp_terminal", "warp_terminal_air"} or not x["samples"]:
                continue
            if (x["security_level"], x["whir_soundness"], x["pow_bits"], x["folding_factor"],
                x["log_inv_rate"], x["s"], x["t"]) != (32, "JohnsonBound", 0, 4, 1, 52, 75):
                raise ValueError(f"unexpected parameters in {name}: {x}")
            if x["n"] != 1 + x["steps"] * (x["arity"] - 1):
                raise ValueError(f"unexpected chain shape in {name}: {x}")
            if x["lane"] == "warp_terminal":
                m = x["k"]
                rows.add(("PESAT Boolean", m, x["arity"], x["n"], x["steps"],
                          Shape(m, m + 1, 2, m, m)))
            else:
                h, c = x["log_height"], x["log_width"]
                m = h + c
                rows.add((x["program"], h, x["arity"], x["n"], x["steps"],
                          Shape(m, m + 1, x["pesat_degree"],
                                h + (x["num_constraints"] - 1).bit_length(),
                                h, c, x["row_degree"], True)))
    return sorted(rows)


def benchmark_cells(shape, l, q):
    cells = []
    for mode in MODES:
        w, _, _, _, e0, _ = chain_bound(shape, l, 0, q, mode, P**4, 52, 75, 32, 0)
        _, _, _, _, e20, _ = chain_bound(shape, l, 0, q, mode, P**4, 52, 75, 32, BUDGET)
        cells.append(f"{bits(max(w.values())):.2f} / {bits(e0):.2f} / {bits(e20):.2f}")
    return cells


def table_files(out, name, title, description, columns, rows):
    out.mkdir(parents=True, exist_ok=True)
    intro = f"# {title}\n\n{description}\n\n"
    header = "| " + " | ".join(columns) + " |\n| " + " | ".join("---" for _ in columns) + " |\n"
    lines = [list(map(str, row)) for row in rows]
    body = "".join("| " + " | ".join(row) + " |\n" for row in lines)
    (out / f"{name}.md").write_text(intro + header + body)
    # Fragment can be included in an article with booktabs and longtable.
    tex_labels = dict(zip(MODE_LABELS, ("Source JB (cond.)", "Proved JB", "Fork JB (fit)")))
    tex = [f"% {title}", f"% {description}", "\\begingroup\\scriptsize",
           "\\setlength{\\tabcolsep}{2.5pt}",
           "\\begin{longtable}{@{}l" + "r" * (len(columns) - 1) + "@{}}",
           "\\toprule", " & ".join(tex_labels.get(c, c) for c in columns) + r" \\",
           "\\midrule", "\\endhead"]
    tex.extend(" & ".join(cell.replace(" / ", "/") for cell in row) + r" \\" for row in lines)
    tex.extend(["\\bottomrule", "\\end{longtable}", "\\endgroup"])
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")


def generate(archive, out):
    rows = measured(archive)
    description = (
        "Cells: step RBR bits / complete algebraic bound bits (Q=0) / complete algebraic "
        "bound bits (Q=2^20 per layer). Excludes additive hash/compiler errors; no claim "
        "about Poseidon2 or deployment security. Source JB uses WHIR Conjecture 4.12(1); "
        "Proved JB uses BCSS Theorem 4.6 with the report's transcript hypotheses; "
        "Fork JB is an estimator, not an upper bound."
    )
    table_files(out, "benchmarks", "Archived WARP + WHIR configurations", description,
                ["Relation", "Shape h or k", "Log message", "Arity", "Instances", "Steps", *MODE_LABELS],
                ((name, h, shape.m, a, n, q, *benchmark_cells(shape, a, q))
                 for name, h, a, n, q, shape in rows))
    table_files(out, "message-size-grid", "Boolean PESAT one-step parameter sweep",
                "Analytical grid, not timings or additional benchmark runs. " + description,
                ["Log message", "Arity", *MODE_LABELS],
                ((m, a, *benchmark_cells(Shape(m, m + 1, 2, m, m), a, 1))
                 for m in range(8, 21) for a in ARITIES))
    # For each arity, cover m <= 20 with the max observed chain length, even
    # when those worst-case axes did not occur together in the archive.
    worst = Shape(20, 21, 3, 21, 20, 12, 3, True)
    recommendations = []
    ceilings = []
    for a in ARITIES:
        q = max(q for _, _, arity, _, q, _ in rows if arity == a)
        ud, limiting = field_ceiling(worst, a, q, "source-ud", P**4, BUDGET)
        ceilings.append((a, q, *(f"{field_ceiling(worst, a, q, mode, P**4, BUDGET)[0]:.2f}"
                                 for mode in MODES), f"{ud:.2f}", limiting))
        for target in (32, 80, 100):
            mode = "proved-jb" if target == 32 else "source-ud"
            for e in (4, 5, 8):
                s, t_min, t, whir, ok = recommend(worst, a, q, mode, e, target, BUDGET)
                if ok:
                    break
            else:
                raise ValueError("no configuration reached the target")
            recommendations.append((a, q, target, "JB" if mode == "proved-jb" else "UD",
                                    "1/2", f"{proximity_delta(0.5, mode):.8f}",
                                    t_min, t, s, 0, e, whir))
    table_files(out, "quartic-ceilings", "Quartic algebraic ceilings",
                "Q=2^20 per layer; log message 20, worst archived step count per arity. "
                "Even eliminating shift/OOD entirely cannot improve these displayed inequalities; "
                "the bounds are not attacks. Source UD uses WHIR Corollary 4.11.",
                ["Arity", "Steps", *MODE_LABELS, "Source UD", "UD limit"], ceilings)
    table_files(out, "recommendations", "Conservative candidate parameters",
                "Q=2^20 per layer; covers log message up to 20 and max observed chain length "
                "per arity. Log M <=21, PESAT/row degree <=3, log width <=12. "
                "The displayed UD delta is the limit from below. One quarter of the target "
                "error budget is reserved for all omitted additive terms; this is not a deployment claim. "
                "Minimum t is before padding; padded t obeys 1+s+t=2^j. PoW applies only to WHIR.",
                ["Arity", "Steps", "Target", "Regime", "Rate", "Delta", "Min t", "Padded t", "s",
                 "PoW", "Ext degree", "WHIR target"], recommendations)


def self_check():
    d = proximity_delta(0.5, "fork-jb")
    assert shift_queries(32, d) == 75
    assert (1 - d)**75 <= 2.0**-32 < (1 - d)**74
    assert power_two_at_least(75 + 2) - 75 - 1 == 52
    assert list_size(1 << 20, 1 << 21, d, "proved-jb") == 4
    assert list_size(1 << 20, 1 << 21, proximity_delta(.5, "source-ud"), "source-ud") == 1
    assert minimal_ood(100, 4, 21, P**4) == 1
    assert minimal_ood(120, 4, 21, P**4) == 2
    assert mca_numerator(256, 512, d, "proved-jb", 3) == 2 * mca_numerator(256, 512, d, "proved-jb")
    shape = Shape(20, 21, 2, 20, 20)
    w = warp_terms(64, 0, shape, d, "proved-jb", P**4, 52, 75)
    more_queries = warp_terms(64, 0, shape, d, "proved-jb", P**4, 1, 126)
    assert w["shift queries"] > more_queries["shift queries"]
    assert w["twin fold 1"] > w["twin fold 2"] > w["twin fold 6"]
    assert shift_pass_density(d, 1 << 21) <= (1 - d) * (1 - 1 / P) + 1 / P
    base = (shape, 8, 0, 1, "proved-jb", P**4, 52, 75, 32)
    assert chain_bound(*base, 0)[4] < chain_bound(*base, BUDGET)[4]
    assert chain_bound(*base, BUDGET)[3] == chain_bound(shape, 64, 0, 1, *base[4:], BUDGET)[3]
    print("soundness self-checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--generate", type=Path, metavar="OUT_DIR")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--l1", type=int, default=8)
    parser.add_argument("--l2", type=int, default=0)
    parser.add_argument("--log-m", type=int, default=20, help="log2 message length")
    parser.add_argument("--log-n", type=int, help="log2 codeword length (defaults to log-m+1)")
    parser.add_argument("--rate", type=float, help="rate, e.g. 0.5 (must agree with log-m/log-n)")
    parser.add_argument("--log-M", dest="log_constraints", type=int, help="log2 PESAT constraint count")
    parser.add_argument("--degree", type=int, default=2, help="PESAT degree")
    parser.add_argument("--row-degree", type=int, default=2)
    parser.add_argument("--log-width", type=int, default=0)
    parser.add_argument("--air", action="store_true")
    parser.add_argument("--delta", type=float, help="initial WARP and WHIR distance (default depends on regime)")
    parser.add_argument("--regime", choices=("compare", "source-ud", *MODES), default="compare")
    parser.add_argument("--extension-degree", type=int, default=4)
    parser.add_argument("--field-bits", type=float, help="log2 cardinality; overrides extension degree")
    parser.add_argument("--s", type=int, default=52)
    parser.add_argument("--t", type=int, default=75)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--fs-queries", type=int, default=0, help="per-step adversary Fiat-Shamir query budget")
    parser.add_argument("--root-fs-queries", type=int, help="root adversary FS budget; defaults to --fs-queries")
    parser.add_argument("--additive-error-bits", type=float, help="-log2 of aggregate additive hash/compiler errors")
    parser.add_argument("--whir-security", type=int, default=32, help="target passed to the no-PoW WHIR scheduler")
    parser.add_argument("--folding-factor", type=int, default=4)
    a = parser.parse_args()
    if a.self_check:
        self_check()
    if a.generate is not None:
        generate(a.archive, a.generate)
    if a.self_check or a.generate is not None:
        return
    m = a.log_m
    if a.rate is not None and not 0 < a.rate <= 0.5:
        parser.error("rate must lie in (0, 1/2]")
    n = a.log_n
    if n is None:
        n = m + (round(-math.log2(a.rate)) if a.rate is not None else 1)
    if (not 1 <= a.folding_factor <= m < n or not 0 <= a.log_width <= m
        or (a.rate is not None and a.rate != 2.0**(m - n))):
        parser.error("inconsistent dimensions, rate, or folding schedule")
    if min(a.degree, a.row_degree, a.extension_degree, a.whir_security,
           a.log_constraints if a.log_constraints is not None else m) < 0 or a.extension_degree == 0:
        parser.error("invalid degree, constraint count, or WHIR target")
    if a.field_bits is not None and not 0 < a.field_bits <= 512:
        parser.error("field cardinality exponent must be in (0, 512]")
    if a.delta is not None and a.regime == "compare" and a.delta != proximity_delta(2.0**(m - n), "fork-jb"):
        parser.error("a custom delta requires --regime source-ud, source-jb, or proved-jb")
    shape = Shape(m, n, a.degree, m if a.log_constraints is None else a.log_constraints,
                  m - a.log_width, a.log_width, a.row_degree, a.air)
    field = 2.0**a.field_bits if a.field_bits is not None else P**a.extension_degree
    modes = MODES if a.regime == "compare" else (a.regime,)
    print(f"|E| bits: {math.log2(field):.6f}; rate: {shape.rate:g}; no WHIR PoW")
    try:
        results = [chain_bound(shape, a.l1, a.l2, a.steps, mode, field, a.s, a.t,
                               a.whir_security, a.fs_queries, a.root_fs_queries,
                               0.0 if a.additive_error_bits is None else 2.0**-a.additive_error_bits,
                               a.folding_factor, a.delta) for mode in modes]
    except ValueError as e:
        parser.error(str(e))
    labels = MODE_LABELS if a.regime == "compare" else (a.regime,)
    print("Error (-log2, capped at zero) | " + " | ".join(labels))
    print("--- | " * len(labels) + "---")
    for i in (0, 1):
        for term in dict.fromkeys(term for result in results for term in result[i]):
            if term == "OOD codeword selection":
                bound_bits = [
                    ood_error_bits(list_size(1 << m, 1 << n,
                                             proximity_delta(shape.rate, mode) if a.delta is None else a.delta,
                                             mode), n, field, a.s)
                    for mode in modes
                ]
            else:
                bound_bits = [bits(r[i].get(term, 0.0)) for r in results]
            print(term + " | " + " | ".join(f"{b:.4f}" for b in bound_bits))
    for i, label in enumerate(("WARP chain (ROM factor)", "Root (ROM factor)", "End-to-end"), 2):
        print(label + " | " + " | ".join(f"{bits(r[i]):.4f}" for r in results))
    for mode, result in zip(modes, results):
        print(f"{mode} WHIR stage query requests: " + ", ".join(str(t) for t, _ in result[5]))
    if a.additive_error_bits is None:
        print("Additive hash/compiler errors not included.")


if __name__ == "__main__":
    main()
