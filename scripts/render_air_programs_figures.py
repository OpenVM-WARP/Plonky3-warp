#!/usr/bin/env python3
"""Render the AIR-programs benchmark figures, tables and summary JSON
(independent WHIR / independent STARK / recursive / WARP) from JSONL files."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_warp_benchmark_figures as _rw  # noqa: E402
from render_warp_benchmark_figures import (  # noqa: E402
    COLORS,
    PdfCanvas,
    draw_line_chart,
    fmt_bytes,
    fmt_time_ns,
)



class WidePdfCanvas(PdfCanvas):
    """Wider page so the long legend labels (drawn from x=411) are not clipped."""

    def __init__(self, width: float = 640.0, height: float = 340.0) -> None:
        super().__init__(width, height)


# draw_line_chart builds its canvas via the module-level name; widen it for this script only.
_rw.PdfCanvas = WidePdfCanvas

IND, STARK, REC, WARP = "ind", "stark", "rec", "warp"
NATIVE_LANES = {"independent_whir_air": IND, "warp_terminal_air": WARP}
REC_LANE = "recursive_stark_whir_upstream"
LANES = (IND, STARK, REC, WARP)
LABELS = {
    IND: "independent WHIR (sumcheck)",
    STARK: "independent STARK (WHIR PCS)",
    REC: "recursive (WHIR PCS)",
    WARP: "WARP",
}
SHORT = {IND: "ind. WHIR", STARK: "ind. STARK", REC: "recursive", WARP: "WARP"}
LANE_COLORS = {
    LABELS[IND]: COLORS["gray"],
    LABELS[STARK]: COLORS["brown"],
    LABELS[REC]: COLORS["blue"],
    LABELS[WARP]: COLORS["orange"],
}
PROGRAMS = ("boolean", "fibonacci", "poseidon2", "keccak")
WARP_PHASES = (
    "accumulation_prove_ns",
    "terminal_prove_ns",
    "step_replay_verify_ns",
    "terminal_verify_ns",
    "terminal_root_proof_bytes",
    "steps",
)


def prog_order(p: str) -> tuple[int, str]:
    return (PROGRAMS.index(p), p) if p in PROGRAMS else (len(PROGRAMS), p)


def rows_of(path: pathlib.Path | None):
    if path is None:
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def load(native, recursive):
    """data[(program, h, n)][lane] = {prove_ns, verify_ns, proof_bytes, ...}."""
    data: dict[tuple[str, int, int], dict[str, dict]] = {}
    for row in rows_of(native):
        lane = NATIVE_LANES.get(row.get("lane"))
        if lane:
            key = (row["program"], int(row["log_height"]), int(row["n"]))
            data.setdefault(key, {})[lane] = row
    for row in rows_of(recursive):
        if row.get("lane") != REC_LANE:
            continue
        key = (row["program"], int(row["log_height"]), int(row["n"]))
        d = data.setdefault(key, {})
        d[REC] = row
        if all(row.get(f) is not None for f in ("base_prove_ns", "base_verify_ns", "base_proof_bytes_total")):
            d[STARK] = {
                "prove_ns": row["base_prove_ns"],
                "verify_ns": row["base_verify_ns"],
                "proof_bytes": row["base_proof_bytes_total"],
            }
        else:
            d.pop(STARK, None)
    return data


def sorted_keys(data):
    return sorted(data, key=lambda k: (prog_order(k[0]), k[1], k[2]))


def get(data, key, lane, field):
    row = data[key].get(lane)
    return None if row is None else row.get(field)


def draw_figures(out_dir, data):
    metrics = (
        ("prove", "prove_ns", "prover time", "seconds", 1e-9),
        ("verify", "verify_ns", "verifier time", "seconds", 1e-9),
        ("proof", "proof_bytes", "proof size", "kB", 1e-3),
    )
    written = []
    for prog, h in sorted({(p, h) for p, h, _ in data}, key=lambda t: (prog_order(t[0]), t[1])):
        for suffix, field, title, ylabel, scale in metrics:
            series = {}
            for lane in LANES:
                pts = sorted(
                    (float(n), float(v) * scale)
                    for (p, hh, n) in data
                    if p == prog and hh == h and (v := get(data, (p, hh, n), lane, field)) is not None and v > 0
                )
                if pts:
                    series[LABELS[lane]] = pts
            if not series:
                continue
            path = out_dir / f"air-{prog}-h{h}-{suffix}-log.pdf"
            draw_line_chart(
                path,
                f"{title}, {prog}, 2^{h} rows",
                ylabel,
                series,
                lower_is_better=True,
                x_label="N (log scale)",
                log_scale=True,
                colors=LANE_COLORS,
                log_x=True,
            )
            written.append(path)
    return written


def cell(data, key, lane, field, fmt):
    v = get(data, key, lane, field)
    return fmt(v) if v is not None else "--"


def first_field(data, prog, field):
    for key in sorted_keys(data):
        if key[0] != prog:
            continue
        for lane in (IND, WARP, REC):
            v = get(data, key, lane, field)
            if v is not None:
                return v
    return None


def write_table(path, data):
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "r" * 15 + "}",
        r"\hline",
        "program & rows & width & $N$ & "
        + " & ".join(f"{SHORT[l]} prove" for l in LANES)
        + " & "
        + " & ".join(f"{SHORT[l]} verify" for l in LANES)
        + " & "
        + " & ".join(f"{SHORT[l]} bytes" for l in LANES)
        + r" \\",
        r"\hline",
    ]
    for key in sorted_keys(data):
        prog, h, n = key
        width = None
        for lane in (IND, WARP, REC):
            width = get(data, key, lane, "trace_width")
            if width is not None:
                break
        cs = [cell(data, key, l, "prove_ns", fmt_time_ns) for l in LANES]
        if (get(data, key, REC, "num_layers") or 0) > 1:
            cs[LANES.index(REC)] += r"$^{\dagger}$"
        cs += [cell(data, key, l, "verify_ns", fmt_time_ns) for l in LANES]
        cs += [cell(data, key, l, "proof_bytes", fmt_bytes) for l in LANES]
        lines.append(
            f"{prog} & $2^{{{h}}}$ & {width if width is not None else '--'} & {n} & " + " & ".join(cs) + r" \\"
        )
    lines += [
        r"\hline",
        r"\end{tabular}%",
        r"}",
        r"\caption{Aggregation of \(N\) traces of the same AIR on KoalaBear at 32-bit WHIR security. "
        r"Columns give the non-aggregated sumcheck-based WHIR proofs, the non-aggregated STARK proofs over a "
        r"WHIR commitment scheme, their recursive aggregation, and WARP accumulation with a WHIR root proof. "
        r"Times are medians over the samples of each lane. "
        r"Points marked \(\dagger\) use two recursion layers of fan-in 16, because a single layer exceeds "
        r"the two-adicity of the field.}",
        r"\label{tab:air-programs}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_relations(path, data):
    fields = ("trace_width", "log_width", "num_constraints", "pesat_degree", "row_degree", "num_public_values")
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        r"program & $W$ & $c$ & $J$ & $d_z$ & $d_{\mathrm{row}}$ & public values \\",
        r"\hline",
    ]
    for prog in sorted({k[0] for k in data}, key=prog_order):
        vals = []
        for f in fields:
            v = None
            for key in sorted_keys(data):
                if key[0] == prog:
                    v = get(data, key, IND, f)
                    if v is None:
                        v = get(data, key, WARP, f)
                    if v is not None:
                        break
            vals.append("--" if v is None else str(v))
        lines.append(f"{prog} & " + " & ".join(vals) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\caption{Relations used in the AIR benchmark.}",
        r"\label{tab:air-relations}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_summary(path, data):
    def ratio(a, b):
        return None if a is None or b is None or b == 0 else a / b

    out = {}
    for key in sorted_keys(data):
        prog, h, n = key
        entry = {"program": prog, "log_height": h, "n": n, "lanes": {}, "ratios_over_warp": {}}
        for lane in LANES:
            if lane in data[key]:
                entry["lanes"][lane] = {f: get(data, key, lane, f) for f in ("prove_ns", "verify_ns", "proof_bytes")}
        for lane in (IND, STARK, REC):
            if lane in data[key]:
                entry["ratios_over_warp"][lane] = {
                    "prove": ratio(get(data, key, lane, "prove_ns"), get(data, key, WARP, "prove_ns")),
                    "verify": ratio(get(data, key, lane, "verify_ns"), get(data, key, WARP, "verify_ns")),
                    "proof_bytes": ratio(get(data, key, lane, "proof_bytes"), get(data, key, WARP, "proof_bytes")),
                }
        if WARP in data[key]:
            entry["warp_phases"] = {f: data[key][WARP][f] for f in WARP_PHASES if f in data[key][WARP]}
        if REC in data[key]:
            entry["recursive"] = {f: data[key][REC].get(f) for f in ("peak_rss_kib", "aggregation_ns")}
        out[f"{prog}/h{h}/n{n}"] = entry
    path.write_text(json.dumps(out, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", type=pathlib.Path)
    ap.add_argument("--recursive", type=pathlib.Path)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    data = load(a.native, a.recursive)
    if not data:
        sys.exit("no rows loaded")
    written = draw_figures(a.out_dir, data)
    for name, fn in (
        ("air-programs-table.tex", write_table),
        ("air-programs-relations.tex", write_relations),
        ("air-programs-summary.json", write_summary),
    ):
        fn(a.out_dir / name, data)
        written.append(a.out_dir / name)
    print("wrote:\n" + "\n".join(f"  {w}" for w in written))


if __name__ == "__main__":
    main()
