#!/usr/bin/env python3
"""Render arity-sweep statistics from the four JSONL files in a results directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import render_warp_benchmark_figures as charts
from render_warp_benchmark_figures import PdfCanvas, draw_line_chart, fmt_bytes, fmt_time_ns


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "warp/bench-results/2026-11-29/arity-sweep"
SIZES = {"boolean": (8, 12, 16), "fibonacci": (12, 16), "poseidon2": (10, 12), "keccak": (5, 8)}
COUNTS = (8, 16, 32, 64)
FEATURED = (("boolean", 16), ("fibonacci", 16), ("poseidon2", 10), ("keccak", 8))
METRICS = ("prove_ns", "verify_ns", "proof_bytes")
NATIVE = {
    "independent_whir_boolean": "independent",
    "independent_whir_air": "independent",
    "warp_terminal": "warp",
    "warp_terminal_air": "warp",
}
RAW = ("boolean-native", "boolean-recursive", "air-native", "air-recursive")
COMP = {
    "batch": "Batch (recursive / WARP; includes marked fan-in 16 fallbacks)",
    "incremental": "Incremental (recursive fan-in 2 / WARP arity 2)",
    "fan_in_8": "Fan-in 8 (recursive / WARP)",
    "warp_batch_over_independent": "One-step WARP / independent WHIR",
}


class WidePdfCanvas(PdfCanvas):
    def __init__(self):
        super().__init__(560)


def get_point(row):
    relation = row.get("relation", row.get("program", "boolean"))
    size = row.get("size", row.get("log_height", row.get("k")))
    return relation, size, row["n"]


def warps(n):
    return [a for a in sorted({2, 4, 8, n}) if (n - a) % (a - 1) == 0]


def new_point(relation, size, n):
    return dict(relation=relation, size=size, n=n, independent_whir_runs={}, warp={},
                recursive={}, failures=[])


def load(directory):
    data = {(r, size, n): new_point(r, size, n) for r, sizes in SIZES.items()
            for size in sizes for n in COUNTS}
    for name in RAW:
        path = directory / f"{name}.jsonl"
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                point = data[get_point(row)]
                if row.get("status") == "failed":
                    point["failures"].append(row)
                    continue
                assert row["threads"] == 16 and row["security_level"] == 32
                n = point["n"]
                lane = NATIVE.get(row["lane"])
                if lane is None:
                    assert row["lane"] == "recursive_stark_whir_upstream"
                    fan = row["aggregation_arity"]
                    assert fan in {2, 8, 16, n} and fan <= n
                    assert row["num_layers"] == next(d for d in range(1, 7) if fan**d >= n)
                    requested = 1 if fan == 2 and n >= 32 else 3
                    assert row["samples"] == requested
                    fields = ("num_layers", "peak_rss_kib", "base_prove_ns", "aggregation_ns",
                              "base_verify_ns", "base_proof_bytes_total")
                else:
                    fan = row["run_arity"]
                    assert fan in warps(n)
                    assert row["warmup"] == 1
                    assert row["samples"] in ({3, 5} if n == 64 and fan == 2 else {5})
                    fields = ("warmup",)
                    if lane == "warp":
                        assert row["arity"] == fan and row["steps"] == (n - 1) // (fan - 1)
                        assert (row["s"], row["t"]) == (52, 75)
                        fields += ("steps", "s", "t", "peak_rss_kib")
                    else:
                        lane = "independent_whir_runs"
                lane = lane or "recursive"
                assert fan not in point[lane], (get_point(row), lane, fan)
                point[lane][fan] = {key: row[key] for key in METRICS + ("samples",) + fields
                                    if key in row}
    return data


def ratio(top, bottom):
    return {metric: top[metric] / bottom[metric] for metric in METRICS} if top and bottom else None


def metric_range(values):
    values = list(values)
    return {"min": min(values), "max": max(values), "points": len(values)} if values else None


def describe(point):
    n = point["n"]
    warp = point["warp"]
    recursive = point["recursive"]
    runs = point["independent_whir_runs"]
    for a in warps(n):
        if a not in warp or a not in runs:
            assert any(f["lane"] == "native" and f["arity"] == a and f["attempt"] == "measured"
                       for f in point["failures"]), (get_point(point), "native", a)
    for fan in {2, 8, n}:
        if fan not in recursive:
            assert any(f["lane"] == "recursive" and f["aggregation_arity"] == fan
                       for f in point["failures"]), (get_point(point), "recursive", fan)
    ref = runs.get(n)
    point["independent_whir"] = ref
    point["independent_whir_reference_run_arity"] = n
    noise = {}
    for m in METRICS:
        spread = metric_range(run[m] for run in runs.values())
        if spread:
            spread["range"] = spread["max"] - spread["min"]
            spread["range_over_reference"] = spread["range"] / ref[m] if ref else None
        noise[m] = spread
    point["independent_whir_run_spread"] = noise
    fan = n
    if n > 16 and n not in recursive and 16 in recursive:
        assert any(f["lane"] == "recursive" and f["aggregation_arity"] == n
                   and "FoldedDomainExceedsCapacity" in f["error"] for f in point["failures"])
        fan = 16
    point["recursive_batch_fan_in"] = fan if fan in recursive else None
    point["ratios"] = dict(batch=ratio(recursive.get(fan), warp.get(n)),
                           incremental=ratio(recursive.get(2), warp.get(2)),
                           fan_in_8=ratio(recursive.get(8), warp.get(8)),
                           warp_batch_over_independent=ratio(warp.get(n), ref))


def summarize(data):
    for point in data.values():
        describe(point)
    increments = []
    for relation, sizes in SIZES.items():
        for size in sizes:
            low, high = (data[relation, size, n]["warp"].get(2) for n in (8, 64))
            row = dict(relation=relation, size=size, arity=2, n_low=8, n_high=64,
                       steps_low=low["steps"] if low else None,
                       steps_high=high["steps"] if high else None)
            for m in ("proof_bytes", "verify_ns"):
                row[f"{m}_per_step"] = ((high[m] - low[m]) / (high["steps"] - low["steps"])
                                        if low and high else None)
            increments.append(row)
    ranges = {comp: {m: metric_range(p["ratios"][comp][m] for p in data.values()
                                    if p["ratios"][comp]) for m in METRICS} for comp in COMP}
    rss = {fan: metric_range(p["recursive"][fan]["peak_rss_kib"] for p in data.values()
                             if fan in p["recursive"] and "peak_rss_kib" in p["recursive"][fan])
           for fan in sorted({f for p in data.values() for f in p["recursive"]})}
    increments_range = {metric: metric_range(p[metric] for p in increments if p[metric] is not None)
                        for metric in ("proof_bytes_per_step", "verify_ns_per_step")}
    noise = {m: metric_range(p["independent_whir_run_spread"][m]["range_over_reference"]
                             for p in data.values() if p["independent_whir"]) for m in METRICS}
    return dict(points=list(data.values()), ratios_ranges=ranges, warp_arity_2_increments=increments,
                warp_arity_2_increment_ranges=increments_range, recursive_peak_rss_kib_ranges=rss,
                independent_whir_spread_over_reference_ranges=noise)


def summary_lanes(point):
    warp, recursive, n = point["warp"], point["recursive"], point["n"]
    return (point["independent_whir"], warp.get(2), warp.get(8), warp.get(n),
            recursive.get(2), recursive.get(8), recursive.get(point["recursive_batch_fan_in"]))


def format_value(row, metric, *, dagger="", full=False):
    if row is None:
        return "--"
    v = row[metric]
    if full:
        text = f"{v:,}" if metric == "proof_bytes" else f"{v / 1e6:,.3f}"
    else:
        text = fmt_bytes(v) if metric == "proof_bytes" else fmt_time_ns(v)
    return text + dagger


def marked(point):
    return point["recursive_batch_fan_in"] not in (None, point["n"])


def write_tables(directory, data):
    columns = ("Relation", "k or h", "N", "Independent WHIR", "WARP 2", "WARP 8", "WARP N",
               "Recursive 2", "Recursive 8", "Recursive N")
    md = ["# Arity sweep", "", "Times are medians (s/ms/us/ns); size units k and M are decimal bytes.",
          "† denotes recursive fan-in 16 after a single-layer capacity failure. `--` denotes a missing or invalid lane."]
    tex = []
    for title, suffix, metric in zip(("Proving time", "Verification time", "Proof size"),
                                     ("prove", "verify", "bytes"), METRICS):
        md += ["", f"## {title}", "", "| " + " | ".join(columns) + " |",
               "| --- |" + " ---: |" * (len(columns) - 1)]
        tex += [r"\begin{table}[h]", r"\centering", r"\scriptsize", r"\resizebox{\linewidth}{!}{%",
                r"\begin{tabular}{l" + "r" * (len(columns) - 1) + "}", r"\hline",
                " & ".join(columns) + r" \\", r"\hline"]
        for point in data.values():
            ident = [str(point[k]) for k in ("relation", "size", "n")]
            values = [format_value(row, metric) for row in summary_lanes(point)]
            dagger = marked(point)
            md.append("| " + " | ".join(ident + values[:-1] + [values[-1] + ("†" if dagger else "")]) + " |")
            tex.append(" & ".join(ident + values[:-1] + [values[-1] + (r"$^{\dagger}$" if dagger else "")]) + r" \\")
        tex += [r"\hline", r"\end{tabular}%", "}",
                rf"\caption{{{title} for the arity sweep on KoalaBear at a 32-bit WHIR target. "
                r"Entries marked \(\dagger\) use recursive fan-in 16 after a single-layer capacity failure.}",
                rf"\label{{tab:arity-sweep-{suffix}}}", r"\end{table}", ""]
    (directory / "arity-sweep.md").write_text("\n".join(md) + "\n")
    (directory / "arity-sweep.tex").write_text("\n".join(tex) + "\n")


def write_figures(directory, data):
    directory.mkdir(exist_ok=True)
    for relation, size in FEATURED:
        for suffix, metric, ylabel, scale in (("prove", "prove_ns", "seconds", 1e-9),
                                               ("verify", "verify_ns", "seconds", 1e-9),
                                               ("proof", "proof_bytes", "kB", 1e-3)):
            series = {name: [] for name in ("WARP, one step", "WARP, arity 2", "recursive, one layer",
                                             "recursive, fan-in 2", "independent WHIR")}
            for n in COUNTS:
                p = data[relation, size, n]
                rows = (p["warp"].get(n), p["warp"].get(2), p["recursive"].get(n),
                        p["recursive"].get(2), p["independent_whir"])
                for points, row in zip(series.values(), rows):
                    if row:
                        points.append((n, row[metric] * scale))
            series = {label: pts for label, pts in series.items() if pts}
            if series:
                canvas = charts.PdfCanvas
                charts.PdfCanvas = WidePdfCanvas
                try:
                    draw_line_chart(directory / f"arity-{relation}-{size}-{suffix}-log.pdf",
                                    f"{relation}, 2^{size} {'entries' if relation == 'boolean' else 'rows'}: {suffix}",
                                    ylabel, series, lower_is_better=True, x_label="N (log scale)",
                                    log_scale=True, log_x=True)
                finally:
                    charts.PdfCanvas = canvas


def span(r, fmt=lambda x: f"{x:,.2f}"):
    if not r:
        return "--"
    lo, hi = fmt(r["min"]), fmt(r["max"])
    return lo if lo == hi else f"{lo}–{hi}"


def readme_section(data, summary):
    lines = ["### Arity sweep (batch, fan-in 8, incremental)", "",
             "WARP arity `a` is the number of inputs per accumulation step; after the first step, one input is the previous accumulator. Recursive fan-in `A` is the maximum number of child proofs per node. "
             "The [full sweep](bench-results/2026-11-29/arity-sweep/) compares one WARP step with one recursion layer (marking any fallback), arity 8 with fan-in 8 where both exist, and a binary WARP chain with binary recursive aggregation.",
             "", "At `N = 64`, cells are **prove ms / verify ms / proof bytes** for the full batch:", "",
             "| Relation | k or h | WARP 64 | WARP 2 | Recursive 64 | Recursive 2 | Independent WHIR |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for relation, size in FEATURED:
        p = data[relation, size, 64]
        rows = summary_lanes(p)
        vals = [" / ".join(format_value(rows[i], m, full=True) for m in METRICS) if rows[i] else "--"
                for i in (3, 1, 6, 4, 0)]
        if marked(p):
            vals[2] += " †"
        lines.append("| " + " | ".join([relation, str(size)] + vals) + " |")
    lines += ["", "Ratio ranges below are in **prove / verify / bytes** order; each range uses every measured pair that supports it.", ""]
    for key, label in COMP.items():
        vals = summary["ratios_ranges"][key]
        sample_note = " Recursive timings at `N ≥ 32` are single samples." if key == "incremental" else ""
        lines.append(f"- **{label}:** " + " / ".join(span(vals[m]) + "×" if vals[m] else "--" for m in METRICS) + "." + sample_note)
    ranges = summary["warp_arity_2_increment_ranges"]
    lines.append(f"- **Binary WARP cost per added step:** {span(ranges['proof_bytes_per_step'], lambda v: f'{v:,.0f}')} bytes and "
                 f"{span(ranges['verify_ns_per_step'], lambda v: f'{v / 1e6:.3f}')} ms of verification, estimated from the 7- and 63-step endpoints.")
    noise = summary["independent_whir_spread_over_reference_ranges"]
    lines.append("- **Independent WHIR noise indicator:** "
                 + " / ".join(span(noise[m], lambda v: f"{v:.1%}") for m in METRICS)
                 + " across configurations, measured as (max − min) across repeated run medians divided by the arity-`N` reference.")
    lines += ["- **Fixed parameters:** WARP kept `s = 52` and `t = 75` at every arity; the soundness bound was not re-derived per arity. The WHIR security target is 32 bits, not a deployment setting.",
              "- **Recursive statement:** The upstream multi-layer example does not pin child circuits, and the single- and multi-layer examples do not expose inner public values. Native and recursive measurements compare input workloads, not identical outer statements.",
              "- **Witnesses:** The native lanes share witnesses. Recursive Boolean uses its own generator for the same shape and distribution, not identical vectors; the amount of proving work does not depend on individual Boolean values. AIR input generation mirrors the upstream examples, but witness bytes were not compared across checkouts."]
    fallbacks = [f"{p['relation']} {p['size']} at N={p['n']}" for p in data.values() if marked(p)]
    other_failures = [f"{f['relation']} {f['size']} at N={f['n']}, fan-in {f['aggregation_arity']}"
                      for p in data.values() for f in p["failures"] if f["lane"] == "recursive"
                      and not (marked(p) and f["aggregation_arity"] == p["n"])]
    if fallbacks:
        lines.append("- **Recursive fallback (†):** " + "; ".join(fallbacks)
                     + " exceeded the one-layer folded-domain capacity and used fan-in 16 instead. The one-layer chart series omits these points.")
    if other_failures:
        lines.append("- **Other recursive failures:** " + "; ".join(other_failures) + "; see the raw logs.")
    elif not fallbacks:
        lines.append("- **Recursive completeness:** No failed recursive points or fallbacks.")
    return "\n".join(lines) + "\n"


def write_run_readme(directory, data, summary):
    lines = [
        "# WARP + WHIR arity sweep",
        "",
        "[Markdown tables](arity-sweep.md) · [LaTeX tables](arity-sweep.tex) · "
        "[Summary JSON](arity-sweep-summary.json) · [Figures](figures/)",
        "",
        "## Reproducing the measurements",
        "",
        "Run from the Plonky3 fork root on an idle machine, with the "
        "[previously documented upstream checkout and driver sources](../README.md#commands). "
        "The full expanded invocation of every point is in [run.log](run.log), in chronological order.",
        "",
        "```sh",
        'export UPSTREAM_DIR="$(cd ../Plonky3-recursion-whir && pwd)"',
        'export OUT_DIR="$PWD/target/bench-json/arity-sweep-$(date +%F)"',
        'mkdir -p "$OUT_DIR"',
        'set -o pipefail',
        'bash scripts/run_arity_sweep.sh 2>&1 | tee "$OUT_DIR/run.log"',
        'p=warp/bench-results/2026-11-29/arity-sweep',
        'mkdir -p "$p"',
        'cp "$OUT_DIR"/{boolean-native,boolean-recursive,air-native,air-recursive}.jsonl "$p/"',
        'cp "$OUT_DIR"/{run.log,phase-times.tsv} "$p/"',
        'PYTHONDONTWRITEBYTECODE=1 python3 scripts/summarize_arity_sweep.py "$p"',
        "```",
        "",
        "The runner sets `RUSTFLAGS=-Ctarget-cpu=native`, `CARGO_PROFILE_BENCH_LTO=thin`, "
        "`CARGO_TARGET_DIR=$PWD/target/native`, `RAYON_NUM_THREADS=16` and `P3_WHIR_SECURITY_LEVEL=32`. "
        "It resolves each native binary with `cargo bench --locked -p p3-warp --features recursive-parallel "
        "--bench <bench> --no-run --message-format=json` and invokes it from `warp/`, as Cargo does. "
        "It uses the upstream checkout's `target/native/optimized/examples` binaries; if missing, it builds "
        "them from that checkout with `cargo build --locked --profile optimized -p p3-recursion --features parallel "
        "--example <example>` and that checkout's own `CARGO_TARGET_DIR=$PWD/target/native`. "
        "Every recursive invocation uses `systemd-run --user --scope -p MemoryMax=50G -p MemorySwapMax=0` "
        "with `--security-level 32 --threads 16`.",
        "",
        "## Measurements and sample counts",
        "",
        "Commands run sequentially. The selected WARP arities satisfy "
        "`N = a + q(a - 1)` for integer `q >= 0`. Arity 4 is measured where valid and is included in the JSON.",
        "Every successful native row reports measured `samples`, one warmup, and the enclosing `run_arity`. "
        "For arity 2 at `N = 64` the runner first takes a separate one-warmup, one-sample pilot; if the "
        "slower lane's prove plus verify time exceeds 20 s, it takes three rather than five measured samples. "
        "The pilots are logged but are not pooled with measured runs.",
        "Recursive points use three samples except fan-in 2 at `N >= 32` (one sample to stay within the time budget).",
    ]
    native_reductions = [
        f"{p['relation']} {p['size']} at N={p['n']}, arity {a}"
        for p in data.values() for a, row in p["warp"].items() if row["samples"] < 5
    ]
    lines += ["", f"- Native sample reductions: {'; '.join(native_reductions) or 'none'}.",
              "- No sizes were dropped.",
              "- The independent WHIR reference is the row from the arity-`N` run. "
              "The summary records the range of medians over all independent rows for the same point, "
              "both as an absolute value and relative to the reference.",
              "- Prove time includes base proving plus aggregation for the upstream recursive lane. "
              "The native lanes use sumcheck arithmetization; the recursive lane uses STARK arithmetization "
              "with a WHIR PCS on upstream's newer Plonky3 release.",
              "- Proof bytes are serialized payload only: the sum of independent proofs, all WARP "
              "step proofs plus the terminal proof, or just the final recursive proof (not its base proofs). "
              "Upstream recursive verification includes decoding; native verification uses in-memory proofs.",
              "- The native lanes share witnesses. Recursive Boolean uses its own deterministic seed formula "
              "and samples `u32` rather than `u64`; it matches shape and distribution, not the individual vectors. "
              "The amount of proving work does not depend on individual Boolean values. Native AIR mirrors the "
              "upstream input generation; cross-checkout witness bytes were not compared.",
              "- WARP used `s = 52`, `t = 75` throughout; the soundness bound was not re-derived per arity. "
              "The upstream multi-layer example does not pin child circuits, and recursion does not expose the "
              "inner public values even in the single-layer case. The 32-bit target is not for deployment.",
              "", "## Wall time", ""]
    timing = directory / "phase-times.tsv"
    if timing.exists():
        phases = [line.split("\t") for line in timing.read_text().splitlines()[1:]]
        lines += ["| Phase | Seconds |", "| --- | ---: |"]
        lines += [f"| {phase} | {elapsed} |" for phase, elapsed in phases]
        lines += [f"| **Total through benchmark collection** | **{sum(int(t) for _, t in phases)}** |", ""]
    else:
        lines += ["No `phase-times.tsv` was supplied.", ""]
    lines += ["## Failures and fallback", ""]
    failures = [(p, f) for p in data.values() for f in p["failures"]]
    if failures:
        lines.append("Raw JSONL failure rows have `samples = 0`, the requested count, exit status, "
                     "and the full command output in `error`.")
        lines.append("")
        for p, f in failures:
            fan = f.get("aggregation_arity", f.get("arity"))
            alternate = " → fan-in 16 succeeded" if marked(p) and fan == p["n"] and f["lane"] == "recursive" else ""
            display = next((ln.strip() for ln in f["error"].splitlines()
                            if "FoldedDomainExceedsCapacity" in ln), None)
            if display is None:
                display = f"exit {f['exit_status']}; see the full error in the corresponding JSONL"
            lines.append(f"- {p['relation']} {p['size']}, N={p['n']}, {f['lane']} fan-in {fan} "
                         f"({f['attempt']}, {f['requested_samples']} requested): `{display}`{alternate}.")
    else:
        lines.append("None.")
    lines += ["", "Charts show only true one-layer runs on the recursive batch series; fan-in 16 "
              "fallbacks are not plotted as one-layer results.",
              "", "## Recursive peak RSS", "",
              "Process high-water marks per invocation, not WARP RSS or memory exclusive to proofs:",
              "", "| Actual fan-in | Peak RSS (KiB) | Successful points |", "| ---: | ---: | ---: |"]
    for fan, bounds in summary["recursive_peak_rss_kib_ranges"].items():
        lines.append(f"| {fan} | {span(bounds, lambda x: f'{x:,}')} | {bounds['points']} |")
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--print-readme-section", action="store_true")
    args = parser.parse_args()
    summary_path = args.directory / "arity-sweep-summary.json"
    if args.print_readme_section:
        summary = json.loads(summary_path.read_text())
        data = {}
        for point in summary["points"]:
            for lane in ("warp", "recursive"):
                point[lane] = {int(a): row for a, row in point[lane].items()}
            data[get_point(point)] = point
        print(readme_section(data, summary), end="")
        return
    data = load(args.directory)
    summary = summarize(data)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    write_tables(args.directory, data)
    write_figures(args.directory / "figures", data)
    write_run_readme(args.directory, data, summary)


if __name__ == "__main__":
    main()
