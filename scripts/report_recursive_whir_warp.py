#!/usr/bin/env python3
"""Render recursive WHIR vs WARP benchmark artifacts from JSONL outputs.

The script intentionally uses only the Python standard library so the report can
be regenerated on a clean benchmarking machine without dependency setup.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import pathlib
import statistics
from collections import defaultdict
from typing import Any


COLORS = [
    "#2f6f9f",
    "#c4512f",
    "#3f7f4f",
    "#8a5fbf",
    "#b7791f",
    "#59636e",
    "#b83280",
    "#2c7a7b",
]

RECURSIVE_COMPARE_BENCHMARKS = {
    "recursive_whir_vs_warp_whir_root",
    "recursive_whir_batched_whir_vs_warp_whir_root",
}


def has_batched_whir(row: dict[str, Any]) -> bool:
    timing = row.get("timing_nanos", {})
    return "batched_whir_metrics" in row and "batched_whir_prove_median" in timing


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line_no, raw in enumerate(path.read_text().splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as err:
            raise SystemExit(f"{path}:{line_no}: invalid JSONL: {err}") from err
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def ns_to_s(value: int | float | None) -> float:
    if value is None:
        return 0.0
    return float(value) / 1_000_000_000.0


def fmt_seconds(seconds: float) -> str:
    if seconds >= 1.0:
        return f"{seconds:.3f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.2f} ms"
    if seconds >= 1e-6:
        return f"{seconds * 1e6:.2f} us"
    return f"{seconds * 1e9:.0f} ns"


def fmt_ratio(numerator: float, denominator: float) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator / denominator:.2f}x"


def fmt_optional_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return fmt_seconds(float(value))


def fmt_optional_ratio(numerator: Any, denominator: Any) -> str:
    if numerator is None or denominator in (None, 0):
        return "n/a"
    return fmt_ratio(float(numerator), float(denominator))


def median(values: list[int | float]) -> float:
    if not values:
        return 0.0
    return float(statistics.median(values))


def escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def line_points(
    rows: list[dict[str, Any]],
    lane: str,
    metric_path: tuple[str, ...],
    arity: int = 2,
) -> dict[str, list[tuple[float, float]]]:
    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row.get("arity") != arity:
            continue
        value: Any = row
        for key in metric_path:
            value = value.get(key, {}) if isinstance(value, dict) else {}
        if not isinstance(value, (int, float)):
            continue
        name = f"{lane} k={row.get('k')}"
        series[name].append((float(row.get("n", 0)), float(value)))
    return {name: sorted(points) for name, points in sorted(series.items())}


def write_line_svg(
    path: pathlib.Path,
    title: str,
    y_label: str,
    series: dict[str, list[tuple[float, float]]],
    y_scale: float = 1.0,
) -> None:
    width = 920
    height = 520
    left = 76
    right = 210
    top = 48
    bottom = 74
    plot_w = width - left - right
    plot_h = height - top - bottom
    points = [(x, y * y_scale) for values in series.values() for x, y in values]
    if not points:
        path.write_text("<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\n")
        return
    min_x = min(x for x, _ in points)
    max_x = max(x for x, _ in points)
    min_y = 0.0
    max_y = max(y for _, y in points)
    if math.isclose(min_x, max_x):
        max_x += 1.0
    if math.isclose(min_y, max_y):
        max_y = min_y + 1.0

    def sx(x: float) -> float:
        return left + (x - min_x) / (max_x - min_x) * plot_w

    def sy(y: float) -> float:
        return top + plot_h - (y - min_y) / (max_y - min_y) * plot_h

    chunks = [
        f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">",
        "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>",
        f"<text x=\"{left}\" y=\"28\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"700\">{escape(title)}</text>",
        f"<line x1=\"{left}\" y1=\"{top + plot_h}\" x2=\"{left + plot_w}\" y2=\"{top + plot_h}\" stroke=\"#444\"/>",
        f"<line x1=\"{left}\" y1=\"{top}\" x2=\"{left}\" y2=\"{top + plot_h}\" stroke=\"#444\"/>",
        f"<text x=\"{left + plot_w / 2}\" y=\"{height - 24}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\">N</text>",
        f"<text x=\"18\" y=\"{top + plot_h / 2}\" transform=\"rotate(-90 18 {top + plot_h / 2})\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\">{escape(y_label)}</text>",
    ]
    for tick in range(5):
        y = min_y + (max_y - min_y) * tick / 4
        yy = sy(y)
        chunks.append(f"<line x1=\"{left - 4}\" y1=\"{yy:.1f}\" x2=\"{left + plot_w}\" y2=\"{yy:.1f}\" stroke=\"#e5e7eb\"/>")
        chunks.append(f"<text x=\"{left - 8}\" y=\"{yy + 4:.1f}\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\">{y:.2g}</text>")
    for tick in sorted({x for x, _ in points}):
        xx = sx(tick)
        chunks.append(f"<line x1=\"{xx:.1f}\" y1=\"{top + plot_h}\" x2=\"{xx:.1f}\" y2=\"{top + plot_h + 4}\" stroke=\"#444\"/>")
        chunks.append(f"<text x=\"{xx:.1f}\" y=\"{top + plot_h + 20}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"11\">{tick:g}</text>")

    for index, (name, values) in enumerate(series.items()):
        color = COLORS[index % len(COLORS)]
        coords = " ".join(f"{sx(x):.1f},{sy(y * y_scale):.1f}" for x, y in values)
        chunks.append(f"<polyline points=\"{coords}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2.5\"/>")
        for x, y in values:
            chunks.append(f"<circle cx=\"{sx(x):.1f}\" cy=\"{sy(y * y_scale):.1f}\" r=\"3.5\" fill=\"{color}\"/>")
        legend_y = top + 18 + index * 22
        chunks.append(f"<rect x=\"{left + plot_w + 24}\" y=\"{legend_y - 10}\" width=\"12\" height=\"12\" fill=\"{color}\"/>")
        chunks.append(f"<text x=\"{left + plot_w + 42}\" y=\"{legend_y}\" font-family=\"sans-serif\" font-size=\"12\">{escape(name)}</text>")

    chunks.append("</svg>")
    path.write_text("\n".join(chunks) + "\n")


def write_stacked_bar_svg(
    path: pathlib.Path,
    title: str,
    data: list[tuple[str, dict[str, float]]],
    components: list[str],
) -> None:
    width = max(920, 100 + len(data) * 54)
    height = 560
    left = 82
    right = 230
    top = 52
    bottom = 136
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_y = max((sum(values.get(component, 0.0) for component in components) for _, values in data), default=1.0)
    if max_y <= 0.0:
        max_y = 1.0
    bar_w = max(18, min(42, plot_w / max(len(data), 1) * 0.72))

    def sy(y: float) -> float:
        return top + plot_h - y / max_y * plot_h

    chunks = [
        f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">",
        "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>",
        f"<text x=\"{left}\" y=\"30\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"700\">{escape(title)}</text>",
        f"<line x1=\"{left}\" y1=\"{top + plot_h}\" x2=\"{left + plot_w}\" y2=\"{top + plot_h}\" stroke=\"#444\"/>",
        f"<line x1=\"{left}\" y1=\"{top}\" x2=\"{left}\" y2=\"{top + plot_h}\" stroke=\"#444\"/>",
    ]
    for tick in range(5):
        y = max_y * tick / 4
        yy = sy(y)
        chunks.append(f"<line x1=\"{left - 4}\" y1=\"{yy:.1f}\" x2=\"{left + plot_w}\" y2=\"{yy:.1f}\" stroke=\"#e5e7eb\"/>")
        chunks.append(f"<text x=\"{left - 8}\" y=\"{yy + 4:.1f}\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\">{y:.2g}</text>")

    for index, (label, values) in enumerate(data):
        x = left + (index + 0.5) * plot_w / max(len(data), 1) - bar_w / 2
        y_cursor = 0.0
        for component_index, component in enumerate(components):
            value = values.get(component, 0.0)
            y0 = sy(y_cursor)
            y1 = sy(y_cursor + value)
            chunks.append(
                f"<rect x=\"{x:.1f}\" y=\"{y1:.1f}\" width=\"{bar_w:.1f}\" height=\"{max(0.0, y0 - y1):.1f}\" fill=\"{COLORS[component_index % len(COLORS)]}\"/>"
            )
            y_cursor += value
        tx = x + bar_w / 2
        chunks.append(f"<text x=\"{tx:.1f}\" y=\"{top + plot_h + 16}\" text-anchor=\"end\" transform=\"rotate(-45 {tx:.1f} {top + plot_h + 16})\" font-family=\"sans-serif\" font-size=\"10\">{escape(label)}</text>")

    for index, component in enumerate(components):
        legend_y = top + 18 + index * 22
        chunks.append(f"<rect x=\"{left + plot_w + 24}\" y=\"{legend_y - 10}\" width=\"12\" height=\"12\" fill=\"{COLORS[index % len(COLORS)]}\"/>")
        chunks.append(f"<text x=\"{left + plot_w + 42}\" y=\"{legend_y}\" font-family=\"sans-serif\" font-size=\"12\">{escape(component)}</text>")

    chunks.append(f"<text x=\"20\" y=\"{top + plot_h / 2}\" transform=\"rotate(-90 20 {top + plot_h / 2})\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\">seconds</text>")
    chunks.append("</svg>")
    path.write_text("\n".join(chunks) + "\n")


def flatten_benchmark_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for row in rows:
        timing = row.get("timing_nanos", {})
        ind_metrics = row.get("independent_metrics", {})
        batched_metrics = row.get("batched_whir_metrics", {})
        rec_metrics = row.get("recursive_metrics", {})
        warp_metrics = row.get("warp_metrics", {})
        has_batched = has_batched_whir(row)
        flat.append(
            {
                "arity": row.get("arity"),
                "k": row.get("k"),
                "n": row.get("n"),
                "steps": row.get("steps"),
                "iterations": row.get("iterations"),
                "warmup": row.get("warmup"),
                "batched_whir_mode": row.get("batched_whir_mode") if has_batched else None,
                "independent_prove_s": ns_to_s(timing.get("independent_prove_median")),
                "batched_whir_prove_s": ns_to_s(timing.get("batched_whir_prove_median")) if has_batched else None,
                "recursive_prove_s": ns_to_s(timing.get("recursive_prove_median")),
                "warp_prove_s": ns_to_s(timing.get("warp_prove_median")),
                "independent_verify_s": ns_to_s(timing.get("independent_verify_median")),
                "batched_whir_verify_s": ns_to_s(timing.get("batched_whir_verify_median")) if has_batched else None,
                "recursive_verify_s": ns_to_s(timing.get("recursive_verify_median")),
                "warp_verify_s": ns_to_s(timing.get("warp_verify_median")),
                "independent_proof_bytes": ind_metrics.get("proof_bytes"),
                "batched_whir_proof_bytes": batched_metrics.get("proof_bytes") if has_batched else None,
                "recursive_proof_bytes": rec_metrics.get("proof_bytes"),
                "warp_proof_bytes": warp_metrics.get("proof_bytes"),
                "independent_verifier_payload_bytes": ind_metrics.get("verifier_payload_bytes"),
                "batched_whir_verifier_payload_bytes": batched_metrics.get("verifier_payload_bytes") if has_batched else None,
                "recursive_verifier_payload_bytes": rec_metrics.get("verifier_payload_bytes"),
                "warp_verifier_payload_bytes": warp_metrics.get("verifier_payload_bytes"),
                "independent_commitments": ind_metrics.get("commitments"),
                "batched_whir_commitments": batched_metrics.get("commitments") if has_batched else None,
                "recursive_commitments": rec_metrics.get("commitments"),
                "warp_commitments": warp_metrics.get("commitments"),
                "independent_opening_claims": ind_metrics.get("opening_claims"),
                "batched_whir_opening_claims": batched_metrics.get("opening_claims") if has_batched else None,
                "recursive_opening_claims": rec_metrics.get("opening_claims"),
                "warp_opening_claims": warp_metrics.get("opening_claims"),
                "independent_whir_queries": ind_metrics.get("whir_queries"),
                "batched_whir_queries": batched_metrics.get("whir_queries") if has_batched else None,
                "recursive_whir_queries": rec_metrics.get("whir_queries"),
                "warp_whir_queries": warp_metrics.get("whir_queries"),
                "independent_sumcheck_rounds": ind_metrics.get("sumcheck_rounds"),
                "batched_whir_sumcheck_rounds": batched_metrics.get("sumcheck_rounds") if has_batched else None,
                "recursive_sumcheck_rounds": rec_metrics.get("sumcheck_rounds"),
                "warp_sumcheck_rounds": warp_metrics.get("sumcheck_rounds"),
                "warp_rs_layout": row.get("rs_layout"),
                "warp_shift_queries": row.get("warp_shift_queries"),
                "warp_ood_samples": row.get("warp_ood_samples"),
                "warp_delta_acc": row.get("warp_delta_acc"),
                "warp_shift_query_bits": row.get("warp_shift_query_bits"),
                "warp_whir_constraints": row.get("warp_whir_constraints"),
                "warp_steps_bytes": row.get("warp_size_breakdown_bytes", {}).get("steps"),
                "warp_terminal_bytes": row.get("warp_size_breakdown_bytes", {}).get("terminal"),
                "recursive_table_count": rec_metrics.get("table_count"),
                "recursive_max_table_height": rec_metrics.get("max_table_height"),
                "recursive_total_table_cells": rec_metrics.get("total_table_cells"),
            }
        )
    return sorted(flat, key=lambda row: (row.get("arity") or 0, row.get("k") or 0, row.get("n") or 0))


def native_phase_table(native_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, Any, Any, str], list[float]] = defaultdict(list)
    for row in native_rows:
        if row.get("event") != "phase":
            continue
        key = (row.get("arity"), row.get("k"), row.get("n"), row.get("phase"))
        grouped[key].append(float(row.get("duration_nanos", 0)))

    out: list[dict[str, Any]] = []
    for (arity, k, n, phase), values in grouped.items():
        out.append(
            {
                "arity": arity,
                "k": k,
                "n": n,
                "phase": phase,
                "median_s": ns_to_s(median(values)),
                "samples": len(values),
            }
        )
    return sorted(out, key=lambda row: (row["arity"] or 0, row["k"] or 0, row["n"] or 0, row["phase"]))


def bottleneck_rows(native_rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, float]]]:
    phase_rows = native_phase_table(native_rows)
    by_shape: dict[tuple[Any, Any, Any], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    mapping = {
        "table_commitments": "commitments",
        "column_batch_commitments": "commitments",
        "read_bus_proof": "read_bus",
        "poseidon2_shift_bus_proof": "poseidon2_shift_bus",
        "local_constraint_proofs": "local_proofs",
        "whir_openings": "whir_openings",
        "column_batch_whir_openings": "whir_openings",
        "final_proof_assembly": "final_assembly",
        "verify_whir_native_circuit_proof": "verify",
    }
    for row in phase_rows:
        bucket = mapping.get(str(row["phase"]))
        if not bucket:
            continue
        by_shape[(row["arity"], row["k"], row["n"])][bucket] += float(row["median_s"])
    return [
        (f"a={arity} k={k} N={n}", dict(values))
        for (arity, k, n), values in sorted(by_shape.items(), key=lambda item: (item[0][0] or 0, item[0][1] or 0, item[0][2] or 0))
    ]


def local_detail_summary(native_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in native_rows if row.get("event") == "local_detail"]
    return {
        "rows": len(rows),
        "poseidon2_next_row_evals": sum(int(row.get("poseidon2_next_row_evals", 0)) for row in rows),
        "poseidon2_next_row_elapsed_ns": sum(int(row.get("poseidon2_next_row_elapsed_ns", 0)) for row in rows),
    }


def tamper_summary(path: pathlib.Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"path": None, "ok_rejects": [], "failed": False}
    lines = path.read_text().splitlines()
    ok_rejects = [line.strip().split("ok reject ", 1)[1] for line in lines if "ok reject " in line]
    failed = any("unexpectedly verified" in line or "panicked" in line for line in lines)
    return {"path": str(path), "ok_rejects": ok_rejects, "failed": failed}


def metadata_summary(metadata: dict[str, Any]) -> list[str]:
    commands = metadata.get("commands", {})
    git = commands.get("git_rev_parse_head", {}).get("output", "")
    status = commands.get("git_status_short", {}).get("output", "")
    rustc = commands.get("rustc_version_verbose", {}).get("output", "").splitlines()
    rustc_first = rustc[0] if rustc else ""
    platform = metadata.get("platform", {})
    return [
        f"- Generated at UTC: `{metadata.get('generated_at_utc', 'unknown')}`",
        f"- Commit: `{git or 'unknown'}`",
        f"- Dirty worktree: `{'yes' if status else 'no'}`",
        f"- Rust: `{rustc_first or 'unknown'}`",
        f"- Platform: `{platform.get('system', '')} {platform.get('release', '')} {platform.get('machine', '')}`",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-jsonl", action="append", default=[], type=pathlib.Path)
    parser.add_argument("--native-jsonl", action="append", default=[], type=pathlib.Path)
    parser.add_argument("--metadata", type=pathlib.Path)
    parser.add_argument("--tamper-log", type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    benchmark_rows = [
        row
        for path in args.benchmark_jsonl
        for row in read_jsonl(path)
        if row.get("benchmark") in RECURSIVE_COMPARE_BENCHMARKS
    ]
    native_rows = [row for path in args.native_jsonl for row in read_jsonl(path)]
    metadata = json.loads(args.metadata.read_text()) if args.metadata and args.metadata.exists() else {}
    tamper = tamper_summary(args.tamper_log)

    flat = flatten_benchmark_rows(benchmark_rows)
    native_phases = native_phase_table(native_rows)
    bottlenecks = bottleneck_rows(native_rows)
    local_summary = local_detail_summary(native_rows)

    write_csv(
        args.out_dir / "headline.csv",
        flat,
        [
            "arity",
            "k",
            "n",
            "steps",
            "iterations",
            "warmup",
            "batched_whir_mode",
            "independent_prove_s",
            "batched_whir_prove_s",
            "recursive_prove_s",
            "warp_prove_s",
            "independent_verify_s",
            "batched_whir_verify_s",
            "recursive_verify_s",
            "warp_verify_s",
            "independent_proof_bytes",
            "batched_whir_proof_bytes",
            "recursive_proof_bytes",
            "warp_proof_bytes",
            "independent_verifier_payload_bytes",
            "batched_whir_verifier_payload_bytes",
            "recursive_verifier_payload_bytes",
            "warp_verifier_payload_bytes",
            "independent_commitments",
            "batched_whir_commitments",
            "recursive_commitments",
            "warp_commitments",
            "independent_opening_claims",
            "batched_whir_opening_claims",
            "recursive_opening_claims",
            "warp_opening_claims",
            "independent_whir_queries",
            "batched_whir_queries",
            "recursive_whir_queries",
            "warp_whir_queries",
            "independent_sumcheck_rounds",
            "batched_whir_sumcheck_rounds",
            "recursive_sumcheck_rounds",
            "warp_sumcheck_rounds",
            "warp_rs_layout",
            "warp_shift_queries",
            "warp_ood_samples",
            "warp_delta_acc",
            "warp_shift_query_bits",
            "warp_whir_constraints",
            "warp_steps_bytes",
            "warp_terminal_bytes",
            "recursive_table_count",
            "recursive_max_table_height",
            "recursive_total_table_cells",
        ],
    )
    write_csv(args.out_dir / "native-phases.csv", native_phases, ["arity", "k", "n", "phase", "median_s", "samples"])

    prove_series = line_points(benchmark_rows, "independent WHIR", ("timing_nanos", "independent_prove_median"))
    for name, points in line_points(benchmark_rows, "batched WHIR", ("timing_nanos", "batched_whir_prove_median")).items():
        prove_series[name] = points
    for name, points in line_points(benchmark_rows, "recursive", ("timing_nanos", "recursive_prove_median")).items():
        prove_series[name] = points
    for name, points in line_points(benchmark_rows, "WARP", ("timing_nanos", "warp_prove_median")).items():
        prove_series[name] = points
    lane_count_label = "4 lanes" if any(has_batched_whir(row) for row in benchmark_rows) else "3 lanes"
    write_line_svg(args.out_dir / "prove-time-vs-n.svg", f"Prove Time vs N (arity=2, {lane_count_label})", "seconds", prove_series, 1e-9)

    verify_series = line_points(benchmark_rows, "independent WHIR", ("timing_nanos", "independent_verify_median"))
    for name, points in line_points(benchmark_rows, "batched WHIR", ("timing_nanos", "batched_whir_verify_median")).items():
        verify_series[name] = points
    for name, points in line_points(benchmark_rows, "recursive", ("timing_nanos", "recursive_verify_median")).items():
        verify_series[name] = points
    for name, points in line_points(benchmark_rows, "WARP", ("timing_nanos", "warp_verify_median")).items():
        verify_series[name] = points
    write_line_svg(args.out_dir / "verify-time-vs-n.svg", f"Verify Time vs N (arity=2, {lane_count_label})", "seconds", verify_series, 1e-9)

    proof_series = line_points(benchmark_rows, "independent WHIR", ("independent_metrics", "proof_bytes"))
    for name, points in line_points(benchmark_rows, "batched WHIR", ("batched_whir_metrics", "proof_bytes")).items():
        proof_series[name] = points
    for name, points in line_points(benchmark_rows, "recursive", ("recursive_metrics", "proof_bytes")).items():
        proof_series[name] = points
    for name, points in line_points(benchmark_rows, "WARP", ("warp_metrics", "proof_bytes")).items():
        proof_series[name] = points
    write_line_svg(args.out_dir / "proof-bytes-vs-n.svg", f"Proof Bytes vs N (arity=2, {lane_count_label})", "bytes", proof_series, 1.0)

    phase_bars = []
    warp_phase_bars = []
    for row in sorted(benchmark_rows, key=lambda item: (item.get("arity") or 0, item.get("k") or 0, item.get("n") or 0)):
        if row.get("arity") != 2:
            continue
        label = f"k={row.get('k')} N={row.get('n')}"
        phase_bars.append(
            (
                label,
                {name: ns_to_s(value) for name, value in row.get("recursive_phases_nanos", {}).items() if name != "total"},
            )
        )
        warp_phase_bars.append(
            (
                label,
                {
                    name: ns_to_s(value)
                    for name, value in row.get("warp_phases_nanos", {}).items()
                    if name != "total" and isinstance(value, (int, float))
                },
            )
        )
    write_stacked_bar_svg(
        args.out_dir / "recursive-phase-breakdown.svg",
        "Recursive WHIR Phase Breakdown",
        phase_bars,
        ["native_whir", "circuit_build", "trace_generation", "outer_proof"],
    )
    write_stacked_bar_svg(
        args.out_dir / "warp-phase-breakdown.svg",
        "WARP Phase Breakdown",
        warp_phase_bars,
        ["setup", "vacc_total", "terminal_prove"],
    )
    write_stacked_bar_svg(
        args.out_dir / "native-bottlenecks.svg",
        "WHIR-Native Outer Bottlenecks",
        bottlenecks,
        ["commitments", "read_bus", "poseidon2_shift_bus", "local_proofs", "whir_openings", "final_assembly", "verify"],
    )

    include_batched = any(row.get("batched_whir_prove_s") is not None for row in flat)
    report = [
        (
            "# Independent WHIR vs Batched WHIR vs Recursive WHIR vs WARP Benchmark Report"
            if include_batched
            else "# Independent WHIR vs Recursive WHIR vs WARP Benchmark Report"
        ),
        "",
        "## Abstract",
        "",
        "This report compares proof strategies for the same synthetic Boolean witness family. The independent lane emits and verifies N full native WHIR proofs without aggregation. When present, the batched WHIR lane commits all N witnesses under one shared base-field WHIR root and proves one deterministic random linear aggregate opening. The recursive lane verifies the N native WHIR proofs inside one WHIR-native outer proof. The WARP lane accumulates the same witness workload through the WARP V_ACC chain (Merkle-authenticated shift queries) and closes it with one terminal WHIR proof on the final accumulator.",
        "",
        "## Provenance",
        "",
        *metadata_summary(metadata),
        "",
        "## Protocol Boundary",
        "",
        "- Independent WHIR lane: N native WHIR PCS commitments, opening proofs, and verifications; this is a baseline, not an aggregate proof.",
        "- Batched WHIR lane: one shared-base WHIR commitment and one deterministic random linear aggregate opening. This is an optimized WHIR aggregation baseline, not WARP's accumulation/root statement.",
        "- Recursive lane: N native WHIR proofs, recursive verifier circuit construction, recursive trace generation, WHIR-native outer proof, and outer verification.",
        "- WARP lane: per-step accumulation (fresh encoding, stacked commitment, twin-constraint and batching sumchecks, accumulator commitment, Merkle openings), one terminal proof (Boolean-PESAT sumcheck, root batching sumcheck, one WHIR proof), and verification of both.",
        "- WARP is compared against both non-aggregating WHIR and the available batched-WHIR baseline, but the batched WHIR aggregate opening and WARP accumulation/root proof are not identical proof statements.",
        "",
        "## Headline Table",
        "",
    ]
    if include_batched:
        report.extend(
            [
                "| arity | k | N | indep prove | batched prove | rec prove | WARP prove | WARP/ind prove | WARP/bat prove | WARP/rec prove | indep verify | batched verify | rec verify | WARP verify | WARP/ind verify | WARP/bat verify | WARP/rec verify | indep proof B | batched proof B | rec proof B | WARP proof B | indep queries | batched queries | rec queries | WARP queries |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
    else:
        report.extend(
            [
                "| arity | k | N | indep prove | rec prove | WARP prove | WARP/ind prove | WARP/rec prove | indep verify | rec verify | WARP verify | WARP/ind verify | WARP/rec verify | indep proof B | rec proof B | WARP proof B | indep queries | rec queries | WARP queries |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
    for row in flat:
        if include_batched:
            report.append(
                "| {arity} | {k} | {n} | {ip} | {bp} | {rp} | {wp} | {ratio_ip} | {ratio_bp} | {ratio_rp} | {iv} | {bv} | {rv} | {wv} | {ratio_iv} | {ratio_bv} | {ratio_rv} | {ipb} | {bpb} | {rpb} | {wpb} | {iq} | {bq} | {rq} | {wq} |".format(
                    arity=row.get("arity"),
                    k=row.get("k"),
                    n=row.get("n"),
                    ip=fmt_seconds(float(row["independent_prove_s"])),
                    bp=fmt_optional_seconds(row.get("batched_whir_prove_s")),
                    rp=fmt_seconds(float(row["recursive_prove_s"])),
                    wp=fmt_seconds(float(row["warp_prove_s"])),
                    ratio_ip=fmt_ratio(float(row["warp_prove_s"]), float(row["independent_prove_s"])),
                    ratio_bp=fmt_optional_ratio(row.get("warp_prove_s"), row.get("batched_whir_prove_s")),
                    ratio_rp=fmt_ratio(float(row["warp_prove_s"]), float(row["recursive_prove_s"])),
                    iv=fmt_seconds(float(row["independent_verify_s"])),
                    bv=fmt_optional_seconds(row.get("batched_whir_verify_s")),
                    rv=fmt_seconds(float(row["recursive_verify_s"])),
                    wv=fmt_seconds(float(row["warp_verify_s"])),
                    ratio_iv=fmt_ratio(float(row["warp_verify_s"]), float(row["independent_verify_s"])),
                    ratio_bv=fmt_optional_ratio(row.get("warp_verify_s"), row.get("batched_whir_verify_s")),
                    ratio_rv=fmt_ratio(float(row["warp_verify_s"]), float(row["recursive_verify_s"])),
                    ipb=row.get("independent_proof_bytes"),
                    bpb=row.get("batched_whir_proof_bytes") or "n/a",
                    rpb=row.get("recursive_proof_bytes"),
                    wpb=row.get("warp_proof_bytes"),
                    iq=row.get("independent_whir_queries"),
                    bq=row.get("batched_whir_queries") or "n/a",
                    rq=row.get("recursive_whir_queries"),
                    wq=row.get("warp_whir_queries"),
                )
            )
        else:
            report.append(
                "| {arity} | {k} | {n} | {ip} | {rp} | {wp} | {ratio_ip} | {ratio_rp} | {iv} | {rv} | {wv} | {ratio_iv} | {ratio_rv} | {ipb} | {rpb} | {wpb} | {iq} | {rq} | {wq} |".format(
                    arity=row.get("arity"),
                    k=row.get("k"),
                    n=row.get("n"),
                    ip=fmt_seconds(float(row["independent_prove_s"])),
                    rp=fmt_seconds(float(row["recursive_prove_s"])),
                    wp=fmt_seconds(float(row["warp_prove_s"])),
                    ratio_ip=fmt_ratio(float(row["warp_prove_s"]), float(row["independent_prove_s"])),
                    ratio_rp=fmt_ratio(float(row["warp_prove_s"]), float(row["recursive_prove_s"])),
                    iv=fmt_seconds(float(row["independent_verify_s"])),
                    rv=fmt_seconds(float(row["recursive_verify_s"])),
                    wv=fmt_seconds(float(row["warp_verify_s"])),
                    ratio_iv=fmt_ratio(float(row["warp_verify_s"]), float(row["independent_verify_s"])),
                    ratio_rv=fmt_ratio(float(row["warp_verify_s"]), float(row["recursive_verify_s"])),
                    ipb=row.get("independent_proof_bytes"),
                    rpb=row.get("recursive_proof_bytes"),
                    wpb=row.get("warp_proof_bytes"),
                    iq=row.get("independent_whir_queries"),
                    rq=row.get("recursive_whir_queries"),
                    wq=row.get("warp_whir_queries"),
                )
            )

    report.extend(
        [
            "",
            "## Figures",
            "",
            "- [Prove time vs N](prove-time-vs-n.svg)",
            "- [Verify time vs N](verify-time-vs-n.svg)",
            "- [Proof bytes vs N](proof-bytes-vs-n.svg)",
            "- [Recursive phase breakdown](recursive-phase-breakdown.svg)",
            "- [WARP phase breakdown](warp-phase-breakdown.svg)",
            "- [WHIR-native bottlenecks](native-bottlenecks.svg)",
            "",
            "## Recursive Bottlenecks",
            "",
            "| shape | commitments | read bus | Poseidon2 shift | local proofs | WHIR openings | final assembly | verify |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, values in bottlenecks:
        report.append(
            "| {label} | {commitments} | {read_bus} | {poseidon2_shift_bus} | {local_proofs} | {whir_openings} | {final_assembly} | {verify} |".format(
                label=label,
                commitments=fmt_seconds(values.get("commitments", 0.0)),
                read_bus=fmt_seconds(values.get("read_bus", 0.0)),
                poseidon2_shift_bus=fmt_seconds(values.get("poseidon2_shift_bus", 0.0)),
                local_proofs=fmt_seconds(values.get("local_proofs", 0.0)),
                whir_openings=fmt_seconds(values.get("whir_openings", 0.0)),
                final_assembly=fmt_seconds(values.get("final_assembly", 0.0)),
                verify=fmt_seconds(values.get("verify", 0.0)),
            )
        )

    report.extend(
        [
            "",
            "## Poseidon2 Shift Diagnostic",
            "",
            f"- Local-detail rows: `{local_summary['rows']}`",
            f"- `poseidon2_next_row_evals`: `{local_summary['poseidon2_next_row_evals']}`",
            f"- `poseidon2_next_row_elapsed_ns`: `{local_summary['poseidon2_next_row_elapsed_ns']}`",
            "",
            "## Tamper Tests",
            "",
            f"- Tamper log: `{tamper.get('path') or 'not provided'}`",
            f"- Rejected tamper cases: `{len(tamper['ok_rejects'])}`",
            f"- Tamper run failed: `{'yes' if tamper['failed'] else 'no'}`",
            "",
            "## Limitations",
            "",
            "- The workload is a synthetic Boolean relation, not a full zkVM execution.",
            "- Measurements are single-machine timings and should be regenerated on the target hardware.",
            "- The independent-WHIR lane is a non-aggregating baseline; its proof bytes and verifier payload remain N proof objects rather than one succinct aggregate.",
            "- The batched-WHIR lane, when present, proves one deterministic random linear aggregate opening under a shared WHIR root; it does not prove WARP's accumulation transcript or finalizer/root obligations.",
            "- The WARP lane is an accumulation chain with a terminal WHIR proof, not recursive verification of the native WHIR proof objects.",
            "- Recursive WHIR may improve with better opening batching and further outer-proof engineering.",
            "- WARP proof size grows with N through the per-step V_ACC transcripts; the terminal proof is constant in N.",
            "",
            "## Reproducibility",
            "",
            "The runner stores raw `*.jsonl`, logs, `metadata.json`, CSV tables, and SVG figures in this directory. The headline timings come from `P3_WHIR_RECURSIVE_COMPARE_ITERS >= 5` and `P3_WHIR_RECURSIVE_COMPARE_WARMUP >= 1`; phase files are attribution runs and should not be used as low-noise headline timings.",
            "",
        ]
    )

    (args.out_dir / "recursive-whir-vs-warp-report.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
