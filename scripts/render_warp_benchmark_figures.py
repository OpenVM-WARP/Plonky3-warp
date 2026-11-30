#!/usr/bin/env python3
"""Generate LaTeX-ready WARP/WHIR benchmark figures from JSONL.

The plotting code intentionally uses only the Python standard library.  The
output is simple vector PDF, so the LaTeX report only needs graphicx.
"""

from __future__ import annotations

import json
import math
import pathlib
from collections import defaultdict
from typing import Any, Iterable


ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "target" / "bench-json"
FIG_DIR = ROOT / "docs" / "figures"
RECURSIVE_COMPARE_BENCHMARKS = {
    "recursive_whir_vs_warp_whir_root",
    "recursive_whir_batched_whir_vs_warp_whir_root",
}

COLORS = {
    "blue": (0.18, 0.39, 0.62),
    "orange": (0.76, 0.32, 0.19),
    "green": (0.23, 0.50, 0.31),
    "purple": (0.45, 0.34, 0.66),
    "gray": (0.35, 0.38, 0.42),
    "black": (0.08, 0.09, 0.10),
    "red": (0.65, 0.18, 0.18),
    "cyan": (0.06, 0.52, 0.66),
    "brown": (0.52, 0.34, 0.16),
    "pink": (0.70, 0.25, 0.48),
    "olive": (0.43, 0.48, 0.18),
}


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise SystemExit(f"missing benchmark JSONL: {path}")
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


def read_first_existing_jsonl(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    for path in paths:
        if path.exists():
            return read_jsonl(path)
    names = ", ".join(str(path.relative_to(ROOT)) for path in paths)
    raise SystemExit(f"missing benchmark JSONL; tried {names}")


def read_existing_jsonls(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if path.exists():
            rows.extend(read_jsonl(path))
    if not rows:
        names = ", ".join(str(path.relative_to(ROOT)) for path in paths)
        raise SystemExit(f"missing benchmark JSONL; tried {names}")
    return rows


def dedupe_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last row for each benchmark/arity/k/N tuple.

    Benchmark JSONL files are append-only.  This lets reruns replace older rows
    for plotting without mutating the raw data.
    """

    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        benchmark = row.get("benchmark")
        if benchmark in RECURSIVE_COMPARE_BENCHMARKS:
            benchmark = "recursive_whir_compare"
        key = (
            benchmark,
            row.get("arity"),
            row.get("k"),
            row.get("n"),
            row.get("whir_soundness"),
        )
        deduped[key] = row
    return list(deduped.values())


def has_batched_whir(row: dict[str, Any]) -> bool:
    timing = row.get("timing_nanos", {})
    return "batched_whir_metrics" in row and "batched_whir_prove_median" in timing


def comparison_label(rows: Iterable[dict[str, Any]]) -> str:
    return "Four-lane" if any(has_batched_whir(row) for row in rows) else "Three-way"


def pdf_escape(text: object) -> str:
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def tex_escape(text: object) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


def text_width(text: object, size: float) -> float:
    return 0.52 * size * len(str(text))


class PdfCanvas:
    def __init__(self, width: float = 520.0, height: float = 340.0) -> None:
        self.width = width
        self.height = height
        self.ops: list[str] = []

    def set_stroke(self, color: tuple[float, float, float], width: float = 1.0) -> None:
        r, g, b = color
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w")

    def set_fill(self, color: tuple[float, float, float]) -> None:
        r, g, b = color
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: tuple[float, float, float] = COLORS["black"],
        width: float = 1.0,
    ) -> None:
        self.set_stroke(color, width)
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(
        self,
        points: list[tuple[float, float]],
        color: tuple[float, float, float],
        width: float = 1.5,
    ) -> None:
        if len(points) < 2:
            return
        self.set_stroke(color, width)
        head, *tail = points
        path = [f"{head[0]:.2f} {head[1]:.2f} m"]
        path.extend(f"{x:.2f} {y:.2f} l" for x, y in tail)
        path.append("S")
        self.ops.append(" ".join(path))

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
    ) -> None:
        if fill is not None:
            self.set_fill(fill)
            self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re f")
        if stroke is not None:
            self.set_stroke(stroke, 0.8)
            self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re S")

    def marker(self, x: float, y: float, color: tuple[float, float, float]) -> None:
        self.rect(x - 2.4, y - 2.4, 4.8, 4.8, fill=color)

    def text(
        self,
        x: float,
        y: float,
        text: object,
        size: float = 9.0,
        color: tuple[float, float, float] = COLORS["black"],
        bold: bool = False,
        align: str = "left",
    ) -> None:
        if align == "center":
            x -= text_width(text, size) / 2.0
        elif align == "right":
            x -= text_width(text, size)
        self.set_fill(color)
        font = "F2" if bold else "F1"
        self.ops.append(f"BT /{font} {size:.2f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({pdf_escape(text)}) Tj ET")

    def save(self, path: pathlib.Path) -> None:
        stream = "\n".join(self.ops).encode("latin-1", "replace")
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.0f} {self.height:.0f}] "
                "/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>"
            ).encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        ]
        chunks = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
        offsets: list[int] = []
        current = len(chunks[0])
        for idx, obj in enumerate(objects, 1):
            offsets.append(current)
            chunk = f"{idx} 0 obj\n".encode() + obj + b"\nendobj\n"
            chunks.append(chunk)
            current += len(chunk)
        xref_at = current
        xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()]
        xref.extend(f"{off:010d} 00000 n \n".encode() for off in offsets)
        trailer = (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n"
        ).encode()
        path.write_bytes(b"".join(chunks + xref + [trailer]))


def fmt_time_ns(ns: int | float) -> str:
    value = float(ns)
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.3g}s"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.3g}ms"
    if value >= 1_000:
        return f"{value / 1_000:.3g}us"
    return f"{value:.0f}ns"


def fmt_bytes(value: int | float) -> str:
    value = int(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.0f}k"
    return str(value)


def nice_ticks(max_y: float, count: int = 5) -> list[float]:
    if max_y <= 0:
        return [0, 1]
    raw = max_y / max(count - 1, 1)
    exp = math.floor(math.log10(raw))
    base = raw / (10**exp)
    step_base = 1 if base <= 1 else 2 if base <= 2 else 5 if base <= 5 else 10
    step = step_base * (10**exp)
    top = math.ceil(max_y / step) * step
    return [i * step for i in range(int(round(top / step)) + 1)]


def draw_line_chart(
    path: pathlib.Path,
    title: str,
    y_label: str,
    series: dict[str, list[tuple[float, float]]],
    baseline: float | None = None,
    lower_is_better: bool = False,
    x_label: str = "N",
    log_scale: bool = False,
    colors: dict[str, tuple[float, float, float]] | None = None,
    log_x: bool = False,
) -> None:
    canvas = PdfCanvas()
    left, bottom, width, height = 58.0, 52.0, 325.0, 230.0
    canvas.text(28, 313, title, size=13, bold=True)
    canvas.text(left + width / 2, 22, x_label, size=9, align="center")
    canvas.text(28, bottom + height + 10, y_label, size=9)
    if lower_is_better:
        canvas.text(392, 282, "lower is better", size=8, color=COLORS["gray"])

    points = [(x, y) for values in series.values() for x, y in values]
    xs = sorted({x for x, _ in points})
    min_x, max_x = min(xs), max(xs)
    if log_scale:
        positive_ys = [y for _, y in points if y > 0]
        min_y = min(positive_ys) * 0.6
        max_y = max(positive_ys) * 1.6
        if baseline is not None:
            max_y = max(max_y, baseline)
        min_log = math.floor(math.log10(min_y))
        max_log = math.ceil(math.log10(max_y))
        ticks_y = [10**p for p in range(min_log, max_log + 1)]
    else:
        max_y = max(y for _, y in points)
        if baseline is not None:
            max_y = max(max_y, baseline)
        ticks_y = nice_ticks(max_y * 1.08)
        max_y = ticks_y[-1]

    def sx(x: float) -> float:
        if log_x and max_x != min_x and min_x > 0:
            return left + (math.log(x) - math.log(min_x)) / (math.log(max_x) - math.log(min_x)) * width
        return left + (x - min_x) / (max_x - min_x) * width if max_x != min_x else left + width / 2

    def sy(y: float) -> float:
        if log_scale:
            return bottom + (math.log10(y) - math.log10(ticks_y[0])) / (
                math.log10(ticks_y[-1]) - math.log10(ticks_y[0])
            ) * height
        return bottom + y / max_y * height if max_y else bottom

    for tick in ticks_y:
        yy = sy(tick)
        canvas.line(left - 3, yy, left + width, yy, COLORS["gray"], 0.25)
        label = f"1e{int(math.log10(tick))}" if log_scale else f"{tick:.2g}"
        canvas.text(left - 7, yy - 3, label, size=7.5, color=COLORS["gray"], align="right")
    for x in xs:
        xx = sx(x)
        canvas.line(xx, bottom, xx, bottom - 3, COLORS["black"], 0.5)
        canvas.text(xx, bottom - 16, f"{int(x)}", size=7.5, align="center")
    canvas.line(left, bottom, left + width, bottom, COLORS["black"], 0.75)
    canvas.line(left, bottom, left, bottom + height, COLORS["black"], 0.75)
    if baseline is not None:
        yy = sy(baseline)
        canvas.line(left, yy, left + width, yy, COLORS["red"], 0.8)
        canvas.text(left + width + 5, yy - 3, "1.0x", size=7.5, color=COLORS["red"])

    palette = [
        COLORS["gray"],
        COLORS["blue"],
        COLORS["orange"],
        COLORS["green"],
        COLORS["purple"],
        COLORS["black"],
        COLORS["cyan"],
        COLORS["brown"],
        COLORS["pink"],
        COLORS["olive"],
        COLORS["red"],
    ]
    for idx, (name, values) in enumerate(series.items()):
        color = colors[name] if colors and name in colors else palette[idx % len(palette)]
        coords = [(sx(x), sy(y)) for x, y in values]
        canvas.polyline(coords, color, 1.7)
        for x, y in coords:
            canvas.marker(x, y, color)
        ly = 255 - idx * 17
        canvas.rect(397, ly - 2, 9, 9, fill=color)
        canvas.text(411, ly, name, size=8.5)
    canvas.save(path)


def root_actual_series(rows: Iterable[dict[str, Any]], metric: str) -> dict[str, list[tuple[float, float]]]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    rows_by_k = defaultdict(list)
    for row in rows:
        rows_by_k[int(row["k"])].append(row)
    for k in sorted(rows_by_k):
        grouped[f"WHIR k={k}"] = []
        grouped[f"WARP k={k}"] = []
        for row in sorted(rows_by_k[k], key=lambda r: r["n"]):
            n = float(row["n"])
            if metric == "prove_ms":
                grouped[f"WHIR k={k}"].append((n, row["timing_nanos"]["whir_prove_median"] / 1_000_000))
                grouped[f"WARP k={k}"].append((n, row["timing_nanos"]["warp_prove_median"] / 1_000_000))
            elif metric == "verify_ms":
                grouped[f"WHIR k={k}"].append((n, row["timing_nanos"]["whir_verify_median"] / 1_000_000))
                grouped[f"WARP k={k}"].append((n, row["timing_nanos"]["warp_verify_median"] / 1_000_000))
            elif metric == "proof_kb":
                grouped[f"WHIR k={k}"].append((n, row["proof_bytes"]["whir_artifact"] / 1_000))
                grouped[f"WARP k={k}"].append((n, row["proof_bytes"]["warp_proof"] / 1_000))
            else:
                raise ValueError(metric)
    return grouped


def three_way_actual_series(rows: Iterable[dict[str, Any]], metric: str) -> dict[str, list[tuple[float, float]]]:
    grouped = {
        "independent": [],
        "batched WHIR": [],
        "recursive": [],
        "WARP": [],
    }
    for row in sorted(rows, key=lambda r: r["k"]):
        k = float(row["k"])
        if metric == "prove_s":
            grouped["independent"].append((k, row["timing_nanos"]["independent_prove_median"] / 1_000_000_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((k, row["timing_nanos"]["batched_whir_prove_median"] / 1_000_000_000))
            grouped["recursive"].append((k, row["timing_nanos"]["recursive_prove_median"] / 1_000_000_000))
            grouped["WARP"].append((k, row["timing_nanos"]["warp_prove_median"] / 1_000_000_000))
        elif metric == "verify_s":
            grouped["independent"].append((k, row["timing_nanos"]["independent_verify_median"] / 1_000_000_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((k, row["timing_nanos"]["batched_whir_verify_median"] / 1_000_000_000))
            grouped["recursive"].append((k, row["timing_nanos"]["recursive_verify_median"] / 1_000_000_000))
            grouped["WARP"].append((k, row["timing_nanos"]["warp_verify_median"] / 1_000_000_000))
        elif metric == "proof_kb":
            grouped["independent"].append((k, row["independent_metrics"]["proof_bytes"] / 1_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((k, row["batched_whir_metrics"]["proof_bytes"] / 1_000))
            grouped["recursive"].append((k, row["recursive_metrics"]["proof_bytes"] / 1_000))
            grouped["WARP"].append((k, row["warp_metrics"]["proof_bytes"] / 1_000))
        else:
            raise ValueError(metric)
    return {name: values for name, values in grouped.items() if values}


def three_way_actual_series_by_n(
    rows: Iterable[dict[str, Any]], metric: str, k_filter: int
) -> dict[str, list[tuple[float, float]]]:
    grouped = {
        "independent": [],
        "batched WHIR": [],
        "recursive": [],
        "WARP": [],
    }
    selected = [row for row in rows if int(row["k"]) == k_filter]
    if not selected:
        raise SystemExit(f"no three-way rows for k={k_filter}")
    for row in sorted(selected, key=lambda r: r["n"]):
        n = float(row["n"])
        if metric == "prove_s":
            grouped["independent"].append((n, row["timing_nanos"]["independent_prove_median"] / 1_000_000_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((n, row["timing_nanos"]["batched_whir_prove_median"] / 1_000_000_000))
            grouped["recursive"].append((n, row["timing_nanos"]["recursive_prove_median"] / 1_000_000_000))
            grouped["WARP"].append((n, row["timing_nanos"]["warp_prove_median"] / 1_000_000_000))
        elif metric == "verify_s":
            grouped["independent"].append((n, row["timing_nanos"]["independent_verify_median"] / 1_000_000_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((n, row["timing_nanos"]["batched_whir_verify_median"] / 1_000_000_000))
            grouped["recursive"].append((n, row["timing_nanos"]["recursive_verify_median"] / 1_000_000_000))
            grouped["WARP"].append((n, row["timing_nanos"]["warp_verify_median"] / 1_000_000_000))
        elif metric == "proof_kb":
            grouped["independent"].append((n, row["independent_metrics"]["proof_bytes"] / 1_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((n, row["batched_whir_metrics"]["proof_bytes"] / 1_000))
            grouped["recursive"].append((n, row["recursive_metrics"]["proof_bytes"] / 1_000))
            grouped["WARP"].append((n, row["warp_metrics"]["proof_bytes"] / 1_000))
        else:
            raise ValueError(metric)
    return {name: values for name, values in grouped.items() if values}


def three_way_actual_series_by_k(
    rows: Iterable[dict[str, Any]], metric: str, n_filter: int
) -> dict[str, list[tuple[float, float]]]:
    grouped = {
        "independent": [],
        "batched WHIR": [],
        "recursive": [],
        "WARP": [],
    }
    selected = [row for row in rows if int(row["n"]) == n_filter]
    if not selected:
        raise SystemExit(f"no three-way rows for N={n_filter}")
    seen: set[int] = set()
    for row in sorted(selected, key=lambda r: r["k"]):
        k = int(row["k"])
        if k in seen:
            continue
        seen.add(k)
        x = float(k)
        if metric == "prove_s":
            grouped["independent"].append((x, row["timing_nanos"]["independent_prove_median"] / 1_000_000_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((x, row["timing_nanos"]["batched_whir_prove_median"] / 1_000_000_000))
            grouped["recursive"].append((x, row["timing_nanos"]["recursive_prove_median"] / 1_000_000_000))
            grouped["WARP"].append((x, row["timing_nanos"]["warp_prove_median"] / 1_000_000_000))
        elif metric == "verify_s":
            grouped["independent"].append((x, row["timing_nanos"]["independent_verify_median"] / 1_000_000_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((x, row["timing_nanos"]["batched_whir_verify_median"] / 1_000_000_000))
            grouped["recursive"].append((x, row["timing_nanos"]["recursive_verify_median"] / 1_000_000_000))
            grouped["WARP"].append((x, row["timing_nanos"]["warp_verify_median"] / 1_000_000_000))
        elif metric == "proof_kb":
            grouped["independent"].append((x, row["independent_metrics"]["proof_bytes"] / 1_000))
            if has_batched_whir(row):
                grouped["batched WHIR"].append((x, row["batched_whir_metrics"]["proof_bytes"] / 1_000))
            grouped["recursive"].append((x, row["recursive_metrics"]["proof_bytes"] / 1_000))
            grouped["WARP"].append((x, row["warp_metrics"]["proof_bytes"] / 1_000))
        else:
            raise ValueError(metric)
    return {name: values for name, values in grouped.items() if values}


def pick_row(rows: Iterable[dict[str, Any]], *, k: int, n: int) -> dict[str, Any]:
    candidates = [row for row in rows if int(row["k"]) == k and int(row["n"]) == n]
    if not candidates:
        raise SystemExit(f"no row for k={k}, N={n}")
    return candidates[-1]


def pick_max_recursive_prover_row(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    candidates = list(rows)
    if not candidates:
        raise SystemExit("no rows for phase component chart")
    return max(candidates, key=lambda row: row["timing_nanos"]["recursive_prove_median"])


def draw_grouped_bar_chart(
    path: pathlib.Path,
    title: str,
    y_label: str,
    categories: list[str],
    groups: list[tuple[str, list[float], tuple[float, float, float]]],
    log_scale: bool = False,
    baseline: float | None = None,
) -> None:
    canvas = PdfCanvas()
    left, bottom, width, height = 58.0, 56.0, 325.0, 226.0
    canvas.text(28, 313, title, size=13, bold=True)
    canvas.text(28, bottom + height + 10, y_label, size=9)
    values = [value for _, vals, _ in groups for value in vals if value > 0]
    min_y = min(values) * 0.6 if log_scale else 0.0
    max_y = max(values) * (1.6 if log_scale else 1.15)
    if baseline is not None:
        max_y = max(max_y, baseline)
    if log_scale:
        min_log = math.floor(math.log10(min_y))
        max_log = math.ceil(math.log10(max_y))
        ticks = [10**p for p in range(min_log, max_log + 1)]
    else:
        ticks = nice_ticks(max_y)
        max_y = ticks[-1]

    def sy(y: float) -> float:
        if log_scale:
            return bottom + (math.log10(y) - math.log10(ticks[0])) / (math.log10(ticks[-1]) - math.log10(ticks[0])) * height
        return bottom + y / max_y * height if max_y else bottom

    for tick in ticks:
        yy = sy(tick)
        canvas.line(left - 3, yy, left + width, yy, COLORS["gray"], 0.25)
        label = f"1e{int(math.log10(tick))}" if log_scale else f"{tick:.2g}"
        canvas.text(left - 7, yy - 3, label, size=7.5, color=COLORS["gray"], align="right")
    canvas.line(left, bottom, left + width, bottom, COLORS["black"], 0.75)
    canvas.line(left, bottom, left, bottom + height, COLORS["black"], 0.75)
    if baseline is not None:
        yy = sy(baseline)
        canvas.line(left, yy, left + width, yy, COLORS["red"], 0.8)

    cat_w = width / len(categories)
    bar_w = min(16.0, cat_w / (len(groups) + 1.2))
    for c_idx, category in enumerate(categories):
        center = left + cat_w * (c_idx + 0.5)
        canvas.text(center, bottom - 18, category, size=8.5, align="center")
        group_start = center - (len(groups) * bar_w) / 2.0
        for g_idx, (_, vals, color) in enumerate(groups):
            value = vals[c_idx]
            x = group_start + g_idx * bar_w
            y0 = sy(ticks[0]) if log_scale else bottom
            y1 = sy(value)
            canvas.rect(x, y0, bar_w * 0.82, max(y1 - y0, 0.5), fill=color)
    for idx, (label, _, color) in enumerate(groups):
        ly = 255 - idx * 17
        canvas.rect(397, ly - 2, 9, 9, fill=color)
        canvas.text(411, ly, label, size=8.5)
    canvas.save(path)


def draw_phase_component_chart(path: pathlib.Path, title: str, row: dict[str, Any]) -> None:
    canvas = PdfCanvas(width=620.0, height=360.0)
    left, bottom, width, height = 62.0, 62.0, 420.0, 226.0
    canvas.text(28, 333, title, size=13, bold=True)
    canvas.text(28, bottom + height + 10, "seconds (log)", size=9)

    phases = [
        ("ind\nWHIR", row["independent_phases_nanos"]["full_pcs"] / 1_000_000_000, COLORS["gray"]),
        ("rec\nnative", row["recursive_phases_nanos"]["native_whir"] / 1_000_000_000, COLORS["blue"]),
        ("rec\nbuild", row["recursive_phases_nanos"]["circuit_build"] / 1_000_000_000, COLORS["orange"]),
        ("rec\ntrace", row["recursive_phases_nanos"]["trace_generation"] / 1_000_000_000, COLORS["green"]),
        ("rec\nouter", row["recursive_phases_nanos"]["outer_proof"] / 1_000_000_000, COLORS["purple"]),
        ("WARP\nVACC", row["warp_phases_nanos"]["vacc_total"] / 1_000_000_000, COLORS["black"]),
        (
            "WARP\nterminal",
            row["warp_phases_nanos"].get(
                "terminal_prove",
                row["warp_phases_nanos"].get("dacc", 0) + row["warp_phases_nanos"].get("root_whir", 0),
            )
            / 1_000_000_000,
            COLORS["red"],
        ),
    ]
    values = [value for _, value, _ in phases if value > 0]
    min_log = math.floor(math.log10(min(values) * 0.6))
    max_log = math.ceil(math.log10(max(values) * 1.6))
    ticks = [10**p for p in range(min_log, max_log + 1)]

    def sy(y: float) -> float:
        return bottom + (math.log10(y) - math.log10(ticks[0])) / (
            math.log10(ticks[-1]) - math.log10(ticks[0])
        ) * height

    for tick in ticks:
        yy = sy(tick)
        canvas.line(left - 3, yy, left + width, yy, COLORS["gray"], 0.25)
        canvas.text(left - 7, yy - 3, f"1e{int(math.log10(tick))}", size=7.5, color=COLORS["gray"], align="right")
    canvas.line(left, bottom, left + width, bottom, COLORS["black"], 0.75)
    canvas.line(left, bottom, left, bottom + height, COLORS["black"], 0.75)

    bar_w = width / (len(phases) * 1.35)
    for idx, (label, value, color) in enumerate(phases):
        x = left + (idx + 0.25) * (width / len(phases))
        y0 = sy(ticks[0])
        y1 = sy(value)
        canvas.rect(x, y0, bar_w, max(y1 - y0, 0.5), fill=color)
        label_lines = label.split("\n")
        canvas.text(x + bar_w / 2, bottom - 18, label_lines[0], size=7.0, align="center")
        canvas.text(x + bar_w / 2, bottom - 29, label_lines[1], size=7.0, align="center")

    canvas.text(500, 268, f"k={row['k']}, N={row['n']}", size=9, bold=True)
    canvas.text(500, 250, "component", size=8, color=COLORS["gray"])
    canvas.text(500, 237, "times", size=8, color=COLORS["gray"])
    canvas.save(path)


def closest_by_n(rows: list[dict[str, Any]], target_n: int) -> dict[tuple[int, int], dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        key = (int(row["arity"]), int(row["k"]))
        current = out.get(key)
        if current is None or abs(int(row["n"]) - target_n) < abs(int(current["n"]) - target_n):
            out[key] = row
    return out


def write_root_table(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{rrrrrrrrr}",
        r"\hline",
        r"$k$ & $N$ & steps & WHIR prove & WARP prove & WHIR verify & WARP verify & WHIR bytes & WARP bytes \\",
        r"\hline",
    ]
    for row in sorted(rows, key=lambda r: (r["k"], r["n"])):
        t = row["timing_nanos"]
        b = row["proof_bytes"]
        lines.append(
            f"{row['k']} & {row['n']} & {row['steps']} & "
            f"{fmt_time_ns(t['whir_prove_median'])} & "
            f"{fmt_time_ns(t['warp_prove_median'])} & "
            f"{fmt_time_ns(t['whir_verify_median'])} & "
            f"{fmt_time_ns(t['warp_verify_median'])} & "
            f"{fmt_bytes(b['whir_artifact'])} & "
            f"{fmt_bytes(b['warp_proof'])} \\\\"
        )
    lines.extend(
        [
            r"\hline",
        r"\end{tabular}%",
        r"}",
            (
                r"\caption{Arity-8 root-kernel benchmark generated from "
                r"\texttt{root-a8-scale.jsonl}.}"
            ),
            r"\label{tab:warp-root-a8-json}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def write_three_way_table(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    label = "tab:three-way-a8-n8-json" if "-n8-" in path.name else "tab:three-way-a8-scale-json"
    include_batched = any(has_batched_whir(row) for row in rows)
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{rrrrrrrrrrrrrr}" if include_batched else r"\begin{tabular}{rrrrrrrrrrr}",
        r"\hline",
        (
            r"$k$ & $N$ & ind. prove & bat. prove & rec. prove & WARP prove & ind. verify & bat. verify & rec. verify & WARP verify & ind. bytes & bat. bytes & rec. bytes & WARP bytes \\"
            if include_batched
            else r"$k$ & $N$ & ind. prove & rec. prove & WARP prove & ind. verify & rec. verify & WARP verify & ind. bytes & rec. bytes & WARP bytes \\"
        ),
        r"\hline",
    ]
    for row in sorted(rows, key=lambda r: (r["k"], r["n"])):
        t = row["timing_nanos"]
        im = row["independent_metrics"]
        bm = row.get("batched_whir_metrics", {})
        rm = row["recursive_metrics"]
        wm = row["warp_metrics"]
        if include_batched:
            lines.append(
                f"{row['k']} & {row['n']} & "
                f"{fmt_time_ns(t['independent_prove_median'])} & "
                f"{fmt_time_ns(t['batched_whir_prove_median']) if has_batched_whir(row) else 'n/a'} & "
                f"{fmt_time_ns(t['recursive_prove_median'])} & "
                f"{fmt_time_ns(t['warp_prove_median'])} & "
                f"{fmt_time_ns(t['independent_verify_median'])} & "
                f"{fmt_time_ns(t['batched_whir_verify_median']) if has_batched_whir(row) else 'n/a'} & "
                f"{fmt_time_ns(t['recursive_verify_median'])} & "
                f"{fmt_time_ns(t['warp_verify_median'])} & "
                f"{fmt_bytes(im['proof_bytes'])} & "
                f"{fmt_bytes(bm['proof_bytes']) if has_batched_whir(row) else 'n/a'} & "
                f"{fmt_bytes(rm['proof_bytes'])} & "
                f"{fmt_bytes(wm['proof_bytes'])} \\\\"
            )
        else:
            lines.append(
                f"{row['k']} & {row['n']} & "
                f"{fmt_time_ns(t['independent_prove_median'])} & "
                f"{fmt_time_ns(t['recursive_prove_median'])} & "
                f"{fmt_time_ns(t['warp_prove_median'])} & "
                f"{fmt_time_ns(t['independent_verify_median'])} & "
                f"{fmt_time_ns(t['recursive_verify_median'])} & "
                f"{fmt_time_ns(t['warp_verify_median'])} & "
                f"{fmt_bytes(im['proof_bytes'])} & "
                f"{fmt_bytes(rm['proof_bytes'])} & "
                f"{fmt_bytes(wm['proof_bytes'])} \\\\"
            )
    lines.extend(
        [
            r"\hline",
        r"\end{tabular}%",
        r"}",
            (
                rf"\caption{{{comparison_label(rows)} arity-8 benchmark generated from "
                r"the completed KoalaBear JSONL shards. The recursive lane is shown to "
                r"document the cost of proving native WHIR verification inside a WHIR-native "
                r"outer proof.}"
            ),
            rf"\label{{{label}}}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    root_a8 = read_jsonl(BENCH_DIR / "root-a8-scale.jsonl")
    root_a4 = read_jsonl(BENCH_DIR / "warp-whir-root-a4-koala.jsonl")
    root_a2 = read_jsonl(BENCH_DIR / "warp-whir-root-a2-koala.jsonl")
    koala_three_way_paths = [
        BENCH_DIR / "four-lane-recursive-a8-full-scale.jsonl",
        BENCH_DIR / "four-lane-recursive-a8-k12-scale.jsonl",
        BENCH_DIR / "four-lane-recursive-a8-k12-large-scale.jsonl",
        BENCH_DIR / "four-lane-recursive-a8-k16-small-scale.jsonl",
        BENCH_DIR / "four-lane-recursive-a8-k16-scale.jsonl",
        BENCH_DIR / "three-way-recursive-a8-full-scale.jsonl",
        BENCH_DIR / "three-way-recursive-a8-k12-scale.jsonl",
        BENCH_DIR / "three-way-recursive-a8-k12-large-scale.jsonl",
        BENCH_DIR / "three-way-recursive-a8-k16-small-scale.jsonl",
        BENCH_DIR / "three-way-recursive-a8-k16-scale.jsonl",
    ]
    three_way = dedupe_rows(
        read_existing_jsonls(koala_three_way_paths)
    )
    three_way_by_k = dedupe_rows(
        read_existing_jsonls(koala_three_way_paths)
    )
    three_way_ks = sorted({int(row["k"]) for row in three_way})
    lane_label = comparison_label(three_way)

    draw_line_chart(
        FIG_DIR / "warp-root-a8-prove-time.pdf",
        "Root kernel prover time, arity 8",
        "milliseconds (log)",
        root_actual_series(root_a8, "prove_ms"),
        log_scale=True,
    )
    draw_line_chart(
        FIG_DIR / "warp-root-a8-verify-time.pdf",
        "Root kernel verifier time, arity 8",
        "milliseconds (log)",
        root_actual_series(root_a8, "verify_ms"),
        log_scale=True,
    )
    draw_line_chart(
        FIG_DIR / "warp-root-a8-proof-size.pdf",
        "Root kernel proof size, arity 8",
        "kB (log)",
        root_actual_series(root_a8, "proof_kb"),
        log_scale=True,
    )

    near = closest_by_n(root_a2 + root_a4 + root_a8, 16)
    categories = [f"k={k}" for k in (8, 12, 16)]
    arity_groups = []
    for arity, color_name in [(2, "gray"), (4, "orange"), (8, "blue")]:
        vals = []
        for k in (8, 12, 16):
            row = near[(arity, k)]
            vals.append(row["proof_bytes"]["warp_proof"] / 1_000)
        arity_groups.append((f"arity {arity}", vals, COLORS[color_name]))
    draw_grouped_bar_chart(
        FIG_DIR / "warp-arity-near-n16-proof-size.pdf",
        "WARP proof size near N=16",
        "kB",
        categories,
        arity_groups,
    )

    draw_line_chart(
        FIG_DIR / "three-way-a8-k8-prove-log.pdf",
        f"{lane_label} prover time, arity 8, k=8",
        "seconds (log)",
        three_way_actual_series_by_n(three_way, "prove_s", 8),
        x_label="N",
        log_scale=True,
    )
    draw_line_chart(
        FIG_DIR / "three-way-a8-k8-verify-log.pdf",
        f"{lane_label} verifier time, arity 8, k=8",
        "seconds (log)",
        three_way_actual_series_by_n(three_way, "verify_s", 8),
        x_label="N",
        log_scale=True,
    )
    draw_line_chart(
        FIG_DIR / "three-way-a8-k8-proof-log.pdf",
        f"{lane_label} proof bytes, arity 8, k=8",
        "kB (log)",
        three_way_actual_series_by_n(three_way, "proof_kb", 8),
        x_label="N",
        log_scale=True,
    )
    for k in (12, 16):
        if k not in three_way_ks:
            continue
        draw_line_chart(
            FIG_DIR / f"three-way-a8-k{k}-prove-log.pdf",
            f"{lane_label} prover time, arity 8, k={k}",
            "seconds (log)",
            three_way_actual_series_by_n(three_way, "prove_s", k),
            x_label="N",
            log_scale=True,
        )
        draw_line_chart(
            FIG_DIR / f"three-way-a8-k{k}-verify-log.pdf",
            f"{lane_label} verifier time, arity 8, k={k}",
            "seconds (log)",
            three_way_actual_series_by_n(three_way, "verify_s", k),
            x_label="N",
            log_scale=True,
        )
        draw_line_chart(
            FIG_DIR / f"three-way-a8-k{k}-proof-log.pdf",
            f"{lane_label} proof bytes, arity 8, k={k}",
            "kB (log)",
            three_way_actual_series_by_n(three_way, "proof_kb", k),
            x_label="N",
            log_scale=True,
        )
    draw_line_chart(
        FIG_DIR / "three-way-a8-n8-prove-log.pdf",
        f"{lane_label} prover time, arity 8, N=8",
        "seconds (log)",
        three_way_actual_series_by_k(three_way_by_k, "prove_s", 8),
        x_label="k",
        log_scale=True,
    )
    draw_line_chart(
        FIG_DIR / "three-way-a8-n8-verify-log.pdf",
        f"{lane_label} verifier time, arity 8, N=8",
        "seconds (log)",
        three_way_actual_series_by_k(three_way_by_k, "verify_s", 8),
        x_label="k",
        log_scale=True,
    )
    draw_line_chart(
        FIG_DIR / "three-way-a8-n8-proof-log.pdf",
        f"{lane_label} proof bytes, arity 8, N=8",
        "kB (log)",
        three_way_actual_series_by_k(three_way_by_k, "proof_kb", 8),
        x_label="k",
        log_scale=True,
    )
    draw_phase_component_chart(
        FIG_DIR / "three-way-a8-frontier-phases.pdf",
        "Phase component times, arity 8",
        pick_max_recursive_prover_row(three_way),
    )
    write_root_table(FIG_DIR / "warp-root-a8-scale-table.tex", root_a8)
    write_three_way_table(FIG_DIR / "three-way-a8-scale-table.tex", three_way)
    write_three_way_table(
        FIG_DIR / "three-way-a8-n8-table.tex",
        [row for row in three_way_by_k if int(row["n"]) == 8],
    )
    print(f"wrote benchmark figures to {FIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
