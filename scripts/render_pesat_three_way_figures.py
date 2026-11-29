#!/usr/bin/env python3
"""Render the PESAT three-way (independent WHIR / recursive / WARP) figures,
table and summary JSON from native and recursive benchmark JSONL files."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from render_warp_benchmark_figures import (  # noqa: E402
    COLORS,
    PdfCanvas,
    draw_line_chart,
    fmt_bytes,
    fmt_time_ns,
)

IND, REC, WARP = "independent_whir_boolean", "recursive_stark_whir_upstream", "warp_terminal"
LABELS = {IND: "independent WHIR", REC: "recursive (WHIR PCS)", WARP: "WARP"}
LANES = (IND, REC, WARP)
LANE_COLORS = {
    LABELS[IND]: COLORS["gray"],
    LABELS[REC]: COLORS["blue"],
    LABELS[WARP]: COLORS["orange"],
}


def load(path: pathlib.Path | None, lanes: tuple[str, ...], arity: int) -> dict[tuple[str, int, int], dict]:
    out: dict[tuple[str, int, int], dict] = {}
    if path is None:
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        lane = row.get("lane")
        if lane not in lanes:
            continue
        a = row.get("arity")
        if lane == WARP and a is not None and int(a) != arity:
            continue
        out[(lane, int(row["k"]), int(row["n"]))] = row  # last wins
    return out


def series(data, metric: str, fixed: str, value: int) -> dict[str, list[tuple[float, float]]]:
    res: dict[str, list[tuple[float, float]]] = {}
    for lane in LANES:
        pts = []
        for (ln, k, n), row in sorted(data.items(), key=lambda kv: (kv[0][1], kv[0][2])):
            if ln != lane or (k if fixed == "k" else n) != value:
                continue
            x = float(n if fixed == "k" else k)
            v = {
                "prove": row["prove_ns"] / 1e9,
                "verify": row["verify_ns"] / 1e9,
                "proof": row["proof_bytes"] / 1e3,
            }[metric]
            pts.append((x, v))
        if pts:
            res[LABELS[lane]] = pts
    return res


def cell(data, lane, k, n, key, fmt) -> str:
    row = data.get((lane, k, n))
    return fmt(row[key]) if row and row.get(key) is not None else "--"


def write_table(path: pathlib.Path, data) -> None:
    points = sorted({(k, n) for _, k, n in data})
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{rrrrrrrrrrr}",
        r"\hline",
        r"$k$ & $N$ & ind. prove & rec. prove & WARP prove & ind. verify & rec. verify & WARP verify & ind. bytes & rec. bytes & WARP bytes \\",
        r"\hline",
    ]
    for k, n in points:
        cs = [cell(data, ln, k, n, "prove_ns", fmt_time_ns) for ln in LANES]
        cs += [cell(data, ln, k, n, "verify_ns", fmt_time_ns) for ln in LANES]
        cs += [cell(data, ln, k, n, "proof_bytes", fmt_bytes) for ln in LANES]
        lines.append(f"{k} & {n} & " + " & ".join(cs[i] for i in range(9)) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}%",
        r"}",
        r"\caption{Three-way arity-8 benchmark on KoalaBear at 32-bit WHIR security. "
        r"All lanes prove Booleanity of \(N\) committed vectors of length \(2^k\). "
        r"Times are medians over the samples of each lane; sizes are serialized proof bytes.}",
        r"\label{tab:three-way-a8-scale-json}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_summary(path: pathlib.Path, data, arity: int) -> None:
    def ratio(a, b):
        return a / b if a is not None and b else None

    out = []
    for k, n in sorted({(k, n) for _, k, n in data}):
        entry: dict[str, Any] = {"k": k, "n": n, "arity": arity, "lanes": {}, "ratios": {}}
        for ln in LANES:
            row = data.get((ln, k, n))
            if row:
                entry["lanes"][ln] = {
                    "prove_ns": row["prove_ns"],
                    "verify_ns": row["verify_ns"],
                    "proof_bytes": row["proof_bytes"],
                    "samples": row.get("samples"),
                }
        w = entry["lanes"].get(WARP)
        if w:
            r = data[(WARP, k, n)]
            if r.get("terminal_root_proof_bytes") is not None:
                w["terminal_root_proof_bytes"] = r["terminal_root_proof_bytes"]
        for name, ln in (("indep_over_warp", IND), ("recursive_over_warp", REC)):
            if ln in entry["lanes"] and w:
                entry["ratios"][name] = {
                    m: ratio(entry["lanes"][ln][m], w[m]) for m in ("prove_ns", "verify_ns", "proof_bytes")
                }
        out.append(entry)
    path.write_text(json.dumps(out, indent=2) + "\n")


def draw_phases(path: pathlib.Path, k: int, n: int, data) -> None:
    ind, rec, wp = data[(IND, k, n)], data[(REC, k, n)], data[(WARP, k, n)]
    phases = [
        ("ind", "commit", ind.get("commit_ns"), COLORS["gray"]),
        ("ind", "sumcheck", ind.get("sumcheck_ns"), COLORS["gray"]),
        ("ind", "open", ind.get("open_ns"), COLORS["gray"]),
        ("ind", "verify", ind["verify_ns"], COLORS["gray"]),
        ("rec", "base", rec.get("base_prove_ns"), COLORS["blue"]),
        ("rec", "prepare", rec.get("agg_prepare_ns"), COLORS["orange"]),
        ("rec", "witness", rec.get("agg_witness_ns"), COLORS["green"]),
        ("rec", "circ.prove", rec.get("agg_circuit_prove_ns"), COLORS["purple"]),
        ("rec", "verify", rec["verify_ns"], COLORS["blue"]),
        ("WARP", "acc.prove", wp.get("accumulation_prove_ns"), COLORS["black"]),
        ("WARP", "term.prove", wp.get("terminal_prove_ns"), COLORS["red"]),
        ("WARP", "replay", wp.get("step_replay_verify_ns"), COLORS["cyan"]),
        ("WARP", "term.verify", wp.get("terminal_verify_ns"), COLORS["brown"]),
    ]
    phases = [p for p in phases if p[2]]
    canvas = PdfCanvas(width=620.0, height=360.0)
    left, bottom, width, height = 62.0, 62.0, 420.0, 226.0
    canvas.text(28, 333, "Phase component times, arity 8", size=13, bold=True)
    canvas.text(28, bottom + height + 10, "seconds (log)", size=9)
    vals = [p[2] / 1e9 for p in phases]
    lo = math.floor(math.log10(min(vals) * 0.6))
    hi = math.ceil(math.log10(max(vals) * 1.6))
    ticks = [10**p for p in range(lo, hi + 1)]

    def sy(y: float) -> float:
        return bottom + (math.log10(y) - math.log10(ticks[0])) / (math.log10(ticks[-1]) - math.log10(ticks[0])) * height

    for t in ticks:
        canvas.line(left - 3, sy(t), left + width, sy(t), COLORS["gray"], 0.25)
        canvas.text(left - 7, sy(t) - 3, f"1e{int(math.log10(t))}", size=7.5, color=COLORS["gray"], align="right")
    canvas.line(left, bottom, left + width, bottom, COLORS["black"], 0.75)
    canvas.line(left, bottom, left, bottom + height, COLORS["black"], 0.75)
    slot = width / len(phases)
    bw = slot / 1.35
    for i, ((grp, name, ns, color), v) in enumerate(zip(phases, vals)):
        x = left + (i + 0.25) * slot
        canvas.rect(x, sy(ticks[0]), bw, max(sy(v) - sy(ticks[0]), 0.5), fill=color)
        canvas.text(x + bw / 2, sy(v) + 3, fmt_time_ns(ns), size=6.0, align="center")
        canvas.text(x + bw / 2, bottom - 18, grp, size=6.5, align="center")
        canvas.text(x + bw / 2, bottom - 29, name, size=6.0, align="center")
    canvas.text(500, 268, f"k={k}, N={n}", size=9, bold=True)
    canvas.text(500, 250, "component", size=8, color=COLORS["gray"])
    canvas.text(500, 237, "times", size=8, color=COLORS["gray"])
    canvas.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", type=pathlib.Path)
    ap.add_argument("--recursive", type=pathlib.Path)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--arity", type=int, default=8)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    data = load(a.native, (IND, WARP), a.arity)
    data.update(load(a.recursive, (REC,), a.arity))
    if not data:
        raise SystemExit("no rows loaded")
    ks = sorted({k for _, k, _ in data})
    written: list[str] = []
    metrics = [
        ("prove", "prover time", "seconds (log)"),
        ("verify", "verifier time", "seconds (log)"),
        ("proof", "proof bytes", "kB (log)"),
    ]
    for fixed, values in [("k", [k for k in (8, 12, 16) if k in ks]), ("n", [8])]:
        for v in values:
            for m, title, ylab in metrics:
                s = series(data, m, fixed, v)
                if not s:
                    continue
                suffix = f"k{v}" if fixed == "k" else "n8"
                name = f"three-way-a8-{suffix}-{m}-log.pdf"
                tag = f"k={v}" if fixed == "k" else f"N={v}"
                draw_line_chart(
                    a.out_dir / name,
                    f"{title}, arity {a.arity}, {tag}",
                    ylab,
                    s,
                    x_label="N" if fixed == "k" else "k",
                    log_scale=True,
                    colors=LANE_COLORS,
                    log_x=True,
                )
                written.append(name)
    common = [(k, n) for (ln, k, n) in data if ln == IND and (REC, k, n) in data and (WARP, k, n) in data]
    if common:
        k, n = max(common)
        draw_phases(a.out_dir / "three-way-a8-frontier-phases.pdf", k, n, data)
        written.append("three-way-a8-frontier-phases.pdf")
    write_table(a.out_dir / "three-way-a8-scale-table.tex", data)
    write_summary(a.out_dir / "three-way-a8-summary.json", data, a.arity)
    written += ["three-way-a8-scale-table.tex", "three-way-a8-summary.json"]
    print("wrote:\n" + "\n".join(f"  {a.out_dir / w}" for w in written))


if __name__ == "__main__":
    main()
