#!/usr/bin/env python3
"""Summarize the control batch: H2 bridge, slot geometry, cascade leakage."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else float("nan")


def fmt(value, digits=3):
    return "—" if value != value else f"{value:.{digits}f}"


def load_runs(root: Path):
    runs = []
    for path in root.rglob("run.json"):
        data = json.loads(path.read_text())
        if data.get("completed", True):
            runs.append(data)
    return runs


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", default="runs/server_controls_106160/controls_106160")
    parser.add_argument("--hybrid", default="runs/offline_analysis/hybrid_gate.json")
    parser.add_argument("--output", default="runs/offline_analysis")
    args = parser.parse_args()

    root = Path(args.controls)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    sections = ["# Control analysis\n", f"Completed runs: {len(runs)}\n"]

    # H2 bridge
    h2_rows = []
    for budget in [24708, 32768, 66624]:
        means = {}
        entropies = {}
        for readout in ["gated_linear", "attention"]:
            sub = [
                r
                for r in runs
                if r["name"].startswith("h2_bridge")
                and r["config"]["model"]["readout"] == readout
                and r["config"]["model"]["readout_param_budget"] == budget
            ]
            means[readout] = [
                mean([r["final_metrics"][spec]["accuracy"] for r in sub])
                for spec in ["pairs8_dist0", "pairs16_dist0", "pairs32_dist0", "pairs64_dist0"]
            ]
            entropies[readout] = mean(
                [r["final_metrics"]["pairs8_dist0"].get("attn_entropy") for r in sub]
            )
        if "attention" not in means:
            continue
        h2_rows.append(
            [
                budget,
                fmt(means["gated_linear"][0]),
                fmt(means["attention"][0]),
                f"{100 * (means['attention'][0] - means['gated_linear'][0]):+.1f}",
                fmt(means["gated_linear"][1]),
                fmt(means["attention"][1]),
                fmt(entropies["attention"]),
            ]
        )
    sections.append("\n## H2 capacity bridge (16/16, 16 queries)\n")
    sections.append(
        md_table(
            ["Budget", "Gated p8", "Attention p8", "Gap pp", "Gated p16", "Attention p16", "Attn H p8"],
            h2_rows,
        )
    )

    # Slot geometry
    slot_rows = []
    for L, d in [(4, 16), (4, 32), (4, 64), (2, 32), (8, 32)]:
        for readout in ["attention", "slot_gated"]:
            sub = [
                r
                for r in runs
                if r["name"].startswith("a5_slot_geometry")
                and r["config"]["model"]["n_slots"] == L
                and r["config"]["model"]["slot_dim"] == d
                and r["config"]["model"]["readout"] == readout
            ]
            if not sub:
                continue
            vals = [r["final_metrics"]["len5120"]["accuracy"] for r in sub]
            slot_rows.append(
                [
                    L,
                    d,
                    readout,
                    fmt(mean(vals)),
                    " / ".join(fmt(v) for v in vals),
                    fmt(mean([r["final_metrics"]["len5120"].get("attn_entropy") for r in sub])),
                ]
            )
    sections.append("\n## Slot geometry (A5, len5120)\n")
    sections.append(
        md_table(["L", "slot_dim", "readout", "mean", "seeds", "attn H"], slot_rows)
    )

    # Cascade leakage
    cascade_rows = []
    for init in [-10, -6, -4]:
        sub = [
            r
            for r in runs
            if r["name"].startswith("a5_cascade_leakage")
            and r["config"]["model"]["cascade_leakage_init"] == init
        ]
        if not sub:
            continue
        vals = [(r["seed"], r["final_metrics"]["len5120"]["accuracy"]) for r in sub]
        cascade_rows.append(
            [
                init,
                fmt(mean([v for _, v in vals])),
                " / ".join(fmt(v) for _, v in sorted(vals)),
            ]
        )
    sections.append("\n## Cascade leakage initialization (A5, len5120)\n")
    sections.append(md_table(["Leakage logit", "mean", "seeds"], cascade_rows))

    # Hybrid gate
    hybrid_path = Path(args.hybrid)
    if hybrid_path.exists():
        hybrid = json.loads(hybrid_path.read_text())
        sections.append("\n## Hybrid learned gate (offline checkpoint analysis)\n")
        rows = [
            [
                f"{h['bias_init']:+.0f}",
                h["seed"],
                fmt(h["gate_mean"]),
                fmt(h["gate_frac_open"]),
                fmt(h["attn_entropy"]),
                fmt(h["pairs8_dist0"]),
            ]
            for h in hybrid
        ]
        sections.append(
            md_table(["Bias init", "seed", "gate mean", "frac open", "attn H", "p8"], rows)
        )

    report = "\n".join(sections) + "\n"
    (out / "controls_summary.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {out / 'controls_summary.md'}")


if __name__ == "__main__":
    main()
