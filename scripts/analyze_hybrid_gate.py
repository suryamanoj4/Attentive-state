#!/usr/bin/env python3
"""Analyze learned hybrid-readout gate usage from saved checkpoints.

The training loop does not log the hybrid gate, so this script reconstructs each
hybrid model, loads ``best.pt``, and records the sigmoid gate statistics and
attention entropy on a fresh batch from the training task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from readout_recurrence.config import ExperimentConfig
from readout_recurrence.data import build_task
from readout_recurrence.models import HybridReadout, build_model


def unwrap_hybrid(readout):
    current = readout
    while hasattr(current, "readout"):
        current = current.readout
    return current


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs",
        default="runs/server_followups_105433/followups_103960",
    )
    parser.add_argument("--output", default="runs/offline_analysis")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    root = Path(args.runs)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_json in sorted(root.glob("hybrid/**/run.json")):
        run = json.loads(run_json.read_text())
        if not run.get("completed", False):
            continue
        cfg = ExperimentConfig.from_dict(run["config"])
        task = build_task(cfg.task, seed=cfg.seed)
        model = build_model(cfg.model, task.vocab_size, task.out_dim)
        checkpoint = run_json.parent / "best.pt"
        if not checkpoint.exists():
            continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()

        hybrid = unwrap_hybrid(model.readout)
        if not isinstance(hybrid, HybridReadout):
            continue

        captured: dict[str, torch.Tensor] = {}

        def hook(_module, _inputs, output, store=captured):
            store["gate"] = torch.sigmoid(output).detach()

        handle = hybrid.gate.register_forward_hook(hook)
        batch = task.sample(args.batch_size)
        with torch.no_grad():
            _, aux = model(batch.input_ids)
        handle.remove()

        gate = captured["gate"]
        metrics = run.get("final_metrics", {})
        row = {
            "run": run_json.parent.name,
            "seed": cfg.seed,
            "bias_init": cfg.model.hybrid_gate_bias_init,
            "gate_mean": float(gate.mean()),
            "gate_std": float(gate.std()),
            "gate_frac_open": float((gate > 0.5).float().mean()),
            "gate_min": float(gate.min()),
            "gate_max": float(gate.max()),
            "attn_entropy": float(aux.get("attn_entropy", float("nan"))),
            "attn_max": float(aux.get("attn_max", float("nan"))),
            "pairs8_dist0": float(metrics.get("pairs8_dist0", {}).get("accuracy", float("nan"))),
            "pairs16_dist0": float(metrics.get("pairs16_dist0", {}).get("accuracy", float("nan"))),
            "pairs32_dist0": float(metrics.get("pairs32_dist0", {}).get("accuracy", float("nan"))),
            "pairs64_dist0": float(metrics.get("pairs64_dist0", {}).get("accuracy", float("nan"))),
        }
        rows.append(row)
        print(
            f"{row['run']}: bias={row['bias_init']:+.0f} seed={row['seed']} "
            f"gate={row['gate_mean']:.3f} open={row['gate_frac_open']:.3f} "
            f"H={row['attn_entropy']:.3f} p8={row['pairs8_dist0']:.3f}"
        )

    (out_dir / "hybrid_gate.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {out_dir / 'hybrid_gate.json'}")


if __name__ == "__main__":
    main()
