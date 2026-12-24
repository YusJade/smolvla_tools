#!/usr/bin/env python3
"""Controlled single-variable diagnostic experiments for SmolVLA SFT on StackCube-v1.

Provides 3 clean, isolated ablation presets (each changing ONE variable at a time):
  1. `overfit_10seed`:
       Sanity check on 10 fixed seeds (3001..3010), frozen SigLIP, unfreeze VLM text (vlm_lr=1e-5),
       3,000 steps. If ID success cannot reach >= 50-80% here, the bottleneck is NOT data scale.
  2. `unfreeze_vision_10seed`:
       Identical to `overfit_10seed`, EXCEPT `unfreeze_vision_encoder=True` (vlm_lr=5e-6).
       Directly isolates whether frozen SigLIP is blind to the small 2cm red cube.
  3. `unfreeze_vision_960`:
       Full 960-episode run with `unfreeze_vlm=True` + `unfreeze_vision_encoder=True` (vlm_lr=5e-6),
       12,000 steps, batch_size=32 x grad_accum=2, to test OOD generalization gain.

Usage:
  python test/run_single_var_diag.py --exp overfit_10seed --dry-run
  python test/run_single_var_diag.py --exp unfreeze_vision_10seed
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import Dict, List


TOOLS_DIR = Path(__file__).resolve().parent.parent


PRESETS: Dict[str, Dict[str, str]] = {
    "overfit_10seed": {
        "desc": "10-seed overfit sanity check (frozen SigLIP, unfreeze VLM text @ 1e-5, 3k steps)",
        "seed_range": "3001:3018",  # yields ~10 matched episodes from the 960-ep superset
        "steps": "3000",
        "batch_size": "16",
        "grad_accum": "2",
        "lr": "1e-4",
        "vlm_lr": "1e-5",
        "unfreeze_vlm": "true",
        "unfreeze_vision_encoder": "false",
        "save_interval": "1000",
        "id_eval_interval": "1000",
        "ood_eval_interval": "0",
        "chunk_size": "20",
        "action_horizon_exec": "4",
    },
    "unfreeze_vision_10seed": {
        "desc": "Single-var ablation: unfreeze SigLIP vision encoder on same 10 seeds (vlm_lr=5e-6, 3k steps)",
        "seed_range": "3001:3018",
        "steps": "3000",
        "batch_size": "16",
        "grad_accum": "2",
        "lr": "1e-4",
        "vlm_lr": "5e-6",
        "unfreeze_vlm": "true",
        "unfreeze_vision_encoder": "true",
        "save_interval": "1000",
        "id_eval_interval": "1000",
        "ood_eval_interval": "0",
        "chunk_size": "20",
        "action_horizon_exec": "4",
    },
    "unfreeze_vision_960": {
        "desc": "Full 960-ep SFT with unfrozen SigLIP vision encoder (vlm_lr=5e-6, 12k steps)",
        "seed_range": "3001:4000",
        "steps": "12000",
        "batch_size": "32",
        "grad_accum": "2",
        "lr": "1e-4",
        "vlm_lr": "5e-6",
        "unfreeze_vlm": "true",
        "unfreeze_vision_encoder": "true",
        "save_interval": "2000",
        "id_eval_interval": "2000",
        "ood_eval_interval": "2000",
        "chunk_size": "20",
        "action_horizon_exec": "4",
    },
}


def build_cmd(exp_name: str, pretrained: str, extra_args: List[str]) -> List[str]:
    p = PRESETS[exp_name]
    cmd = [
        sys.executable,
        str(TOOLS_DIR / "train_smolvla.py"),
        "--task",
        "StackCube-v1",
        "--tag",
        f"diag_{exp_name}",
        "--split",
        "train",
        "--seed-range",
        p["seed_range"],
        "--collect-mode",
        "clean",
        "--pretrained",
        pretrained,
        "--steps",
        p["steps"],
        "--batch-size",
        p["batch_size"],
        "--grad-accum",
        p["grad_accum"],
        "--lr",
        p["lr"],
        "--vlm-lr",
        p["vlm_lr"],
        "--warmup-steps",
        "200",
        "--ema-decay",
        "0.99",
        "--chunk-size",
        p["chunk_size"],
        "--action-horizon-exec",
        p["action_horizon_exec"],
        "--save-interval",
        p["save_interval"],
        "--log-interval",
        "100",
        "--plot-interval",
        "200",
        "--id-eval-interval",
        p["id_eval_interval"],
        "--id-eval-max-episodes",
        "10",
        "--id-eval-save-video",
    ]
    if p["unfreeze_vlm"] == "true":
        cmd.append("--unfreeze-vlm")
    if p["unfreeze_vision_encoder"] == "true":
        cmd.append("--unfreeze-vision-encoder")
    if int(p["ood_eval_interval"]) > 0:
        cmd.extend(
            [
                "--ood-eval-interval",
                p["ood_eval_interval"],
                "--ood-eval-seed-range",
                "2001:2020",
                "--ood-eval-save-video",
            ]
        )
    else:
        cmd.append("--no-ood-eval")
    cmd.extend(extra_args)
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Run single-variable SmolVLA diagnostic experiments.")
    parser.add_argument("--exp", required=True, choices=sorted(PRESETS.keys()))
    parser.add_argument("--pretrained", default="/root/TRAJ/models/smolvla/smolvla_base")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command without executing")
    args, unknown = parser.parse_known_args()

    print(f"[diag] Preset `{args.exp}`: {PRESETS[args.exp]['desc']}")
    cmd = build_cmd(args.exp, args.pretrained, unknown)
    print("[diag] Command:\n  " + " ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(TOOLS_DIR))


if __name__ == "__main__":
    raise SystemExit(main())
