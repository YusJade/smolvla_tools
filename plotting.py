"""Training loss JSONL logging and loss/LR curve plotting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np


def append_loss_record(jsonl_path: Path, record: Dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_loss_history(jsonl_path: Path) -> List[Dict[str, Any]]:
    if not jsonl_path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    n = len(values)
    if n == 0:
        return values
    w = max(1, min(int(window), n))
    if w == 1:
        return values.copy()
    out = np.empty(n, dtype=np.float64)
    csum = np.cumsum(np.insert(values.astype(np.float64), 0, 0.0))
    for i in range(n):
        lo = max(0, i - w + 1)
        out[i] = (csum[i + 1] - csum[lo]) / float(i - lo + 1)
    return out


def render_loss_curve(
    history: Sequence[Dict[str, Any]],
    output_png: Path,
    title: str = "SmolVLA Training Loss",
    smooth_window: int = 25,
    eval_history: Optional[Sequence[Dict[str, Any]]] = None,
) -> Path:
    """Render training loss (raw + moving average) and learning rate curve to PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("Cannot render loss curve from empty history.")

    steps = np.array([int(r["step"]) for r in history], dtype=np.int64)
    losses = np.array([float(r["loss"]) for r in history], dtype=np.float64)
    lrs = np.array([float(r.get("lr", 0.0)) for r in history], dtype=np.float64)
    win = max(1, min(int(smooth_window), max(1, len(losses) // 5 or 1)))
    ma_losses = _moving_average(losses, win)

    has_eval = bool(eval_history)
    n_rows = 3 if has_eval else 2
    height = 7.8 if has_eval else 5.8
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(9.5, height),
        sharex=True,
        layout="constrained",
    )
    if n_rows == 1:
        axes = [axes]

    # Panel 1: Loss
    ax_loss = axes[0]
    ax_loss.plot(steps, losses, color="#93c5fd", alpha=0.55, linewidth=1.0, label="Raw Loss")
    ax_loss.plot(steps, ma_losses, color="#1d4ed8", linewidth=2.0, label=f"Moving Avg (w={win})")
    min_idx = int(np.argmin(ma_losses))
    ax_loss.scatter(
        [steps[min_idx]],
        [ma_losses[min_idx]],
        color="#dc2626",
        zorder=5,
        s=32,
        label=f"Min MA: {ma_losses[min_idx]:.4f} @ step {steps[min_idx]}",
    )
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title(title, fontsize=12, fontweight="bold")
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Learning rate
    ax_lr = axes[1]
    ax_lr.plot(steps, lrs, color="#0f766e", linewidth=1.8, label="Learning Rate")
    ax_lr.set_ylabel("LR")
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax_lr.grid(True, linestyle="--", alpha=0.35)
    ax_lr.legend(loc="upper right", fontsize=8.5)

    # Optional Panel 3: Periodic Eval Success Rate (supports both ID and OOD curves)
    if has_eval and eval_history:
        ax_ev = axes[2]
        id_pts = [
            (int(e["step"]), float(e["success_rate"]) * 100.0)
            for e in eval_history
            if str(e.get("eval_type", "ood")).lower() == "id"
            and "step" in e
            and float(e.get("success_rate", -1)) >= 0
        ]
        ood_pts = [
            (int(e["step"]), float(e["success_rate"]) * 100.0)
            for e in eval_history
            if str(e.get("eval_type", "ood")).lower() != "id"
            and "step" in e
            and float(e.get("success_rate", -1)) >= 0
        ]
        if id_pts:
            id_pts.sort(key=lambda x: x[0])
            ax_ev.plot(
                [p[0] for p in id_pts],
                [p[1] for p in id_pts],
                marker="s",
                color="#16a34a",
                linewidth=2.0,
                label="ID Eval Success Rate (%)",
            )
        if ood_pts:
            ood_pts.sort(key=lambda x: x[0])
            ax_ev.plot(
                [p[0] for p in ood_pts],
                [p[1] for p in ood_pts],
                marker="o",
                color="#ea580c",
                linewidth=2.0,
                label="OOD Eval Success Rate (%)",
            )
        ax_ev.set_ylim(-5, 105)
        ax_ev.set_ylabel("Success (%)")
        ax_ev.grid(True, linestyle="--", alpha=0.35)
        ax_ev.legend(loc="upper left", fontsize=8.5)

    axes[-1].set_xlabel("Optimizer Step")
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_png


def render_rl_curve(
    history: Sequence[Dict[str, Any]],
    output_png: Path,
    title: str = "Residual RL Training (SmolVLA)",
    eval_history: Optional[Sequence[Dict[str, Any]]] = None,
) -> Path:
    """Render Residual RL training curves: episode reward, grasp/success rate, residual norm, and optional eval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("Cannot render RL curve from empty history.")

    env_steps = np.array([int(r["env_steps"]) for r in history], dtype=np.int64)
    rewards = np.array([float(r.get("mean_ep_reward", 0.0)) for r in history], dtype=np.float64)
    grasp_sr = np.array([float(r.get("grasp_rate", 0.0)) * 100.0 for r in history], dtype=np.float64)
    succ_sr = np.array([float(r.get("success_rate", 0.0)) * 100.0 for r in history], dtype=np.float64)
    delta_norm = np.array([float(r.get("mean_delta_abs", 0.0)) for r in history], dtype=np.float64)

    has_eval = bool(eval_history)
    n_rows = 4 if has_eval else 3
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(9.5, 2.7 * n_rows),
        sharex=True,
        layout="constrained",
    )

    axes[0].plot(env_steps, rewards, color="#1d4ed8", linewidth=1.8, label="Mean Episode Reward")
    axes[0].set_ylabel("Reward")
    axes[0].set_title(title, fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=8.5)

    axes[1].plot(env_steps, grasp_sr, color="#d97706", linewidth=1.8, label="Train Grasp Rate (%)")
    axes[1].plot(env_steps, succ_sr, color="#16a34a", linewidth=2.0, label="Train Success Rate (%)")
    axes[1].set_ylim(-5, 105)
    axes[1].set_ylabel("Rate (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8.5)

    axes[2].plot(env_steps, delta_norm, color="#7c3aed", linewidth=1.6, label="Mean |Δa|")
    axes[2].set_ylabel("|Δa|")
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper left", fontsize=8.5)

    if has_eval and eval_history:
        ax_ev = axes[3]
        for etype, color, marker, label in (
            ("id", "#16a34a", "s", "ID Eval Success (%)"),
            ("ood", "#ea580c", "o", "OOD Eval Success (%)"),
        ):
            pts = sorted(
                (int(e.get("env_steps", e.get("step", 0))), float(e["success_rate"]) * 100.0)
                for e in eval_history
                if str(e.get("eval_type", "ood")).lower() == etype and float(e.get("success_rate", -1)) >= 0
            )
            if pts:
                ax_ev.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, color=color, linewidth=2.0, label=label)
        ax_ev.set_ylim(-5, 105)
        ax_ev.set_ylabel("Eval (%)")
        ax_ev.grid(True, linestyle="--", alpha=0.35)
        ax_ev.legend(loc="upper left", fontsize=8.5)

    axes[-1].set_xlabel("Environment Steps")
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_png
