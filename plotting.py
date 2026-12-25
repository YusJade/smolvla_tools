"""Training loss JSONL logging and Endfield-UI styled loss/LR/RL curve plotting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from smolvla_tools.endfield_style import (
    apply_matplotlib_style,
    draw_figure_chrome,
    draw_signal_callout,
    style_panel_axis,
)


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


def _fmt_step_axis(ax) -> None:
    from matplotlib.ticker import FuncFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(round(x)):,}" if x >= 0 else ""))


def render_loss_curve(
    history: Sequence[Dict[str, Any]],
    output_png: Path,
    title: str = "SmolVLA Training Loss",
    smooth_window: int = 25,
    eval_history: Optional[Sequence[Dict[str, Any]]] = None,
    theme: str = "light",
) -> Path:
    """Render Endfield-styled training loss (raw + MA), LR, and optional ID/OOD eval curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("Cannot render loss curve from empty history.")

    t = apply_matplotlib_style(theme)

    steps = np.array([int(r["step"]) for r in history], dtype=np.int64)
    losses = np.array([float(r["loss"]) for r in history], dtype=np.float64)
    lrs = np.array([float(r.get("lr", 0.0)) for r in history], dtype=np.float64)
    win = max(1, min(int(smooth_window), max(1, len(losses) // 5 or 1)))
    ma_losses = _moving_average(losses, win)
    min_idx = int(np.argmin(ma_losses))
    last_step = int(steps[-1])
    last_ma = float(ma_losses[-1])

    id_pts: List[tuple[int, float]] = []
    ood_pts: List[tuple[int, float]] = []
    if eval_history:
        for e in eval_history:
            if "step" not in e or float(e.get("success_rate", -1)) < 0:
                continue
            pt = (int(e["step"]), float(e["success_rate"]) * 100.0)
            if str(e.get("eval_type", "ood")).lower() == "id":
                id_pts.append(pt)
            else:
                ood_pts.append(pt)
        id_pts.sort(key=lambda x: x[0])
        ood_pts.sort(key=lambda x: x[0])

    has_eval = bool(id_pts or ood_pts)
    n_rows = 3 if has_eval else 2
    fig_h = 8.8 if has_eval else 6.4
    fig = plt.figure(figsize=(10.5, fig_h), facecolor=t["paper"])

    gs = fig.add_gridspec(
        n_rows,
        1,
        height_ratios=[1.35, 0.85, 1.0] if has_eval else [1.45, 0.9],
        left=0.085,
        right=0.955,
        top=0.845,
        bottom=0.07,
        hspace=0.34,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(n_rows)]
    for i in range(n_rows - 1):
        axes[i].sharex(axes[-1])
        plt.setp(axes[i].get_xticklabels(), visible=False)

    best_ood = max((p[1] for p in ood_pts), default=None)
    meta_parts = [f"STEPS {last_step:,}", f"MA({win}) {last_ma:.5f}", f"MIN {ma_losses[min_idx]:.5f}"]
    if best_ood is not None:
        meta_parts.append(f"BEST OOD {best_ood:.1f}%")
    draw_figure_chrome(
        fig,
        eyebrow="SMOLVLA SFT TELEMETRY",
        title=title,
        meta_right="  |  ".join(meta_parts),
        theme=theme,
    )

    # Panel 1: Flow-Matching Loss (step-based post-warmup zoom works on both full & downsampled logs)
    ax_loss = axes[0]
    clipped_note = ""
    y_hi = None
    if len(losses) >= 20 and int(steps[-1]) >= 1000:
        post_mask = steps >= 500
        if np.any(post_mask):
            p99_tail = float(np.percentile(losses[post_mask], 99.0))
            y_candidate = max(0.055, p99_tail * 1.25, float(np.max(ma_losses[post_mask])) * 1.25)
            if float(np.max(losses)) > y_candidate * 1.5:
                y_hi = y_candidate
                clipped_note = f"INIT {float(np.max(losses)):.2f}  |  "

    style_panel_axis(
        ax_loss,
        code="01 / LOSS",
        label="Flow-Matching MSE Loss",
        right_note=f"{clipped_note}LATEST {losses[-1]:.5f}  |  MA({win}) {last_ma:.5f}",
        theme=theme,
    )
    ax_loss.plot(steps, losses, color=t["raw"], linewidth=0.85, alpha=0.85, label="Raw Step Loss")
    ax_loss.plot(steps, ma_losses, color=t["trace"], linewidth=2.2, label=f"Moving Avg (w={win})")
    ax_loss.scatter(
        [steps[min_idx]],
        [ma_losses[min_idx]],
        marker="s",
        s=46,
        facecolor=t["signal"],
        edgecolor=t["ink"],
        linewidth=1.2,
        zorder=8,
        label=f"Min MA {ma_losses[min_idx]:.5f} @ {steps[min_idx]:,}",
    )
    min_rel = float(steps[min_idx] - steps[0]) / max(1.0, float(steps[-1] - steps[0]))
    dx = -132 if min_rel > 0.62 else 12
    draw_signal_callout(
        ax_loss,
        float(steps[min_idx]),
        float(ma_losses[min_idx]),
        f"MIN {ma_losses[min_idx]:.5f} @ {steps[min_idx]:,}",
        theme=theme,
        xytext=(dx, 22),
    )
    if y_hi is not None:
        ax_loss.set_ylim(0.0, y_hi)
    ax_loss.set_ylabel("MSE LOSS", fontsize=8.0, fontweight="bold")
    ax_loss.legend(loc="upper right", frameon=True)

    # Panel 2: Learning Rate Schedule (explicit scaled ticks, no overlapping offsetText)
    from matplotlib.ticker import FuncFormatter

    ax_lr = axes[1]
    peak_lr = float(np.max(lrs)) if len(lrs) else 0.0
    if peak_lr > 0:
        exp = int(np.floor(np.log10(peak_lr)))
        scale = 10.0 ** (-exp)
        lr_ylabel = f"LR (×1e{exp})"
        lr_fmt = FuncFormatter(lambda y, _, s=scale: f"{y * s:.1f}")
    else:
        lr_ylabel = "LR"
        lr_fmt = FuncFormatter(lambda y, _: f"{y:.1f}")

    style_panel_axis(
        ax_lr,
        code="02 / SCHEDULE",
        label="Expert Learning Rate",
        right_note=f"CURRENT {lrs[-1]:.2e}  |  PEAK {peak_lr:.2e}",
        theme=theme,
        tab_right=True,
    )
    ax_lr.fill_between(steps, 0.0, lrs, color=t["fill_soft"], alpha=0.85)
    ax_lr.plot(steps, lrs, color=t["ink"], linewidth=1.9, label="Expert LR")
    ax_lr.yaxis.set_major_formatter(lr_fmt)
    ax_lr.set_ylabel(lr_ylabel, fontsize=8.0, fontweight="bold")
    ax_lr.legend(loc="upper right", frameon=True)

    # Optional Panel 3: Closed-Loop ID / OOD Evaluation
    if has_eval:
        ax_ev = axes[2]
        ev_note = f"ID {len(id_pts)} RUNS  |  OOD {len(ood_pts)} RUNS"
        style_panel_axis(
            ax_ev,
            code="03 / EVAL",
            label="Closed-Loop Success Rate (ID vs OOD)",
            right_note=ev_note,
            theme=theme,
        )
        if id_pts:
            ax_ev.plot(
                [p[0] for p in id_pts],
                [p[1] for p in id_pts],
                color=t["ink2"],
                linestyle="--",
                linewidth=1.7,
                marker="D",
                markersize=5.0,
                markerfacecolor=t["panel"],
                markeredgecolor=t["ink2"],
                markeredgewidth=1.2,
                label="ID Eval (%)",
                zorder=5,
            )
        if ood_pts:
            ox = [p[0] for p in ood_pts]
            oy = [p[1] for p in ood_pts]
            ax_ev.plot(
                ox,
                oy,
                color=t["trace"],
                linestyle="-",
                linewidth=2.2,
                marker="s",
                markersize=5.8,
                markerfacecolor=t["panel"],
                markeredgecolor=t["ink"],
                markeredgewidth=1.3,
                label="OOD Eval (%)",
                zorder=6,
            )
            # Highlight every positive OOD hit in acid yellow square fill
            hits = [(x, y) for x, y in ood_pts if y > 0]
            if hits:
                ax_ev.scatter(
                    [h[0] for h in hits],
                    [h[1] for h in hits],
                    marker="s",
                    s=54,
                    facecolor=t["signal"],
                    edgecolor=t["ink"],
                    linewidth=1.3,
                    zorder=9,
                    label="Positive Hit",
                )
                peak_x, peak_y = max(hits, key=lambda p: (p[1], p[0]))
                rel_p = float(peak_x - steps[0]) / max(1.0, float(steps[-1] - steps[0]))
                draw_signal_callout(
                    ax_ev,
                    float(peak_x),
                    float(peak_y),
                    f"OOD {peak_y:.1f}% @ {peak_x:,}",
                    theme=theme,
                    xytext=(-105 if rel_p > 0.65 else 10, 14),
                )
        max_sr = max([p[1] for p in id_pts + ood_pts] + [10.0])
        y_top = 105.0 if max_sr > 40.0 else max(25.0, min(105.0, max_sr * 2.2))
        ax_ev.set_ylim(-max(2.0, y_top * 0.06), y_top)
        ax_ev.set_ylabel("SUCCESS (%)", fontsize=8.0, fontweight="bold")
        ax_ev.legend(loc="upper left", frameon=True)

    _fmt_step_axis(axes[-1])
    axes[-1].set_xlabel("OPTIMIZER STEP", fontsize=8.2, fontweight="bold", labelpad=6)
    fig.savefig(output_png, dpi=160, facecolor=t["paper"])
    plt.close(fig)
    return output_png


def render_rl_curve(
    history: Sequence[Dict[str, Any]],
    output_png: Path,
    title: str = "Residual RL Training (SmolVLA)",
    eval_history: Optional[Sequence[Dict[str, Any]]] = None,
    theme: str = "light",
) -> Path:
    """Render Endfield-styled Residual RL curves: reward, grasp/success, |Δa|, and optional eval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("Cannot render RL curve from empty history.")

    t = apply_matplotlib_style(theme)

    env_steps = np.array([int(r["env_steps"]) for r in history], dtype=np.int64)
    rewards = np.array([float(r.get("mean_ep_reward", 0.0)) for r in history], dtype=np.float64)
    grasp_sr = np.array([float(r.get("grasp_rate", 0.0)) * 100.0 for r in history], dtype=np.float64)
    succ_sr = np.array([float(r.get("success_rate", 0.0)) * 100.0 for r in history], dtype=np.float64)
    delta_norm = np.array([float(r.get("mean_delta_abs", 0.0)) for r in history], dtype=np.float64)

    has_eval = bool(eval_history)
    n_rows = 4 if has_eval else 3
    fig = plt.figure(figsize=(10.5, 2.75 * n_rows + 1.1), facecolor=t["paper"])
    gs = fig.add_gridspec(
        n_rows,
        1,
        left=0.085,
        right=0.955,
        top=0.865 if n_rows == 4 else 0.84,
        bottom=0.06,
        hspace=0.38,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(n_rows)]
    for i in range(n_rows - 1):
        axes[i].sharex(axes[-1])
        plt.setp(axes[i].get_xticklabels(), visible=False)

    draw_figure_chrome(
        fig,
        eyebrow="RESIDUAL PPO TELEMETRY",
        title=title,
        meta_right=f"ENV STEPS {int(env_steps[-1]):,}  |  PEAK GRASP {float(np.max(grasp_sr)):.1f}%  |  PEAK SUCC {float(np.max(succ_sr)):.1f}%",
        theme=theme,
    )

    # Panel 1: Episode Reward
    style_panel_axis(
        axes[0],
        code="01 / REWARD",
        label="Mean Episode Reward",
        right_note=f"LATEST {rewards[-1]:.2f}  |  MAX {float(np.max(rewards)):.2f}",
        theme=theme,
    )
    axes[0].fill_between(env_steps, float(np.min(rewards)), rewards, color=t["fill_soft"], alpha=0.8)
    axes[0].plot(env_steps, rewards, color=t["trace"], linewidth=2.0, label="Mean Episode Reward")
    axes[0].set_ylabel("REWARD", fontsize=8.0, fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True)

    # Panel 2: Train Grasp & Success Rate
    style_panel_axis(
        axes[1],
        code="02 / ONLINE RATE",
        label="Train Grasp vs Success Rate",
        right_note=f"GRASP {grasp_sr[-1]:.1f}%  |  SUCC {succ_sr[-1]:.1f}%",
        theme=theme,
        tab_right=True,
    )
    axes[1].plot(env_steps, grasp_sr, color=t["ink2"], linestyle="--", linewidth=1.8, label="Train Grasp Rate (%)")
    axes[1].plot(env_steps, succ_sr, color=t["trace"], linestyle="-", linewidth=2.2, label="Train Success Rate (%)")
    if float(np.max(succ_sr)) > 0:
        idx_s = int(np.argmax(succ_sr))
        axes[1].scatter(
            [env_steps[idx_s]],
            [succ_sr[idx_s]],
            marker="s",
            s=48,
            facecolor=t["signal"],
            edgecolor=t["ink"],
            linewidth=1.2,
            zorder=8,
        )
    axes[1].set_ylim(-5, 105)
    axes[1].set_ylabel("RATE (%)", fontsize=8.0, fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True)

    # Panel 3: Residual Action Magnitude |Δa|
    style_panel_axis(
        axes[2],
        code="03 / RESIDUAL",
        label="Mean Residual Action Norm |Δa|",
        right_note=f"LATEST {delta_norm[-1]:.4f}",
        theme=theme,
    )
    axes[2].plot(env_steps, delta_norm, color=t["ink"], linewidth=1.8, label="Mean |Δa|")
    axes[2].set_ylabel("|Δa|", fontsize=8.0, fontweight="bold")
    axes[2].legend(loc="upper left", frameon=True)

    # Panel 4: Periodic Closed-Loop Eval
    if has_eval and eval_history:
        ax_ev = axes[3]
        style_panel_axis(
            ax_ev,
            code="04 / EVAL",
            label="Closed-Loop ID vs OOD Eval",
            theme=theme,
            tab_right=True,
        )
        for etype, color, ls, marker, label in (
            ("id", t["ink2"], "--", "D", "ID Eval (%)"),
            ("ood", t["trace"], "-", "s", "OOD Eval (%)"),
        ):
            pts = sorted(
                (int(e.get("env_steps", e.get("step", 0))), float(e["success_rate"]) * 100.0)
                for e in eval_history
                if str(e.get("eval_type", "ood")).lower() == etype and float(e.get("success_rate", -1)) >= 0
            )
            if pts:
                ax_ev.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=5.4,
                    markerfacecolor=t["panel"],
                    markeredgecolor=t["ink"],
                    linewidth=2.0,
                    label=label,
                )
        ax_ev.set_ylim(-5, 105)
        ax_ev.set_ylabel("EVAL (%)", fontsize=8.0, fontweight="bold")
        ax_ev.legend(loc="upper left", frameon=True)

    _fmt_step_axis(axes[-1])
    axes[-1].set_xlabel("ENVIRONMENT STEPS", fontsize=8.2, fontweight="bold", labelpad=6)
    fig.savefig(output_png, dpi=160, facecolor=t["paper"])
    plt.close(fig)
    return output_png
