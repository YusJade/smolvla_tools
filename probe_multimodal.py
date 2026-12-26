#!/usr/bin/env python3
"""Flow-Matching Mode-Averaging vs Mode-Splitting Diagnostic Probe for `pd_ee_delta_pose` SmolVLA.

Runs two complementary quantitative diagnostics on unseen OOD seeds:
  1) Open-Loop Same-Frame Multi-Sample Probe (`N` independent Flow-Matching noise draws on the
     exact same observation at the `t=4` bifurcation frame):
       - Integrates each predicted 16-step `pd_ee_delta_pose` chunk in XY and yaw.
       - Overlays ground-truth Mode L (+arc, yaw_0) & Mode R (-arc, yaw_0 +/- 90 deg) expert paths.
       - Quantifies Mode L / Dead-Zone (mode-averaged) / Mode R fractions & bimodal separation.
  2) Closed-Loop Horizon Sweep (`--horizons 4,8,12`):
       - Evaluates closed-loop rollouts across action execution horizons to separate true
         mode averaging from chunk-boundary mode switching (zig-zagging at small H).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smolvla_tools.collect_dataset import BimodalArcYawInterceptor
from smolvla_tools.common import ensure_traj_on_path, maybe_allow_any_seed, parse_seed_spec


def _perp_unit_xy(start_xy: np.ndarray, end_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(end_xy, dtype=np.float64) - np.asarray(start_xy, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm > 1e-3:
        u_fwd = v / norm
        u_perp = np.array([-v[1], v[0]], dtype=np.float64) / norm
    else:
        u_fwd = np.array([1.0, 0.0], dtype=np.float64)
        u_perp = np.array([0.0, 1.0], dtype=np.float64)
    return u_fwd, u_perp


def _collect_expert_branch_xy(
    env: Any,
    planner: Any,
    seed: int,
    branch: int,
    bimodal_mode: str,
    arc_offset_m: float,
) -> Dict[str, Any]:
    env.reset(seed=seed)
    interceptor = BimodalArcYawInterceptor(branch=branch, mode=bimodal_mode, arc_offset_m=arc_offset_m)
    from traj.core.recorder import TrajectoryRecorder

    rec = TrajectoryRecorder(
        task_id=env.task_id,
        split=env.split,
        seed=seed,
        instruction=env.instruction,
        source="probe_expert",
        save_video=False,
    )
    succ, _ = planner.run_expert_episode(recorder=rec, interceptor=interceptor)
    ee_poses = np.asarray([f.ee_pose for f in rec.frames], dtype=np.float64) if rec.frames else np.zeros((0, 7))
    actions = np.asarray([f.action for f in rec.frames], dtype=np.float64) if rec.frames else np.zeros((0, 7))
    return {
        "success": bool(succ),
        "ee_xy": ee_poses[:, :2].tolist() if len(ee_poses) else [],
        "actions_chunk_from_4": actions[4:20].tolist() if len(actions) > 4 else [],
        "yaw_delta_deg": float(interceptor.sampled_params.get("yaw_delta_deg", 0.0)),
    }


def _render_probe_figure(
    probe_results: List[Dict[str, Any]],
    horizon_summary: Dict[str, Any],
    out_png: Path,
    deadzone_cm: float = 1.5,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "#F4F4F2",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D2D2CE",
            "axes.linewidth": 0.9,
            "grid.color": "#E6E6E2",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "text.color": "#161616",
            "axes.labelcolor": "#161616",
            "xtick.color": "#4A4A46",
            "ytick.color": "#4A4A46",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.26)

    # Panel 1: First seed 64-sample predicted XY trajectories vs Expert Mode L / Mode R
    ax0 = axes[0]
    first = probe_results[0]
    tcp0 = np.asarray(first["tcp_xy_t4"], dtype=np.float64)
    cube_a = np.asarray(first["cubeA_xy"], dtype=np.float64)
    for traj_xy, lat_cm in zip(first["sample_trajs_xy"], first["sample_peak_lat_cm"]):
        pts = np.asarray(traj_xy, dtype=np.float64) * 100.0
        if lat_cm > deadzone_cm:
            col = "#1D4ED8"
        elif lat_cm < -deadzone_cm:
            col = "#B91C1C"
        else:
            col = "#A16207"
        ax0.plot(pts[:, 0], pts[:, 1], color=col, alpha=0.28, linewidth=1.1)

    if first.get("expert_left_xy"):
        el = np.asarray(first["expert_left_xy"], dtype=np.float64)[:24] * 100.0
        ax0.plot(el[:, 0], el[:, 1], color="#1D4ED8", linestyle="--", linewidth=2.0, label="Expert Mode L (+6cm)")
    if first.get("expert_right_xy"):
        er = np.asarray(first["expert_right_xy"], dtype=np.float64)[:24] * 100.0
        ax0.plot(er[:, 0], er[:, 1], color="#B91C1C", linestyle="--", linewidth=2.0, label="Expert Mode R (-6cm)")

    ax0.scatter([tcp0[0] * 100.0], [tcp0[1] * 100.0], color="#161616", s=55, zorder=6, label="TCP @ t=4")
    ax0.scatter([cube_a[0] * 100.0], [cube_a[1] * 100.0], color="#DC2626", marker="s", s=65, zorder=6, label="cubeA")
    ax0.set_title(f"OPEN-LOOP 64-SAMPLE XY FAN (SEED {first['seed']})", fontsize=10, fontweight="bold", loc="left")
    ax0.set_xlabel("World X (cm)")
    ax0.set_ylabel("World Y (cm)")
    ax0.grid(True)
    ax0.axis("equal")
    ax0.legend(fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D2CE")

    # Panel 2: Pooled signed lateral offset histogram across all probed seeds
    ax1 = axes[1]
    all_lat = np.concatenate([np.asarray(r["sample_peak_lat_cm"], dtype=np.float64) for r in probe_results])
    all_yaw = np.concatenate([np.asarray(r["sample_cum_yaw_deg"], dtype=np.float64) for r in probe_results])
    ax1.axvspan(-deadzone_cm, deadzone_cm, color="#FEF3C7", alpha=0.75, label=f"Dead-Zone (±{deadzone_cm:.1f} cm)")
    ax1.hist(all_lat, bins=32, color="#161616", alpha=0.82, edgecolor="#FFFFFF", linewidth=0.5)
    ax1.axvline(0.0, color="#DC2626", linestyle=":", linewidth=1.3)
    pct_l = float(np.mean(all_lat > deadzone_cm) * 100.0)
    pct_m = float(np.mean(np.abs(all_lat) <= deadzone_cm) * 100.0)
    pct_r = float(np.mean(all_lat < -deadzone_cm) * 100.0)
    ax1.set_title("SIGNED LATERAL OFFSET DISTRIBUTION (ALL SEEDS)", fontsize=10, fontweight="bold", loc="left")
    ax1.set_xlabel("Peak Perpendicular Offset d_perp (cm)  [Right < 0 < Left]")
    ax1.set_ylabel("Flow-Matching Samples")
    ax1.grid(True, axis="y")
    ax1.text(
        0.03,
        0.95,
        f"Mode L (>+{deadzone_cm:.1f}cm): {pct_l:5.1f}%\nDead-Zone (avg): {pct_m:5.1f}%\nMode R (<-{deadzone_cm:.1f}cm): {pct_r:5.1f}%",
        transform=ax1.transAxes,
        va="top",
        fontsize=8.5,
        family="monospace",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "#D2D2CE", "pad": 5},
    )

    # Panel 3: Joint (d_perp, cum_yaw) scatter showing position-yaw coupling
    ax2 = axes[2]
    colors = ["#1D4ED8" if v > deadzone_cm else ("#B91C1C" if v < -deadzone_cm else "#A16207") for v in all_lat]
    ax2.scatter(all_lat, all_yaw, c=colors, alpha=0.45, s=20, edgecolors="none")
    ax2.axvline(0.0, color="#73736E", linestyle=":", linewidth=1.0)
    ax2.axhline(0.0, color="#73736E", linestyle=":", linewidth=1.0)
    ax2.set_title("POSITION vs YAW COUPLING (MODE CORRELATION)", fontsize=10, fontweight="bold", loc="left")
    ax2.set_xlabel("Peak Lateral Offset d_perp (cm)")
    ax2.set_ylabel("16-Step Cumulative ΔYaw (deg)")
    ax2.grid(True)

    # Subtitle strip with closed-loop horizon summary if present
    h_parts = []
    for hk, hv in sorted(horizon_summary.items(), key=lambda kv: int(kv[0])):
        h_parts.append(f"H={hk}: succ={hv['success_rate']*100:.1f}% ({hv['num_success']}/{hv['num_episodes']}), flips={hv['mean_sign_flips']:.2f}")
    sub = " | ".join(h_parts) if h_parts else "Open-loop same-frame Flow-Matching distribution probe"
    fig.suptitle(
        f"SMOLVLA FLOW-MATCHING MULTIMODAL PROBE  //  {sub}",
        x=0.055,
        y=0.955,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        color="#161616",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Probe Flow-Matching mode averaging vs mode splitting on pd_ee_delta_pose.")
    p.add_argument("--checkpoint-dir", required=True, help="SmolVLA checkpoint directory")
    p.add_argument("--output-dir", required=True, help="Output directory for probe_summary.json & plots")
    p.add_argument("--task", default="StackCube-v1")
    p.add_argument("--split", default="eval", choices=["train", "eval"])
    p.add_argument("--seeds", default=None)
    p.add_argument("--seed-range", default="2001:2006", help="Seeds for open-loop multi-sample probe")
    p.add_argument("--num-samples", type=int, default=64, help="Independent Flow-Matching draws per seed")
    p.add_argument("--bimodal-mode", default="arc_yaw", choices=["arc_yaw", "arc_only", "yaw_only"])
    p.add_argument("--bimodal-arc-offset", type=float, default=0.06)
    p.add_argument("--deadzone-cm", type=float, default=1.5, help="Half-width of mode-averaging dead-zone in cm")
    p.add_argument("--horizons", default="4,8,12", help="Comma-separated closed-loop H values to sweep (empty skips)")
    p.add_argument("--horizon-seed-range", default="2001:2010", help="Seeds for closed-loop horizon sweep")
    p.add_argument("--traj-root", default=None)
    p.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p.add_argument("--allow-any-seed", action="store_true")
    args = p.parse_args(argv)

    ensure_traj_on_path(args.traj_root)
    import torch
    from traj.envs.maniskill_env import canonical_task_id, create_env, load_task_config
    from traj.planners import create_planner
    from traj.policy.smolvla_local import SmolVLALocalPolicy

    task_id = canonical_task_id(args.task)
    probe_seeds = parse_seed_spec(seeds=args.seeds, seed_range=args.seed_range)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    task_cfg = load_task_config(task_id)
    task_cfg.setdefault("robot", {})["control_mode"] = "pd_ee_delta_pose"
    gripper_open = float(task_cfg.get("robot", {}).get("gripper_open", 1.0))

    policy = SmolVLALocalPolicy(
        checkpoint_dir=str(Path(args.checkpoint_dir).resolve()),
        action_horizon_exec=4,
        value_token=1.0,
    )

    probe_results: List[Dict[str, Any]] = []
    horizon_summary: Dict[str, Any] = {}

    with maybe_allow_any_seed(args.allow_any_seed):
        env = create_env(task_id=task_id, split=args.split, backend=args.sim_backend, config=task_cfg)
        planner = create_planner(env)
        try:
            policy.set_instruction(env.instruction)
            for seed in probe_seeds:
                # Expert reference trajectories for Mode L & Mode R
                exp_l = _collect_expert_branch_xy(env, planner, seed, +1, args.bimodal_mode, args.bimodal_arc_offset)
                exp_r = _collect_expert_branch_xy(env, planner, seed, -1, args.bimodal_mode, args.bimodal_arc_offset)

                # Reset to exact t=4 bifurcation observation (after 4 open-gripper frames)
                env.reset(seed=seed)
                open_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gripper_open], dtype=np.float32)
                for _ in range(4):
                    env.step(open_act)
                obs = env.get_obs()
                st = env.get_privileged_state()
                tcp_xy = np.asarray(st["tcp_pose"][:2], dtype=np.float64)
                cube_a_xy = np.asarray(st["cubeA_pose"][:2], dtype=np.float64)
                _, u_perp = _perp_unit_xy(tcp_xy, cube_a_xy)

                pos_lim, rot_lim = env.get_ee_delta_limits()
                sample_trajs_xy: List[List[List[float]]] = []
                sample_peak_lat_cm: List[float] = []
                sample_cum_yaw_deg: List[float] = []

                for s_i in range(int(args.num_samples)):
                    torch.manual_seed(10000 + seed * 100 + s_i)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(10000 + seed * 100 + s_i)
                    chunk = policy.infer_action_chunk(obs)  # [chunk_size, 7], normalized [-1, 1]
                    dxy = np.cumsum(chunk[:, :2].astype(np.float64) * pos_lim, axis=0)
                    pts_xy = np.vstack([tcp_xy[None, :], tcp_xy[None, :] + dxy])
                    lat_m = (pts_xy - tcp_xy[None, :]) @ u_perp
                    peak_idx = int(np.argmax(np.abs(lat_m)))
                    peak_lat_cm = float(lat_m[peak_idx] * 100.0)
                    # Note: ManiSkill3 PDEEPoseController uses R_step.T so raw action[5] * rot_lim is negated world yaw delta
                    cum_yaw_deg = float(np.rad2deg(-np.sum(chunk[:, 5].astype(np.float64) * rot_lim)))
                    sample_trajs_xy.append(pts_xy.tolist())
                    sample_peak_lat_cm.append(peak_lat_cm)
                    sample_cum_yaw_deg.append(cum_yaw_deg)

                arr_lat = np.asarray(sample_peak_lat_cm, dtype=np.float64)
                res = {
                    "seed": int(seed),
                    "tcp_xy_t4": tcp_xy.tolist(),
                    "cubeA_xy": cube_a_xy.tolist(),
                    "expert_left_xy": exp_l["ee_xy"],
                    "expert_right_xy": exp_r["ee_xy"],
                    "expert_right_yaw_delta_deg": exp_r["yaw_delta_deg"],
                    "sample_trajs_xy": sample_trajs_xy,
                    "sample_peak_lat_cm": sample_peak_lat_cm,
                    "sample_cum_yaw_deg": sample_cum_yaw_deg,
                    "frac_left": float(np.mean(arr_lat > args.deadzone_cm)),
                    "frac_deadzone": float(np.mean(np.abs(arr_lat) <= args.deadzone_cm)),
                    "frac_right": float(np.mean(arr_lat < -args.deadzone_cm)),
                    "std_lat_cm": float(np.std(arr_lat)),
                    "std_yaw_deg": float(np.std(sample_cum_yaw_deg)),
                }
                probe_results.append(res)
                print(
                    f"[probe][open-loop] seed={seed} N={args.num_samples} "
                    f"L={res['frac_left']*100:5.1f}% MID={res['frac_deadzone']*100:5.1f}% R={res['frac_right']*100:5.1f}% "
                    f"std_lat={res['std_lat_cm']:.2f}cm std_yaw={res['std_yaw_deg']:.1f}deg",
                    flush=True,
                )

            # Optional closed-loop horizon sweep
            horizons = [int(x.strip()) for x in str(args.horizons or "").split(",") if x.strip()]
            if horizons:
                h_seeds = parse_seed_spec(seed_range=args.horizon_seed_range)
                for h_val in horizons:
                    policy.action_horizon_exec = h_val
                    ep_rows: List[Dict[str, Any]] = []
                    for seed in h_seeds:
                        obs = env.reset(seed=seed)
                        policy.reset()
                        policy.set_instruction(env.instruction)
                        st0 = env.get_privileged_state()
                        tcp0 = np.asarray(st0["tcp_pose"][:2], dtype=np.float64)
                        cube_a = np.asarray(st0["cubeA_pose"][:2], dtype=np.float64)
                        _, u_perp = _perp_unit_xy(tcp0, cube_a)

                        lat_series: List[float] = []
                        chunk_buf: Optional[np.ndarray] = None
                        chunk_ptr = 0
                        for step_i in range(env.max_steps):
                            if chunk_buf is None or chunk_ptr >= min(h_val, len(chunk_buf)):
                                chunk_buf = policy.infer_action_chunk(obs)
                                chunk_ptr = 0
                            act = chunk_buf[chunk_ptr]
                            chunk_ptr += 1
                            step_out = env.step(act)
                            if len(step_out) == 5:
                                obs, _, terminated, truncated, _ = step_out
                                done = bool(terminated or truncated)
                            else:
                                obs, _, done, _ = step_out
                            st_cur = env.get_privileged_state()
                            if step_i < 45:
                                lat_cm = float((np.asarray(st_cur["tcp_pose"][:2]) - tcp0) @ u_perp * 100.0)
                                lat_series.append(lat_cm)
                            if done or env.is_success():
                                break

                        arr = np.asarray(lat_series, dtype=np.float64)
                        peak_lat = float(arr[np.argmax(np.abs(arr))]) if len(arr) else 0.0
                        # Count lateral velocity sign flips (>0.15 cm/step) during first 45 steps
                        diffs = np.diff(arr) if len(arr) > 1 else np.zeros(0)
                        sig_signs = np.sign(diffs[np.abs(diffs) > 0.15])
                        flips = int(np.sum(sig_signs[1:] * sig_signs[:-1] < 0)) if len(sig_signs) > 1 else 0
                        ep_rows.append(
                            {
                                "seed": int(seed),
                                "success": bool(env.is_success()),
                                "steps": int(env.step_count),
                                "peak_lat_cm": round(peak_lat, 3),
                                "sign_flips": flips,
                            }
                        )
                    n_succ = sum(1 for r in ep_rows if r["success"])
                    horizon_summary[str(h_val)] = {
                        "horizon": h_val,
                        "num_episodes": len(ep_rows),
                        "num_success": n_succ,
                        "success_rate": float(n_succ / max(1, len(ep_rows))),
                        "mean_abs_peak_lat_cm": float(np.mean([abs(r["peak_lat_cm"]) for r in ep_rows])),
                        "mean_sign_flips": float(np.mean([r["sign_flips"] for r in ep_rows])),
                        "episodes": ep_rows,
                    }
                    print(
                        f"[probe][closed-loop] H={h_val:2d} succ={n_succ}/{len(ep_rows)} "
                        f"({horizon_summary[str(h_val)]['success_rate']*100:.1f}%) "
                        f"mean_|lat|={horizon_summary[str(h_val)]['mean_abs_peak_lat_cm']:.2f}cm "
                        f"mean_flips={horizon_summary[str(h_val)]['mean_sign_flips']:.2f}",
                        flush=True,
                    )
        finally:
            env.close()

    all_lat = np.concatenate([np.asarray(r["sample_peak_lat_cm"], dtype=np.float64) for r in probe_results])
    summary = {
        "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()),
        "task_id": task_id,
        "bimodal_mode": args.bimodal_mode,
        "bimodal_arc_offset": float(args.bimodal_arc_offset),
        "deadzone_cm": float(args.deadzone_cm),
        "num_samples_per_seed": int(args.num_samples),
        "open_loop_pooled": {
            "total_samples": int(len(all_lat)),
            "frac_left": float(np.mean(all_lat > args.deadzone_cm)),
            "frac_deadzone": float(np.mean(np.abs(all_lat) <= args.deadzone_cm)),
            "frac_right": float(np.mean(all_lat < -args.deadzone_cm)),
            "std_lat_cm": float(np.std(all_lat)),
        },
        "horizon_sweep": horizon_summary,
        "per_seed": [
            {k: v for k, v in r.items() if k not in ("sample_trajs_xy", "expert_left_xy", "expert_right_xy")}
            for r in probe_results
        ],
    }
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_png = out_dir / "probe_openloop_samples.png"
    _render_probe_figure(probe_results, horizon_summary, out_png, deadzone_cm=args.deadzone_cm)
    print(f"[probe] Saved {out_dir / 'probe_summary.json'} and {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
