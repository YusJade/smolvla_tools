#!/usr/bin/env python3
"""Evaluate SmolVLA on specified ManiSkill seeds and generate dual-camera HUD visualization videos.

Outputs under:
  <output_root>/<YYYYMMDD_HHMMSS>_<task>[_<tag>]/
    ├── config.yaml / config.json
    ├── eval_summary.json
    ├── _result.txt
    ├── videos/
    │   ├── ep_0000_seed_5000_SUCCESS.mp4
    │   ├── ...
    │   └── overview_all_episodes.mp4     (when --make-overview-video is enabled, default on)
    └── trajectories/                     (optional, when --save-hdf5 is passed)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smolvla_tools.common import (
    TOOLS_DIR,
    apply_config_defaults,
    ensure_traj_on_path,
    make_timestamped_dir,
    maybe_allow_any_seed,
    parse_seed_spec,
    save_run_config,
    validate_seeds_for_split,
)
from smolvla_tools.video_utils import (
    compose_dual_cam_frame,
    stitch_overview_video,
    write_mp4_video,
)


def evaluate_smolvla_seeds(
    task: str,
    seeds: Sequence[int],
    checkpoint_dir: Optional[str],
    output_root: Path | str,
    residual_ckpt: Optional[str] = None,
    tag: Optional[str] = None,
    split: str = "eval",
    allow_any_seed: bool = False,
    policy_backend: str = "smolvla",
    scripted_behavior: str = "always_succeed",
    action_horizon_exec: int = 8,
    value_token: float = 1.0,
    use_value_state: bool = True,
    inject_perturbation: bool = False,
    perturbation_mode: str = "open_gripper",
    open_gripper_duration: int = 20,
    open_gripper_start_step: int = 12,
    open_gripper_max_events: int = 1,
    sim_backend: str = "auto",
    control_mode: str = "auto",
    save_video: bool = True,
    make_overview_video: bool = True,
    save_hdf5: bool = False,
    fps: int = 20,
    panel_size: int = 256,
    traj_root: Optional[Path | str] = None,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run closed-loop evaluation on arbitrary seeds and render dual-cam HUD MP4 videos."""
    ensure_traj_on_path(traj_root)
    from traj.core.recorder import TrajectoryRecorder
    from traj.envs.maniskill_env import canonical_task_id, create_env, load_task_config
    from traj.policy.base import create_policy

    task_id = canonical_task_id(task)
    task_cfg = load_task_config(task_id)
    validated_seeds = validate_seeds_for_split(seeds, split=split, allow_any_seed=allow_any_seed)

    if policy_backend == "smolvla" and not checkpoint_dir:
        raise ValueError("--checkpoint-dir is required when --policy-backend smolvla.")

    if policy_backend == "smolvla":
        if residual_ckpt:
            from smolvla_tools.residual_policy import create_residual_smolvla_policy

            policy = create_residual_smolvla_policy(
                base_checkpoint_dir=str(checkpoint_dir),
                residual_ckpt_path=str(residual_ckpt),
                action_horizon_exec=int(action_horizon_exec),
                value_token=float(value_token),
                use_value_state=bool(use_value_state),
                traj_root=traj_root,
            )
        else:
            from traj.policy.smolvla_local import SmolVLALocalPolicy

            policy = SmolVLALocalPolicy(
                checkpoint_dir=str(checkpoint_dir),
                action_horizon_exec=int(action_horizon_exec),
                value_token=float(value_token),
                use_value_state=bool(use_value_state),
            )
    else:
        policy = create_policy(
            backend=policy_backend,
            checkpoint_dir=checkpoint_dir,
            action_horizon_exec=int(action_horizon_exec),
            scripted_behavior=scripted_behavior,
            value_token=float(value_token),
        )

    resolved_control_mode = str(control_mode or "auto").strip()
    if resolved_control_mode == "auto":
        inferred_ctrl = getattr(policy, "control_mode", None)
        if not inferred_ctrl and checkpoint_dir:
            stats_path = Path(checkpoint_dir) / "smolvla_norm_stats.json"
            if stats_path.is_file():
                try:
                    st_doc = json.loads(stats_path.read_text(encoding="utf-8"))
                    inferred_ctrl = (st_doc.get("_meta") or {}).get("control_mode")
                    if not inferred_ctrl and len((st_doc.get("action") or {}).get("mean", [])) == 7:
                        inferred_ctrl = "pd_ee_delta_pose"
                except Exception:
                    inferred_ctrl = None
        resolved_control_mode = str(inferred_ctrl or task_cfg.get("robot", {}).get("control_mode", "pd_joint_pos"))
    task_cfg.setdefault("robot", {})["control_mode"] = resolved_control_mode

    out_dir = make_timestamped_dir(output_root, task_id=task_id, tag=tag)
    videos_dir = out_dir / "videos"
    traj_dir = out_dir / "trajectories"
    if save_video:
        videos_dir.mkdir(parents=True, exist_ok=True)
    if save_hdf5:
        traj_dir.mkdir(parents=True, exist_ok=True)

    robot_cfg = task_cfg.get("robot", {})
    grip_open_val = float(robot_cfg.get("gripper_open", 1.0))
    mode_label = f"adversarial_{perturbation_mode}" if inject_perturbation else "nominal"

    save_run_config(
        out_dir,
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "eval_dir": str(out_dir),
            "task_id": task_id,
            "policy_name": policy.name,
            "policy_backend": policy_backend,
            "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
            "residual_ckpt": str(residual_ckpt) if residual_ckpt else None,
            "split": split,
            "seeds": validated_seeds,
            "allow_any_seed": bool(allow_any_seed),
            "mode": mode_label,
            "action_horizon_exec": int(action_horizon_exec),
            "use_value_state": bool(use_value_state),
            "value_token": float(value_token),
            "control_mode": resolved_control_mode,
            "sim_backend": sim_backend,
            "save_video": bool(save_video),
            "make_overview_video": bool(make_overview_video),
            "save_hdf5": bool(save_hdf5),
            "fps": int(fps),
            "extra": extra_config or {},
        },
    )

    episode_results: List[Dict[str, Any]] = []
    overview_items: List[Tuple[str, bool, List[np.ndarray]]] = []
    num_success = 0
    num_adverse_verified = 0
    num_autonomous_recovered = 0

    with maybe_allow_any_seed(allow_any_seed):
        env = create_env(task_id=task_id, split=split, backend=sim_backend, config=task_cfg)
        policy.bind_env(env)
        try:
            for ep_idx, seed in enumerate(validated_seeds):
                obs = env.reset(seed=seed)
                policy.reset()
                policy.set_instruction(env.instruction)

                recorder = (
                    TrajectoryRecorder(
                        task_id=task_id,
                        split=split,
                        seed=seed,
                        instruction=env.instruction,
                        source=f"eval_{mode_label}",
                        save_video=False,
                        video_fps=fps,
                    )
                    if save_hdf5
                    else None
                )

                frames: List[np.ndarray] = []
                events_fired = 0
                remaining_forced_open = 0
                eval_phase = "NOMINAL"
                adverse_verified = False
                error_onset_frame = -1
                recovery_phase_frame = -1
                succ = False

                while env.step_count < env.max_steps:
                    chunk = policy.infer_action_chunk(obs)
                    exec_actions = np.asarray(chunk, dtype=np.float32)[: policy.action_horizon_exec]

                    for raw_act in exec_actions:
                        if env.step_count >= env.max_steps:
                            break
                        act = raw_act.copy()

                        if inject_perturbation:
                            st = env.get_privileged_state()
                            if (
                                remaining_forced_open == 0
                                and events_fired < open_gripper_max_events
                                and env.step_count >= open_gripper_start_step
                                and (st["is_grasping_target"] or float(act[-1]) <= 0.0)
                            ):
                                remaining_forced_open = max(1, int(open_gripper_duration))
                                events_fired += 1
                                eval_phase = "ERROR"
                                if error_onset_frame < 0:
                                    error_onset_frame = env.step_count

                            if remaining_forced_open > 0:
                                if perturbation_mode == "position_jolt":
                                    act[0] += 0.035
                                    act[1] -= 0.035
                                act[-1] = grip_open_val
                                remaining_forced_open -= 1
                                if remaining_forced_open == 0:
                                    st_post = env.get_privileged_state()
                                    adverse_verified = not st_post["is_grasping_target"]
                                    eval_phase = "RECOVERY"
                                    recovery_phase_frame = env.step_count + 1

                        obs_before = env.get_obs()
                        if recorder is not None:
                            rec_phase = (
                                "error_attempt"
                                if eval_phase == "ERROR"
                                else ("recovery_autonomous" if eval_phase == "RECOVERY" else "normal")
                            )
                            recorder.record_step(obs_before, act, phase=rec_phase)

                        if save_video:
                            frames.append(
                                compose_dual_cam_frame(
                                    exterior_rgb=obs_before["exterior_rgb"],
                                    wrist_rgb=obs_before["wrist_rgb"],
                                    task_id=task_id,
                                    seed=seed,
                                    step=env.step_count,
                                    max_steps=env.max_steps,
                                    phase=eval_phase,
                                    status_text="ERROR" if eval_phase == "ERROR" else "RUNNING",
                                    panel_hw=(panel_size, panel_size),
                                )
                            )

                        obs, _, terminated, truncated, _ = env.step(act)
                        if env.is_success():
                            succ = True
                            break
                        if terminated or truncated:
                            break

                    if succ:
                        break

                # Append a brief hold of the final frame showing SUCCESS / FAIL badge
                if save_video:
                    final_obs = env.get_obs()
                    final_frame = compose_dual_cam_frame(
                        exterior_rgb=final_obs["exterior_rgb"],
                        wrist_rgb=final_obs["wrist_rgb"],
                        task_id=task_id,
                        seed=seed,
                        step=env.step_count,
                        max_steps=env.max_steps,
                        phase=eval_phase,
                        status_text="SUCCESS" if succ else "FAIL",
                        panel_hw=(panel_size, panel_size),
                    )
                    frames.extend([final_frame] * min(10, max(3, int(fps // 2))))

                if succ:
                    num_success += 1
                if adverse_verified:
                    num_adverse_verified += 1
                    if succ:
                        num_autonomous_recovered += 1

                video_path_str: Optional[str] = None
                if save_video and frames:
                    status_tag = "SUCCESS" if succ else "FAIL"
                    vid_path = videos_dir / f"ep_{ep_idx:04d}_seed_{seed}_{status_tag}.mp4"
                    write_mp4_video(frames, vid_path, fps=fps)
                    video_path_str = str(vid_path)
                    if make_overview_video:
                        overview_items.append((f"Episode {ep_idx} | {task_id} | seed={seed}", succ, frames))

                hdf5_path_str: Optional[str] = None
                if recorder is not None and recorder.num_frames > 0:
                    outcome = recorder.finalize(
                        output_dir=traj_dir,
                        episode_id=ep_idx,
                        category="rollout_success" if succ else "rollout_fail",
                        success=succ,
                        contains_perturbation=bool(events_fired > 0),
                        perturbation_type=perturbation_mode if events_fired > 0 else "",
                        contains_recovery=bool(adverse_verified and succ),
                        recovery_success=bool(adverse_verified and succ),
                        error_onset_frame=error_onset_frame,
                        error_detected_frame=recovery_phase_frame if adverse_verified else -1,
                        recovery_start_frame=recovery_phase_frame if adverse_verified else -1,
                        recovery_end_frame=recorder.num_frames if (adverse_verified and succ) else -1,
                    )
                    hdf5_path_str = outcome.hdf5_path

                print(
                    f"[eval] ep={ep_idx + 1}/{len(validated_seeds)} seed={seed} "
                    f"success={succ} steps={env.step_count} video={video_path_str or 'none'}",
                    flush=True,
                )
                episode_results.append(
                    {
                        "episode_id": ep_idx,
                        "seed": seed,
                        "success": succ,
                        "steps": env.step_count,
                        "events_fired": events_fired,
                        "adverse_state_verified": adverse_verified,
                        "video_path": video_path_str,
                        "hdf5_path": hdf5_path_str,
                    }
                )
        finally:
            env.close()

    overview_path_str: Optional[str] = None
    if save_video and make_overview_video and overview_items:
        ov_path = stitch_overview_video(
            overview_items,
            output_path=videos_dir / "overview_all_episodes.mp4",
            fps=fps,
        )
        if ov_path is not None:
            overview_path_str = str(ov_path)

    total = len(episode_results)
    success_rate = (num_success / total) if total > 0 else 0.0
    cond_recovery_rate = (num_autonomous_recovered / num_adverse_verified) if num_adverse_verified > 0 else 0.0

    summary = {
        "task_id": task_id,
        "policy_name": policy.name,
        "control_mode": resolved_control_mode,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
        "residual_ckpt": str(residual_ckpt) if residual_ckpt else None,
        "split": split,
        "mode": mode_label,
        "seeds": validated_seeds,
        "total_episodes": total,
        "num_success": num_success,
        "success_rate": success_rate,
        "num_adverse_verified": num_adverse_verified,
        "num_autonomous_recovered": num_autonomous_recovered,
        "conditional_recovery_rate": cond_recovery_rate,
        "overview_video": overview_path_str,
        "episodes": episode_results,
    }

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    result_lines = [
        f"Task: {task_id}",
        f"Policy: {policy.name}",
        f"Checkpoint: {checkpoint_dir}",
        f"Mode: {mode_label}",
        f"Seeds: {validated_seeds}",
        f"Success Rate: {num_success}/{total} ({success_rate * 100:.1f}%)",
    ]
    if inject_perturbation:
        result_lines.append(
            f"Verified Adverse Recovery Rate: {num_autonomous_recovered}/{num_adverse_verified} "
            f"({cond_recovery_rate * 100:.1f}%)"
        )
    if overview_path_str:
        result_lines.append(f"Overview Video: {overview_path_str}")
    (out_dir / "_result.txt").write_text("\n".join(result_lines) + "\n", encoding="utf-8")

    return {"output_dir": str(out_dir), "summary": summary}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate SmolVLA on specified ManiSkill seeds and render dual-camera HUD videos."
    )
    p.add_argument("--config", default=None, help="Optional YAML config file (CLI flags override YAML)")
    p.add_argument("--traj-root", default=None, help="Path to TRAJ repository root")
    p.add_argument("--task", default="StackCube-v1", help="ManiSkill task: StackCube-v1 or PlugCharger-v1")
    p.add_argument("--checkpoint-dir", default=None, help="Path to SmolVLA checkpoint directory")
    p.add_argument("--residual-ckpt", default=None, help="Optional trained Residual RL checkpoint (.pt) to apply on top of SmolVLA")
    p.add_argument("--policy-backend", default="smolvla", choices=["smolvla", "scripted", "local", "websocket"])
    p.add_argument("--scripted-behavior", default="always_succeed", choices=["always_succeed", "mixed", "stall", "unrecoverable_fail"])
    p.add_argument("--seeds", default=None, help="Discrete seeds, e.g. '5000,5003,5010' or '5000-5005'")
    p.add_argument("--seed-range", default=None, help="Inclusive seed range 'start:end' or 'start:end:step'")
    p.add_argument("--split", default="eval", choices=["eval", "train"])
    p.add_argument("--allow-any-seed", action="store_true", help="Bypass TRAJ split seed bounds")
    p.add_argument("--action-horizon-exec", type=int, default=8)
    p.add_argument("--value-token", type=float, default=1.0)
    p.add_argument("--no-value-state", action="store_true", help="Use 8D state instead of 9D value-conditioned state")
    p.add_argument("--inject-perturbation", action="store_true", help="Enable online adversarial perturbation eval")
    p.add_argument("--perturbation-mode", default="open_gripper", choices=["open_gripper", "position_jolt"])
    p.add_argument("--open-gripper-duration", type=int, default=20)
    p.add_argument("--open-gripper-start-step", type=int, default=12)
    p.add_argument("--open-gripper-max-events", type=int, default=1)
    p.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p.add_argument(
        "--control-mode",
        default="auto",
        choices=["auto", "pd_joint_pos", "pd_ee_delta_pose"],
        help="ManiSkill robot controller mode (auto infers from checkpoint smolvla_norm_stats.json)",
    )
    p.add_argument("--output-root", default=str(TOOLS_DIR / "evals"), help="Parent directory for timestamped eval runs")
    p.add_argument("--tag", default=None, help="Optional suffix tag for eval output directory")
    p.add_argument("--no-video", action="store_true", help="Disable MP4 video generation")
    p.add_argument("--no-overview-video", action="store_true", help="Disable concatenated overview MP4")
    p.add_argument("--save-hdf5", action="store_true", help="Also save per-episode HDF5 trajectories")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--panel-size", type=int, default=256, help="Height/width of each camera panel in HUD video")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = apply_config_defaults(parser, argv, section="eval")
    seeds = parse_seed_spec(seeds=args.seeds, seed_range=args.seed_range, default_seeds=list(range(5000, 5005)))
    res = evaluate_smolvla_seeds(
        task=args.task,
        seeds=seeds,
        checkpoint_dir=args.checkpoint_dir,
        output_root=args.output_root,
        residual_ckpt=args.residual_ckpt,
        tag=args.tag,
        split=args.split,
        allow_any_seed=args.allow_any_seed,
        policy_backend=args.policy_backend,
        scripted_behavior=args.scripted_behavior,
        action_horizon_exec=args.action_horizon_exec,
        value_token=args.value_token,
        use_value_state=not args.no_value_state,
        inject_perturbation=args.inject_perturbation,
        perturbation_mode=args.perturbation_mode,
        open_gripper_duration=args.open_gripper_duration,
        open_gripper_start_step=args.open_gripper_start_step,
        open_gripper_max_events=args.open_gripper_max_events,
        sim_backend=args.sim_backend,
        control_mode=args.control_mode,
        save_video=not args.no_video,
        make_overview_video=not args.no_overview_video,
        save_hdf5=args.save_hdf5,
        fps=args.fps,
        panel_size=args.panel_size,
        traj_root=args.traj_root,
    )
    print(f"[eval_smolvla] Summary saved under: {res['output_dir']}")
    print(json.dumps({k: v for k, v in res["summary"].items() if k != "episodes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
