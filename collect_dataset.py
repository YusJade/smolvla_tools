#!/usr/bin/env python3
"""Flexible ManiSkill expert dataset collector & SmolVLA LeRobot exporter wrapping TRAJ.

Supports:
  - Arbitrary seed ranges (`--seed-range 3000:3020`) or discrete seeds (`--seeds 3000,3005`)
  - Single-seed multi-trajectory generation in BOTH modes:
      * `clean`: controllable planner-parameter & target-pose micro-jitter (`--trajs-per-seed N`)
      * `perturbed`: E1-E4 failure-injection + verified recovery (`--perturbed-per-seed M`)
      * `both`: clean + perturbed trajectories for the same seed list
  - Multiprocess parallel collection (`--num-workers N`, spawn-safe for CUDA/Vulkan/ManiSkill3)
  - Optional one-step export to LeRobot v2 (`--schema smolvla`) ready for `train_smolvla.py`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import yaml

# Allow running both as `python smolvla_tools/collect_dataset.py` and `python -m smolvla_tools.collect_dataset`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smolvla_tools.common import (
    apply_config_defaults,
    ensure_traj_on_path,
    maybe_allow_any_seed,
    parse_seed_spec,
    resolve_state_representation,
    validate_seeds_for_split,
)


class CleanJitterInterceptor:
    """StageInterceptor that introduces safe, bounded variations into clean expert trajectories.

    Returns `(modified_commands, None)` so the trajectory remains a genuine clean expert demo
    without triggering error-recovery hooks, while producing distinct paths from the same seed.
    """

    def __init__(
        self,
        rng_seed: int,
        xy_jitter_m: float = 0.004,
        z_jitter_m: float = 0.003,
        yaw_jitter_deg: float = 4.0,
        height_jitter_m: float = 0.015,
    ) -> None:
        self.rng = np.random.default_rng(int(rng_seed))
        self.xy_jitter_m = float(xy_jitter_m)
        self.z_jitter_m = float(z_jitter_m)
        self.yaw_jitter_deg = float(yaw_jitter_deg)
        self.height_jitter_m = float(height_jitter_m)
        self.sampled_params: Dict[str, Any] = {
            "rng_seed": int(rng_seed),
            "pre_grasp_dx": float(self.rng.uniform(-self.xy_jitter_m, self.xy_jitter_m)),
            "pre_grasp_dy": float(self.rng.uniform(-self.xy_jitter_m, self.xy_jitter_m)),
            "pre_grasp_dz": float(self.rng.uniform(-self.height_jitter_m, self.height_jitter_m)),
            "grasp_dx": float(self.rng.uniform(-self.xy_jitter_m * 0.5, self.xy_jitter_m * 0.5)),
            "grasp_dy": float(self.rng.uniform(-self.xy_jitter_m * 0.5, self.xy_jitter_m * 0.5)),
            "grasp_yaw_deg": float(self.rng.uniform(-self.yaw_jitter_deg, self.yaw_jitter_deg)),
            "lift_dz": float(self.rng.uniform(-self.height_jitter_m, self.height_jitter_m)),
            "place_align_dz": float(self.rng.uniform(-self.z_jitter_m, self.height_jitter_m)),
            "close_hold_delta": int(self.rng.integers(-1, 3)),
        }

    def __call__(
        self,
        stage_name: str,
        commands: List[Any],
        env: Any,
        recorder: Any,
    ) -> Tuple[List[Any], Optional[Any]]:
        from traj.core.types import euler_to_quat_wxyz, pose7_compose

        modified: List[Any] = []
        p = self.sampled_params
        for cmd in commands:
            c = copy.deepcopy(cmd)
            substage = str(c.metadata.get("substage", "")) if isinstance(c.metadata, dict) else ""

            if c.primitive_type == "move_pose" and c.target_pose is not None:
                pose = np.asarray(c.target_pose, dtype=np.float64).copy()
                if stage_name == "grasp" and substage == "pre_grasp":
                    pose[0] += p["pre_grasp_dx"]
                    pose[1] += p["pre_grasp_dy"]
                    pose[2] += p["pre_grasp_dz"]
                elif stage_name == "grasp" and substage == "approach_grasp":
                    pose[0] += p["grasp_dx"]
                    pose[1] += p["grasp_dy"]
                    yaw_rad = np.deg2rad(p["grasp_yaw_deg"])
                    q_yaw = euler_to_quat_wxyz(0.0, 0.0, float(yaw_rad))
                    rot = np.array([0.0, 0.0, 0.0, *q_yaw], dtype=np.float64)
                    pose = pose7_compose(pose, rot)
                elif stage_name == "lift":
                    pose[2] += p["lift_dz"]
                elif stage_name in ("place", "insert") and substage in ("align", "pre_insert", ""):
                    if c.use_screw is False:
                        pose[2] += p["place_align_dz"]
                c.target_pose = pose
            elif c.primitive_type == "set_gripper" and substage == "close_gripper":
                c.steps = max(3, int(c.steps) + int(p["close_hold_delta"]))

            modified.append(c)
        return modified, None


class BimodalArcYawInterceptor:
    """Deterministic bimodal StageInterceptor for testing Flow-Matching mode averaging vs mode splitting.

    Creates two clean, physically valid, visually indistinguishable modes from the exact same initial frame:
      - `branch = +1` (Mode L): Left perpendicular XY detour (`+arc_offset_m`) + canonical grasp yaw `yaw_0`
      - `branch = -1` (Mode R): Right perpendicular XY detour (`-arc_offset_m`) + orthogonal 90-deg cube face yaw
        (`yaw_0 - 90 deg` if `yaw_0 >= 0` else `yaw_0 + 90 deg`, staying safely within `[-90, +90] deg`).

    Why this is an airtight mode-averaging probe:
      - Average of Mode L and Mode R in XY is `0 cm` (dead-center straight line, far from both ±6 cm arcs).
      - Average of Mode L and Mode R in yaw is `yaw_0 ± 45 deg` (diagonal across cube corners -> grasp failure!).
    """

    def __init__(
        self,
        branch: int,
        mode: str = "arc_yaw",
        arc_offset_m: float = 0.06,
        xy_limit: float = 0.25,
    ) -> None:
        self.branch = 1 if int(branch) >= 0 else -1
        self.mode = str(mode).strip().lower()
        if self.mode not in ("arc_yaw", "arc_only", "yaw_only"):
            raise ValueError(f"Unsupported bimodal mode: {mode}")
        self.use_arc = self.mode in ("arc_yaw", "arc_only")
        self.use_yaw = self.mode in ("arc_yaw", "yaw_only")
        self.arc_offset_m = float(arc_offset_m)
        self.xy_limit = float(xy_limit)
        self.grasp_yaw_delta_rad: float = 0.0
        self.sampled_params: Dict[str, Any] = {
            "mode": self.mode,
            "branch": "left" if self.branch > 0 else "right",
            "branch_sign": self.branch,
            "arc_offset_m": self.arc_offset_m if self.use_arc else 0.0,
            "yaw_delta_deg": 0.0,
        }

    @staticmethod
    def _rotate_pose_world_z(pose7: np.ndarray, delta_yaw: float) -> np.ndarray:
        from traj.core.types import pose7_compose

        if abs(delta_yaw) < 1e-9:
            return np.asarray(pose7, dtype=np.float64).copy()
        p = np.asarray(pose7, dtype=np.float64).copy()
        rot_z = np.array(
            [0.0, 0.0, 0.0, np.cos(0.5 * delta_yaw), 0.0, 0.0, np.sin(0.5 * delta_yaw)],
            dtype=np.float64,
        )
        orig_q = np.array([0.0, 0.0, 0.0, *p[3:7]], dtype=np.float64)
        p[3:7] = pose7_compose(rot_z, orig_q)[3:7]
        return p

    def _compute_detour_xy(self, start_xy: np.ndarray, end_xy: np.ndarray) -> np.ndarray:
        v = np.asarray(end_xy, dtype=np.float64) - np.asarray(start_xy, dtype=np.float64)
        norm = float(np.linalg.norm(v))
        if norm > 1e-3:
            u_perp = np.array([-v[1], v[0]], dtype=np.float64) / norm
        else:
            u_perp = np.array([0.0, 1.0], dtype=np.float64)
        mid = 0.5 * (np.asarray(start_xy, dtype=np.float64) + np.asarray(end_xy, dtype=np.float64))
        detour = mid + float(self.branch) * self.arc_offset_m * u_perp
        return np.clip(detour, -self.xy_limit, self.xy_limit)

    def __call__(
        self,
        stage_name: str,
        commands: List[Any],
        env: Any,
        recorder: Any,
    ) -> Tuple[List[Any], Optional[Any]]:
        from traj.core.types import PrimitiveCommand

        st = env.get_privileged_state()
        tcp_pose = np.asarray(st["tcp_pose"], dtype=np.float64)

        if stage_name == "grasp":
            # Determine orthogonal quarter-turn yaw offset for Mode R (keeps wrist inside [-90, +90] deg)
            if self.use_yaw and self.branch < 0:
                cube_a = np.asarray(st["cubeA_pose"], dtype=np.float64)
                qw, qx, qy, qz = [float(x) for x in cube_a[3:7]]
                raw_yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
                period = 0.5 * np.pi
                yaw_0 = float(((raw_yaw + 0.5 * period) % period) - 0.5 * period)
                self.grasp_yaw_delta_rad = -0.5 * np.pi if yaw_0 >= 0.0 else 0.5 * np.pi
            else:
                self.grasp_yaw_delta_rad = 0.0
            self.sampled_params["yaw_delta_deg"] = round(float(np.rad2deg(self.grasp_yaw_delta_rad)), 2)

            modified: List[Any] = []
            for cmd in commands:
                c = copy.deepcopy(cmd)
                substage = str(c.metadata.get("substage", "")) if isinstance(c.metadata, dict) else ""
                if c.primitive_type == "move_pose" and c.target_pose is not None:
                    c.target_pose = self._rotate_pose_world_z(c.target_pose, self.grasp_yaw_delta_rad)
                    if self.use_arc and substage == "pre_grasp":
                        detour_pose = c.target_pose.copy()
                        detour_pose[:2] = self._compute_detour_xy(tcp_pose[:2], c.target_pose[:2])
                        detour_pose[2] = max(float(c.target_pose[2]) + 0.03, 0.14)
                        modified.append(
                            PrimitiveCommand(
                                stage_name="grasp",
                                primitive_type="move_pose",
                                target_pose=detour_pose,
                                gripper_state=c.gripper_state,
                                use_screw=False,
                                phase=c.phase,
                                target_object=c.target_object,
                                metadata={
                                    "substage": "bimodal_detour_grasp",
                                    "branch": self.branch,
                                    "arc_offset_m": self.arc_offset_m,
                                },
                            )
                        )
                modified.append(c)
            return modified, None

        if stage_name == "place":
            modified = []
            detour_inserted = False
            for cmd in commands:
                c = copy.deepcopy(cmd)
                if c.primitive_type == "move_pose" and c.target_pose is not None:
                    c.target_pose = self._rotate_pose_world_z(c.target_pose, self.grasp_yaw_delta_rad)
                    if self.use_arc and (not detour_inserted) and c.use_screw is False:
                        detour_pose = c.target_pose.copy()
                        detour_pose[:2] = self._compute_detour_xy(tcp_pose[:2], c.target_pose[:2])
                        detour_pose[2] = max(float(c.target_pose[2]), float(tcp_pose[2]))
                        modified.append(
                            PrimitiveCommand(
                                stage_name="place",
                                primitive_type="move_pose",
                                target_pose=detour_pose,
                                gripper_state=c.gripper_state,
                                use_screw=False,
                                phase=c.phase,
                                metadata={
                                    "substage": "bimodal_detour_place",
                                    "branch": self.branch,
                                    "arc_offset_m": self.arc_offset_m,
                                },
                            )
                        )
                        detour_inserted = True
                modified.append(c)
            return modified, None

        return commands, None


def _run_collection_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Isolated worker process (spawn-safe) executing an assigned shard of clean/perturbed tasks."""
    ensure_traj_on_path(cfg.get("traj_root"))
    from traj.core.recorder import TrajectoryRecorder
    from traj.envs.maniskill_env import create_env, load_task_config
    from traj.injectors.base import InterceptionController, build_injectors_from_spec
    from traj.planners import create_planner

    worker_id = int(cfg["worker_id"])
    total_workers = int(cfg["total_workers"])
    prefix = f"[collect][w{worker_id:02d}]" if total_workers > 1 else "[collect]"

    task_id = str(cfg["task_id"])
    split = str(cfg["split"])
    sim_backend = str(cfg["sim_backend"])
    allow_any_seed = bool(cfg["allow_any_seed"])
    save_video = bool(cfg["save_video"])
    fps = int(cfg["fps"])
    max_attempts = max(1, int(cfg["max_attempts_per_traj"]))

    clean_tasks: List[Tuple[int, int, int]] = cfg["clean_tasks"]  # (ep_id, seed, traj_idx)
    perturbed_tasks: List[Tuple[int, int, int]] = cfg["perturbed_tasks"]  # (ep_id, seed, p_idx)
    clean_dir = Path(cfg["clean_dir"])
    perturbed_dir = Path(cfg["perturbed_dir"])

    use_clean_jitter = bool(cfg["use_clean_jitter"])
    force_clean_jitter = bool(cfg["force_clean_jitter"])
    clean_jitter_xy = float(cfg["clean_jitter_xy"])
    clean_jitter_z = float(cfg["clean_jitter_z"])
    clean_jitter_yaw_deg = float(cfg["clean_jitter_yaw_deg"])
    clean_jitter_height = float(cfg["clean_jitter_height"])
    error_types = str(cfg["error_types"])
    control_mode = str(cfg.get("control_mode", "pd_joint_pos"))
    bimodal_mode = str(cfg.get("bimodal_mode", "none") or "none").strip().lower()
    bimodal_arc_offset = float(cfg.get("bimodal_arc_offset", 0.06))
    trajs_per_seed_total = int(cfg.get("trajs_per_seed", 1))

    task_cfg = load_task_config(task_id)
    task_cfg.setdefault("robot", {})["control_mode"] = control_mode
    clean_summaries: List[Dict[str, Any]] = []
    perturbed_summaries: List[Dict[str, Any]] = []
    clean_frames: List[int] = []
    stats = {
        "clean": {"saved": 0, "attempts": 0, "failed": 0},
        "perturbed": {"saved": 0, "attempts": 0, "failed": 0},
    }

    with maybe_allow_any_seed(allow_any_seed):
        env = create_env(task_id=task_id, split=split, backend=sim_backend, config=task_cfg)
        planner = create_planner(env)
        try:
            # 1) Clean shard
            for idx_in_shard, (ep_id, seed, traj_idx) in enumerate(clean_tasks, start=1):
                saved_this = False
                for retry in range(max_attempts):
                    stats["clean"]["attempts"] += 1
                    env.reset(seed=seed)
                    recorder = TrajectoryRecorder(
                        task_id=task_id,
                        split=split,
                        seed=seed,
                        instruction=env.instruction,
                        source="expert_clean",
                        save_video=save_video,
                        video_fps=fps,
                    )
                    apply_jitter = (bimodal_mode == "none") and use_clean_jitter and (traj_idx > 0 or force_clean_jitter)
                    interceptor = None
                    extra_meta: Dict[str, Any] = {
                        "variant_idx": traj_idx,
                        "clean_jitter": apply_jitter,
                        "bimodal_mode": bimodal_mode,
                        "worker_id": worker_id,
                    }
                    if bimodal_mode != "none":
                        branch = (1 if (traj_idx % 2 == 0) else -1) if trajs_per_seed_total >= 2 else (1 if (seed % 2 == 0) else -1)
                        interceptor = BimodalArcYawInterceptor(
                            branch=branch,
                            mode=bimodal_mode,
                            arc_offset_m=bimodal_arc_offset,
                        )
                        extra_meta["bimodal_branch"] = "left" if branch > 0 else "right"
                        extra_meta["bimodal_params"] = interceptor.sampled_params
                    elif apply_jitter:
                        sub_seed = int(seed) * 1009 + traj_idx * 97 + retry * 13 + 7
                        interceptor = CleanJitterInterceptor(
                            rng_seed=sub_seed,
                            xy_jitter_m=clean_jitter_xy,
                            z_jitter_m=clean_jitter_z,
                            yaw_jitter_deg=clean_jitter_yaw_deg,
                            height_jitter_m=clean_jitter_height,
                        )
                        extra_meta["jitter_params"] = interceptor.sampled_params

                    succ, _ = planner.run_expert_episode(recorder=recorder, interceptor=interceptor)
                    if bimodal_mode != "none" and interceptor is not None:
                        extra_meta["bimodal_params"] = dict(interceptor.sampled_params)
                    if succ and recorder.num_frames > 0:
                        outcome = recorder.finalize(
                            output_dir=clean_dir,
                            episode_id=ep_id,
                            category="expert_clean",
                            success=True,
                            contains_perturbation=False,
                            contains_recovery=False,
                            extra_metadata=extra_meta,
                        )
                        clean_summaries.append(outcome.to_summary_dict())
                        clean_frames.append(int(outcome.total_frames))
                        stats["clean"]["saved"] += 1
                        saved_this = True
                        print(
                            f"{prefix} clean {idx_in_shard}/{len(clean_tasks)} "
                            f"ep={ep_id} seed={seed} variant={traj_idx} "
                            f"frames={outcome.total_frames} jitter={apply_jitter}",
                            flush=True,
                        )
                        break
                    stats["clean"]["failed"] += 1
                if not saved_this:
                    print(
                        f"{prefix}[WARN] clean ep={ep_id} seed={seed} variant={traj_idx} "
                        f"failed after {max_attempts} attempts.",
                        flush=True,
                    )

            # 2) Perturbed shard
            if perturbed_tasks:
                injector_map = build_injectors_from_spec(error_types, task_config=task_cfg)
                active_names = [n for n, (_, w) in injector_map.items() if w > 0.0] or list(injector_map.keys())
                for idx_in_shard, (ep_id, seed, p_idx) in enumerate(perturbed_tasks, start=1):
                    saved_this = False
                    for retry in range(max_attempts):
                        stats["perturbed"]["attempts"] += 1
                        err_name = active_names[(p_idx + retry) % len(active_names)]
                        injector, _ = injector_map[err_name]
                        rng_seed = int(seed) * 97 + p_idx * 1009 + retry * 131 + active_names.index(err_name) * 37
                        controller = InterceptionController(injector=injector, rng_seed=rng_seed)

                        env.reset(seed=seed)
                        recorder = TrajectoryRecorder(
                            task_id=task_id,
                            split=split,
                            seed=seed,
                            instruction=env.instruction,
                            source="expert_perturbed",
                            save_video=save_video,
                            video_fps=fps,
                        )
                        succ, attempt = planner.run_expert_episode(recorder=recorder, interceptor=controller)
                        verified_recovered = (
                            attempt is not None
                            and recorder.num_frames > 0
                            and attempt.error_detected_frame >= 0
                            and attempt.recovery_start_frame >= 0
                            and attempt.end_status == "recovered"
                            and succ
                        )
                        if verified_recovered:
                            outcome = recorder.finalize(
                                output_dir=perturbed_dir,
                                episode_id=ep_id,
                                category="expert_perturbed",
                                success=True,
                                contains_perturbation=True,
                                perturbation_type=attempt.injector,
                                contains_recovery=True,
                                recovery_success=True,
                                error_onset_frame=attempt.error_onset_frame,
                                error_detected_frame=attempt.error_detected_frame,
                                recovery_start_frame=attempt.recovery_start_frame,
                                recovery_end_frame=attempt.recovery_end_frame,
                                extra_metadata={
                                    "variant_idx": p_idx,
                                    "rng_seed": rng_seed,
                                    "worker_id": worker_id,
                                    "error_params": attempt.parameters,
                                },
                            )
                            perturbed_summaries.append(outcome.to_summary_dict())
                            stats["perturbed"]["saved"] += 1
                            saved_this = True
                            print(
                                f"{prefix} perturbed {idx_in_shard}/{len(perturbed_tasks)} "
                                f"ep={ep_id} seed={seed} variant={p_idx} err={err_name} "
                                f"frames={outcome.total_frames}",
                                flush=True,
                            )
                            break
                        stats["perturbed"]["failed"] += 1
                    if not saved_this:
                        print(
                            f"{prefix}[WARN] perturbed ep={ep_id} seed={seed} variant={p_idx} "
                            f"failed after {max_attempts} attempts.",
                            flush=True,
                        )
        finally:
            env.close()

    return {
        "worker_id": worker_id,
        "clean_summaries": clean_summaries,
        "perturbed_summaries": perturbed_summaries,
        "clean_frames": clean_frames,
        "stats": stats,
    }


def _shard_list(items: List[Any], num_shards: int) -> List[List[Any]]:
    shards: List[List[Any]] = [[] for _ in range(num_shards)]
    for i, item in enumerate(items):
        shards[i % num_shards].append(item)
    return shards


def collect_smolvla_dataset(
    task: str,
    seeds: Sequence[int],
    output_root: Path | str,
    split: str = "train",
    mode: str = "clean",
    trajs_per_seed: int = 1,
    perturbed_per_seed: int = 1,
    error_types: str = "all",
    clean_jitter: Optional[bool] = None,
    clean_jitter_xy: float = 0.004,
    clean_jitter_z: float = 0.003,
    clean_jitter_yaw_deg: float = 4.0,
    clean_jitter_height: float = 0.015,
    max_attempts_per_traj: int = 6,
    allow_any_seed: bool = False,
    sim_backend: str = "auto",
    save_video: bool = False,
    export_lerobot: bool = True,
    lerobot_dir: Optional[Path | str] = None,
    include_value_state: bool = True,
    fixed_value_token: float = 1.0,
    export_stage: Optional[str] = None,
    fps: int = 20,
    num_workers: int = 1,
    control_mode: str = "pd_joint_pos",
    state_representation: str = "auto",
    bimodal_mode: str = "none",
    bimodal_arc_offset: float = 0.06,
    traj_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Collect clean and/or perturbed expert trajectories (single or multi-process) and optionally export LeRobot."""
    ensure_traj_on_path(traj_root)
    from traj.core.stats import compute_and_save_task_thresholds, write_collection_stats
    from traj.dataset.lerobot_exporter import export_to_openpi_lerobot
    from traj.envs.maniskill_env import canonical_task_id

    mode_key = str(mode).strip().lower()
    if mode_key not in ("clean", "perturbed", "both"):
        raise ValueError(f"Unsupported mode '{mode}'. Choose from 'clean', 'perturbed', 'both'.")

    task_id = canonical_task_id(task)
    control_mode_key = str(control_mode or "pd_joint_pos").strip()
    if control_mode_key not in ("pd_joint_pos", "pd_ee_delta_pose"):
        raise ValueError(f"Unsupported control_mode '{control_mode}'. Choose 'pd_joint_pos' or 'pd_ee_delta_pose'.")
    state_rep_key = resolve_state_representation(control_mode_key, state_representation)
    validated_seeds = validate_seeds_for_split(seeds, split=split, allow_any_seed=allow_any_seed)
    use_clean_jitter = (trajs_per_seed > 1) if clean_jitter is None else bool(clean_jitter)

    out_root = Path(output_root)
    hdf5_root = out_root / "hdf5"
    clean_dir = hdf5_root / "expert" / task_id / "clean" / split
    perturbed_dir = hdf5_root / "expert" / task_id / "perturbed" / split

    clean_tasks: List[Tuple[int, int, int]] = []
    if mode_key in ("clean", "both") and trajs_per_seed > 0:
        for sub in ("data", "video", "metadata"):
            (clean_dir / sub).mkdir(parents=True, exist_ok=True)
        ep_idx = 0
        for seed in validated_seeds:
            for traj_idx in range(int(trajs_per_seed)):
                clean_tasks.append((ep_idx, int(seed), traj_idx))
                ep_idx += 1

    perturbed_tasks: List[Tuple[int, int, int]] = []
    if mode_key in ("perturbed", "both") and perturbed_per_seed > 0:
        for sub in ("data", "video", "metadata"):
            (perturbed_dir / sub).mkdir(parents=True, exist_ok=True)
        ep_idx = 0
        for seed in validated_seeds:
            for p_idx in range(int(perturbed_per_seed)):
                perturbed_tasks.append((ep_idx, int(seed), p_idx))
                ep_idx += 1

    total_tasks = len(clean_tasks) + len(perturbed_tasks)
    if total_tasks == 0:
        raise ValueError("No collection tasks generated (check mode, trajs_per_seed, perturbed_per_seed).")

    effective_workers = max(1, min(int(num_workers), max(len(clean_tasks), len(perturbed_tasks), 1)))
    t_collect_start = time.time()

    clean_shards = _shard_list(clean_tasks, effective_workers)
    perturbed_shards = _shard_list(perturbed_tasks, effective_workers)

    worker_cfgs: List[Dict[str, Any]] = []
    for w_id in range(effective_workers):
        worker_cfgs.append(
            {
                "worker_id": w_id,
                "total_workers": effective_workers,
                "traj_root": str(traj_root) if traj_root else None,
                "task_id": task_id,
                "split": split,
                "sim_backend": sim_backend,
                "allow_any_seed": bool(allow_any_seed),
                "save_video": bool(save_video),
                "fps": int(fps),
                "max_attempts_per_traj": int(max_attempts_per_traj),
                "clean_tasks": clean_shards[w_id],
                "perturbed_tasks": perturbed_shards[w_id],
                "clean_dir": str(clean_dir),
                "perturbed_dir": str(perturbed_dir),
                "use_clean_jitter": use_clean_jitter,
                "force_clean_jitter": bool(clean_jitter),
                "clean_jitter_xy": float(clean_jitter_xy),
                "clean_jitter_z": float(clean_jitter_z),
                "clean_jitter_yaw_deg": float(clean_jitter_yaw_deg),
                "clean_jitter_height": float(clean_jitter_height),
                "error_types": error_types,
                "control_mode": control_mode_key,
                "bimodal_mode": str(bimodal_mode or "none").strip().lower(),
                "bimodal_arc_offset": float(bimodal_arc_offset),
                "trajs_per_seed": int(trajs_per_seed),
            }
        )

    if effective_workers == 1:
        worker_results = [_run_collection_worker(worker_cfgs[0])]
    else:
        print(
            f"[collect] Launching {effective_workers} parallel worker processes "
            f"(clean={len(clean_tasks)}, perturbed={len(perturbed_tasks)}, backend={sim_backend})...",
            flush=True,
        )
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=effective_workers, mp_context=ctx) as ex:
            worker_results = list(ex.map(_run_collection_worker, worker_cfgs))

    clean_summaries: List[Dict[str, Any]] = []
    perturbed_summaries: List[Dict[str, Any]] = []
    clean_frames: List[int] = []
    attempt_summary: Dict[str, Any] = {
        "clean": {"requested": len(clean_tasks), "saved": 0, "attempts": 0, "failed": 0},
        "perturbed": {"requested": len(perturbed_tasks), "saved": 0, "attempts": 0, "failed": 0},
    }

    for res in worker_results:
        clean_summaries.extend(res["clean_summaries"])
        perturbed_summaries.extend(res["perturbed_summaries"])
        clean_frames.extend(res["clean_frames"])
        for k in ("clean", "perturbed"):
            attempt_summary[k]["saved"] += int(res["stats"][k]["saved"])
            attempt_summary[k]["attempts"] += int(res["stats"][k]["attempts"])
            attempt_summary[k]["failed"] += int(res["stats"][k]["failed"])

    clean_summaries.sort(key=lambda d: int(d.get("episode_id", 0)))
    perturbed_summaries.sort(key=lambda d: int(d.get("episode_id", 0)))

    if clean_summaries:
        compute_and_save_task_thresholds(
            frame_counts=clean_frames,
            output_path=clean_dir / "task_thresholds.json",
            task_id=task_id,
        )
        write_collection_stats(
            stats_path=clean_dir / "collection_stats.json",
            task_id=task_id,
            split=split,
            episodes=clean_summaries,
            extra={"mode": "clean", "num_workers": effective_workers, "attempt_stats": attempt_summary["clean"]},
        )

    if perturbed_summaries:
        write_collection_stats(
            stats_path=perturbed_dir / "collection_stats.json",
            task_id=task_id,
            split=split,
            episodes=perturbed_summaries,
            extra={"mode": "perturbed", "num_workers": effective_workers, "attempt_stats": attempt_summary["perturbed"]},
        )

    input_dirs: List[Path] = []
    if clean_summaries:
        input_dirs.append(clean_dir)
    if perturbed_summaries:
        input_dirs.append(perturbed_dir)

    if not input_dirs:
        raise RuntimeError(
            f"No trajectories were successfully collected for task={task_id}, seeds={validated_seeds}, mode={mode_key}."
        )

    collect_elapsed = time.time() - t_collect_start
    print(
        f"[collect] Finished collection in {collect_elapsed:.1f}s "
        f"(workers={effective_workers}, clean={attempt_summary['clean']['saved']}/{attempt_summary['clean']['requested']}, "
        f"perturbed={attempt_summary['perturbed']['saved']}/{attempt_summary['perturbed']['requested']}).",
        flush=True,
    )

    lerobot_summary: Optional[Dict[str, Any]] = None
    resolved_lerobot_dir = Path(lerobot_dir) if lerobot_dir else (out_root / "lerobot_smolvla")
    if export_lerobot:
        print(
            f"[collect] Exporting LeRobot(smolvla) dataset from {len(input_dirs)} dir(s) -> {resolved_lerobot_dir} ...",
            flush=True,
        )
        lerobot_summary = export_to_openpi_lerobot(
            input_dirs=input_dirs,
            output_dir=resolved_lerobot_dir,
            repo_id=f"local/smolvla_{task_id.lower().replace('-', '_')}",
            fps=fps,
            schema="smolvla",
            stage=export_stage,
            include_value_state=include_value_state,
            fixed_value_token=fixed_value_token,
            enforce_train_split=False,
            state_representation=state_rep_key,
            control_mode=control_mode_key,
        )
        print(
            f"[collect] Exported LeRobot(smolvla) dataset -> {resolved_lerobot_dir} "
            f"(episodes={lerobot_summary.get('total_episodes')}, frames={lerobot_summary.get('total_frames')}, "
            f"control_mode={control_mode_key}, state={state_rep_key}/{lerobot_summary.get('state_dim')}D, "
            f"action={lerobot_summary.get('action_dim')}D)",
            flush=True,
        )

    manifest = {
        "task_id": task_id,
        "split": split,
        "mode": mode_key,
        "control_mode": control_mode_key,
        "state_representation": state_rep_key,
        "bimodal_mode": str(bimodal_mode or "none").strip().lower(),
        "bimodal_arc_offset": float(bimodal_arc_offset),
        "seeds": validated_seeds,
        "trajs_per_seed": int(trajs_per_seed),
        "perturbed_per_seed": int(perturbed_per_seed),
        "clean_jitter": use_clean_jitter,
        "num_workers": effective_workers,
        "collect_elapsed_s": round(collect_elapsed, 2),
        "allow_any_seed": bool(allow_any_seed),
        "sim_backend": sim_backend,
        "attempt_summary": attempt_summary,
        "hdf5_dirs": [str(p) for p in input_dirs],
        "lerobot_dir": str(resolved_lerobot_dir) if export_lerobot else None,
        "lerobot_summary": lerobot_summary,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    is_contiguous = (
        len(validated_seeds) > 1
        and validated_seeds == list(range(validated_seeds[0], validated_seeds[0] + len(validated_seeds)))
    )
    collect_cfg_section: Dict[str, Any] = {
        "split": split,
        "allow_any_seed": bool(allow_any_seed),
        "mode": mode_key,
        "control_mode": control_mode_key,
        "state_representation": state_rep_key,
        "bimodal_mode": str(bimodal_mode or "none").strip().lower(),
        "bimodal_arc_offset": float(bimodal_arc_offset),
        "trajs_per_seed": int(trajs_per_seed),
        "perturbed_per_seed": int(perturbed_per_seed),
        "num_workers": effective_workers,
        "error_types": error_types,
        "clean_jitter": use_clean_jitter,
        "clean_jitter_xy": float(clean_jitter_xy),
        "clean_jitter_z": float(clean_jitter_z),
        "clean_jitter_yaw_deg": float(clean_jitter_yaw_deg),
        "clean_jitter_height": float(clean_jitter_height),
        "max_attempts_per_traj": int(max_attempts_per_traj),
        "save_video": bool(save_video),
        "no_export_lerobot": not bool(export_lerobot),
        "no_value_state": not bool(include_value_state),
        "fixed_value_token": float(fixed_value_token),
        "export_stage": export_stage,
    }
    if is_contiguous:
        collect_cfg_section["seed_range"] = f"{validated_seeds[0]}:{validated_seeds[-1]}"
    else:
        collect_cfg_section["seeds"] = ",".join(str(s) for s in validated_seeds)

    collect_cfg_doc: Dict[str, Any] = {
        "task": task_id,
        "sim_backend": sim_backend,
        "fps": int(fps),
        "collect": collect_cfg_section,
    }
    (out_root / "collect_config.json").write_text(
        json.dumps(collect_cfg_doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_root / "collect_config.yaml").write_text(
        yaml.safe_dump(collect_cfg_doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collect ManiSkill trajectories by seed/seed-range (including single-seed multi-trajectory "
        "and multiprocess parallel collection) and export to SmolVLA LeRobot v2 format."
    )
    p.add_argument("--config", default=None, help="Optional YAML config file (CLI flags override YAML)")
    p.add_argument("--traj-root", default=None, help="Path to TRAJ repository root")
    p.add_argument("--task", default="StackCube-v1", help="ManiSkill task: StackCube-v1 or PlugCharger-v1")
    p.add_argument("--split", default="train", choices=["train", "eval"])
    p.add_argument("--seeds", default=None, help="Discrete seeds, e.g. '3000' or '3000,3005,3010' or '3000-3005'")
    p.add_argument("--seed-range", default=None, help="Inclusive seed range 'start:end' or 'start:end:step'")
    p.add_argument("--allow-any-seed", action="store_true", help="Bypass strict TRAJ split bounds if TRAJ_STRICT_SEEDS=1")
    p.add_argument("--mode", default="clean", choices=["clean", "perturbed", "both"])
    p.add_argument("--trajs-per-seed", type=int, default=1, help="Clean trajectories per seed (>1 enables jitter)")
    p.add_argument("--perturbed-per-seed", type=int, default=1, help="E1-E4 recovery trajectories per seed")
    p.add_argument("--num-workers", type=int, default=1, help="Parallel worker processes (recommended 4-8 on RTX 3090)")
    p.add_argument("--error-types", default="all", help="E1-E4 error spec for perturbed mode")
    p.add_argument("--clean-jitter", action="store_true", default=None, help="Force enable clean planner jitter")
    p.add_argument("--no-clean-jitter", dest="clean_jitter", action="store_false", help="Disable clean planner jitter")
    p.add_argument("--clean-jitter-xy", type=float, default=0.004, help="Clean XY jitter bound (meters)")
    p.add_argument("--clean-jitter-z", type=float, default=0.003, help="Clean Z jitter bound (meters)")
    p.add_argument("--clean-jitter-yaw-deg", type=float, default=4.0, help="Clean grasp yaw jitter bound (degrees)")
    p.add_argument("--clean-jitter-height", type=float, default=0.015, help="Clean pre-grasp/lift height jitter (meters)")
    p.add_argument("--max-attempts-per-traj", type=int, default=6)
    p.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p.add_argument(
        "--control-mode",
        default="pd_joint_pos",
        choices=["pd_joint_pos", "pd_ee_delta_pose"],
        help="ManiSkill robot controller mode (8D absolute qpos or 7D end-effector delta pose)",
    )
    p.add_argument(
        "--state-representation",
        default="auto",
        choices=["auto", "qpos", "ee_rot6d"],
        help="Exported observation.state representation (auto: ee_rot6d for pd_ee_delta_pose, qpos for pd_joint_pos)",
    )
    p.add_argument(
        "--bimodal-mode",
        default="none",
        choices=["none", "arc_yaw", "arc_only", "yaw_only"],
        help="Optional controlled bimodal trajectory generator (left/right XY arc and/or orthogonal 90-deg cube yaw)",
    )
    p.add_argument(
        "--bimodal-arc-offset",
        type=float,
        default=0.06,
        help="Perpendicular XY detour offset in meters for bimodal arc modes (default: 0.06)",
    )
    p.add_argument("--output-dir", required=True, help="Output directory for HDF5 and exported LeRobot dataset")
    p.add_argument("--save-video", action="store_true", help="Also save raw HDF5-paired MP4 during collection")
    p.add_argument("--no-export-lerobot", action="store_true", help="Only collect HDF5; skip LeRobot export")
    p.add_argument("--no-value-state", action="store_true", help="Export 8D state instead of 9D value-conditioned state")
    p.add_argument("--fixed-value-token", type=float, default=1.0)
    p.add_argument("--export-stage", default=None, choices=["clean", "rai", "vcr"])
    p.add_argument("--fps", type=int, default=20)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = apply_config_defaults(parser, argv, section="collect")
    seeds = parse_seed_spec(seeds=args.seeds, seed_range=args.seed_range)
    manifest = collect_smolvla_dataset(
        task=args.task,
        seeds=seeds,
        output_root=args.output_dir,
        split=args.split,
        mode=args.mode,
        trajs_per_seed=args.trajs_per_seed,
        perturbed_per_seed=args.perturbed_per_seed,
        error_types=args.error_types,
        clean_jitter=args.clean_jitter,
        clean_jitter_xy=args.clean_jitter_xy,
        clean_jitter_z=args.clean_jitter_z,
        clean_jitter_yaw_deg=args.clean_jitter_yaw_deg,
        clean_jitter_height=args.clean_jitter_height,
        max_attempts_per_traj=args.max_attempts_per_traj,
        allow_any_seed=args.allow_any_seed,
        sim_backend=args.sim_backend,
        save_video=args.save_video,
        export_lerobot=not args.no_export_lerobot,
        include_value_state=not args.no_value_state,
        fixed_value_token=args.fixed_value_token,
        export_stage=args.export_stage,
        fps=args.fps,
        num_workers=args.num_workers,
        control_mode=args.control_mode,
        state_representation=args.state_representation,
        bimodal_mode=args.bimodal_mode,
        bimodal_arc_offset=args.bimodal_arc_offset,
        traj_root=args.traj_root,
    )
    print(json.dumps(manifest["attempt_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
