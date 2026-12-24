#!/usr/bin/env python3
"""Dataset multimodality & tempo audit for TRAJ / SmolVLA StackCube-v1 datasets.

Checks 4 root-cause hypotheses directly from the collected HDF5 + LeRobot parquet files:
  1. Trajectory length & action tempo distribution (stagnant/idle frames, step delta magnitude).
  2. Action-vs-state alignment (is `action[t]` predicting `qpos[t+1]` or a lookahead target?).
  3. Multimodal IK conflict: for pairs of episodes with nearly identical initial cubeA/cubeB
     positions (< 1.5 cm apart), how much do their 7-DoF arm joint trajectories diverge at
     grasp onset and mid-trajectory?
  4. Gripper command sharpness & timing distribution.

Usage:
  python test/audit_dataset_multimodality.py \
    --dataset-root /root/smolvla_tools/datasets/StackCube-v1_clean_s3001-4000_n1000_9d
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _load_hdf5_initial_poses(hdf5_dir: Path) -> Dict[int, Dict[str, np.ndarray]]:
    """Map seed -> initial cubeA_pos / cubeB_pos from HDF5 privileged states if available."""
    import h5py

    out: Dict[int, Dict[str, np.ndarray]] = {}
    if not hdf5_dir.exists():
        return out
    for p in sorted(hdf5_dir.rglob("*.hdf5")):
        try:
            with h5py.File(p, "r") as f:
                seed = int(f.attrs.get("seed", -1))
                if seed < 0:
                    continue
                rec: Dict[str, np.ndarray] = {}
                for grp_name in ["privileged", "obs", "state", ""]:
                    g = f[grp_name] if grp_name and grp_name in f else f
                    for k_dst, cands in [
                        ("cubeA_pos", ["cubeA_pos", "cubeA_pose", "target_pos", "target_pose"]),
                        ("cubeB_pos", ["cubeB_pos", "cubeB_pose", "goal_pos", "goal_pose"]),
                    ]:
                        if k_dst in rec:
                            continue
                        for ck in cands:
                            if ck in g:
                                arr = np.asarray(g[ck][0], dtype=np.float32)
                                rec[k_dst] = arr[:3]
                                break
                if "cubeA_pos" in rec:
                    out[seed] = rec
        except Exception:
            continue
    return out


def _get_initial_poses_from_env(seeds: List[int], task_id: str = "StackCube-v1") -> Dict[int, Dict[str, np.ndarray]]:
    """Fallback: query exact initial cubeA/cubeB positions from ManiSkill CPU env if HDF5 lacks them."""
    import sys

    sys.path.insert(0, "/root/TRAJ")
    from traj.envs.maniskill_env import create_env, load_task_config

    cfg = load_task_config(task_id)
    env = create_env(task_id=task_id, split="train", backend="cpu", config=cfg)
    out: Dict[int, Dict[str, np.ndarray]] = {}
    try:
        for s in seeds:
            env.reset(seed=int(s))
            st = env.get_privileged_state()
            out[int(s)] = {
                "cubeA_pos": np.asarray(st["cubeA_pose"][:3], dtype=np.float32),
                "cubeB_pos": np.asarray(st["cubeB_pose"][:3], dtype=np.float32),
            }
    finally:
        env.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit LeRobot dataset for tempo, idle frames, and multimodal IK conflicts.")
    parser.add_argument("--dataset-root", required=True, type=Path, help="Dataset root containing lerobot_smolvla/ and hdf5/")
    parser.add_argument("--max-episodes", type=int, default=300, help="Max episodes to audit (0 = all)")
    parser.add_argument("--near-thresh-cm", type=float, default=2.0, help="Initial cubeA XY distance threshold (cm) for near-neighbor IK check")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    root = args.dataset_root.resolve()
    lr_dir = root / "lerobot_smolvla" if (root / "lerobot_smolvla").exists() else root
    info = json.loads((lr_dir / "meta/info.json").read_text(encoding="utf-8"))
    fps = float(info.get("fps", 20.0))
    chunks_size = int(info.get("chunks_size", 1000))
    data_tpl = str(info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"))

    ep_metas = [
        json.loads(l)
        for l in (lr_dir / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if args.max_episodes > 0:
        ep_metas = ep_metas[: args.max_episodes]

    lengths: List[int] = []
    idle_ratios: List[float] = []
    arm_step_deltas: List[float] = []
    act_vs_q_curr: List[float] = []
    act_vs_q_next: List[float] = []
    grip_close_steps: List[int] = []
    grip_mid_ratios: List[float] = []

    ep_records: List[Dict[str, Any]] = []
    for meta in ep_metas:
        ep_idx = int(meta["episode_index"])
        seed = int(meta.get("seed", -1))
        pq_path = lr_dir / data_tpl.format(episode_chunk=ep_idx // chunks_size, episode_index=ep_idx)
        if not pq_path.exists():
            continue
        t = pq.read_table(str(pq_path), columns=["observation.state", "action"])
        q = np.asarray(t["observation.state"].to_pylist(), dtype=np.float32)[:, :8]
        a = np.asarray(t["action"].to_pylist(), dtype=np.float32)[:, :8]
        n = len(q)
        lengths.append(n)

        # Tempo & idle frame check
        dq_step = np.linalg.norm(np.diff(q[:, :7], axis=0), axis=-1) if n > 1 else np.zeros(1)
        da_to_q = np.linalg.norm(a[:, :7] - q[:, :7], axis=-1)
        idle_ratios.append(float((da_to_q < 0.01).mean()))
        arm_step_deltas.append(float(dq_step.mean()))
        act_vs_q_curr.append(float(da_to_q.mean()))
        if n > 1:
            act_vs_q_next.append(float(np.linalg.norm(a[:-1, :7] - q[1:, :7], axis=-1).mean()))

        # Gripper sharpness & first close frame
        g = a[:, 7]
        grip_mid_ratios.append(float(((g > -0.5) & (g < 0.5)).mean()))
        close_idx = np.where(g < 0.0)[0]
        first_close = int(close_idx[0]) if len(close_idx) > 0 else -1
        if first_close >= 0:
            grip_close_steps.append(first_close)

        ep_records.append(
            {
                "ep_idx": ep_idx,
                "seed": seed,
                "length": n,
                "first_close": first_close,
                "q_at_close": q[first_close, :7] if first_close >= 0 else None,
                "q_at_30pct": q[int(0.30 * (n - 1)), :7],
                "q_at_50pct": q[int(0.50 * (n - 1)), :7],
            }
        )

    # Initial poses for multimodal IK conflict check
    poses = _load_hdf5_initial_poses(root / "hdf5")
    missing_seeds = [r["seed"] for r in ep_records if r["seed"] >= 0 and r["seed"] not in poses]
    if missing_seeds and len(missing_seeds) <= 250:
        try:
            poses.update(_get_initial_poses_from_env(missing_seeds))
        except Exception as exc:
            print(f"[audit] Warning: could not query env for initial poses: {exc}")

    # Pairwise near-neighbor IK divergence check
    thresh_m = args.near_thresh_cm / 100.0
    valid_recs = [r for r in ep_records if r["seed"] in poses and r["q_at_close"] is not None]
    near_pairs_a: List[Tuple[float, float, float, int, int]] = []
    near_pairs_ab: List[Tuple[float, float, float, int, int]] = []

    for i in range(len(valid_recs)):
        ri = valid_recs[i]
        ai = poses[ri["seed"]]["cubeA_pos"]
        bi = poses[ri["seed"]].get("cubeB_pos", np.zeros(3))
        for j in range(i + 1, len(valid_recs)):
            rj = valid_recs[j]
            aj = poses[rj["seed"]]["cubeA_pos"]
            bj = poses[rj["seed"]].get("cubeB_pos", np.zeros(3))
            da = float(np.linalg.norm(ai[:2] - aj[:2]))
            if da <= thresh_m:
                dq_close_l2 = float(np.linalg.norm(ri["q_at_close"] - rj["q_at_close"]))
                dq_close_max = float(np.max(np.abs(ri["q_at_close"] - rj["q_at_close"])))
                near_pairs_a.append((da * 100.0, dq_close_l2, dq_close_max, ri["seed"], rj["seed"]))
                db = float(np.linalg.norm(bi[:2] - bj[:2]))
                if db <= thresh_m * 1.5:
                    near_pairs_ab.append((da * 100.0, dq_close_l2, dq_close_max, ri["seed"], rj["seed"]))

    def _pcts(arr: List[float]) -> Dict[str, float]:
        if not arr:
            return {}
        a_np = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(a_np.mean()),
            "std": float(a_np.std()),
            "min": float(a_np.min()),
            "p25": float(np.percentile(a_np, 25)),
            "p50": float(np.percentile(a_np, 50)),
            "p75": float(np.percentile(a_np, 75)),
            "p95": float(np.percentile(a_np, 95)),
            "max": float(a_np.max()),
        }

    report: Dict[str, Any] = {
        "dataset_root": str(root),
        "episodes_audited": len(ep_records),
        "fps": fps,
        "length_frames": _pcts([float(x) for x in lengths]),
        "length_seconds": _pcts([float(x) / fps for x in lengths]),
        "idle_frame_ratio_da_lt_0.01rad": _pcts(idle_ratios),
        "arm_step_delta_rad": _pcts(arm_step_deltas),
        "action_minus_q_curr_rad": _pcts(act_vs_q_curr),
        "action_minus_q_next_rad": _pcts(act_vs_q_next),
        "first_grasp_close_frame": _pcts([float(x) for x in grip_close_steps]),
        "gripper_ambiguous_mid_ratio": _pcts(grip_mid_ratios),
        "ik_conflict_cubeA_near_pairs": {
            "threshold_cm": args.near_thresh_cm,
            "num_valid_episodes": len(valid_recs),
            "num_pairs": len(near_pairs_a),
            "dq_close_l2_rad": _pcts([x[1] for x in near_pairs_a]),
            "dq_close_max_joint_rad": _pcts([x[2] for x in near_pairs_a]),
            "high_conflict_pairs_max_gt_0.5rad": sum(1 for x in near_pairs_a if x[2] > 0.5),
            "worst_5_pairs": [
                {"seed_a": p[3], "seed_b": p[4], "cubeA_dist_cm": round(p[0], 2), "dq_l2": round(p[1], 3), "dq_max": round(p[2], 3)}
                for p in sorted(near_pairs_a, key=lambda x: -x[2])[:5]
            ],
        },
        "ik_conflict_both_cubes_near_pairs": {
            "num_pairs": len(near_pairs_ab),
            "dq_close_l2_rad": _pcts([x[1] for x in near_pairs_ab]),
            "dq_close_max_joint_rad": _pcts([x[2] for x in near_pairs_ab]),
            "high_conflict_pairs_max_gt_0.5rad": sum(1 for x in near_pairs_ab if x[2] > 0.5),
        },
    }

    print("=== DATASET MULTIMODALITY & TEMPO AUDIT ===")
    print(f"Audited episodes: {len(ep_records)} @ {fps:g} FPS")
    ls = report["length_seconds"]
    lf = report["length_frames"]
    print(f"Duration: mean={ls['mean']:.2f}s (p25={ls['p25']:.2f}s, p50={ls['p50']:.2f}s, p75={ls['p75']:.2f}s, max={ls['max']:.2f}s | frames {int(lf['min'])}..{int(lf['max'])})")
    print(f"Idle frames (||a-q||<0.01 rad): mean={report['idle_frame_ratio_da_lt_0.01rad']['mean']*100:.1f}% (p95={report['idle_frame_ratio_da_lt_0.01rad']['p95']*100:.1f}%)")
    print(f"Action-state gap: ||a[t]-q[t]||={report['action_minus_q_curr_rad']['mean']:.4f} rad | ||a[t]-q[t+1]||={report['action_minus_q_next_rad']['mean']:.4f} rad | ||q[t+1]-q[t]||={report['arm_step_delta_rad']['mean']:.4f} rad")
    print(f"First gripper close frame: mean={report['first_grasp_close_frame']['mean']:.1f} (p25={report['first_grasp_close_frame']['p25']:.1f}, p75={report['first_grasp_close_frame']['p75']:.1f}) | ambiguous mid-grip={report['gripper_ambiguous_mid_ratio']['mean']*100:.2f}%")
    ik = report["ik_conflict_cubeA_near_pairs"]
    print(f"\nNear-neighbor IK conflict (cubeA dist <= {args.near_thresh_cm:.1f} cm): {ik['num_pairs']} pairs across {ik['num_valid_episodes']} eps")
    if ik["num_pairs"] > 0:
        dql = ik["dq_close_l2_rad"]
        dqm = ik["dq_close_max_joint_rad"]
        print(f"  At grasp close: L2 mean={dql['mean']:.3f} rad (p50={dql['p50']:.3f}, p95={dql['p95']:.3f}, max={dql['max']:.3f})")
        print(f"  Max single-joint diff: mean={dqm['mean']:.3f} rad (p95={dqm['p95']:.3f}, max={dqm['max']:.3f}) | pairs > 0.5 rad: {ik['high_conflict_pairs_max_gt_0.5rad']}/{ik['num_pairs']} ({ik['high_conflict_pairs_max_gt_0.5rad']/ik['num_pairs']*100:.1f}%)")
        print("  Worst 5 pairs:", json.dumps(ik["worst_5_pairs"], ensure_ascii=False))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved audit JSON -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
