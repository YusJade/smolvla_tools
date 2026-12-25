#!/usr/bin/env python3
"""Asymmetric PPO Chunk-Level Residual RL on top of a frozen SmolVLA base policy in ManiSkill3.

Design (locked):
  - Frozen SmolVLA base policy outputs base action chunk `A_base` `(N, H, 8)` every `H = action_horizon_exec` steps.
  - Pure-visual `ChunkResidualActor` (lightweight Wrist CNN + MLP, zero-init final layer) outputs
    chunk residual `ΔA` `(N, H, 8)` scaled by `(arm_scale, grip_scale)`.
  - Training-only `PrivilegedCritic` uses privileged object/TCP poses + grasp flag for low-variance GAE.
  - Vectorized ManiSkill3 GPU environments (`num_envs=16`, `reward_mode="dense"`) with macro-step PPO updates.
  - Outputs timestamped directory:
      runs/<YYYYMMDD_HHMMSS>_<task>_residual_rl[_<tag>]/
        ├── config.yaml / config.json
        ├── train.log
        ├── checkpoints/{step_XXXXXX.pt, latest.pt, best.pt}
        ├── metrics/{rl_history.jsonl, rl_curve.png, eval_history.json, rl_summary.json}
        └── evals/{id,ood}/
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smolvla_tools.common import (
    TOOLS_DIR,
    apply_config_defaults,
    ensure_traj_on_path,
    make_timestamped_dir,
    parse_seed_spec,
    save_run_config,
    tee_stdout_to_file,
    update_symlink,
)
from smolvla_tools.plotting import append_loss_record, render_rl_curve
from smolvla_tools.residual_policy import build_residual_modules, save_residual_checkpoint


def _load_frozen_smolvla(
    checkpoint_dir: str,
    device: str,
    use_value_state: bool = True,
    value_token: float = 1.0,
) -> Dict[str, Any]:
    """Load frozen SmolVLAPolicy + norm stats + tokenizer for batched GPU inference."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from traj.policy.smolvla_local import _import_smolvla_classes

    SmolVLAConfig, SmolVLAPolicy = _import_smolvla_classes()
    cfg = PreTrainedConfig.from_pretrained(checkpoint_dir)
    if not isinstance(cfg, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLAConfig at {checkpoint_dir}, got {type(cfg)}")
    vlm_dir = os.environ.get("SMOLVLM2_MODEL_DIR")
    if vlm_dir and os.path.isdir(vlm_dir) and hasattr(cfg, "vlm_model_name"):
        cfg.vlm_model_name = vlm_dir

    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir, config=cfg)
    policy.eval()
    policy.to(device)
    for p in policy.parameters():
        p.requires_grad = False

    stats_file = Path(checkpoint_dir) / "smolvla_norm_stats.json"
    stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}

    try:
        tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    except Exception:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name)

    mean_s = std_s = mean_a = std_a = None
    if stats.get("observation.state"):
        mean_s = torch.tensor(stats["observation.state"]["mean"], dtype=torch.float32, device=device)
        std_s = torch.tensor(stats["observation.state"]["std"], dtype=torch.float32, device=device).clamp_min(1e-6)
    if stats.get("action"):
        mean_a = torch.tensor(stats["action"]["mean"], dtype=torch.float32, device=device)
        std_a = torch.tensor(stats["action"]["std"], dtype=torch.float32, device=device).clamp_min(1e-6)

    return {
        "policy": policy,
        "config": cfg,
        "tokenizer": tokenizer,
        "mean_s": mean_s,
        "std_s": std_s,
        "mean_a": mean_a,
        "std_a": std_a,
        "use_value_state": bool(use_value_state),
        "value_token": float(value_token),
    }


def _extract_vec_obs_and_priv(
    raw_obs: Dict[str, Any],
    unwrapped_env: Any,
    device: str,
    image_hw: Tuple[int, int] = (224, 224),
) -> Tuple[Any, Any, Any, Any, Any]:
    """Extract batched `(ext_chw, wrist_chw, qpos8, priv28, is_grasping)` tensors on `device`."""
    import torch
    import torch.nn.functional as F

    def _to_t(x: Any, dtype: Any = torch.float32) -> Any:
        if torch.is_tensor(x):
            return x.to(device=device, dtype=dtype)
        return torch.as_tensor(x, device=device, dtype=dtype)

    # 1) Dual RGB cameras from sensor_data -> float32 [N, 3, H, W] in [0, 1]
    sdata = raw_obs.get("sensor_data", {})
    ext_key = "base_camera" if "base_camera" in sdata else next(iter(sdata.keys()))
    wrist_key = "hand_camera" if "hand_camera" in sdata else ext_key

    def _prep_cam(cam_dict: Dict[str, Any]) -> Any:
        rgb = _to_t(cam_dict["rgb"], dtype=torch.float32)
        if rgb.ndim == 3:
            rgb = rgb.unsqueeze(0)
        if rgb.shape[-1] > 3:
            rgb = rgb[..., :3]
        if rgb.max() > 1.05:
            rgb = rgb / 255.0
        chw = rgb.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0)
        if chw.shape[-2] != image_hw[0] or chw.shape[-1] != image_hw[1]:
            chw = F.interpolate(chw, size=image_hw, mode="bilinear", align_corners=False)
        return chw

    ext_chw = _prep_cam(sdata[ext_key])
    wrist_chw = _prep_cam(sdata[wrist_key])
    n_envs = ext_chw.shape[0]

    # 2) 8D qpos & 8D qvel: [7 arm joints, mean(2 fingers)]
    raw_qpos = _to_t(unwrapped_env.agent.robot.get_qpos(), dtype=torch.float32)
    if raw_qpos.ndim == 1:
        raw_qpos = raw_qpos.unsqueeze(0)
    arm_q = raw_qpos[:, :7]
    grip_q = raw_qpos[:, 7:].mean(dim=-1, keepdim=True)
    qpos8 = torch.cat([arm_q, grip_q], dim=-1)

    raw_qvel = _to_t(unwrapped_env.agent.robot.get_qvel(), dtype=torch.float32)
    if raw_qvel.ndim == 1:
        raw_qvel = raw_qvel.unsqueeze(0)
    arm_dq = raw_qvel[:, :7]
    grip_dq = raw_qvel[:, 7:].mean(dim=-1, keepdim=True)
    qvel8 = torch.cat([arm_dq, grip_dq], dim=-1)

    # 3) 36D privileged state for Asymmetric Critic (28D poses/rel/grasp + 8D qvel)
    def _pose7(obj: Any) -> Any:
        p = _to_t(obj.pose.p, dtype=torch.float32)
        q = _to_t(obj.pose.q, dtype=torch.float32)
        if p.ndim == 1:
            p = p.unsqueeze(0)
        if q.ndim == 1:
            q = q.unsqueeze(0)
        return torch.cat([p[:, :3], q[:, :4]], dim=-1)

    tcp7 = _pose7(unwrapped_env.agent.tcp)
    if hasattr(unwrapped_env, "cubeA") and hasattr(unwrapped_env, "cubeB"):
        a7 = _pose7(unwrapped_env.cubeA)
        b7 = _pose7(unwrapped_env.cubeB)
        grasped = _to_t(unwrapped_env.agent.is_grasping(unwrapped_env.cubeA), dtype=torch.float32).reshape(n_envs, 1)
    elif hasattr(unwrapped_env, "charger") and hasattr(unwrapped_env, "receptacle"):
        a7 = _pose7(unwrapped_env.charger)
        b7 = _pose7(unwrapped_env.receptacle)
        grasped = _to_t(unwrapped_env.agent.is_grasping(unwrapped_env.charger), dtype=torch.float32).reshape(n_envs, 1)
    else:
        a7 = torch.zeros((n_envs, 7), device=device)
        b7 = torch.zeros((n_envs, 7), device=device)
        grasped = torch.zeros((n_envs, 1), device=device)

    rel_tcp_a = a7[:, :3] - tcp7[:, :3]
    rel_a_b = b7[:, :3] - a7[:, :3]
    priv36 = torch.cat([a7, b7, tcp7, rel_tcp_a, rel_a_b, grasped, qvel8], dim=-1)  # (N, 36)
    return ext_chw, wrist_chw, qpos8, priv36, (grasped.squeeze(-1) > 0.5)


def _infer_base_smolvla_batch(
    base_bundle: Dict[str, Any],
    ext_chw: Any,
    wrist_chw: Any,
    qpos8: Any,
    lang_tokens: Any,
    lang_mask: Any,
    horizon: int,
    device: str,
) -> Any:
    """Run batched frozen SmolVLA inference -> unnormalized base action chunk `(N, H, 8)`."""
    import torch

    n_envs = qpos8.shape[0]
    if base_bundle["use_value_state"]:
        v_col = torch.full((n_envs, 1), base_bundle["value_token"], dtype=torch.float32, device=device)
        state = torch.cat([qpos8, v_col], dim=-1)
    else:
        state = qpos8

    if base_bundle["mean_s"] is not None:
        state = (state - base_bundle["mean_s"]) / base_bundle["std_s"]

    batch = {
        "observation.images.exterior": ext_chw,
        "observation.images.wrist": wrist_chw,
        "observation.state": state,
        "observation.language.tokens": lang_tokens.expand(n_envs, -1),
        "observation.language.attention_mask": lang_mask.expand(n_envs, -1),
    }

    policy = base_bundle["policy"]
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    with torch.inference_mode():
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad()
        with ctx:
            pred = policy.predict_action_chunk(batch)

    pred = pred.float()
    if pred.ndim == 2:
        pred = pred.unsqueeze(1)
    if base_bundle["mean_a"] is not None and pred.shape[-1] == base_bundle["mean_a"].shape[0]:
        pred = pred * base_bundle["std_a"] + base_bundle["mean_a"]

    if pred.shape[1] < horizon:
        pad = pred[:, -1:, :].expand(-1, horizon - pred.shape[1], -1)
        pred = torch.cat([pred, pad], dim=1)
    return pred[:, :horizon, :8].contiguous()


def _run_subprocess_residual_eval(
    eval_type: str,
    task_id: str,
    base_ckpt_dir: str,
    residual_ckpt: Path,
    eval_out: Path,
    env_steps: int,
    seeds: Sequence[int],
    split: str,
    action_horizon_exec: int,
    use_value_state: bool,
    value_token: float,
    save_video: bool,
    sim_backend: str,
    traj_root: Optional[str],
    policy_backend: str = "smolvla",
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(TOOLS_DIR / "eval_smolvla.py"),
        "--task",
        task_id,
        "--policy-backend",
        policy_backend,
        "--split",
        split,
        "--seeds",
        ",".join(str(int(s)) for s in seeds),
        "--output-root",
        str(eval_out),
        "--tag",
        f"{eval_type}_steps_{env_steps:07d}",
        "--action-horizon-exec",
        str(action_horizon_exec),
        "--value-token",
        str(value_token),
        "--sim-backend",
        sim_backend,
    ]
    if policy_backend == "smolvla":
        cmd.extend(["--checkpoint-dir", str(base_ckpt_dir), "--residual-ckpt", str(residual_ckpt)])
    if not use_value_state:
        cmd.append("--no-value-state")
    if not save_video:
        cmd.append("--no-video")
    if traj_root:
        cmd.extend(["--traj-root", traj_root])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"eval_type": eval_type, "env_steps": env_steps, "error": proc.stderr[-500:], "success_rate": -1.0}
    cands = sorted(eval_out.glob(f"*{eval_type}_steps_{env_steps:07d}*/eval_summary.json"))
    summary = json.loads(cands[-1].read_text(encoding="utf-8")) if cands else {"success_rate": -1.0}
    summary["eval_type"] = eval_type
    summary["env_steps"] = env_steps
    return summary


def _run_mock_rl_loop(
    args: argparse.Namespace,
    run_dir: Path,
    ckpt_root: Path,
    metrics_dir: Path,
    task_id: str,
) -> Dict[str, Any]:
    """GPU/torch-free smoke loop verifying RL artifact layout, JSONL, and rl_curve.png."""
    rng = np.random.default_rng(args.seed)
    rl_jsonl = metrics_dir / "rl_history.jsonl"
    rl_png = metrics_dir / "rl_curve.png"
    history: List[Dict[str, Any]] = []
    steps_per_update = max(1, args.num_envs * args.rollout_chunks * args.action_horizon_exec)
    n_updates = max(2, int(np.ceil(args.total_env_steps / steps_per_update)))

    for upd in range(1, n_updates + 1):
        env_steps = min(args.total_env_steps, upd * steps_per_update)
        prog = float(upd) / float(n_updates)
        rec = {
            "update": upd,
            "env_steps": env_steps,
            "mean_ep_reward": round(2.0 + 18.0 * prog + float(rng.normal(0, 0.3)), 4),
            "grasp_rate": round(min(1.0, max(0.0, 0.25 + 0.7 * prog)), 4),
            "success_rate": round(min(1.0, max(0.0, 0.05 + 0.75 * prog)), 4),
            "mean_delta_abs": round(0.01 + 0.03 * prog, 5),
            "pg_loss": round(float(rng.normal(0.0, 0.02)), 5),
            "vf_loss": round(0.4 * (1.0 - 0.7 * prog), 5),
            "fps": 120.0,
        }
        history.append(rec)
        append_loss_record(rl_jsonl, rec)
        print(
            f"[mock-rl] upd={upd}/{n_updates} steps={env_steps} | rew={rec['mean_ep_reward']:.2f} "
            f"| grasp={rec['grasp_rate']*100:.1f}% | succ={rec['success_rate']*100:.1f}%",
            flush=True,
        )

    ckpt_path = ckpt_root / f"step_{args.total_env_steps:07d}.pt"
    ckpt_path.write_text(json.dumps({"mock": True, "env_steps": args.total_env_steps}) + "\n", encoding="utf-8")
    update_symlink(ckpt_root / "latest.pt", ckpt_path)
    update_symlink(ckpt_root / "best.pt", ckpt_path)
    render_rl_curve(history, rl_png, title=f"Residual RL ({task_id}) [mock]")
    return {"final_env_steps": args.total_env_steps, "rl_curve": str(rl_png), "rl_history": str(rl_jsonl)}


def _run_ppo_residual_rl(
    args: argparse.Namespace,
    run_dir: Path,
    ckpt_root: Path,
    metrics_dir: Path,
    eval_root: Path,
    task_id: str,
) -> Dict[str, Any]:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import torch
    import torch.nn as nn
    from traj.envs.maniskill_env import load_task_config

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task_cfg = load_task_config(task_id)
    instruction = str(task_cfg.get("instruction", task_id))
    max_ep_steps = int(task_cfg.get("episode", {}).get("max_steps", 260))
    img_cfg = task_cfg.get("robot", {}).get("image_size", [224, 224])
    image_hw = (int(img_cfg[0]), int(img_cfg[1]))

    print(f"[residual_rl] Loading frozen SmolVLA base from {args.base_checkpoint}...", flush=True)
    base_bundle = _load_frozen_smolvla(
        checkpoint_dir=args.base_checkpoint,
        device=device,
        use_value_state=not args.no_value_state,
        value_token=args.value_token,
    )
    cfg = base_bundle["config"]
    max_lang_len = int(getattr(cfg, "tokenizer_max_length", 48) or 48)
    lang_padding = str(getattr(cfg, "pad_language_to", "max_length") or "max_length")
    prompt = instruction if instruction.endswith("\n") else f"{instruction}\n"
    tok = base_bundle["tokenizer"](
        [prompt],
        max_length=max_lang_len,
        truncation=True,
        padding=lang_padding,
        padding_side="right",
        return_tensors="pt",
    )
    lang_tokens = tok["input_ids"].to(device)
    lang_mask = tok["attention_mask"].to(device).to(torch.bool)

    actor, critic = build_residual_modules(
        action_horizon_exec=args.action_horizon_exec,
        arm_scale=args.arm_scale,
        grip_scale=args.grip_scale,
        img_size=args.wrist_img_size,
        priv_dim=36,
        hidden_dim=args.hidden_dim,
        init_std=args.init_std,
        use_dual_cam=True,
        use_critic_norm=True,
    )
    actor.to(device)
    critic.to(device)
    actor_params = sum(p.numel() for p in actor.parameters())
    critic_params = sum(p.numel() for p in critic.parameters())
    print(
        f"[residual_rl] Initialized Dual-Cam ChunkResidualActor ({actor_params:,} params, H={args.action_horizon_exec}, "
        f"arm_scale={args.arm_scale}, grip_scale={args.grip_scale}) + PrivilegedCritic ({critic_params:,} params, priv=36D+RMS)",
        flush=True,
    )

    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-4)
    reward_scale = float(getattr(args, "reward_scale", 0.1))
    critic_warmup = int(getattr(args, "critic_warmup_updates", 3))
    target_kl = float(getattr(args, "target_kl", 0.05))

    sim_backend = "gpu" if (args.sim_backend == "auto" and device == "cuda") else args.sim_backend
    num_envs = int(args.num_envs) if sim_backend == "gpu" else 1
    print(
        f"[residual_rl] Creating ManiSkill3 env: task={task_id}, num_envs={num_envs}, "
        f"sim_backend={sim_backend}, reward_mode=dense",
        flush=True,
    )
    env = gym.make(
        task_id,
        num_envs=num_envs,
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        robot_uids="panda_wristcam",
        reward_mode="dense",
        sim_backend=sim_backend,
        max_episode_steps=max_ep_steps,
    )
    if sim_backend == "gpu":
        from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

        env = ManiSkillVectorEnv(
            env,
            num_envs=num_envs,
            auto_reset=True,
            ignore_terminations=False,
            record_metrics=True,
        )
    unwrapped = env.unwrapped

    train_seed_pool: Optional[List[int]] = None
    if args.seeds or args.seed_range:
        train_seed_pool = parse_seed_spec(seeds=args.seeds, seed_range=args.seed_range)
        print(f"[residual_rl] Using fixed training seed pool ({len(train_seed_pool)} seeds).", flush=True)
    seed_cursor = 0

    def _reset_env() -> Dict[str, Any]:
        nonlocal seed_cursor
        if train_seed_pool:
            s = train_seed_pool[seed_cursor % len(train_seed_pool)]
            seed_cursor += 1
            obs_r, _ = env.reset(seed=s)
        else:
            obs_r, _ = env.reset(seed=int(np.random.randint(0, 1_000_000)))
        return obs_r

    raw_obs = _reset_env()
    h = int(args.action_horizon_exec)
    rollout_chunks = int(args.rollout_chunks)
    meta_dict = {
        "task_id": task_id,
        "base_checkpoint": str(args.base_checkpoint),
        "action_horizon_exec": h,
        "arm_scale": float(args.arm_scale),
        "grip_scale": float(args.grip_scale),
        "img_size": int(args.wrist_img_size),
        "priv_dim": 36,
        "hidden_dim": int(args.hidden_dim),
        "use_dual_cam": True,
        "use_critic_norm": True,
    }

    rl_jsonl = metrics_dir / "rl_history.jsonl"
    rl_png = metrics_dir / "rl_curve.png"
    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    ep_rewards = np.zeros(num_envs, dtype=np.float64)
    ep_grasped = np.zeros(num_envs, dtype=np.bool_)
    recent_ep_rewards: List[float] = []
    recent_ep_grasp: List[float] = []
    recent_ep_succ: List[float] = []

    total_env_steps = 0
    update_idx = 0
    best_score = -1e9
    t_start = time.time()

    try:
        while total_env_steps < args.total_env_steps:
            update_idx += 1
            # Rollout buffers (macro-steps: [T, N, ...])
            buf_ext = torch.zeros((rollout_chunks, num_envs, 3, args.wrist_img_size, args.wrist_img_size), device=device)
            buf_wrist = torch.zeros((rollout_chunks, num_envs, 3, args.wrist_img_size, args.wrist_img_size), device=device)
            buf_qpos = torch.zeros((rollout_chunks, num_envs, 8), device=device)
            buf_base = torch.zeros((rollout_chunks, num_envs, h, 8), device=device)
            buf_priv = torch.zeros((rollout_chunks, num_envs, 36), device=device)
            buf_raw_act = torch.zeros((rollout_chunks, num_envs, h * 8), device=device)
            buf_logp = torch.zeros((rollout_chunks, num_envs), device=device)
            buf_val = torch.zeros((rollout_chunks, num_envs), device=device)
            buf_rew = torch.zeros((rollout_chunks, num_envs), device=device)
            buf_done = torch.zeros((rollout_chunks, num_envs), device=device)
            delta_abs_list: List[float] = []
            mu_abs_list: List[float] = []

            actor.eval()
            critic.eval()

            for step_c in range(rollout_chunks):
                ext_chw, wrist_chw, qpos8, priv36, grasped_now = _extract_vec_obs_and_priv(
                    raw_obs, unwrapped, device=device, image_hw=image_hw
                )
                base_chunk = _infer_base_smolvla_batch(
                    base_bundle, ext_chw, wrist_chw, qpos8, lang_tokens, lang_mask, horizon=h, device=device
                )
                with torch.no_grad():
                    delta_chunk, raw_flat, logp, _ = actor.sample_and_log_prob(
                        wrist_chw, qpos8, base_chunk, ext_chw=ext_chw
                    )
                    mu_chunk = actor.act_deterministic(wrist_chw, qpos8, base_chunk, ext_chw=ext_chw)
                    val = critic(priv36, qpos8, base_chunk)
                    ext_small = actor._prep_img(ext_chw)
                    wrist_small = actor._prep_img(wrist_chw)

                buf_ext[step_c] = ext_small
                buf_wrist[step_c] = wrist_small
                buf_qpos[step_c] = qpos8
                buf_base[step_c] = base_chunk
                buf_priv[step_c] = priv36
                buf_raw_act[step_c] = raw_flat
                buf_logp[step_c] = logp
                buf_val[step_c] = val
                delta_abs_list.append(float(delta_chunk.abs().mean().item()))
                mu_abs_list.append(float(mu_chunk.abs().mean().item()))

                exec_chunk = base_chunk + delta_chunk
                exec_chunk[:, :, 7] = exec_chunk[:, :, 7].clamp(-1.0, 1.0)

                chunk_rew = torch.zeros(num_envs, device=device)
                chunk_done = torch.zeros(num_envs, device=device)
                for k in range(h):
                    act_k = exec_chunk[:, k, :]
                    if sim_backend != "gpu":
                        act_k_env = act_k[0].detach().cpu().numpy()
                    else:
                        act_k_env = act_k
                    raw_obs, r_k, term_k, trunc_k, info_k = env.step(act_k_env)
                    r_t = torch.as_tensor(r_k, dtype=torch.float32, device=device).reshape(num_envs)
                    term_t = torch.as_tensor(term_k, dtype=torch.bool, device=device).reshape(num_envs)
                    trunc_t = torch.as_tensor(trunc_k, dtype=torch.bool, device=device).reshape(num_envs)
                    done_t = term_t | trunc_t

                    chunk_rew += r_t
                    chunk_done = torch.maximum(chunk_done, done_t.float())
                    total_env_steps += num_envs

                    ep_rewards += r_t.detach().cpu().numpy()
                    if hasattr(unwrapped, "cubeA"):
                        g_np = torch.as_tensor(unwrapped.agent.is_grasping(unwrapped.cubeA)).detach().cpu().numpy().reshape(num_envs)
                        ep_grasped |= g_np.astype(bool)

                    done_np = done_t.detach().cpu().numpy()
                    if np.any(done_np):
                        final_info = info_k.get("final_info") if isinstance(info_k, dict) else None
                        if isinstance(final_info, dict):
                            ep_info = final_info.get("episode")
                            if isinstance(ep_info, dict) and "success_once" in ep_info:
                                succ_arr = ep_info["success_once"]
                            elif "success" in final_info:
                                succ_arr = final_info["success"]
                            else:
                                succ_arr = info_k.get("success", term_t)
                        else:
                            succ_arr = info_k.get("success", term_t) if isinstance(info_k, dict) else term_t
                        succ_np = torch.as_tensor(succ_arr).detach().cpu().numpy().reshape(num_envs).astype(bool)
                        done_indices = np.where(done_np)[0]
                        for idx_e in done_indices:
                            recent_ep_rewards.append(float(ep_rewards[idx_e]))
                            recent_ep_grasp.append(1.0 if ep_grasped[idx_e] else 0.0)
                            recent_ep_succ.append(1.0 if succ_np[idx_e] else 0.0)
                            ep_rewards[idx_e] = 0.0
                            ep_grasped[idx_e] = False
                        if sim_backend != "gpu":
                            raw_obs = _reset_env()
                            break
                        elif train_seed_pool:
                            s = train_seed_pool[seed_cursor % len(train_seed_pool)]
                            seed_cursor += 1
                            done_idx_t = torch.as_tensor(done_indices, dtype=torch.long, device=device)
                            raw_obs, _ = env.reset(seed=s, options={"env_idx": done_idx_t})

                # Scale dense macro-step reward so Critic targets stay well-conditioned (O(10) not O(700))
                l2_pen = float(args.l2_coef) * (delta_chunk.pow(2).mean(dim=(1, 2)))
                buf_rew[step_c] = (chunk_rew * reward_scale) - l2_pen
                buf_done[step_c] = chunk_done

            # Bootstrap value for GAE
            ext_chw, wrist_chw, qpos8, priv36, _ = _extract_vec_obs_and_priv(
                raw_obs, unwrapped, device=device, image_hw=image_hw
            )
            base_next = _infer_base_smolvla_batch(
                base_bundle, ext_chw, wrist_chw, qpos8, lang_tokens, lang_mask, horizon=h, device=device
            )
            with torch.no_grad():
                next_val = critic(priv36, qpos8, base_next)

            advantages = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(num_envs, device=device)
            for t in reversed(range(rollout_chunks)):
                next_nonterm = 1.0 - buf_done[t]
                next_v = next_val if t == rollout_chunks - 1 else buf_val[t + 1]
                delta_td = buf_rew[t] + args.gamma * next_v * next_nonterm - buf_val[t]
                last_gae = delta_td + args.gamma * args.gae_lambda * next_nonterm * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_val

            # Flatten [T, N, ...] -> [T*N, ...]
            b_ext = buf_ext.reshape(-1, 3, args.wrist_img_size, args.wrist_img_size)
            b_wrist = buf_wrist.reshape(-1, 3, args.wrist_img_size, args.wrist_img_size)
            b_qpos = buf_qpos.reshape(-1, 8)
            b_base = buf_base.reshape(-1, h, 8)
            b_priv = buf_priv.reshape(-1, 36)
            b_raw_act = buf_raw_act.reshape(-1, h * 8)
            b_old_logp = buf_logp.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std().clamp_min(1e-6))
            b_ret = returns.reshape(-1)

            # Update Critic online RunningMeanStd before PPO epochs
            critic.update_norm(b_priv, b_qpos, b_base)

            actor.train()
            critic.train()
            n_samples = b_qpos.shape[0]
            mb_size = min(int(args.minibatch_size), n_samples)
            pg_losses: List[float] = []
            vf_losses: List[float] = []
            kl_vals: List[float] = []
            actor_gns: List[float] = []
            critic_gns: List[float] = []
            do_actor_step = update_idx > critic_warmup

            stop_actor_early = False
            for _ in range(int(args.ppo_epochs)):
                perm = torch.randperm(n_samples, device=device)
                for start in range(0, n_samples, mb_size):
                    idx = perm[start : start + mb_size]

                    # 1) Independent Critic update (never shares grad-norm clip with Actor!)
                    new_val = critic(b_priv[idx], b_qpos[idx], b_base[idx])
                    vf_loss = 0.5 * (new_val - b_ret[idx]).pow(2).mean()
                    critic_opt.zero_grad(set_to_none=True)
                    (float(args.vf_coef) * vf_loss).backward()
                    c_gn = float(nn.utils.clip_grad_norm_(critic.parameters(), 1.0).item())
                    critic_opt.step()
                    vf_losses.append(float(vf_loss.item()))
                    critic_gns.append(c_gn)

                    # 2) Independent Actor PPO update (skipped during critic warmup or if KL spikes)
                    if do_actor_step and not stop_actor_early:
                        new_logp, ent = actor.evaluate_actions(
                            b_wrist[idx], b_qpos[idx], b_base[idx], b_raw_act[idx], ext_chw=b_ext[idx]
                        )
                        log_ratio = (new_logp - b_old_logp[idx]).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        with torch.no_grad():
                            approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        kl_vals.append(approx_kl)
                        if target_kl > 0.0 and approx_kl > target_kl:
                            stop_actor_early = True
                            continue
                        surr1 = ratio * b_adv[idx]
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * b_adv[idx]
                        pg_loss = -torch.min(surr1, surr2).mean()
                        ent_loss = -float(args.ent_coef) * ent.mean()
                        actor_loss = pg_loss + ent_loss
                        actor_opt.zero_grad(set_to_none=True)
                        actor_loss.backward()
                        a_gn = float(nn.utils.clip_grad_norm_(actor.parameters(), 0.5).item())
                        actor_opt.step()
                        pg_losses.append(float(pg_loss.item()))
                        actor_gns.append(a_gn)

            elapsed = max(1e-3, time.time() - t_start)
            window = 50
            mean_rew = float(np.mean(recent_ep_rewards[-window:])) if recent_ep_rewards else float(buf_rew.mean().item() / max(reward_scale, 1e-6))
            grasp_rate = float(np.mean(recent_ep_grasp[-window:])) if recent_ep_grasp else 0.0
            succ_rate = float(np.mean(recent_ep_succ[-window:])) if recent_ep_succ else 0.0
            cur_std = float(torch.exp(actor.log_std.clamp(-4.0, 0.5)).mean().item())
            rec = {
                "update": update_idx,
                "env_steps": total_env_steps,
                "mean_ep_reward": round(mean_rew, 4),
                "grasp_rate": round(grasp_rate, 4),
                "success_rate": round(succ_rate, 4),
                "mean_delta_abs": round(float(np.mean(delta_abs_list)), 5),
                "mean_mu_abs": round(float(np.mean(mu_abs_list)), 5),
                "actor_std": round(cur_std, 4),
                "approx_kl": round(float(np.mean(kl_vals)), 5) if kl_vals else 0.0,
                "actor_grad_norm": round(float(np.mean(actor_gns)), 4) if actor_gns else 0.0,
                "critic_grad_norm": round(float(np.mean(critic_gns)), 4) if critic_gns else 0.0,
                "pg_loss": round(float(np.mean(pg_losses)), 5) if pg_losses else 0.0,
                "vf_loss": round(float(np.mean(vf_losses)), 5) if vf_losses else 0.0,
                "fps": round(total_env_steps / elapsed, 1),
            }
            history.append(rec)
            append_loss_record(rl_jsonl, rec)
            warm_tag = " [WARMUP]" if not do_actor_step else ""
            print(
                f"[residual_rl] upd={update_idx:4d} steps={total_env_steps:7d}/{args.total_env_steps} "
                f"| rew={mean_rew:6.1f} | grasp={grasp_rate*100:5.1f}% | succ={succ_rate*100:5.1f}% "
                f"| |mu|={rec['mean_mu_abs']:.4f} |da|={rec['mean_delta_abs']:.4f} std={cur_std:.2f} "
                f"| vf={rec['vf_loss']:.2f} kl={rec['approx_kl']:.4f} a_gn={rec['actor_grad_norm']:.2f} "
                f"| fps={rec['fps']:.1f}{warm_tag}",
                flush=True,
            )

            need_save = (update_idx % int(args.save_interval_updates) == 0) or (total_env_steps >= args.total_env_steps)
            need_eval = (args.eval_interval_updates > 0 and update_idx % int(args.eval_interval_updates) == 0)
            if need_save or need_eval:
                ckpt_path = ckpt_root / f"step_{total_env_steps:07d}.pt"
                save_residual_checkpoint(ckpt_path, actor=actor, critic=critic, meta=meta_dict)
                update_symlink(ckpt_root / "latest.pt", ckpt_path)

                score_for_best = succ_rate * 100.0 + mean_rew * 0.01
                if need_eval:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    for etype, seed_str, split_name in (
                        ("id", args.id_eval_seeds, "train"),
                        ("ood", args.ood_eval_seeds, "eval"),
                    ):
                        if not seed_str:
                            continue
                        ev_seeds = parse_seed_spec(seeds=seed_str)
                        ev = _run_subprocess_residual_eval(
                            eval_type=etype,
                            task_id=task_id,
                            base_ckpt_dir=args.base_checkpoint,
                            residual_ckpt=ckpt_path,
                            eval_out=eval_root / etype,
                            env_steps=total_env_steps,
                            seeds=ev_seeds,
                            split=split_name,
                            action_horizon_exec=h,
                            use_value_state=not args.no_value_state,
                            value_token=args.value_token,
                            save_video=bool(args.save_eval_video),
                            sim_backend="maniskill",
                            traj_root=args.traj_root,
                        )
                        eval_history.append(ev)
                        (metrics_dir / "eval_history.json").write_text(
                            json.dumps(eval_history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                        )
                        print(f"[residual_rl] {etype.upper()} Eval @steps={total_env_steps}: sr={ev.get('success_rate')}", flush=True)
                        if etype == "ood" and float(ev.get("success_rate", -1)) >= 0:
                            score_for_best = float(ev["success_rate"]) * 1000.0 + mean_rew * 0.01

                if score_for_best >= best_score:
                    best_score = score_for_best
                    update_symlink(ckpt_root / "best.pt", ckpt_path)

                render_rl_curve(
                    history=history,
                    output_png=rl_png,
                    title=f"Residual RL ({task_id})",
                    eval_history=eval_history,
                )
    finally:
        env.close()

    render_rl_curve(history=history, output_png=rl_png, title=f"Residual RL ({task_id})", eval_history=eval_history)
    return {
        "final_env_steps": total_env_steps,
        "updates": update_idx,
        "final_mean_ep_reward": history[-1]["mean_ep_reward"] if history else None,
        "final_grasp_rate": history[-1]["grasp_rate"] if history else None,
        "final_success_rate": history[-1]["success_rate"] if history else None,
        "rl_curve": str(rl_png),
        "rl_history": str(rl_jsonl),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a chunk-level pure-visual Residual RL policy (Asymmetric PPO) on top of frozen SmolVLA."
    )
    p.add_argument("--config", default=None, help="Optional YAML config file (reads `residual_rl:` section)")
    p.add_argument("--traj-root", default=None, help="Path to TRAJ repository root")
    p.add_argument("--task", default="StackCube-v1")
    p.add_argument("--base-checkpoint", required=False, default=None, help="Frozen SmolVLA checkpoint directory")
    p.add_argument("--output-root", default=str(TOOLS_DIR / "runs"))
    p.add_argument("--tag", default=None)

    # Residual policy hyperparameters
    p.add_argument("--action-horizon-exec", type=int, default=8, help="Chunk horizon H executed per macro-step")
    p.add_argument("--arm-scale", type=float, default=0.10, help="Max arm joint residual amplitude (rad)")
    p.add_argument("--grip-scale", type=float, default=0.80, help="Max gripper residual amplitude")
    p.add_argument("--wrist-img-size", type=int, default=64, help="Wrist image resize for lightweight CNN")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--init-std", type=float, default=0.25, help="Initial normalized exploration std")
    p.add_argument("--no-value-state", action="store_true")
    p.add_argument("--value-token", type=float, default=1.0)

    # PPO & ManiSkill vectorized env settings
    p.add_argument("--num-envs", type=int, default=16, help="Vectorized GPU ManiSkill3 environments")
    p.add_argument("--sim-backend", default="auto", choices=["auto", "gpu", "cpu"])
    p.add_argument("--seeds", default=None, help="Optional fixed training seeds (omitted -> random seeds)")
    p.add_argument("--seed-range", default=None, help="Optional fixed training seed range 'start:end'")
    p.add_argument("--total-env-steps", type=int, default=200000, help="Total environment interaction steps")
    p.add_argument("--rollout-chunks", type=int, default=32, help="Macro-steps collected per env before each PPO update")
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=128)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--l2-coef", type=float, default=0.01, help="Residual L2 penalty weight")
    p.add_argument("--reward-scale", type=float, default=0.1, help="Scale factor applied to macro-step dense reward")
    p.add_argument("--critic-warmup-updates", type=int, default=3, help="Initial updates training Critic only before Actor steps")
    p.add_argument("--target-kl", type=float, default=0.05, help="Early-stop PPO epochs when approx_kl exceeds this threshold")
    p.add_argument("--seed", type=int, default=42)

    # Checkpointing & periodic eval
    p.add_argument("--save-interval-updates", type=int, default=10)
    p.add_argument("--eval-interval-updates", type=int, default=20, help="0 disables periodic subprocess eval")
    p.add_argument("--id-eval-seeds", default="3001-3010")
    p.add_argument("--ood-eval-seeds", default="5000-5019")
    p.add_argument("--save-eval-video", action="store_true")
    p.add_argument("--mock-rl", action="store_true", help="GPU-free smoke test verifying RL layout and plots")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = apply_config_defaults(parser, argv, section="residual_rl")
    ensure_traj_on_path(args.traj_root)
    from traj.envs.maniskill_env import canonical_task_id

    if not args.mock_rl and not args.base_checkpoint:
        raise ValueError("--base-checkpoint is required unless --mock-rl is set.")

    task_id = canonical_task_id(args.task)
    tag = f"residual_rl_{args.tag}" if args.tag else "residual_rl"
    run_dir = make_timestamped_dir(args.output_root, task_id=task_id, tag=tag)
    ckpt_root = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"
    eval_root = run_dir / "evals"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with tee_stdout_to_file(run_dir / "train.log"):
        save_run_config(
            run_dir,
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "run_dir": str(run_dir),
                "task_id": task_id,
                "args": vars(args),
            },
        )
        print(f"[residual_rl] Run directory: {run_dir}", flush=True)
        if args.mock_rl:
            summary = _run_mock_rl_loop(args, run_dir, ckpt_root, metrics_dir, task_id)
        else:
            summary = _run_ppo_residual_rl(args, run_dir, ckpt_root, metrics_dir, eval_root, task_id)
        (metrics_dir / "rl_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[residual_rl] Done! Artifacts saved under: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
