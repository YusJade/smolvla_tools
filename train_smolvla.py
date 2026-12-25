#!/usr/bin/env python3
"""SmolVLA training script on ManiSkill with timestamped run artifacts.

Organizes every training run under:
  <output_root>/<YYYYMMDD_HHMMSS>_<task>[_<tag>]/
    ├── config.yaml                 # Complete resolved config (dataset + model + optimizer + eval)
    ├── config.json                 # JSON mirror of config.yaml
    ├── train.log                   # Full stdout/stderr log
    ├── dataset/                    # (When generated inline via --seeds / --seed-range)
    ├── checkpoints/
    │   ├── step_001000/            # EMA weights + smolvla_norm_stats.json
    │   ├── latest -> step_XXXXXX
    │   └── best   -> step_XXXXXX
    ├── metrics/
    │   ├── loss_history.jsonl      # Per-step loss, lr, sec/step, peak_vram_gib
    │   ├── loss_curve.png          # Raw loss + moving average + LR (+ eval curve if enabled)
    │   └── eval_history.json       # Periodic eval results (when --eval-interval > 0)
    └── evals/                      # Subprocess eval videos & summaries (when --eval-interval > 0)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smolvla_tools.collect_dataset import collect_smolvla_dataset
from smolvla_tools.common import (
    TOOLS_DIR,
    apply_config_defaults,
    build_dataset_dir_name,
    ensure_traj_on_path,
    find_superset_dataset,
    infer_dataset_seeds,
    make_timestamped_dir,
    parse_seed_spec,
    resolve_state_representation,
    save_run_config,
    tee_stdout_to_file,
    update_symlink,
)
from smolvla_tools.plotting import append_loss_record, render_loss_curve


class EMAModel:
    """Exponential Moving Average tracker for trainable PyTorch parameters."""

    def __init__(self, model: Any, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, Any] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone().float()

    def update(self, model: Any) -> None:
        if self.decay <= 0.0:
            return
        d = self.decay
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=1.0 - d)

    def apply_to(self, model: Any) -> Dict[str, Any]:
        backup: Dict[str, Any] = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))
        return backup

    def restore(self, model: Any, backup: Dict[str, Any]) -> None:
        for name, param in model.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])


class SmolVLAShardDataset:
    """PyTorch-compatible Dataset reading LeRobot v2 (`--schema smolvla`) shards.

    Supports zero-copy seed subsetting (`allowed_seeds`) with automatic `stats` recomputation
    so narrowing a seed range directly reuses an existing superset dataset without re-collecting.
    """

    def __init__(
        self,
        dataset_dir: Path | str,
        chunk_size: int = 50,
        allowed_seeds: Optional[Sequence[int]] = None,
        max_trajs_per_seed: Optional[int] = None,
    ) -> None:
        self.root = Path(dataset_dir)
        self.chunk_size = max(1, int(chunk_size))
        self.info = json.loads((self.root / "meta" / "info.json").read_text(encoding="utf-8"))
        self.stats = json.loads((self.root / "meta" / "stats.json").read_text(encoding="utf-8"))
        self.episodes_meta: List[Dict[str, Any]] = []
        with open(self.root / "meta" / "episodes.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.episodes_meta.append(json.loads(line))

        all_shards = sorted((self.root / "data" / "chunk-000").glob("episode_*.*"))
        if not all_shards:
            raise ValueError(f"No episode shard files found under {self.root / 'data' / 'chunk-000'}.")

        allowed_set = {int(s) for s in allowed_seeds} if allowed_seeds is not None else None
        per_seed_counts: Dict[int, int] = {}
        selected_indices: List[int] = []
        selected_seeds: List[int] = []
        seen_seeds = set()

        for ep_i, sp in enumerate(all_shards):
            ep_seed = int(self.episodes_meta[ep_i].get("seed", -1)) if ep_i < len(self.episodes_meta) else -1
            if allowed_set is not None:
                if ep_seed not in allowed_set:
                    continue
                if max_trajs_per_seed is not None and int(max_trajs_per_seed) > 0:
                    if per_seed_counts.get(ep_seed, 0) >= int(max_trajs_per_seed):
                        continue
            selected_indices.append(ep_i)
            if ep_seed >= 0:
                per_seed_counts[ep_seed] = per_seed_counts.get(ep_seed, 0) + 1
                if ep_seed not in seen_seeds:
                    seen_seeds.add(ep_seed)
                    selected_seeds.append(ep_seed)

        if not selected_indices:
            raise ValueError(
                f"No episodes matched allowed_seeds filter under {self.root} "
                f"(total shards={len(all_shards)}, requested_seeds={len(allowed_set or [])})."
            )

        self.shard_files = [all_shards[i] for i in selected_indices]
        self.selected_seeds = selected_seeds
        self._episodes: List[Dict[str, Any]] = []
        self._index_map: List[Tuple[int, int]] = []
        for local_i, orig_ep_i in enumerate(selected_indices):
            ep_data = self._load_shard(all_shards[orig_ep_i], orig_ep_i)
            self._episodes.append(ep_data)
            n = int(ep_data["state"].shape[0])
            for t in range(n):
                self._index_map.append((local_i, t))

        # Recompute normalization stats strictly on the selected subset when filtered
        if allowed_set is not None and len(selected_indices) < len(all_shards):
            self.stats = self._recompute_subset_stats(self._episodes, self.stats)

        # Ensure stats carries _meta (control_mode, state_representation, state_dim, action_dim)
        state_dim = len(self.stats["observation.state"]["mean"])
        action_dim = len(self.stats["action"]["mean"])
        meta = dict(self.stats.get("_meta") or {})
        meta.setdefault(
            "control_mode",
            str(self.info.get("control_mode") or ("pd_ee_delta_pose" if action_dim == 7 else "pd_joint_pos")),
        )
        meta.setdefault(
            "state_representation",
            str(self.info.get("state_representation") or ("ee_rot6d" if state_dim in (10, 11) else "qpos")),
        )
        meta["state_dim"] = state_dim
        meta["action_dim"] = action_dim
        self.stats["_meta"] = meta
        self.control_mode: str = meta["control_mode"]
        self.state_representation: str = meta["state_representation"]
        self.state_dim: int = state_dim
        self.action_dim: int = action_dim

    @staticmethod
    def _recompute_subset_stats(episodes: Sequence[Dict[str, Any]], base_stats: Dict[str, Any]) -> Dict[str, Any]:
        states = np.concatenate([ep["state"] for ep in episodes], axis=0).astype(np.float64)
        actions = np.concatenate([ep["action"] for ep in episodes], axis=0).astype(np.float64)

        def _calc(arr: np.ndarray) -> Dict[str, List[float]]:
            return {
                "mean": np.mean(arr, axis=0).tolist(),
                "std": np.maximum(np.std(arr, axis=0), 1e-6).tolist(),
                "min": np.min(arr, axis=0).tolist(),
                "max": np.max(arr, axis=0).tolist(),
                "q01": np.quantile(arr, 0.01, axis=0).tolist(),
                "q99": np.quantile(arr, 0.99, axis=0).tolist(),
            }

        out = dict(base_stats)
        out["observation.state"] = _calc(states)
        out["action"] = _calc(actions)
        return out

    def _load_shard(self, path: Path, ep_i: int) -> Dict[str, Any]:
        task_str = (
            self.episodes_meta[ep_i]["tasks"][0]
            if ep_i < len(self.episodes_meta) and self.episodes_meta[ep_i].get("tasks")
            else "Complete the manipulation task."
        )
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq  # type: ignore

            tbl = pq.read_table(path).to_pydict()
            return {
                "format": "parquet",
                "ext": tbl["observation.images.exterior"],
                "wrist": tbl["observation.images.wrist"],
                "state": np.asarray(tbl["observation.state"], dtype=np.float32),
                "action": np.asarray(tbl["action"], dtype=np.float32),
                "task": tbl["task"][0] if tbl.get("task") else task_str,
            }
        npz = np.load(path)
        return {
            "format": "npz",
            "ext": np.asarray(npz["exterior_image_1_left"], dtype=np.uint8),
            "wrist": np.asarray(npz["wrist_image_left"], dtype=np.uint8),
            "state": np.asarray(npz["state"], dtype=np.float32),
            "action": np.asarray(npz["actions"], dtype=np.float32),
            "task": task_str,
        }

    @staticmethod
    def _decode_img(entry: Any) -> np.ndarray:
        if isinstance(entry, dict) and "bytes" in entry:
            from PIL import Image

            arr = np.asarray(Image.open(io.BytesIO(entry["bytes"])).convert("RGB"), dtype=np.uint8)
        else:
            arr = np.asarray(entry, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = np.transpose(arr, (2, 0, 1))
        return (arr.astype(np.float32) / 255.0).clip(0.0, 1.0)

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_i, t = self._index_map[idx]
        ep = self._episodes[ep_i]
        n = int(ep["state"].shape[0])
        end_t = min(n, t + self.chunk_size)
        valid_act = ep["action"][t:end_t]
        pad_len = self.chunk_size - int(valid_act.shape[0])
        if pad_len > 0:
            pad_act = np.repeat(valid_act[-1:], pad_len, axis=0)
            act_chunk = np.concatenate([valid_act, pad_act], axis=0)
            is_pad = np.concatenate(
                [np.zeros(valid_act.shape[0], dtype=np.bool_), np.ones(pad_len, dtype=np.bool_)]
            )
        else:
            act_chunk = valid_act
            is_pad = np.zeros(self.chunk_size, dtype=np.bool_)

        return {
            "observation.images.exterior": self._decode_img(ep["ext"][t]),
            "observation.images.wrist": self._decode_img(ep["wrist"][t]),
            "observation.state": ep["state"][t].copy(),
            "action": act_chunk.astype(np.float32),
            "action_is_pad": is_pad,
            "task": ep["task"],
        }


def _import_smolvla() -> Tuple[Any, Any]:
    for base in ("lerobot.policies.smolvla", "lerobot.common.policies.smolvla"):
        try:
            m_cfg = __import__(f"{base}.configuration_smolvla", fromlist=["SmolVLAConfig"])
            m_pol = __import__(f"{base}.modeling_smolvla", fromlist=["SmolVLAPolicy"])
            return getattr(m_cfg, "SmolVLAConfig"), getattr(m_pol, "SmolVLAPolicy")
        except ImportError:
            continue
    raise ImportError("SmolVLA not found. Install with `pip install 'lerobot[smolvla]'`.")


def _apply_optional_vlm_lora(policy: Any, lora_r: int, lora_alpha: int) -> int:
    """Attach PEFT LoRA adapters in-place to SmolVLM2 text_model without breaking `get_vlm_model()`."""
    from peft import LoraConfig, inject_adapter_in_model  # type: ignore

    vlm_with_expert = getattr(getattr(policy, "model", policy), "vlm_with_expert", None)
    if vlm_with_expert is None:
        raise RuntimeError("Could not locate `model.vlm_with_expert` to attach VLM LoRA.")
    vlm_model = vlm_with_expert.get_vlm_model() if hasattr(vlm_with_expert, "get_vlm_model") else None
    text_model = getattr(vlm_model, "text_model", None) if vlm_model is not None else None
    if text_model is None:
        raise RuntimeError("Could not locate `model.vlm_with_expert.get_vlm_model().text_model` for VLM LoRA.")

    if hasattr(text_model, "gradient_checkpointing_enable"):
        text_model.gradient_checkpointing_enable()

    # Keep all base VLM params frozen, then inject LoRA layers in-place on text_model attention projections.
    for p in vlm_with_expert.vlm.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    inject_adapter_in_model(lora_cfg, text_model)

    # Ensure only LoRA adapter weights inside VLM are trainable, and allow text_model train mode
    # while keeping vision_model frozen in eval mode.
    vlm_with_expert.train_expert_only = False
    lora_trainable = 0
    for name, p in text_model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
            lora_trainable += p.numel()
        else:
            p.requires_grad = False
    return lora_trainable


def _save_policy_checkpoint(policy: Any, ckpt_dir: Path, has_vlm_lora: bool) -> None:
    """Save standard SmolVLAPolicy weights (merging & temporarily unloading in-place LoRA if active)."""
    if not has_vlm_lora:
        policy.save_pretrained(ckpt_dir)
        return

    from peft.tuners.lora import LoraLayer  # type: ignore

    vlm_with_expert = policy.model.vlm_with_expert
    text_model = vlm_with_expert.get_vlm_model().text_model

    swapped: List[Tuple[Any, str, Any]] = []
    try:
        for parent in text_model.modules():
            for child_name, child in list(parent.named_children()):
                if isinstance(child, LoraLayer):
                    child.merge()
                    base_layer = child.get_base_layer()
                    setattr(parent, child_name, base_layer)
                    swapped.append((parent, child_name, child))
        policy.save_pretrained(ckpt_dir)
    finally:
        for parent, child_name, lora_mod in reversed(swapped):
            setattr(parent, child_name, lora_mod)
            lora_mod.unmerge()


def _resolve_eval_specs(
    args: argparse.Namespace,
    dataset_dir: Path,
    inline_seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build normalized ID and OOD periodic evaluation specs from CLI + YAML args."""
    # OOD eval: support both new --ood-eval-* and backward-compatible --eval-* flags
    ood_interval = int(args.ood_eval_interval if args.ood_eval_interval is not None else args.eval_interval)
    ood_enabled = bool(args.ood_eval_enabled) if args.ood_eval_enabled is not None else (ood_interval > 0)
    ood_seeds_str = args.ood_eval_seeds or args.eval_seeds
    ood_range_str = args.ood_eval_seed_range or args.eval_seed_range
    ood_save_video = bool(args.ood_eval_save_video or args.save_eval_video)
    ood_perturb = bool(args.ood_eval_inject_perturbation)
    ood_seeds: List[int] = []
    if ood_enabled and ood_interval > 0:
        ood_seeds = parse_seed_spec(
            seeds=ood_seeds_str,
            seed_range=ood_range_str,
            default_seeds=list(range(5000, 5010)),
        )
        if args.ood_eval_max_episodes and args.ood_eval_max_episodes > 0:
            ood_seeds = ood_seeds[: int(args.ood_eval_max_episodes)]

    # ID eval: auto-infer from training dataset seeds when seeds/seed_range are omitted
    id_interval = int(args.id_eval_interval or 0)
    id_enabled = bool(args.id_eval_enabled) if args.id_eval_enabled is not None else (id_interval > 0)
    id_seeds: List[int] = []
    id_seed_source = "disabled"
    if id_enabled and id_interval > 0:
        if args.id_eval_seeds or args.id_eval_seed_range:
            id_seeds = parse_seed_spec(seeds=args.id_eval_seeds, seed_range=args.id_eval_seed_range)
            if args.id_eval_max_episodes and args.id_eval_max_episodes > 0:
                id_seeds = id_seeds[: int(args.id_eval_max_episodes)]
            id_seed_source = "explicit_config"
        elif inline_seeds:
            limit = int(args.id_eval_max_episodes or 10)
            id_seeds = [int(s) for s in inline_seeds[:limit]]
            id_seed_source = "inline_train_seeds"
        else:
            id_seeds = infer_dataset_seeds(dataset_dir, max_episodes=int(args.id_eval_max_episodes or 10))
            id_seed_source = "dataset_metadata"
        if not id_seeds:
            raise ValueError(
                "ID eval is enabled, but no seeds could be inferred from dataset metadata. "
                "Provide train.id_eval.seeds or train.id_eval.seed_range explicitly."
            )

    return {
        "id": {
            "enabled": bool(id_enabled and id_interval > 0),
            "interval": id_interval,
            "seeds": id_seeds,
            "seed_source": id_seed_source,
            "split": args.split,
            "allow_any_seed": True if args.allow_any_seed else False,
            "save_video": bool(args.id_eval_save_video),
            "inject_perturbation": bool(args.id_eval_inject_perturbation),
        },
        "ood": {
            "enabled": bool(ood_enabled and ood_interval > 0),
            "interval": ood_interval,
            "seeds": ood_seeds,
            "seed_source": "explicit_or_default_ood" if (ood_enabled and ood_interval > 0) else "disabled",
            "split": "eval",
            "allow_any_seed": bool(args.allow_any_seed),
            "save_video": ood_save_video,
            "inject_perturbation": ood_perturb,
        },
    }


def _select_best_metric_mode(best_metric: str, eval_specs: Dict[str, Dict[str, Any]]) -> str:
    mode = str(best_metric).strip().lower()
    if mode != "auto":
        return mode
    if eval_specs["ood"]["enabled"]:
        return "ood"
    if eval_specs["id"]["enabled"]:
        return "id"
    return "loss"


def _run_subprocess_eval(
    eval_type: str,
    task_id: str,
    ckpt_dir: Optional[Path],
    eval_out: Path,
    step: int,
    seeds: Sequence[int],
    split: str,
    allow_any_seed: bool,
    use_value_state: bool,
    value_token: float,
    action_horizon_exec: int,
    sim_backend: str,
    save_eval_video: bool,
    inject_perturbation: bool,
    traj_root: Optional[str],
    policy_backend: str = "smolvla",
    control_mode: str = "auto",
) -> Dict[str, Any]:
    """Run periodic ID or OOD eval via `smolvla_tools/eval_smolvla.py` in a clean subprocess."""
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
        f"{eval_type}_step_{step:06d}",
        "--action-horizon-exec",
        str(action_horizon_exec),
        "--value-token",
        str(value_token),
        "--sim-backend",
        sim_backend,
        "--control-mode",
        str(control_mode or "auto"),
    ]
    if ckpt_dir is not None and policy_backend == "smolvla":
        cmd.extend(["--checkpoint-dir", str(ckpt_dir)])
    if allow_any_seed:
        cmd.append("--allow-any-seed")
    if not use_value_state:
        cmd.append("--no-value-state")
    if not save_eval_video:
        cmd.append("--no-video")
    if inject_perturbation:
        cmd.append("--inject-perturbation")
    if traj_root:
        cmd.extend(["--traj-root", traj_root])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {
            "eval_type": eval_type,
            "step": step,
            "error": proc.stderr[-500:],
            "success_rate": -1.0,
        }

    candidates = sorted(eval_out.glob(f"*{eval_type}_step_{step:06d}*/eval_summary.json"))
    if candidates:
        summary = json.loads(candidates[-1].read_text(encoding="utf-8"))
    else:
        summary = {"success_rate": -1.0}
    summary["eval_type"] = eval_type
    summary["step"] = step
    return summary


def _run_periodic_evals_for_step(
    step: int,
    ckpt_dir: Path,
    eval_specs: Dict[str, Dict[str, Any]],
    eval_root: Path,
    metrics_dir: Path,
    eval_history: List[Dict[str, Any]],
    args: argparse.Namespace,
    task_id: str,
    policy_backend: str = "smolvla",
    control_mode: str = "auto",
) -> Dict[str, float]:
    """Run any due ID / OOD evals at `step`, append to `eval_history.json`, and return scores."""
    scores: Dict[str, float] = {}
    for eval_type in ("id", "ood"):
        spec = eval_specs[eval_type]
        if not spec["enabled"] or spec["interval"] <= 0:
            continue
        if step % int(spec["interval"]) != 0:
            continue
        ev = _run_subprocess_eval(
            eval_type=eval_type,
            task_id=task_id,
            ckpt_dir=ckpt_dir,
            eval_out=eval_root / eval_type,
            step=step,
            seeds=spec["seeds"],
            split=spec["split"],
            allow_any_seed=spec["allow_any_seed"],
            use_value_state=not args.no_value_state,
            value_token=args.fixed_value_token,
            action_horizon_exec=args.action_horizon_exec,
            sim_backend=args.sim_backend,
            save_eval_video=spec["save_video"],
            inject_perturbation=spec["inject_perturbation"],
            traj_root=args.traj_root,
            policy_backend=policy_backend,
            control_mode=control_mode,
        )
        eval_history.append(ev)
        (metrics_dir / "eval_history.json").write_text(
            json.dumps(eval_history, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        sr = float(ev.get("success_rate", -1.0))
        scores[eval_type] = sr
        print(
            f"[train] {eval_type.upper()} Eval @step {step} ({len(spec['seeds'])} seeds): "
            f"success_rate={sr:.3f}",
            flush=True,
        )
    return scores


def _run_mock_training_loop(
    args: argparse.Namespace,
    ds: SmolVLAShardDataset,
    run_dir: Path,
    ckpt_root: Path,
    metrics_dir: Path,
    eval_root: Path,
    eval_specs: Dict[str, Dict[str, Any]],
    best_metric_mode: str,
    task_id: str,
) -> Dict[str, Any]:
    """GPU/torch-free smoke-test loop verifying dataset loading, ckpt layout, JSONL, ID/OOD eval, and loss curve."""
    rng = np.random.default_rng(args.seed)
    loss_jsonl = metrics_dir / "loss_history.jsonl"
    loss_png = metrics_dir / "loss_curve.png"
    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    best_loss = float("inf")
    best_scores: Dict[str, float] = {"id": -1.0, "ood": -1.0}
    t_start = time.time()
    n_items = len(ds)
    for step in range(1, args.steps + 1):
        sample = ds[int((step - 1) % n_items)]
        _ = sample["observation.images.exterior"].shape
        _ = sample["action"].shape

        if step < args.warmup_steps:
            lr_mult = float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        lr_val = args.lr * lr_mult
        loss_val = float(0.85 * math.exp(-step / max(5.0, args.steps * 0.35)) + 0.08 + rng.normal(0.0, 0.015))
        loss_val = max(0.01, loss_val)

        elapsed = time.time() - t_start
        rec = {
            "step": step,
            "loss": round(loss_val, 6),
            "lr": lr_val,
            "sec_per_step": round(elapsed / step, 4),
            "peak_vram_gib": 0.0,
            "elapsed_s": round(elapsed, 3),
        }
        history.append(rec)
        append_loss_record(loss_jsonl, rec)

        if step == 1 or step % max(1, args.log_interval) == 0 or step == args.steps:
            print(
                f"[mock-train] Step {step:5d}/{args.steps} | loss={loss_val:.5f} | lr={lr_val:.2e}",
                flush=True,
            )

        need_save = (step % args.save_interval == 0) or (step == args.steps)
        need_eval = any(
            spec["enabled"] and spec["interval"] > 0 and (step % int(spec["interval"]) == 0)
            for spec in eval_specs.values()
        )
        if need_save or need_eval:
            ckpt_dir = ckpt_root / f"step_{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "mock_checkpoint.json").write_text(
                json.dumps({"step": step, "loss": loss_val, "mock": True}, indent=2) + "\n",
                encoding="utf-8",
            )
            (ckpt_dir / "smolvla_norm_stats.json").write_text(
                json.dumps(ds.stats, indent=2) + "\n",
                encoding="utf-8",
            )
            update_symlink(ckpt_root / "latest", ckpt_dir)

            scores = _run_periodic_evals_for_step(
                step=step,
                ckpt_dir=ckpt_dir,
                eval_specs=eval_specs,
                eval_root=eval_root,
                metrics_dir=metrics_dir,
                eval_history=eval_history,
                args=args,
                task_id=task_id,
                policy_backend="scripted",
                control_mode=ds.control_mode,
            )
            for k, v in scores.items():
                if v >= best_scores[k] and v >= 0.0:
                    best_scores[k] = v
                    if best_metric_mode == k:
                        update_symlink(ckpt_root / "best", ckpt_dir)
            if best_metric_mode == "loss" and loss_val < best_loss:
                best_loss = loss_val
                update_symlink(ckpt_root / "best", ckpt_dir)

            render_loss_curve(
                history=history,
                output_png=loss_png,
                title=f"SmolVLA Training ({task_id}) [mock]",
                smooth_window=args.smooth_window,
                eval_history=eval_history,
            )

    return {
        "final_step": args.steps,
        "final_loss": history[-1]["loss"] if history else None,
        "best_metric_mode": best_metric_mode,
        "best_loss": best_loss if best_loss < float("inf") else None,
        "best_id_success_rate": best_scores["id"] if best_scores["id"] >= 0.0 else None,
        "best_ood_success_rate": best_scores["ood"] if best_scores["ood"] >= 0.0 else None,
        "loss_curve": str(loss_png),
        "loss_history": str(loss_jsonl),
    }


def _run_torch_training_loop(
    args: argparse.Namespace,
    ds: SmolVLAShardDataset,
    run_dir: Path,
    ckpt_root: Path,
    metrics_dir: Path,
    eval_root: Path,
    eval_specs: Dict[str, Dict[str, Any]],
    best_metric_mode: str,
    task_id: str,
) -> Dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=len(ds) >= args.batch_size,
    )

    SmolVLAConfig, SmolVLAPolicy = _import_smolvla()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.utils import dataset_to_policy_features

    load_path = args.init_from or args.pretrained
    config = PreTrainedConfig.from_pretrained(load_path)
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLAConfig at {load_path}, got {type(config)}")

    vlm_dir = os.environ.get("SMOLVLM2_MODEL_DIR")
    if vlm_dir and os.path.isdir(vlm_dir) and hasattr(config, "vlm_model_name"):
        config.vlm_model_name = vlm_dir

    if args.unfreeze_vlm and args.use_vlm_lora:
        raise ValueError(
            "Cannot enable both --unfreeze-vlm (full VLM fine-tuning) and --use-vlm-lora (LoRA) at the same time."
        )

    policy_features = dataset_to_policy_features(ds.info["features"])
    config.input_features = {k: v for k, v in policy_features.items() if k != "action"}
    config.output_features = {k: v for k, v in policy_features.items() if k == "action"}
    config.chunk_size = int(args.chunk_size)
    config.n_action_steps = min(int(getattr(config, "n_action_steps", args.chunk_size)), int(args.chunk_size))
    config.freeze_vision_encoder = not bool(args.unfreeze_vision_encoder)
    # Keep VLM frozen by default; --unfreeze-vlm unfreezes VLM text_model+connector,
    # while --use-vlm-lora keeps base VLM frozen and injects LoRA adapters on text_model.
    config.train_expert_only = not bool(args.unfreeze_vlm)
    if hasattr(config, "device"):
        config.device = device

    policy = SmolVLAPolicy.from_pretrained(load_path, config=config)
    try:
        tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    except Exception:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.vlm_model_name)

    max_lang_len = int(getattr(config, "tokenizer_max_length", 48) or 48)
    lang_padding = str(getattr(config, "pad_language_to", "max_length") or "max_length")

    state_stats = ds.stats["observation.state"]
    action_stats = ds.stats["action"]
    mean_s = torch.tensor(state_stats["mean"], dtype=torch.float32, device=device)
    std_s = torch.tensor(state_stats["std"], dtype=torch.float32, device=device).clamp_min(1e-6)
    mean_a = torch.tensor(action_stats["mean"], dtype=torch.float32, device=device)
    std_a = torch.tensor(action_stats["std"], dtype=torch.float32, device=device).clamp_min(1e-6)

    def _normalize_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        batch["observation.state"] = (batch["observation.state"] - mean_s) / std_s
        batch["action"] = (batch["action"] - mean_a) / std_a
        tasks = batch.get("task", [])
        if isinstance(tasks, str):
            tasks = [tasks]
        tasks = [t if str(t).endswith("\n") else f"{t}\n" for t in tasks]
        tok = tokenizer(
            tasks,
            max_length=max_lang_len,
            truncation=True,
            padding=lang_padding,
            padding_side="right",
            return_tensors="pt",
        )
        batch["observation.language.tokens"] = tok["input_ids"].to(device)
        batch["observation.language.attention_mask"] = tok["attention_mask"].to(device).to(torch.bool)
        if "action_is_pad" in batch:
            batch["actions_id_pad"] = batch["action_is_pad"].to(device)
            batch["pad.time.action"] = batch["action_is_pad"].to(device)
        return batch

    if args.use_vlm_lora:
        lora_params = _apply_optional_vlm_lora(policy, args.lora_r, args.lora_alpha)
        print(f"[train] Attached VLM LoRA: {lora_params:,} trainable params", flush=True)
    elif args.unfreeze_vlm or args.unfreeze_vision_encoder:
        vlm_with_expert = getattr(getattr(policy, "model", policy), "vlm_with_expert", None)
        vlm_model = vlm_with_expert.get_vlm_model() if vlm_with_expert is not None and hasattr(vlm_with_expert, "get_vlm_model") else None
        text_model = getattr(vlm_model, "text_model", None) if vlm_model is not None else None
        if args.unfreeze_vlm and text_model is not None and hasattr(text_model, "gradient_checkpointing_enable"):
            text_model.gradient_checkpointing_enable()
        vlm_trainable = (
            sum(p.numel() for p in vlm_with_expert.vlm.parameters() if p.requires_grad)
            if vlm_with_expert is not None
            else 0
        )
        print(
            f"[train] Unfrozen VLM mode: unfreeze_vlm={bool(args.unfreeze_vlm)}, "
            f"unfreeze_vision_encoder={bool(args.unfreeze_vision_encoder)}, "
            f"vlm_trainable={vlm_trainable:,} params",
            flush=True,
        )

    policy.to(device)
    policy.train()

    trainable = [p for p in policy.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in policy.parameters())
    train_params = sum(p.numel() for p in trainable)
    print(
        f"[train] task={task_id} device={device} bf16={use_bf16} "
        f"total={total_params:,} trainable={train_params:,} samples={len(ds)}",
        flush=True,
    )

    if args.vlm_lr is not None and (args.unfreeze_vlm or args.unfreeze_vision_encoder or args.use_vlm_lora):
        vlm_params: List[Any] = []
        other_params: List[Any] = []
        for name, p in policy.named_parameters():
            if not p.requires_grad:
                continue
            if "vlm_with_expert.vlm" in name:
                vlm_params.append(p)
            else:
                other_params.append(p)
        param_groups = [
            {"params": other_params, "lr": float(args.lr)},
            {"params": vlm_params, "lr": float(args.vlm_lr)},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=float(args.lr), weight_decay=args.weight_decay)
        print(
            f"[train] Using differential LR: expert_lr={args.lr:.2e} ({sum(p.numel() for p in other_params):,} params), "
            f"vlm_lr={args.vlm_lr:.2e} ({sum(p.numel() for p in vlm_params):,} params)",
            flush=True,
        )
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    ema = EMAModel(policy, decay=args.ema_decay) if args.ema_decay > 0 else None

    def _lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    loss_jsonl = metrics_dir / "loss_history.jsonl"
    loss_png = metrics_dir / "loss_curve.png"
    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    best_scores: Dict[str, float] = {"id": -1.0, "ood": -1.0}
    best_loss = float("inf")
    data_iter = iter(loader)
    t_start = time.time()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.to(device, non_blocking=True)
            batch = _normalize_batch(batch)
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else torch.enable_grad()
            with ctx:
                out = policy.forward(batch)
                loss = out[0] if isinstance(out, tuple) else (out["loss"] if isinstance(out, dict) else out)
                loss = loss / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip_norm)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(policy)

        elapsed = time.time() - t_start
        vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
        cur_lr = float(scheduler.get_last_lr()[0])
        rec = {
            "step": step,
            "loss": round(step_loss, 6),
            "lr": cur_lr,
            "sec_per_step": round(elapsed / step, 4),
            "peak_vram_gib": round(vram_gb, 3),
            "elapsed_s": round(elapsed, 2),
        }
        history.append(rec)
        append_loss_record(loss_jsonl, rec)

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            print(
                f"Step {step:5d}/{args.steps} | loss={step_loss:.5f} | lr={cur_lr:.2e} "
                f"| sec/step={elapsed / step:.2f} | peak_vram={vram_gb:.2f} GiB",
                flush=True,
            )

        if args.plot_interval > 0 and (step % args.plot_interval == 0 or step == args.steps):
            render_loss_curve(
                history=history,
                output_png=loss_png,
                title=f"SmolVLA Training ({task_id})",
                smooth_window=args.smooth_window,
                eval_history=eval_history,
            )

        need_save = (step % args.save_interval == 0) or (step == args.steps)
        need_eval = any(
            spec["enabled"] and spec["interval"] > 0 and (step % int(spec["interval"]) == 0)
            for spec in eval_specs.values()
        )
        if need_save or need_eval:
            ckpt_dir = ckpt_root / f"step_{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            backup = ema.apply_to(policy) if ema is not None else None
            _save_policy_checkpoint(policy, ckpt_dir, has_vlm_lora=bool(args.use_vlm_lora))
            (ckpt_dir / "smolvla_norm_stats.json").write_text(
                json.dumps(ds.stats, indent=2) + "\n", encoding="utf-8"
            )
            if ema is not None and backup is not None:
                ema.restore(policy, backup)
            update_symlink(ckpt_root / "latest", ckpt_dir)
            print(f"[train] Saved checkpoint -> {ckpt_dir}", flush=True)

            if need_eval:
                if device == "cuda":
                    torch.cuda.empty_cache()
                scores = _run_periodic_evals_for_step(
                    step=step,
                    ckpt_dir=ckpt_dir,
                    eval_specs=eval_specs,
                    eval_root=eval_root,
                    metrics_dir=metrics_dir,
                    eval_history=eval_history,
                    args=args,
                    task_id=task_id,
                    policy_backend="smolvla",
                    control_mode=ds.control_mode,
                )
                for k, v in scores.items():
                    if v >= best_scores[k] and v >= 0.0:
                        best_scores[k] = v
                        if best_metric_mode == k:
                            update_symlink(ckpt_root / "best", ckpt_dir)
                render_loss_curve(
                    history=history,
                    output_png=loss_png,
                    title=f"SmolVLA Training ({task_id})",
                    smooth_window=args.smooth_window,
                    eval_history=eval_history,
                )
            if best_metric_mode == "loss" and step_loss < best_loss:
                best_loss = step_loss
                update_symlink(ckpt_root / "best", ckpt_dir)

    render_loss_curve(
        history=history,
        output_png=loss_png,
        title=f"SmolVLA Training ({task_id})",
        smooth_window=args.smooth_window,
        eval_history=eval_history,
    )
    return {
        "final_step": args.steps,
        "final_loss": history[-1]["loss"] if history else None,
        "best_metric_mode": best_metric_mode,
        "best_loss": best_loss if best_loss < float("inf") else None,
        "best_id_success_rate": best_scores["id"] if best_scores["id"] >= 0.0 else None,
        "best_ood_success_rate": best_scores["ood"] if best_scores["ood"] >= 0.0 else None,
        "loss_curve": str(loss_png),
        "loss_history": str(loss_jsonl),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train SmolVLA on a ManiSkill task with optional inline seed-based dataset generation "
        "and timestamped run artifacts (ckpt, config, loss curve)."
    )
    p.add_argument("--config", default=None, help="Optional YAML config file (CLI flags override YAML)")
    p.add_argument("--traj-root", default=None, help="Path to TRAJ repository root")
    p.add_argument("--task", default="StackCube-v1", help="ManiSkill task: StackCube-v1 or PlugCharger-v1")
    p.add_argument("--output-root", default=str(TOOLS_DIR / "runs"), help="Parent directory for timestamped runs")
    p.add_argument("--tag", default=None, help="Optional suffix tag for the timestamped run directory")

    # Dataset source: either reuse --dataset-dir OR generate inline into --datasets-root/<semantic_name>/
    p.add_argument("--dataset-dir", default=None, help="Existing LeRobot(smolvla) dataset dir (skips collection)")
    p.add_argument("--filter-seeds", default=None, help="Optional discrete seed filter when reusing a superset --dataset-dir")
    p.add_argument("--filter-seed-range", default=None, help="Optional inclusive seed range filter ('start:end') when reusing --dataset-dir")
    p.add_argument(
        "--datasets-root",
        default=str(TOOLS_DIR / "datasets"),
        help="Parent directory where inline-collected datasets are saved (default: smolvla_tools/datasets)",
    )
    p.add_argument("--dataset-name", default=None, help="Optional custom folder name under --datasets-root")
    p.add_argument(
        "--force-recollect",
        action="store_true",
        help="Force re-collecting even if matching dataset already exists under --datasets-root",
    )
    p.add_argument("--seeds", default=None, help="Seeds for inline dataset generation, e.g. '3000' or '3000,3005'")
    p.add_argument("--seed-range", default=None, help="Inclusive seed range 'start:end' for inline generation")
    p.add_argument("--split", default="train", choices=["train", "eval"])
    p.add_argument("--allow-any-seed", action="store_true", help="Bypass TRAJ train/eval split seed bounds")
    p.add_argument("--collect-mode", default="clean", choices=["clean", "perturbed", "both"])
    p.add_argument("--collect-workers", type=int, default=1, help="Parallel worker processes for inline collection (recommended 4-8 on 24GB GPU)")
    p.add_argument("--trajs-per-seed", type=int, default=1, help="Clean trajectories per seed (>1 enables jitter)")
    p.add_argument("--perturbed-per-seed", type=int, default=1, help="Perturbed recovery trajectories per seed")
    p.add_argument("--error-types", default="all")
    p.add_argument("--clean-jitter", action="store_true", default=None)
    p.add_argument("--no-clean-jitter", dest="clean_jitter", action="store_false")
    p.add_argument("--clean-jitter-xy", type=float, default=0.004)
    p.add_argument("--clean-jitter-z", type=float, default=0.003)
    p.add_argument("--clean-jitter-yaw-deg", type=float, default=4.0)
    p.add_argument("--clean-jitter-height", type=float, default=0.015)
    p.add_argument("--no-value-state", action="store_true", help="Use 8D state instead of 9D value-conditioned state")
    p.add_argument("--fixed-value-token", type=float, default=1.0)
    p.add_argument("--export-stage", default=None, choices=["clean", "rai", "vcr"])
    p.add_argument("--fps", type=int, default=20)
    p.add_argument(
        "--control-mode",
        default="auto",
        choices=["auto", "pd_joint_pos", "pd_ee_delta_pose"],
        help="Robot controller mode (auto: infer from --dataset-dir, or pd_joint_pos for inline collection)",
    )
    p.add_argument(
        "--state-representation",
        default="auto",
        choices=["auto", "qpos", "ee_rot6d"],
        help="State representation (auto: ee_rot6d for pd_ee_delta_pose, qpos for pd_joint_pos)",
    )
    p.add_argument(
        "--bimodal-mode",
        default="none",
        choices=["none", "arc_yaw", "arc_only", "yaw_only"],
        help="Optional controlled bimodal trajectory generator for inline collection",
    )
    p.add_argument(
        "--bimodal-arc-offset",
        type=float,
        default=0.06,
        help="Perpendicular XY detour offset in meters for bimodal arc modes",
    )

    # Model & optimizer
    p.add_argument("--pretrained", default="lerobot/smolvla_base", help="Pretrained SmolVLA HF repo or local path")
    p.add_argument("--init-from", default=None, help="Optional checkpoint for warm-start")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--action-horizon-exec", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--use-vlm-lora", action="store_true", help="Keep VLM frozen and attach LoRA to text_model q/k/v/o_proj")
    p.add_argument("--unfreeze-vlm", action="store_true", help="Full fine-tuning of SmolVLM2 text_model + connector (mutually exclusive with --use-vlm-lora)")
    p.add_argument("--unfreeze-vision-encoder", action="store_true", help="Also unfreeze SigLIP vision_model for end-to-end fine-tuning")
    p.add_argument("--vlm-lr", type=float, default=None, help="Optional separate peak LR for VLM parameters (e.g. 2e-5 when --unfreeze-vlm)")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)

    # Logging, checkpointing, plotting, periodic ID/OOD eval
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--plot-interval", type=int, default=200)
    p.add_argument("--smooth-window", type=int, default=25)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument(
        "--best-metric",
        default="auto",
        choices=["auto", "ood", "id", "loss"],
        help="Metric for checkpoints/best symlink (auto: ood > id > loss)",
    )

    # In-distribution (ID) eval during training (also configurable via YAML train.id_eval)
    p.add_argument("--id-eval-enabled", action="store_true", default=None, help="Enable periodic ID eval")
    p.add_argument("--no-id-eval", dest="id_eval_enabled", action="store_false", help="Disable periodic ID eval")
    p.add_argument("--id-eval-interval", type=int, default=0, help="Periodic ID eval interval in steps (0 disables)")
    p.add_argument("--id-eval-seeds", default=None, help="Explicit ID eval seeds (omitted -> auto-infer from train set)")
    p.add_argument("--id-eval-seed-range", default=None, help="Explicit ID eval seed range 'start:end'")
    p.add_argument("--id-eval-max-episodes", type=int, default=10, help="Max seeds sampled for ID eval")
    p.add_argument("--id-eval-save-video", action="store_true", help="Save dual-cam HUD videos for ID eval")
    p.add_argument("--id-eval-inject-perturbation", action="store_true", help="Inject adversarial perturbation in ID eval")

    # Out-of-distribution (OOD) eval during training (YAML train.ood_eval + legacy --eval-* aliases)
    p.add_argument("--ood-eval-enabled", action="store_true", default=None, help="Enable periodic OOD eval")
    p.add_argument("--no-ood-eval", dest="ood_eval_enabled", action="store_false", help="Disable periodic OOD eval")
    p.add_argument("--ood-eval-interval", type=int, default=None, help="Periodic OOD eval interval in steps")
    p.add_argument("--ood-eval-seeds", default=None, help="Explicit OOD eval seeds")
    p.add_argument("--ood-eval-seed-range", default=None, help="Explicit OOD eval seed range 'start:end'")
    p.add_argument("--ood-eval-max-episodes", type=int, default=0, help="Optional cap on OOD eval seeds (0 = all)")
    p.add_argument("--ood-eval-save-video", action="store_true", help="Save dual-cam HUD videos for OOD eval")
    p.add_argument("--ood-eval-inject-perturbation", action="store_true", help="Inject perturbation in OOD eval")

    # Backward-compatible aliases for OOD eval
    p.add_argument("--eval-interval", type=int, default=0, help="Alias for --ood-eval-interval (0 disables)")
    p.add_argument("--eval-seeds", default=None, help="Alias for --ood-eval-seeds")
    p.add_argument("--eval-seed-range", default=None, help="Alias for --ood-eval-seed-range")
    p.add_argument("--save-eval-video", action="store_true", help="Alias for --ood-eval-save-video")
    p.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p.add_argument(
        "--mock-train",
        action="store_true",
        help="Run GPU/torch-free smoke-test training loop to verify artifacts & loss curve locally",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = apply_config_defaults(parser, argv, section="train")
    ensure_traj_on_path(args.traj_root)
    from traj.envs.maniskill_env import canonical_task_id

    task_id = canonical_task_id(args.task)
    run_dir = make_timestamped_dir(args.output_root, task_id=task_id, tag=args.tag)
    ckpt_root = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"
    eval_root = run_dir / "evals"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with tee_stdout_to_file(run_dir / "train.log"):
        print(f"[train_smolvla] Run directory: {run_dir}", flush=True)

        collection_manifest: Optional[Dict[str, Any]] = None
        inline_seeds: Optional[List[int]] = None
        filter_seeds: Optional[List[int]] = None
        max_trajs_per_seed_filter: Optional[int] = None
        superset_info: Optional[Dict[str, Any]] = None

        if args.dataset_dir:
            dataset_dir = Path(args.dataset_dir).resolve()
            if not dataset_dir.is_dir():
                raise FileNotFoundError(f"--dataset-dir not found: {dataset_dir}")
            if args.filter_seeds or args.filter_seed_range:
                filter_seeds = parse_seed_spec(seeds=args.filter_seeds, seed_range=args.filter_seed_range)
                print(
                    f"[train_smolvla] Reusing dataset with seed filter ({len(filter_seeds)} seeds): {dataset_dir}",
                    flush=True,
                )
            else:
                print(f"[train_smolvla] Reusing existing dataset: {dataset_dir}", flush=True)
        else:
            if not args.seeds and not args.seed_range:
                raise ValueError("Provide either --dataset-dir OR (--seeds / --seed-range) for inline collection.")
            inline_seeds = parse_seed_spec(seeds=args.seeds, seed_range=args.seed_range)
            inline_ctrl = "pd_joint_pos" if args.control_mode == "auto" else str(args.control_mode)
            inline_rep = resolve_state_representation(inline_ctrl, args.state_representation)
            ds_name = args.dataset_name or build_dataset_dir_name(
                task_id=task_id,
                mode=args.collect_mode,
                seeds=inline_seeds,
                trajs_per_seed=args.trajs_per_seed,
                perturbed_per_seed=args.perturbed_per_seed,
                include_value_state=not args.no_value_state,
                control_mode=inline_ctrl,
                state_representation=inline_rep,
                bimodal_mode=args.bimodal_mode,
            )
            inline_ds_root = (Path(args.datasets_root) / ds_name).resolve()
            cached_lerobot = inline_ds_root / "lerobot_smolvla"
            if (cached_lerobot / "meta" / "info.json").is_file() and not args.force_recollect:
                dataset_dir = cached_lerobot
                manifest_file = inline_ds_root / "collection_manifest.json"
                if manifest_file.is_file():
                    collection_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                print(
                    f"[train_smolvla] Reusing existing dataset under datasets/: {inline_ds_root} "
                    "(pass --force-recollect to regenerate)",
                    flush=True,
                )
                update_symlink(run_dir / "dataset", inline_ds_root)
            else:
                superset_hit = (
                    None
                    if args.force_recollect
                    else find_superset_dataset(
                        datasets_root=args.datasets_root,
                        task_id=task_id,
                        mode=args.collect_mode,
                        target_seeds=inline_seeds,
                        include_value_state=not args.no_value_state,
                        trajs_per_seed=args.trajs_per_seed,
                        perturbed_per_seed=args.perturbed_per_seed,
                        control_mode=inline_ctrl,
                        state_representation=inline_rep,
                        bimodal_mode=args.bimodal_mode,
                    )
                )
                if superset_hit is not None:
                    superset_info = superset_hit
                    superset_root = Path(superset_hit["dataset_root"])
                    dataset_dir = Path(superset_hit["lerobot_dir"])
                    collection_manifest = superset_hit.get("manifest")
                    filter_seeds = inline_seeds
                    if args.collect_mode == "clean":
                        max_trajs_per_seed_filter = int(args.trajs_per_seed)
                    elif args.collect_mode == "perturbed":
                        max_trajs_per_seed_filter = int(args.perturbed_per_seed)
                    else:
                        max_trajs_per_seed_filter = int(args.trajs_per_seed) + int(args.perturbed_per_seed)
                    print(
                        f"[train_smolvla] Auto-reusing superset dataset (zero re-collection): {superset_root} "
                        f"-> filtering to {len(inline_seeds)} requested seeds "
                        f"({superset_hit['matched_episodes']} episodes matched; pass --force-recollect to regenerate)",
                        flush=True,
                    )
                    update_symlink(run_dir / "dataset", superset_root)
                else:
                    print(
                        f"[train_smolvla] Collecting dataset into {inline_ds_root} "
                        f"(task={task_id}, num_seeds={len(inline_seeds)}, mode={args.collect_mode}, "
                        f"control_mode={inline_ctrl}, state_rep={inline_rep}, trajs_per_seed={args.trajs_per_seed})",
                        flush=True,
                    )
                    collection_manifest = collect_smolvla_dataset(
                        task=task_id,
                        seeds=inline_seeds,
                        output_root=inline_ds_root,
                        split=args.split,
                        mode=args.collect_mode,
                        trajs_per_seed=args.trajs_per_seed,
                        perturbed_per_seed=args.perturbed_per_seed,
                        error_types=args.error_types,
                        clean_jitter=args.clean_jitter,
                        clean_jitter_xy=args.clean_jitter_xy,
                        clean_jitter_z=args.clean_jitter_z,
                        clean_jitter_yaw_deg=args.clean_jitter_yaw_deg,
                        clean_jitter_height=args.clean_jitter_height,
                        allow_any_seed=args.allow_any_seed,
                        sim_backend=args.sim_backend,
                        save_video=False,
                        export_lerobot=True,
                        include_value_state=not args.no_value_state,
                        fixed_value_token=args.fixed_value_token,
                        export_stage=args.export_stage,
                        fps=args.fps,
                        num_workers=args.collect_workers,
                        control_mode=inline_ctrl,
                        state_representation=inline_rep,
                        bimodal_mode=args.bimodal_mode,
                        bimodal_arc_offset=args.bimodal_arc_offset,
                        traj_root=args.traj_root,
                    )
                    dataset_dir = Path(collection_manifest["lerobot_dir"]).resolve()
                    update_symlink(run_dir / "dataset", inline_ds_root)

        ds = SmolVLAShardDataset(
            dataset_dir,
            chunk_size=args.chunk_size,
            allowed_seeds=filter_seeds,
            max_trajs_per_seed=max_trajs_per_seed_filter,
        )
        effective_train_seeds = ds.selected_seeds if ds.selected_seeds else inline_seeds
        eval_specs = _resolve_eval_specs(args, dataset_dir=dataset_dir, inline_seeds=effective_train_seeds)
        best_metric_mode = _select_best_metric_mode(args.best_metric, eval_specs)
        print(
            f"[train_smolvla] Periodic evals: "
            f"ID(enabled={eval_specs['id']['enabled']}, interval={eval_specs['id']['interval']}, "
            f"seeds={len(eval_specs['id']['seeds'])}, source={eval_specs['id']['seed_source']}), "
            f"OOD(enabled={eval_specs['ood']['enabled']}, interval={eval_specs['ood']['interval']}, "
            f"seeds={len(eval_specs['ood']['seeds'])}) | best_metric={best_metric_mode}",
            flush=True,
        )

        # Persist complete resolved run config BEFORE starting training
        resolved_cfg: Dict[str, Any] = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "run_dir": str(run_dir),
            "task_id": task_id,
            "control_mode": ds.control_mode,
            "state_representation": ds.state_representation,
            "state_dim": ds.state_dim,
            "action_dim": ds.action_dim,
            "resolved_dataset_dir": str(dataset_dir),
            "superset_reuse": superset_info,
            "filtered_seeds": effective_train_seeds if filter_seeds is not None else None,
            "resolved_evals": eval_specs,
            "resolved_best_metric": best_metric_mode,
            "args": vars(args),
            "collection_manifest": collection_manifest,
        }
        save_run_config(run_dir, resolved_cfg)

        print(
            f"[train_smolvla] Loaded LeRobot dataset: episodes={len(ds.shard_files)}, frames={len(ds)}, "
            f"control_mode={ds.control_mode}, state={ds.state_representation}({ds.state_dim}D), "
            f"action={ds.action_dim}D",
            flush=True,
        )

        if args.mock_train:
            summary = _run_mock_training_loop(
                args, ds, run_dir, ckpt_root, metrics_dir, eval_root, eval_specs, best_metric_mode, task_id
            )
        else:
            summary = _run_torch_training_loop(
                args, ds, run_dir, ckpt_root, metrics_dir, eval_root, eval_specs, best_metric_mode, task_id
            )

        (metrics_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[train_smolvla] Done! Artifacts saved under: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
