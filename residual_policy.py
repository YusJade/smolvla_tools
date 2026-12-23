"""Chunk-level Residual RL policy modules (pure-visual Actor + privileged Asymmetric Critic).

Architecture:
  - Frozen SmolVLA base policy produces a base action chunk `A_base` of shape `(B, H, 8)`
    every `H = action_horizon_exec` environment steps.
  - `ChunkResidualActor` (pure visual, zero privileged inputs at deploy time):
      * Lightweight 3-layer CNN encodes `wrist_rgb` (downsampled to `img_size x img_size`)
      * Concatenates `[visual_emb, qpos (8D), A_base.flatten (H*8)]`
      * 2-layer MLP outputs mean residual `mu` of shape `(B, H, 8)` with final layer zero-initialized,
        plus learnable log_std for PPO exploration.
      * Applied residual: `delta = tanh(raw) * scale_vec`, `A_exec = A_base + delta`.
  - `PrivilegedCritic` (training-only Asymmetric Critic):
      * Takes `[priv_state (28D), qpos (8D), A_base.flatten (H*8)]` -> scalar value `V(s)`.
  - `ResidualSmolVLAPolicy`:
      * Subclass of TRAJ's `SingleArmPolicy` wrapping `SmolVLALocalPolicy` + `ChunkResidualActor`
        so `eval_smolvla.py` evaluates pure SmolVLA and Residual-SmolVLA with one unified pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

from smolvla_tools.common import ensure_traj_on_path


def _import_torch() -> Tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def build_residual_modules(
    action_horizon_exec: int = 8,
    arm_scale: float = 0.10,
    grip_scale: float = 0.80,
    img_size: int = 64,
    priv_dim: int = 28,
    hidden_dim: int = 256,
    init_std: float = 0.25,
) -> Tuple[Any, Any]:
    """Instantiate `(ChunkResidualActor, PrivilegedCritic)` PyTorch modules."""
    torch, nn, F = _import_torch()

    class WristVisualEncoder(nn.Module):
        def __init__(self, out_dim: int = 128) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(4, 32),
                nn.SiLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 128),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(),
            )
            self.proj = nn.Sequential(
                nn.Linear(128 * 4, out_dim),
                nn.LayerNorm(out_dim),
                nn.SiLU(),
            )

        def forward(self, img_chw: Any) -> Any:
            return self.proj(self.conv(img_chw))

    class ChunkResidualActor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_horizon_exec = int(action_horizon_exec)
            self.arm_scale = float(arm_scale)
            self.grip_scale = float(grip_scale)
            self.img_size = int(img_size)
            self.act_dim = 8
            self.flat_act_dim = self.action_horizon_exec * self.act_dim

            self.visual = WristVisualEncoder(out_dim=128)
            in_dim = 128 + 8 + self.flat_act_dim
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.mean_head = nn.Linear(hidden_dim, self.flat_act_dim)
            # Zero-init output layer so step 0 starts identically to frozen SmolVLA base policy!
            nn.init.zeros_(self.mean_head.weight)
            nn.init.zeros_(self.mean_head.bias)

            self.log_std = nn.Parameter(
                torch.full((self.flat_act_dim,), float(np.log(max(1e-3, init_std))), dtype=torch.float32)
            )
            scale_vec = torch.tensor([self.arm_scale] * 7 + [self.grip_scale], dtype=torch.float32)
            self.register_buffer("scale_vec", scale_vec.view(1, 1, 8))

        def _prep_wrist(self, wrist_chw: Any) -> Any:
            if wrist_chw.shape[-2] != self.img_size or wrist_chw.shape[-1] != self.img_size:
                wrist_chw = F.interpolate(
                    wrist_chw,
                    size=(self.img_size, self.img_size),
                    mode="bilinear",
                    align_corners=False,
                )
            return wrist_chw

        def get_dist(self, wrist_chw: Any, qpos8: Any, base_chunk: Any) -> Any:
            vis = self.visual(self._prep_wrist(wrist_chw))
            flat_base = base_chunk.reshape(base_chunk.shape[0], -1)
            h = self.mlp(torch.cat([vis, qpos8, flat_base], dim=-1))
            mean = torch.tanh(self.mean_head(h))
            std = torch.exp(self.log_std.clamp(-4.0, 0.5)).unsqueeze(0).expand_as(mean)
            return torch.distributions.Normal(mean, std)

        def act_deterministic(self, wrist_chw: Any, qpos8: Any, base_chunk: Any) -> Any:
            vis = self.visual(self._prep_wrist(wrist_chw))
            flat_base = base_chunk.reshape(base_chunk.shape[0], -1)
            h = self.mlp(torch.cat([vis, qpos8, flat_base], dim=-1))
            raw = torch.tanh(self.mean_head(h)).view(-1, self.action_horizon_exec, 8)
            return raw * self.scale_vec

        def sample_and_log_prob(self, wrist_chw: Any, qpos8: Any, base_chunk: Any) -> Tuple[Any, Any, Any, Any]:
            dist = self.get_dist(wrist_chw, qpos8, base_chunk)
            raw_flat = dist.rsample()
            log_prob = dist.log_prob(raw_flat).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            bounded = torch.clamp(raw_flat, -1.0, 1.0).view(-1, self.action_horizon_exec, 8)
            delta = bounded * self.scale_vec
            return delta, raw_flat, log_prob, entropy

        def evaluate_actions(
            self,
            wrist_chw: Any,
            qpos8: Any,
            base_chunk: Any,
            raw_flat: Any,
        ) -> Tuple[Any, Any]:
            dist = self.get_dist(wrist_chw, qpos8, base_chunk)
            log_prob = dist.log_prob(raw_flat).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return log_prob, entropy

    class PrivilegedCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            in_dim = int(priv_dim) + 8 + int(action_horizon_exec) * 8
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, priv_state: Any, qpos8: Any, base_chunk: Any) -> Any:
            flat_base = base_chunk.reshape(base_chunk.shape[0], -1)
            return self.net(torch.cat([priv_state, qpos8, flat_base], dim=-1)).squeeze(-1)

    return ChunkResidualActor(), PrivilegedCritic()


def save_residual_checkpoint(
    path: Path,
    actor: Any,
    critic: Optional[Any],
    meta: Dict[str, Any],
) -> None:
    torch, _, _ = _import_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "actor_state_dict": actor.state_dict(),
        "meta": meta,
    }
    if critic is not None:
        payload["critic_state_dict"] = critic.state_dict()
    torch.save(payload, str(path))


def load_residual_actor(path: Path | str, device: str = "cpu") -> Tuple[Any, Dict[str, Any]]:
    torch, _, _ = _import_torch()
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    meta = dict(ckpt.get("meta", {}))
    actor, _ = build_residual_modules(
        action_horizon_exec=int(meta.get("action_horizon_exec", 8)),
        arm_scale=float(meta.get("arm_scale", 0.10)),
        grip_scale=float(meta.get("grip_scale", 0.80)),
        img_size=int(meta.get("img_size", 64)),
        priv_dim=int(meta.get("priv_dim", 28)),
        hidden_dim=int(meta.get("hidden_dim", 256)),
    )
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.to(device)
    actor.eval()
    return actor, meta


def create_residual_smolvla_policy(
    base_checkpoint_dir: str,
    residual_ckpt_path: str,
    action_horizon_exec: Optional[int] = None,
    value_token: float = 1.0,
    use_value_state: bool = True,
    device: str = "auto",
    traj_root: Optional[Path | str] = None,
) -> Any:
    """Create a `SingleArmPolicy` wrapping frozen `SmolVLALocalPolicy` + trained `ChunkResidualActor`."""
    ensure_traj_on_path(traj_root)
    from traj.policy.base import SingleArmPolicy
    from traj.policy.smolvla_local import SmolVLALocalPolicy

    torch, _, _ = _import_torch()
    resolved_dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    actor, meta = load_residual_actor(residual_ckpt_path, device=resolved_dev)
    horizon = int(action_horizon_exec or meta.get("action_horizon_exec", 8))

    base_policy = SmolVLALocalPolicy(
        checkpoint_dir=str(base_checkpoint_dir),
        action_horizon_exec=horizon,
        value_token=float(value_token),
        use_value_state=bool(use_value_state),
        device=resolved_dev,
    )

    class ResidualSmolVLAPolicy(SingleArmPolicy):
        def __init__(self) -> None:
            super().__init__(
                name="smolvla_residual",
                action_horizon_exec=horizon,
                value_token=value_token,
            )
            self.base_policy = base_policy
            self.actor = actor
            self.meta = meta
            self.device = resolved_dev

        def bind_env(self, env: Any) -> None:
            super().bind_env(env)
            self.base_policy.bind_env(env)

        def set_instruction(self, instruction: str) -> None:
            super().set_instruction(instruction)
            self.base_policy.set_instruction(instruction)

        def reset(self) -> None:
            self.base_policy.reset()

        def infer_action_chunk(self, obs: Dict[str, Any]) -> np.ndarray:
            base_chunk = np.asarray(self.base_policy.infer_action_chunk(obs), dtype=np.float32)
            h = self.actor.action_horizon_exec
            if base_chunk.shape[0] < h:
                pad = np.repeat(base_chunk[-1:], h - base_chunk.shape[0], axis=0)
                base_h = np.concatenate([base_chunk, pad], axis=0)
            else:
                base_h = base_chunk[:h]

            wrist = np.asarray(obs["wrist_rgb"])
            if wrist.ndim == 3 and wrist.shape[-1] == 3:
                wrist = np.transpose(wrist, (2, 0, 1))
            wrist_f = wrist.astype(np.float32)
            if wrist_f.max() > 1.05:
                wrist_f = wrist_f / 255.0
            wrist_t = torch.from_numpy(np.clip(wrist_f, 0.0, 1.0)[None, ...]).to(self.device)
            qpos_t = torch.from_numpy(np.asarray(obs["qpos"], dtype=np.float32).reshape(1, -1)[:, :8]).to(self.device)
            base_t = torch.from_numpy(base_h[None, :, :8]).to(self.device)

            with torch.inference_mode():
                delta = self.actor.act_deterministic(wrist_t, qpos_t, base_t)[0].detach().cpu().numpy()

            out = base_h[:, :8] + delta
            out[:, 7] = np.clip(out[:, 7], -1.0, 1.0)
            return out.astype(np.float32)

    return ResidualSmolVLAPolicy()
