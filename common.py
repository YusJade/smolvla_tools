"""Shared helpers for smolvla_tools: TRAJ bootstrap, seed parsing, configs, timestamps, logging."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterator, List, Optional, Sequence, TextIO
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = TOOLS_DIR.parent
DEFAULT_TRAJ_ROOT = WORKSPACE_ROOT / "TRAJ"


def ensure_traj_on_path(traj_root: Optional[Path | str] = None) -> Path:
    """Ensure the TRAJ repository root is importable without modifying TRAJ itself."""
    root = Path(traj_root) if traj_root else Path(os.environ.get("TRAJ_ROOT", DEFAULT_TRAJ_ROOT))
    root = root.resolve()
    if not (root / "traj").is_dir():
        raise FileNotFoundError(
            f"Could not locate TRAJ package under '{root}'. Set --traj-root or TRAJ_ROOT."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def parse_seed_spec(
    seeds: Optional[str] = None,
    seed_range: Optional[str] = None,
    default_seeds: Optional[Sequence[int]] = None,
) -> List[int]:
    """Parse flexible seed specs into an ordered, deduplicated list of ints.

    Supported formats:
      - ``--seeds "3000"`` -> ``[3000]``
      - ``--seeds "3000,3005,3010"`` -> ``[3000, 3005, 3010]``
      - ``--seeds "3000-3002,3010"`` -> ``[3000, 3001, 3002, 3010]``
      - ``--seed-range "3000:3005"`` (inclusive) -> ``[3000, 3001, 3002, 3003, 3004, 3005]``
      - ``--seed-range "3000:3010:2"`` (start:end:step, inclusive) -> ``[3000, 3002, ..., 3010]``
    """
    result: List[int] = []
    seen = set()

    def _add(val: int) -> None:
        v = int(val)
        if v < 0:
            raise ValueError(f"Seed must be non-negative, got {v}.")
        if v not in seen:
            seen.add(v)
            result.append(v)

    if seed_range:
        parts = [p.strip() for p in str(seed_range).split(":") if p.strip() != ""]
        if len(parts) not in (2, 3):
            raise ValueError(
                f"Invalid --seed-range '{seed_range}'. Use 'start:end' or 'start:end:step' (inclusive)."
            )
        start = int(parts[0])
        end = int(parts[1])
        step = int(parts[2]) if len(parts) == 3 else 1
        if step <= 0:
            raise ValueError(f"seed-range step must be positive, got {step}.")
        if start > end:
            raise ValueError(f"seed-range start ({start}) cannot exceed end ({end}).")
        for s in range(start, end + 1, step):
            _add(s)

    if seeds:
        for token in str(seeds).split(","):
            tok = token.strip()
            if not tok:
                continue
            if ":" in tok:
                sub = parse_seed_spec(seed_range=tok)
                for s in sub:
                    _add(s)
            elif "-" in tok and not tok.startswith("-"):
                lo_s, hi_s = tok.split("-", 1)
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if lo > hi:
                    raise ValueError(f"Seed range token '{tok}' has start > end.")
                for s in range(lo, hi + 1):
                    _add(s)
            else:
                _add(int(tok))

    if not result and default_seeds is not None:
        for s in default_seeds:
            _add(int(s))

    if not result:
        raise ValueError("No seeds specified. Provide --seeds or --seed-range.")
    return result


def validate_seeds_for_split(seeds: Sequence[int], split: str, allow_any_seed: bool = False) -> List[int]:
    """Validate seeds against TRAJ's split partition unless `allow_any_seed=True`."""
    ensure_traj_on_path()
    if allow_any_seed:
        return [int(s) for s in seeds]
    from traj.core.seed_manager import validate_seed

    return [validate_seed(int(s), split) for s in seeds]


@contextmanager
def maybe_allow_any_seed(enabled: bool) -> Iterator[None]:
    """Temporarily relax TRAJ's `validate_seed` without editing TRAJ source files."""
    if not enabled:
        yield
        return

    ensure_traj_on_path()
    import traj.core.seed_manager as sm
    import traj.envs.maniskill_env as ms_env
    import traj.envs.mock_env as mk_env

    orig_sm = sm.validate_seed
    orig_ms = getattr(ms_env, "validate_seed", None)
    orig_mk = getattr(mk_env, "validate_seed", None)

    def _passthrough_validate(seed: int, split: str) -> int:
        val = int(seed)
        if val < 0:
            raise ValueError(f"Seed must be non-negative, got {val}.")
        return val

    sm.validate_seed = _passthrough_validate
    if orig_ms is not None:
        ms_env.validate_seed = _passthrough_validate
    if orig_mk is not None:
        mk_env.validate_seed = _passthrough_validate
    try:
        yield
    finally:
        sm.validate_seed = orig_sm
        if orig_ms is not None:
            ms_env.validate_seed = orig_ms
        if orig_mk is not None:
            mk_env.validate_seed = orig_mk


def sanitize_tag(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    return cleaned.strip("_") or "run"


def format_seed_tag(seeds: Sequence[int]) -> str:
    """Format a seed list into a compact, deterministic filename-safe tag (e.g. `s3000-4000`, `s3000`)."""
    import hashlib

    vals = [int(s) for s in seeds]
    if not vals:
        return "sempty"
    if len(vals) == 1:
        return f"s{vals[0]}"
    # Check if contiguous ascending range
    if vals == list(range(vals[0], vals[0] + len(vals))):
        return f"s{vals[0]}-{vals[-1]}"
    # Check if constant-step ascending range
    step = vals[1] - vals[0]
    if step > 1 and vals == list(range(vals[0], vals[-1] + 1, step)):
        return f"s{vals[0]}-{vals[-1]}x{step}"
    if len(vals) <= 4:
        return "s" + "_".join(str(v) for v in vals)
    digest = hashlib.sha1(",".join(str(v) for v in vals).encode("utf-8")).hexdigest()[:6]
    return f"s{min(vals)}-{max(vals)}_k{len(vals)}_{digest}"


def resolve_state_representation(control_mode: str, state_representation: Optional[str] = "auto") -> str:
    rep = str(state_representation or "auto").strip().lower()
    if rep in ("qpos", "ee_rot6d"):
        return rep
    return "ee_rot6d" if str(control_mode).strip() == "pd_ee_delta_pose" else "qpos"


def build_dataset_dir_name(
    task_id: str,
    mode: str,
    seeds: Sequence[int],
    trajs_per_seed: int = 1,
    perturbed_per_seed: int = 1,
    include_value_state: bool = True,
    control_mode: str = "pd_joint_pos",
    state_representation: str = "auto",
    bimodal_mode: str = "none",
) -> str:
    """Build deterministic semantic dataset directory name under `datasets/`.

    Examples:
      - `StackCube-v1_clean_s3000-4000_n1001_9d`
      - `StackCube-v1_clean_s3001-4000_n1000_ee_delta_11d`
      - `StackCube-v1_clean_s3000_t4_n4_9d`
      - `StackCube-v1_both_s3000_t4p2_n6_9d`
    """
    mode_key = str(mode).strip().lower()
    seed_tag = format_seed_tag(seeds)
    n_seeds = len(seeds)
    parts = [sanitize_tag(task_id), sanitize_tag(mode_key), seed_tag]

    if mode_key == "clean":
        total = n_seeds * max(0, int(trajs_per_seed))
        if int(trajs_per_seed) > 1:
            parts.append(f"t{int(trajs_per_seed)}")
    elif mode_key == "perturbed":
        total = n_seeds * max(0, int(perturbed_per_seed))
        if int(perturbed_per_seed) > 1:
            parts.append(f"p{int(perturbed_per_seed)}")
    else:
        total = n_seeds * (max(0, int(trajs_per_seed)) + max(0, int(perturbed_per_seed)))
        parts.append(f"t{int(trajs_per_seed)}p{int(perturbed_per_seed)}")

    parts.append(f"n{total}")
    ctrl = str(control_mode or "pd_joint_pos").strip()
    rep = resolve_state_representation(ctrl, state_representation)
    if ctrl == "pd_ee_delta_pose":
        parts.append("ee_delta")
    bm = str(bimodal_mode or "none").strip().lower()
    if bm and bm != "none":
        parts.append(f"bimodal_{sanitize_tag(bm)}")
    base_dim = 10 if rep == "ee_rot6d" else 8
    parts.append(f"{base_dim + (1 if include_value_state else 0)}d")
    return "_".join(parts)


def make_timestamped_dir(
    base_dir: Path | str,
    task_id: str,
    tag: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Path:
    """Create `<base_dir>/<YYYYMMDD_HHMMSS>_<task>[_<tag>]/` safely."""
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [ts, sanitize_tag(task_id)]
    if tag:
        parts.append(sanitize_tag(tag))
    run_dir = Path(base_dir) / "_".join(parts)
    if run_dir.exists():
        suffix = 1
        while (Path(base_dir) / f"{'_'.join(parts)}_{suffix:02d}").exists():
            suffix += 1
        run_dir = Path(base_dir) / f"{'_'.join(parts)}_{suffix:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def load_yaml_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}.")
    return data


def apply_config_defaults(
    parser: Any,
    argv: Optional[Sequence[str]],
    section: Optional[str] = None,
) -> Any:
    """Parse CLI args where `--config <yaml>` supplies defaults overridden by explicit CLI flags.

    Nested dicts inside `section` (e.g. `train.id_eval.interval`) are flattened to
    `<subkey>_<leaf>` (e.g. `id_eval_interval`) so YAML blocks map cleanly to CLI flags.
    """
    pre = parser.parse_known_args(argv)[0]
    cfg_path = getattr(pre, "config", None)
    if cfg_path:
        raw_cfg = load_yaml_config(cfg_path)
        flat: Dict[str, Any] = {}
        # Merge top-level scalar keys
        for k, v in raw_cfg.items():
            if not isinstance(v, dict):
                flat[k.replace("-", "_")] = v
        if section and isinstance(raw_cfg.get(section), dict):
            for k, v in raw_cfg[section].items():
                norm_k = k.replace("-", "_")
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        flat[f"{norm_k}_{sub_k.replace('-', '_')}"] = sub_v
                else:
                    flat[norm_k] = v
        valid_dests = {a.dest for a in parser._actions}
        defaults = {k: v for k, v in flat.items() if k in valid_dests}
        # If the user explicitly passed a paired seed flag on CLI (e.g. --seeds),
        # drop the opposite YAML default (e.g. seed_range) so CLI cleanly overrides YAML.
        cli_tokens = set(argv) if argv is not None else set(sys.argv[1:])
        seed_pairs = (
            ("--seeds", "seed_range"),
            ("--seed-range", "seeds"),
            ("--id-eval-seeds", "id_eval_seed_range"),
            ("--id-eval-seed-range", "id_eval_seeds"),
            ("--ood-eval-seeds", "ood_eval_seed_range"),
            ("--ood-eval-seed-range", "ood_eval_seeds"),
            ("--eval-seeds", "eval_seed_range"),
            ("--eval-seed-range", "eval_seeds"),
        )
        for cli_flag, drop_dest in seed_pairs:
            if any(tok == cli_flag or tok.startswith(cli_flag + "=") for tok in cli_tokens):
                defaults.pop(drop_dest, None)
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)


def infer_dataset_seeds(dataset_dir: Path | str, max_episodes: Optional[int] = None) -> List[int]:
    """Infer deduplicated training seeds from a LeRobot dataset's metadata or collection manifest."""
    root = Path(dataset_dir)
    seeds: List[int] = []
    seen = set()

    def _add(val: Any) -> None:
        try:
            s = int(val)
        except (TypeError, ValueError):
            return
        if s >= 0 and s not in seen:
            seen.add(s)
            seeds.append(s)

    # 1) Prefer meta/episodes.jsonl (written by TRAJ's LeRobot exporter)
    ep_jsonl = root / "meta" / "episodes.jsonl"
    if ep_jsonl.is_file():
        with open(ep_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "seed" in row:
                    _add(row["seed"])

    # 2) Fallback: collection_manifest.json in dataset_dir or its parent
    if not seeds:
        for cand in (root / "collection_manifest.json", root.parent / "collection_manifest.json"):
            if cand.is_file():
                try:
                    doc = json.loads(cand.read_text(encoding="utf-8"))
                    for s in doc.get("seeds", []):
                        _add(s)
                except Exception:
                    pass
                if seeds:
                    break

    if max_episodes is not None and int(max_episodes) > 0:
        return seeds[: int(max_episodes)]
    return seeds


def find_superset_dataset(
    datasets_root: Path | str,
    task_id: str,
    mode: str,
    target_seeds: Sequence[int],
    include_value_state: bool = True,
    trajs_per_seed: int = 1,
    perturbed_per_seed: int = 1,
    control_mode: str = "pd_joint_pos",
    state_representation: str = "auto",
    bimodal_mode: str = "none",
) -> Optional[Dict[str, Any]]:
    """Find an existing compatible dataset under `datasets_root` whose seeds are a superset of `target_seeds`.

    Matches `task_id`, `mode`, `control_mode`, `state_representation`, `state_dim`, `action_dim`,
    and `trajs_per_seed` / `perturbed_per_seed`. Prefers the smallest superset.
    """
    root = Path(datasets_root)
    if not root.is_dir():
        return None

    target_set = {int(s) for s in target_seeds}
    if not target_set:
        return None
    mode_key = str(mode).strip().lower()
    want_ctrl = str(control_mode or "pd_joint_pos").strip()
    want_rep = resolve_state_representation(want_ctrl, state_representation)
    want_state_dim = (10 if want_rep == "ee_rot6d" else 8) + (1 if include_value_state else 0)
    want_action_dim = 7 if want_ctrl == "pd_ee_delta_pose" else 8

    best_match: Optional[Tuple[int, Dict[str, Any]]] = None
    for cand in sorted(root.iterdir()):
        if not cand.is_dir():
            continue
        lerobot_dir = cand / "lerobot_smolvla"
        info_path = lerobot_dir / "meta" / "info.json"
        ep_path = lerobot_dir / "meta" / "episodes.jsonl"
        if not (info_path.is_file() and ep_path.is_file()):
            continue

        manifest_path = cand / "collection_manifest.json"
        manifest: Dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}

        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        # Check state_dim, action_dim, control_mode, and state_representation
        st_shape = ((info.get("features") or {}).get("observation.state") or {}).get("shape") or []
        if st_shape and int(st_shape[0]) != want_state_dim:
            continue
        act_shape = ((info.get("features") or {}).get("action") or {}).get("shape") or []
        if act_shape and int(act_shape[0]) != want_action_dim:
            continue
        cand_ctrl = str(info.get("control_mode") or manifest.get("control_mode") or ("pd_ee_delta_pose" if act_shape and int(act_shape[0]) == 7 else "pd_joint_pos"))
        if cand_ctrl != want_ctrl:
            continue
        cand_rep = str(info.get("state_representation") or manifest.get("state_representation") or ("ee_rot6d" if st_shape and int(st_shape[0]) in (10, 11) else "qpos"))
        if cand_rep != want_rep:
            continue
        want_bm = str(bimodal_mode or "none").strip().lower()
        cand_bm = str(manifest.get("bimodal_mode") or "none").strip().lower()
        if cand_bm != want_bm:
            continue

        # Check task_id & mode from manifest when available
        if manifest:
            if str(manifest.get("task_id", "")) != task_id:
                continue
            if str(manifest.get("mode", "")).strip().lower() != mode_key:
                continue
            if mode_key in ("clean", "both") and int(manifest.get("trajs_per_seed", 1)) < int(trajs_per_seed):
                continue
            if mode_key in ("perturbed", "both") and int(manifest.get("perturbed_per_seed", 1)) < int(perturbed_per_seed):
                continue

        # Read actual seeds present in episodes.jsonl
        ep_seeds = set()
        matched_ep_count = 0
        with open(ep_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                s = int(row.get("seed", -1))
                if s >= 0:
                    ep_seeds.add(s)
                    if s in target_set:
                        matched_ep_count += 1

        if matched_ep_count == 0:
            continue

        manifest_seeds = {int(s) for s in manifest.get("seeds", [])} if manifest else set()
        covered = target_set.issubset(ep_seeds) or (bool(manifest_seeds) and target_set.issubset(manifest_seeds))
        if not covered:
            continue

        superset_size = len(manifest_seeds) if manifest_seeds else len(ep_seeds)
        hit = {
            "dataset_root": str(cand.resolve()),
            "lerobot_dir": str(lerobot_dir.resolve()),
            "manifest": manifest or None,
            "superset_seed_count": superset_size,
            "matched_episodes": matched_ep_count,
            "matched_seeds": sorted(target_set & ep_seeds),
        }
        if best_match is None or superset_size < best_match[0]:
            best_match = (superset_size, hit)

    return best_match[1] if best_match is not None else None


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def save_run_config(run_dir: Path, payload: Dict[str, Any]) -> None:
    """Write both `config.json` and `config.yaml` into `run_dir`."""
    safe = _json_safe(payload)
    (run_dir / "config.json").write_text(
        json.dumps(safe, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(safe, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def update_symlink(link_path: Path, target: Path) -> None:
    """Atomically point `link_path` to `target` (relative when in same directory)."""
    rel_target = target.name if target.parent == link_path.parent else str(target.resolve())
    tmp_link = link_path.with_name(f".{link_path.name}.tmp.{os.getpid()}")
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(rel_target, tmp_link)
    os.replace(tmp_link, link_path)


class TeeStream:
    """Mirror writes to both original stream and a log file."""

    def __init__(self, primary: TextIO, log_file: TextIO) -> None:
        self._primary = primary
        self._log_file = log_file

    def write(self, s: str) -> int:
        n = self._primary.write(s)
        self._log_file.write(s)
        return n

    def flush(self) -> None:
        self._primary.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._primary, "isatty", lambda: False)())


@contextmanager
def tee_stdout_to_file(log_path: Path) -> Iterator[None]:
    """Capture stdout & stderr into `log_path` while still printing live to console."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout = TeeStream(orig_out, fh)  # type: ignore[assignment]
        sys.stderr = TeeStream(orig_err, fh)  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = orig_out
            sys.stderr = orig_err
