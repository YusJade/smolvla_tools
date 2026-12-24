#!/usr/bin/env python3
"""Convert a LeRobot parquet dataset into per-episode Rerun `.rrd` files.

Follows the official Rerun LeRobot Data Model:
  - One `.rrd` recording per episode (`recording_id = ep_XXXXXX_seed_YYYY`)
  - `frame_index` sequence timeline + `timestamp` duration timeline
  - `/observation.images.exterior` & `/observation.images.wrist` as `EncodedImage`
  - `/observation.state` (9D) & `/action` (8D) as `Scalars` with static `SeriesLines` names
  - `/value_label` & `/pas_vf_progress` as `Scalars`
  - `/task` as static `TextDocument`

Usage:
  python export_lerobot_to_rrd.py \
    --dataset-dir /root/smolvla_tools/datasets/StackCube-v1_clean_s3001-4000_n1000_9d/lerobot_smolvla \
    --output-dir /root/rerun_viz/rrd \
    --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple


STATE_NAMES_9D = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "gripper", "value_token"]
STATE_NAMES_8D = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "gripper"]
ACTION_NAMES_8D = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a_gripper"]


def _detect_media_type(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:2] == b"\xff\xd8":
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _convert_one_episode(args: Tuple[str, str, Dict[str, Any], float, str]) -> Tuple[int, str, int, str]:
    parquet_path_s, out_dir_s, ep_meta, fps, app_id = args
    ep_idx = int(ep_meta["episode_index"])
    seed = ep_meta.get("seed", "na")
    rec_id = f"ep_{ep_idx:06d}_seed_{seed}"
    out_path = Path(out_dir_s) / f"{rec_id}.rrd"
    if out_path.exists() and out_path.stat().st_size > 1024:
        return ep_idx, "skipped", 0, str(out_path)

    import pyarrow.parquet as pq
    import rerun as rr

    table = pq.read_table(parquet_path_s)
    cols = set(table.column_names)
    n_rows = table.num_rows

    tmp_path = out_path.with_suffix(".rrd.tmp")
    rec = rr.RecordingStream(application_id=app_id, recording_id=rec_id)
    rec.save(str(tmp_path))

    # Static metadata & series names
    tasks = ep_meta.get("tasks") or []
    task_str = tasks[0] if tasks else ""
    doc_md = (
        f"# Episode {ep_idx} (seed={seed})\n\n"
        f"- **Task**: {task_str}\n"
        f"- **Frames**: {n_rows} ({n_rows / max(fps, 1e-3):.2f}s @ {fps:g} FPS)\n"
        f"- **Split / Category**: `{ep_meta.get('split', 'train')}` / `{ep_meta.get('category', 'unknown')}`\n"
    )
    rec.log("/task", rr.TextDocument(doc_md, media_type=rr.MediaType.MARKDOWN), static=True)

    state_col = table["observation.state"].to_pylist() if "observation.state" in cols else None
    action_col = table["action"].to_pylist() if "action" in cols else None
    if state_col:
        sdim = len(state_col[0])
        snames = STATE_NAMES_9D if sdim == 9 else (STATE_NAMES_8D if sdim == 8 else [f"s{i}" for i in range(sdim)])
        rec.log("/observation.state", rr.SeriesLines(names=snames), static=True)
    if action_col:
        adim = len(action_col[0])
        anames = ACTION_NAMES_8D if adim == 8 else [f"a{i}" for i in range(adim)]
        rec.log("/action", rr.SeriesLines(names=anames), static=True)

    ext_col = table["observation.images.exterior"].to_pylist() if "observation.images.exterior" in cols else None
    wrist_col = table["observation.images.wrist"].to_pylist() if "observation.images.wrist" in cols else None
    val_col = table["value_label"].to_pylist() if "value_label" in cols else None
    prog_col = table["pas_vf_progress"].to_pylist() if "pas_vf_progress" in cols else None
    fidx_col = table["frame_index"].to_pylist() if "frame_index" in cols else list(range(n_rows))
    ts_col = table["timestamp"].to_pylist() if "timestamp" in cols else [i / fps for i in range(n_rows)]

    for i in range(n_rows):
        rec.set_time("frame_index", sequence=int(fidx_col[i]))
        rec.set_time("timestamp", duration=float(ts_col[i]))

        if ext_col is not None:
            item = ext_col[i]
            raw = item["bytes"] if isinstance(item, dict) else item
            if raw:
                rec.log("/observation.images.exterior", rr.EncodedImage(contents=raw, media_type=_detect_media_type(raw)))
        if wrist_col is not None:
            item = wrist_col[i]
            raw = item["bytes"] if isinstance(item, dict) else item
            if raw:
                rec.log("/observation.images.wrist", rr.EncodedImage(contents=raw, media_type=_detect_media_type(raw)))
        if state_col is not None:
            rec.log("/observation.state", rr.Scalars(state_col[i]))
        if action_col is not None:
            rec.log("/action", rr.Scalars(act_col_i := action_col[i]))
        if val_col is not None:
            rec.log("/value_label", rr.Scalars(float(val_col[i])))
        if prog_col is not None:
            rec.log("/pas_vf_progress", rr.Scalars(float(prog_col[i])))

    rec.flush()
    rec.disconnect()
    del rec
    os.replace(tmp_path, out_path)
    return ep_idx, "ok", n_rows, str(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert LeRobot dataset to per-episode Rerun .rrd files.")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--app-id", default="stackcube_1000")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = all episodes")
    args = parser.parse_args()

    ds = args.dataset_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((ds / "meta/info.json").read_text(encoding="utf-8"))
    fps = float(info.get("fps", 20.0))
    chunks_size = int(info.get("chunks_size", 1000))
    data_tpl = str(info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"))

    ep_metas: List[Dict[str, Any]] = []
    for line in (ds / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ep_metas.append(json.loads(line))
    if args.max_episodes > 0:
        ep_metas = ep_metas[: args.max_episodes]

    tasks = []
    for meta in ep_metas:
        ep_idx = int(meta["episode_index"])
        ep_chunk = ep_idx // chunks_size
        pq_path = ds / data_tpl.format(episode_chunk=ep_chunk, episode_index=ep_idx)
        if pq_path.exists():
            tasks.append((str(pq_path), str(out_dir), meta, fps, args.app_id))

    total = len(tasks)
    print(f"[export_rrd] Dataset={ds} -> Output={out_dir} | episodes={total} workers={args.workers}", flush=True)
    t0 = time.time()
    done = 0
    skipped = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_convert_one_episode, t) for t in tasks]
        for fut in as_completed(futs):
            try:
                ep_idx, status, n_rows, _ = fut.result()
                done += 1
                if status == "skipped":
                    skipped += 1
                if done % 50 == 0 or done == total:
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 1e-3)
                    eta = (total - done) / max(rate, 1e-3)
                    print(
                        f"[export_rrd] {done}/{total} ({done/total*100:.1f}%) "
                        f"skipped={skipped} failed={failed} | {rate:.1f} ep/s | ETA {eta:.0f}s",
                        flush=True,
                    )
            except Exception as exc:
                failed += 1
                print(f"[export_rrd] ERROR: {exc}", flush=True)

    print(f"[export_rrd] DONE total={total} done={done} skipped={skipped} failed={failed} in {time.time()-t0:.1f}s", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
