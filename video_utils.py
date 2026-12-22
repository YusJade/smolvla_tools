"""Dual-camera side-by-side HUD video rendering for SmolVLA evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _ensure_uint8_rgb(img: np.ndarray, target_hw: Tuple[int, int] = (256, 256)) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.05:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    th, tw = int(target_hw[0]), int(target_hw[1])
    if arr.shape[0] != th or arr.shape[1] != tw:
        arr = np.asarray(Image.fromarray(arr).resize((tw, th), Image.BILINEAR), dtype=np.uint8)
    return arr


def _load_font(size: int = 14) -> AnyFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


AnyFont = object


def compose_dual_cam_frame(
    exterior_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    task_id: str,
    seed: int,
    step: int,
    max_steps: int,
    phase: str = "NOMINAL",
    status_text: str = "RUNNING",
    panel_hw: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Compose a side-by-side (Exterior | Wrist) frame with a crisp top HUD bar."""
    ph, pw = int(panel_hw[0]), int(panel_hw[1])
    ext = _ensure_uint8_rgb(exterior_rgb, (ph, pw))
    wri = _ensure_uint8_rgb(wrist_rgb, (ph, pw))

    hud_h = 44
    gap = 4
    # Keep total width/height divisible by 16 for H.264 / libx264 compatibility
    raw_w = pw * 2 + gap
    canvas_w = ((raw_w + 15) // 16) * 16
    raw_h = hud_h + ph
    canvas_h = ((raw_h + 15) // 16) * 16

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 28))
    canvas.paste(Image.fromarray(ext), (0, hud_h))
    canvas.paste(Image.fromarray(wri), (pw + gap, hud_h))

    draw = ImageDraw.Draw(canvas)
    font_main = _load_font(13)
    font_small = _load_font(11)

    # Top HUD bar background
    draw.rectangle([0, 0, canvas_w, hud_h - 1], fill=(24, 29, 38))
    draw.line([0, hud_h - 1, canvas_w, hud_h - 1], fill=(60, 72, 90), width=1)

    header_left = f"{task_id} | seed={seed} | step={step:03d}/{max_steps:03d} | {phase}"
    draw.text((10, 6), header_left, fill=(235, 240, 248), font=font_main)

    # Status badge on the right
    status_upper = str(status_text).upper()
    if "SUCCESS" in status_upper:
        badge_bg = (22, 163, 74)
    elif "FAIL" in status_upper:
        badge_bg = (220, 38, 38)
    elif "ERROR" in status_upper:
        badge_bg = (217, 119, 6)
    else:
        badge_bg = (37, 99, 235)

    badge_w = max(72, len(status_upper) * 8 + 16)
    bx0 = canvas_w - badge_w - 8
    draw.rounded_rectangle([bx0, 5, canvas_w - 8, 25], radius=4, fill=badge_bg)
    draw.text((bx0 + 8, 8), status_upper, fill=(255, 255, 255), font=font_small)

    # Camera sub-labels
    draw.text((10, 27), "EXTERIOR CAM", fill=(148, 163, 184), font=font_small)
    draw.text((pw + gap + 10, 27), "WRIST CAM", fill=(148, 163, 184), font=font_small)

    return np.asarray(canvas, dtype=np.uint8)


def write_mp4_video(frames: Sequence[np.ndarray], output_path: Path, fps: int = 20) -> Path:
    """Write RGB uint8 frames to an MP4 video (imageio -> ffmpeg CLI -> OpenCV fallback)."""
    import shutil
    import subprocess

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("Cannot write MP4 video from empty frame list.")

    # 1) Try imageio (when imageio-ffmpeg or pyav is installed)
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(str(output_path), fps=int(fps), codec="libx264", quality=8) as writer:
            for fr in frames:
                writer.append_data(np.asarray(fr, dtype=np.uint8))
        return output_path
    except Exception:
        pass

    # 2) Fallback: pipe raw RGB24 frames directly to system ffmpeg
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        first = np.asarray(frames[0], dtype=np.uint8)
        h, w = int(first.shape[0]), int(first.shape[1])
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(int(fps)),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in frames:
                proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            rc = proc.wait()
            if rc == 0 and output_path.is_file() and output_path.stat().st_size > 0:
                return output_path
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr_bytes.decode('utf-8', 'ignore')}")
        except Exception:
            proc.kill()
            raise

    # 3) Last fallback: OpenCV VideoWriter
    try:
        import cv2  # type: ignore

        first = np.asarray(frames[0], dtype=np.uint8)
        h, w = int(first.shape[0]), int(first.shape[1])
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(output_path), fourcc, float(fps), (w, h))
        try:
            for fr in frames:
                vw.write(cv2.cvtColor(np.asarray(fr, dtype=np.uint8), cv2.COLOR_RGB2BGR))
        finally:
            vw.release()
        if output_path.is_file() and output_path.stat().st_size > 0:
            return output_path
    except Exception:
        pass

    raise RuntimeError(
        "Unable to encode MP4 video. Install `imageio-ffmpeg` (`pip install imageio-ffmpeg`) "
        "or ensure `ffmpeg` is available on PATH."
    )


def make_title_card(
    width: int,
    height: int,
    title: str,
    subtitle: str,
    accent_rgb: Tuple[int, int, int] = (37, 99, 235),
) -> np.ndarray:
    """Create a brief transition card for concatenated overview videos."""
    img = Image.new("RGB", (width, height), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 6], fill=accent_rgb)
    font_big = _load_font(18)
    font_sub = _load_font(13)
    draw.text((24, height // 2 - 22), title, fill=(241, 245, 249), font=font_big)
    draw.text((24, height // 2 + 8), subtitle, fill=(148, 163, 184), font=font_sub)
    return np.asarray(img, dtype=np.uint8)


def stitch_overview_video(
    episode_frames: Sequence[Tuple[str, bool, List[np.ndarray]]],
    output_path: Path,
    fps: int = 20,
    card_frames: int = 12,
) -> Optional[Path]:
    """Concatenate per-episode HUD videos with brief episode title cards."""
    if not episode_frames:
        return None
    all_frames: List[np.ndarray] = []
    for label, succ, frames in episode_frames:
        if not frames:
            continue
        h, w = frames[0].shape[:2]
        accent = (22, 163, 74) if succ else (220, 38, 38)
        card = make_title_card(
            width=w,
            height=h,
            title=label,
            subtitle=f"Outcome: {'SUCCESS' if succ else 'FAIL'} | Frames: {len(frames)}",
            accent_rgb=accent,
        )
        all_frames.extend([card] * max(1, int(card_frames)))
        all_frames.extend(frames)
    if not all_frames:
        return None
    return write_mp4_video(all_frames, output_path=output_path, fps=fps)
