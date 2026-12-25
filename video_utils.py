"""Dual-camera side-by-side Endfield-UI HUD video rendering for SmolVLA evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from smolvla_tools.endfield_style import HUD_RGB, SAIRA_BOLD, SAIRA_SEMIBOLD, TRI_COLORS_RGB

AnyFont = object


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


def _load_font(size: int = 14, bold: bool = False) -> AnyFont:
    primary = [str(SAIRA_BOLD), str(SAIRA_SEMIBOLD)] if bold else [str(SAIRA_SEMIBOLD), str(SAIRA_BOLD)]
    candidates = primary + [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_mono_font(size: int = 12, bold: bool = True) -> AnyFont:
    """Load a crisp monospace TTF font for zero-jitter tabular step/progress HUD digits."""
    mpl_ttf: List[str] = []
    try:
        import matplotlib

        mpl_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        if bold:
            mpl_ttf = [str(mpl_dir / "DejaVuSansMono-Bold.ttf"), str(mpl_dir / "DejaVuSansMono.ttf")]
        else:
            mpl_ttf = [str(mpl_dir / "DejaVuSansMono.ttf"), str(mpl_dir / "DejaVuSansMono-Bold.ttf")]
    except Exception:
        pass

    sys_mono = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf",
            "/usr/share/fonts/TTF/MesloLGLDZNerdFontMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
            "/usr/share/fonts/TTF/MesloLGMNerdFontMono-Regular.ttf",
        ]
    )
    for candidate in sys_mono + mpl_ttf:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return _load_font(size=size, bold=bold)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: AnyFont) -> int:
    try:
        box = draw.textbbox((0, 0), text, font=font)
        return int(box[2] - box[0])
    except Exception:
        return int(len(text) * 7)


def _draw_tri_bar(draw: ImageDraw.ImageDraw, width: int, height: int = 3) -> None:
    """Draw the 3px Endfield tri-color strip along the top edge."""
    seg = width // 3
    draw.rectangle([0, 0, seg - 1, height - 1], fill=TRI_COLORS_RGB[0])
    draw.rectangle([seg, 0, seg * 2 - 1, height - 1], fill=TRI_COLORS_RGB[1])
    draw.rectangle([seg * 2, 0, width - 1, height - 1], fill=TRI_COLORS_RGB[2])


def _draw_cut_box(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    cut: int,
    fill: Tuple[int, int, int],
    outline: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Draw a sharp 0-radius box with a single bottom-right chamfer cut."""
    pts = [(x0, y0), (x1, y0), (x1, y1 - cut), (x1 - cut, y1), (x0, y1)]
    draw.polygon(pts, fill=fill, outline=outline)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    dash: int = 4,
    gap: int = 3,
) -> None:
    step = dash + gap
    for x in range(x0, x1, step):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=1)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=1)
    for y in range(y0, y1, step):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=1)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=1)


def _draw_diagonal_hatch(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    spacing: int = 8,
) -> None:
    h = y1 - y0
    for offset in range(-h, (x1 - x0) + h, spacing):
        ax, ay = x0 + offset, y1
        bx, by = x0 + offset + h, y0
        # Clip line to box [x0, x1] x [y0, y1]
        if bx < x0 or ax > x1:
            continue
        if ax < x0:
            ay -= x0 - ax
            ax = x0
        if bx > x1:
            by += bx - x1
            bx = x1
        draw.line([(ax, ay), (bx, by)], fill=color, width=1)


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
    """Compose a side-by-side (Exterior | Wrist) frame with an Endfield dark command-bar HUD."""
    ph, pw = int(panel_hw[0]), int(panel_hw[1])
    ext = _ensure_uint8_rgb(exterior_rgb, (ph, pw))
    wri = _ensure_uint8_rgb(wrist_rgb, (ph, pw))

    hud_h = 50
    gap = 4
    # Keep total width/height divisible by 16 for H.264 / libx264 compatibility
    raw_w = pw * 2 + gap
    canvas_w = ((raw_w + 15) // 16) * 16
    raw_h = hud_h + ph
    canvas_h = ((raw_h + 15) // 16) * 16

    canvas = Image.new("RGB", (canvas_w, canvas_h), HUD_RGB["canvas_bg"])
    canvas.paste(Image.fromarray(ext), (0, hud_h))
    canvas.paste(Image.fromarray(wri), (pw + gap, hud_h))

    draw = ImageDraw.Draw(canvas)
    font_main = _load_font(12, bold=True)
    font_mono = _load_mono_font(12, bold=True)
    font_mono_sm = _load_mono_font(10, bold=False)
    font_small = _load_font(10, bold=False)
    font_badge = _load_font(10, bold=True)
    font_seal = _load_font(12, bold=True)

    # Dark command bar + 3px tri-bar along top edge
    draw.rectangle([0, 0, canvas_w - 1, hud_h - 1], fill=HUD_RGB["bar_bg"])
    _draw_tri_bar(draw, canvas_w, height=3)

    # Yellow cut-corner seal [S] on left
    _draw_cut_box(draw, 8, 7, 26, 25, cut=4, fill=HUD_RGB["signal"])
    draw.text((13, 8), "S", fill=HUD_RGB["on_signal"], font=font_seal)

    # Primary telemetry line: wide geometric Saira for task/phase, strict monospace for progress digits
    ratio = min(1.0, max(0.0, float(step) / max(1.0, float(max_steps))))
    pct_val = ratio * 100.0
    cx = 34
    segs = [
        (f"{task_id.upper()} | ", font_main, HUD_RGB["ink"], 8),
        (f"S{seed:04d}", font_mono, HUD_RGB["ink2"], 9),
        (" | ", font_main, HUD_RGB["ink2"], 8),
        (f"{step:03d}/{max_steps:03d}", font_mono, HUD_RGB["ink"], 9),
        (f" ({pct_val:5.1f}%)", font_mono_sm, HUD_RGB["ink2"], 10),
        (f" | {str(phase).upper()}", font_main, HUD_RGB["ink2"], 8),
    ]
    for txt, fnt, col, y_off in segs:
        draw.text((cx, y_off), txt, fill=col, font=fnt)
        cx += _text_width(draw, txt, fnt)

    # Sharp 0-radius Endfield status block on the right (NO red/green pills!)
    status_upper = str(status_text).upper()
    badge_w = max(74, len(status_upper) * 8 + 18)
    bx1 = canvas_w - 8
    bx0 = bx1 - badge_w
    by0, by1 = 7, 25
    if "SUCCESS" in status_upper:
        # Acid yellow fill + deep ink text
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["signal"])
        draw.text((bx0 + 9, by0 + 2), status_upper, fill=HUD_RGB["on_signal"], font=font_badge)
    elif "ERROR" in status_upper:
        # Yellow alert flag + ink outline
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["panel_bg"], outline=HUD_RGB["signal"])
        draw.rectangle([bx0, by0, bx0 + 5, by1], fill=HUD_RGB["signal"])
        draw.text((bx0 + 10, by0 + 2), status_upper, fill=HUD_RGB["ink"], font=font_badge)
    elif "FAIL" in status_upper:
        # Dashed secondary outline (never red!)
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["panel_bg"])
        _draw_dashed_rect(draw, bx0, by0, bx1, by1, HUD_RGB["ink2"])
        draw.text((bx0 + 12, by0 + 2), status_upper, fill=HUD_RGB["ink2"], font=font_badge)
    else:
        # Active running: solid crisp ink outline + small yellow tick square
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["panel_bg"], outline=HUD_RGB["ink"])
        draw.rectangle([bx0 + 6, by0 + 6, bx0 + 11, by0 + 11], fill=HUD_RGB["signal"])
        draw.text((bx0 + 16, by0 + 2), status_upper, fill=HUD_RGB["ink"], font=font_badge)

    # Camera sub-label strip
    draw.line([(0, 29), (canvas_w - 1, 29)], fill=HUD_RGB["rule"], width=1)
    draw.text((10, 32), "// 01  EXTERIOR CAM", fill=HUD_RGB["ink2"], font=font_small)
    draw.text((pw + gap + 10, 32), "// 02  WRIST CAM", fill=HUD_RGB["ink2"], font=font_small)

    # Live 3px progress trace rail at bottom edge of command bar
    rail_y0, rail_y1 = hud_h - 3, hud_h - 1
    draw.rectangle([0, rail_y0, canvas_w - 1, rail_y1], fill=HUD_RGB["chip"])
    fill_w = int(round(canvas_w * ratio))
    if fill_w > 0:
        draw.rectangle([0, rail_y0, fill_w - 1, rail_y1], fill=HUD_RGB["signal"])

    # Clean vertical divider hairline between cameras
    draw.rectangle([pw, hud_h, pw + gap - 1, canvas_h - 1], fill=HUD_RGB["bar_bg"])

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
    accent_rgb: Tuple[int, int, int] = (255, 250, 0),
    success: Optional[bool] = None,
) -> np.ndarray:
    """Create an Endfield-UI industrial transition card for concatenated overview videos."""
    img = Image.new("RGB", (width, height), HUD_RGB["canvas_bg"])
    draw = ImageDraw.Draw(img)

    # Top 3px tri-color strip
    _draw_tri_bar(draw, width, height=3)

    # Subtle 45-degree diagonal hatch band along bottom edge
    hatch_h = max(24, height // 8)
    _draw_diagonal_hatch(draw, 0, height - hatch_h, width - 1, height - 1, HUD_RGB["hatch"], spacing=9)
    draw.line([(0, height - hatch_h), (width - 1, height - hatch_h)], fill=HUD_RGB["rule"], width=1)

    # Top-left thick ink/signal tab inside panel frame
    pad = 24
    panel_top = 34
    panel_bot = height - hatch_h - 18
    draw.rectangle([pad, panel_top, width - pad, panel_bot], fill=HUD_RGB["panel_bg"], outline=HUD_RGB["rule"])
    tab_color = HUD_RGB["signal"] if success else HUD_RGB["ink"]
    draw.rectangle([pad, panel_top, pad + max(48, (width - 2 * pad) // 7), panel_top + 4], fill=tab_color)

    font_eye = _load_font(10, bold=False)
    font_big = _load_font(18, bold=True)
    font_sub = _load_mono_font(11, bold=False)
    font_tag = _load_font(11, bold=True)

    draw.text((pad + 18, panel_top + 18), "// CLOSED-LOOP EVALUATION RECORD", fill=HUD_RGB["ink2"], font=font_eye)
    draw.text((pad + 18, panel_top + 40), str(title).upper(), fill=HUD_RGB["ink"], font=font_big)
    draw.line([(pad + 18, panel_top + 74), (width - pad - 18, panel_top + 74)], fill=HUD_RGB["rule"], width=1)
    draw.text((pad + 18, panel_top + 86), str(subtitle).upper(), fill=HUD_RGB["ink2"], font=font_sub)

    # Outcome stamp (acid yellow fill for SUCCESS, dashed outline for FAIL — no red/green!)
    if success is not None:
        tag = "SUCCESS" if success else "FAIL"
        tw = 78 if success else 58
        tx1 = width - pad - 18
        tx0 = tx1 - tw
        ty0, ty1 = panel_top + 16, panel_top + 36
        if success:
            draw.rectangle([tx0, ty0, tx1, ty1], fill=HUD_RGB["signal"])
            draw.text((tx0 + 11, ty0 + 4), tag, fill=HUD_RGB["on_signal"], font=font_tag)
        else:
            _draw_dashed_rect(draw, tx0, ty0, tx1, ty1, HUD_RGB["ink2"])
            draw.text((tx0 + 13, ty0 + 4), tag, fill=HUD_RGB["ink2"], font=font_tag)

    return np.asarray(img, dtype=np.uint8)


def stitch_overview_video(
    episode_frames: Sequence[Tuple[str, bool, List[np.ndarray]]],
    output_path: Path,
    fps: int = 20,
    card_frames: int = 12,
) -> Optional[Path]:
    """Concatenate per-episode HUD videos with brief Endfield transition title cards."""
    if not episode_frames:
        return None
    all_frames: List[np.ndarray] = []
    for label, succ, frames in episode_frames:
        if not frames:
            continue
        h, w = frames[0].shape[:2]
        sec = len(frames) / max(1.0, float(fps))
        card = make_title_card(
            width=w,
            height=h,
            title=label,
            subtitle=f"OUTCOME: {'SUCCESS' if succ else 'FAIL'}  |  FRAMES: {len(frames)}  |  {sec:.2f} S",
            accent_rgb=HUD_RGB["signal"] if succ else HUD_RGB["ink2"],
            success=bool(succ),
        )
        all_frames.extend([card] * max(1, int(card_frames)))
        all_frames.extend(frames)
    if not all_frames:
        return None
    return write_mp4_video(all_frames, output_path=output_path, fps=fps)
