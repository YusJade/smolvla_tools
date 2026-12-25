"""Dual-camera side-by-side light-paper HUD video rendering for SmolVLA evaluation (eval-media-hud v0.2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from smolvla_tools.endfield_style import HUD_RGB, SAIRA_BOLD, SAIRA_REGULAR, SAIRA_SEMIBOLD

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


def _load_font(size: int = 12, bold: bool = False) -> AnyFont:
    primary = (
        [str(SAIRA_BOLD), str(SAIRA_SEMIBOLD)]
        if bold
        else [str(SAIRA_SEMIBOLD), str(SAIRA_REGULAR), str(SAIRA_BOLD)]
    )
    candidates = primary + [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_mono_font(size: int = 11, bold: bool = True) -> AnyFont:
    """Load a crisp monospace TTF font for zero-jitter tabular step/progress HUD digits."""
    mpl_ttf: List[str] = []
    try:
        import matplotlib

        mpl_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        mpl_ttf = (
            [str(mpl_dir / "DejaVuSansMono-Bold.ttf"), str(mpl_dir / "DejaVuSansMono.ttf")]
            if bold
            else [str(mpl_dir / "DejaVuSansMono.ttf"), str(mpl_dir / "DejaVuSansMono-Bold.ttf")]
        )
    except Exception:
        pass

    sys_mono = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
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


def _draw_status_badge(
    draw: ImageDraw.ImageDraw,
    bx1: int,
    by0: int,
    by1: int,
    status_text: str,
    font: AnyFont,
) -> int:
    s = str(status_text).upper()
    tw = _text_width(draw, s, font)
    dot_extra = 10 if ("SUCCESS" not in s and "FAIL" not in s and "ERROR" not in s) else 0
    bw = max(66, tw + 16 + dot_extra)
    bx0 = bx1 - bw
    if "SUCCESS" in s:
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["signal"], outline=HUD_RGB["ink"])
        draw.text((bx0 + (bw - tw) // 2, by0 + 2), s, fill=HUD_RGB["on_signal"], font=font)
    elif "ERROR" in s:
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["panel_bg"], outline=HUD_RGB["ink"])
        draw.rectangle([bx0, by0, bx0 + 5, by1], fill=HUD_RGB["signal"], outline=HUD_RGB["ink"])
        draw.text((bx0 + 10, by0 + 2), s, fill=HUD_RGB["ink"], font=font)
    elif "FAIL" in s:
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["panel_bg"])
        _draw_dashed_rect(draw, bx0, by0, bx1, by1, HUD_RGB["ink2"])
        draw.text((bx0 + (bw - tw) // 2, by0 + 2), s, fill=HUD_RGB["ink2"], font=font)
    else:
        draw.rectangle([bx0, by0, bx1, by1], fill=HUD_RGB["panel_bg"], outline=HUD_RGB["ink"])
        draw.rectangle([bx0 + 6, by0 + 5, bx0 + 11, by0 + 10], fill=HUD_RGB["signal"], outline=HUD_RGB["ink"])
        draw.text((bx0 + 16, by0 + 2), s, fill=HUD_RGB["ink"], font=font)
    return bx0


def _draw_cam_corner_tag(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: AnyFont) -> None:
    w = _text_width(draw, text, font) + 10
    h = 15
    draw.rectangle([x, y, x + w, y + h], fill=HUD_RGB["panel_bg"], outline=HUD_RGB["rule"])
    draw.rectangle([x, y, x + 3, y + h], fill=HUD_RGB["ink"])
    draw.text((x + 6, y + 2), text, fill=HUD_RGB["ink"], font=font)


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
    """Compose a slim 32px light-paper single-row dual-cam HUD frame (mod-16, no tri-bar)."""
    ph, pw = int(panel_hw[0]), int(panel_hw[1])
    ext = _ensure_uint8_rgb(exterior_rgb, (ph, pw))
    wri = _ensure_uint8_rgb(wrist_rgb, (ph, pw))

    hud_h = 32
    gap = 4
    pad_x = 6
    cam_y = hud_h + 6
    canvas_w = ((pad_x * 2 + pw * 2 + gap + 15) // 16) * 16
    canvas_h = ((cam_y + ph + 6 + 15) // 16) * 16
    left_x = max(pad_x, (canvas_w - (pw * 2 + gap)) // 2)

    canvas = Image.new("RGB", (canvas_w, canvas_h), HUD_RGB["canvas_bg"])
    canvas.paste(Image.fromarray(ext), (left_x, cam_y))
    canvas.paste(Image.fromarray(wri), (left_x + pw + gap, cam_y))

    draw = ImageDraw.Draw(canvas)
    font_main = _load_font(11, bold=True)
    font_mono = _load_mono_font(11, bold=True)
    font_mono_sm = _load_mono_font(10, bold=False)
    font_badge = _load_font(9, bold=True)
    font_tag = _load_mono_font(9, bold=True)

    # Slim 32px white single-row header (no tri-bar, no heavy dark banner)
    draw.rectangle([0, 0, canvas_w - 1, hud_h - 1], fill=HUD_RGB["bar_bg"])
    draw.line([(0, hud_h - 1), (canvas_w - 1, hud_h - 1)], fill=HUD_RGB["rule"], width=1)
    draw.rectangle([0, 0, 4, hud_h - 3], fill=HUD_RGB["ink"])

    ratio = min(1.0, max(0.0, float(step) / max(1.0, float(max_steps))))
    pct_val = ratio * 100.0
    cx = 12
    for txt, fnt, col, y_off in (
        (task_id.upper(), font_main, HUD_RGB["ink"], 6),
        (" | ", font_main, HUD_RGB["rule"], 6),
        (f"S{int(seed):04d}", font_mono, HUD_RGB["ink2"], 8),
        (" | ", font_main, HUD_RGB["rule"], 6),
        (f"{int(step):03d}/{int(max_steps):03d}", font_mono, HUD_RGB["ink"], 8),
        (f" {pct_val:5.1f}%", font_mono_sm, HUD_RGB["ink2"], 9),
        (f" | {str(phase).upper()}", font_main, HUD_RGB["ink2"], 6),
    ):
        draw.text((cx, y_off), txt, fill=col, font=fnt)
        cx += _text_width(draw, txt, fnt)

    status_upper = str(status_text).upper()
    _draw_status_badge(draw, canvas_w - 8, 6, 22, status_upper, font_badge)

    # Integrated 2px progress rail along bottom edge of header
    draw.rectangle([0, hud_h - 3, canvas_w - 1, hud_h - 1], fill=HUD_RGB["chip"])
    fill_w = int(round(canvas_w * ratio))
    if fill_w > 0:
        is_ok = "SUCCESS" in status_upper
        draw.rectangle([0, hud_h - 3, fill_w - 1, hud_h - 1], fill=HUD_RGB["signal"] if is_ok else HUD_RGB["ink"])
        if is_ok:
            draw.line([(0, hud_h - 4), (fill_w - 1, hud_h - 4)], fill=HUD_RGB["ink"], width=1)

    # Camera hairlines + compact in-frame corner tags
    for x0, lbl in ((left_x, "01 EXT"), (left_x + pw + gap, "02 WRIST")):
        draw.rectangle([x0 - 1, cam_y - 1, x0 + pw, cam_y + ph], outline=HUD_RGB["rule"])
        _draw_cam_corner_tag(draw, x0 + 6, cam_y + 6, lbl, font_tag)

    return np.asarray(canvas, dtype=np.uint8)


def write_mp4_video(frames: Sequence[np.ndarray], output_path: Path, fps: int = 20) -> Path:
    """Write RGB uint8 frames to an MP4 video (imageio -> ffmpeg CLI -> OpenCV fallback)."""
    import shutil
    import subprocess

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("Cannot write MP4 video from empty frame list.")

    try:
        import imageio.v2 as imageio

        with imageio.get_writer(str(output_path), fps=int(fps), codec="libx264", quality=8) as writer:
            for fr in frames:
                writer.append_data(np.asarray(fr, dtype=np.uint8))
        return output_path
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        first = np.asarray(frames[0], dtype=np.uint8)
        h, w = int(first.shape[0]), int(first.shape[1])
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(int(fps)), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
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
    *,
    kpis: Optional[Sequence[Tuple[str, str]]] = None,
    budget_ratio: Optional[float] = None,
    start_rgb: Optional[np.ndarray] = None,
    final_rgb: Optional[np.ndarray] = None,
    start_tag: str = "START  T=000",
    final_tag: str = "FINAL",
) -> np.ndarray:
    """Create a full-canvas light-paper split transition card (Left KPI ledger + Right start/final thumbs)."""
    img = Image.new("RGB", (width, height), HUD_RGB["canvas_bg"])
    draw = ImageDraw.Draw(img)
    pad = 12
    draw.rectangle([pad, pad, width - pad - 1, height - pad - 1], fill=HUD_RGB["panel_bg"], outline=HUD_RGB["rule"])

    tab_col = HUD_RGB["signal"] if success else HUD_RGB["ink"]
    draw.rectangle([pad, pad, pad + 64, pad + 4], fill=tab_col)
    if success:
        draw.line([(pad, pad + 4), (pad + 64, pad + 4)], fill=HUD_RGB["ink"], width=1)

    has_thumbs = start_rgb is not None or final_rgb is not None
    split_x = int(width * 0.54) if has_thumbs else (width - pad - 14)
    if has_thumbs:
        draw.line([(split_x, pad + 10), (split_x, height - pad - 10)], fill=HUD_RGB["rule"], width=1)

    lx = pad + 14
    lw = split_x - lx - 12

    # Parse clean seed/episode heading when passed "Episode 0 | StackCube-v1 | seed=2001"
    m_ep = re.search(r"Episode\s+(\d+)", str(title), re.IGNORECASE)
    m_seed = re.search(r"seed[=\s]+(\d+)", str(title), re.IGNORECASE)
    eyebrow = f"// EPISODE {int(m_ep.group(1)):02d}  |  CLOSED-LOOP EVAL" if m_ep else "// CLOSED-LOOP EVALUATION"
    big_head = f"SEED {int(m_seed.group(1)):04d}" if m_seed else str(title).upper()[:24]
    sub_head = str(title).split("|")[1].strip().upper() if "|" in str(title) else str(subtitle).upper()[:34]

    draw.text((lx, pad + 14), eyebrow, fill=HUD_RGB["ink2"], font=_load_mono_font(9, True))
    draw.text((lx, pad + 30), big_head, fill=HUD_RGB["ink"], font=_load_font(22 if has_thumbs else 18, bold=True))
    draw.text((lx, pad + 60), sub_head, fill=HUD_RGB["ink2"], font=_load_font(10, bold=False))
    if success is not None:
        _draw_status_badge(draw, split_x - 12, pad + 32, pad + 52, "SUCCESS" if success else "FAIL", _load_font(10, bold=True))

    draw.line([(lx, pad + 80), (split_x - 12, pad + 80)], fill=HUD_RGB["ink"], width=1)

    kpi_items = list(kpis or [])
    if kpi_items:
        col_w = max(80, lw // 2)
        for ki, (kl, kv) in enumerate(kpi_items[:4]):
            col, row = ki % 2, ki // 2
            kx = lx + col * col_w
            ky = pad + 92 + row * 50
            draw.text((kx, ky), str(kl).upper(), fill=HUD_RGB["ink2"], font=_load_font(9, bold=False))
            draw.text((kx, ky + 15), str(kv), fill=HUD_RGB["ink"], font=_load_mono_font(11, bold=True))
            if row == 0 and len(kpi_items) > 2:
                draw.line([(kx, ky + 39), (kx + col_w - 8, ky + 39)], fill=HUD_RGB["chip"], width=1)
    else:
        draw.text((lx, pad + 96), str(subtitle).upper(), fill=HUD_RGB["ink2"], font=_load_mono_font(10, bold=False))

    if budget_ratio is not None:
        ratio = min(1.0, max(0.0, float(budget_ratio)))
        by = height - pad - 46
        draw.text((lx, by), "STEP BUDGET USED", fill=HUD_RGB["ink2"], font=_load_font(9, bold=False))
        pct_s = f"{ratio * 100:5.1f}%"
        draw.text(
            (split_x - 12 - _text_width(draw, pct_s, _load_mono_font(10, True)), by),
            pct_s,
            fill=HUD_RGB["ink"],
            font=_load_mono_font(10, True),
        )
        ry = by + 16
        draw.rectangle([lx, ry, split_x - 12, ry + 8], fill=HUD_RGB["chip"], outline=HUD_RGB["rule"])
        fw = int(round((split_x - 12 - lx) * ratio))
        if fw > 0:
            draw.rectangle([lx, ry, lx + fw, ry + 8], fill=HUD_RGB["signal"] if success else HUD_RGB["ink"])
            if success:
                draw.rectangle([lx, ry, lx + fw, ry + 8], outline=HUD_RGB["ink"])

    if has_thumbs:
        rx = split_x + 12
        rw = width - pad - 12 - rx
        avail_h = height - pad * 2 - 20
        thumbs = [(arr, lbl) for arr, lbl in ((start_rgb, start_tag), (final_rgb, final_tag)) if arr is not None]
        thumb_h = (avail_h - 10 * (len(thumbs) - 1)) // max(1, len(thumbs))
        f_tag = _load_mono_font(9, True)
        for ti, (arr, lbl) in enumerate(thumbs):
            ty = pad + 10 + ti * (thumb_h + 10)
            pil = Image.fromarray(_ensure_uint8_rgb(arr, (arr.shape[0], arr.shape[1])))
            scale = max(rw / pil.width, thumb_h / pil.height)
            nw, nh = int(round(pil.width * scale)), int(round(pil.height * scale))
            pil = pil.resize((nw, nh), Image.BILINEAR)
            c_left = (nw - rw) // 2
            c_top = (nh - thumb_h) // 2
            pil = pil.crop((c_left, c_top, c_left + rw, c_top + thumb_h))
            img.paste(pil, (rx, ty))
            draw.rectangle([rx, ty, rx + rw - 1, ty + thumb_h - 1], outline=HUD_RGB["rule"])
            _draw_cam_corner_tag(draw, rx + 6, ty + 6, lbl, f_tag)

    return np.asarray(img, dtype=np.uint8)


def _crop_exterior_from_hud(frame: np.ndarray) -> np.ndarray:
    """Extract the left exterior camera viewport from a composed dual-cam HUD frame."""
    h, w = frame.shape[:2]
    y0 = min(38, h // 6)
    y1 = min(h - 6, y0 + 256)
    x0 = 6
    x1 = min(w // 2 - 2, x0 + 256)
    if y1 - y0 >= 64 and x1 - x0 >= 64:
        return frame[y0:y1, x0:x1]
    return frame


def stitch_overview_video(
    episode_frames: Sequence[Tuple[str, bool, List[np.ndarray]]],
    output_path: Path,
    fps: int = 20,
    card_frames: int = 12,
    max_steps: int = 260,
) -> Optional[Path]:
    """Concatenate per-episode HUD videos with full-canvas split light transition cards."""
    if not episode_frames:
        return None
    all_frames: List[np.ndarray] = []
    for label, succ, frames in episode_frames:
        if not frames:
            continue
        h, w = frames[0].shape[:2]
        n_fr = len(frames)
        sec = n_fr / max(1.0, float(fps))
        start_ext = _crop_exterior_from_hud(frames[0])
        final_ext = _crop_exterior_from_hud(frames[-1])
        card = make_title_card(
            width=w,
            height=h,
            title=label,
            subtitle=f"OUTCOME: {'SUCCESS' if succ else 'FAIL'}  |  FRAMES: {n_fr:03d}  |  {sec:5.2f} S",
            success=bool(succ),
            kpis=[
                ("FRAMES", f"{n_fr:03d} / {max_steps:03d}"),
                ("DURATION", f"{sec:5.2f} s"),
                ("OUTCOME", "SUCCESS" if succ else "FAIL"),
                ("FPS", f"{int(fps)} Hz"),
            ],
            budget_ratio=min(1.0, n_fr / max(1.0, float(max_steps))),
            start_rgb=start_ext,
            final_rgb=final_ext,
            start_tag="START  T=000",
            final_tag=f"FINAL  T={n_fr:03d}",
        )
        all_frames.extend([card] * max(1, int(card_frames)))
        all_frames.extend(frames)
    if not all_frames:
        return None
    return write_mp4_video(all_frames, output_path=output_path, fps=fps)
