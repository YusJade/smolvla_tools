"""Shared Endfield UI industrial visual tokens and drawing helpers for smolvla_tools.

Variant: standard (yellow / neutral / standard / crisp hairlines, 0 border-radius).
Rules enforced across all matplotlib figures and PIL video HUDs:
  - Off-white paper (#F4F4F2) + white panel (#FFFFFF) + deep ink (#161616) in light theme;
    complete dark theme (#191919 paper / #222222 panel / #EDEDED ink).
  - Single acid yellow accent (#FFFA00) fill-only with ink text (#161616); never yellow lines on white.
  - Zero red/green traffic-light encoding in charts or status badges.
  - Sharp 0-radius geometry, 1px hairline rules, 5px ink top-left panel tabs, 3px top tri-bar.
  - Wide geometric Latin font (self-hosted Saira) paired with clean sans-serif.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
SAIRA_REGULAR = FONTS_DIR / "Saira-Regular.ttf"
SAIRA_SEMIBOLD = FONTS_DIR / "Saira-SemiBold.ttf"
SAIRA_BOLD = FONTS_DIR / "Saira-Bold.ttf"
SAIRA_FONT_PATH = SAIRA_SEMIBOLD

# Tri-bar accent strip (magenta / acid yellow / mint — 3px top edge only)
TRI_COLORS_HEX = ("#FF00F0", "#FFFA00", "#00FFA2")
TRI_COLORS_RGB = ((255, 0, 240), (255, 250, 0), (0, 255, 162))

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "paper": "#F4F4F2",
        "panel": "#FFFFFF",
        "ink": "#161616",
        "ink2": "#5C5C5C",
        "rule": "#D9D9D6",
        "chip": "#E4E4E0",
        "raw": "#C8C8C3",
        "signal": "#FFFA00",
        "on_signal": "#161616",
        "trace": "#161616",
        "fill_soft": "#EBEBE7",
    },
    "dark": {
        "paper": "#191919",
        "panel": "#222222",
        "ink": "#EDEDED",
        "ink2": "#A3A3A3",
        "rule": "#353535",
        "chip": "#2E2E2E",
        "raw": "#4A4A4A",
        "signal": "#FFFA00",
        "on_signal": "#161616",
        "trace": "#FFFA00",
        "fill_soft": "#2B2B2B",
    },
}

# Dark command bar RGB palette for video HUD & overview title cards
HUD_RGB: Dict[str, Tuple[int, int, int]] = {
    "bar_bg": (22, 22, 22),
    "panel_bg": (34, 34, 34),
    "canvas_bg": (25, 25, 25),
    "ink": (237, 237, 237),
    "ink2": (163, 163, 163),
    "rule": (53, 53, 53),
    "chip": (46, 46, 46),
    "signal": (255, 250, 0),
    "on_signal": (22, 22, 22),
    "hatch": (44, 44, 44),
}

_FONT_REGISTERED = False


def get_theme(theme: str = "light") -> Dict[str, str]:
    return THEMES["dark"] if str(theme).lower() == "dark" else THEMES["light"]


def register_matplotlib_fonts() -> str:
    """Register self-hosted static Saira Regular/SemiBold/Bold fonts with Matplotlib."""
    global _FONT_REGISTERED
    from matplotlib import font_manager

    font_files = [p for p in (SAIRA_REGULAR, SAIRA_SEMIBOLD, SAIRA_BOLD) if p.is_file()]
    if not _FONT_REGISTERED and font_files:
        for fp in font_files:
            try:
                font_manager.fontManager.addfont(str(fp))
            except Exception:
                pass
        _FONT_REGISTERED = True
    if font_files:
        try:
            prop = font_manager.FontProperties(fname=str(font_files[0]))
            return prop.get_name()
        except Exception:
            pass
    return "DejaVu Sans"


def apply_matplotlib_style(theme: str = "light") -> Dict[str, str]:
    """Configure global matplotlib rcParams for crisp Endfield industrial plots."""
    import matplotlib as mpl

    t = get_theme(theme)
    family = register_matplotlib_fonts()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family, "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": t["paper"],
            "axes.facecolor": t["panel"],
            "axes.edgecolor": t["rule"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": t["ink2"],
            "axes.titlecolor": t["ink"],
            "xtick.color": t["ink2"],
            "ytick.color": t["ink2"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "grid.color": t["rule"],
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "grid.alpha": 0.9,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.facecolor": t["paper"],
            "legend.edgecolor": t["rule"],
            "legend.framealpha": 1.0,
            "legend.fontsize": 8.0,
            "legend.borderpad": 0.45,
            "legend.handlelength": 1.8,
            "text.color": t["ink"],
        }
    )
    return t


def draw_figure_chrome(
    fig,
    *,
    eyebrow: str,
    title: str,
    meta_right: str,
    theme: str = "light",
) -> None:
    """Draw the Endfield top 3px tri-bar, eyebrow/title header, and 1px hairline rule."""
    from matplotlib.patches import Rectangle

    t = get_theme(theme)
    # 3px-equivalent top tri-color bar (magenta / yellow / mint)
    bar_h = 0.0065
    for idx, color in enumerate(TRI_COLORS_HEX):
        fig.add_artist(
            Rectangle(
                (idx / 3.0, 1.0 - bar_h),
                1.0 / 3.0 + 0.001,
                bar_h,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="none",
                zorder=20,
                clip_on=False,
            )
        )

    # Header eyebrow + bold title + right-aligned tabular metadata
    fig.text(
        0.045,
        0.968,
        f"// {eyebrow.upper()}",
        fontsize=8.0,
        fontweight="bold",
        color=t["ink2"],
        ha="left",
        va="top",
    )
    fig.text(
        0.045,
        0.946,
        title,
        fontsize=14.0,
        fontweight="bold",
        color=t["ink"],
        ha="left",
        va="top",
    )
    if meta_right:
        fig.text(
            0.955,
            0.944,
            meta_right,
            fontsize=8.0,
            fontweight="bold",
            fontfamily="monospace",
            color=t["ink2"],
            ha="right",
            va="top",
        )

    # 1px divider hairline under header
    fig.add_artist(
        Rectangle(
            (0.045, 0.902),
            0.910,
            0.0016,
            transform=fig.transFigure,
            facecolor=t["rule"],
            edgecolor="none",
            zorder=10,
        )
    )


def style_panel_axis(
    ax,
    *,
    code: str,
    label: str,
    right_note: str = "",
    theme: str = "light",
    tab_right: bool = False,
) -> None:
    """Style a matplotlib Axes like an Endfield .ef-panel (5px ink top tab, hairlines, eyebrow)."""
    from matplotlib.patches import Rectangle

    t = get_theme(theme)
    ax.set_facecolor(t["panel"])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_color(t["rule"])
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(axis="both", which="both", length=3, width=0.8, color=t["rule"], labelcolor=t["ink2"])
    ax.grid(True, axis="y", color=t["rule"], linestyle="-", linewidth=0.75, alpha=0.95)
    ax.grid(True, axis="x", color=t["rule"], linestyle=":", linewidth=0.65, alpha=0.7)
    ax.set_axisbelow(True)

    # Signature 5px thick ink top tab (14% of panel width)
    tab_w = 0.14
    tab_x = 1.0 - tab_w if tab_right else 0.0
    ax.add_patch(
        Rectangle(
            (tab_x, 1.0),
            tab_w,
            0.022,
            transform=ax.transAxes,
            facecolor=t["ink"],
            edgecolor="none",
            clip_on=False,
            zorder=15,
        )
    )

    # Panel eyebrow + title sitting cleanly above top spine
    ax.text(
        0.0,
        1.046,
        f"// {code.upper()}",
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="semibold",
        color=t["ink2"],
        ha="left",
        va="bottom",
    )
    ax.text(
        0.0 + min(0.28, max(0.14, len(code) * 0.0155 + 0.055)),
        1.042,
        label,
        transform=ax.transAxes,
        fontsize=9.6,
        fontweight="bold",
        color=t["ink"],
        ha="left",
        va="bottom",
    )
    if right_note:
        ax.text(
            1.0,
            1.045,
            right_note,
            transform=ax.transAxes,
            fontsize=7.6,
            fontweight="bold",
            fontfamily="monospace",
            color=t["ink2"],
            ha="right",
            va="bottom",
        )


def draw_signal_callout(ax, x: float, y: float, text: str, *, theme: str = "light", xytext=(10, 14)) -> None:
    """Draw an Endfield acid-yellow filled callout flag with ink text (0 border-radius)."""
    t = get_theme(theme)
    ax.annotate(
        text,
        xy=(x, y),
        xytext=xytext,
        textcoords="offset points",
        fontsize=7.6,
        fontweight="bold",
        fontfamily="monospace",
        color=t["on_signal"],
        bbox=dict(
            boxstyle="square,pad=0.32",
            facecolor=t["signal"],
            edgecolor=t["ink"],
            linewidth=0.9,
        ),
        arrowprops=dict(
            arrowstyle="-",
            color=t["ink"],
            linewidth=0.9,
        ),
        zorder=12,
    )
