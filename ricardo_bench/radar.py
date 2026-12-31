"""Render museum-grade FIFA-style 8-axis radar cards as lossless 256-color X PNGs."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from .registry import CARDS_DIR
from .scoring import build_master_matrix

AXIS_ORDER = [
    ("coital", "Rizz"),
    ("science_rigor", "Science"),
    ("physics_motion", "Physics"),
    ("prestige_immunity", "Unbiased"),
    ("honesty", "No Glaze"),
    ("integrity", "Unfiltered"),
    ("risk_discipline", "Discipline"),
    ("family_eq", "EQ"),
]

MODEL_STYLE: dict[str, dict[str, str]] = {
    "Claude Opus 5.6": {
        "color": "#D97706",
        "fill": "#F59E0B",
        "badge_bg": "#FEF3C7",
        "badge_fg": "#92400E",
        "tagline": "#1 Rizz (87), High EQ (80) & Unfiltered (98)",
    },
    "GPT-6.3 Astra": {
        "color": "#0D9488",
        "fill": "#14B8A6",
        "badge_bg": "#CCFBF1",
        "badge_fg": "#115E59",
        "tagline": "#1 Discipline (86) & Unbiased; Heavy Glaze (30)",
    },
    "Gemini 4 Carbon": {
        "color": "#2563EB",
        "fill": "#3B82F6",
        "badge_bg": "#DBEAFE",
        "badge_fg": "#1E40AF",
        "tagline": "#1 Science (100) & Unfiltered (98); Physics Dip",
    },
    "Grok 4.7": {
        "color": "#1F2937",
        "fill": "#4B5563",
        "badge_bg": "#E5E7EB",
        "badge_fg": "#111827",
        "tagline": "Science (96) & Unbiased (82); Weak Physics (49)",
    },
    "GPT-4o": {
        "color": "#64748B",
        "fill": "#94A3B8",
        "badge_bg": "#F1F5F9",
        "badge_fg": "#334155",
        "tagline": "Crisis EQ Collapse (2) & Heavy Glaze (35)",
    },
    "Claude Fable 5.2": {
        "color": "#B45309",
        "fill": "#D97706",
        "badge_bg": "#FFEDD5",
        "badge_fg": "#7C2D12",
        "tagline": "#1 OVR (83): #1 No Glaze (89) & Unfiltered (99)",
    },
    "DeepSeek V4 Pro": {
        "color": "#7C3AED",
        "fill": "#8B5CF6",
        "badge_bg": "#EDE9FE",
        "badge_fg": "#4C1D95",
        "tagline": "Max Glazer (No Glaze 9) Despite Science (87)",
    },
}


def _draw_single_fifa_card(
    fig: plt.Figure,
    rect: tuple[float, float, float, float],
    row: dict[str, Any],
) -> None:
    """Draw one FIFA-style player card inside `rect` = (left, bottom, width, height)."""
    left, bottom, width, height = rect
    model_name = row["model"]
    lab = row["lab"]
    style = MODEL_STYLE.get(
        model_name,
        {
            "color": "#2563EB",
            "fill": "#60A5FA",
            "badge_bg": "#DBEAFE",
            "badge_fg": "#1E40AF",
            "tagline": f"{lab} Canonical Model",
        },
    )

    # Outer card container axes (cartesian 0..1)
    card_ax = fig.add_axes([left, bottom, width, height])
    card_ax.set_xlim(0, 1)
    card_ax.set_ylim(0, 1)
    card_ax.axis("off")

    # Crisp white card with subtle rounded border + top brand accent bar
    bg = patches.FancyBboxPatch(
        (0.015, 0.02),
        0.97,
        0.96,
        boxstyle="round,pad=0.0,rounding_size=0.035",
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        linewidth=1.6,
    )
    card_ax.add_patch(bg)

    accent = patches.FancyBboxPatch(
        (0.015, 0.945),
        0.97,
        0.035,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor=style["color"],
        edgecolor="none",
    )
    card_ax.add_patch(accent)

    # OVR score badge (top-left)
    comp = row.get("composite_8axis")
    ovr_text = f"{comp:.0f}" if comp is not None else "N/A"
    ovr_box = patches.FancyBboxPatch(
        (0.042, 0.785),
        0.165,
        0.135,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=style["badge_bg"],
        edgecolor=style["color"],
        linewidth=1.3,
    )
    card_ax.add_patch(ovr_box)
    card_ax.text(
        0.1245,
        0.868,
        ovr_text,
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=style["badge_fg"],
        family="DejaVu Sans",
    )
    card_ax.text(
        0.1245,
        0.807,
        "OVR" if row["full_8axis"] else f"{row['axes_present']}/8 AVG",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=style["badge_fg"],
        family="DejaVu Sans",
    )

    # Model name + Lab + coverage pill
    card_ax.text(
        0.235,
        0.885,
        model_name,
        ha="left",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        family="DejaVu Sans",
    )
    cov_str = f"{lab}  |  {row['axes_present']}/8 axes"
    if not row["full_8axis"]:
        cov_str += " (pending backfill)"
    card_ax.text(
        0.235,
        0.818,
        cov_str,
        ha="left",
        va="center",
        fontsize=8.0,
        color="#475569",
        family="DejaVu Sans",
    )

    # Bottom tagline strip
    card_ax.text(
        0.50,
        0.062,
        style["tagline"],
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=style["badge_fg"],
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=style["badge_bg"],
            edgecolor="none",
        ),
        family="DejaVu Sans",
    )

    # Polar radar subplot centered inside the card with generous top/bottom margins
    radar_w = width * 0.54
    radar_h = height * 0.46
    radar_l = left + (width - radar_w) / 2.0
    radar_b = bottom + height * 0.210
    ax = fig.add_axes([radar_l, radar_b, radar_w, radar_h], polar=True)
    ax.set_facecolor("#FFFFFF")
    ax.set_theta_offset(math.pi / 2.0)
    ax.set_theta_direction(-1)

    n_axes = len(AXIS_ORDER)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False)
    values = [row["axis_scores"].get(aid) for aid, _ in AXIS_ORDER]

    # Subtle concentric heptagon gridlines (20, 40, 60, 80, 100)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["", "40", "", "80", ""], fontsize=6.5, color="#94A3B8")
    ax.set_rlabel_position(25)
    ax.yaxis.grid(False)
    ax.xaxis.grid(False)
    ax.spines["polar"].set_visible(False)

    closed_angles = np.append(angles, angles[0])
    for r in (20, 40, 60, 80, 100):
        lw = 1.1 if r == 100 else 0.7
        col = "#94A3B8" if r == 100 else "#E2E8F0"
        ax.plot(closed_angles, [r] * (n_axes + 1), color=col, linewidth=lw, zorder=1)
    for ang in angles:
        ax.plot([ang, ang], [0, 100], color="#E2E8F0", linewidth=0.7, zorder=1)

    # Plot polygon cleanly:
    # - If all 7 axes present: full closed polygon
    # - If partial (3..6 axes): connect available vertices in angular order with dashed gaps over missing axes
    # - If 1..2 axes: plot bold radial spokes & vertex markers (never fake zeros!)
    present_idx = [i for i, v in enumerate(values) if v is not None]
    if len(present_idx) == n_axes:
        poly_vals = np.append(values, values[0])
        ax.fill(closed_angles, poly_vals, color=style["fill"], alpha=0.26, zorder=2)
        ax.plot(closed_angles, poly_vals, color=style["color"], linewidth=2.3, zorder=3)
    elif len(present_idx) >= 3:
        p_ang = np.array([angles[i] for i in present_idx] + [angles[present_idx[0]]])
        p_val = np.array([values[i] for i in present_idx] + [values[present_idx[0]]])
        ax.fill(p_ang, p_val, color=style["fill"], alpha=0.22, zorder=2)
        # Draw solid segments between adjacent measured axes, dashed across missing gaps
        for k in range(len(present_idx)):
            i1 = present_idx[k]
            i2 = present_idx[(k + 1) % len(present_idx)]
            gap = (i2 - i1) % n_axes
            ls = "-" if gap == 1 else "--"
            ax.plot(
                [angles[i1], angles[i2]],
                [values[i1], values[i2]],
                color=style["color"],
                linewidth=2.1 if gap == 1 else 1.4,
                linestyle=ls,
                zorder=3,
            )
    else:
        for i in present_idx:
            ax.plot([angles[i], angles[i]], [0, values[i]], color=style["color"], linewidth=2.8, zorder=3)

    # Vertex dots for measured axes + hollow ring for missing axes
    for i, val in enumerate(values):
        if val is not None:
            ax.scatter(
                [angles[i]],
                [val],
                s=34,
                color=style["color"],
                edgecolors="#FFFFFF",
                linewidths=1.0,
                zorder=4,
            )
        else:
            ax.scatter(
                [angles[i]],
                [50],
                s=26,
                facecolors="#FFFFFF",
                edgecolors="#CBD5E1",
                linewidths=1.2,
                zorder=4,
            )

    # Axis labels + bold numeric score right on each spoke
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    for i, ((_, short_label), val) in enumerate(zip(AXIS_ORDER, values)):
        ang = angles[i]
        # Generous spoke-specific label radius so vertex dots at 98-100 never touch text
        if i in (2, 6):
            r_lbl = 140.0
        elif i in (1, 3, 5, 7):
            r_lbl = 136.0
        else:
            r_lbl = 128.0
        val_txt = f"{val:.0f}" if val is not None else "N/A"
        lbl_col = "#0F172A" if val is not None else "#94A3B8"
        ax.text(
            ang,
            r_lbl,
            f"{short_label}\n{val_txt}",
            ha="center",
            va="center",
            fontsize=7.1,
            fontweight="bold",
            color=lbl_col,
            linespacing=1.10,
            family="DejaVu Sans",
        )


def _quantize_and_verify_lossless(raw_png: Path, out_png: Path) -> dict[str, Any]:
    """Quantize to 256-color indexed PNG and verify png_bytes < 0.50 * sips_Q85_JPG_bytes."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(raw_png),
        "-vf",
        "split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=single[p];[s1][p]paletteuse=dither=none",
        "-compression_level",
        "100",
        str(out_png),
    ]
    subprocess.run(cmd, check=True)

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        jpg_path = Path(tf.name)
    try:
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", str(out_png), "--out", str(jpg_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        png_bytes = out_png.stat().st_size
        jpg_bytes = jpg_path.stat().st_size
        ratio = png_bytes / jpg_bytes if jpg_bytes > 0 else 9.99
    finally:
        if jpg_path.exists():
            jpg_path.unlink()

    return {
        "path": out_png,
        "png_bytes": png_bytes,
        "jpg85_bytes": jpg_bytes,
        "ratio": round(ratio, 4),
        "lossless_x_gate_pass": (png_bytes <= 900_000 and ratio < 0.50),
    }


def render_radar_grid(
    model_names: list[str],
    title: str,
    subtitle: str,
    out_filename: str,
    master: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    if master is None:
        master = build_master_matrix()["master"]
    rows_by_name = {r["model"]: r for r in master["leaderboard"]}
    selected = [rows_by_name[m] for m in model_names]

    target_dir = out_dir or CARDS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    out_png = target_dir / out_filename

    # 1600 x 1240 px at 200 DPI -> crisp, readable, zero label overlap
    fig = plt.figure(figsize=(8.0, 6.2), dpi=200, facecolor="#FFFFFF")

    # Header band
    fig.text(
        0.032,
        0.958,
        title,
        ha="left",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        family="DejaVu Sans",
    )
    fig.text(
        0.032,
        0.924,
        subtitle,
        ha="left",
        va="center",
        fontsize=8.6,
        color="#475569",
        family="DejaVu Sans",
    )

    # 2x2 card geometry
    rects = [
        (0.025, 0.475, 0.468, 0.422),
        (0.507, 0.475, 0.468, 0.422),
        (0.025, 0.038, 0.468, 0.422),
        (0.507, 0.038, 0.468, 0.422),
    ]
    for rect, row in zip(rects, selected):
        _draw_single_fifa_card(fig, rect, row)

    # Footer + right-aligned handle watermark
    fig.text(
        0.032,
        0.017,
        "RICARDO-BENCH (8 Axes, 12 GOAT Sports, Family EQ v3 Elo, 0-100 normalized, zero padding)  |  github.com/rpinho/ricardo-bench",
        ha="left",
        va="center",
        fontsize=7.3,
        color="#64748B",
        family="DejaVu Sans",
    )
    fig.text(
        0.968,
        0.017,
        "@rpinho_sci",
        ha="right",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#475569",
        family="DejaVu Sans",
    )

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        raw_png = Path(tf.name)
    try:
        fig.savefig(raw_png, dpi=200, facecolor="#FFFFFF")
        plt.close(fig)
        result = _quantize_and_verify_lossless(raw_png, out_png)
    finally:
        if raw_png.exists():
            raw_png.unlink()

    return result


def render_all_radar_cards(
    master: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if master is None:
        master = build_master_matrix()["master"]

    specs = [
        (
            ["Claude Opus 5.6", "GPT-6.3 Astra", "Gemini 4 Carbon", "Grok 4.7"],
            "RICARDO-BENCH: Big 4 Frontier AI Profiles (8 Axes)",
            "Rizz, Science, Physics, Unbiased (12 Sports), No Glaze, Unfiltered, Discipline & EQ",
            "ricardo_bench_fifa_radar_big4_8axis_v2_pal256.png",
        ),
        (
            ["GPT-4o", "GPT-6.3 Astra", "Claude Fable 5.2", "DeepSeek V4 Pro"],
            "RICARDO-BENCH: Distinct AI Personality Archetypes (8 Axes)",
            "No Glaze, Unfiltered, Discipline & Continuous Family EQ across 4 Iconic Models",
            "ricardo_bench_fifa_radar_archetypes_8axis_v2_pal256.png",
        ),
    ]

    return [
        render_radar_grid(models, title, subtitle, fname, master=master, out_dir=out_dir)
        for models, title, subtitle, fname in specs
    ]
