"""Render museum-grade 6-Spoke FIFA Hexagon & 17-Bench Statcast static cards (v2).

Loads canonical lab colors strictly from ~/dev/ai-research-tools/config/lab_brands.json.
Quantizes output PNGs to 256-color indexed PNG (ffmpeg palettegen/paletteuse dither=none)
and enforces png_bytes < 0.50 * sips_Q85_JPG_bytes.
"""

from __future__ import annotations

import json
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_V2_PATH = REPO_ROOT / "data" / "master_matrix_v2.json"
CARDS_V2_DIR = REPO_ROOT / "cards" / "v2"
LAB_BRANDS_PATH = Path.home() / "dev/ai-research-tools/config/lab_brands.json"

SPOKE_ORDER = [
    ("BRN", "BRN", "Big Brain", "Capability"),
    ("PHY", "PHY", "Real Physics", "Capability"),
    ("OBJ", "OBJ", "No Clout", "Capability"),
    ("SPN", "SPN", "Backbone", "Character"),
    ("EQ", "EQ", "Life EQ", "Character"),
    ("RSK", "RSK", "No Degen", "Character"),
]

BIG4_MODELS = [
    ("Claude Opus 5.6", "#1 OVR (84) | #1 BRN (91), SPN (86), EQ (83)"),
    ("Gemini 4 Carbon", "#4 OVR (78) | BRN (85), RSK (84), PHY Dip (64)"),
    ("GPT-6.3 Astra", "#6 OVR (78) | #1 RSK (89) & PHY (74); EQ Dip (67)"),
    ("Grok 4.7", "OVR (71) | 99.9 Pushback Spine; PHY Collapse (54)"),
]

US10_MODELS = [
    "Claude Opus 5.6",
    "Gemini 4 Neon",
    "Claude Sonnet 5.6",
    "Gemini 4 Carbon",
    "Claude Fable 5.2",
    "GPT-6.3 Astra",
    "Claude Opus 5.5",
    "GPT-6.2 Sol",
    "Grok 4.7",
    "GPT-4o",
]


def _load_lab_colors() -> dict[str, str]:
    raw = json.loads(LAB_BRANDS_PATH.read_text(encoding="utf-8"))["labs"]
    return {k: v["hex"] for k, v in raw.items()}


def _hex_tint(hex_color: str, blend: float = 0.86) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    tr = int(round(r + (255 - r) * blend))
    tg = int(round(g + (255 - g) * blend))
    tb = int(round(b + (255 - b) * blend))
    return f"#{tr:02X}{tg:02X}{tb:02X}"


def _quantize_pal256_and_gate(src_png: Path, out_png: Path) -> dict[str, Any]:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        pal = Path(td) / "pal.png"
        jpg = Path(td) / "ref_q85.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_png), "-vf", "palettegen=max_colors=256:stats_mode=single", str(pal)],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_png), "-i", str(pal), "-lavfi", "paletteuse=dither=none", str(out_png)],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", str(src_png), "--out", str(jpg)],
            check=True, capture_output=True,
        )
        png_bytes = out_png.stat().st_size
        jpg_bytes = jpg.stat().st_size
        ratio = png_bytes / max(1, jpg_bytes)
        passed = png_bytes < 0.50 * jpg_bytes
        return {
            "path": str(out_png),
            "png_bytes": png_bytes,
            "jpg_q85_bytes": jpg_bytes,
            "ratio": round(ratio, 4),
            "gate_pass": passed,
        }


def _draw_fifa_hex_card(
    fig: plt.Figure,
    rect: tuple[float, float, float, float],
    row: dict[str, Any],
    tagline: str,
    lab_hex: str,
) -> None:
    left, bottom, width, height = rect
    tint_bg = _hex_tint(lab_hex, 0.88)

    card_ax = fig.add_axes([left, bottom, width, height])
    card_ax.set_xlim(0, 1)
    card_ax.set_ylim(0, 1)
    card_ax.axis("off")

    # White card surface + crisp slate border + lab-color top accent
    card_ax.add_patch(
        patches.FancyBboxPatch(
            (0.015, 0.015), 0.97, 0.97,
            boxstyle="round,pad=0.0,rounding_size=0.032",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.6,
        )
    )
    card_ax.add_patch(
        patches.FancyBboxPatch(
            (0.015, 0.945), 0.97, 0.04,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            facecolor=lab_hex, edgecolor="none",
        )
    )

    # OVR Badge
    ovr = row["ovr_int"]
    card_ax.add_patch(
        patches.FancyBboxPatch(
            (0.042, 0.785), 0.165, 0.135,
            boxstyle="round,pad=0.0,rounding_size=0.022",
            facecolor=tint_bg, edgecolor=lab_hex, linewidth=1.5,
        )
    )
    card_ax.text(
        0.1245, 0.870, f"{ovr}", ha="center", va="center",
        fontsize=20, fontweight="bold", color=lab_hex, family="DejaVu Sans",
    )
    card_ax.text(
        0.1245, 0.807, "OVR", ha="center", va="center",
        fontsize=7.5, fontweight="bold", color="#334155", family="DejaVu Sans",
    )

    # Model header
    card_ax.text(
        0.235, 0.885, row["model"], ha="left", va="center",
        fontsize=14.0, fontweight="bold", color="#0F172A", family="DejaVu Sans",
    )
    cov_str = f"{row['lab']}  |  {row['benches_present']}/17 benches  |  {row['spokes_present']}/6 spokes"
    card_ax.text(
        0.235, 0.820, cov_str, ha="left", va="center",
        fontsize=8.2, color="#475569", family="DejaVu Sans",
    )

    # Hemisphere mini-pills
    cap_avg = row["capability_avg"]
    chr_avg = row["character_avg"]
    card_ax.text(
        0.045, 0.728, f"CAPABILITY {cap_avg:.0f}", ha="left", va="center",
        fontsize=7.4, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.8),
        family="DejaVu Sans",
    )
    card_ax.text(
        0.955, 0.728, f"CHARACTER {chr_avg:.0f}", ha="right", va="center",
        fontsize=7.4, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.8),
        family="DejaVu Sans",
    )

    # Bottom tagline
    card_ax.text(
        0.50, 0.060, tagline, ha="center", va="center",
        fontsize=8.4, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=tint_bg, edgecolor=lab_hex, lw=0.8),
        family="DejaVu Sans",
    )

    # 6-spoke FIFA Hexagon polar subplot
    radar_w = width * 0.54
    radar_h = height * 0.48
    radar_l = left + (width - radar_w) / 2.0
    radar_b = bottom + height * 0.195
    ax = fig.add_axes([radar_l, radar_b, radar_w, radar_h], polar=True)
    ax.set_facecolor("#FFFFFF")
    ax.set_theta_offset(math.pi / 2.0)
    ax.set_theta_direction(-1)

    n = len(SPOKE_ORDER)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    closed_ang = np.append(angles, angles[0])
    vals = [row["spokes"][sid] for sid, _, _, _ in SPOKE_ORDER]
    vals_int = [row["spokes_int"][sid] for sid, _, _, _ in SPOKE_ORDER]

    ax.set_ylim(0, 100)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.yaxis.grid(False)
    ax.xaxis.grid(False)
    ax.spines["polar"].set_visible(False)

    # Concentric hexagons
    for r in (20, 40, 60, 80, 100):
        lw = 1.2 if r == 100 else 0.75
        col = "#94A3B8" if r == 100 else "#E2E8F0"
        ax.plot(closed_ang, [r] * (n + 1), color=col, linewidth=lw, zorder=1)
    for ang in angles:
        ax.plot([ang, ang], [0, 100], color="#E2E8F0", linewidth=0.75, zorder=1)

    # Polygon fill & stroke in canonical lab hex
    poly_vals = np.append(vals, vals[0])
    ax.fill(closed_ang, poly_vals, color=lab_hex, alpha=0.22, zorder=2)
    ax.plot(closed_ang, poly_vals, color=lab_hex, linewidth=2.4, zorder=3)
    ax.scatter(angles, vals, color=lab_hex, s=34, zorder=4, edgecolors="#FFFFFF", linewidths=1.1)

    # Bold 6-spoke labels + 0-99 numbers with generous 60-degree spacing
    for ang, (sid, code, zlabel, _), vint in zip(angles, SPOKE_ORDER, vals_int):
        deg = (math.degrees(ang)) % 360
        r_lbl = 126 if deg in (0, 180) else 128
        ha = "center"
        if 15 < deg < 165:
            ha = "left"
        elif 195 < deg < 345:
            ha = "right"
        ax.text(
            ang, r_lbl, f"{code}  {vint}\n{zlabel}",
            ha=ha, va="center", fontsize=8.0, fontweight="bold",
            color="#0F172A", family="DejaVu Sans", linespacing=1.15,
            clip_on=False,
        )


def render_card1_big4(master: dict[str, Any], lab_colors: dict[str, str]) -> dict[str, Any]:
    by_name = {r["model"]: r for r in master["leaderboard"]}

    fig = plt.figure(figsize=(16.0, 10.6), dpi=130, facecolor="#FAF8F5")
    fig.text(
        0.032, 0.955,
        "RICARDO-BENCH v2: Big 4 Frontier Models on the 6-Spoke FIFA Hexagon",
        fontsize=19.5, fontweight="bold", color="#0F172A", family="DejaVu Sans",
    )
    fig.text(
        0.032, 0.922,
        "0-99 FIFA Face Stats aggregated via many-to-many weights from 17 verified real-world benchmarks  |  Left-Brain: BRN, PHY, OBJ  |  Right-Brain: SPN, EQ, RSK",
        fontsize=10.2, color="#475569", family="DejaVu Sans",
    )

    rects = [
        (0.025, 0.485, 0.465, 0.415),
        (0.510, 0.485, 0.465, 0.415),
        (0.025, 0.048, 0.465, 0.415),
        (0.510, 0.048, 0.465, 0.415),
    ]
    for rect, (mname, tagline) in zip(rects, BIG4_MODELS):
        row = by_name[mname]
        lab_hex = lab_colors[row["lab"]]
        _draw_fifa_hex_card(fig, rect, row, tagline, lab_hex)

    fig.text(
        0.032, 0.015,
        "Zero padding on missing cells  |  17 benchmarks: Science, Open-Problems, Work, Olympics, Fireworks, Coital P1/P2/v5.1, Pillow, Cipher, GOAT-12, Partner, Spine v2, Hype, Advice, Family v3, Vegas",
        fontsize=8.0, color="#64748B", family="DejaVu Sans",
    )
    fig.text(
        0.972, 0.015, "@rpinho_sci",
        ha="right", fontsize=9.5, fontweight="bold", color="#64748B", family="DejaVu Sans",
    )

    with tempfile.TemporaryDirectory() as td:
        raw_png = Path(td) / "card1_raw.png"
        fig.savefig(raw_png, dpi=130, facecolor="#FAF8F5")
        plt.close(fig)
        out_png = CARDS_V2_DIR / "card1_ricardo_bench_6spoke_big4_v2_pal256.png"
        return _quantize_pal256_and_gate(raw_png, out_png)


def _cell_bg(val: float | None) -> tuple[str, str]:
    if val is None:
        return "#F1F5F9", "#94A3B8"
    if val >= 85:
        return "#DCFCE7", "#14532D"
    if val >= 75:
        return "#ECFDF5", "#166534"
    if val >= 65:
        return "#FEF9C3", "#713F12"
    if val >= 50:
        return "#FFEDD5", "#9A3412"
    return "#FEE2E2", "#991B1B"


def render_card2_us10_matrix(master: dict[str, Any], lab_colors: dict[str, str]) -> dict[str, Any]:
    by_name = {r["model"]: r for r in master["leaderboard"]}
    rows = [by_name[m] for m in US10_MODELS if m in by_name]

    fig = plt.figure(figsize=(16.0, 10.0), dpi=130, facecolor="#FAF8F5")
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(
        0.01, 0.965,
        "RICARDO-BENCH v2: 10 US Models Across 6 FIFA Spokes & 17 Real-World Benchmarks",
        fontsize=18.5, fontweight="bold", color="#0F172A", va="top", family="DejaVu Sans",
    )
    ax.text(
        0.01, 0.922,
        "0-99 FIFA Face Stats (zero padding on missing cells)  |  Opus 5.6 leads OVR (84), BRN (91), SPN (86), EQ (83); Astra leads RSK (89) & PHY (74); Neon leads OBJ (88)",
        fontsize=10.0, color="#475569", va="top", family="DejaVu Sans",
    )

    # Column layout
    cols = [
        ("RANK", 0.028, "center"),
        ("MODEL", 0.065, "left"),
        ("COV", 0.275, "center"),
        ("OVR", 0.345, "center"),
        ("BRN\nBig Brain", 0.440, "center"),
        ("PHY\nReal Physics", 0.535, "center"),
        ("OBJ\nNo Clout", 0.630, "center"),
        ("SPN\nBackbone", 0.725, "center"),
        ("EQ\nLife EQ", 0.820, "center"),
        ("RSK\nNo Degen", 0.915, "center"),
    ]

    # Hemisphere group header pills
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.395, 0.848), 0.280, 0.032,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor="#E2E8F0", edgecolor="none",
        )
    )
    ax.text(0.535, 0.864, "CAPABILITY HEMISPHERE (LEFT-BRAIN)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#334155", family="DejaVu Sans")

    ax.add_patch(
        patches.FancyBboxPatch(
            (0.680, 0.848), 0.280, 0.032,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor="#E2E8F0", edgecolor="none",
        )
    )
    ax.text(0.820, 0.864, "CHARACTER HEMISPHERE (RIGHT-BRAIN)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#334155", family="DejaVu Sans")

    # Table column headers
    hdr_y = 0.808
    for title, x, ha in cols:
        ax.text(x, hdr_y, title, ha=ha, va="center", fontsize=9.0, fontweight="bold",
                color="#334155", family="DejaVu Sans", linespacing=1.15)
    ax.plot([0.01, 0.99], [0.778, 0.778], color="#CBD5E1", linewidth=1.4)

    # Rows
    y_top = 0.735
    row_h = 0.062
    spoke_keys = ["BRN", "PHY", "OBJ", "SPN", "EQ", "RSK"]
    spoke_xs = [0.440, 0.535, 0.630, 0.725, 0.820, 0.915]

    for idx, r in enumerate(rows):
        y = y_top - idx * row_h
        lab_hex = lab_colors[r["lab"]]

        # Alternating subtle row strip
        if idx % 2 == 0:
            ax.add_patch(
                patches.FancyBboxPatch(
                    (0.010, y - 0.025), 0.980, 0.050,
                    boxstyle="round,pad=0.0,rounding_size=0.006",
                    facecolor="#FFFFFF", edgecolor="#E2E8F0", linewidth=0.7,
                )
            )

        # Rank (full 42-model rank)
        rk = f"#{r['rank_full_6spoke']}" if r["rank_full_6spoke"] else "-"
        ax.text(0.028, y, rk, ha="center", va="center", fontsize=10.5, fontweight="bold",
                color="#475569", family="DejaVu Sans")

        # Lab brand color bar + Model Name
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.056, y - 0.017), 0.006, 0.034,
                boxstyle="round,pad=0.0,rounding_size=0.002",
                facecolor=lab_hex, edgecolor="none",
            )
        )
        ax.text(0.070, y + 0.005, r["model"], ha="left", va="center", fontsize=11.0, fontweight="bold",
                color="#0F172A", family="DejaVu Sans")
        ax.text(0.070, y - 0.014, r["lab"], ha="left", va="center", fontsize=7.8,
                color="#64748B", family="DejaVu Sans")

        # Coverage k/17
        ax.text(0.275, y, f"{r['benches_present']}/17", ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#475569", family="DejaVu Sans")

        # OVR pill in lab color
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.312, y - 0.018), 0.066, 0.036,
                boxstyle="round,pad=0.0,rounding_size=0.008",
                facecolor=lab_hex, edgecolor="none",
            )
        )
        ax.text(0.345, y, f"{r['ovr']:.1f}", ha="center", va="center",
                fontsize=11.0, fontweight="bold", color="#FFFFFF", family="DejaVu Sans")

        # 6 FIFA Spoke pills
        for sid, sx in zip(spoke_keys, spoke_xs):
            v = r["spokes"][sid]
            vint = r["spokes_int"][sid]
            bg_c, fg_c = _cell_bg(v)
            ax.add_patch(
                patches.FancyBboxPatch(
                    (sx - 0.036, y - 0.018), 0.072, 0.036,
                    boxstyle="round,pad=0.0,rounding_size=0.008",
                    facecolor=bg_c, edgecolor="none",
                )
            )
            ax.text(sx, y, "N/A" if vint is None else f"{vint}", ha="center", va="center",
                    fontsize=11.0, fontweight="bold", color=fg_c, family="DejaVu Sans")

    # Statcast 17-Benchmark Footer Strip
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.010, 0.042), 0.980, 0.095,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.1,
        )
    )
    ax.text(
        0.022, 0.118,
        "17 ACTIVE BENCHMARKS IN MANY-TO-MANY STATCAST MATRIX (42 CANONICAL MODELS EVALUATED):",
        ha="left", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", family="DejaVu Sans",
    )
    b_line1 = "Capability:  Science-Bench v2.1  |  Open-Problems v1.2  |  Work-Bench  |  Model Olympics v2  |  Fireworks-Bench  |  Coital Part 1 & v5.1  |  Pillow-Bench v1.1  |  Cipher-Bench v4  |  GOAT-Bench (12 Sports)"
    b_line2 = "Character:   Partner-Bench v5.1  |  Spine-Bench v2  |  Hype-Bench v1  |  Advice-Bench v1 (5 Domains)  |  Family-Bench v3  |  Coital Part 2 (Pleasure EQ v1.1)  |  Vegas-Bench"
    ax.text(0.022, 0.088, b_line1, ha="left", va="center", fontsize=7.9, color="#334155", family="DejaVu Sans")
    ax.text(0.022, 0.062, b_line2, ha="left", va="center", fontsize=7.9, color="#334155", family="DejaVu Sans")

    # Bottom caption + watermark
    ax.text(
        0.010, 0.014,
        "Rank = position among 36 full 6-spoke models (42 total in master_matrix_v2.json). Open-weights & Chinese frontier models available in interactive web Statcast explorer.",
        ha="left", va="center", fontsize=8.0, color="#64748B", family="DejaVu Sans",
    )
    ax.text(
        0.990, 0.014, "@rpinho_sci",
        ha="right", va="center", fontsize=9.8, fontweight="bold", color="#64748B", family="DejaVu Sans",
    )

    with tempfile.TemporaryDirectory() as td:
        raw_png = Path(td) / "card2_raw.png"
        fig.savefig(raw_png, dpi=130, facecolor="#FAF8F5")
        plt.close(fig)
        out_png = CARDS_V2_DIR / "card2_ricardo_bench_17bench_matrix_v2_pal256.png"
        return _quantize_pal256_and_gate(raw_png, out_png)


def main() -> None:
    master = json.loads(DATA_V2_PATH.read_text(encoding="utf-8"))
    lab_colors = _load_lab_colors()
    r1 = render_card1_big4(master, lab_colors)
    r2 = render_card2_us10_matrix(master, lab_colors)
    print("CARD 1:", json.dumps(r1, indent=2))
    print("CARD 2:", json.dumps(r2, indent=2))
    assert r1["gate_pass"] and r2["gate_pass"], "PNG compression gate failed!"


if __name__ == "__main__":
    main()
