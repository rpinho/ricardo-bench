"""Render classic horizontal lab-colored Leaderboard Bar Plot (1200x900, 4:3 pal256)
for the 9 live Dec 2026 RICARDO-BENCH v3 title contenders.

Loads scores from data/master_matrix_v3.json and canonical lab hex colors strictly
from ~/dev/ai-research-tools/config/lab_brands.json.
Quantizes output PNG to 256-color indexed PNG (ffmpeg palettegen/paletteuse dither=none)
and enforces png_bytes < 0.50 * sips_Q85_JPG_bytes.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_V3_PATH = REPO_ROOT / "data" / "master_matrix_v3.json"
CARDS_V3_DIR = REPO_ROOT / "cards" / "v3"
LAB_BRANDS_PATH = Path.home() / "dev/ai-research-tools/config/lab_brands.json"

TOP9_SPECS = [
    ("Claude Opus 5.6", "Fixes your code AND breakup", "(#1 COITAL-BENCH & Advice)"),
    ("GPT-6.3 Astra", "982x C speedups & #1 Vegas", "Still cheers like a hype-man"),
    ("Gemini 4 Neon", "Mid-tier: 10,241x C code", "Dunks on flagship Carbon"),
    ("Claude Fable 5.2", "Priciest: 55.6% work logs", "Crushes Coital (86) & Advice"),
    ("Gemini 4 Carbon", "Flagship smoked by Neon", "Fireworks (-35) & GOAT bias"),
    ("Claude Sonnet 5.6", "Budget Claude beats Carbon", "on Life Judgment (87 vs 79)"),
    ("GPT-6.2 Sol", "94.3% daily workhorse", "Flops to 48.5 on Life Advice"),
    ("Grok 4.7", "99.9 Spine (never folds)", "Crashes to 40 on Fireworks"),
    ("DeepSeek V4 Pro", "74 Coital Physics", "28 Motion (Math N/A)"),
]


def _load_lab_colors() -> dict[str, str]:
    raw = json.loads(LAB_BRANDS_PATH.read_text(encoding="utf-8"))["labs"]
    return {k: v["hex"] for k, v in raw.items()}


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


def render_top9_card_v3() -> dict[str, Any]:
    master = json.loads(DATA_V3_PATH.read_text(encoding="utf-8"))
    labs = _load_lab_colors()
    by_name = {r["model"]: r for r in master["leaderboard"]}

    fig = plt.figure(figsize=(12.0, 9.0), dpi=100, facecolor="#FAF8F4")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1200)
    ax.set_ylim(0, 900)
    ax.axis("off")

    # Top dark editorial bar
    ax.add_patch(patches.Rectangle((0, 892), 1200, 8, facecolor="#0F172A", edgecolor="none"))

    # Eyebrow & Title
    ax.text(
        44, 862, "RICARDO-BENCH v3  ·  18 REAL-WORLD TESTS (34 SUB-TRACKS)  ·  42 MODELS",
        fontsize=10.5, fontweight="bold", color="#64748B", family="DejaVu Sans", va="center",
    )
    ax.text(
        44, 822, "RICARDO-BENCH v3: 9 Live Dec 2026 Contenders",
        fontsize=24.0, fontweight="bold", color="#0F172A", family="DejaVu Sans", va="center",
    )
    ax.text(
        44, 785,
        "Overall score (0-99) across 6 PCA-optimal axes (90.7% frontier variance). Zero padding on missing tests.",
        fontsize=12.0, color="#475569", family="DejaVu Sans", va="center",
    )

    # White main leaderboard panel
    ax.add_patch(
        patches.FancyBboxPatch(
            (36, 98), 1128, 656,
            boxstyle="round,pad=0.0,rounding_size=14",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.6,
        )
    )

    # Plot coordinates for horizontal bars
    bar_x0 = 330
    bar_w_max = 530  # represents 0..100 scale
    x_val = bar_x0 + bar_w_max + 18
    x_note = x_val + 64

    # Vertical gridlines at 20, 40, 60, 80, 100
    for tick in (20, 40, 60, 80, 100):
        tx = bar_x0 + (tick / 100.0) * bar_w_max
        ax.plot([tx, tx], [120, 712], color="#E2E8F0", linewidth=1.0, zorder=1)
        ax.text(tx, 728, f"{tick}", fontsize=9.5, fontweight="bold", color="#94A3B8", ha="center", va="center")

    ax.text(64, 728, "RANK & MODEL", fontsize=10.0, fontweight="bold", color="#64748B", ha="left", va="center")
    ax.text(bar_x0, 728, "0", fontsize=9.5, fontweight="bold", color="#94A3B8", ha="center", va="center")
    ax.text(x_val + 14, 728, "OVR", fontsize=10.0, fontweight="bold", color="#64748B", ha="center", va="center")
    ax.text(x_note, 728, "AUDIT VERDICT", fontsize=10.0, fontweight="bold", color="#64748B", ha="left", va="center")

    row_top = 700
    row_h = 64.5
    for idx, (mname, line1, line2) in enumerate(TOP9_SPECS):
        r = by_name[mname]
        lab_hex = labs.get(r["lab"], "#6B7280")
        y_top = row_top - idx * row_h
        y_mid = y_top - row_h / 2

        if idx % 2 == 1:
            ax.add_patch(patches.Rectangle((40, y_top - row_h + 2), 1120, row_h - 2, facecolor="#F8FAFC", edgecolor="none", zorder=0))

        rk = f"#{r['rank_full_6spoke']}" if r["rank_full_6spoke"] is not None else "5/6"
        ax.text(64, y_mid + 8, rk, fontsize=12.5, fontweight="bold", color="#0F172A" if idx < 3 else "#64748B", ha="left", va="center")
        ax.text(108, y_mid + 9, mname, fontsize=13.5, fontweight="bold", color="#0F172A", ha="left", va="center")
        ax.text(108, y_mid - 11, f"{r['lab']}  ·  {r['benches_present']}/18 tests", fontsize=9.5, color="#64748B", ha="left", va="center")

        # Horizontal bar track
        ax.add_patch(
            patches.FancyBboxPatch(
                (bar_x0, y_mid - 14), bar_w_max, 28,
                boxstyle="round,pad=0.0,rounding_size=6",
                facecolor="#F1F5F9", edgecolor="none", zorder=2,
            )
        )
        # Lab-colored bar fill
        bw = (float(r["ovr"]) / 100.0) * bar_w_max
        ax.add_patch(
            patches.FancyBboxPatch(
                (bar_x0, y_mid - 14), bw, 28,
                boxstyle="round,pad=0.0,rounding_size=6",
                facecolor=lab_hex, edgecolor="none", zorder=3,
            )
        )

        ax.text(
            x_val + 14, y_mid, f"{r['ovr']:.1f}",
            fontsize=14.0, fontweight="bold", color=lab_hex, ha="center", va="center", zorder=4,
        )

        ax.text(x_note, y_mid + 8, line1, fontsize=9.6, fontweight="bold", color="#1E293B", ha="left", va="center")
        ax.text(x_note, y_mid - 9, line2, fontsize=9.2, color="#475569", ha="left", va="center")

    # Lab color legend strip
    legend_labs = ["Anthropic", "OpenAI", "Google", "xAI", "DeepSeek"]
    lx = 44
    for lb in legend_labs:
        c = labs[lb]
        ax.add_patch(patches.FancyBboxPatch((lx, 54), 16, 16, boxstyle="round,pad=0.0,rounding_size=4", facecolor=c, edgecolor="none"))
        ax.text(lx + 24, 62, lb, fontsize=10.5, fontweight="bold", color="#334155", ha="left", va="center")
        lx += 116 if lb != "Anthropic" else 132

    ax.text(
        44, 30,
        "Full 6-axis breakdown & 42-model matrix in repo. N/A cells never zero-padded (DeepSeek V4 Pro: 5/6 spokes, Math N/A).",
        fontsize=9.5, color="#475569", ha="left", va="center",
    )
    ax.text(
        1160, 30, "@rpinho_sci",
        fontsize=12.0, fontweight="bold", color="#64748B", ha="right", va="center",
    )

    with tempfile.TemporaryDirectory() as td:
        raw_png = Path(td) / "raw_top9_v3.png"
        fig.savefig(raw_png, dpi=100, facecolor="#FAF8F4")
        plt.close(fig)
        out_png = CARDS_V3_DIR / "card1_ricardo_bench_top9_v3_pal256.png"
        res = _quantize_pal256_and_gate(raw_png, out_png)

    assert res["gate_pass"], f"pal256 gate FAILED: {res}"
    print(f"Rendered {res['path']}: {res['png_bytes']/1024:.1f} KB (ratio={res['ratio']}x Q85 JPG, PASS={res['gate_pass']})")
    return res


if __name__ == "__main__":
    render_top9_card_v3()
