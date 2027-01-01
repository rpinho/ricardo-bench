#!/usr/bin/env python3
"""Render 2x Retina pal256 Max-Jaggedness IQ-Orthogonal v2 Card (2400x1800).

Reads directly from data/jagged_fingerprint_iq_orthogonal_v2.json (single source of truth).
Warm Editorial (#FBF7EF) palette, headless Chromium HarfBuzz typography, @rpinho_sci watermark,
and ffmpeg pal256 quantization gated against sips Q85 JPG (< 0.50).
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

RB = Path(__file__).resolve().parents[1]
DATA_PATH = RB / "data" / "jagged_fingerprint_iq_orthogonal_v2.json"
OUT_PNG = RB / "launch_v3" / "ricardo_bench_max_jagged_v2_pal256.png"

SPOTLIGHT = [
    {
        "model": "Claude Opus 5.6",
        "color": "#D97757",
        "tag": "#1 OVR · 79.3",
        "blurb": "Genius on physics & code, but lectures (11th) & rarely abstains (13th).",
    },
    {
        "model": "GPT-6.3 Astra",
        "color": "#10A37F",
        "tag": "#2 OVR · 76.4",
        "blurb": "Dominates code (99th), 3D biomech (99th) & punchy prose; heavy validating openers (11th).",
    },
    {
        "model": "Gemini 4 Neon",
        "color": "#2563EB",
        "tag": "#3 OVR · 75.3",
        "blurb": "#1 Science (99th) & low preach (72nd), but marathon sentences (9th) & verbose (19th).",
    },
    {
        "model": "Grok 4.7",
        "color": "#1E293B",
        "tag": "#16 OVR · 57.3",
        "blurb": "Inverse star: #1 prose restraint (94th), direct & concise, trails 3D physics (36th).",
    },
]


def radar_svg(axes: list[dict], pcts: dict[str, float | None], medians: list[float], color: str) -> str:
    # Wide viewBox so 10 axis labels never clip
    cx, cy, R = 215.0, 134.0, 88.0
    N = len(axes)

    def pt(i: int, val: float) -> tuple[float, float]:
        ang = -math.pi / 2.0 + (i * 2.0 * math.pi) / N
        r = R * (val / 100.0)
        return (cx + math.cos(ang) * r, cy + math.sin(ang) * r)

    def poly(vals: list[float]) -> str:
        return " ".join(f"{pt(i, v)[0]:.1f},{pt(i, v)[1]:.1f}" for i, v in enumerate(vals))

    # Subtle hemisphere tint arcs (top 4 capability vs bottom 6 style)
    rings = []
    for p in (25, 50, 75, 100):
        dash = ' stroke-dasharray="4 3"' if p == 50 else ""
        stroke = "#D6CFC2" if p != 50 else "#BEB5A4"
        rings.append(f'<polygon points="{poly([p]*N)}" fill="none" stroke="{stroke}" stroke-width="1"{dash}/>')

    med_poly = (
        f'<polygon points="{poly(medians)}" fill="none" stroke="#8A8175" '
        f'stroke-width="1.4" stroke-dasharray="4 3" opacity="0.8"/>'
    )

    # Spokes + labels (highlight capability vs style with subtle dot color)
    spokes = []
    for i, ax in enumerate(axes):
        ang = -math.pi / 2.0 + (i * 2.0 * math.pi) / N
        x2, y2 = pt(i, 100.0)
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        pad = 16.0 if abs(cos_a) < 0.25 else 13.0
        lx = cx + cos_a * (R + pad)
        ly = cy + sin_a * (R + pad) + ( -4.0 if i == 0 else (10.0 if i == 5 else 3.5) )
        anchor = "middle" if abs(cos_a) < 0.18 else ("start" if cos_a > 0 else "end")
        pv = pcts.get(ax["id"])
        is_cap = ax["hemisphere"] == "capability"
        lbl_col = "#1F2937" if is_cap else "#57534E"
        val_txt = f" {int(math.floor(pv + 0.5))}" if pv is not None else ""
        # Highlight extreme peaks (>=90) and valleys (<=20)
        if pv is not None and pv >= 90:
            val_col = color
            fw = "800"
        elif pv is not None and pv <= 20:
            val_col = "#B91C1C"
            fw = "800"
        else:
            val_col = "#78716C"
            fw = "600"
        spokes.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#E5DFD3" stroke-width="1"/>'
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="11.2" font-weight="650" fill="{lbl_col}">'
            f'{ax["short_label"]}<tspan fill="{val_col}" font-weight="{fw}">{val_txt}</tspan></text>'
        )

    vals = [pcts.get(ax["id"]) for ax in axes]
    if all(v is not None for v in vals):
        shape = (
            f'<polygon points="{poly([float(v) for v in vals])}" '
            f'fill="{color}" fill-opacity="0.20" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>'
        )
    else:
        segs = []
        for i in range(N):
            j = (i + 1) % N
            if vals[i] is not None and vals[j] is not None:
                x1, y1 = pt(i, float(vals[i]))
                x2, y2 = pt(j, float(vals[j]))
                segs.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="2.6"/>')
        shape = "".join(segs)

    dots = []
    for i, v in enumerate(vals):
        if v is None:
            continue
        dx, dy = pt(i, float(v))
        is_val = float(v) <= 20.0
        fill_c = "#B91C1C" if is_val else color
        dots.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="4.0" fill="{fill_c}" stroke="#FBF7EF" stroke-width="1.4"/>')

    return (
        f'<svg viewBox="0 0 430 268" width="430" height="264" xmlns="http://www.w3.org/2000/svg">'
        f'{"".join(rings)}{med_poly}{"".join(spokes)}{shape}{"".join(dots)}'
        f'</svg>'
    )


def build_html(data: dict) -> str:
    axes = data["axes"]
    models_by_name = {m["model"]: m for m in data["models"]}
    official = [m for m in data["models"] if m.get("rank_official") is not None]
    medians = []
    for ax in axes:
        vs = sorted(m["percentiles"][ax["id"]] for m in official if m["percentiles"].get(ax["id"]) is not None)
        mid = vs[len(vs) // 2] if vs else 50.0
        medians.append(mid)

    bva = data["before_vs_after_v1_to_v2"]
    cross = data["correlation_audit"]["capability_vs_style_cross_spearman"]["top15_frontier"]

    cards_html = []
    for sp in SPOTLIGHT:
        m = models_by_name[sp["model"]]
        sd1 = m.get("jaggedness_sd_v1")
        sd2 = m["jaggedness_sd"]
        spr = int(math.floor(m["jaggedness_spread"] + 0.5))
        sd_pill = f"SD {sd1:.1f} → {sd2:.1f}" if sd1 is not None else f"SD {sd2:.1f}"
        svg = radar_svg(axes, m["percentiles"], medians, sp["color"])
        cards_html.append(f"""
        <div class="card">
          <div class="card-head">
            <div class="model-title">
              <span class="dot" style="background:{sp['color']}"></span>
              <span class="mname">{sp['model']}</span>
              <span class="mtag">{sp['tag']}</span>
            </div>
            <div class="sd-pills">
              <span class="pill-sd" style="border-color:{sp['color']};color:{sp['color']}">{sd_pill}</span>
              <span class="pill-spr">{spr}-pt spread</span>
            </div>
          </div>
          <div class="radar-box">{svg}</div>
          <div class="blurb">{sp['blurb']}</div>
        </div>
        """)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1200px;
    height: 900px;
    background: #FBF7EF;
    color: #1C1917;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", "Helvetica Neue", sans-serif;
    padding: 22px 32px 16px 32px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 1.5px solid #E2DACB;
    padding-bottom: 10px;
  }}
  .kicker {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #B45309;
    margin-bottom: 3px;
  }}
  h1 {{
    font-family: Georgia, "Iowan Old Style", "Times New Roman", serif;
    font-size: 24px;
    font-weight: 700;
    line-height: 1.15;
    color: #141210;
    letter-spacing: -0.015em;
  }}
  .sub {{
    font-size: 13px;
    color: #57534E;
    margin-top: 5px;
  }}
  .stat-badges {{
    display: flex;
    gap: 10px;
    flex-shrink: 0;
  }}
  .stat-box {{
    background: #F3ECE0;
    border: 1px solid #DFD6C5;
    border-radius: 8px;
    padding: 7px 12px;
    text-align: right;
  }}
  .stat-v {{
    font-size: 16px;
    font-weight: 800;
    color: #141210;
    font-variant-numeric: tabular-nums;
  }}
  .stat-k {{
    font-size: 10px;
    font-weight: 600;
    color: #78716C;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 16px;
    flex: 1;
    margin: 14px 0 10px 0;
  }}
  .card {{
    background: #FFFDF9;
    border: 1px solid #E5DDD0;
    border-radius: 12px;
    padding: 12px 16px 10px 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .model-title {{
    display: flex;
    align-items: center;
    gap: 7px;
  }}
  .dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
  }}
  .mname {{
    font-size: 15.5px;
    font-weight: 800;
    color: #141210;
  }}
  .mtag {{
    font-size: 11.5px;
    font-weight: 600;
    color: #78716C;
  }}
  .sd-pills {{
    display: flex;
    gap: 6px;
    align-items: center;
  }}
  .pill-sd {{
    font-size: 11px;
    font-weight: 750;
    padding: 2px 7px;
    border-radius: 999px;
    border: 1.2px solid;
    background: #FFFDF9;
    font-variant-numeric: tabular-nums;
  }}
  .pill-spr {{
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    background: #F3ECE0;
    color: #44403C;
    font-variant-numeric: tabular-nums;
  }}
  .radar-box {{
    display: flex;
    justify-content: center;
    align-items: center;
    margin: -4px 0 -6px 0;
  }}
  .blurb {{
    font-size: 11.8px;
    color: #44403C;
    line-height: 1.32;
    border-top: 1px solid #EFE9DD;
    padding-top: 6px;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: #78716C;
    border-top: 1px solid #E2DACB;
    padding-top: 8px;
  }}
  .wm {{
    font-size: 12px;
    font-weight: 750;
    color: #78716C;
    letter-spacing: 0.02em;
  }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="kicker">RICARDO-BENCH v4 · IQ-Orthogonal Max-Jaggedness Fingerprint (v2)</div>
      <h1>Frontier IQ Is Flat. Style &amp; Failure Modes Are Wildly Jagged.</h1>
      <div class="sub">10 orthogonal axes (4 capability + 6 style/calibration from {data['transcript_files_audited']:,} raw transcripts) · Percentile rank (1-99) · Red dots ≤20th pct</div>
    </div>
    <div class="stat-badges">
      <div class="stat-box">
        <div class="stat-v">{bva['top15_mean_jaggedness_sd_v1']:.1f} → {bva['top15_mean_jaggedness_sd_v2']:.1f}</div>
        <div class="stat-k">Top-15 Jagged SD</div>
      </div>
      <div class="stat-box">
        <div class="stat-v">{cross['mean_signed_r']:+.2f}</div>
        <div class="stat-k">Cap × Style mean r</div>
      </div>
      <div class="stat-box">
        <div class="stat-v">{bva['official30_mean_abs_r_v1']:.2f} → {bva['official30_mean_abs_r_v2']:.2f}</div>
        <div class="stat-k">Official-30 mean |r|</div>
      </div>
    </div>
  </div>
  <div class="grid">
    {''.join(cards_html)}
  </div>
  <div class="footer">
    <div>Top 4 axes: Capability (Code, Science, 3D Biomech, Coital 3D) · Bottom 6: IQ-orthogonal Style &amp; Calibration (Concise, No Bullet Wall, Zero Preach, Direct Start, Punchy Prose, Admits Uncert.) · Dashed: Official-30 median</div>
    <div class="wm">@rpinho_sci</div>
  </div>
</body>
</html>"""


def main() -> None:
    data = json.load(open(DATA_PATH))
    html = build_html(data)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        html_p = tdp / "card.html"
        raw_png = tdp / "raw.png"
        pal_png = tdp / "pal.png"
        jpg_p = tdp / "q85.jpg"
        html_p.write_text(html)

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            page = browser.new_page(viewport={"width": 1200, "height": 900}, device_scale_factor=2)
            page.goto(html_p.as_uri(), wait_until="networkidle")
            page.screenshot(path=str(raw_png), full_page=False)
            browser.close()

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_png), "-vf", "palettegen=max_colors=256:stats_mode=full", str(pal_png)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_png), "-i", str(pal_png), "-lavfi", "paletteuse=dither=none", str(OUT_PNG)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", str(OUT_PNG), "--out", str(jpg_p)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        p_sz = OUT_PNG.stat().st_size
        j_sz = jpg_p.stat().st_size
        ratio = p_sz / j_sz
        status = "PASS" if ratio < 0.50 else "WARN"
        print(f"Saved {OUT_PNG}: 2400x1800 pal256={p_sz:,}B vs sips_Q85_JPG={j_sz:,}B (ratio={ratio:.3f}) [{status}]")


if __name__ == "__main__":
    main()
