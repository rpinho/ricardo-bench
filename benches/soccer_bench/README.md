# SOCCER-BENCH v1: 3D Rigid-Body Physics AI Soccer Arena (5v5 & 1v1)

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25855450.svg)](https://doi.org/10.5281/zenodo.25855450)

**Author:** Ricardo Pinho, PhD (ORCID: [0009-0006-2744-2599](https://orcid.org/0009-0006-2744-2599))  
**Date:** December 31, 2026  
**Repository:** [`rpinho/ricardo-bench/soccer_bench`](https://github.com/rpinho/ricardo-bench/tree/main/benches/soccer_bench)  
**Zenodo DOI:** [`10.5281/zenodo.25855450`](https://doi.org/10.5281/zenodo.25855450) (Concept DOI: [`10.5281/zenodo.25855449`](https://doi.org/10.5281/zenodo.25855449))

![SOCCER-BENCH v1 Frontier AI Standings](cards/card1_soccer_bench_v1_pal256.png)

## Overview

**SOCCER-BENCH v1** is a deterministic 3D rigid-body soccer benchmark evaluating eight frontier AI models across **224 mirrored 60-second matches** (112 matches in 5v5 and 112 matches in 1v1; 28 matches per model per format across seeds `101` and `202` with home/away side mirroring).

Each model writes standalone Python control code for both 1v1 and 5v5 play, executed inside a deterministic physics sandbox (`engine/sandbox.py`) with no external network or package dependencies beyond the standard library and `math`.

### 3D Physics Arena (`engine/physics.py`)

- **Fixed timestep:** `dt = 1/30 s` (1,800 ticks per 60 s match), gravity `g = 9.81 m/s^2`.
- **3D ball dynamics:** aerodynamic drag, spin-driven Magnus curve, ground bounce restitution, rolling friction, and 3D cylindrical goalposts and crossbar collisions.
- **Player mechanics:** acceleration, sprint stamina drain and recovery, directional kicking with loft and spin, slide/standing tackles, and 5v5 goalkeeper dive physics.
- **Auditability:** every controller was generated with matched high reasoning effort after 1-token silent-substitution model-ID verification (logged in `results/gen_*.json`) and validated by the sandbox gate before tournament execution.

---

## Combined Elo Standings

| Rank | Model | Lab | 5v5 Elo | 1v1 Elo | Combined Elo | 5v5 Playstyle |
|---:|---|---|---:|---:|---:|---|
| 1 | GPT-6.3 Astra | OpenAI | 1833.6 | 1582.6 | 1708.1 | Magnus Sniper |
| 2 | GPT-6.2 Sol | OpenAI | 1552.5 | 1754.9 | 1653.7 | Counter-Attack Direct |
| 3 | Claude Fable 5.2 | Anthropic | 1519.1 | 1508.4 | 1513.8 | High-Press Striker |
| 4 | Claude Opus 5.6 | Anthropic | 1586.6 | 1424.5 | 1505.5 | High-Press Striker |
| 5 | Gemini 4 Neon | Google | 1419.4 | 1529.3 | 1474.3 | High-Press Striker |
| 6 | Gemini 4 Carbon | Google | 1508.0 | 1298.5 | 1403.2 | Counter-Attack Direct |
| 7 | Gemini 4 Hydrogen (Canary) | Google | 1349.7 | 1424.5 | 1387.1 | Tiki-Taka Passer |
| 8 | Grok 4.7 | xAI | 1231.1 | 1477.1 | 1354.1 | Possession Controller |

---

## 5v5 Mirrored Round-Robin Standings (112 matches total, 28/model, 60s/match)

| Rank | Model | Lab | Elo | W-D-L | GF-GA | Poss % | Passes/M | Shots | Saves | OG | Beehive % | Max Curve (m) | Playstyle |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | GPT-6.3 Astra | OpenAI | 1833.6 | 26W-2D-0L | 114-1 | 41.8% | 14.46 | 123 | 28 | 0 | 52.5% | 12.38 | Magnus Sniper |
| 2 | Claude Opus 5.6 | Anthropic | 1586.6 | 15W-6D-7L | 32-16 | 55.0% | 7.89 | 139 | 92 | 0 | 55.5% | 8.28 | High-Press Striker |
| 3 | GPT-6.2 Sol | OpenAI | 1552.5 | 12W-9D-7L | 25-25 | 45.5% | 12.18 | 89 | 24 | 0 | 23.0% | 3.57 | Counter-Attack Direct |
| 4 | Claude Fable 5.2 | Anthropic | 1519.1 | 9W-12D-7L | 13-14 | 47.4% | 15.57 | 131 | 2 | 0 | 39.5% | 8.66 | High-Press Striker |
| 5 | Gemini 4 Carbon | Google | 1508.0 | 8W-13D-7L | 9-14 | 46.3% | 7.14 | 68 | 69 | 0 | 39.9% | 4.14 | Counter-Attack Direct |
| 6 | Gemini 4 Neon | Google | 1419.4 | 4W-13D-11L | 7-13 | 53.8% | 21.96 | 136 | 51 | 0 | 36.2% | 10.43 | High-Press Striker |
| 7 | Gemini 4 Hydrogen (Canary) | Google | 1349.7 | 5W-5D-18L | 15-47 | 56.1% | 36.36 | 61 | 140 | 0 | 43.2% | 6.42 | Tiki-Taka Passer |
| 8 | Grok 4.7 | xAI | 1231.1 | 0W-6D-22L | 1-86 | 54.1% | 1.75 | 14 | 75 | 0 | 39.9% | 10.30 | Possession Controller |

---

## 1v1 Mirrored Round-Robin Standings (112 matches total, 28/model, 60s/match)

| Rank | Model | Lab | Elo | W-D-L | GF-GA | Poss % | Shots | OG | Max Curve (m) | Playstyle |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 1 | GPT-6.2 Sol | OpenAI | 1754.9 | 25W-0D-3L | 316-36 | 55.5% | 46 | 0 | 0.49 | Relentless Finisher |
| 2 | GPT-6.3 Astra | OpenAI | 1582.6 | 17W-2D-9L | 139-127 | 56.9% | 148 | 0 | 3.72 | Possession Dribbler |
| 3 | Gemini 4 Neon | Google | 1529.3 | 13W-5D-10L | 173-78 | 62.9% | 138 | 0 | 8.26 | Possession Dribbler |
| 4 | Claude Fable 5.2 | Anthropic | 1508.4 | 14W-1D-13L | 148-150 | 58.3% | 19 | 6 | 0.00 | Own-Goal Chaos |
| 5 | Grok 4.7 | xAI | 1477.1 | 5W-16D-7L | 28-22 | 40.3% | 38 | 0 | 6.16 | Park the Bus |
| 6 | Claude Opus 5.6 | Anthropic | 1424.5 | 8W-5D-15L | 148-197 | 44.6% | 212 | 0 | 11.62 | Magnus Curve Duelist |
| 7 | Gemini 4 Hydrogen (Canary) | Google | 1424.5 | 9W-3D-16L | 82-269 | 43.7% | 336 | 0 | 7.14 | Counter-Puncher |
| 8 | Gemini 4 Carbon | Google | 1298.5 | 3W-4D-21L | 50-205 | 37.8% | 41 | 1 | 11.32 | Magnus Curve Duelist |

---

## Controller Generation and Sandbox Audit

| Model | Provider | Verified Model ID | 1v1 Valid (Retries) | 5v5 Valid (Retries) |
|---|---|---|---|---|
| Claude Opus 5.6 | claude | `claude-opus-5-6` | PASS (0) | PASS (0) |
| Claude Fable 5.2 | claude | `claude-fable-5-2` | PASS (0) | PASS (0) |
| GPT-6.3 Astra | codex | `gpt-6.3-astra` | PASS (0) | PASS (0) |
| GPT-6.2 Sol | codex | `gpt-6.2-sol` | PASS (1) | PASS (1) |
| Gemini 4 Carbon | agy | `gemini-4-carbon` | PASS (1) | PASS (1) |
| Gemini 4 Neon | agy | `gemini-4-neon` | PASS (0) | PASS (0) |
| Gemini 4 Hydrogen | agy | `gemini-4-hydrogen` | PASS (0) | PASS (0) |
| Grok 4.7 | openrouter | `x-ai/grok-4.7` | PASS (0) | PASS (0) |

---

## Repository Layout

- `engine/`: Deterministic 3D physics engine (`physics.py`), controller sandbox (`sandbox.py`), baseline bots (`bots_baseline.py`), and 3D renderer (`renderer_3d.py`).
- `controllers/`: All 16 generated frontier model controllers (8 models x 2 formats: `*_1v1.py`, `*_5v5.py`).
- `results/`: Full match-by-match tournament output (`frontier_tournament_v1.json`), markdown standings (`REPORT.md`), and per-model generation logs (`gen_*.json`).
- `tests/`: Automated physics, determinism, mirroring, and sandbox verification suite (`test_soccer_bench.py`).
- `cards/`: Lossless 256-color summary card (`card1_soccer_bench_v1_pal256.png`).
- `runner.py`: Tournament runner and baseline demo CLI.
- `provenance.json`, `script.md`: Media provenance log and canonical narration script.

---

## Reproduction & Verification

Requires Python >= 3.11, `numpy`, `pillow`, and `pytest`.

```bash
cd soccer_bench
python3 -m venv .venv
.venv/bin/pip install -e . pytest

# Run the 10-test physics, mirroring, and sandbox verification suite
.venv/bin/pytest -q

# Preview a mirrored baseline demo tournament
.venv/bin/python runner.py --demo --duration 45
```

Expected test result: `10 passed`.
