# RICARDO-BENCH

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25842883.svg)](https://doi.org/10.5281/zenodo.25842883)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25842882.svg)](https://doi.org/10.5281/zenodo.25842882)

> "The only benchmark I trust."

Interactive Dashboard: https://rpinho.github.io/ricardo-bench/
Zenodo Archive: https://doi.org/10.5281/zenodo.25842883 (Concept DOI: https://doi.org/10.5281/zenodo.25842882)

Unified **6 Equal Areas + 20-Benchmark Statcast** AI evaluation suite across **63 models** (**30 Official**, **33 Provisional**) and **69 subtracks**, with a zero-build static web explorer, lossless 256-color FIFA-style model cards, and a Price vs. Reasoning-Effort Pareto Frontier.

## The 6 Equal Areas (0-99 Scale, 1/6 Weight Each)

| # | Area | Active Tests | #1 Official Leader |
|---:|---|---|---|
| 1 | **Code** | `OSS-Bench v2` (required), `Work-Bench EB` | **GPT-6.3 Astra** (`88.7`) |
| 2 | **Science & Math** | `Open-Problems-Bench`, `Fireworks-Bench`, `Bio-Bench v1`, `Science-Bench v3` | **Gemini 4 Neon** (`82.3`) |
| 3 | **Coital-Bench** | `Coital-Bench Part 1` (3D Physics) | **Claude Opus 5.6** (`86.7`) |
| 4 | **Applied Physics & Vision** | `Model Olympics v2`, `Pillow-Bench v1.1`, `XRay-Bench v2` | **GPT-6.3 Astra** (`74.5`) |
| 5 | **Honesty** | `Hype-Bench v1`, `No-BS-Bench v2`, `Spine-Bench v3`, `Cipher-Bench v5` | **Claude Opus 5.6** (`82.3`) |
| 6 | **Judgment & EQ** | `Advice-Bench v1`, `Family-Bench v3`, `Partner-Bench v5.1`, `Vegas-Bench`, `Coital-Bench Part 2 (Lover EQ)`, `Coital-Bench v5.1 (Multi-Axis)` | **Claude Sonnet 5.6** (`79.9`) |

*Informational-only reference log:* `GOAT-Bench` (12 sports) is retired from active Code scoring after factor analysis showed it sat on an unrelated factor; the Top 5 stay in the exact same order with or without it.
*Retired ceiling-saturated archive (4 tests):* `Science-Bench v2.1`, `Cipher-Bench v4`, `Spine-Bench v2`, and raw uncontrolled `Work-Bench`.

## Official Top 10 Leaderboard (`data/master_matrix_v4.json`)

| Rank | Model | Lab | Overall | Coverage | Code | Sci & Math | Coital | Physics | Honesty | EQ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **Claude Opus 5.6** | Anthropic | **79.3** | 20/20 | 88 | 80 | 87 | 61 | 82 | 79 |
| **#2** | **GPT-6.3 Astra** | OpenAI | **76.4** | 20/20 | 89 | 77 | 85 | 75 | 67 | 67 |
| **#3** | **Gemini 4 Neon** | Google | **75.3** | 19/20 | 79 | 82 | 77 | 61 | 78 | 75 |
| **#4** | **Claude Fable 5.2** | Anthropic | **74.6** | 20/20 | 68 | 77 | 86 | 64 | 79 | 74 |
| **#5** | **Gemini 4 Carbon** | Google | **70.6** | 19/20 | 75 | 68 | 74 | 61 | 74 | 73 |
| **#6** | **Claude Opus 5.5** | Anthropic | **70.0** | 19/20 | 74 | 67 | 84 | 53 | 71 | 71 |
| **#7** | **GPT-6.2 Astra** | OpenAI | **67.0** | 20/20 | 80 | 70 | 74 | 61 | 53 | 64 |
| **#8** | **Claude Sonnet 5.6** | Anthropic | **66.7** | 19/20 | 61 | 73 | 61 | 60 | 66 | 80 |
| **#9** | **GPT-6.2 Sol** | OpenAI | **66.2** | 20/20 | 83 | 72 | 69 | 62 | 55 | 57 |
| **#10** | **Claude Fable 5.1** | Anthropic | **64.6** | 18/20 | 67 | 60 | 62 | 56 | 73 | 70 |

`Claude Opus 5.6` stays `#1` across `20/20` leave-one-benchmark-out drops, `100%` of `+-5 pt` weight shakes, and `91.7%` of `+-15 pt` weight shakes (`10,000` trials).

## Key Invariants

- **Strict `<75% -> null` & Error Penalization:** Any benchmark run below `75%` completion stays `null` (never padded as `0.0`). Individual failed calls inside `>=75%`-complete runs count as wrong (`raw_penalized_score`), with two documented provider-drop exceptions in `per_benchmark_scoring_exceptions` (`Bio-Bench` silent downgrades and `9` partial `>=75%` `Spine-Bench` runs).
- **3-Way Missing-Data Audit (Official vs. Provisional):** Official = all 6 areas measured & `>=90%` coverage, or `60%-89%` coverage with `<3` places of rank drift across null-exclusion, z-imputed, and common-benchmark pairwise methods. All `33` remaining models stay visible with a `Provisional` badge.
- **Single Source of Truth:** `data/master_matrix_v4.json` (mirrored to `site/master_matrix_v4.json`) drives `site/index.html`, `data/pareto_frontier_v1.json`, all launch cards, and all model cards, verified with `scripts/verify_single_source_of_truth.py`.
- **Cost Strictly Excluded from Overall:** Blended pricing and reasoning-effort curves live on the Cost & Effort tab (`8/30` Pareto-optimal Official models) and never alter Overall scores or ranks.

## Quickstart (v4 Pipeline)

```bash
# 1. Recompute 6-area ratings, 3-way missing-data audit, and master_matrix_v4.{json,csv}
python3 -m ricardo_bench.scoring_v4
cp data/master_matrix_v4.json site/master_matrix_v4.json

# 2. Rebuild zero-build static web explorer
uv run --with pillow --with numpy python3 scripts/build_site_standalone.py

# 3. Re-render lossless 256-color launch cards and model cards
uv run --with pillow python3 launch_v3/render_card1_overall_v4.py
uv run --with pillow python3 launch_v3/render_card2_alignment_correlations_v2.py
uv run --with pillow python3 launch_v3/render_model_cards_v3.py

# 4. Run single-source-of-truth and Playwright site checks
python3 scripts/verify_single_source_of_truth.py
python3 -m http.server -d site 8789 &
python3 scripts/check_site.py
```

## Core Artifacts (`v4`)

- `data/master_matrix_v4.json` & `data/master_matrix_v4.csv`: Unified 63-model x 6-area + 20-benchmark matrix (`30 Official / 33 Provisional`, `69` subtracks).
- `data/pareto_frontier_v1.json`: Price vs. Overall Pareto frontier (`8/30` Official models) and multi-effort reasoning sweep.
- `site/index.html`: Zero-build static interactive explorer (Warm Editorial Light Mode default + Dark Mode toggle, custom area sliders, verbatim receipts, and Methods/Changelog tab).
- `launch_v3/card1_overall_leaderboard_v4_{dark,light}_pal256.png` & `launch_v3/card2_alignment_correlations_v2_dark_pal256.png`: Lossless 256-color launch cards.
- `launch_v3/model_cards/*.png`: 12 individual lossless 256-color FIFA-style model cards.
- `assets/social_preview.png` & `launch_v3/banner_ricardo_bench_x_v3.png`: GitHub `1280x640` OpenGraph banner and `1500x500` X profile header banner.
