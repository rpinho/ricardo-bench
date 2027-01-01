# SOCCER-BENCH v1: Frontier AI 1v1 and 5v5 Tournament Report

Deterministic 3D rigid-body soccer benchmark (`dt = 1/30s`, gravity `9.81 m/s^2`, 3D goalposts/crossbar, Magnus spin curve, stamina, tackles, and 5v5 goalkeeper dives).
All controllers were generated via `$0` native subscription CLIs (`claude -p`, `codex exec`, `agy`) after 1-token silent-substitution verification.

## 5V5 Mirrored Round-Robin Standings (28 matches/model, 60s/match)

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

## 1V1 Mirrored Round-Robin Standings (28 matches/model, 60s/match)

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
