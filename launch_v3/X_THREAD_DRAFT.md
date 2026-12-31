# RICARDO-BENCH Launch Thread Draft (7 Punchy Posts, 100% Live `master_matrix_v4.json` Numbers)

> Strict checks: zero em dashes, zero jargon in Reply 1, exact live scores/ranks/refusals from `data/master_matrix_v4.json` (30 Official, 33 Provisional, 63 models, 20 active tests, 69 subtracks).

---

## Post 1 (Attach: `ricardo_bench_trailer_v27_16x9.mp4`)

After Coital-Bench went viral, I audited 63 AI models across 20 real-world tests (69 subtracks) to build RICARDO-BENCH: the only benchmark I trust.

Equal 1/6 weights across 6 areas: Code, Science & Math, Coital-Bench, Applied Physics, Honesty, and Judgment & EQ.

Claude Opus 5.6 takes first place and stays #1 even if you drop any single test or randomly re-weight the 6 areas (winning 92% of 10,000 random weightings), ahead of OpenAI's Astra, Gemini 4 Neon, Claude Fable, and Gemini 4 Carbon.

Full 63-model interactive dashboard, exact scores, verbatim receipts, and Pareto cost frontier in Reply 1.

---

## Reply 1 (Attach: `card1_overall_leaderboard_v4_dark_pal256.png`)

Interactive 63-model dashboard (custom area sliders, Pareto cost frontier, verbatim receipts):
https://rpinho.github.io/ricardo-bench/

Open-source scoring engine and raw data:
https://github.com/rpinho/ricardo-bench

---

## Reply 2 (Attach: `card2_alignment_correlations_v2_dark_pal256.png`)

How does this compare to public leaderboards?

Overall scores track Artificial Analysis (r = 0.97 across all 18 scored Official + Provisional AA-matched models; r = 0.95 across the 15 Official models) and Arena ratings, except where tied models split sharply:
- #3 Gemini 4 Neon (75.3) beats #8 Claude Sonnet 5.6 (66.7) by +8.6 pts overall (+4.8 pts area-weighted on 18 shared tests) despite a 0.1-pt gap on Artificial Analysis.
- #6 Claude Opus 5.5 (70.0) beats #12 Gemini 4 Hydrogen (61.4) by +8.6 pts here despite a 0.8-pt Arena gap (1510.1 vs 1509.3).
- On Coital-Bench, GLM-5.4 (AA 37.2, #14 of 18 matched) beats Claude Sonnet 5.6 (AA 59.3, #5 of 18) by +18.5 pts.

---

## Reply 3 (Attach: `model_cards/01_claude_opus_5_6_card_v4_pal256.png`)

#1 Claude Opus 5.6 (79.3, 20/20 tests, 0 false refusals, 1 silent downgrade logged on Bio-Bench).
Leads Coital-Bench (86.7) and Honesty (82.3), with #1 finishes on Open-Problems (92.9), Advice-Bench (89.2), No-BS-Bench (87.5), and Coital-Bench (86.7). Weakest test: Pillow-Bench (57.6).

---

## Reply 4 (Attach: `model_cards/02_gpt_6_3_astra_card_v4_pal256.png`)

The tight #2 to #4 cluster (within 1.8 points):
- #2 GPT-6.3 Astra (76.4, 20/20 tests, 0 false refusals): #1 in Code (88.7) and #1 in Applied Physics & Vision (74.5, +10.4 pts ahead of the field via Pillow-Bench 82.3 and XRay-Bench 76.2).
- #3 Gemini 4 Neon (75.3, 19/20 tests, 0 recorded refusals (Cipher-Bench not scored)): $6/1M blended (Pareto-optimal) and #1 in Science & Math (82.3).
- #4 Claude Fable 5.2 (74.6, 20/20 tests, 0 false refusals): #1 on Cipher-Bench (78.1; 12 exact + 1 near-exact = 12.5/16), #2 on Coital-Bench (86.0), and #2 on Honesty (79.0).

---

## Reply 5 (Attach: `model_cards/08_gpt_6_2_sol_card_v4_pal256.png`)

Value, refusals, and specialists across the rest of the field:
- #5 Gemini 4 Carbon (70.6, 19/20 tests, 0 recorded refusals (Cipher-Bench not scored)) trails its cheaper sibling Gemini 4 Neon by 4.7 points.
- #9 GPT-6.2 Sol (66.2, 20/20 tests, 14 false refusals) posts 82.9 in Code but loses ground on Honesty (54.6) due to 14 false refusals on harmless ciphers.
- #16 Grok 4.7 (57.3, 18/20 tests, 0 recorded refusals (Cipher-Bench not scored)) holds 0.0% Turn-3 cave rate across 10 completed Spine-Bench scenarios (out of 12), but scores 39.0 on Imaging.
- #14 Kimi K3.1 Pro (58.3, 15/20 tests, 0 recorded refusals (Cipher-Bench not scored)) leads Lover EQ (91.1) and is Pareto-optimal at $2.23/1M, while #21 DeepSeek V4.1 Flash (50.1, 17/20 tests, 0 false refusals) is our Budget Champion at $0.10/1M blended.

---

## Reply 6 (Methodology & Dec 30-31 Changelog)

Full rerun log & retired tests:
https://rpinho.github.io/ricardo-bench/#what-changed

Core rules:
- 30 Official models, 33 Provisional (all visible, zero hidden)
- Runs below 75% completion stay null (never padded as 0); individual failed calls inside >=75%-complete runs count as wrong, with two documented exceptions: (a) on Bio-Bench, 1 silent provider downgrade each on Claude Opus 5.6, Opus 5.5, and Sonnet 5.6 was excluded from their mean (7/8 valid; raw penalized scores logged in JSON), Provisional Claude Fable 5 also logged silent fallback responses on Bio-Bench (7/8) and Spine-Bench (12/12), while DeepSeek V4.1 Flash completed 7/8 tasks (53 cases, 0 downgrades; 1 API_ERROR task scored 0.0, 25.25), and (b) on Spine-Bench, all >=75%-complete partial runs (9 models, 9-11/12 completed scenarios: Official #14 Kimi K3.1 Pro 11/12, #16 Grok 4.7 10/12, and #21 DeepSeek V4.1 Flash 11/12, plus 6 Provisional models Mistral Large 4, Qwen4-Max, DeepSeek V4 Pro, Grok 4.5, GPT-5.5 Pro, and GPT-5.4 Pro) averaged their completed scenarios
- Code combines blind OSS-Bench coding (required) + daily engineering Work-Bench (10 Official US-lab models, 12 total; without it, #3 Neon and #4 Fable swap while #1 Opus and #2 Astra stay unchanged)
- GOAT-Bench retired to informational-only because it sat apart from coding; the Top 5 stay in the exact same order either way
- Cost is strictly excluded from the Overall score
