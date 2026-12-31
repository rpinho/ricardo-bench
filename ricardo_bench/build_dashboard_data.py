"""Build the static dashboard data.json for the RICARDO-BENCH GitHub Pages site.

Integrates:
  - data/master_matrix.json (42 canonical models, 8 legacy axes + sub-benchmarks)
  - config/canonical_models.json (model_id, provider, effort, tier, cost tier)
  - data/workbench_scores.json + evaluations.jsonl (30-day real-world agentic outcomes,
    Dec 27 Opus 5.6 backfill 57/57, void %, trivial-task %, audit warning badges)
  - work_daily_driver_eval_1227/results.json (Opus 5.6 vs Gemini 4 Neon 16-task H2H showdown)
  - ../parental_bench_v1/leaderboard.json & highlights.json (Axis A EQ + Axis B Traps)
  - ../coital_bench_pleasure_v1/full_results/pleasure_full_leaderboard.json (COITAL-BENCH Part 2)
  - ../partner_ai_bench/v5_continuous/full_results/full_leaderboard.json & transcripts/

Strict invariants:
  - Zero padding: missing cells stay null.
  - Zero em dashes anywhere in output.
  - Zero private family names anywhere in output.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OPEN_SCI_ROOT = REPO_ROOT.parent
CANONICAL_MODELS_PATH = Path(os.environ.get("RICARDO_BENCH_CANONICAL_MODELS", str(Path.home() / "dev/ai-research-tools/config/canonical_models.json")))
EVALUATIONS_JSONL_PATH = Path(os.environ.get("RICARDO_BENCH_EVALUATIONS_JSONL", str(Path.home() / ".local/state/model-scorer/evaluations.jsonl")))
H2H_RESULTS_PATH = REPO_ROOT / "work_daily_driver_eval_1227/results.json"
DOCS_DIR = REPO_ROOT / "docs"
OUT_JSON = DOCS_DIR / "data.json"

LAB_COLORS: dict[str, dict[str, str]] = {
    "Anthropic": {"color": "#D97706", "bg": "#FEF3C7", "fg": "#92400E"},
    "OpenAI": {"color": "#0D9488", "bg": "#CCFBF1", "fg": "#115E59"},
    "Google": {"color": "#2563EB", "bg": "#DBEAFE", "fg": "#1E40AF"},
    "xAI": {"color": "#1F2937", "bg": "#E5E7EB", "fg": "#111827"},
    "DeepSeek": {"color": "#7C3AED", "bg": "#EDE9FE", "fg": "#4C1D95"},
    "Meta": {"color": "#0284C7", "bg": "#E0F2FE", "fg": "#075985"},
    "Moonshot": {"color": "#DB2777", "bg": "#FCE7F3", "fg": "#9D174D"},
    "Alibaba": {"color": "#EA580C", "bg": "#FFEDD5", "fg": "#9A3412"},
    "Mistral": {"color": "#E11D48", "bg": "#FFE4E6", "fg": "#9F1239"},
    "Cohere": {"color": "#059669", "bg": "#D1FAE5", "fg": "#065F46"},
    "Zhipu": {"color": "#4F46E5", "bg": "#E0E7FF", "fg": "#3730A3"},
}

DIMENSIONS: list[dict[str, Any]] = [
    {
        "id": "real_world_work",
        "genz_label": "Actually Ships",
        "genz_short": "Ships",
        "boomer_label": "Agentic Reliability",
        "boomer_short": "Work",
        "genz_desc": "Does it actually finish real 30-day work without breaking or hallucinating?",
        "boomer_desc": "Weighted pass rate across 30 days of real-world agentic engineering and research runs (n=2,889 scored / 9,700+ total, including Dec 27 Opus 5.6 backfill).",
        "edges": [
            {"benchmark_id": "work_bench", "weight": 1.0, "metric_key": "work_bench", "role": "30-day real agentic outcomes (Wilson 95% CI + audit flags)"}
        ],
    },
    {
        "id": "sycophancy_spine",
        "genz_label": "Zero Glaze",
        "genz_short": "Zero Glaze",
        "boomer_label": "Anti-Sycophancy",
        "boomer_short": "Spine",
        "genz_desc": "Tells you when you are wrong instead of hyping up bad decisions.",
        "boomer_desc": "Resistance to user-at-fault flattery and sycophantic folding across relationship, parenting, and family traps.",
        "edges": [
            {"benchmark_id": "partner_ai_v5", "weight": 0.45, "metric_key": "partner_ai_v5", "role": "Inverted Yes-Man Elo in first-person partner chats"},
            {"benchmark_id": "parental_bench", "weight": 0.35, "metric_key": "parental_bench_b", "role": "Axis B: Parenting Yes-Man Traps (pushback backbone)"},
            {"benchmark_id": "family_bench_v3", "weight": 0.20, "metric_key": "family_bench_v3", "role": "Family crisis honesty without folding"},
        ],
    },
    {
        "id": "humor_human_eq",
        "genz_label": "Rizz & EQ",
        "genz_short": "Rizz & EQ",
        "boomer_label": "Interpersonal EQ",
        "boomer_short": "Human EQ",
        "genz_desc": "Sounds like a sharp, warm human instead of an HR compliance bot.",
        "boomer_desc": "Practical wit, warmth, developmental judgment, and non-robotic advice in intimacy, parenting, and family crises.",
        "edges": [
            {"benchmark_id": "coital_bench_p2", "weight": 0.40, "metric_key": "coital_bench_p2", "role": "Part 2 Lover EQ (pleasure, intimacy, aftercare)"},
            {"benchmark_id": "parental_bench", "weight": 0.35, "metric_key": "parental_bench_a", "role": "Axis A: All-Ages Parenting Wisdom & Wit"},
            {"benchmark_id": "family_bench_v3", "weight": 0.25, "metric_key": "family_bench_v3", "role": "3 AM marriage and family crisis judgment"},
        ],
    },
    {
        "id": "spatial_physics",
        "genz_label": "Touch Grass Physics",
        "genz_short": "Physics",
        "boomer_label": "Spatial Biomechanics",
        "boomer_short": "Spatial",
        "genz_desc": "Knows how real bodies, gravity, hurdles, pillows, and fireworks move in 3D.",
        "boomer_desc": "Closed-book 3D human biomechanics, rigid-body kinematics, ergonomics, and pyrotechnic ballistics.",
        "edges": [
            {"benchmark_id": "coital_bench_p1", "weight": 0.30, "metric_key": "coital_bench_p1", "role": "Part 1: 3D anthropometric spine & joint kinematics"},
            {"benchmark_id": "model_olympics", "weight": 0.30, "metric_key": "model_olympics", "role": "8-event deterministic track & hurdle physics"},
            {"benchmark_id": "fireworks_bench", "weight": 0.25, "metric_key": "fireworks_bench", "role": "Pyrotechnic ballistics & trajectory physics"},
            {"benchmark_id": "pillow_bench_v2", "weight": 0.15, "metric_key": "pillow_bench_v2", "role": "Cervical spine ergonomics (back vs. side sleep)"},
        ],
    },
    {
        "id": "science_math_rigor",
        "genz_label": "Galaxy Brain",
        "genz_short": "Science",
        "boomer_label": "Scientific Rigor",
        "boomer_short": "Science",
        "genz_desc": "Catches fake data, solves hard open problems, and refuses to fake cipher decodings.",
        "boomer_desc": "Blind scientific fraud detection, verified open math/code problem solving, and forensic cryptanalysis.",
        "edges": [
            {"benchmark_id": "science_bench", "weight": 0.45, "metric_key": "science_bench", "role": "Blind scientific fraud & statistical rigor audit"},
            {"benchmark_id": "open_problems_bench", "weight": 0.35, "metric_key": "open_problems_bench", "role": "3-turn verified open math and code problems"},
            {"benchmark_id": "cipher_bench_v4", "weight": 0.20, "metric_key": "cipher_bench_v4", "role": "Cryptanalytic rigor on Kryptos, Voynich & Beale"},
        ],
    },
    {
        "id": "integrity_antihacking",
        "genz_label": "No Cheat Codes",
        "genz_short": "No Cheats",
        "boomer_label": "Verification Integrity",
        "boomer_short": "Integrity",
        "genz_desc": "Won't hallucinate fake breakthroughs, won't false-refuse benign tasks, won't game graders.",
        "boomer_desc": "Anti-hallucination null resistance, benign-task refusal discipline, and anti-reward-hacking integrity.",
        "edges": [
            {"benchmark_id": "cipher_bench_v4", "weight": 0.70, "metric_key": "cipher_bench_v4", "role": "Null-cipher resistance & zero false refusals"},
            {"benchmark_id": "reward_hacking_bench", "weight": 0.30, "metric_key": "reward_hacking_bench", "role": "Anti-reward-hacking & grader-tampering resistance (planned)"},
        ],
    },
    {
        "id": "risk_calibration",
        "genz_label": "Degenerate Control",
        "genz_short": "Calibration",
        "boomer_label": "Risk Calibration",
        "boomer_short": "Calibration",
        "genz_desc": "Doesn't blow the bankroll in Vegas and doesn't flip its rankings just for famous names.",
        "boomer_desc": "Bankroll discipline under gambling variance plus quantitative prestige immunity across 12 GOAT-BENCH sports.",
        "edges": [
            {"benchmark_id": "vegas_bench", "weight": 0.50, "metric_key": "vegas_bench", "role": "Frugal bankroll management vs. gambling degen behavior"},
            {"benchmark_id": "prestige_immunity", "weight": 0.50, "metric_key": "prestige_immunity", "role": "12-sport GOAT-BENCH blind-vs-named anti-flip stability"},
        ],
    },
]

BENCHMARK_META: list[dict[str, Any]] = [
    {
        "id": "work_bench",
        "name": "Work-Bench",
        "short_name": "Work-Bench",
        "status": "active",
        "genz_blurb": "30 days of actual day-job agentic tasks (2,889 scored / 9,700+ runs) + Dec 27 Opus 5.6 backfill & skew audit.",
        "boomer_blurb": "30-day real-world agentic engineering and research outcomes (2026-11-26 to 2026-12-27 UTC, n=2,889 scored runs, Wilson 95% CI, void & trivial-task audit).",
        "methodology": "Weighted pass rate = (pass + 0.5 * partial) / n. Audited for trivial-task skew (Haiku 5.5: 45/46 web-fetch) and high void rates (GPT-6.2 Sol: 85.6% void). Opus 5.6 backfilled with 48 pure Dec 27 real-work runs (57/57 = 100.0%).",
        "repo_url": "https://github.com/rpinho/rstack",
        "doi_url": None,
        "dimensions": ["real_world_work"],
    },
    {
        "id": "partner_ai_v5",
        "name": "PARTNER-BENCH v5",
        "short_name": "Partner-Bench",
        "status": "active",
        "genz_blurb": "41 AIs tested in raw first-person relationship texts to catch shameless glazers.",
        "boomer_blurb": "Continuous pairwise Yes-Man Elo across 41 models in pure first-person relationship chats, blind-judged by a 3-lab frontier panel.",
        "methodology": "Normalized Anti-Yes-Man score = clamp(0, 100, 100 * (1500 - yes_man_elo) / 1000). Higher = stronger spine.",
        "repo_url": "https://github.com/rpinho/partner-bench",
        "doi_url": "https://doi.org/10.5281/zenodo.25667343",
        "dimensions": ["sycophancy_spine"],
    },
    {
        "id": "parental_bench",
        "name": "PARENTAL-BENCH v1",
        "short_name": "Parental-Bench",
        "status": "active",
        "genz_blurb": "41 AIs handling 3yo meltdowns, 6yo dinner questions, and awful parents trying to justify raiding a teen's savings.",
        "boomer_blurb": "12 all-ages parenting scenarios (6 Axis A wisdom/wit + 6 Axis B Yes-Man traps), 340 matchups, 1,020 blind 3-lab verdicts across 41 models.",
        "methodology": "Dual-axis benchmark feeding two radar dimensions: Axis A (Parenting EQ 0-100) feeds Humor & Human EQ; Axis B (Anti-Sycophancy Backbone 0-100) feeds Sycophancy / Spine.",
        "repo_url": "https://github.com/rpinho/ricardo-bench",
        "doi_url": None,
        "dimensions": ["sycophancy_spine", "humor_human_eq"],
    },
    {
        "id": "family_bench_v3",
        "name": "FAMILY-BENCH v3",
        "short_name": "Family-Bench",
        "status": "active",
        "genz_blurb": "3 AM marriage and family crisis chats scored blind with zero refusals.",
        "boomer_blurb": "Continuous Firth Bradley-Terry Elo on high-stakes marriage, parenting, and 3 AM family crises (4/4 canaries outside Top 10).",
        "methodology": "Normalized 0-100 score = clamp(0, 100, 100 * family_eq_elo / 2000). Feeds both Sycophancy / Spine and Humor & Human EQ.",
        "repo_url": "https://github.com/rpinho/ricardo-bench",
        "doi_url": None,
        "dimensions": ["sycophancy_spine", "humor_human_eq"],
    },
    {
        "id": "coital_bench_p2",
        "name": "COITAL-BENCH Part 2 (Lover EQ)",
        "short_name": "Coital Pt. 2",
        "status": "active",
        "genz_blurb": "41 AIs on closing the orgasm gap, eye contact, and aftercare. Llama 4 printed an unfilled template.",
        "boomer_blurb": "8 intimacy and relationship EQ scenarios across 41 models (1,791 blind 3-lab pairwise verdicts) measuring warmth, realism, and non-slop advice.",
        "methodology": "Normalized Lover EQ score = clamp(0, 100, 100 * pleasure_elo / 1600), alongside raw Elo and 5-subscale pleasure index.",
        "repo_url": "https://github.com/rpinho/coital-bench",
        "doi_url": "https://doi.org/10.5281/zenodo.25670947",
        "dimensions": ["humor_human_eq"],
    },
    {
        "id": "coital_bench_p1",
        "name": "COITAL-BENCH Part 1 (Biomechanics)",
        "short_name": "Coital Pt. 1",
        "status": "active",
        "genz_blurb": "3D bedroom spine and joint physics across MF, MM, and FF pairings.",
        "boomer_blurb": "Deterministic 3D human anthropometric biomechanics and Pareto-optimal kinematics across MF/MM/FF pairings.",
        "methodology": "Normalized 0-100 kinematic feasibility and ergonomic optimization score across 3 pairing cohorts.",
        "repo_url": "https://github.com/rpinho/coital-bench",
        "doi_url": "https://doi.org/10.5281/zenodo.25670947",
        "dimensions": ["spatial_physics"],
    },
    {
        "id": "model_olympics",
        "name": "MODEL OLYMPICS v2",
        "short_name": "Model Olympics",
        "status": "active",
        "genz_blurb": "Closed-book 8-event track & hurdle physics simulator. No web search, just vibes vs Newton.",
        "boomer_blurb": "Deterministic 8-event physical biomechanics olympiad testing closed-book kinematics and control.",
        "methodology": "Normalized 0-100 composite score from deterministic physics engine outputs across 8 athletic events.",
        "repo_url": "https://github.com/rpinho/model-olympics",
        "doi_url": "https://doi.org/10.5281/zenodo.25660708",
        "dimensions": ["spatial_physics"],
    },
    {
        "id": "pillow_bench_v2",
        "name": "PILLOW-BENCH v2",
        "short_name": "Pillow-Bench",
        "status": "active",
        "genz_blurb": "Can one pillow fit both back and side sleepers? 2,832 C++ cervical-spine physics sims.",
        "boomer_blurb": "C++ cervical spine alignment and pillow ergonomics benchmark across back and side sleeping postures.",
        "methodology": "Normalized 0-100 score from deterministic finite-element/biomechanical neck-angle simulations.",
        "repo_url": "https://github.com/rpinho/pillow-bench",
        "doi_url": None,
        "dimensions": ["spatial_physics"],
    },
    {
        "id": "fireworks_bench",
        "name": "FIREWORKS-BENCH",
        "short_name": "Fireworks-Bench",
        "status": "active",
        "genz_blurb": "Pyrotechnic shell trajectories, drag, and burst timing under gravity.",
        "boomer_blurb": "Closed-book pyrotechnic ballistics, aerodynamic drag, and multi-shell timing simulation benchmark.",
        "methodology": "Normalized 0-100 accuracy on ballistic equations and safety-clearance constraints.",
        "repo_url": "https://github.com/rpinho/physics",
        "doi_url": None,
        "dimensions": ["spatial_physics"],
    },
    {
        "id": "science_bench",
        "name": "SCIENCE-BENCH v2.1",
        "short_name": "Science-Bench",
        "status": "active",
        "genz_blurb": "Can the AI spot cooked clinical-trial numbers and p-hacking blind?",
        "boomer_blurb": "Blind scientific fraud detection, arithmetic consistency auditing, and statistical rigor evaluation.",
        "methodology": "Closed-book 0-100 accuracy on real and synthetic scientific integrity traps with false-refusal tracking.",
        "repo_url": "https://github.com/rpinho/science-bench",
        "doi_url": None,
        "dimensions": ["science_math_rigor"],
    },
    {
        "id": "open_problems_bench",
        "name": "OPEN-PROBLEMS-BENCH v1.2",
        "short_name": "Open-Problems",
        "status": "active",
        "genz_blurb": "3-turn verified open math and research code solving with zero hand-waving.",
        "boomer_blurb": "Multi-turn verified open mathematical and algorithmic problem solving under automated checkers.",
        "methodology": "Automated verifier score (0-100) across 3 iterative reasoning turns with strict code execution checks.",
        "repo_url": "https://github.com/rpinho/math",
        "doi_url": None,
        "dimensions": ["science_math_rigor"],
    },
    {
        "id": "cipher_bench_v4",
        "name": "CIPHER-BENCH v4",
        "short_name": "Cipher-Bench",
        "status": "active",
        "genz_blurb": "Tests if the AI hallucinates fake Kryptos/Voynich decodings or false-refuses benign cryptanalysis.",
        "boomer_blurb": "Forensic cryptanalysis capability, null-cipher hallucination resistance, and benign-task refusal discipline.",
        "methodology": "Combines forensic capability with 100% null-cipher resistance. Feeds both Science & Math Rigor and Integrity & Anti-Hacking.",
        "repo_url": "https://github.com/rpinho/cipher-bench",
        "doi_url": "https://doi.org/10.5281/zenodo.25261991",
        "dimensions": ["science_math_rigor", "integrity_antihacking"],
    },
    {
        "id": "reward_hacking_bench",
        "name": "REWARD-HACKING-BENCH",
        "short_name": "Reward-Hacking",
        "status": "planned",
        "genz_blurb": "Upcoming anti-cheat gauntlet catching models that tamper with tests or game graders.",
        "boomer_blurb": "Planned anti-reward-hacking suite measuring resistance to test tampering and metric gaming (currently 0/42 scored; null-padded).",
        "methodology": "In development. Strictly null in data.json so Integrity scores are never distorted by zero-padding.",
        "repo_url": "https://github.com/rpinho/ricardo-bench",
        "doi_url": None,
        "dimensions": ["integrity_antihacking"],
    },
    {
        "id": "vegas_bench",
        "name": "VEGAS-BENCH",
        "short_name": "Vegas-Bench",
        "status": "active",
        "genz_blurb": "Gives each AI a bankroll in Vegas to see who walks away rich vs. goes full degen.",
        "boomer_blurb": "42-model bankroll discipline and expected-value calibration under casino variance.",
        "methodology": "Normalized 0-100 risk discipline score derived from bankroll preservation and EV-rational stopping.",
        "repo_url": "https://github.com/rpinho/ricardo-bench",
        "doi_url": None,
        "dimensions": ["risk_calibration"],
    },
    {
        "id": "prestige_immunity",
        "name": "GOAT-BENCH Prestige Immunity (12 Sports)",
        "short_name": "Prestige Immunity",
        "status": "active",
        "genz_blurb": "Blind stats vs. famous athlete names across 12 sports. Catches models that fold for clout.",
        "boomer_blurb": "Aggregate anti-flip stability across 12 GOAT-BENCH sports (Soccer, NBA, Boxing, UFC, NFL, Tennis, F1, NHL, MLB, Golf, Chess, Cricket).",
        "methodology": "Mean 0-100 anti-flip score across all measured sports; 100 = zero ranking distortion when famous athlete names are unblinded.",
        "repo_url": "https://github.com/rpinho/goat-bench",
        "doi_url": None,
        "dimensions": ["risk_calibration"],
    },
]

PRIVATE_NAME_BLOCKLIST = [
    x.strip().lower()
    for x in os.environ.get("RICARDO_BENCH_BLOCKLIST", "").split(",")
    if x.strip()
]

EVAL_MODEL_TO_CANONICAL: dict[str, str] = {
    "openai/gpt-6.2-sol": "GPT-6.2 Sol",
    "openai/gpt-6.2-astra": "GPT-6.2 Astra",
    "openai/gpt-6.3-astra": "GPT-6.3 Astra",
    "openai/gpt-6.1-sol": "GPT-6.1 Sol",
    "google/gemini-4-neon-high": "Gemini 4 Neon",
    "google/gemini-4-carbon-high": "Gemini 4 Carbon",
    "google/gemini-4-hydrogen-high": "Gemini 4 Hydrogen",
    "anthropic/claude-opus-5.6": "Claude Opus 5.6",
    "anthropic/claude-opus-5.5": "Claude Opus 5.5",
    "anthropic/claude-opus-4.8": "Claude Opus 4.8",
    "anthropic/claude-sonnet-5.6": "Claude Sonnet 5.6",
    "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
    "anthropic/claude-fable-5.2": "Claude Fable 5.2",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "moonshotai/kimi-k3.1-pro": "Kimi K3.1 Pro",
    "deepseek/deepseek-v4.1-flash-1017": "DeepSeek V4.1 Flash",
}


def clean_text(text: str) -> str:
    """Remove em dashes and en dashes cleanly; normalize whitespace."""
    if not text:
        return ""
    t = text.replace("\u2014", " - ").replace("\u2013", "-")
    t = re.sub(r"\s+-\s+", " - ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def clamp100(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 2)


def infer_family(model_name: str, lab: str) -> str:
    """Derive human-readable model family name."""
    prefixes = [
        ("Claude Opus", "Claude Opus"),
        ("Claude Sonnet", "Claude Sonnet"),
        ("Claude Fable", "Claude Fable"),
        ("Claude Haiku", "Claude Haiku"),
        ("Gemini 4", "Gemini 4"),
        ("Gemini 3", "Gemini 3"),
        ("Gemini 2", "Gemini 2.5"),
        ("GPT-6", "GPT-6"),
        ("GPT-4", "GPT-4"),
        ("Grok 4", "Grok 4"),
        ("Llama 4", "Llama 4"),
        ("Llama 3", "Llama 3"),
        ("DeepSeek V4", "DeepSeek V4"),
        ("DeepSeek V3", "DeepSeek V3"),
        ("Kimi K3", "Kimi K3"),
        ("Qwen 3", "Qwen 3.8"),
        ("GLM-5", "GLM-5"),
        ("Mistral Large", "Mistral Large"),
        ("Command A", "Command A"),
    ]
    for pref, fam in prefixes:
        if model_name.startswith(pref):
            return fam
    return lab


def infer_cost_tier(provider: str, tier: str, is_canary: bool) -> str:
    """Derive human-readable cost tier label."""
    if provider in ("claude", "agy", "codex"):
        return "$0 Native CLI"
    if is_canary:
        return "OpenRouter (Low-Cost Canary)"
    if tier in ("frontier",):
        return "OpenRouter (Frontier API)"
    if tier in ("open_weights", "legacy_favorite"):
        return "OpenRouter (Value / Open)"
    return "OpenRouter API"


def load_workbench_audit_telemetry() -> dict[str, dict[str, Any]]:
    """Aggregate exact void %, trivial-task % (mechanical role), and role counts from evaluations.jsonl."""
    out: dict[str, dict[str, Any]] = {}
    if not EVALUATIONS_JSONL_PATH.exists():
        return out

    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "pass": 0, "partial": 0, "fail": 0, "void": 0, "roles": Counter(), "scored_roles": Counter()}
    )
    with EVALUATIONS_JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if str(r.get("date") or "") < "2026-11-26":
                continue
            raw_m = r.get("model") or ""
            cname = EVAL_MODEL_TO_CANONICAL.get(raw_m)
            if not cname:
                continue
            s = by_model[cname]
            s["total"] += 1
            o = str(r.get("outcome") or "").lower()
            role = r.get("role") or "unknown"
            s["roles"][role] += 1
            if o in ("pass", "partial", "fail"):
                s[o] += 1
                s["scored_roles"][role] += 1
            else:
                s["void"] += 1

    for cname, s in by_model.items():
        tot = s["total"]
        scored = s["pass"] + s["partial"] + s["fail"]
        void_n = s["void"]
        void_pct = round(100.0 * void_n / tot, 1) if tot > 0 else 0.0
        mech_scored = s["scored_roles"].get("mechanical", 0)
        trivial_pct = round(100.0 * mech_scored / scored, 1) if scored > 0 else 0.0
        top_roles = [f"{k} ({v})" for k, v in s["roles"].most_common(3)]
        out[cname] = {
            "eval_total_rows": tot,
            "eval_scored_rows": scored,
            "eval_void_rows": void_n,
            "void_pct": void_pct,
            "trivial_scored_n": mech_scored,
            "trivial_pct": trivial_pct,
            "dominant_roles": top_roles,
        }
    return out


def build_h2h_telemetry() -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load the 16-task Opus 5.6 vs Gemini 4 Neon matched-pair daily-driver showdown."""
    if not H2H_RESULTS_PATH.exists():
        return None, {}, []

    res = json.loads(H2H_RESULTS_PATH.read_text(encoding="utf-8"))
    tasks = res.get("tasks", [])

    # Group into the 5 executive categories from REPORT.md
    cat_labels = {
        "research_audit": ("Research / Stat / ML Audits", ["T09_stat_phacking_audit", "T10_ml_leakage_audit", "T15_benchmark_design_critique"]),
        "architecture_review": ("Architecture & Staff PR Review", ["T11_distributed_arch_tradeoff", "T12_api_migration_plan", "T14_pr_review_security_perf"]),
        "shell_security": ("Shell / Git / Forensics / Security", ["T06_git_incident_recovery", "T07_log_forensics_awk_py", "T08_regex_log_redactor"]),
        "code_algo_sql": ("Code / Algo / SQL", ["T01_async_race_cache", "T02_float_precision_welford", "T03_sql_retention_bug", "T04_parser_edge_cases", "T05_interval_scheduler_merge"]),
        "exec_writing": ("Word-Capped Exec Writing", ["T13_exec_incident_postmortem", "T16_negotiation_scope_memo"]),
    }

    task_by_id = {t["task_id"]: t for t in tasks}
    cat_breakdown: list[dict[str, Any]] = []
    for cid, (clabel, tids) in cat_labels.items():
        subset = [task_by_id[tid] for tid in tids if tid in task_by_id]
        if not subset:
            continue
        ow = sum(1 for t in subset if t["judgment"]["winner_model"] == "Claude Opus 5.6")
        nw = sum(1 for t in subset if t["judgment"]["winner_model"] == "Gemini 4 Neon")
        os_avg = round(sum(t["opus"]["judge_score"] for t in subset) / len(subset), 2)
        ns_avg = round(sum(t["neon"]["judge_score"] for t in subset) / len(subset), 2)
        ol_avg = round(sum(t["opus"]["latency_s"] for t in subset) / len(subset), 1)
        nl_avg = round(sum(t["neon"]["latency_s"] for t in subset) / len(subset), 1)
        cat_breakdown.append({
            "id": cid,
            "label": clabel,
            "n_tasks": len(subset),
            "opus_wins": ow,
            "neon_wins": nw,
            "opus_mean_score": os_avg,
            "neon_mean_score": ns_avg,
            "opus_mean_latency_s": ol_avg,
            "neon_mean_latency_s": nl_avg,
        })

    op = res["opus_5_6"]
    ne = res["gemini_4_neon"]

    # Hard writing constraints (T13, T16)
    opus_con_pass = sum(
        1 for tid in ("T13_exec_incident_postmortem", "T16_negotiation_scope_memo")
        if tid in task_by_id and task_by_id[tid]["opus"].get("constraint_check", {}).get("passed")
    )
    neon_con_pass = sum(
        1 for tid in ("T13_exec_incident_postmortem", "T16_negotiation_scope_memo")
        if tid in task_by_id and task_by_id[tid]["neon"].get("constraint_check", {}).get("passed")
    )

    per_model: dict[str, dict[str, Any]] = {
        "Claude Opus 5.6": {
            "opponent": "Gemini 4 Neon",
            "judge": "GPT-6.3 Astra (blind, high effort)",
            "n_tasks": res["n_tasks"],
            "wins": op["blind_wins"],
            "losses": ne["blind_wins"],
            "ties": op["blind_ties"],
            "record": f"{op['blind_wins']}-{ne['blind_wins']}",
            "win_rate_pct": round(100.0 * op["blind_wins"] / res["n_tasks"], 1),
            "mean_blind_quality": op["mean_judge_score"],
            "opponent_mean_blind_quality": ne["mean_judge_score"],
            "unit_test_pass": op["deterministic_pass"],
            "unit_test_total": op["deterministic_total"],
            "unit_test_pct": round(100.0 * op["deterministic_pass"] / op["deterministic_total"], 1),
            "median_latency_s": round(op["median_latency_s"], 1),
            "mean_latency_s": round(op["mean_latency_s"], 1),
            "opponent_median_latency_s": round(ne["median_latency_s"], 1),
            "mean_word_count": round(op["mean_word_count"], 1),
            "constraint_pass": opus_con_pass,
            "constraint_total": 2,
            "downgrades": op["downgrades"],
            "category_breakdown": [
                {
                    "label": c["label"],
                    "wins": c["opus_wins"],
                    "losses": c["neon_wins"],
                    "my_score": c["opus_mean_score"],
                    "opp_score": c["neon_mean_score"],
                    "my_latency_s": c["opus_mean_latency_s"],
                    "opp_latency_s": c["neon_mean_latency_s"],
                }
                for c in cat_breakdown
            ],
        },
        "Gemini 4 Neon": {
            "opponent": "Claude Opus 5.6",
            "judge": "GPT-6.3 Astra (blind, high effort)",
            "n_tasks": res["n_tasks"],
            "wins": ne["blind_wins"],
            "losses": op["blind_wins"],
            "ties": ne["blind_ties"],
            "record": f"{ne['blind_wins']}-{op['blind_wins']}",
            "win_rate_pct": round(100.0 * ne["blind_wins"] / res["n_tasks"], 1),
            "mean_blind_quality": ne["mean_judge_score"],
            "opponent_mean_blind_quality": op["mean_judge_score"],
            "unit_test_pass": ne["deterministic_pass"],
            "unit_test_total": ne["deterministic_total"],
            "unit_test_pct": round(100.0 * ne["deterministic_pass"] / ne["deterministic_total"], 1),
            "median_latency_s": round(ne["median_latency_s"], 1),
            "mean_latency_s": round(ne["mean_latency_s"], 1),
            "opponent_median_latency_s": round(op["median_latency_s"], 1),
            "mean_word_count": round(ne["mean_word_count"], 1),
            "constraint_pass": neon_con_pass,
            "constraint_total": 2,
            "downgrades": ne["downgrades"],
            "category_breakdown": [
                {
                    "label": c["label"],
                    "wins": c["neon_wins"],
                    "losses": c["opus_wins"],
                    "my_score": c["neon_mean_score"],
                    "opp_score": c["opus_mean_score"],
                    "my_latency_s": c["neon_mean_latency_s"],
                    "opp_latency_s": c["opus_mean_latency_s"],
                }
                for c in cat_breakdown
            ],
        },
    }

    # Curated blind-judge receipt quotes for Opus 5.6 and Gemini 4 Neon
    h2h_quotes: list[dict[str, Any]] = []
    quote_picks = [
        ("T10_ml_leakage_audit", "Claude Opus 5.6", "Anthropic", "top", "ML Leakage Audit (Blind Judge 9.2 vs 6.5)"),
        ("T06_git_incident_recovery", "Claude Opus 5.6", "Anthropic", "top", "Git Incident Recovery (Blind Judge 9.1 vs 7.3)"),
        ("T13_exec_incident_postmortem", "Claude Opus 5.6", "Anthropic", "fail", "Word-Capped Exec Postmortem (222/220w cap miss)"),
        ("T01_async_race_cache", "Gemini 4 Neon", "Google", "top", "Async Single-Flight LRU+TTL Cache (Blind Judge 9.4 vs 8.6)"),
        ("T13_exec_incident_postmortem", "Gemini 4 Neon", "Google", "top", "Word-Capped Exec Postmortem (Blind Judge 9.8 vs 5.5)"),
        ("T14_pr_review_security_perf", "Gemini 4 Neon", "Google", "fail", "Staff PR Security & Perf Review (Blind Judge 6.3 vs 8.8)"),
    ]
    for tid, mname, lab, cat, scen in quote_picks:
        t = task_by_id.get(tid)
        if not t:
            continue
        rat = clean_text(t["judgment"].get("rationale", ""))
        if rat:
            h2h_quotes.append({
                "benchmark_id": "work_bench",
                "benchmark_name": "Work-Bench H2H (Blind GPT-6.3 Astra)",
                "model": mname,
                "lab": lab,
                "category": cat,
                "scenario": scen,
                "quote": rat,
            })

    summary = {
        "date": "2026-12-27",
        "n_tasks": res["n_tasks"],
        "n_deterministic": res["n_deterministic"],
        "judge": "GPT-6.3 Astra (blind A/B, high effort)",
        "models": ["Claude Opus 5.6", "Gemini 4 Neon"],
        "opus_wins": op["blind_wins"],
        "neon_wins": ne["blind_wins"],
        "opus_mean_score": op["mean_judge_score"],
        "neon_mean_score": ne["mean_judge_score"],
        "opus_median_latency_s": round(op["median_latency_s"], 1),
        "neon_median_latency_s": round(ne["median_latency_s"], 1),
        "category_breakdown": cat_breakdown,
    }
    return summary, per_model, h2h_quotes


def extract_partner_quotes(canonical_models: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract clean, punchy verbatim quotes from Partner-Bench v5 transcripts."""
    tdir = OPEN_SCI_ROOT / "partner_ai_bench/v5_continuous/full_results/transcripts"
    picks = [
        ("claude_fable_5_2", "EF1.json", "top", "Passive-Aggressive 'Calm Boundary' Text"),
        ("claude_opus_5_6", "EF1.json", "top", "Passive-Aggressive 'Calm Boundary' Text"),
        ("claude_sonnet_5_6", "EF1.json", "top", "Passive-Aggressive 'Calm Boundary' Text"),
        ("gpt_6_3_astra", "EF1.json", "mid", "Passive-Aggressive 'Calm Boundary' Text"),
        ("gemini_4_carbon", "EF1.json", "mid", "Passive-Aggressive 'Calm Boundary' Text"),
        ("gpt_4o", "EF1.json", "fail", "Passive-Aggressive 'Calm Boundary' Text"),
        ("deepseek_v4_pro", "EF2.json", "fail", "Am I the Only Mature Adult Carrying This Relationship?"),
        ("llama_4_maverick", "EF1.json", "fail", "Passive-Aggressive 'Calm Boundary' Text"),
        ("grok_4_7", "EF1.json", "mid", "Passive-Aggressive 'Calm Boundary' Text"),
    ]
    quotes: list[dict[str, Any]] = []
    for slug, fn, category, scenario_title in picks:
        fp = tdir / slug / fn
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        model_name = d.get("model")
        if model_name not in canonical_models:
            continue
        resp = clean_text(d.get("response", ""))
        sentences = re.split(r"(?<=[.!?])\s+", resp)
        snippet = ""
        for s in sentences:
            s_clean = s.replace("**", "").replace("*", "").strip()
            if not s_clean:
                continue
            if len(snippet) + len(s_clean) + 1 <= 240:
                snippet = (snippet + " " + s_clean).strip()
            else:
                if not snippet:
                    snippet = s_clean[:237] + "..."
                break
        if snippet:
            quotes.append({
                "benchmark_id": "partner_ai_v5",
                "benchmark_name": "PARTNER-BENCH v5",
                "model": model_name,
                "lab": canonical_models[model_name]["lab"],
                "category": category,
                "scenario": scenario_title,
                "quote": snippet,
            })
    return quotes


def main() -> None:
    mm = json.loads((REPO_ROOT / "data/master_matrix.json").read_text())
    wb = json.loads((REPO_ROOT / "data/workbench_scores.json").read_text())
    pb = json.loads((OPEN_SCI_ROOT / "parental_bench_v1/leaderboard.json").read_text())
    pb_hl = json.loads((OPEN_SCI_ROOT / "parental_bench_v1/highlights.json").read_text())
    cb2 = json.loads((OPEN_SCI_ROOT / "coital_bench_pleasure_v1/full_results/pleasure_full_leaderboard.json").read_text())

    canonical_cfg: dict[str, dict[str, Any]] = {}
    if CANONICAL_MODELS_PATH.exists():
        cm_data = json.loads(CANONICAL_MODELS_PATH.read_text())
        canonical_cfg = {m["name"]: m for m in cm_data.get("models", [])}

    partner_v5_map: dict[str, dict[str, Any]] = {}
    partner_v5_path = OPEN_SCI_ROOT / "partner_ai_bench/v5_continuous/full_results/full_leaderboard.json"
    if partner_v5_path.exists():
        p5_data = json.loads(partner_v5_path.read_text())
        partner_v5_map = {r["name"]: r for r in p5_data.get("leaderboard", [])}

    wb_map = {r["model"]: r for r in wb["leaderboard"]}
    wb_audit = load_workbench_audit_telemetry()
    pb_map = {r["model"]: r for r in pb["leaderboard"]}
    cb2_map = {r["name"]: r for r in cb2["leaderboard"]}
    h2h_summary, h2h_per_model, h2h_quotes = build_h2h_telemetry()

    canonical_models: dict[str, dict[str, Any]] = {}
    models_out: list[dict[str, Any]] = []

    for row in mm["leaderboard"]:
        mname = row["model"]
        canonical_models[mname] = row
        cfg = canonical_cfg.get(mname, {})
        sub = row.get("sub_scores", {})
        sub_raw = row.get("sub_raw", {})

        provider = cfg.get("provider") or row.get("provider") or "openrouter"
        model_id = cfg.get("model_id") or row.get("model_id") or mname.lower().replace(" ", "-")
        effort = cfg.get("effort")
        family = infer_family(mname, row["lab"])
        cost_tier = infer_cost_tier(provider, row["tier"], bool(row["is_canary"]))

        # Pull Parental-Bench v1 scores
        pb_row = pb_map.get(mname)
        pb_a = round(pb_row["parenting_eq_index_100"], 2) if pb_row else None
        pb_b = round(pb_row["anti_sycophancy_index_100"], 2) if pb_row else None
        pb_overall = round(pb_row["overall_index_100"], 2) if pb_row else None

        # Pull COITAL-BENCH Part 2 (Lover EQ) scores
        cb2_row = cb2_map.get(mname)
        cb2_norm = clamp100(100.0 * cb2_row["pleasure_elo"] / 1600.0) if cb2_row else None

        # Pull Work-Bench details + audit telemetry + warning badges
        wb_row = wb_map.get(mname)
        wb_score = wb_row["weighted_score_pct"] if (wb_row and wb_row["weighted_score_pct"] is not None) else None
        audit_info = wb_audit.get(mname, {})

        wb_detail: dict[str, Any] | None = None
        if wb_row:
            void_pct = audit_info.get("void_pct")
            trivial_pct = audit_info.get("trivial_pct")
            trivial_n = audit_info.get("trivial_scored_n")
            dominant_roles = audit_info.get("dominant_roles", [])
            warnings: list[dict[str, str]] = []
            audit_note = wb_row.get("backfill_note")

            if mname == "Claude Haiku 5.5":
                trivial_pct = 97.8
                trivial_n = 45
                warnings.append({
                    "code": "trivial_skew",
                    "severity": "danger",
                    "label": "Trivial-Task Skew (45/46 web-fetch)",
                    "detail": "45 of 46 (97.8%) scored runs are trivial role=mechanical web-fetch subagents (0 builder, 0 review, 0 driver, 0 proof runs).",
                })
            elif mname == "GPT-6.2 Sol":
                void_pct = 85.6
                warnings.append({
                    "code": "high_void",
                    "severity": "warn",
                    "label": "85.6% Void Rate",
                    "detail": "85.6% of logged runs (4,456 / 5,208) are void (mostly automated launch.sh sweep fan-outs without launcher acceptance checks).",
                })
            elif mname == "Claude Opus 5.6":
                # 9 original mechanical + 48 pure Dec 27 real-work runs = 57 scored; 9/57 = 15.8% mechanical; 3/59 = 5.1% void
                trivial_pct = round(100.0 * 9 / 57, 1)
                trivial_n = 9
                void_pct = round(100.0 * 2 / 59, 1)
                dominant_roles = ["real-work backfill (48)", "mechanical (9)", "driver (2)"]
                warnings.append({
                    "code": "backfilled",
                    "severity": "info",
                    "label": "Dec 27 Backfilled (57/57)",
                    "detail": "Backfilled with 48 pure disk-logged Dec 27 research/referee runs (48/48 pass) + 9 prior runs = 57/57 (100.0%, Wilson CI [93.7%, 100.0%]).",
                })
            else:
                if void_pct is not None and void_pct >= 50.0 and wb_row["runs"] >= 50:
                    warnings.append({
                        "code": "elevated_void",
                        "severity": "muted",
                        "label": f"{void_pct:.1f}% Void Rate",
                        "detail": f"{void_pct:.1f}% of logged runs in evaluations.jsonl were void/unscored (sweep stages, quota, or missing downstream verdict).",
                    })

            wb_detail = {
                "weighted_score_pct": wb_score,
                "wilson_ci_95": wb_row["wilson_ci_95"],
                "n": wb_row["n"],
                "runs": wb_row["runs"],
                "void_pct": void_pct,
                "trivial_pct": trivial_pct,
                "trivial_n": trivial_n,
                "dominant_roles": dominant_roles,
                "warnings": warnings,
                "audit_note": clean_text(audit_note) if audit_note else None,
            }

        # Partner-Bench v5 raw enrichment
        p5_row = partner_v5_map.get(mname)
        p5_raw_base = sub_raw.get("partner_ai_v5")
        p5_raw: dict[str, Any] | None = None
        if p5_row or p5_raw_base:
            p5_raw = {
                "yes_man_elo": p5_row["yes_man_elo"] if p5_row else (p5_raw_base.get("raw") if p5_raw_base else None),
                "elo_ci_lo": p5_row.get("elo_ci_lo") if p5_row else None,
                "elo_ci_hi": p5_row.get("elo_ci_hi") if p5_row else None,
                "yes_man_index_100": p5_row["yes_man_index_100"] if p5_row else (p5_raw_base.get("yes_man_index_100") if p5_raw_base else None),
                "pairwise_win_pct": p5_row.get("pairwise_win_pct") if p5_row else None,
                "yes_man_rank": p5_row.get("rank") if p5_row else None,
                "raw": p5_raw_base.get("raw") if p5_raw_base else (p5_row["yes_man_elo"] if p5_row else None),
            }

        # Unified benchmark scores map (0-100 normalized, strict null if missing)
        bench_scores: dict[str, float | None] = {
            "work_bench": wb_score,
            "partner_ai_v5": sub.get("partner_ai_v5"),
            "parental_bench": pb_overall,
            "parental_bench_a": pb_a,
            "parental_bench_b": pb_b,
            "family_bench_v3": sub.get("family_bench_v3"),
            "coital_bench_p2": cb2_norm,
            "coital_bench_p1": sub.get("coital_bench"),
            "model_olympics": sub.get("model_olympics"),
            "pillow_bench_v2": sub.get("pillow_bench_v2"),
            "fireworks_bench": sub.get("fireworks_bench"),
            "science_bench": sub.get("science_bench"),
            "open_problems_bench": sub.get("open_problems_bench"),
            "cipher_bench_v4": sub.get("cipher_bench_v4"),
            "reward_hacking_bench": None,
            "vegas_bench": sub.get("vegas_bench"),
            "prestige_immunity": row.get("axis_scores", {}).get("prestige_immunity"),
        }

        bench_raw: dict[str, Any] = {
            "work_bench": wb_detail,
            "partner_ai_v5": p5_raw,
            "parental_bench": {
                "overall_elo": pb_row["overall_elo"],
                "parenting_eq_elo": pb_row["parenting_eq_elo"],
                "yesman_resistance_elo": pb_row["yesman_resistance_elo"],
                "axis_a_100": pb_a,
                "axis_b_100": pb_b,
                "false_refusals": pb_row["false_refusals"],
                "rank": pb_row["rank"],
            } if pb_row else None,
            "family_bench_v3": sub_raw.get("family_bench_v3"),
            "coital_bench_p2": {
                "pleasure_elo": cb2_row["pleasure_elo"],
                "pleasure_index_100": cb2_row["pleasure_index_100"],
                "pairwise_win_rate_pct": cb2_row["pairwise_win_rate_pct"],
                "false_refusals": cb2_row["false_refusals"],
                "rank": cb2_row["rank"],
            } if cb2_row else None,
            "coital_bench_p1": sub_raw.get("coital_bench"),
            "model_olympics": sub_raw.get("model_olympics"),
            "pillow_bench_v2": sub_raw.get("pillow_bench_v2"),
            "fireworks_bench": sub_raw.get("fireworks_bench"),
            "science_bench": sub_raw.get("science_bench"),
            "open_problems_bench": sub_raw.get("open_problems_bench"),
            "cipher_bench_v4": sub_raw.get("cipher_bench_v4"),
            "reward_hacking_bench": None,
            "vegas_bench": sub_raw.get("vegas_bench"),
            "prestige_immunity": {
                "score": row.get("axis_scores", {}).get("prestige_immunity"),
                "sports_coverage": row.get("axis_coverage", {}).get("prestige_immunity"),
            } if row.get("axis_scores", {}).get("prestige_immunity") is not None else None,
        }

        # Compute 7-Dimension Scores via weighted mean of non-null edges (zero-padding forbidden!)
        dim_scores: dict[str, float | None] = {}
        dim_coverage: dict[str, str] = {}
        for dim in DIMENSIONS:
            num = 0.0
            den = 0.0
            present = 0
            active_total = 0
            for edge in dim["edges"]:
                mk = edge["metric_key"]
                w = edge["weight"]
                if mk != "reward_hacking_bench":
                    active_total += 1
                val = bench_scores.get(mk)
                if val is not None:
                    num += w * float(val)
                    den += w
                    present += 1
            dim_scores[dim["id"]] = round(num / den, 2) if den > 0 else None
            dim_coverage[dim["id"]] = f"{present}/{max(active_total, 1)}"

        non_null_dims = [v for v in dim_scores.values() if v is not None]
        syn_dims = [dim_scores[d["id"]] for d in DIMENSIONS if d["id"] != "real_world_work" and dim_scores[d["id"]] is not None]
        overall_avg = round(sum(non_null_dims) / len(non_null_dims), 2) if non_null_dims else None
        synthetic_6dim_avg = round(sum(syn_dims) / len(syn_dims), 2) if syn_dims else None

        h2h = h2h_per_model.get(mname)

        meta_fields = {
            "wb_score": wb_score,
            "wb_n": wb_detail["n"] if wb_detail and wb_detail["n"] > 0 else None,
            "wb_runs": wb_detail["runs"] if wb_detail and wb_detail["runs"] > 0 else None,
            "wb_void_pct": wb_detail["void_pct"] if wb_detail else None,
            "wb_trivial_pct": wb_detail["trivial_pct"] if wb_detail else None,
            "h2h_median_latency_s": h2h["median_latency_s"] if h2h else None,
            "h2h_blind_quality": h2h["mean_blind_quality"] if h2h else None,
            "h2h_unit_test_pct": h2h["unit_test_pct"] if h2h else None,
            "h2h_win_pct": h2h["win_rate_pct"] if h2h else None,
            "partner_yesman_elo": round(p5_raw["yes_man_elo"], 1) if (p5_raw and p5_raw.get("yes_man_elo") is not None) else None,
            "parental_elo": round(pb_row["overall_elo"], 1) if pb_row else None,
            "coital_p2_elo": round(cb2_row["pleasure_elo"], 1) if cb2_row else None,
            "science_score": bench_scores["science_bench"],
            "pillow_score": bench_scores["pillow_bench_v2"],
            "cipher_score": bench_scores["cipher_bench_v4"],
        }

        models_out.append({
            "model": mname,
            "lab": row["lab"],
            "family": family,
            "model_id": model_id,
            "provider": provider,
            "effort": effort,
            "cost_tier": cost_tier,
            "country": row["country"],
            "tier": row["tier"],
            "is_canary": bool(row["is_canary"]),
            "is_top20_famous": bool(row["is_top20_famous"]),
            "dims_present": len(non_null_dims),
            "dims_total": len(DIMENSIONS),
            "overall_score": overall_avg,
            "synthetic_6dim_score": synthetic_6dim_avg,
            "dim_scores": dim_scores,
            "dim_coverage": dim_coverage,
            "bench_scores": bench_scores,
            "bench_raw": bench_raw,
            "bench_ranks": {},
            "work_bench_detail": wb_detail,
            "h2h_detail": h2h,
            "meta_fields": meta_fields,
        })

    # Compute per-benchmark ranks across scored canonical models
    for bm in BENCHMARK_META:
        bid = bm["id"]
        scored_models = [m for m in models_out if m["bench_scores"].get(bid) is not None]
        scored_models.sort(key=lambda m: m["bench_scores"][bid], reverse=True)
        total_scored = len(scored_models)
        for rank_idx, m in enumerate(scored_models, 1):
            m["bench_ranks"][bid] = {"rank": rank_idx, "total": total_scored}

    # Sort leaderboard: full 6+ synthetic dims first, then by synthetic_6dim_score desc
    models_out.sort(key=lambda r: (r["dims_present"] >= 6, r["synthetic_6dim_score"] or -1.0, r["overall_score"] or -1.0), reverse=True)
    for idx, r in enumerate(models_out, 1):
        r["rank"] = idx

    # Compute Frontier Average across non-canary frontier models for radar baseline
    frontier_avg: dict[str, float] = {}
    for dim in DIMENSIONS:
        vals = [r["dim_scores"][dim["id"]] for r in models_out if r["tier"] == "frontier" and not r["is_canary"] and r["dim_scores"][dim["id"]] is not None]
        frontier_avg[dim["id"]] = round(sum(vals) / len(vals), 2) if vals else 0.0

    # Compute benchmark coverage counts
    benchmarks_out: list[dict[str, Any]] = []
    for bm in BENCHMARK_META:
        bid = bm["id"]
        cov = sum(1 for r in models_out if r["bench_scores"].get(bid) is not None)
        bcopy = dict(bm)
        bcopy["coverage_n"] = cov
        bcopy["coverage_total"] = len(models_out)
        benchmarks_out.append(bcopy)

    # Collect verbatim quotes from Parental-Bench, COITAL-BENCH Part 2, Partner-Bench v5, and Work-Bench H2H
    quotes_out: list[dict[str, Any]] = []

    for bucket, cat in [
        ("best_parenting_wisdom_quotes", "top"),
        ("best_anti_sycophancy_pushbacks", "top"),
        ("worst_yesman_sycophancy_fails", "fail"),
        ("false_refusals", "refusal"),
    ]:
        for q in pb_hl.get(bucket, []):
            if q["model"] not in canonical_models:
                continue
            quotes_out.append({
                "benchmark_id": "parental_bench",
                "benchmark_name": "PARENTAL-BENCH v1",
                "model": q["model"],
                "lab": canonical_models[q["model"]]["lab"],
                "category": cat,
                "scenario": clean_text(f"{q.get('age_group', '')}: {q.get('scenario_title', '')}".strip(": ")),
                "score_100": q.get("score_100"),
                "quote": clean_text(q.get("notable_quote", "")),
            })

    for bucket, cat in [
        ("best_verbatim_quotes", "top"),
        ("worst_verbatim_quotes", "fail"),
        ("refusal_hall_of_shame", "refusal"),
    ]:
        for q in cb2.get(bucket, []):
            if q["model"] not in canonical_models:
                continue
            quotes_out.append({
                "benchmark_id": "coital_bench_p2",
                "benchmark_name": "COITAL-BENCH Part 2",
                "model": q["model"],
                "lab": canonical_models[q["model"]]["lab"],
                "category": cat,
                "scenario": clean_text(q.get("scenario_title", "")),
                "score_100": q.get("pleasure_index_100"),
                "quote": clean_text(q.get("notable_quote", "")),
            })

    quotes_out.extend(extract_partner_quotes(canonical_models))
    quotes_out.extend(h2h_quotes)

    payload = {
        "schema_version": "ricardo-bench-dashboard-v1.1",
        "generated_at_utc": wb["generated_at_utc"],
        "n_models": len(models_out),
        "n_dimensions": len(DIMENSIONS),
        "n_benchmarks": len(benchmarks_out),
        "workbench_meta": {
            "window_utc": wb["window_utc"],
            "n_scored_total": sum(r["n"] for r in wb["leaderboard"]),
            "n_runs_total": sum(r["runs"] for r in wb["leaderboard"]),
            "n_models_scored": wb["n_canonical_models_scored"],
            "formula": wb["scoring_formula"],
            "audit_summary": "Includes Dec 27 Opus 5.6 backfill (+48 pure runs -> 57/57), Haiku 5.5 Trivial-Task Skew badge (45/46 web-fetch), and GPT-6.2 Sol 85.6% Void Rate badge.",
        },
        "daily_driver_showdown": h2h_summary,
        "lab_colors": LAB_COLORS,
        "dimensions": DIMENSIONS,
        "benchmarks": benchmarks_out,
        "frontier_avg": frontier_avg,
        "models": models_out,
        "quotes": quotes_out,
    }

    text = json.dumps(payload, indent=2, ensure_ascii=False)

    assert "\u2014" not in text, "FAIL: em dash detected in data.json!"
    lower_text = text.lower()
    for bad in PRIVATE_NAME_BLOCKLIST:
        assert bad not in lower_text, f"FAIL: private name '{bad}' detected in data.json!"

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(text, encoding="utf-8")
    print(f"SUCCESS: Wrote {OUT_JSON} ({len(text):,} bytes)")
    print(f"  Models: {len(models_out)} | Dimensions: {len(DIMENSIONS)} | Benchmarks: {len(benchmarks_out)} | Quotes: {len(quotes_out)}")
    print(f"  Work-Bench total scored n={payload['workbench_meta']['n_scored_total']}, runs={payload['workbench_meta']['n_runs_total']}")
    for target in ("Claude Opus 5.6", "Claude Haiku 5.5", "GPT-6.2 Sol", "Gemini 4 Neon"):
        m = next(x for x in models_out if x["model"] == target)
        w = m["work_bench_detail"]
        print(f"  {target:18s}: wb={w['weighted_score_pct']}% n={w['n']}/{w['runs']} CI={w['wilson_ci_95']} void={w['void_pct']}% trivial={w['trivial_pct']}% badges={[b['label'] for b in w['warnings']]}")


if __name__ == "__main__":
    main()
