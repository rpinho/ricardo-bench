"""Export privacy-scrubbed aggregate Work-Bench scores from public LEADERBOARD.md.

Reads ONLY the already egress-gated everyday-work summary table in LEADERBOARD.md
and writes aggregate model names, weighted scores, Wilson 95% CIs, and n to
ricardo-bench/data/workbench_scores.json. Zero private task names, paths, or receipts.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .registry import DATA_DIR, load_canonical_models

DEFAULT_LEADERBOARD = Path.home() / "dev" / "ai-research-tools" / "LEADERBOARD.md"
DEFAULT_OUTPUT = DATA_DIR / "workbench_scores.json"

# Explicit mapping from LEADERBOARD.md model slugs to canonical RICARDO-BENCH names.
# Effort-matched canonical slugs map 1-to-1; secondary effort tiers go to effort_variants.
CANONICAL_SLUG_MAP: dict[str, str] = {
    "gemini-4-carbon-high": "Gemini 4 Carbon",
    "gemini-4-neon-high": "Gemini 4 Neon",
    "gemini-4-hydrogen-medium": "Gemini 4 Hydrogen",
    "claude-opus-5-6": "Claude Opus 5.6",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-opus-4-8": "Claude Opus 4.8",
    "claude-fable-5-2": "Claude Fable 5.2",
    "claude-sonnet-5-6": "Claude Sonnet 5.6",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "gpt-6.3-astra": "GPT-6.3 Astra",
    "gpt-6.2-astra": "GPT-6.2 Astra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "deepseek/deepseek-v4.1-flash-1017": "DeepSeek V4.1 Flash",
    "moonshotai/kimi-k3.1-pro": "Kimi K3.1 Pro",
}

SCORE_RE = re.compile(
    r"^(?P<pct>\d+(?:\.\d+)?)%\s+\[(?P<lo>\d+(?:\.\d+)?)%,\s*(?P<hi>\d+(?:\.\d+)?)%\]\s+\(n=(?P<n>\d+)\)$"
)
EMPTY_SCORE_RE = re.compile(r"^-\s+\(n=0\)$")
WINDOW_RE = re.compile(r"Everyday work over 30 days:\s*([^\n.]+)\.")


def _parse_score_cell(cell: str) -> tuple[float | None, list[float] | None, int]:
    cell = cell.strip()
    m = SCORE_RE.match(cell)
    if m:
        return (
            round(float(m.group("pct")), 1),
            [round(float(m.group("lo")), 1), round(float(m.group("hi")), 1)],
            int(m.group("n")),
        )
    if EMPTY_SCORE_RE.match(cell):
        return None, None, 0
    return None, None, 0


def _git_head_short(repo_dir: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except Exception:
        return None


def export_workbench_scores(
    leaderboard_path: Path = DEFAULT_LEADERBOARD,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    text = leaderboard_path.read_text(encoding="utf-8")
    window_match = WINDOW_RE.search(text)
    window_utc = window_match.group(1).strip() if window_match else "unknown"

    canon = load_canonical_models()
    canon_names = {m["name"] for m in canon["models"]}

    # Parse only the primary everyday-work markdown table (stops at first blank line after table).
    lines = text.splitlines()
    in_table = False
    by_slug: dict[str, dict[str, Any]] = {}

    for line in lines:
        if line.startswith("| Model | Rank (Ricardo: taste + cost) |"):
            in_table = True
            continue
        if not in_table:
            continue
        if line.startswith("|---"):
            continue
        if not line.startswith("|"):
            break
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 6:
            continue
        slug = parts[0]
        try:
            runs = int(parts[2])
        except ValueError:
            runs = 0
        pct, ci, n = _parse_score_cell(parts[3])
        if slug not in by_slug:
            by_slug[slug] = {
                "source_model_id": slug,
                "weighted_score_pct": pct,
                "wilson_ci_95": ci,
                "n": n,
                "runs": runs,
            }

    leaderboard: list[dict[str, Any]] = []
    effort_variants: list[dict[str, Any]] = []

    for slug, rec in by_slug.items():
        cname = CANONICAL_SLUG_MAP.get(slug)
        if cname and cname in canon_names:
            leaderboard.append(
                {
                    "model": cname,
                    "source_model_id": slug,
                    "weighted_score_pct": rec["weighted_score_pct"],
                    "wilson_ci_95": rec["wilson_ci_95"],
                    "n": rec["n"],
                    "runs": rec["runs"],
                }
            )
        else:
            effort_variants.append(rec)

    # Sort leaderboard by Wilson lower bound desc, then weighted score desc, then n desc
    leaderboard.sort(
        key=lambda r: (
            1 if r["n"] > 0 else 0,
            r["wilson_ci_95"][0] if r["wilson_ci_95"] else -1.0,
            r["weighted_score_pct"] if r["weighted_score_pct"] is not None else -1.0,
            r["n"],
        ),
        reverse=True,
    )
    effort_variants.sort(key=lambda r: (r["n"], r["runs"]), reverse=True)

    payload: dict[str, Any] = {
        "schema_version": "work-bench-v1.0",
        "benchmark": "Work-Bench (30-Day Real-World Agentic Outcomes)",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_utc": window_utc,
        "source_repo": "rpinho/rstack",
        "source_commit": _git_head_short(leaderboard_path.parent),
        "separation_policy": (
            "Strictly real-world everyday agentic work (probes, synthetic bench runs, "
            "quota errors, harness failures, and void runs excluded). Zero overlap "
            "with synthetic RICARDO-BENCH axes."
        ),
        "scoring_formula": "weighted_score = (pass + 0.5 * partial) / n; Wilson 95% confidence interval.",
        "n_canonical_models_scored": sum(1 for r in leaderboard if r["n"] > 0),
        "leaderboard": leaderboard,
        "effort_and_legacy_variants": effort_variants,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = export_workbench_scores()
    print(
        f"Exported {result['n_canonical_models_scored']} scored canonical models "
        f"({len(result['leaderboard'])} canonical rows, "
        f"{len(result['effort_and_legacy_variants'])} variant rows) -> {DEFAULT_OUTPUT}"
    )
