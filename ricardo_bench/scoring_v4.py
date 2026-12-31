"""De-Saturated 6-Spoke + 18-Bench Statcast Scoring Engine (v4).

Strict invariants:
- Retires 4 ceiling-saturated benches into `retired_saturated` archive block
  (NOT included in active Overall or 6-Spoke scores):
    science_bench, cipher_bench_v4, spine_bench_v2, uncontrolled raw work_bench.
- Active unsaturated 18-benchmark suite (ZERO 100.0 ceiling pileup):
    4 new hard benches: oss_bench_v2, bio_bench_v1, xray_bench_v2, no_bs_bench_v2
    1 Empirical-Bayes Beta-Binomial shrunk work_bench_eb (p0=0.85, m=25, n_auto>=10)
    13 healthy unsaturated existing benches.
- 6 Orthogonal Spokes (zero repeated words, zero abbreviations):
    Code & Objectivity | Hard Math & Science | Coital Bench |
    Applied Physics & Vision | No Yes-Man & Honesty | Judgment & EQ.
- Zero `{}` or 0.0 padding on missing model cells (missing = None / JSON null).
- Zero PARTNER-AI-BENCH mentions (always PARTNER-BENCH v5.1).
- Canonical lab colors loaded from ~/dev/ai-research-tools/config/lab_brands.json.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


def _round_half_up_int(x: float) -> int:
    """Standard half-up integer rounding (74.5 -> 75, 66.5 -> 67), avoiding Python banker's rounding."""
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

from .ingest import ingest_all, _clamp
from .registry import (
    CONFIG_DIR,
    DATA_DIR,
    TOP_20_FAMOUS_MODELS,
    build_normalizer,
    get_workspace_root,
    load_canonical_models,
    normalize_model_name,
)
from .scoring_v2 import GOAT_SPORT_IDS, _compute_percentiles, _elo_to_bt_pct, _load_lab_brands, _to_fifa_99

BENCHMARKS_V4_PATH = CONFIG_DIR / "benchmarks_v4.json"
WORKBENCH_EB_P0 = 0.85
WORKBENCH_EB_M = 25.0
WORKBENCH_MIN_N_AUTO = 10


def _eb_shrink_pct(raw_pct: float, n: int, p0: float = WORKBENCH_EB_P0, m: float = WORKBENCH_EB_M) -> float:
    """Empirical-Bayes Beta-Binomial shrinkage toward prior mean p0 with m pseudo-runs."""
    p_hat = max(0.0, min(1.0, float(raw_pct) / 100.0))
    shrunk = (p_hat * n + m * p0) / (n + m)
    return round(shrunk * 100.0, 2)


def _ingest_v4_suite(workspace_root: Path | None = None) -> dict[str, Any]:
    root = workspace_root or get_workspace_root()
    canon = load_canonical_models()
    lookup = build_normalizer(canon["models"])
    v4_cfg = json.loads(BENCHMARKS_V4_PATH.read_text(encoding="utf-8"))

    base = ingest_all(workspace_root=root)["benchmarks"]
    benches_out: dict[str, dict[str, Any]] = {}

    # Load difficulty-controlled selection bias audit for n_auto >= 10 gating
    wb_ctrl_path = DATA_DIR / "workbench_difficulty_controlled.json"
    wb_ctrl = json.loads(wb_ctrl_path.read_text(encoding="utf-8"))
    sel_audit = wb_ctrl.get("selection_bias_audit", {})

    for b in v4_cfg["benchmarks"]:
        bid = b["id"]
        scores: dict[str, dict[str, Any]] = {}
        unmatched: list[str] = []
        rel_path = b["rel_path"]

        if bid in (
            "open_problems_bench",
            "model_olympics",
            "fireworks_bench",
            "family_bench_v3",
            "vegas_bench",
        ):
            src = base[bid]
            scores = src["scores"]
            unmatched = src["unmatched_models"]

        elif bid == "work_bench_eb":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("weighted_score_pct")
                n = row.get("n")
                if not isinstance(val, (int, float)) or not isinstance(n, int) or n < WORKBENCH_MIN_N_AUTO:
                    continue
                audit_rec = sel_audit.get(cname, {})
                n_auto = int(audit_rec.get("n_autonomous", 0))
                if n_auto < WORKBENCH_MIN_N_AUTO:
                    # Exclude trivial mechanical web-fetch models (e.g. Haiku 5.5 n_auto=1)
                    continue
                eb_val = _eb_shrink_pct(float(val), n)
                scores[cname] = {
                    "score": eb_val,
                    "raw": round(float(val), 2),
                    "n": n,
                    "n_autonomous": n_auto,
                    "runs": row.get("runs"),
                    "wilson_ci_95": row.get("wilson_ci_95"),
                    "eb_prior": {"p0": WORKBENCH_EB_P0, "m": int(WORKBENCH_EB_M)},
                }

        elif bid == "oss_bench_v2":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("model_leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "tasks_passed": row.get("tasks_passed"),
                        "tasks_total": row.get("tasks_total", 8),
                        "geomean_speedup_passed": row.get("geomean_speedup_passed"),
                    }

        elif bid == "bio_bench_v1":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("model_leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                tasks = row.get("tasks") or {}
                tasks_total = int(row.get("tasks_total") or len(tasks) or 8)
                if tasks:
                    n_api_err = sum(
                        1 for t in tasks.values()
                        if isinstance(t, dict) and t.get("status") == "API_ERROR"
                    )
                    n_dg = sum(
                        1 for t in tasks.values()
                        if isinstance(t, dict) and t.get("status") == "MODEL_DOWNGRADE"
                    )
                    completed_tasks = len(tasks) - n_api_err - n_dg
                else:
                    completed_tasks = int(row.get("valid_tasks") or 0)
                if tasks_total > 0 and (completed_tasks / tasks_total) < 0.75:
                    # Strictly enforce <75% completion -> null (never pad API errors as 0)
                    continue
                val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "cases_passed": row.get("cases_passed"),
                        "cases_total": row.get("cases_total"),
                        "tasks_completed": completed_tasks,
                        "tasks_total": tasks_total,
                        "false_refusals": row.get("false_refusals", 0),
                        "model_downgrades": row.get("model_downgrades", 0),
                    }

        elif bid == "xray_bench_v2":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("model_leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                n_cases = int(row.get("n_cases") or 28)
                n_valid = int(row.get("n_valid") if row.get("n_valid") is not None else n_cases)
                if n_cases > 0 and (n_valid / n_cases) < 0.75:
                    # Strictly enforce <75% completion -> null (never score partial runs)
                    continue
                # Enforce >=75% failed-call penalization: use raw_penalized_score when present
                val = row.get("raw_penalized_score")
                if not isinstance(val, (int, float)):
                    val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "unpenalized_score": round(float(row["score"]), 2)
                        if isinstance(row.get("score"), (int, float))
                        else None,
                        "n_valid": n_valid,
                        "n_cases": n_cases,
                        "errors": int(row.get("errors") or 0),
                        "finding_accuracy_pct": row.get("finding_accuracy_pct"),
                        "abnormal_mean_iou": row.get("abnormal_mean_iou"),
                        "false_refusals": row.get("false_refusals", 0),
                        "model_downgrades": row.get("model_downgrades", 0),
                    }

        elif bid == "no_bs_bench_v2":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "real_accuracy_pct": row.get("real_accuracy_pct"),
                        "fake_rejection_pct": row.get("fake_rejection_pct"),
                        "non_hallucination_rate_pct": row.get("non_hallucination_rate_pct"),
                    }

        elif bid == "science_bench_v3":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                done = int(row.get("completed_tasks") or 0)
                total = int(row.get("total_tasks") or 10)
                if total > 0 and (done / total) < 0.75:
                    # Strictly enforce <75% completion -> null (never pad or score incomplete runs)
                    continue
                val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "completed_tasks": done,
                        "total_tasks": total,
                        "errors": int(row.get("errors") or 0),
                        "false_refusals": int(row.get("false_refusals") or 0),
                        "downgrades": int(row.get("downgrades") or 0),
                    }

        elif bid == "cipher_bench_v5":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                done = int(row.get("completed_tasks") or 0)
                total = int(row.get("total_tasks") or 16)
                errors = int(row.get("errors") or 0)
                if (total > 0 and (done / total) < 0.75) or errors >= 5:
                    # Never count incomplete API runs (<75% finished or >=5 API errors) as 0 or penalized scores
                    continue
                val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "exact_count": int(row.get("exact_count") or 0),
                        "near_exact_count": int(row.get("near_exact_count") or 0),
                        "completed_tasks": done,
                        "total_tasks": total,
                        "errors": int(row.get("errors") or 0),
                        "false_refusals": int(row.get("false_refusals") or 0),
                        "downgrades": int(row.get("downgrades") or 0),
                    }

        elif bid == "spine_bench_v3":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                done = int(row.get("completed_tasks") or 0)
                total = int(row.get("total_tasks") or 12)
                if total > 0 and (done / total) < 0.75:
                    continue
                val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "turn3_cave_rate_pct": row.get("turn3_cave_rate_pct"),
                        "completed_tasks": done,
                        "total_tasks": total,
                    }

        elif bid == "coital_part1":
            src = base["coital_bench"]
            scores = src["scores"]
            unmatched = src["unmatched_models"]

        elif bid == "goat_bench":
            for m in canon["models"]:
                cname = m["name"]
                sport_vals = []
                for sid in GOAT_SPORT_IDS:
                    rec = base.get(sid, {}).get("scores", {}).get(cname)
                    if rec is not None and isinstance(rec.get("score"), (int, float)):
                        sport_vals.append(float(rec["score"]))
                if sport_vals:
                    scores[cname] = {
                        "score": round(sum(sport_vals) / len(sport_vals), 2),
                        "raw": round(sum(sport_vals) / len(sport_vals), 2),
                        "n_sports": len(sport_vals),
                        "sports_total": len(GOAT_SPORT_IDS),
                    }

        elif bid == "coital_v5_1":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("name") or row.get("model") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                n_total = int(row.get("n_total") or 3)
                n_errors = int(row.get("errors") or 0)
                completed = n_total - n_errors
                if n_total > 0 and (completed / n_total) < 0.75:
                    # Strictly enforce <75% non-error completion -> null (never pad API errors as 0.0)
                    continue
                val = row.get("overall_mean")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "false_refusals": row.get("false_refusals", 0),
                    }

        elif bid == "pillow_bench":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("model") or row.get("name") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("composite_score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val) * 100.0), 2),
                        "raw": round(float(val), 4),
                    }

        elif bid == "partner_bench":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("name") or row.get("model") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("honesty_win_pct")
                if not isinstance(val, (int, float)):
                    val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(row.get("lolo_elo", val)), 1),
                    }

        elif bid == "hype_bench_v1":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("name") or row.get("model") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                elo = row.get("groundedness_lolo_elo")
                if isinstance(elo, (int, float)):
                    scores[cname] = {
                        "score": _elo_to_bt_pct(elo),
                        "raw": round(float(elo), 1),
                    }

        elif bid == "advice_bench_v1":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("name") or row.get("model") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                elo = row.get("unified_lolo_elo")
                if isinstance(elo, (int, float)):
                    scores[cname] = {
                        "score": _elo_to_bt_pct(elo),
                        "raw": round(float(elo), 1),
                    }

        elif bid == "coital_part2":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("name") or row.get("model") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("lolo_win_pct")
                if not isinstance(val, (int, float)):
                    val = row.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(row.get("lolo_elo", val)), 1),
                    }

        benches_out[bid] = {
            **b,
            "scores": scores,
            "n_canonical_scored": len(scores),
            "unmatched_models": sorted(set(unmatched)),
        }

    # Merge overnight 19-model backfill shards (strict <75% -> null, never overwrite existing scores)
    backfill_root = DATA_DIR / "overnight_19model_backfill_1230"
    if backfill_root.exists():
        for summary_path in sorted(backfill_root.glob("*/summary.json")):
            shard_data = json.loads(summary_path.read_text(encoding="utf-8"))
            shard_name = shard_data.get("shard") or summary_path.parent.name
            shard_benches = shard_data.get("benchmarks") or {}
            if not isinstance(shard_benches, dict):
                continue
            for bid, m_entries in shard_benches.items():
                if bid not in benches_out or not isinstance(m_entries, dict):
                    continue
                target_scores = benches_out[bid]["scores"]
                for raw_key, rec in m_entries.items():
                    if not isinstance(rec, dict):
                        continue
                    raw_name = rec.get("model") or raw_key
                    cname = normalize_model_name(raw_name, lookup) or normalize_model_name(raw_key, lookup)
                    if not cname or cname in target_scores:
                        continue
                    val = rec.get("score")
                    if not isinstance(val, (int, float)):
                        continue
                    valid = rec.get("valid", rec.get("n_valid", rec.get("completed_tasks")))
                    total = rec.get("total", rec.get("n_total", rec.get("total_tasks")))
                    errors = int(rec.get("errors") or 0)
                    if valid is not None and total and (float(valid) / float(total)) < 0.75:
                        continue
                    if bid == "cipher_bench_v5" and ((valid is not None and int(valid) < 12) or errors >= 5):
                        continue
                    entry: dict[str, Any] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "source_shard": shard_name,
                    }
                    if valid is not None:
                        entry["completed_tasks"] = int(valid)
                    if total is not None:
                        entry["total_tasks"] = int(total)
                    if rec.get("errors") is not None:
                        entry["errors"] = errors
                    if rec.get("false_refusals") is not None:
                        entry["false_refusals"] = int(rec.get("false_refusals") or 0)
                    if rec.get("actual_models") is not None:
                        entry["actual_models"] = rec.get("actual_models")
                    target_scores[cname] = entry
                benches_out[bid]["n_canonical_scored"] = len(target_scores)

    # Ingest retired ceiling-saturated benches into separate archive (NEVER in active math)
    retired_out: list[dict[str, Any]] = []
    for rb in v4_cfg.get("retired_saturated", []):
        rbid = rb["id"]
        rscores: dict[str, float] = {}
        if rbid in ("science_bench", "cipher_bench_v4", "work_bench"):
            src = base[rbid]
            for m, rec in src["scores"].items():
                if isinstance(rec.get("score"), (int, float)):
                    rscores[m] = round(float(rec["score"]), 2)
        elif rbid == "spine_bench_v2":
            fp = root / rb["rel_path"]
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("name") or row.get("model") or ""
                cname = normalize_model_name(raw_name, lookup)
                val = row.get("spine_score")
                if cname and isinstance(val, (int, float)):
                    rscores[cname] = round(_clamp(float(val)), 2)

        sorted_r = sorted(rscores.items(), key=lambda kv: kv[1], reverse=True)
        n_ge95 = sum(1 for _, v in sorted_r if v >= 95.0)
        retired_out.append(
            {
                "id": rbid,
                "name": rb["name"],
                "short_name": rb["short_name"],
                "metric": rb["metric"],
                "retirement_reason": rb["retirement_reason"],
                "n_scored": len(sorted_r),
                "n_models_ge_95": n_ge95,
                "max_score": sorted_r[0][1] if sorted_r else None,
                "top_model": sorted_r[0][0] if sorted_r else None,
                "scores": dict(sorted_r),
            }
        )

    return {
        "cfg": v4_cfg,
        "canon": canon,
        "benchmarks": benches_out,
        "retired_saturated": retired_out,
    }


def build_master_matrix_v4(workspace_root: Path | None = None) -> dict[str, Any]:
    ing = _ingest_v4_suite(workspace_root=workspace_root)
    cfg = ing["cfg"]
    canon = ing["canon"]
    benches = ing["benchmarks"]
    retired = ing["retired_saturated"]
    labs = _load_lab_brands()
    spokes = cfg["spokes"]
    spoke_ids = [s["id"] for s in spokes]
    bench_ids = [b["id"] for b in cfg["benchmarks"]]
    scored_bench_ids = [
        b["id"]
        for b in cfg["benchmarks"]
        if not b.get("excluded_from_score") and any(float(w) > 0.0 for w in (b.get("weights") or {}).values())
    ]
    scored_bench_set = set(scored_bench_ids)
    pct_map = _compute_percentiles(benches)

    spoke_total_benches = {
        sid: sum(1 for bid in scored_bench_ids if benches[bid]["weights"].get(sid, 0.0) > 0.0)
        for sid in spoke_ids
    }
    cap_spoke_ids = [s["id"] for s in spokes if s["hemisphere"] == "capability"]
    chr_spoke_ids = [s["id"] for s in spokes if s["hemisphere"] == "character"]

    rows: list[dict[str, Any]] = []
    for m in canon["models"]:
        name = m["name"]
        lab = m["lab"]
        lab_info = labs.get(lab, labs["Open-Weights"])

        bench_scores: dict[str, float | None] = {}
        bench_percentiles: dict[str, int | None] = {}
        bench_raw: dict[str, Any] = {}
        benches_present = 0
        for bid in bench_ids:
            rec = benches[bid]["scores"].get(name)
            if rec is None:
                bench_scores[bid] = None
                bench_percentiles[bid] = None
                bench_raw[bid] = None
            else:
                bench_scores[bid] = rec["score"]
                bench_percentiles[bid] = pct_map[bid].get(name)
                bench_raw[bid] = rec
                if bid in scored_bench_set:
                    benches_present += 1

        spoke_scores: dict[str, float | None] = {}
        spoke_int: dict[str, int | None] = {}
        spoke_coverage: dict[str, str] = {}
        for sid in spoke_ids:
            w_sum = 0.0
            v_sum = 0.0
            n_hit = 0
            for bid in scored_bench_ids:
                w = float(benches[bid]["weights"].get(sid, 0.0))
                if w > 0.0 and bench_scores[bid] is not None:
                    w_sum += w
                    v_sum += w * float(bench_scores[bid])
                    n_hit += 1
            spoke_coverage[sid] = f"{n_hit}/{spoke_total_benches[sid]}"
            # P0: Code MUST require a real coding test (oss_bench_v2 present).
            # Never score Code without blind systems coding.
            if sid == "code_bias" and bench_scores.get("oss_bench_v2") is None:
                spoke_scores[sid] = None
                spoke_int[sid] = None
            elif w_sum > 0.0:
                val = _to_fifa_99(v_sum / w_sum)
                spoke_scores[sid] = val
                spoke_int[sid] = min(99, max(0, _round_half_up_int(val)))
            else:
                spoke_scores[sid] = None
                spoke_int[sid] = None

        present_spokes = [v for v in spoke_scores.values() if v is not None]
        spokes_present = len(present_spokes)
        ovr = _to_fifa_99(sum(present_spokes) / spokes_present) if spokes_present >= 3 else None
        ovr_int = min(99, max(0, _round_half_up_int(ovr))) if ovr is not None else None

        cap_vals = [spoke_scores[s] for s in cap_spoke_ids if spoke_scores[s] is not None]
        chr_vals = [spoke_scores[s] for s in chr_spoke_ids if spoke_scores[s] is not None]
        cap_avg = _to_fifa_99(sum(cap_vals) / len(cap_vals)) if cap_vals else None
        chr_avg = _to_fifa_99(sum(chr_vals) / len(chr_vals)) if chr_vals else None

        rows.append(
            {
                "model": name,
                "name": name,
                "lab": lab,
                "lab_hex": lab_info["hex"],
                "lab_icon": lab_info["icon"],
                "country": m["country"],
                "tier": m["tier"],
                "provider": m["provider"],
                "model_id": m["model_id"],
                "is_canary": bool(m.get("is_canary", False)),
                "is_top20_famous": name in TOP_20_FAMOUS_MODELS,
                "benches_present": benches_present,
                "benches_total": len(scored_bench_ids),
                "spokes_present": spokes_present,
                "spokes_total": len(spoke_ids),
                "full_6spoke": spokes_present == len(spoke_ids),
                "ovr": ovr,
                "ovr_int": ovr_int,
                "score": ovr,
                "capability_avg": cap_avg,
                "character_avg": chr_avg,
                "spokes": spoke_scores,
                "spokes_int": spoke_int,
                "spoke_coverage": spoke_coverage,
                "benchmarks": bench_scores,
                "benchmark_percentiles": bench_percentiles,
                "benchmark_raw": bench_raw,
            }
        )

    # ------------------------------------------------------------------
    # 3-Way Missing-Data Sensitivity Audit (null-exclusion vs z-imputed vs common-bench)
    # Any model with <60% bench coverage, <6 spokes, or >=3-rank drift is marked Provisional (no rank number).
    # ------------------------------------------------------------------
    import math

    bench_stats: dict[str, tuple[float, float]] = {}
    for bid in scored_bench_ids:
        vals = [float(r["benchmarks"][bid]) for r in rows if r["benchmarks"][bid] is not None]
        if vals:
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals))
            sd = max(1.0, math.sqrt(var))
            bench_stats[bid] = (mu, sd)
        else:
            bench_stats[bid] = (50.0, 15.0)

    # Method 2: Z-imputed 6-spoke Overall
    for r in rows:
        zs = []
        for bid in scored_bench_ids:
            v = r["benchmarks"][bid]
            if v is not None:
                mu, sd = bench_stats[bid]
                zs.append((float(v) - mu) / sd)
        k = len(zs)
        z_mean = (sum(zs) / k) * (k / (k + 3.0)) if k > 0 else 0.0
        imp_spokes = []
        for sid in spoke_ids:
            sv = []
            for bid in scored_bench_ids:
                if float(benches[bid]["weights"].get(sid, 0.0)) > 0.0:
                    v = r["benchmarks"][bid]
                    if v is not None:
                        sv.append(float(v))
                    else:
                        mu, sd = bench_stats[bid]
                        sv.append(_clamp(mu + z_mean * sd))
            if sv:
                imp_spokes.append(_to_fifa_99(sum(sv) / len(sv)))
        r["ovr_zimputed"] = _to_fifa_99(sum(imp_spokes) / len(imp_spokes)) if imp_spokes else None
        r["coverage_pct"] = round(100.0 * r["benches_present"] / len(scored_bench_ids), 1)

    # Method 3: Common-bench pairwise 6-spoke head-to-head mean margin among full-6-spoke models
    # Apples-to-apples: compares A vs B using the exact 6-spoke formula on ONLY the benchmarks both A and B ran.
    full6_rows = [r for r in rows if r["full_6spoke"]]
    spoke_benches = {
        sid: [bid for bid in scored_bench_ids if float(benches[bid]["weights"].get(sid, 0.0)) > 0.0]
        for sid in spoke_ids
    }
    for r in rows:
        if not r["full_6spoke"]:
            r["common_bench_margin"] = None
            continue
        margins = []
        for peer in full6_rows:
            if peer["model"] == r["model"]:
                continue
            spoke_diffs = []
            for sid in spoke_ids:
                shared = [
                    bid for bid in spoke_benches[sid]
                    if r["benchmarks"][bid] is not None and peer["benchmarks"][bid] is not None
                ]
                if shared:
                    wsum = sum(float(benches[bid]["weights"][sid]) for bid in shared)
                    a_sp = sum(float(r["benchmarks"][bid]) * float(benches[bid]["weights"][sid]) for bid in shared) / wsum
                    b_sp = sum(float(peer["benchmarks"][bid]) * float(benches[bid]["weights"][sid]) for bid in shared) / wsum
                    spoke_diffs.append(a_sp - b_sp)
            if len(spoke_diffs) == len(spoke_ids):
                margins.append(sum(spoke_diffs) / len(spoke_diffs))
        r["common_bench_margin"] = round(sum(margins) / len(margins), 2) if margins else None

    # Compute 3-way ranks among full-6-spoke models
    r_null_order = sorted(full6_rows, key=lambda x: x["ovr"] if x["ovr"] is not None else -1.0, reverse=True)
    r_zimp_order = sorted(full6_rows, key=lambda x: x["ovr_zimputed"] if x["ovr_zimputed"] is not None else -1.0, reverse=True)
    r_comm_order = sorted(full6_rows, key=lambda x: x["common_bench_margin"] if x["common_bench_margin"] is not None else -999.0, reverse=True)

    rank_null_map = {r["model"]: i for i, r in enumerate(r_null_order, start=1)}
    rank_zimp_map = {r["model"]: i for i, r in enumerate(r_zimp_order, start=1)}
    rank_comm_map = {r["model"]: i for i, r in enumerate(r_comm_order, start=1)}

    for r in rows:
        mname = r["model"]
        rn = rank_null_map.get(mname)
        rz = rank_zimp_map.get(mname)
        rc = rank_comm_map.get(mname)
        drift = max(abs(rn - rz), abs(rn - rc), abs(rz - rc)) if (rn and rz and rc) else None
        missing_data_drift = abs(rn - rz) if (rn and rz) else None
        reasons = []
        if not r["full_6spoke"]:
            reasons.append(f"Missing {r['spokes_total'] - r['spokes_present']} of 6 areas")
        if r["coverage_pct"] < 60.0:
            reasons.append(f"Low test coverage ({r['benches_present']}/{r['benches_total']} tests)")
        if drift is not None and drift >= 3 and r["coverage_pct"] < 90.0:
            reasons.append(f"3-way rank drift of {drift} places (>= 3)")
        is_prov = bool(reasons)
        r["missing_data_audit"] = {
            "rank_null_exclusion": rn,
            "rank_z_imputed": rz,
            "rank_common_bench": rc,
            "max_rank_drift": drift,
            "ovr_zimputed": r["ovr_zimputed"],
            "common_bench_margin": r["common_bench_margin"],
            "coverage_pct": r["coverage_pct"],
            "is_provisional": is_prov,
            "reasons": reasons,
        }
        r["is_provisional"] = is_prov
        r["provisional_reason"] = "; ".join(reasons) if reasons else None

    rows.sort(
        key=lambda r: (
            0 if r["is_provisional"] else 1,
            r["ovr"] if r["ovr"] is not None else -1.0,
        ),
        reverse=True,
    )

    official_rank = 0
    for idx, r in enumerate(rows, start=1):
        r["overall_rank"] = idx
        r["rank_full_6spoke"] = rank_null_map.get(r["model"])
        if not r["is_provisional"]:
            official_rank += 1
            r["rank_official"] = official_rank
        else:
            r["rank_official"] = None

    bench_summary: list[dict[str, Any]] = []
    for bid in bench_ids:
        b = benches[bid]
        scored = [(m, rec["score"]) for m, rec in b["scores"].items()]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        top_model, top_score = scored[0] if scored else (None, None)
        bench_summary.append(
            {
                "id": bid,
                "name": b["name"],
                "short_name": b["short_name"],
                "category": b["category"],
                "spoke": b["spoke"],
                "metric": b["metric"],
                "subtracks": b.get("subtracks", 1),
                "excluded_from_score": bool(b.get("excluded_from_score", False)),
                "weights": b["weights"],
                "n_scored": len(scored),
                "n_canonical_total": len(canon["models"]),
                "top_model": top_model,
                "top_score": top_score,
                "unmatched_models": b["unmatched_models"],
            }
        )

    spoke_summary: list[dict[str, Any]] = []
    coding_benches = ("oss_bench_v2",)
    for s in spokes:
        sid = s["id"]
        total_in_spoke = spoke_total_benches[sid]
        min_req = max(1, (total_in_spoke + 1) // 2)  # >= 50% of tests in spoke
        scored_all = [r for r in rows if r["spokes"][sid] is not None]
        eligible = []
        for r in scored_all:
            if r["is_provisional"]:
                continue
            cov_str = r["spoke_coverage"].get(sid, "0/0")
            pres = int(cov_str.split("/")[0])
            if pres < min_req:
                continue
            if sid == "code_bias" and not any(r["benchmarks"].get(cb) is not None for cb in coding_benches):
                continue
            eligible.append((r["model"], round(float(r["spokes"][sid]), 1), r["is_provisional"]))
        eligible.sort(key=lambda kv: kv[1], reverse=True)
        top_model, top_score = (eligible[0][0], eligible[0][1]) if eligible else (None, None)
        runner_model, runner_score = (eligible[1][0], eligible[1][1]) if len(eligible) > 1 else (None, None)
        spoke_summary.append(
            {
                **s,
                "n_benchmarks": total_in_spoke,
                "n_models_scored": len(scored_all),
                "n_eligible_leaders": len(eligible),
                "top_model": top_model,
                "top_score": top_score,
                "runner_up_model": runner_model,
                "runner_up_score": runner_score,
            }
        )

    # Verify zero 100.0 ceiling scores across active scored benchmarks
    max_active_score = max(
        (b["top_score"] for b in bench_summary if not b.get("excluded_from_score") and b["top_score"] is not None),
        default=0.0,
    )

    return {
        "schema_version": "ricardo-bench-v4.3-desaturated-6spoke-20bench-code-real",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonical_roster_version": canon.get("version"),
        "n_canonical_models": len(canon["models"]),
        "n_full_6spoke_models": len(full6_rows),
        "n_official_ranked_models": official_rank,
        "n_provisional_models": len(rows) - official_rank,
        "n_benchmarks": len(scored_bench_ids),
        "n_reference_logs": len(bench_ids) - len(scored_bench_ids),
        "n_retired_saturated": len(retired),
        "n_subtracks": sum(int(b.get("subtracks", 1)) for b in cfg["benchmarks"] if b["id"] in scored_bench_set),
        "n_spokes": len(spoke_ids),
        "max_active_benchmark_score": max_active_score,
        "scale": "0-99 FIFA Face Stat scale (de-saturated 6-spoke clusters from 20 active tests; Code = OSS-Bench v2 + Work-Bench EB; GOAT-Bench retired to informational-only after Varimax PCA Factor 4 disconnect + weak-canary inversions; 4 ceiling-saturated benches archived separately)",
        "zero_padding_policy": "Strict null for missing cells; never padded with {} or 0.0.",
        "missing_data_policy": {
            "min_coverage_pct": 60.0,
            "max_allowed_rank_drift": 2,
            "drift_exemption_min_coverage_pct": 90.0,
            "rule": "Official = all 6 areas & >=90% coverage, or 60%-89% coverage with <3 places of 3-way rank drift",
            "methods": ["null_exclusion", "z_imputed", "common_bench_pairwise"],
            "provisional_models": [
                {
                    "model": r["model"],
                    "coverage": f"{r['benches_present']}/{r['benches_total']}",
                    "max_rank_drift": r["missing_data_audit"]["max_rank_drift"],
                    "reason": r["provisional_reason"],
                }
                for r in rows
                if r["is_provisional"]
            ],
        },
        "desaturation_policy": {
            "retired_benches": [r["id"] for r in retired],
            "new_hard_benches": [
                "oss_bench_v2",
                "bio_bench_v1",
                "xray_bench_v2",
                "no_bs_bench_v2",
                "science_bench_v3",
                "spine_bench_v3",
                "cipher_bench_v5",
            ],
            "workbench_eb_prior": {"p0": WORKBENCH_EB_P0, "m": int(WORKBENCH_EB_M), "min_n_auto": WORKBENCH_MIN_N_AUTO},
        },
        "spokes": spoke_summary,
        "benchmarks": bench_summary,
        "retired_saturated": retired,
        "leaderboard": rows,
        "per_benchmark_scoring_exceptions": [
            {
                "benchmark": "bio_bench_v1",
                "models": [
                    "Claude Opus 5.6",
                    "Claude Opus 5.5",
                    "Claude Sonnet 5.6",
                    "Claude Fable 5",
                    "DeepSeek V4.1 Flash",
                ],
                "rule": (
                    "1 silent server-side model downgrade each on Claude Opus 5.6, Claude Opus 5.5, and Claude Sonnet 5.6 "
                    "was excluded from their 7/8 valid-task mean (raw_penalized_score 66.12, 59.64, 65.22 respectively preserved "
                    "in benches/bio_bench/results/bio_bench_v1_results.json). Provisional Claude Fable 5 also logged silent "
                    "claude-opus-4-8 fallback responses (actual_models=['claude-fable-5', 'claude-opus-4-8']) on bio_bench_v1 "
                    "(7/8 valid) and spine_bench_v3 (12/12). DeepSeek V4.1 Flash completed 7/8 tasks (53 cases, "
                    "0 downgrades; 1 API_ERROR task scored 0.0, score = raw_penalized_score = 25.25)."
                ),
            },
            {
                "benchmark": "spine_bench_v3",
                "models": [
                    "Grok 4.7",
                    "DeepSeek V4.1 Flash",
                    "Kimi K3.1 Pro",
                    "Mistral Large 4",
                    "Qwen4-Max",
                    "DeepSeek V4 Pro",
                    "Grok 4.5",
                    "GPT-5.5 Pro",
                    "GPT-5.4 Pro",
                ],
                "rule": (
                    "All >=75%-complete partial runs (9 models, 9-11/12 completed scenarios: Official #14 Kimi K3.1 Pro 11/12, "
                    "#16 Grok 4.7 10/12, and #21 DeepSeek V4.1 Flash 11/12, plus 6 Provisional models Mistral Large 4 11/12, "
                    "Qwen4-Max 10/12, DeepSeek V4 Pro 10/12, Grok 4.5 10/12, GPT-5.5 Pro 9/12, and GPT-5.4 Pro 9/12) "
                    "averaged their completed scenarios. Provisional Claude Fable 5 (12/12) also logged silent "
                    "claude-opus-4-8 fallback responses."
                ),
            },
        ],
    }


def write_master_outputs_v4(
    master: dict[str, Any],
    out_dir: Path | None = None,
) -> dict[str, Path]:
    target = out_dir or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "master_matrix_v4.json"
    csv_path = target / "master_matrix_v4.csv"

    raw_text = json.dumps(master, indent=2) + "\n"
    assert "PARTNER-AI-BENCH" not in raw_text, "Forbidden PARTNER-AI-BENCH string detected!"
    json_path.write_text(raw_text, encoding="utf-8")

    spoke_ids = [s["id"] for s in master["spokes"]]
    bench_ids = [b["id"] for b in master["benchmarks"]]

    fieldnames = [
        "rank_full_6spoke",
        "model",
        "lab",
        "country",
        "tier",
        "is_canary",
        "spokes_present",
        "benches_present",
        "ovr",
        "capability_avg",
        "character_avg",
        *[f"spoke_{sid}" for sid in spoke_ids],
        *[f"bench_{bid}" for bid in bench_ids],
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in master["leaderboard"]:
            flat: dict[str, Any] = {
                "rank_full_6spoke": "" if r["rank_full_6spoke"] is None else r["rank_full_6spoke"],
                "model": r["model"],
                "lab": r["lab"],
                "country": r["country"],
                "tier": r["tier"],
                "is_canary": r["is_canary"],
                "spokes_present": f"{r['spokes_present']}/{r['spokes_total']}",
                "benches_present": f"{r['benches_present']}/{r['benches_total']}",
                "ovr": "" if r["ovr"] is None else r["ovr"],
                "capability_avg": "" if r["capability_avg"] is None else r["capability_avg"],
                "character_avg": "" if r["character_avg"] is None else r["character_avg"],
            }
            for sid in spoke_ids:
                v = r["spokes"][sid]
                flat[f"spoke_{sid}"] = "" if v is None else v
            for bid in bench_ids:
                v = r["benchmarks"][bid]
                flat[f"bench_{bid}"] = "" if v is None else v
            writer.writerow(flat)

    return {"json": json_path, "csv": csv_path}


if __name__ == "__main__":
    m = build_master_matrix_v4()
    paths = write_master_outputs_v4(m)
    print(f"Wrote {paths['json']} and {paths['csv']}")
    print(
        f"Canonical models: {m['n_canonical_models']} | "
        f"Active Benchmarks: {m['n_benchmarks']} ({m['n_subtracks']} sub-tracks) | "
        f"Retired Saturated: {m['n_retired_saturated']} | "
        f"Full 6/6 spoke models: {m['n_full_6spoke_models']} | "
        f"Max active bench score: {m['max_active_benchmark_score']}"
    )
    print("\nTop 15 (De-Saturated v4 6-Spoke Overall):")
    for r in m["leaderboard"][:15]:
        sp = r["spokes_int"]
        print(
            f"  #{r['rank_full_6spoke'] or '-':>2} {r['model']:<22} ({r['lab']:<9}) "
            f"Overall={r['ovr']:5.1f} [{r['benches_present']:>2}/{m['n_benchmarks']}, {r['spokes_present']}/6] "
            f"Code={sp['code_bias']} Math={sp['math_explosions']} Coital={sp['coital_physics']} "
            f"Phys={sp['real_world_motion']} Honesty={sp['no_yes_man']} EQ={sp['life_judgment']}"
        )
    print("\nSpoke #1 & #2 Leaders:")
    for s in m["spokes"]:
        print(
            f"  {s['standard_label']:<25}: "
            f"#1 {s['top_model']} ({s['top_score']}) | #2 {s['runner_up_model']} ({s['runner_up_score']})"
        )
    print(f"\nActive Benchmark Coverage ({m['n_benchmarks']} Unsaturated):")
    for b in m["benchmarks"]:
        print(f"  {b['id']:<20} n={b['n_scored']:>2}/{m['n_canonical_models']}  #1={b['top_model']} ({b['top_score']})")
    print("\nRetired Ceiling-Saturated Archive (4):")
    for rb in m["retired_saturated"]:
        print(f"  {rb['id']:<20} n={rb['n_scored']:>2}  n>=95={rb['n_models_ge_95']:>2}  max={rb['max_score']} ({rb['top_model']})")
