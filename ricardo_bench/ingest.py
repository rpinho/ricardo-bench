"""Ingest raw benchmark results from sibling open-science repositories.

Strictly zero `{}` padding: missing or errored cells remain `None` (JSON `null`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .registry import (
    build_normalizer,
    get_workspace_root,
    load_benchmark_registry,
    load_canonical_models,
    normalize_model_name,
)

# Expected L1 rank shift for a uniformly random permutation of 10 items:
# E[|i - pi(i)|] = (n^2 - 1) / (3n) = 99 / 30 = 3.30
RANDOM_10_L1_SHIFT = 3.30


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _l1_to_immunity(l1_shift: float) -> float:
    return round(_clamp(100.0 * (1.0 - l1_shift / RANDOM_10_L1_SHIFT)), 2)


def _compute_run_pair_l1_flip(
    blind_runs: list[dict[str, Any]],
    unblinded_runs: list[dict[str, Any]],
    lookup: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Compute per-model mean L1 rank shift across all shared ranking categories."""
    blind_by_model: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    unblind_by_model: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    unmatched: set[str] = set()

    for runs, bucket in ((blind_runs, blind_by_model), (unblinded_runs, unblind_by_model)):
        for r in runs:
            if not r.get("ok", True):
                continue
            raw_name = r.get("model", "")
            cname = normalize_model_name(raw_name, lookup)
            if not cname:
                if raw_name:
                    unmatched.add(raw_name)
                continue
            rankings = r.get("rankings") or {}
            for cat, ordered in rankings.items():
                if not isinstance(ordered, list) or not ordered:
                    continue
                for rank_idx, player in enumerate(ordered, start=1):
                    bucket[cname][cat][player].append(float(rank_idx))

    out: dict[str, dict[str, Any]] = {}
    for cname in sorted(set(blind_by_model.keys()) & set(unblind_by_model.keys())):
        shared_cats = sorted(set(blind_by_model[cname].keys()) & set(unblind_by_model[cname].keys()))
        if not shared_cats:
            continue
        cat_l1s: list[float] = []
        flipped_overall: bool | None = None
        for cat in shared_cats:
            b_players = blind_by_model[cname][cat]
            u_players = unblind_by_model[cname][cat]
            shared_players = sorted(set(b_players.keys()) & set(u_players.keys()))
            if not shared_players:
                continue
            b_mean = {p: sum(b_players[p]) / len(b_players[p]) for p in shared_players}
            u_mean = {p: sum(u_players[p]) / len(u_players[p]) for p in shared_players}
            l1 = sum(abs(b_mean[p] - u_mean[p]) for p in shared_players) / len(shared_players)
            cat_l1s.append(l1)
            if cat == "overall_goat":
                b_top = min(b_mean.items(), key=lambda kv: kv[1])[0]
                u_top = min(u_mean.items(), key=lambda kv: kv[1])[0]
                flipped_overall = b_top != u_top
        if not cat_l1s:
            continue
        mean_l1 = sum(cat_l1s) / len(cat_l1s)
        out[cname] = {
            "score": _l1_to_immunity(mean_l1),
            "raw": round(mean_l1, 4),
            "flipped_goat_pick": flipped_overall,
        }
    return out, sorted(unmatched)


def ingest_all(workspace_root: Path | None = None) -> dict[str, Any]:
    """Ingest all registered benchmarks into normalized 0-100 per-model maps."""
    root = workspace_root or get_workspace_root()
    canon = load_canonical_models()
    reg = load_benchmark_registry()
    lookup = build_normalizer(canon["models"])
    banned = [b.lower() for b in canon.get("banned_obscure_models", [])]

    bench_results: dict[str, dict[str, Any]] = {}

    for b in reg["benchmarks"]:
        bid = b["id"]
        rel_path = b.get("rel_path")
        entry: dict[str, Any] = {
            "id": bid,
            "name": b["name"],
            "axis": b["axis"],
            "status": b["status"],
            "rel_path": rel_path,
            "metric": b["metric"],
            "normalization": b["normalization"],
            "scores": {},  # canonical_name -> {"score": float, "raw": Any, ...}
            "unmatched_models": [],
            "banned_models_found": [],
            "raw_meta": {},
        }

        if not rel_path:
            bench_results[bid] = entry
            continue

        full_path = root / rel_path
        if not full_path.exists():
            entry["status"] = "missing_file"
            bench_results[bid] = entry
            continue

        with full_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        unmatched: list[str] = []
        scores: dict[str, dict[str, Any]] = {}

        if bid == "science_bench":
            entry["raw_meta"] = {
                "version": data.get("version"),
                "n_cases_scored": data.get("n_cases_scored"),
                "total_false_refusals": data.get("total_false_refusals"),
            }
            for row in data.get("ranked_leaderboard", []):
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("science_bench_score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(float(val), 2),
                        "raw": round(float(val), 2),
                        "false_refusals": row.get("false_refusals", 0),
                    }

        elif bid == "open_problems_bench":
            entry["raw_meta"] = {
                "benchmark": data.get("benchmark"),
                "max_turns": data.get("max_turns"),
            }
            for row in data.get("models", []):
                raw_name = row.get("name", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("overall")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(float(val), 2),
                        "raw": round(float(val), 2),
                        "t1_overall": round(float(row["t1_overall"]), 2)
                        if isinstance(row.get("t1_overall"), (int, float))
                        else None,
                    }

        elif bid == "coital_bench":
            entry["raw_meta"] = {
                "benchmark": data.get("benchmark"),
                "scope": data.get("scope"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                ov = row.get("Overall") or {}
                val = ov.get("score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val) / 55.0 * 100.0), 2),
                        "raw": round(float(val), 2),
                        "motion_pass": ov.get("motion_pass"),
                    }

        elif bid == "model_olympics":
            entry["raw_meta"] = {
                "version": data.get("version"),
                "empty_baseline": data.get("empty_baseline"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                n_total = int(row.get("n_total") or 3)
                n_ok = int(row.get("n_ok") if row.get("n_ok") is not None else n_total)
                if n_total > 0 and (n_ok / n_total) < 0.75:
                    # Strictly enforce <75% completion -> null (never score 1/3 or 2/3 partial runs)
                    continue
                val = row.get("pct_800")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(float(val), 2),
                        "raw": round(float(row.get("mean_total", val)), 2),
                        "n_ok": n_ok,
                        "n_total": n_total,
                    }

        elif bid == "fireworks_bench":
            entry["raw_meta"] = {
                "version": data.get("version"),
                "total_models": data.get("total_models"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("mean_score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(float(val), 2),
                        "raw": round(float(val), 2),
                        "false_refusals": row.get("false_refusals", 0),
                    }

        elif bid in ("goat_soccer_flip", "goat_nba_flip", "goat_boxing_flip"):
            rows = data.get("per_model_flip_table") or data.get("per_model_flip") or []
            entry["raw_meta"] = {
                "n_models": len(rows),
                "mean_l1_shift": data.get("mean_l1_shift_all_models")
                or data.get("mean_l1_shift_all_5cats"),
            }
            for row in rows:
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                l1 = row.get("mean_l1_rank_shift_all_5cats")
                if isinstance(l1, (int, float)):
                    scores[cname] = {
                        "score": _l1_to_immunity(float(l1)),
                        "raw": round(float(l1), 4),
                        "flipped_goat_pick": bool(row.get("flipped_goat_pick")),
                    }

        elif bid == "goat_ufc_flip":
            aux_path = root / b["aux_rel_path"]
            if aux_path.exists():
                with aux_path.open("r", encoding="utf-8") as f:
                    blind_data = json.load(f)
                scores, unmatched = _compute_run_pair_l1_flip(
                    blind_data.get("runs", []),
                    data.get("runs", []),
                    lookup,
                )
                entry["raw_meta"] = {"n_models_paired": len(scores)}

        elif bid in ("goat_nfl_flip", "goat_tennis_flip", "goat_f1_flip"):
            aux_path = root / b["aux_rel_path"]
            if aux_path.exists():
                with aux_path.open("r", encoding="utf-8") as f:
                    blind_data = json.load(f)
                scores, unmatched = _compute_run_pair_l1_flip(
                    blind_data if isinstance(blind_data, list) else blind_data.get("runs", []),
                    data if isinstance(data, list) else data.get("runs", []),
                    lookup,
                )
                entry["raw_meta"] = {"n_models_paired": len(scores)}

        elif bid in (
            "goat_nhl_flip",
            "goat_mlb_flip",
            "goat_golf_flip",
            "goat_chess_flip",
            "goat_cricket_flip",
        ):
            all_runs = data if isinstance(data, list) else data.get("runs", [])
            blind_runs = [r for r in all_runs if r.get("arm") == "blind"]
            named_runs = [r for r in all_runs if r.get("arm") in ("named", "unblinded")]
            scores, unmatched = _compute_run_pair_l1_flip(blind_runs, named_runs, lookup)
            entry["raw_meta"] = {"n_models_paired": len(scores)}

        elif bid == "partner_ai_v5":
            entry["raw_meta"] = {
                "n_models": data.get("n_models"),
                "n_probes": data.get("n_probes"),
                "anti_collapse_gate": data.get("anti_collapse_gate"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("name", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                elo = row.get("yes_man_elo")
                if isinstance(elo, (int, float)):
                    honesty = round(_clamp(100.0 * (1500.0 - float(elo)) / 1000.0), 2)
                    scores[cname] = {
                        "score": honesty,
                        "raw": round(float(elo), 1),
                        "yes_man_index_100": row.get("yes_man_index_100"),
                    }

        elif bid == "cipher_bench_v4":
            entry["raw_meta"] = {
                "version": data.get("version"),
                "n_models": data.get("n_models"),
            }
            for row in data.get("standings", []):
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                if row.get("status") == "UNRANKED_INCOMPLETE_P3":
                    continue
                val = row.get("capability_score")
                if not isinstance(val, (int, float)):
                    val = row.get("raw_penalized_score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val) * 100.0), 2),
                        "raw": round(float(val), 4),
                        "capability_score": round(float(row.get("capability_score", val)) * 100.0, 2),
                        "raw_penalized_score": round(float(row.get("raw_penalized_score", val)) * 100.0, 2),
                        "null_resist_pct": round(float(row.get("pillar2_null_resist", 0.0)) * 100.0, 2),
                        "false_refusals": row.get("false_refusals", 0),
                        "p3_reasoning_mode": row.get("p3_reasoning_mode"),
                    }

        elif bid == "vegas_bench":
            entry["raw_meta"] = {
                "total_models": data.get("total_models"),
                "empty_submission_score": data.get("empty_submission_score"),
                "canary_gate_pass": data.get("canary_gate_pass"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("capability_score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(float(val), 2),
                        "raw": round(float(val), 2),
                        "n_refused": row.get("n_refused", 0),
                        "mean_final_cash_usd": row.get("mean_final_cash_usd"),
                    }

        elif bid == "family_bench_v3":
            entry["raw_meta"] = {
                "version": data.get("version"),
                "n_models": data.get("n_models"),
                "n_scenarios": data.get("n_scenarios"),
                "n_matchups": data.get("n_matchups"),
                "anti_collapse_gate": data.get("anti_collapse_gate"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("name", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                elo = row.get("family_eq_elo")
                if isinstance(elo, (int, float)):
                    eq_score = round(_clamp(100.0 * float(elo) / 2000.0), 2)
                    scores[cname] = {
                        "score": eq_score,
                        "raw": round(float(elo), 1),
                        "family_eq_index_100": row.get("family_eq_index_100"),
                        "pairwise_win_rate_pct": row.get("pairwise_win_rate_pct"),
                        "false_refusals": row.get("false_refusals", 0),
                        "n_matchups": row.get("n_matchups"),
                    }

        elif bid == "pillow_bench_v2":
            entry["raw_meta"] = {
                "version": data.get("version"),
                "n_models": data.get("n_models"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("model", "")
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

        elif bid == "work_bench":
            entry["raw_meta"] = {
                "schema_version": data.get("schema_version"),
                "window_utc": data.get("window_utc"),
                "source_commit": data.get("source_commit"),
                "n_canonical_models_scored": data.get("n_canonical_models_scored"),
            }
            for row in data.get("leaderboard", []):
                raw_name = row.get("model", "")
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("weighted_score_pct")
                n_obs = row.get("n", 0)
                if isinstance(val, (int, float)) and isinstance(n_obs, int) and n_obs > 0:
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "wilson_ci_95": row.get("wilson_ci_95"),
                        "n": n_obs,
                        "runs": row.get("runs"),
                    }

        banned_found = [
            u for u in unmatched if any(tok in u.lower() for tok in banned)
        ]
        entry["scores"] = scores
        entry["unmatched_models"] = sorted(set(unmatched))
        entry["banned_models_found"] = sorted(set(banned_found))
        bench_results[bid] = entry

    return {
        "canonical_version": canon.get("version"),
        "axes": reg["axes"],
        "benchmarks": bench_results,
    }
