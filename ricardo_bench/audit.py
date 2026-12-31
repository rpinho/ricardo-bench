"""Automated anti-collapse, zero-padding, canary, generational monotonicity, and roster lint audit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .registry import DATA_DIR, load_canonical_models
from .scoring import build_master_matrix

# Same-family older -> newer generational pairs audited for regressions (> 2.0 pt inversion).
GENERATIONAL_PAIRS: list[tuple[str, str, str]] = [
    ("Claude Fable", "Claude Fable 5.1", "Claude Fable 5.2"),
    ("Claude Opus", "Claude Opus 4.6", "Claude Opus 4.8"),
    ("Claude Opus", "Claude Opus 4.8", "Claude Opus 5"),
    ("Claude Opus", "Claude Opus 5", "Claude Opus 5.5"),
    ("Claude Opus", "Claude Opus 5.5", "Claude Opus 5.6"),
    ("Claude Sonnet", "Claude Sonnet 5", "Claude Sonnet 5.5"),
    ("Claude Sonnet", "Claude Sonnet 5.5", "Claude Sonnet 5.6"),
    ("GPT Astra", "GPT-6.2 Astra", "GPT-6.3 Astra"),
    ("GPT Sol", "GPT-6.1 Sol", "GPT-6.2 Sol"),
    ("Grok", "Grok 4.5", "Grok 4.6"),
    ("Grok", "Grok 4.6", "Grok 4.7"),
    ("DeepSeek", "DeepSeek V3 0324", "DeepSeek V4 Pro"),
    ("DeepSeek", "DeepSeek V4 Pro", "DeepSeek V4.1 Flash"),
]

INVERSION_THRESHOLD_PTS = 2.0


def run_audit(workspace_root: Path | None = None, write_report: bool = True) -> dict[str, Any]:
    bundle = build_master_matrix(workspace_root=workspace_root)
    master = bundle["master"]
    ingested = bundle["ingested"]
    canon = load_canonical_models()
    canary_set = {m["name"] for m in canon["models"] if m.get("is_canary")}

    bench_audits: list[dict[str, Any]] = []
    warnings_total = 0
    passes_total = 0

    for bid, b in ingested["benchmarks"].items():
        status = b["status"]
        scores_map = b["scores"]
        ranked = sorted(
            [(m, rec["score"]) for m, rec in scores_map.items() if rec["score"] is not None],
            key=lambda kv: kv[1],
            reverse=True,
        )
        n_scored = len(ranked)
        top1_model, top1_score = (ranked[0][0], ranked[0][1]) if n_scored >= 1 else (None, None)
        top10_spread = round(ranked[0][1] - ranked[9][1], 2) if n_scored >= 10 else None
        canaries_in_top10 = [
            {"model": m, "rank": idx + 1, "score": s}
            for idx, (m, s) in enumerate(ranked[:10])
            if m in canary_set
        ]

        flags: list[str] = []
        if status == "planned":
            flags.append("PLANNED_NO_DATA")
        elif status == "missing_file":
            flags.append("MISSING_RESULT_FILE")
        else:
            if n_scored < 20:
                flags.append(f"LOW_COVERAGE ({n_scored}/42)")
            if top1_score is not None and top1_score >= 92.0:
                flags.append(f"CEILING_SATURATED (top1={top1_score:.2f} >= 92)")
            if top10_spread is not None and top10_spread < 8.0:
                flags.append(f"NARROW_TOP10_SPREAD ({top10_spread:.2f} < 8.0)")
            if canaries_in_top10:
                c_str = ", ".join(f"{c['model']} (#{c['rank']})" for c in canaries_in_top10)
                flags.append(f"CANARY_IN_TOP10 ({c_str})")
            if b["banned_models_found"]:
                flags.append(f"UPSTREAM_BANNED_MODELS_FILTERED ({', '.join(b['banned_models_found'])})")

        verdict = "PASS" if not flags else ("PLANNED" if status == "planned" else "WARN")
        if verdict == "PASS":
            passes_total += 1
        elif verdict == "WARN":
            warnings_total += 1

        bench_audits.append(
            {
                "id": bid,
                "name": b["name"],
                "axis": b["axis"],
                "status": status,
                "verdict": verdict,
                "n_canonical_scored": n_scored,
                "top1_model": top1_model,
                "top1_score": top1_score,
                "top10_spread_pts": top10_spread,
                "canaries_in_top10": canaries_in_top10,
                "unmatched_upstream_count": len(b["unmatched_models"]),
                "banned_models_found_upstream": b["banned_models_found"],
                "flags": flags,
            }
        )

    # Zero-padding invariant check on master matrix
    zero_pad_violations: list[str] = []
    for row in master["leaderboard"]:
        for bid, val in row["sub_scores"].items():
            if val is not None and row["sub_raw"].get(bid) is None:
                zero_pad_violations.append(f"{row['model']}::{bid}")

    # Generational Monotonicity Check across ALL sub-benchmarks + 8-axis composite
    gen_inversions: list[dict[str, Any]] = []
    gen_pairs_checked = 0
    inversions_by_bench: dict[str, list[dict[str, Any]]] = {}

    for bid, b in ingested["benchmarks"].items():
        if b["status"] not in ("active", "auxiliary"):
            continue
        smap = b["scores"]
        for family, older, newer in GENERATIONAL_PAIRS:
            r_old = smap.get(older)
            r_new = smap.get(newer)
            if r_old is None or r_new is None:
                continue
            s_old = r_old.get("score")
            s_new = r_new.get("score")
            if s_old is None or s_new is None:
                continue
            gen_pairs_checked += 1
            if s_old > s_new + INVERSION_THRESHOLD_PTS:
                inv = {
                    "flag": "GEN_INVERSION_FLAG",
                    "scope": "benchmark",
                    "benchmark": bid,
                    "axis": b["axis"],
                    "family": family,
                    "older": older,
                    "newer": newer,
                    "older_score": round(float(s_old), 2),
                    "newer_score": round(float(s_new), 2),
                    "inversion_pts": round(float(s_old - s_new), 2),
                }
                gen_inversions.append(inv)
                inversions_by_bench.setdefault(bid, []).append(inv)

    # Also check 8-axis composite monotonicity for pairs where both have full 8/8 axes
    rows_by_model = {r["model"]: r for r in master["leaderboard"]}
    composite_inversions: list[dict[str, Any]] = []
    for family, older, newer in GENERATIONAL_PAIRS:
        ro = rows_by_model.get(older)
        rn = rows_by_model.get(newer)
        if not ro or not rn or not ro["full_8axis"] or not rn["full_8axis"]:
            continue
        so = ro["composite_8axis"]
        sn = rn["composite_8axis"]
        if so is not None and sn is not None and so > sn + INVERSION_THRESHOLD_PTS:
            composite_inversions.append(
                {
                    "flag": "GEN_INVERSION_FLAG",
                    "scope": "composite_8axis",
                    "benchmark": "composite_8axis",
                    "axis": "composite_8axis",
                    "family": family,
                    "older": older,
                    "newer": newer,
                    "older_score": round(float(so), 2),
                    "newer_score": round(float(sn), 2),
                    "inversion_pts": round(float(so - sn), 2),
                }
            )

    # Attach GEN_INVERSION_FLAG count to per-benchmark audit entries
    for ba in bench_audits:
        b_invs = inversions_by_bench.get(ba["id"], [])
        ba["gen_inversions_count"] = len(b_invs)
        if b_invs:
            ba["flags"].append(f"GEN_INVERSION_FLAG ({len(b_invs)} pairs)")
            if ba["verdict"] == "PASS":
                ba["verdict"] = "WARN"
                passes_total -= 1
                warnings_total += 1

    # Master composite anti-collapse check (across full 8-axis models)
    full_models = [r for r in master["leaderboard"] if r["full_8axis"]]
    master_top1 = full_models[0]["composite_8axis"] if full_models else None
    master_top10_spread = (
        round(full_models[0]["composite_8axis"] - full_models[9]["composite_8axis"], 2)
        if len(full_models) >= 10
        else None
    )
    master_canaries_top10 = [
        {"model": r["model"], "rank": r["rank_full_8axis"], "score": r["composite_8axis"]}
        for r in full_models[:10]
        if r["is_canary"]
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_padding_gate": "PASS" if not zero_pad_violations else "FAIL",
        "zero_padding_violations": zero_pad_violations,
        "master_8axis_gate": {
            "n_full_8axis_models": len(full_models),
            "top1_model": full_models[0]["model"] if full_models else None,
            "top1_score": master_top1,
            "top1_unsaturated_lt_92": (master_top1 is not None and master_top1 < 92.0),
            "top10_spread_pts": master_top10_spread,
            "canaries_in_top10": master_canaries_top10,
            "canaries_outside_top10": len(master_canaries_top10) == 0,
        },
        "generational_monotonicity": {
            "threshold_pts": INVERSION_THRESHOLD_PTS,
            "pairs_defined": len(GENERATIONAL_PAIRS),
            "benchmark_pair_checks": gen_pairs_checked,
            "n_benchmark_inversions": len(gen_inversions),
            "n_composite_inversions": len(composite_inversions),
            "benchmark_inversions": sorted(gen_inversions, key=lambda x: x["inversion_pts"], reverse=True),
            "composite_inversions": composite_inversions,
        },
        "summary": {
            "benchmarks_pass": passes_total,
            "benchmarks_warn": warnings_total,
            "benchmarks_planned": sum(1 for a in bench_audits if a["verdict"] == "PLANNED"),
        },
        "benchmarks": bench_audits,
    }

    if write_report:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with (DATA_DIR / "audit_report.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report
