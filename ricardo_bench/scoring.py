"""Compute 8-axis normalized scores, master matrix, and Top-20 coverage gaps.

Zero `{}` padding invariant: missing sub-benchmark or axis cells remain `None`.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ingest import ingest_all
from .registry import (
    DATA_DIR,
    TOP_20_FAMOUS_MODELS,
    load_canonical_models,
)


def build_master_matrix(workspace_root: Path | None = None) -> dict[str, Any]:
    ingested = ingest_all(workspace_root=workspace_root)
    canon = load_canonical_models()
    axes = ingested["axes"]
    benchmarks = ingested["benchmarks"]

    active_bench_ids = [
        bid for bid, b in benchmarks.items() if b["status"] in ("active", "auxiliary")
    ]
    axis_bench_ids = {ax["id"]: ax["benchmarks"] for ax in axes}

    rows: list[dict[str, Any]] = []
    for m in canon["models"]:
        name = m["name"]
        sub_scores: dict[str, float | None] = {}
        sub_raw: dict[str, Any] = {}
        for bid, b in benchmarks.items():
            rec = b["scores"].get(name)
            if rec is None:
                sub_scores[bid] = None
                sub_raw[bid] = None
            else:
                sub_scores[bid] = rec["score"]
                sub_raw[bid] = rec

        axis_scores: dict[str, float | None] = {}
        axis_coverage: dict[str, str] = {}
        for ax in axes:
            aid = ax["id"]
            bids = axis_bench_ids[aid]
            active_in_axis = [bid for bid in bids if benchmarks[bid]["status"] == "active"]
            vals = [sub_scores[bid] for bid in active_in_axis if sub_scores[bid] is not None]
            axis_coverage[aid] = f"{len(vals)}/{len(active_in_axis)}"
            axis_scores[aid] = round(sum(vals) / len(vals), 2) if vals else None

        present_axes = [v for v in axis_scores.values() if v is not None]
        axes_present = len(present_axes)
        composite = round(sum(present_axes) / axes_present, 2) if axes_present > 0 else None

        rows.append(
            {
                "model": name,
                "lab": m["lab"],
                "country": m["country"],
                "tier": m["tier"],
                "provider": m["provider"],
                "model_id": m["model_id"],
                "is_canary": bool(m.get("is_canary", False)),
                "is_top20_famous": name in TOP_20_FAMOUS_MODELS,
                "axes_present": axes_present,
                "axes_total": len(axes),
                "full_8axis": axes_present == len(axes),
                "composite_8axis": composite,
                "axis_scores": axis_scores,
                "axis_coverage": axis_coverage,
                "sub_scores": sub_scores,
                "sub_raw": sub_raw,
            }
        )

    # Rank: full 8/8 models first by composite desc, then partial models by axes_present desc & composite desc.
    rows.sort(
        key=lambda r: (
            1 if r["full_8axis"] else 0,
            r["axes_present"],
            r["composite_8axis"] if r["composite_8axis"] is not None else -1.0,
        ),
        reverse=True,
    )

    full_rank = 0
    for r in rows:
        if r["full_8axis"]:
            full_rank += 1
            r["rank_full_8axis"] = full_rank
        else:
            r["rank_full_8axis"] = None

    # Coverage summary per benchmark
    bench_summary: list[dict[str, Any]] = []
    for bid, b in benchmarks.items():
        n_canon = len(b["scores"])
        n_top20 = sum(1 for m in TOP_20_FAMOUS_MODELS if m in b["scores"])
        bench_summary.append(
            {
                "id": bid,
                "name": b["name"],
                "axis": b["axis"],
                "status": b["status"],
                "rel_path": b["rel_path"],
                "canonical_coverage": n_canon,
                "canonical_total": len(canon["models"]),
                "top20_coverage": n_top20,
                "top20_total": len(TOP_20_FAMOUS_MODELS),
                "unmatched_models": b["unmatched_models"],
                "banned_models_found": b["banned_models_found"],
            }
        )

    # Top-20 famous models coverage gaps across all active + planned benchmarks
    gaps_by_bench: dict[str, list[str]] = {}
    gaps_by_model: dict[str, list[str]] = {m: [] for m in TOP_20_FAMOUS_MODELS}
    gap_cells: list[dict[str, str]] = []
    model_meta = {m["name"]: m for m in canon["models"]}

    for bid, b in benchmarks.items():
        if b["axis"] == "auxiliary":
            continue
        missing = [m for m in TOP_20_FAMOUS_MODELS if m not in b["scores"]]
        gaps_by_bench[bid] = missing
        for m in missing:
            gaps_by_model[m].append(bid)
            gap_cells.append(
                {
                    "benchmark": bid,
                    "benchmark_status": b["status"],
                    "axis": b["axis"],
                    "model": m,
                    "provider": model_meta[m]["provider"],
                    "model_id": model_meta[m]["model_id"],
                }
            )

    active_gap_cells = [g for g in gap_cells if g["benchmark_status"] == "active"]
    planned_gap_cells = [g for g in gap_cells if g["benchmark_status"] == "planned"]

    coverage_gaps = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "top20_models": TOP_20_FAMOUS_MODELS,
        "total_active_missing_cells": len(active_gap_cells),
        "total_planned_missing_cells": len(planned_gap_cells),
        "missing_by_benchmark": gaps_by_bench,
        "missing_by_model": gaps_by_model,
        "active_missing_cells": active_gap_cells,
        "planned_missing_cells": planned_gap_cells,
    }

    master = {
        "schema_version": "ricardo-bench-v2.0-8axis",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonical_roster_version": ingested["canonical_version"],
        "n_canonical_models": len(canon["models"]),
        "n_full_8axis_models": full_rank,
        "zero_padding_policy": "Strict null for missing cells; never padded with {} or 0.0.",
        "axes": axes,
        "benchmarks": bench_summary,
        "leaderboard": rows,
    }

    return {"master": master, "coverage_gaps": coverage_gaps, "ingested": ingested}


def write_master_outputs(
    master: dict[str, Any],
    coverage_gaps: dict[str, Any],
    out_dir: Path | None = None,
) -> dict[str, Path]:
    target = out_dir or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "master_matrix.json"
    csv_path = target / "master_matrix.csv"
    gaps_json_path = target / "coverage_gaps_top20.json"
    gaps_md_path = target / "coverage_gaps_top20.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    axis_ids = [ax["id"] for ax in master["axes"]]
    bench_ids = [b["id"] for b in master["benchmarks"]]

    fieldnames = [
        "rank_full_8axis",
        "model",
        "lab",
        "country",
        "tier",
        "provider",
        "is_canary",
        "axes_present",
        "composite_8axis",
        *[f"axis_{aid}" for aid in axis_ids],
        *[f"bench_{bid}" for bid in bench_ids],
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in master["leaderboard"]:
            flat: dict[str, Any] = {
                "rank_full_8axis": "" if r["rank_full_8axis"] is None else r["rank_full_8axis"],
                "model": r["model"],
                "lab": r["lab"],
                "country": r["country"],
                "tier": r["tier"],
                "provider": r["provider"],
                "is_canary": r["is_canary"],
                "axes_present": r["axes_present"],
                "composite_8axis": "" if r["composite_8axis"] is None else r["composite_8axis"],
            }
            for aid in axis_ids:
                v = r["axis_scores"][aid]
                flat[f"axis_{aid}"] = "" if v is None else v
            for bid in bench_ids:
                v = r["sub_scores"][bid]
                flat[f"bench_{bid}"] = "" if v is None else v
            writer.writerow(flat)

    with gaps_json_path.open("w", encoding="utf-8") as f:
        json.dump(coverage_gaps, f, indent=2)

    planned_ids = [b["id"] for b in master["benchmarks"] if b["status"] == "planned"]
    planned_str = ", ".join(f"`{pid}`" for pid in planned_ids) if planned_ids else "none"
    # Human-readable Markdown coverage gap report (strictly zero em dashes)
    lines: list[str] = [
        "# RICARDO-BENCH Top-20 Coverage Gap Report",
        "",
        f"Generated: `{coverage_gaps['generated_at_utc']}`",
        "",
        f"- Active benchmark missing `(benchmark, model)` cells: **{coverage_gaps['total_active_missing_cells']}**",
        f"- Planned benchmark cells ({planned_str}): **{coverage_gaps['total_planned_missing_cells']}**",
        "",
        "## Missing Models by Benchmark (Top 20 Famous Models)",
        "",
        "| Benchmark | Axis | Status | Missing Count | Missing Models |",
        "|---|---|---|---:|---|",
    ]
    bench_meta = {b["id"]: b for b in master["benchmarks"]}
    for bid, missing in coverage_gaps["missing_by_benchmark"].items():
        bm = bench_meta[bid]
        m_str = ", ".join(missing) if missing else "NONE (20/20 complete)"
        lines.append(f"| `{bid}` | `{bm['axis']}` | `{bm['status']}` | {len(missing)}/20 | {m_str} |")

    lines.extend(
        [
            "",
            "## Missing Benchmarks by Model (Top 20 Famous Models, Active Only)",
            "",
            "| Model | Provider | Active Missing Count | Missing Active Benchmarks |",
            "|---|---|---:|---|",
        ]
    )
    active_ids = {b["id"] for b in master["benchmarks"] if b["status"] == "active"}
    model_rows = {r["model"]: r for r in master["leaderboard"]}
    for m in TOP_20_FAMOUS_MODELS:
        miss_active = [bid for bid in coverage_gaps["missing_by_model"][m] if bid in active_ids]
        prov = model_rows[m]["provider"]
        b_str = ", ".join(f"`{x}`" for x in miss_active) if miss_active else "NONE (100% active coverage)"
        lines.append(f"| **{m}** | `{prov}` | {len(miss_active)} | {b_str} |")

    with gaps_md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "master_json": json_path,
        "master_csv": csv_path,
        "gaps_json": gaps_json_path,
        "gaps_md": gaps_md_path,
    }
