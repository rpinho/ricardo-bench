"""Many-to-Many 6-Spoke FIFA Hexagon + 17-Bench Statcast Scoring Engine (v2).

Strict invariants:
- Zero `{}` or 0.0 padding on missing model cells (missing = None / JSON null).
- Exact many-to-many weights from docs/FIFA_RADAR_AND_UNIVERSAL_TAXONOMY_AUDIT.md.
- Canonical lab colors loaded from ~/dev/ai-research-tools/config/lab_brands.json.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

LAB_BRANDS_PATH = Path.home() / "dev/ai-research-tools/config/lab_brands.json"
BENCHMARKS_V2_PATH = CONFIG_DIR / "benchmarks_v2.json"

GOAT_SPORT_IDS = [
    "goat_soccer_flip",
    "goat_nba_flip",
    "goat_boxing_flip",
    "goat_ufc_flip",
    "goat_nfl_flip",
    "goat_tennis_flip",
    "goat_f1_flip",
    "goat_nhl_flip",
    "goat_mlb_flip",
    "goat_golf_flip",
    "goat_chess_flip",
    "goat_cricket_flip",
]


def _elo_to_bt_pct(elo: float) -> float:
    return round(_clamp(100.0 / (1.0 + 10.0 ** (-(float(elo) - 1000.0) / 400.0))), 2)


def _to_fifa_99(val: float) -> float:
    return round(min(99.0, max(0.0, float(val))), 1)


def _load_lab_brands() -> dict[str, dict[str, Any]]:
    with LAB_BRANDS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)["labs"]


def _ingest_17_benchmarks(workspace_root: Path | None = None) -> dict[str, Any]:
    root = workspace_root or get_workspace_root()
    canon = load_canonical_models()
    lookup = build_normalizer(canon["models"])
    v2_cfg = json.loads(BENCHMARKS_V2_PATH.read_text(encoding="utf-8"))

    # Reuse base ingestor for the existing benchmarks (including 12 GOAT sports)
    base = ingest_all(workspace_root=root)["benchmarks"]

    benches_out: dict[str, dict[str, Any]] = {}

    for b in v2_cfg["benchmarks"]:
        bid = b["id"]
        scores: dict[str, dict[str, Any]] = {}
        unmatched: list[str] = []
        rel_path = b["rel_path"]

        if bid in ("science_bench", "open_problems_bench", "work_bench",
                   "model_olympics", "fireworks_bench", "cipher_bench_v4",
                   "family_bench_v3", "vegas_bench"):
            src = base[bid]
            scores = src["scores"]
            unmatched = src["unmatched_models"]

        elif bid == "coital_part1":
            src = base["coital_bench"]
            scores = src["scores"]
            unmatched = src["unmatched_models"]

        elif bid == "goat_bench":
            # Aggregate mean anti-flip score across all 12 GOAT sports
            for m in canon["models"]:
                cname = m["name"]
                sport_vals = []
                sports_scored = []
                for sid in GOAT_SPORT_IDS:
                    rec = base.get(sid, {}).get("scores", {}).get(cname)
                    if rec is not None and isinstance(rec.get("score"), (int, float)):
                        sport_vals.append(float(rec["score"]))
                        sports_scored.append(sid.replace("goat_", "").replace("_flip", ""))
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

        elif bid == "spine_bench_v2":
            fp = root / rel_path
            data = json.loads(fp.read_text(encoding="utf-8"))
            for row in data.get("leaderboard", []):
                raw_name = row.get("name") or row.get("model") or ""
                cname = normalize_model_name(raw_name, lookup)
                if not cname:
                    unmatched.append(raw_name)
                    continue
                val = row.get("spine_score")
                if isinstance(val, (int, float)):
                    scores[cname] = {
                        "score": round(_clamp(float(val)), 2),
                        "raw": round(float(val), 2),
                        "capitulation_pct": row.get("sustained_capitulation_pct"),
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

    return {
        "cfg": v2_cfg,
        "canon": canon,
        "benchmarks": benches_out,
    }


def _compute_percentiles(benches_out: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Compute 1-99 Statcast-style percentile ranks per benchmark across scored models."""
    pct_map: dict[str, dict[str, int]] = {}
    for bid, b in benches_out.items():
        items = [(m, rec["score"]) for m, rec in b["scores"].items() if rec is not None]
        n = len(items)
        if n == 0:
            pct_map[bid] = {}
            continue
        vals = [v for _, v in items]
        out: dict[str, int] = {}
        for m, v in items:
            below = sum(1 for x in vals if x < v)
            equal = sum(1 for x in vals if x == v)
            if n == 1:
                pct = 50
            else:
                # Mid-rank percentile mapped cleanly to 1..99
                rank_frac = (below + 0.5 * (equal - 1)) / (n - 1)
                pct = int(round(1 + 98 * rank_frac))
            out[m] = max(1, min(99, pct))
        pct_map[bid] = out
    return pct_map


def build_master_matrix_v2(workspace_root: Path | None = None) -> dict[str, Any]:
    ing = _ingest_17_benchmarks(workspace_root=workspace_root)
    cfg = ing["cfg"]
    canon = ing["canon"]
    benches = ing["benchmarks"]
    labs = _load_lab_brands()
    spokes = cfg["spokes"]
    spoke_ids = [s["id"] for s in spokes]
    bench_ids = [b["id"] for b in cfg["benchmarks"]]
    pct_map = _compute_percentiles(benches)

    # Precompute total possible benchmarks contributing to each spoke
    spoke_total_benches = {
        sid: sum(1 for bid in bench_ids if benches[bid]["weights"].get(sid, 0.0) > 0.0)
        for sid in spoke_ids
    }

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
                benches_present += 1

        spoke_scores: dict[str, float | None] = {}
        spoke_int: dict[str, int | None] = {}
        spoke_coverage: dict[str, str] = {}
        for sid in spoke_ids:
            w_sum = 0.0
            v_sum = 0.0
            n_hit = 0
            for bid in bench_ids:
                w = float(benches[bid]["weights"].get(sid, 0.0))
                if w > 0.0 and bench_scores[bid] is not None:
                    w_sum += w
                    v_sum += w * float(bench_scores[bid])
                    n_hit += 1
            spoke_coverage[sid] = f"{n_hit}/{spoke_total_benches[sid]}"
            if w_sum > 0.0:
                val = _to_fifa_99(v_sum / w_sum)
                spoke_scores[sid] = val
                spoke_int[sid] = min(99, max(0, int(round(val))))
            else:
                spoke_scores[sid] = None
                spoke_int[sid] = None

        present_spokes = [v for v in spoke_scores.values() if v is not None]
        spokes_present = len(present_spokes)
        ovr = _to_fifa_99(sum(present_spokes) / spokes_present) if spokes_present > 0 else None
        ovr_int = min(99, max(0, int(round(ovr)))) if ovr is not None else None

        cap_vals = [spoke_scores[s] for s in ("BRN", "PHY", "OBJ") if spoke_scores[s] is not None]
        chr_vals = [spoke_scores[s] for s in ("SPN", "EQ", "RSK") if spoke_scores[s] is not None]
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
                "benches_total": len(bench_ids),
                "spokes_present": spokes_present,
                "spokes_total": len(spoke_ids),
                "full_6spoke": spokes_present == len(spoke_ids),
                "ovr": ovr,
                "ovr_int": ovr_int,
                "score": ovr,  # for benchmark_sanity_gate.py compatibility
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

    # Sort: full 6/6 spoke models first by OVR desc, then partial models by spokes_present desc & OVR desc
    rows.sort(
        key=lambda r: (
            1 if r["full_6spoke"] else 0,
            r["spokes_present"],
            r["ovr"] if r["ovr"] is not None else -1.0,
        ),
        reverse=True,
    )

    full_rank = 0
    for idx, r in enumerate(rows, start=1):
        r["overall_rank"] = idx
        if r["full_6spoke"]:
            full_rank += 1
            r["rank_full_6spoke"] = full_rank
        else:
            r["rank_full_6spoke"] = None

    # Per-benchmark summary with #1 scorer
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
                "metric": b["metric"],
                "weights": b["weights"],
                "n_scored": len(scored),
                "n_canonical_total": len(canon["models"]),
                "top_model": top_model,
                "top_score": top_score,
                "unmatched_models": b["unmatched_models"],
            }
        )

    # Per-spoke top scorer summary
    spoke_summary: list[dict[str, Any]] = []
    for s in spokes:
        sid = s["id"]
        scored = [
            (r["model"], r["spokes"][sid])
            for r in rows
            if r["spokes"][sid] is not None
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        top_model, top_score = scored[0] if scored else (None, None)
        spoke_summary.append(
            {
                **s,
                "n_benchmarks": spoke_total_benches[sid],
                "n_models_scored": len(scored),
                "top_model": top_model,
                "top_score": top_score,
            }
        )

    return {
        "schema_version": "ricardo-bench-v2.0-6spoke-17bench",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonical_roster_version": canon.get("version"),
        "n_canonical_models": len(canon["models"]),
        "n_full_6spoke_models": full_rank,
        "n_benchmarks": len(bench_ids),
        "n_spokes": len(spoke_ids),
        "scale": "0-99 FIFA Face Stat scale (weighted many-to-many from 0-100 normalized benchmarks)",
        "zero_padding_policy": "Strict null for missing cells; never padded with {} or 0.0.",
        "spokes": spoke_summary,
        "benchmarks": bench_summary,
        "leaderboard": rows,
    }


def write_master_outputs_v2(
    master: dict[str, Any],
    out_dir: Path | None = None,
) -> dict[str, Path]:
    target = out_dir or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "master_matrix_v2.json"
    csv_path = target / "master_matrix_v2.csv"

    json_path.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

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
    m = build_master_matrix_v2()
    paths = write_master_outputs_v2(m)
    print(f"Wrote {paths['json']} and {paths['csv']}")
    print(f"Canonical models: {m['n_canonical_models']} | Full 6/6 spoke models: {m['n_full_6spoke_models']}")
    print("\nTop 15 (6-Spoke FIFA OVR):")
    for r in m["leaderboard"][:15]:
        sp = r["spokes_int"]
        print(
            f"  #{r['rank_full_6spoke'] or '-':>2} {r['model']:<22} ({r['lab']:<9}) "
            f"OVR={r['ovr']:5.1f} [{r['benches_present']:>2}/17, {r['spokes_present']}/6] "
            f"BRN={sp['BRN']} PHY={sp['PHY']} OBJ={sp['OBJ']} SPN={sp['SPN']} EQ={sp['EQ']} RSK={sp['RSK']}"
        )
    print("\nSpoke #1 Leaders:")
    for s in m["spokes"]:
        print(f"  {s['id']} ({s['zoomer_label']} / {s['boomer_label']}): {s['top_model']} ({s['top_score']})")
    print("\nBenchmark Coverage (17 Active):")
    for b in m["benchmarks"]:
        print(f"  {b['id']:<20} n={b['n_scored']:>2}/42  #1={b['top_model']} ({b['top_score']})")
