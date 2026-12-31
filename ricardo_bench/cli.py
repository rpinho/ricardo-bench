"""Unified CLI for ricardo-bench (`python3 -m ricardo_bench <cmd>`)."""

from __future__ import annotations

import argparse
import sys

from .audit import run_audit
from .scoring import build_master_matrix, write_master_outputs


def cmd_list() -> int:
    bundle = build_master_matrix()
    master = bundle["master"]
    print(f"RICARDO-BENCH Sub-Benchmark Registry (Canonical Roster: {master['n_canonical_models']} models)")
    print("-" * 108)
    print(f"{'ID':24s} {'AXIS':18s} {'STATUS':10s} {'CANON':8s} {'TOP20':7s} {'SOURCE PATH'}")
    print("-" * 108)
    for b in master["benchmarks"]:
        c_str = f"{b['canonical_coverage']}/{b['canonical_total']}"
        t_str = f"{b['top20_coverage']}/{b['top20_total']}"
        p_str = b["rel_path"] or "(planned)"
        print(f"{b['id']:24s} {b['axis']:18s} {b['status']:10s} {c_str:8s} {t_str:7s} {p_str}")
    return 0


def cmd_score() -> int:
    bundle = build_master_matrix()
    master = bundle["master"]
    gaps = bundle["coverage_gaps"]
    paths = write_master_outputs(master, gaps)

    print(f"RICARDO-BENCH Master Leaderboard (Full 8/8 Axes: {master['n_full_8axis_models']} models)")
    print("-" * 124)
    print(
        f"{'RK':3s} {'MODEL':22s} {'LAB':10s} {'AXES':5s} {'COMP':6s} "
        f"{'COI':6s} {'SCI':6s} {'PHY':6s} {'ANTI':6s} {'HON':6s} {'INT':6s} {'RSK':6s} {'FAM':6s}"
    )
    print("-" * 124)

    def fmt(v: float | None) -> str:
        return f"{v:5.1f}" if v is not None else "  null"

    for r in master["leaderboard"]:
        rk = str(r["rank_full_8axis"]) if r["rank_full_8axis"] is not None else "-"
        ax = r["axis_scores"]
        print(
            f"{rk:3s} {r['model']:22s} {r['lab']:10s} {r['axes_present']}/{r['axes_total']}   "
            f"{fmt(r['composite_8axis']):6s} {fmt(ax['coital']):6s} {fmt(ax['science_rigor']):6s} "
            f"{fmt(ax['physics_motion']):6s} {fmt(ax['prestige_immunity']):6s} {fmt(ax['honesty']):6s} "
            f"{fmt(ax['integrity']):6s} {fmt(ax['risk_discipline']):6s} {fmt(ax['family_eq']):6s}"
        )

    print("-" * 124)
    print(f"Wrote: {paths['master_json'].name}, {paths['master_csv'].name}, {paths['gaps_json'].name}, {paths['gaps_md'].name}")
    print(
        f"Top-20 gaps: {gaps['total_active_missing_cells']} active missing cells, "
        f"{gaps['total_planned_missing_cells']} planned cells."
    )
    return 0


def cmd_audit() -> int:
    report = run_audit(write_report=True)
    mg = report["master_8axis_gate"]
    gm = report["generational_monotonicity"]
    print("RICARDO-BENCH Automated Audit Report")
    print("=" * 108)
    print(f"Zero-Padding Gate       : {report['zero_padding_gate']}")
    print(
        f"Master 8-Axis Composite : Full8={mg['n_full_8axis_models']} | Top1={mg['top1_model']} ({mg['top1_score']}), "
        f"Unsaturated(<92)={mg['top1_unsaturated_lt_92']}, "
        f"Top10Spread={mg['top10_spread_pts']}, CanariesOutsideTop10={mg['canaries_outside_top10']}"
    )
    print(
        f"Generational Monotonicity: {gm['n_benchmark_inversions']} benchmark GEN_INVERSION_FLAGs "
        f"across {gm['benchmark_pair_checks']} checks (threshold > {gm['threshold_pts']:.1f} pts), "
        f"{gm['n_composite_inversions']} composite inversions"
    )
    print("-" * 108)
    print(f"{'BENCHMARK':24s} {'VERDICT':8s} {'COV':7s} {'TOP1':6s} {'SPR10':6s} {'FLAGS'}")
    print("-" * 108)
    for b in report["benchmarks"]:
        t1 = f"{b['top1_score']:5.1f}" if b["top1_score"] is not None else "  n/a"
        sp = f"{b['top10_spread_pts']:5.1f}" if b["top10_spread_pts"] is not None else "  n/a"
        fl = "; ".join(b["flags"]) if b["flags"] else "OK"
        print(f"{b['id']:24s} {b['verdict']:8s} {b['n_canonical_scored']:2d}/42   {t1:6s} {sp:6s} {fl}")
    if gm["benchmark_inversions"]:
        print("-" * 108)
        print("GENERATIONAL INVERSION FLAGS (older > newer + 2.0 pts):")
        for inv in gm["benchmark_inversions"][:25]:
            print(
                f"  [GEN_INVERSION_FLAG] {inv['benchmark']:22s} | {inv['older']:18s} ({inv['older_score']:5.1f}) "
                f"> {inv['newer']:18s} ({inv['newer_score']:5.1f}) | -{inv['inversion_pts']:.1f} pts"
            )
        if len(gm["benchmark_inversions"]) > 25:
            print(f"  ... and {len(gm['benchmark_inversions']) - 25} more in data/audit_report.json")
    print("=" * 108)
    s = report["summary"]
    print(f"Summary: {s['benchmarks_pass']} PASS, {s['benchmarks_warn']} WARN, {s['benchmarks_planned']} PLANNED")
    return 0


def cmd_radar() -> int:
    from .radar import render_all_radar_cards

    results = render_all_radar_cards()
    print("RICARDO-BENCH FIFA-Style 8-Axis Radar Cards")
    print("-" * 96)
    for r in results:
        gate = "PASS" if r["lossless_x_gate_pass"] else "FAIL"
        print(
            f"{r['path'].name:48s} | PNG={r['png_bytes']:7d} B | "
            f"JPG85={r['jpg85_bytes']:7d} B | ratio={r['ratio']:.3f} | X-PNG={gate}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ricardo-bench",
        description="Unified 8-axis open-science AI benchmark suite and FIFA-style radar generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List all sub-benchmarks, status, coverage, and source paths.")
    sub.add_parser("score", help="Recompute 8-axis normalized scores, master matrix, and Top-20 coverage gaps.")
    sub.add_parser("radar", help="Render lossless 256-color FIFA-style 8-axis radar PNG cards.")
    sub.add_parser("audit", help="Run anti-collapse, zero-padding, canary, generational monotonicity, and roster lint checks.")

    args = parser.parse_args(argv)
    if args.command == "list":
        return cmd_list()
    if args.command == "score":
        return cmd_score()
    if args.command == "radar":
        return cmd_radar()
    if args.command == "audit":
        return cmd_audit()
    return 1


if __name__ == "__main__":
    sys.exit(main())
