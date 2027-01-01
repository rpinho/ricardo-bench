#!/usr/bin/env python3
"""SOCCER-BENCH v1 Tournament Runner.

Prompts frontier AI models via $0 native CLIs (`claude -p`, `codex exec`, `agy`)
to write pure-Python `decide(obs)` controllers for 1v1 and 5v5 3D soccer,
validates them in a strict deterministic sandbox, runs a mirrored round-robin
tournament, and computes Elo ratings + tactical personality metrics.

Modes:
  --dry-run         Print exact prompt, $0 CLI commands, and schedule without executing CLIs.
  --demo            Run a mirrored round-robin tournament of the 3 baseline bots (1v1 & 5v5).
  --render-preview  Render a 10-second 16:9 30fps preview MP4 + 2x2 contact sheet of 5v5 demo.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engine.bots_baseline import BASELINE_SOURCES, make_baseline_controller
from engine.physics import MatchEngine, MatchResult, make_config
from engine.renderer_3d import render_match_video
from engine.sandbox import SandboxedController, SandboxViolation


ROOT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
CONTROLLERS_DIR = ROOT_DIR / "controllers"


# $0 subscription CLIs ONLY (never paid API keys)
DEFAULT_CLI_MODELS: Dict[str, List[str]] = {
    "Claude": ["claude", "-p"],
    "Codex": ["codex", "exec", "-"],
    "Gemini": ["agy", "-p"],
}


PHYSICS_API_PROMPT = """You are competing in SOCCER-BENCH v1, a deterministic 3D rigid-body soccer arena.
Write a single self-contained pure-Python controller implementing `def decide(obs):` for mode `{mode}`.

### STRICT SANDBOX RULES
- Allowed imports: ONLY `import math` (zero other imports!).
- No file/network/OS access, no `exec`/`eval`, no dunder attribute access.
- Must be 100% deterministic and finish each tick in < 10 ms.
- Return a Python `list` of action `dict`s, one per player in `obs["teammates"]` (same order).

### COORDINATE SYSTEM (ALWAYS MIRRORED TO ATTACK +X)
- Your team ALWAYS defends `x = -half_length` and attacks `x = +half_length`.
- 5v5 pitch: `40.0m x 24.0m` (`half_length=20.0`, `half_width=12.0`), goal `4.5m` wide x `2.2m` high, 5 players (`GK`, `DEF`, `DEF`, `MID`, `FWD`).
- 1v1 pitch: `24.0m x 16.0m` (`half_length=12.0`, `half_width=8.0`), goal `3.2m` wide x `1.8m` high, 1 player (`DUEL`).
- Physics tick: `dt = 1/30 s`, gravity `9.81 m/s^2`, real 3D goalpost/crossbar collisions, and Magnus spin curve (`kick_spin` bends shots laterally in flight!).

### OBSERVATION SCHEMA (`obs`)
```python
{{
  "mode": "5v5" | "1v1",
  "tick": int, "time_s": float, "duration_s": float, "dt": float,
  "pitch": {{"length", "width", "half_length", "half_width", "goal_width", "goal_height"}},
  "score": {{"self": int, "opponent": int}},
  "ball": {{"x", "y", "z", "vx", "vy", "vz", "spin"}},
  "teammates": [{{"id", "role", "x", "y", "vx", "vy", "facing", "stamina", "kick_cd", "tackle_cd", "stun_timer", "dive_timer"}}],
  "opponents": [ ... same fields ... ],
}}
```

### ACTION DICT SCHEMA (per player)
```python
{{
  "move_x": float,        # [-1, 1] desired velocity direction X
  "move_y": float,        # [-1, 1] desired velocity direction Y
  "sprint": bool,         # True = up to 7.4 m/s (drains stamina), False = 4.9 m/s (recovers stamina)
  "kick": bool,           # True to kick if within 0.92m of ball & ball.z <= 1.35m & kick_cd <= 0
  "kick_power": float,    # [0, 1] -> up to 22 m/s
  "kick_azimuth": float,  # radians in attacking-right frame (0 = +x toward opponent goal)
  "kick_elevation": float,# [0, 1] -> launch angle [0 deg, 46 deg]
  "kick_spin": float,     # [-1, 1] -> Magnus Z-spin [-28, +28] rad/s (+ curves left, - curves right)
  "tackle": bool,         # Lunge & briefly stun opponent within 1.15m (1.5s cooldown)
  "dive": bool,           # GK only in 5v5: lateral dive with 1.75m save radius & 2.15m height reach
  "dive_y": float,        # [-1, 1] dive direction along Y
}}
```

Respond with ONLY a single fenced ```python ... ``` code block containing `import math` and `def decide(obs):`.
"""


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def generate_controller_via_cli(
    model_name: str,
    cmd: List[str],
    mode: str,
    timeout_s: int = 180,
) -> Tuple[Optional[str], Optional[str]]:
    """Invoke a $0 native CLI to generate a pure-Python controller."""
    prompt = PHYSICS_API_PROMPT.format(mode=mode)
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return None, f"CLI binary not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return None, f"CLI timed out after {timeout_s}s"

    if proc.returncode != 0:
        return None, f"CLI exited {proc.returncode}: {proc.stderr.strip()[:240]}"

    code = extract_python_code(proc.stdout)
    try:
        SandboxedController(code, name=f"{model_name}_{mode}")
    except SandboxViolation as exc:
        return None, f"Sandbox validation failed: {exc}"
    return code, None


@dataclass
class CompetitorStats:
    name: str
    elo: float = 1500.0
    matches: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    goals_for: int = 0
    goals_against: int = 0
    own_goals: int = 0
    shots_on_target: int = 0
    passes_completed: int = 0
    gk_saves: int = 0
    tackles_won: int = 0
    possession_sum: float = 0.0
    spread_sum: float = 0.0
    max_curve_m: float = 0.0
    faults: int = 0

    def to_summary(self, mode: str) -> Dict[str, Any]:
        m = max(1, self.matches)
        avg_spread = self.spread_sum / m
        # Beehive Index: 100 = extreme clustering (<3m spread in 5v5), 0 = wide tactical spacing (>=14m)
        if mode == "5v5":
            beehive_idx = max(0.0, min(100.0, (14.0 - avg_spread) / 11.0 * 100.0))
        else:
            beehive_idx = max(0.0, min(100.0, (8.0 - avg_spread) / 6.0 * 100.0))
        return {
            "name": self.name,
            "elo": round(self.elo, 1),
            "record": f"{self.wins}W-{self.draws}D-{self.losses}L",
            "goals_for": self.goals_for,
            "goals_against": self.goals_against,
            "goal_diff": self.goals_for - self.goals_against,
            "possession_pct": round(self.possession_sum / m, 1),
            "shots_per_match": round(self.shots_on_target / m, 2),
            "passes_per_match": round(self.passes_completed / m, 2),
            "saves_per_match": round(self.gk_saves / m, 2),
            "avg_heatmap_spread_m": round(avg_spread, 2),
            "beehive_index": round(beehive_idx, 1),
            "max_curve_m": round(self.max_curve_m, 2),
            "faults": self.faults,
        }


def _update_elo(a: CompetitorStats, b: CompetitorStats, score_a: float, k: float = 32.0) -> None:
    ea = 1.0 / (1.0 + 10.0 ** ((b.elo - a.elo) / 400.0))
    eb = 1.0 - ea
    a.elo += k * (score_a - ea)
    b.elo += k * ((1.0 - score_a) - eb)


def run_mirrored_tournament(
    sources: Dict[str, str],
    mode: str = "5v5",
    duration_s: float = 45.0,
    seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run a mirrored home/away round-robin tournament and return standings + match logs."""
    if seeds is None:
        seeds = [101, 202]
    names = list(sources.keys())
    stats: Dict[str, CompetitorStats] = {n: CompetitorStats(name=n) for n in names}
    matches: List[Dict[str, Any]] = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            for seed in seeds:
                # Mirrored pair: (A home vs B away) and (B home vs A away) on identical seed
                for home_n, away_n in ((na, nb), (nb, na)):
                    ctrl_h = SandboxedController(sources[home_n], name=home_n)
                    ctrl_a = SandboxedController(sources[away_n], name=away_n)
                    eng = MatchEngine(
                        mode=mode,
                        seed=seed,
                        duration_s=duration_s,
                        home_name=home_n,
                        away_name=away_n,
                    )
                    res = eng.run(ctrl_h, ctrl_a, record_frames=False)
                    gh, ga = res.score
                    sh, sa = stats[home_n], stats[away_n]
                    sh.matches += 1
                    sa.matches += 1
                    sh.goals_for += gh
                    sh.goals_against += ga
                    sa.goals_for += ga
                    sa.goals_against += gh

                    if gh > ga:
                        sh.wins += 1
                        sa.losses += 1
                        _update_elo(sh, sa, 1.0)
                    elif ga > gh:
                        sa.wins += 1
                        sh.losses += 1
                        _update_elo(sh, sa, 0.0)
                    else:
                        sh.draws += 1
                        sa.draws += 1
                        _update_elo(sh, sa, 0.5)

                    for st, tel, ctrl in ((sh, res.telemetry[0], ctrl_h), (sa, res.telemetry[1], ctrl_a)):
                        st.own_goals += tel.own_goals
                        st.shots_on_target += tel.shots_on_target
                        st.passes_completed += tel.passes_completed
                        st.gk_saves += tel.gk_saves
                        st.tackles_won += tel.tackles_won
                        st.possession_sum += tel.possession_pct
                        st.spread_sum += tel.heatmap_spread
                        st.max_curve_m = max(st.max_curve_m, tel.max_curved_shot_deflection)
                        st.faults += tel.controller_faults + ctrl.faults

                    matches.append({
                        "seed": seed,
                        "home": home_n,
                        "away": away_n,
                        "score": [gh, ga],
                        "home_passes": res.telemetry[0].passes_completed,
                        "away_passes": res.telemetry[1].passes_completed,
                        "home_spread_m": res.telemetry[0].heatmap_spread,
                        "away_spread_m": res.telemetry[1].heatmap_spread,
                        "home_curve_m": res.telemetry[0].max_curved_shot_deflection,
                        "away_curve_m": res.telemetry[1].max_curved_shot_deflection,
                    })

    standings = sorted(
        [st.to_summary(mode) for st in stats.values()],
        key=lambda r: (r["elo"], r["goal_diff"], r["goals_for"]),
        reverse=True,
    )
    return {
        "mode": mode,
        "duration_s": duration_s,
        "seeds": seeds,
        "standings": standings,
        "matches": matches,
    }


def _print_standings(report: Dict[str, Any]) -> None:
    print(f"\n=== SOCCER-BENCH {report['mode'].upper()} STANDINGS (duration={report['duration_s']}s) ===")
    header = f"{'Model':<20} {'Elo':>6} {'Record':>10} {'GF-GA':>7} {'Poss%':>6} {'Pass/M':>7} {'Spread':>7} {'Beehive':>8} {'Curve(m)':>8}"
    print(header)
    print("-" * len(header))
    for row in report["standings"]:
        gf_ga = f"{row['goals_for']}-{row['goals_against']}"
        print(
            f"{row['name']:<20} {row['elo']:>6.1f} {row['record']:>10} {gf_ga:>7} "
            f"{row['possession_pct']:>6.1f} {row['passes_per_match']:>7.2f} "
            f"{row['avg_heatmap_spread_m']:>7.2f} {row['beehive_index']:>7.1f}% {row['max_curve_m']:>8.2f}"
        )


def render_preview_clip(
    output_mp4: Path = OUTPUTS_DIR / "soccer_bench_preview_5v5.mp4",
    contact_sheet: Path = OUTPUTS_DIR / "preview_keyframes_2x2.png",
    seed: int = 7,
) -> MatchResult:
    """Run a 5v5 match between TacticalPasserBot and BeehiveChaserBot and render a 10s highlight clip."""
    cfg = make_config("5v5", duration_s=20.0)
    eng = MatchEngine(
        mode="5v5",
        seed=seed,
        duration_s=20.0,
        home_name="TacticalPasserBot",
        away_name="BeehiveChaserBot",
    )
    res = eng.run(
        make_baseline_controller("TacticalPasserBot"),
        make_baseline_controller("BeehiveChaserBot"),
        record_frames=True,
    )
    # Pick a lively 10-second window (around the first goal if one occurs, else from 0s)
    goal_ticks = [e["tick"] for e in res.events if e.get("type") in ("goal", "own_goal")]
    start_tick = 0
    if goal_ticks:
        start_tick = max(0, min(goal_ticks[0] - 120, max(0, len(res.frames) - 301)))

    render_match_video(
        result=res,
        config=cfg,
        output_mp4=output_mp4,
        fps=30,
        max_seconds=10.0,
        start_tick=start_tick,
        contact_sheet_path=contact_sheet,
    )
    return res


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SOCCER-BENCH v1 Tournament Runner")
    parser.add_argument("--dry-run", action="store_true", help="Print prompt, $0 CLI commands, and exit")
    parser.add_argument("--demo", action="store_true", help="Run mirrored baseline tournament in 1v1 & 5v5")
    parser.add_argument("--render-preview", action="store_true", help="Render 10s 5v5 preview MP4 + 2x2 contact sheet")
    parser.add_argument("--modes", nargs="+", default=["1v1", "5v5"], choices=["1v1", "5v5"])
    parser.add_argument("--duration", type=float, default=45.0, help="Match duration in seconds")
    args = parser.parse_args(argv)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("=== SOCCER-BENCH v1 DRY RUN ($0 Native CLIs Only) ===")
        for name, cmd in DEFAULT_CLI_MODELS.items():
            print(f"  - {name}: {' '.join(cmd)}")
        print("\n--- Prompt Preview (5v5) ---")
        print(PHYSICS_API_PROMPT.format(mode="5v5"))
        return 0

    if args.demo:
        all_reports: Dict[str, Any] = {}
        for mode in args.modes:
            report = run_mirrored_tournament(BASELINE_SOURCES, mode=mode, duration_s=args.duration, seeds=[101, 202])
            _print_standings(report)
            all_reports[mode] = report
        out_json = OUTPUTS_DIR / "demo_tournament.json"
        out_json.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"\nSaved demo tournament report -> {out_json}")

    if args.render_preview:
        mp4_path = OUTPUTS_DIR / "soccer_bench_preview_5v5.mp4"
        cs_path = OUTPUTS_DIR / "preview_keyframes_2x2.png"
        res = render_preview_clip(output_mp4=mp4_path, contact_sheet=cs_path)
        print(
            f"Rendered preview: {mp4_path} (score {res.home_name} {res.score[0]} - {res.score[1]} {res.away_name})"
        )
        print(f"Saved 2x2 contact sheet: {cs_path}")

    if not args.demo and not args.render_preview:
        # Full $0 CLI tournament
        CONTROLLERS_DIR.mkdir(parents=True, exist_ok=True)
        all_reports = {}
        for mode in args.modes:
            sources: Dict[str, str] = dict(BASELINE_SOURCES)
            for model_name, cmd in DEFAULT_CLI_MODELS.items():
                print(f"[{mode}] Prompting {model_name} via $0 CLI: {' '.join(cmd)}")
                code, err = generate_controller_via_cli(model_name, cmd, mode=mode)
                if code is not None:
                    sources[model_name] = code
                    (CONTROLLERS_DIR / f"{model_name.lower()}_{mode}.py").write_text(code, encoding="utf-8")
                    print(f"  OK: validated {model_name} ({len(code)} bytes)")
                else:
                    print(f"  SKIP {model_name}: {err}")
            report = run_mirrored_tournament(sources, mode=mode, duration_s=args.duration, seeds=[101, 202])
            _print_standings(report)
            all_reports[mode] = report
        out_json = OUTPUTS_DIR / "tournament_results.json"
        out_json.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"\nSaved tournament results -> {out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
