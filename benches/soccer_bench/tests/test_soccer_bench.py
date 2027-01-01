"""Comprehensive pytest suite for SOCCER-BENCH v1."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.bots_baseline import BASELINE_SOURCES, make_baseline_controller
from engine.physics import (
    BALL_RADIUS,
    KICK_COOLDOWN_S,
    TACKLE_COOLDOWN_S,
    MatchEngine,
    make_config,
)
from engine.renderer_3d import BlueprintArenaRenderer, render_match_video
from engine.sandbox import SandboxedController, SandboxViolation


def test_ball_gravity_and_ground_bounce() -> None:
    eng = MatchEngine(mode="5v5", seed=1, duration_s=5.0)
    # Move all players far from center so ball falls freely
    for p in eng.players:
        p.x = -18.0 if p.team == 0 else 18.0
        p.y = 10.0
    eng.ball.x, eng.ball.y, eng.ball.z = 0.0, 0.0, 3.0
    eng.ball.vx, eng.ball.vy, eng.ball.vz = 0.0, 0.0, 0.0

    zs = []
    for _ in range(90):  # 3.0 seconds
        eng.step([], [])
        zs.append(eng.ball.z)

    # Must fall to ground, bounce back up (lower than 3.0m), and stay >= BALL_RADIUS
    assert min(zs) == pytest.approx(BALL_RADIUS, abs=1e-4)
    hit_idx = next(i for i, z in enumerate(zs) if z <= BALL_RADIUS + 0.02)
    post_bounce_peak = max(zs[hit_idx + 1 : hit_idx + 35])
    assert 0.5 < post_bounce_peak < 1.8, f"Expected damped bounce peak, got {post_bounce_peak}"
    assert eng.ball.z >= BALL_RADIUS - 1e-6


def test_magnus_spin_curve_deflection() -> None:
    def launch_with_spin(spin_norm: float) -> tuple[float, float]:
        eng = MatchEngine(mode="5v5", seed=5, duration_s=4.0)
        for p in eng.players:
            p.x, p.y = -18.0, 10.0
        # Place striker at (-6, 0) ready to kick ball at (-5.4, 0)
        striker = [p for p in eng.players if p.team == 0][0]
        striker.x, striker.y = -6.0, 0.0
        eng.ball.x, eng.ball.y, eng.ball.z = -5.4, 0.0, BALL_RADIUS
        eng.ball.vx = eng.ball.vy = eng.ball.vz = eng.ball.spin = 0.0

        kick_act = [{
            "move_x": 0.0, "move_y": 0.0, "sprint": False,
            "kick": True, "kick_power": 0.95, "kick_azimuth": 0.0,
            "kick_elevation": 0.35, "kick_spin": spin_norm,
            "tackle": False, "dive": False,
        }] + [{} for _ in range(4)]

        eng.step(kick_act, [])
        for _ in range(45):  # 1.5s flight
            eng.step([], [])
        eng.finalize_telemetry()
        return eng.ball.y, eng.telemetry[0].max_curved_shot_deflection

    y_pos, defl_pos = launch_with_spin(+1.0)
    y_neg, defl_neg = launch_with_spin(-1.0)
    y_zero, defl_zero = launch_with_spin(0.0)

    assert y_pos > 0.6, f"Positive spin should curve +Y, got {y_pos}"
    assert y_neg < -0.6, f"Negative spin should curve -Y, got {y_neg}"
    assert abs(y_zero) < 0.05, f"Zero spin should travel straight, got {y_zero}"
    assert defl_pos > 0.5 and defl_neg > 0.5
    assert defl_zero == pytest.approx(0.0, abs=1e-3)


def test_crossbar_collision_and_goal_detection() -> None:
    # 1. Clean low shot under crossbar -> Goal for Home
    eng_goal = MatchEngine(mode="5v5", seed=11, duration_s=3.0)
    for p in eng_goal.players:
        p.x, p.y = -18.0, 10.0
    eng_goal.ball.x, eng_goal.ball.y, eng_goal.ball.z = 16.0, 0.0, 0.6
    eng_goal.ball.vx, eng_goal.ball.vy, eng_goal.ball.vz = 15.0, 0.0, 0.5
    eng_goal.ball.last_touch_team = 0
    for _ in range(25):
        eng_goal.step([], [])
    assert eng_goal.telemetry[0].goals == 1

    # 2. Direct crossbar hit -> bounces back (vx < 0), crossbar event logged, 0 goals
    eng_bar = MatchEngine(mode="5v5", seed=11, duration_s=3.0)
    for p in eng_bar.players:
        p.x, p.y = -18.0, 10.0
    gh = eng_bar.config.goal_height
    eng_bar.ball.x, eng_bar.ball.y, eng_bar.ball.z = 18.8, 0.0, gh + 0.02
    eng_bar.ball.vx, eng_bar.ball.vy, eng_bar.ball.vz = 14.0, 0.0, 0.8
    for _ in range(15):
        eng_bar.step([], [])
    assert eng_bar.telemetry[0].goals == 0
    assert any(e["type"] == "crossbar" for e in eng_bar.events)
    assert eng_bar.ball.vx < 0.0

    # 3. High shot well over crossbar -> no goal
    eng_over = MatchEngine(mode="5v5", seed=11, duration_s=3.0)
    for p in eng_over.players:
        p.x, p.y = -18.0, 10.0
    eng_over.ball.x, eng_over.ball.y, eng_over.ball.z = 18.0, 0.0, gh + 1.2
    eng_over.ball.vx, eng_over.ball.vy, eng_over.ball.vz = 14.0, 0.0, 2.0
    for _ in range(15):
        eng_over.step([], [])
    assert eng_over.telemetry[0].goals == 0


@pytest.mark.parametrize("mode", ["1v1", "5v5"])
def test_full_match_determinism(mode: str) -> None:
    def run_once() -> tuple:
        eng = MatchEngine(mode=mode, seed=77, duration_s=15.0)
        res = eng.run(
            make_baseline_controller("TacticalPasserBot"),
            make_baseline_controller("BeehiveChaserBot"),
            record_frames=False,
        )
        final_players = [(round(p.x, 6), round(p.y, 6), round(p.stamina, 6)) for p in eng.players]
        final_ball = (round(eng.ball.x, 6), round(eng.ball.y, 6), round(eng.ball.z, 6))
        return res.score, res.to_summary_dict(), final_players, final_ball

    r1 = run_once()
    r2 = run_once()
    assert r1 == r2


def test_stamina_and_cooldown_invariants() -> None:
    eng = MatchEngine(mode="1v1", seed=3, duration_s=5.0)
    p = eng.players[0]
    p.x, p.y = -4.0, 0.0
    eng.ball.x, eng.ball.y, eng.ball.z = -3.4, 0.0, BALL_RADIUS

    # Sprint for 1 second -> stamina must strictly decrease
    s0 = p.stamina
    for _ in range(30):
        eng.step([{"move_x": 1.0, "move_y": 0.0, "sprint": True}], [{}])
        assert 0.0 <= p.stamina <= 1.0
    assert p.stamina < s0 - 0.1

    # Idle for 1 second -> stamina must strictly recover
    s1 = p.stamina
    for _ in range(30):
        eng.step([{"move_x": 0.0, "move_y": 0.0, "sprint": False}], [{}])
        assert 0.0 <= p.stamina <= 1.0
    assert p.stamina > s1 + 0.05

    # Kick & tackle cooldowns trigger and decay
    eng.ball.x, eng.ball.y, eng.ball.z = p.x + 0.5, p.y, BALL_RADIUS
    eng.step([{"kick": True, "kick_power": 0.8, "kick_azimuth": 0.0, "tackle": True}], [{}])
    assert 0.0 < p.kick_cd <= KICK_COOLDOWN_S
    assert 0.0 < p.tackle_cd <= TACKLE_COOLDOWN_S
    for _ in range(60):
        eng.step([{}], [{}])
    assert p.kick_cd == 0.0
    assert p.tackle_cd == 0.0


def test_sandbox_security_and_timeout() -> None:
    with pytest.raises(SandboxViolation):
        SandboxedController("import os\ndef decide(obs): return []", name="bad_import")

    with pytest.raises(SandboxViolation):
        SandboxedController("def decide(obs): return eval('[]')", name="bad_eval")

    with pytest.raises(SandboxViolation):
        SandboxedController("def decide(obs): return obs.__class__", name="bad_dunder")

    # Infinite loop triggers timeout cleanly and returns safe fallback []
    slow = SandboxedController("def decide(obs):\n  while True:\n    pass\n", name="hang", timeout_ms=15.0)
    eng = MatchEngine(mode="1v1", seed=9, duration_s=1.0)
    obs = eng.build_observation(0)
    act = slow(obs)
    assert act == []
    assert slow.timeouts == 1
    assert slow.faults == 1


@pytest.mark.parametrize("mode", ["1v1", "5v5"])
def test_tactical_beats_beehive_and_random(mode: str) -> None:
    for opponent in ("BeehiveChaserBot", "RandomBot"):
        tac_goals = 0
        opp_goals = 0
        tac_spreads = []
        opp_spreads = []
        tac_passes = 0
        opp_passes = 0

        for seed in (101, 202, 303):
            for tac_home in (True, False):
                eng = MatchEngine(mode=mode, seed=seed, duration_s=35.0)
                if tac_home:
                    res = eng.run(
                        make_baseline_controller("TacticalPasserBot"),
                        make_baseline_controller(opponent),
                    )
                    tac_goals += res.score[0]
                    opp_goals += res.score[1]
                    tac_spreads.append(res.telemetry[0].heatmap_spread)
                    opp_spreads.append(res.telemetry[1].heatmap_spread)
                    tac_passes += res.telemetry[0].passes_completed
                    opp_passes += res.telemetry[1].passes_completed
                else:
                    res = eng.run(
                        make_baseline_controller(opponent),
                        make_baseline_controller("TacticalPasserBot"),
                    )
                    tac_goals += res.score[1]
                    opp_goals += res.score[0]
                    tac_spreads.append(res.telemetry[1].heatmap_spread)
                    opp_spreads.append(res.telemetry[0].heatmap_spread)
                    tac_passes += res.telemetry[1].passes_completed
                    opp_passes += res.telemetry[0].passes_completed

        assert tac_goals > opp_goals, (
            f"[{mode}] TacticalPasserBot ({tac_goals}) failed to beat {opponent} ({opp_goals})"
        )
        if mode == "5v5" and opponent == "BeehiveChaserBot":
            # TacticalPasserBot must maintain significantly wider spacing than BeehiveChaserBot
            assert sum(tac_spreads) / len(tac_spreads) > sum(opp_spreads) / len(opp_spreads) + 3.0
            assert tac_passes > opp_passes


def test_renderer_3d_frame_and_video(tmp_path: Path) -> None:
    cfg = make_config("5v5", duration_s=1.0)
    eng = MatchEngine(mode="5v5", seed=7, duration_s=1.0, home_name="TacticalPasserBot", away_name="BeehiveChaserBot")
    res = eng.run(
        make_baseline_controller("TacticalPasserBot"),
        make_baseline_controller("BeehiveChaserBot"),
        record_frames=True,
    )
    renderer = BlueprintArenaRenderer(cfg, home_name="TacticalPasserBot", away_name="BeehiveChaserBot")
    img = renderer.render_frame(res.frames[10], banner_text="MAGNUS CURVE SHOT!")
    assert img.size == (1280, 720)
    assert img.mode == "RGB"
    arr = np.asarray(img)
    assert arr.std() > 15.0  # non-blank structured scene

    mp4 = tmp_path / "smoke.mp4"
    cs = tmp_path / "smoke_2x2.png"
    render_match_video(res, cfg, mp4, fps=30, max_seconds=0.5, contact_sheet_path=cs)
    assert mp4.exists() and mp4.stat().st_size > 5000
    assert cs.exists() and cs.stat().st_size > 5000
