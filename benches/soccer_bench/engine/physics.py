"""Deterministic 3D rigid-body soccer physics engine (dt = 1/30s).

Supports both 1v1 (24m x 16m) and 5v5 (40m x 24m) modes with:
- 3D ball physics: gravity, bounce restitution, grass drag, air drag, and Magnus spin curve
- 3D goalposts and crossbar collisions with real goal detection
- Articulated players: velocity, acceleration, stamina, facing, kick cooldown,
  tackle impulse/recovery, and 5v5 goalkeeper dive/save radius
- Full match telemetry: goals, own-goals, shots on target, possession %,
  passes completed, heatmap spread, and max curved-shot deflection
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


DT: float = 1.0 / 30.0
GRAVITY: float = 9.81

# Ball constants
BALL_RADIUS: float = 0.14
BALL_BOUNCE_RESTITUTION: float = 0.62
BALL_WALL_RESTITUTION: float = 0.74
BALL_POST_RESTITUTION: float = 0.72
BALL_AIR_DRAG: float = 0.022
BALL_GRASS_DECEL: float = 2.6
BALL_GRASS_DRAG: float = 0.065
BALL_MAGNUS_COEFF: float = 0.042
BALL_SPIN_AIR_DECAY: float = 0.35
BALL_SPIN_GRASS_DECAY: float = 2.2
MAX_KICK_SPEED: float = 22.0
MAX_KICK_ELEVATION_RAD: float = math.radians(46.0)
MAX_KICK_SPIN: float = 28.0  # rad/s

# Player constants
PLAYER_RADIUS: float = 0.42
PLAYER_HEIGHT: float = 1.78
PLAYER_MAX_SPEED: float = 7.4
PLAYER_JOG_SPEED: float = 4.9
PLAYER_TIRED_SPEED: float = 5.1
PLAYER_ACCEL: float = 20.0
PLAYER_DRAG: float = 4.2
STAMINA_DRAIN_PER_SEC: float = 0.22
STAMINA_RECOVER_PER_SEC: float = 0.16
KICK_RANGE: float = 0.92
KICK_MAX_Z: float = 1.35
KICK_COOLDOWN_S: float = 0.32
TACKLE_RANGE: float = 1.15
TACKLE_COOLDOWN_S: float = 1.5
TACKLE_IMPULSE: float = 5.2
TACKLE_STUN_S: float = 0.55
GK_DIVE_RADIUS: float = 1.75
GK_DIVE_MAX_Z: float = 2.15
GK_DIVE_DURATION_S: float = 0.42
GK_DIVE_COOLDOWN_S: float = 1.25
GK_DIVE_SPEED: float = 8.4
POST_RADIUS: float = 0.08


@dataclass(frozen=True)
class MatchConfig:
    mode: str  # "1v1" or "5v5"
    pitch_length: float
    pitch_width: float
    goal_width: float
    goal_height: float
    goal_depth: float
    players_per_team: int
    duration_s: float = 60.0
    dt: float = DT

    @property
    def half_length(self) -> float:
        return self.pitch_length * 0.5

    @property
    def half_width(self) -> float:
        return self.pitch_width * 0.5

    @property
    def half_goal_width(self) -> float:
        return self.goal_width * 0.5


def make_config(mode: str = "5v5", duration_s: float = 60.0) -> MatchConfig:
    mode_l = mode.lower().strip()
    if mode_l == "5v5":
        return MatchConfig(
            mode="5v5",
            pitch_length=40.0,
            pitch_width=24.0,
            goal_width=4.5,
            goal_height=2.2,
            goal_depth=1.8,
            players_per_team=5,
            duration_s=duration_s,
        )
    if mode_l == "1v1":
        return MatchConfig(
            mode="1v1",
            pitch_length=24.0,
            pitch_width=16.0,
            goal_width=3.2,
            goal_height=1.8,
            goal_depth=1.5,
            players_per_team=1,
            duration_s=duration_s,
        )
    raise ValueError(f"Unsupported mode: {mode!r}. Expected '1v1' or '5v5'.")


@dataclass
class Ball:
    x: float = 0.0
    y: float = 0.0
    z: float = BALL_RADIUS
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    spin: float = 0.0  # rad/s around Z axis (+ = curves left in velocity frame)
    last_touch_team: Optional[int] = None
    last_touch_player: Optional[int] = None
    # Active curved-shot tracker
    shot_team: Optional[int] = None
    shot_origin_x: float = 0.0
    shot_origin_y: float = 0.0
    shot_dir_x: float = 0.0
    shot_dir_y: float = 0.0
    shot_active: bool = False
    shot_max_deflection: float = 0.0


@dataclass
class Player:
    id: int
    team: int  # 0 = home (+x), 1 = away (-x)
    role: str  # "GK", "DEF", "MID", "FWD", "DUEL"
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    facing: float = 0.0
    stamina: float = 1.0
    kick_cd: float = 0.0
    tackle_cd: float = 0.0
    stun_timer: float = 0.0
    dive_timer: float = 0.0
    dive_cd: float = 0.0
    dive_dir_x: float = 0.0
    dive_dir_y: float = 0.0
    anim_phase: float = 0.0
    last_action: str = "idle"


@dataclass
class TeamTelemetry:
    goals: int = 0
    own_goals: int = 0
    shots_on_target: int = 0
    possession_ticks: int = 0
    possession_pct: float = 0.0
    passes_completed: int = 0
    heatmap_spread: float = 0.0
    max_curved_shot_deflection: float = 0.0
    gk_saves: int = 0
    tackles_won: int = 0
    controller_faults: int = 0


@dataclass
class MatchResult:
    mode: str
    seed: int
    home_name: str
    away_name: str
    duration_s: float
    ticks: int
    score: Tuple[int, int]
    telemetry: Tuple[TeamTelemetry, TeamTelemetry]
    events: List[Dict[str, Any]] = field(default_factory=list)
    frames: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "seed": self.seed,
            "home_name": self.home_name,
            "away_name": self.away_name,
            "duration_s": self.duration_s,
            "ticks": self.ticks,
            "score": list(self.score),
            "home_telemetry": asdict(self.telemetry[0]),
            "away_telemetry": asdict(self.telemetry[1]),
            "event_count": len(self.events),
            "events": self.events,
        }


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class MatchEngine:
    """Deterministic 3D soccer simulation engine."""

    def __init__(
        self,
        mode: str = "5v5",
        seed: int = 42,
        duration_s: float = 60.0,
        home_name: str = "Home",
        away_name: str = "Away",
    ) -> None:
        self.config = make_config(mode=mode, duration_s=duration_s)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.home_name = home_name
        self.away_name = away_name

        self.tick: int = 0
        self.time_s: float = 0.0
        self.ball = Ball()
        self.players: List[Player] = []
        self.telemetry: List[TeamTelemetry] = [TeamTelemetry(), TeamTelemetry()]
        self.events: List[Dict[str, Any]] = []
        self.goal_freeze_ticks: int = 0
        self.last_kick_info: Optional[Dict[str, Any]] = None

        # Accumulators for heatmap spread
        self._spread_sum: List[float] = [0.0, 0.0]
        self._spread_samples: int = 0
        self._pos_history_1v1: List[List[Tuple[float, float]]] = [[], []]

        self._init_players()
        self.reset_kickoff(kickoff_team=0)

    def _init_players(self) -> None:
        self.players = []
        if self.config.mode == "5v5":
            roles = ["GK", "DEF", "DEF", "MID", "FWD"]
        else:
            roles = ["DUEL"]
        pid = 0
        for team in (0, 1):
            for role in roles:
                self.players.append(Player(id=pid, team=team, role=role, x=0.0, y=0.0))
                pid += 1

    def _formation_positions(self, team: int) -> List[Tuple[float, float]]:
        hl = self.config.half_length
        hw = self.config.half_width
        sign = 1.0 if team == 0 else -1.0  # home starts on -x, away on +x
        if self.config.mode == "5v5":
            base = [
                (-hl + 1.8, 0.0),      # GK
                (-hl * 0.56, -hw * 0.42),  # DEF L
                (-hl * 0.56, hw * 0.42),   # DEF R
                (-hl * 0.28, 0.0),         # MID
                (-hl * 0.12, -1.6),        # FWD
            ]
        else:
            base = [(-hl * 0.45, 0.0)]
        return [(x * sign, y * sign) for (x, y) in base]

    def reset_kickoff(self, kickoff_team: int = 0) -> None:
        # Small deterministic micro-offset so perfectly mirrored bots still break symmetry cleanly
        jitter_y = (self.rng.random() - 0.5) * 0.04
        self.ball = Ball(x=0.0, y=jitter_y, z=BALL_RADIUS, vx=0.0, vy=0.0, vz=0.0, spin=0.0)
        self.last_kick_info = None
        for team in (0, 1):
            positions = self._formation_positions(team)
            team_players = [p for p in self.players if p.team == team]
            for p, (px, py) in zip(team_players, positions):
                p.x = px
                p.y = py
                p.vx = 0.0
                p.vy = 0.0
                p.facing = 0.0 if team == 0 else math.pi
                p.stamina = min(1.0, p.stamina + 0.35)
                p.kick_cd = 0.0
                p.tackle_cd = 0.0
                p.stun_timer = 0.0
                p.dive_timer = 0.0
                p.dive_cd = 0.0
                p.last_action = "idle"
        # Nudge kickoff striker slightly closer to center
        if self.config.mode == "5v5":
            strikers = [p for p in self.players if p.team == kickoff_team and p.role == "FWD"]
            if strikers:
                strikers[0].x = -1.3 if kickoff_team == 0 else 1.3
                strikers[0].y = 0.0

    def build_observation(self, team: int) -> Dict[str, Any]:
        """Build a mirrored observation so `team` ALWAYS attacks +x."""
        s = 1.0 if team == 0 else -1.0
        ang_shift = 0.0 if team == 0 else math.pi

        def m_player(p: Player) -> Dict[str, Any]:
            return {
                "id": p.id,
                "role": p.role,
                "x": round(p.x * s, 4),
                "y": round(p.y * s, 4),
                "vx": round(p.vx * s, 4),
                "vy": round(p.vy * s, 4),
                "facing": round(_normalize_angle(p.facing + ang_shift), 4),
                "stamina": round(p.stamina, 4),
                "kick_cd": round(p.kick_cd, 4),
                "tackle_cd": round(p.tackle_cd, 4),
                "stun_timer": round(p.stun_timer, 4),
                "dive_timer": round(p.dive_timer, 4),
            }

        teammates = [m_player(p) for p in self.players if p.team == team]
        opponents = [m_player(p) for p in self.players if p.team != team]
        return {
            "mode": self.config.mode,
            "tick": self.tick,
            "time_s": round(self.time_s, 4),
            "duration_s": self.config.duration_s,
            "dt": self.config.dt,
            "pitch": {
                "length": self.config.pitch_length,
                "width": self.config.pitch_width,
                "half_length": self.config.half_length,
                "half_width": self.config.half_width,
                "goal_width": self.config.goal_width,
                "goal_height": self.config.goal_height,
            },
            "score": {
                "self": self.telemetry[team].goals,
                "opponent": self.telemetry[1 - team].goals,
            },
            "ball": {
                "x": round(self.ball.x * s, 4),
                "y": round(self.ball.y * s, 4),
                "z": round(self.ball.z, 4),
                "vx": round(self.ball.vx * s, 4),
                "vy": round(self.ball.vy * s, 4),
                "vz": round(self.ball.vz, 4),
                "spin": round(self.ball.spin, 4),  # Z-axis rotation is invariant under 180deg Z rot
            },
            "teammates": teammates,
            "opponents": opponents,
        }

    def _sanitize_action(self, raw: Any, team: int) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        s = 1.0 if team == 0 else -1.0
        ang_shift = 0.0 if team == 0 else math.pi

        def fval(k: str, default: float = 0.0) -> float:
            v = raw.get(k, default)
            try:
                fv = float(v)
                return fv if math.isfinite(fv) else default
            except (TypeError, ValueError):
                return default

        mx = _clamp(fval("move_x", 0.0), -1.0, 1.0) * s
        my = _clamp(fval("move_y", 0.0), -1.0, 1.0) * s
        mag = math.hypot(mx, my)
        if mag > 1.0:
            mx /= mag
            my /= mag

        return {
            "move_x": mx,
            "move_y": my,
            "sprint": bool(raw.get("sprint", False)),
            "kick": bool(raw.get("kick", False)),
            "kick_power": _clamp(fval("kick_power", 0.7), 0.0, 1.0),
            "kick_azimuth": _normalize_angle(fval("kick_azimuth", 0.0) + ang_shift),
            "kick_elevation": _clamp(fval("kick_elevation", 0.12), 0.0, 1.0),
            "kick_spin": _clamp(fval("kick_spin", 0.0), -1.0, 1.0),
            "tackle": bool(raw.get("tackle", False)),
            "dive": bool(raw.get("dive", False)),
            "dive_y": _clamp(fval("dive_y", 0.0), -1.0, 1.0) * s,
        }

    def step(
        self,
        home_actions: Optional[List[Dict[str, Any]]] = None,
        away_actions: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Advance simulation by one tick (dt = 1/30s). Returns goal event if scored."""
        dt = self.config.dt
        self.tick += 1
        self.time_s = self.tick * dt

        if self.goal_freeze_ticks > 0:
            self.goal_freeze_ticks -= 1
            self._step_ball_physics(dt, allow_goal=False)
            if self.goal_freeze_ticks == 0:
                last_scorer = self.events[-1].get("scoring_team", 0) if self.events else 0
                self.reset_kickoff(kickoff_team=1 - last_scorer)
            return None

        # Map actions to players
        team_lists = [
            [p for p in self.players if p.team == 0],
            [p for p in self.players if p.team == 1],
        ]
        raw_by_team = [home_actions or [], away_actions or []]
        sanitized: Dict[int, Dict[str, Any]] = {}
        for team in (0, 1):
            for idx, p in enumerate(team_lists[team]):
                raw = raw_by_team[team][idx] if idx < len(raw_by_team[team]) else {}
                sanitized[p.id] = self._sanitize_action(raw, team)

        # 1. Update players (kinematics, stamina, cooldowns, dives)
        for p in self.players:
            act = sanitized[p.id]
            self._step_player(p, act, dt)

        # 2. Resolve player-player collisions
        self._resolve_player_collisions()

        # 3. Resolve tackles
        for p in self.players:
            act = sanitized[p.id]
            if act.get("tackle") and p.tackle_cd <= 0.0 and p.stun_timer <= 0.0 and p.dive_timer <= 0.0:
                self._execute_tackle(p)

        # 4. Resolve kicks & GK saves (order randomized deterministically by tick parity + distance)
        ordered = sorted(
            self.players,
            key=lambda pl: (math.hypot(pl.x - self.ball.x, pl.y - self.ball.y), (pl.id + self.tick) % 17),
        )
        for p in ordered:
            act = sanitized[p.id]
            if p.role == "GK" and p.dive_timer > 0.0:
                if self._try_gk_save(p):
                    continue
            if act.get("kick") and p.kick_cd <= 0.0 and p.stun_timer <= 0.0:
                self._try_kick(p, act)
            else:
                self._try_dribble_touch(p)

        # 5. Step 3D ball physics (gravity, Magnus, drag, bounce, posts/crossbar, walls, goal)
        goal_event = self._step_ball_physics(dt, allow_goal=True)

        # 6. Update telemetry (possession & heatmap spread)
        self._update_telemetry()

        return goal_event

    def _step_player(self, p: Player, act: Dict[str, Any], dt: float) -> None:
        p.kick_cd = max(0.0, p.kick_cd - dt)
        p.tackle_cd = max(0.0, p.tackle_cd - dt)
        p.stun_timer = max(0.0, p.stun_timer - dt)
        p.dive_cd = max(0.0, p.dive_cd - dt)

        # Initiate GK dive
        if p.role == "GK" and act.get("dive") and p.dive_cd <= 0.0 and p.stun_timer <= 0.0 and p.dive_timer <= 0.0:
            dy = act.get("dive_y", 0.0)
            if abs(dy) < 0.15:
                dy = 1.0 if (self.ball.y >= p.y) else -1.0
            else:
                dy = 1.0 if dy > 0 else -1.0
            p.dive_timer = GK_DIVE_DURATION_S
            p.dive_cd = GK_DIVE_COOLDOWN_S
            p.dive_dir_x = 0.0
            p.dive_dir_y = dy
            p.vx = 0.0
            p.vy = dy * GK_DIVE_SPEED
            p.last_action = "dive"

        if p.dive_timer > 0.0:
            p.dive_timer = max(0.0, p.dive_timer - dt)
            p.vx *= math.exp(-3.0 * dt)
            p.vy *= math.exp(-2.2 * dt)
            if p.dive_timer <= 0.0:
                p.stun_timer = max(p.stun_timer, 0.25)
        elif p.stun_timer > 0.0:
            p.vx *= math.exp(-5.0 * dt)
            p.vy *= math.exp(-5.0 * dt)
            p.stamina = min(1.0, p.stamina + STAMINA_RECOVER_PER_SEC * 0.5 * dt)
            p.last_action = "stunned"
        else:
            mx = act.get("move_x", 0.0)
            my = act.get("move_y", 0.0)
            move_mag = math.hypot(mx, my)
            sprinting = bool(act.get("sprint", False)) and move_mag > 0.25 and p.stamina > 0.05

            if sprinting:
                target_speed = PLAYER_TIRED_SPEED + (PLAYER_MAX_SPEED - PLAYER_TIRED_SPEED) * p.stamina
                p.stamina = max(0.0, p.stamina - STAMINA_DRAIN_PER_SEC * dt)
            else:
                target_speed = PLAYER_JOG_SPEED
                recover = STAMINA_RECOVER_PER_SEC * (1.25 if move_mag < 0.1 else 0.7)
                p.stamina = min(1.0, p.stamina + recover * dt)

            tvx = mx * target_speed
            tvy = my * target_speed
            dvx = tvx - p.vx
            dvy = tvy - p.vy
            dmag = math.hypot(dvx, dvy)
            max_dv = PLAYER_ACCEL * dt
            if dmag > max_dv and dmag > 1e-9:
                dvx = dvx / dmag * max_dv
                dvy = dvy / dmag * max_dv
            p.vx += dvx
            p.vy += dvy

            if move_mag > 0.12:
                p.facing = math.atan2(my, mx)
                p.last_action = "sprint" if sprinting else "run"
            else:
                p.vx *= math.exp(-PLAYER_DRAG * dt)
                p.vy *= math.exp(-PLAYER_DRAG * dt)
                p.last_action = "idle"

        p.x += p.vx * dt
        p.y += p.vy * dt

        speed = math.hypot(p.vx, p.vy)
        if speed > 0.35 and p.dive_timer <= 0.0:
            p.anim_phase = (p.anim_phase + speed * dt * 2.4) % (2.0 * math.pi)

        # Keep player inside pitch bounds
        hl = self.config.half_length - PLAYER_RADIUS
        hw = self.config.half_width - PLAYER_RADIUS
        if p.x < -hl:
            p.x = -hl
            p.vx = max(0.0, p.vx)
        elif p.x > hl:
            p.x = hl
            p.vx = min(0.0, p.vx)
        if p.y < -hw:
            p.y = -hw
            p.vy = max(0.0, p.vy)
        elif p.y > hw:
            p.y = hw
            p.vy = min(0.0, p.vy)

    def _resolve_player_collisions(self) -> None:
        min_dist = PLAYER_RADIUS * 2.0
        n = len(self.players)
        for i in range(n):
            pi = self.players[i]
            for j in range(i + 1, n):
                pj = self.players[j]
                dx = pj.x - pi.x
                dy = pj.y - pi.y
                dist = math.hypot(dx, dy)
                if dist < min_dist:
                    if dist < 1e-6:
                        nx, ny = 1.0, 0.0
                        overlap = min_dist * 0.5
                    else:
                        nx, ny = dx / dist, dy / dist
                        overlap = (min_dist - dist) * 0.5
                    pi.x -= nx * overlap
                    pi.y -= ny * overlap
                    pj.x += nx * overlap
                    pj.y += ny * overlap

    def _execute_tackle(self, p: Player) -> None:
        p.tackle_cd = TACKLE_COOLDOWN_S
        p.vx += math.cos(p.facing) * TACKLE_IMPULSE
        p.vy += math.sin(p.facing) * TACKLE_IMPULSE
        p.last_action = "tackle"

        # Dislodge ball if close
        db = math.hypot(self.ball.x - p.x, self.ball.y - p.y)
        hit_opp = False
        for opp in self.players:
            if opp.team == p.team:
                continue
            d = math.hypot(opp.x - p.x, opp.y - p.y)
            if d <= TACKLE_RANGE:
                opp.stun_timer = max(opp.stun_timer, TACKLE_STUN_S)
                nx = (opp.x - p.x) / max(d, 1e-5)
                ny = (opp.y - p.y) / max(d, 1e-5)
                opp.vx += nx * 3.2
                opp.vy += ny * 3.2
                hit_opp = True

        if db <= TACKLE_RANGE + 0.15 and self.ball.z <= 1.1:
            self.ball.vx = math.cos(p.facing) * 8.5 + p.vx * 0.3
            self.ball.vy = math.sin(p.facing) * 8.5 + p.vy * 0.3
            self.ball.vz = max(self.ball.vz, 1.2)
            self.ball.spin *= 0.3
            self._register_ball_touch(p, is_kick=False)
            if hit_opp:
                self.telemetry[p.team].tackles_won += 1
                self.events.append({
                    "tick": self.tick,
                    "time_s": round(self.time_s, 2),
                    "type": "tackle",
                    "team": p.team,
                    "player_id": p.id,
                })

    def _try_gk_save(self, gk: Player) -> bool:
        d = math.hypot(self.ball.x - gk.x, self.ball.y - gk.y)
        if d <= GK_DIVE_RADIUS and self.ball.z <= GK_DIVE_MAX_Z:
            # Check if ball is moving toward GK's own goal
            toward_own = (self.ball.vx < -1.5) if gk.team == 0 else (self.ball.vx > 1.5)
            clear_dir = 1.0 if gk.team == 0 else -1.0
            self.ball.vx = clear_dir * max(7.5, abs(self.ball.vx) * 0.55)
            self.ball.vy = self.ball.vy * 0.5 + gk.dive_dir_y * 4.5
            self.ball.vz = max(2.2, abs(self.ball.vz) * 0.4)
            self.ball.spin = 0.0
            self.ball.shot_active = False
            self._register_ball_touch(gk, is_kick=False)
            if toward_own:
                self.telemetry[gk.team].gk_saves += 1
                self.events.append({
                    "tick": self.tick,
                    "time_s": round(self.time_s, 2),
                    "type": "save",
                    "team": gk.team,
                    "player_id": gk.id,
                })
            return True
        return False

    def _try_kick(self, p: Player, act: Dict[str, Any]) -> None:
        d = math.hypot(self.ball.x - p.x, self.ball.y - p.y)
        if d > KICK_RANGE or self.ball.z > KICK_MAX_Z:
            return

        power = act["kick_power"]
        az = act["kick_azimuth"]
        elev = act["kick_elevation"] * MAX_KICK_ELEVATION_RAD
        spin_norm = act["kick_spin"]

        speed = (4.5 + power * (MAX_KICK_SPEED - 4.5)) * (0.85 + 0.15 * p.stamina)
        horiz = speed * math.cos(elev)
        self.ball.vx = horiz * math.cos(az) + p.vx * 0.18
        self.ball.vy = horiz * math.sin(az) + p.vy * 0.18
        self.ball.vz = speed * math.sin(elev)
        self.ball.spin = spin_norm * MAX_KICK_SPIN

        # Push ball slightly outside player collision radius so it doesn't immediately re-collide
        self.ball.x = p.x + math.cos(az) * (PLAYER_RADIUS + BALL_RADIUS + 0.06)
        self.ball.y = p.y + math.sin(az) * (PLAYER_RADIUS + BALL_RADIUS + 0.06)
        self.ball.z = max(self.ball.z, BALL_RADIUS + 0.02)

        p.facing = az
        p.kick_cd = KICK_COOLDOWN_S
        p.last_action = "kick"

        # Register touch / pass completion before starting new kick
        self._register_ball_touch(p, is_kick=True)

        # Start curved-shot deflection tracker
        vmag = math.hypot(self.ball.vx, self.ball.vy)
        if vmag > 3.0 and abs(self.ball.spin) > 0.5:
            self.ball.shot_team = p.team
            self.ball.shot_origin_x = self.ball.x
            self.ball.shot_origin_y = self.ball.y
            self.ball.shot_dir_x = self.ball.vx / vmag
            self.ball.shot_dir_y = self.ball.vy / vmag
            self.ball.shot_active = True
            self.ball.shot_max_deflection = 0.0
        else:
            self.ball.shot_active = False

        # Detect shot on target
        if self._is_shot_on_target(p.team):
            self.telemetry[p.team].shots_on_target += 1
            self.events.append({
                "tick": self.tick,
                "time_s": round(self.time_s, 2),
                "type": "shot",
                "team": p.team,
                "player_id": p.id,
                "spin": round(self.ball.spin, 2),
            })

    def _is_shot_on_target(self, team: int) -> bool:
        target_x = self.config.half_length if team == 0 else -self.config.half_length
        dx = target_x - self.ball.x
        if (team == 0 and self.ball.vx <= 3.5) or (team == 1 and self.ball.vx >= -3.5):
            return False
        t = dx / self.ball.vx
        if t <= 0.0 or t > 3.5:
            return False
        pred_y = self.ball.y + self.ball.vy * t
        pred_z = self.ball.z + self.ball.vz * t - 0.5 * GRAVITY * t * t
        return abs(pred_y) <= self.config.half_goal_width * 1.05 and -0.4 <= pred_z <= self.config.goal_height * 1.15

    def _try_dribble_touch(self, p: Player) -> None:
        if p.stun_timer > 0.0:
            return
        d = math.hypot(self.ball.x - p.x, self.ball.y - p.y)
        touch_r = PLAYER_RADIUS + BALL_RADIUS + 0.04
        if d < touch_r and self.ball.z <= 0.95:
            if d < 1e-6:
                nx, ny = math.cos(p.facing), math.sin(p.facing)
            else:
                nx, ny = (self.ball.x - p.x) / d, (self.ball.y - p.y) / d
            self.ball.x = p.x + nx * (touch_r + 0.01)
            self.ball.y = p.y + ny * (touch_r + 0.01)
            # Blend ball velocity with player velocity for crisp dribbling
            self.ball.vx = p.vx * 1.12 + nx * 1.4
            self.ball.vy = p.vy * 1.12 + ny * 1.4
            self.ball.spin *= 0.65
            self.ball.shot_active = False
            self._register_ball_touch(p, is_kick=False)

    def _register_ball_touch(self, p: Player, is_kick: bool) -> None:
        # Check pass completion: previous kick was by a different teammate, distance >= 2.5m
        if self.last_kick_info is not None:
            prev_team = self.last_kick_info["team"]
            prev_pid = self.last_kick_info["player_id"]
            if prev_team == p.team and prev_pid != p.id:
                dist = math.hypot(p.x - self.last_kick_info["x"], p.y - self.last_kick_info["y"])
                if dist >= 2.5:
                    self.telemetry[p.team].passes_completed += 1
                    self.events.append({
                        "tick": self.tick,
                        "time_s": round(self.time_s, 2),
                        "type": "pass",
                        "team": p.team,
                        "from_id": prev_pid,
                        "to_id": p.id,
                        "distance_m": round(dist, 2),
                    })
            self.last_kick_info = None

        self.ball.last_touch_team = p.team
        self.ball.last_touch_player = p.id
        if is_kick:
            self.last_kick_info = {
                "team": p.team,
                "player_id": p.id,
                "x": p.x,
                "y": p.y,
            }

    def _step_ball_physics(self, dt: float, allow_goal: bool = True) -> Optional[Dict[str, Any]]:
        b = self.ball
        # Sub-step ball 4x per tick for crisp post/crossbar/ground collisions
        substeps = 4
        sdt = dt / substeps
        goal_event: Optional[Dict[str, Any]] = None

        for _ in range(substeps):
            speed = math.sqrt(b.vx * b.vx + b.vy * b.vy + b.vz * b.vz)
            # Air drag
            if speed > 1e-6:
                drag = BALL_AIR_DRAG * speed
                b.vx -= drag * b.vx * sdt
                b.vy -= drag * b.vy * sdt
                b.vz -= drag * b.vz * sdt

            # Magnus force: omega = (0, 0, spin) -> omega x v = (-spin * vy, +spin * vx, 0)
            if abs(b.spin) > 1e-4:
                ax_m = -BALL_MAGNUS_COEFF * b.spin * b.vy
                ay_m = BALL_MAGNUS_COEFF * b.spin * b.vx
                b.vx += ax_m * sdt
                b.vy += ay_m * sdt
                b.spin *= math.exp(-BALL_SPIN_AIR_DECAY * sdt)

            # Gravity
            b.vz -= GRAVITY * sdt

            # Integrate position
            b.x += b.vx * sdt
            b.y += b.vy * sdt
            b.z += b.vz * sdt

            # Ground bounce & rolling friction
            if b.z <= BALL_RADIUS:
                b.z = BALL_RADIUS
                if b.vz < -0.45:
                    b.vz = -b.vz * BALL_BOUNCE_RESTITUTION
                else:
                    b.vz = 0.0
                    hspeed = math.hypot(b.vx, b.vy)
                    if hspeed > 1e-5:
                        decel = (BALL_GRASS_DECEL + BALL_GRASS_DRAG * hspeed) * sdt
                        new_hspeed = max(0.0, hspeed - decel)
                        scale = new_hspeed / hspeed
                        b.vx *= scale
                        b.vy *= scale
                    b.spin *= math.exp(-BALL_SPIN_GRASS_DECAY * sdt)

            # Track curved-shot lateral deflection
            if b.shot_active and b.shot_team is not None:
                rx = b.x - b.shot_origin_x
                ry = b.y - b.shot_origin_y
                # Perpendicular distance from initial launch ray
                perp = abs(rx * (-b.shot_dir_y) + ry * b.shot_dir_x)
                if perp > b.shot_max_deflection:
                    b.shot_max_deflection = perp
                    if perp > self.telemetry[b.shot_team].max_curved_shot_deflection:
                        self.telemetry[b.shot_team].max_curved_shot_deflection = perp

            # 3D Goalpost & Crossbar collisions
            self._collide_goal_frame()

            # Sideline wall collisions (y = ±half_width)
            hw = self.config.half_width - BALL_RADIUS
            if b.y < -hw:
                b.y = -hw
                b.vy = abs(b.vy) * BALL_WALL_RESTITUTION
                b.shot_active = False
            elif b.y > hw:
                b.y = hw
                b.vy = -abs(b.vy) * BALL_WALL_RESTITUTION
                b.shot_active = False

            # Endline & goal mouth
            hl = self.config.half_length
            hgw = self.config.half_goal_width
            gh = self.config.goal_height
            gd = self.config.goal_depth

            in_mouth = (abs(b.y) < hgw - BALL_RADIUS * 0.4) and (b.z < gh - BALL_RADIUS * 0.4)

            if b.x > hl - BALL_RADIUS:
                if in_mouth:
                    # Inside right goal (Home scores!)
                    if allow_goal and b.x > hl + BALL_RADIUS * 0.5 and goal_event is None:
                        goal_event = self._record_goal(scoring_team=0)
                    # Back & side nets
                    if b.x > hl + gd - BALL_RADIUS:
                        b.x = hl + gd - BALL_RADIUS
                        b.vx = -abs(b.vx) * 0.25
                    if abs(b.y) > hgw - BALL_RADIUS:
                        b.y = math.copysign(hgw - BALL_RADIUS, b.y)
                        b.vy *= -0.3
                    if b.z > gh - BALL_RADIUS:
                        b.z = gh - BALL_RADIUS
                        b.vz = -abs(b.vz) * 0.3
                else:
                    b.x = hl - BALL_RADIUS
                    b.vx = -abs(b.vx) * BALL_WALL_RESTITUTION
                    b.shot_active = False
            elif b.x < -(hl - BALL_RADIUS):
                if in_mouth:
                    # Inside left goal (Away scores!)
                    if allow_goal and b.x < -(hl + BALL_RADIUS * 0.5) and goal_event is None:
                        goal_event = self._record_goal(scoring_team=1)
                    if b.x < -(hl + gd - BALL_RADIUS):
                        b.x = -(hl + gd - BALL_RADIUS)
                        b.vx = abs(b.vx) * 0.25
                    if abs(b.y) > hgw - BALL_RADIUS:
                        b.y = math.copysign(hgw - BALL_RADIUS, b.y)
                        b.vy *= -0.3
                    if b.z > gh - BALL_RADIUS:
                        b.z = gh - BALL_RADIUS
                        b.vz = -abs(b.vz) * 0.3
                else:
                    b.x = -(hl - BALL_RADIUS)
                    b.vx = abs(b.vx) * BALL_WALL_RESTITUTION
                    b.shot_active = False

        return goal_event

    def _collide_goal_frame(self) -> None:
        """Exact 3D capsule collisions with both vertical goalposts and horizontal crossbar."""
        b = self.ball
        hl = self.config.half_length
        hgw = self.config.half_goal_width
        gh = self.config.goal_height
        min_r = BALL_RADIUS + POST_RADIUS

        for gx in (-hl, hl):
            # Vertical posts at (gx, ±hgw, z in [0, gh])
            for gy in (-hgw, hgw):
                cz = _clamp(b.z, 0.0, gh)
                dx = b.x - gx
                dy = b.y - gy
                dz = b.z - cz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < min_r and dist > 1e-7:
                    nx, ny, nz = dx / dist, dy / dist, dz / dist
                    b.x = gx + nx * min_r
                    b.y = gy + ny * min_r
                    b.z = max(BALL_RADIUS, cz + nz * min_r)
                    vn = b.vx * nx + b.vy * ny + b.vz * nz
                    if vn < 0.0:
                        b.vx -= (1.0 + BALL_POST_RESTITUTION) * vn * nx
                        b.vy -= (1.0 + BALL_POST_RESTITUTION) * vn * ny
                        b.vz -= (1.0 + BALL_POST_RESTITUTION) * vn * nz
                        b.shot_active = False
                        self.events.append({
                            "tick": self.tick,
                            "time_s": round(self.time_s, 2),
                            "type": "post",
                            "x": round(gx, 2),
                            "y": round(gy, 2),
                        })

            # Horizontal crossbar at (gx, y in [-hgw, hgw], z = gh)
            cy = _clamp(b.y, -hgw, hgw)
            dx = b.x - gx
            dy = b.y - cy
            dz = b.z - gh
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < min_r and dist > 1e-7:
                nx, ny, nz = dx / dist, dy / dist, dz / dist
                b.x = gx + nx * min_r
                b.y = cy + ny * min_r
                b.z = max(BALL_RADIUS, gh + nz * min_r)
                vn = b.vx * nx + b.vy * ny + b.vz * nz
                if vn < 0.0:
                    b.vx -= (1.0 + BALL_POST_RESTITUTION) * vn * nx
                    b.vy -= (1.0 + BALL_POST_RESTITUTION) * vn * ny
                    b.vz -= (1.0 + BALL_POST_RESTITUTION) * vn * nz
                    b.shot_active = False
                    self.events.append({
                        "tick": self.tick,
                        "time_s": round(self.time_s, 2),
                        "type": "crossbar",
                        "x": round(gx, 2),
                        "y": round(cy, 2),
                    })

    def _record_goal(self, scoring_team: int) -> Dict[str, Any]:
        self.telemetry[scoring_team].goals += 1
        is_own_goal = (
            self.ball.last_touch_team is not None
            and self.ball.last_touch_team != scoring_team
        )
        if is_own_goal:
            self.telemetry[1 - scoring_team].own_goals += 1
        evt = {
            "tick": self.tick,
            "time_s": round(self.time_s, 2),
            "type": "own_goal" if is_own_goal else "goal",
            "scoring_team": scoring_team,
            "scorer_id": self.ball.last_touch_player,
            "score": [self.telemetry[0].goals, self.telemetry[1].goals],
        }
        self.events.append(evt)
        self.goal_freeze_ticks = 36  # 1.2s goal celebration before kickoff
        return evt

    def _update_telemetry(self) -> None:
        # Possession: team with closest player within 4.0m of ball, else last_touch_team
        closest_p = min(self.players, key=lambda p: math.hypot(p.x - self.ball.x, p.y - self.ball.y))
        if math.hypot(closest_p.x - self.ball.x, closest_p.y - self.ball.y) <= 4.0:
            self.telemetry[closest_p.team].possession_ticks += 1
        elif self.ball.last_touch_team is not None:
            self.telemetry[self.ball.last_touch_team].possession_ticks += 1

        # Heatmap spread: every 5 ticks
        if self.tick % 5 == 0:
            self._spread_samples += 1
            for team in (0, 1):
                outfield = [p for p in self.players if p.team == team and p.role != "GK"]
                if len(outfield) >= 2:
                    total_d = 0.0
                    pairs = 0
                    for i in range(len(outfield)):
                        for j in range(i + 1, len(outfield)):
                            total_d += math.hypot(
                                outfield[i].x - outfield[j].x,
                                outfield[i].y - outfield[j].y,
                            )
                            pairs += 1
                    self._spread_sum[team] += total_d / max(pairs, 1)
                elif len(outfield) == 1:
                    self._pos_history_1v1[team].append((outfield[0].x, outfield[0].y))

    def finalize_telemetry(self) -> None:
        total_poss = self.telemetry[0].possession_ticks + self.telemetry[1].possession_ticks
        for team in (0, 1):
            if total_poss > 0:
                self.telemetry[team].possession_pct = round(
                    100.0 * self.telemetry[team].possession_ticks / total_poss, 2
                )
            if self.config.mode == "5v5" and self._spread_samples > 0:
                self.telemetry[team].heatmap_spread = round(
                    self._spread_sum[team] / self._spread_samples, 3
                )
            elif self.config.mode == "1v1" and self._pos_history_1v1[team]:
                pts = self._pos_history_1v1[team]
                mx = sum(x for x, _ in pts) / len(pts)
                my = sum(y for _, y in pts) / len(pts)
                var = sum((x - mx) ** 2 + (y - my) ** 2 for x, y in pts) / len(pts)
                self.telemetry[team].heatmap_spread = round(math.sqrt(var), 3)
            self.telemetry[team].max_curved_shot_deflection = round(
                self.telemetry[team].max_curved_shot_deflection, 3
            )

    def snapshot_frame(self) -> Dict[str, Any]:
        return {
            "tick": self.tick,
            "time_s": round(self.time_s, 3),
            "score": [self.telemetry[0].goals, self.telemetry[1].goals],
            "goal_freeze": self.goal_freeze_ticks > 0,
            "ball": {
                "x": self.ball.x,
                "y": self.ball.y,
                "z": self.ball.z,
                "vx": self.ball.vx,
                "vy": self.ball.vy,
                "vz": self.ball.vz,
                "spin": self.ball.spin,
            },
            "players": [
                {
                    "id": p.id,
                    "team": p.team,
                    "role": p.role,
                    "x": p.x,
                    "y": p.y,
                    "vx": p.vx,
                    "vy": p.vy,
                    "facing": p.facing,
                    "stamina": p.stamina,
                    "kick_cd": p.kick_cd,
                    "dive_timer": p.dive_timer,
                    "dive_dir_y": p.dive_dir_y,
                    "stun_timer": p.stun_timer,
                    "anim_phase": p.anim_phase,
                    "last_action": p.last_action,
                }
                for p in self.players
            ],
            "telemetry": {
                "poss": [self.telemetry[0].possession_ticks, self.telemetry[1].possession_ticks],
                "shots": [self.telemetry[0].shots_on_target, self.telemetry[1].shots_on_target],
                "passes": [self.telemetry[0].passes_completed, self.telemetry[1].passes_completed],
                "curve": [
                    round(self.telemetry[0].max_curved_shot_deflection, 2),
                    round(self.telemetry[1].max_curved_shot_deflection, 2),
                ],
                "saves": [self.telemetry[0].gk_saves, self.telemetry[1].gk_saves],
            },
        }

    def run(
        self,
        home_controller: Callable[[Dict[str, Any]], List[Dict[str, Any]]],
        away_controller: Callable[[Dict[str, Any]], List[Dict[str, Any]]],
        record_frames: bool = False,
    ) -> MatchResult:
        total_ticks = int(round(self.config.duration_s / self.config.dt))
        frames: List[Dict[str, Any]] = []
        if record_frames:
            frames.append(self.snapshot_frame())

        for _ in range(total_ticks):
            obs_home = self.build_observation(0)
            obs_away = self.build_observation(1)

            try:
                act_home = home_controller(obs_home)
            except Exception:
                self.telemetry[0].controller_faults += 1
                act_home = []

            try:
                act_away = away_controller(obs_away)
            except Exception:
                self.telemetry[1].controller_faults += 1
                act_away = []

            self.step(act_home, act_away)
            if record_frames:
                frames.append(self.snapshot_frame())

        self.finalize_telemetry()
        return MatchResult(
            mode=self.config.mode,
            seed=self.seed,
            home_name=self.home_name,
            away_name=self.away_name,
            duration_s=self.config.duration_s,
            ticks=self.tick,
            score=(self.telemetry[0].goals, self.telemetry[1].goals),
            telemetry=(self.telemetry[0], self.telemetry[1]),
            events=list(self.events),
            frames=frames,
        )
