"""Baseline pure-Python controllers for SOCCER-BENCH v1 validation.

All three baselines are self-contained pure-Python source strings that pass the
strict sandbox validator (only `math` imported, deterministic, zero side effects):
- RandomBot: deterministic pseudo-random movement & occasional kicks
- BeehiveChaserBot: all players chase the ball blindly and boot toward goal
- TacticalPasserBot: disciplined GK + spaced defense/midfield/attack + passing + curved Magnus shots
"""

from __future__ import annotations

from typing import Dict

from .sandbox import SandboxedController


RANDOM_BOT_SOURCE = '''
import math

def decide(obs):
    tick = obs["tick"]
    ball = obs["ball"]
    teammates = obs["teammates"]
    actions = []
    for idx, p in enumerate(teammates):
        # Deterministic pure-math hash for pseudo-random motion
        h = math.sin((tick // 8 + 1) * 12.9898 + (idx + 1) * 78.233) * 43758.5453
        frac = h - math.floor(h)
        ang = frac * 2.0 * math.pi
        h2 = math.sin((tick + 3) * 39.346 + (idx + 7) * 11.135) * 24634.6345
        frac2 = h2 - math.floor(h2)
        dist = math.hypot(ball["x"] - p["x"], ball["y"] - p["y"])
        kick = dist < 0.9 and frac2 > 0.45
        actions.append({
            "move_x": math.cos(ang),
            "move_y": math.sin(ang),
            "sprint": frac2 > 0.7,
            "kick": kick,
            "kick_power": 0.55 + 0.35 * frac2,
            "kick_azimuth": (frac - 0.5) * 2.0 * math.pi,
            "kick_elevation": 0.15 * frac,
            "kick_spin": (frac2 - 0.5) * 1.4,
            "tackle": False,
            "dive": False,
        })
    return actions
'''


BEEHIVE_CHASER_SOURCE = '''
import math

def decide(obs):
    ball = obs["ball"]
    pitch = obs["pitch"]
    hl = pitch["half_length"]
    teammates = obs["teammates"]
    actions = []
    for p in teammates:
        dx = ball["x"] - p["x"]
        dy = ball["y"] - p["y"]
        dist = math.hypot(dx, dy)
        if dist > 1e-4:
            mx = dx / dist
            my = dy / dist
        else:
            mx, my = 1.0, 0.0
        # Blindly boot straight at center of opponent goal
        gx = hl - p["x"]
        gy = -p["y"]
        goal_ang = math.atan2(gy, gx)
        actions.append({
            "move_x": mx,
            "move_y": my,
            "sprint": True,
            "kick": dist < 0.90,
            "kick_power": 0.85,
            "kick_azimuth": goal_ang,
            "kick_elevation": 0.12,
            "kick_spin": 0.0,
            "tackle": False,
            "dive": False,
        })
    return actions
'''


TACTICAL_PASSER_SOURCE = '''
import math

def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def _move_toward(px, py, tx, ty, slow_radius=1.2):
    dx = tx - px
    dy = ty - py
    d = math.hypot(dx, dy)
    if d < 0.15:
        return 0.0, 0.0, d
    scale = min(1.0, d / slow_radius)
    return (dx / d) * scale, (dy / d) * scale, d

def _lane_clear(ax, ay, bx, by, opponents, margin=2.0):
    vx = bx - ax
    vy = by - ay
    seg_len2 = vx * vx + vy * vy
    if seg_len2 < 1e-5:
        return True
    for opp in opponents:
        t = ((opp["x"] - ax) * vx + (opp["y"] - ay) * vy) / seg_len2
        if 0.08 < t < 0.95:
            cx = ax + t * vx
            cy = ay + t * vy
            if math.hypot(opp["x"] - cx, opp["y"] - cy) < margin:
                return False
    return True

def _choose_curved_shot(p, hl, hgw, opponents):
    # Find opponent closest to their goal (likely GK or defender)
    opp_gk = None
    best_x = -1e9
    for o in opponents:
        if o["x"] > best_x:
            best_x = o["x"]
            opp_gk = o
    # Aim at the open corner away from the keeper/defender
    if opp_gk is not None and opp_gk["x"] > hl - 8.0:
        corner_y = (hgw - 0.55) if opp_gk["y"] <= 0.0 else -(hgw - 0.55)
    else:
        corner_y = (hgw - 0.6) if p["y"] >= 0.0 else -(hgw - 0.6)
    # Apply Magnus spin to bend the ball around the keeper into the far corner
    spin = -0.82 if corner_y > 0.0 else 0.82
    # Compensate aim slightly outward so the Magnus curve brings it cleanly inside the post
    aim_y = corner_y + (0.65 if corner_y > 0.0 else -0.65)
    az = math.atan2(aim_y - p["y"], (hl + 0.5) - p["x"])
    dist = math.hypot(hl - p["x"], corner_y - p["y"])
    power = _clamp(0.72 + dist / 45.0, 0.74, 1.0)
    elev = _clamp(0.14 + dist / 90.0, 0.14, 0.28)
    return az, power, elev, spin

def decide(obs):
    mode = obs["mode"]
    ball = obs["ball"]
    pitch = obs["pitch"]
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    hgw = pitch["goal_width"] * 0.5
    teammates = obs["teammates"]
    opponents = obs["opponents"]

    bx = ball["x"]
    by = ball["y"]
    bvx = ball["vx"]
    bvy = ball["vy"]
    # Short-horizon ball prediction
    pbx = _clamp(bx + bvx * 0.22, -hl + 0.6, hl - 0.6)
    pby = _clamp(by + bvy * 0.22, -hw + 0.6, hw - 0.6)

    if mode == "1v1":
        p = teammates[0]
        opp = opponents[0]
        dist_ball = math.hypot(bx - p["x"], by - p["y"])
        opp_dist_ball = math.hypot(bx - opp["x"], by - opp["y"])
        dist_opp = math.hypot(opp["x"] - p["x"], opp["y"] - p["y"])

        # 1. If we are wrong-side of ball (ahead of ball), sprint back to goal-side immediately
        if p["x"] > bx + 0.20:
            tx = _clamp(bx - 1.35, -hl + 0.9, hl - 1.0)
            ty = _clamp(by * 0.80, -hw + 0.8, hw - 0.8)
            mx, my, _ = _move_toward(p["x"], p["y"], tx, ty, slow_radius=0.2)
            tackle = (dist_opp < 1.12 and opp_dist_ball < 1.25 and p["tackle_cd"] <= 0.0)
            return [{
                "move_x": mx,
                "move_y": my,
                "sprint": True,
                "kick": False,
                "tackle": tackle,
                "dive": False,
            }]

        # 2. If opponent is about to shoot from midfield/our half, block the shot lane first!
        if opp_dist_ball < 1.35 and dist_ball > 1.05 and bx < 4.5:
            # Stand directly on the segment from ball to our goal center (-hl, 0)
            gdx = (-hl) - bx
            gdy = 0.0 - by
            gd = max(0.1, math.hypot(gdx, gdy))
            tx = _clamp(bx + (gdx / gd) * 1.15, -hl + 1.0, hl - 1.0)
            ty = _clamp(by + (gdy / gd) * 1.15, -hw + 0.8, hw - 0.8)
            mx, my, _ = _move_toward(p["x"], p["y"], tx, ty, slow_radius=0.2)
            return [{
                "move_x": mx,
                "move_y": my,
                "sprint": True,
                "kick": False,
                "tackle": False,
                "dive": False,
            }]

        # 3. Attack the ball directly and finish cleanly
        mx, my, _ = _move_toward(p["x"], p["y"], pbx, pby, slow_radius=0.15)
        kick = False
        az = 0.0
        power = 0.95
        elev = 0.10
        spin = 0.0
        if dist_ball < 0.90:
            kick = True
            # Check if opponent is directly blocking the center lane to goal
            opp_blocking = (opp["x"] > p["x"] + 0.2) and (abs(opp["y"] - p["y"]) < 1.1)
            if opp_blocking:
                # Bend a curved shot around the opponent into the open side of the goal
                side = 1.0 if opp["y"] <= p["y"] else -1.0
                target_y = side * (hgw * 0.58)
                aim_y = target_y + side * 0.35
                spin = -0.45 * side
                az = math.atan2(aim_y - p["y"], hl - p["x"])
                power = 0.95
                elev = 0.14
            else:
                # Clean high-percentage shot inside the far corner with subtle Magnus curve
                side = 1.0 if opp["y"] <= 0.0 else -1.0
                target_y = side * (hgw * 0.42)
                spin = -0.22 * side
                az = math.atan2(target_y - p["y"], hl - p["x"])
                power = 0.96
                elev = 0.10

        tackle = (opp_dist_ball < 1.10 and dist_opp < 1.10 and p["tackle_cd"] <= 0.0 and not kick)
        return [{
            "move_x": mx,
            "move_y": my,
            "sprint": True,
            "kick": kick,
            "kick_power": power,
            "kick_azimuth": az,
            "kick_elevation": elev,
            "kick_spin": spin,
            "tackle": tackle,
            "dive": False,
        }]

    # 5v5 Tactical Formation
    # Pick closest outfield player to press the ball
    outfield_indices = [i for i, p in enumerate(teammates) if p["role"] != "GK"]
    chaser_idx = min(
        outfield_indices,
        key=lambda i: math.hypot(pbx - teammates[i]["x"], pby - teammates[i]["y"]),
    )

    def_count = 0
    actions = []
    for i, p in enumerate(teammates):
        role = p["role"]
        dist_ball = math.hypot(bx - p["x"], by - p["y"])

        if role == "GK":
            gk_x = -hl + 1.55
            # Track ball Y inside goal mouth
            gk_y = _clamp(by * 0.55, -(hgw - 0.35), hgw - 0.35)
            # Check for incoming shot
            dive = False
            dive_y = 0.0
            if bvx < -4.2 and bx < -hl + 13.0:
                t_reach = (gk_x - bx) / bvx
                if 0.0 < t_reach < 1.1:
                    pred_y = by + bvy * t_reach
                    gk_y = _clamp(pred_y, -(hgw - 0.25), hgw - 0.25)
                    if abs(pred_y - p["y"]) > 0.65 and abs(pred_y) <= hgw + 0.5 and t_reach < 0.45:
                        dive = True
                        dive_y = 1.0 if pred_y > p["y"] else -1.0

            # If ball is loose right in front of GK, step up and clear to a forward teammate
            kick = False
            az = 0.0
            power = 0.85
            elev = 0.22
            spin = 0.0
            if dist_ball < 0.90:
                kick = True
                # Prefer passing to an open midfielder or forward
                best_tm = max(
                    [tm for tm in teammates if tm["role"] != "GK"],
                    key=lambda tm: tm["x"] + (4.0 if _lane_clear(p["x"], p["y"], tm["x"], tm["y"], opponents, 1.8) else 0.0),
                )
                az = math.atan2(best_tm["y"] - p["y"], best_tm["x"] - p["x"])
                power = _clamp(math.hypot(best_tm["x"] - p["x"], best_tm["y"] - p["y"]) / 24.0, 0.45, 0.92)
                elev = 0.16
            elif dist_ball < 4.5 and bx < -hl + 5.5 and bvx > -2.5:
                mx, my, _ = _move_toward(p["x"], p["y"], pbx, pby, slow_radius=0.6)
                actions.append({
                    "move_x": mx, "move_y": my, "sprint": True,
                    "kick": False, "tackle": False, "dive": False,
                })
                continue

            mx, my, _ = _move_toward(p["x"], p["y"], gk_x, gk_y, slow_radius=0.6)
            actions.append({
                "move_x": mx,
                "move_y": my,
                "sprint": abs(gk_y - p["y"]) > 0.8,
                "kick": kick,
                "kick_power": power,
                "kick_azimuth": az,
                "kick_elevation": elev,
                "kick_spin": spin,
                "tackle": False,
                "dive": dive,
                "dive_y": dive_y,
            })
            continue

        # Track left vs right defender slot
        def_side = -1.0
        if role == "DEF":
            def_side = -1.0 if def_count == 0 else 1.0
            def_count += 1

        if i == chaser_idx:
            # Active ball carrier / presser
            approach_x = pbx - (0.35 if dist_ball > 1.2 and pbx > -hl + 3.0 else 0.0)
            mx, my, _ = _move_toward(p["x"], p["y"], approach_x, pby, slow_radius=0.6)

            kick = False
            az = 0.0
            power = 0.75
            elev = 0.10
            spin = 0.0
            tackle = False

            if dist_ball < 0.90:
                dist_goal = math.hypot(hl - p["x"], -p["y"])
                # 1. Shoot with Magnus curve if in good scoring zone
                if dist_goal < 16.0 and p["x"] > 2.0:
                    kick = True
                    az, power, elev, spin = _choose_curved_shot(p, hl, hgw, opponents)
                else:
                    # 2. Evaluate open forward teammates for a crisp tactical pass
                    best_target = None
                    best_score = -1e9
                    for j, tm in enumerate(teammates):
                        if j == i or tm["role"] == "GK":
                            continue
                        dx_tm = tm["x"] - p["x"]
                        d_tm = math.hypot(dx_tm, tm["y"] - p["y"])
                        if dx_tm > 2.5 and 4.0 <= d_tm <= 22.0:
                            clear = _lane_clear(p["x"], p["y"], tm["x"], tm["y"], opponents, margin=1.9)
                            opp_near_tm = min(
                                (math.hypot(o["x"] - tm["x"], o["y"] - tm["y"]) for o in opponents),
                                default=10.0,
                            )
                            score = dx_tm * 1.4 + opp_near_tm * 1.2 + (6.0 if clear else -8.0)
                            if score > best_score:
                                best_score = score
                                best_target = tm

                    if best_target is not None and best_score > 4.0:
                        kick = True
                        # Lead the pass slightly ahead of the teammate
                        tx = _clamp(best_target["x"] + best_target["vx"] * 0.35 + 1.0, -hl + 1.5, hl - 1.5)
                        ty = _clamp(best_target["y"] + best_target["vy"] * 0.35, -hw + 1.2, hw - 1.2)
                        d_pass = math.hypot(tx - p["x"], ty - p["y"])
                        az = math.atan2(ty - p["y"], tx - p["x"])
                        power = _clamp(0.28 + d_pass / 26.0, 0.35, 0.85)
                        elev = 0.05
                        spin = 0.12 if ty > p["y"] else -0.12
                    elif p["x"] < -hl + 8.5:
                        # Clear danger upfield toward flanks
                        kick = True
                        clear_y = 6.0 if p["y"] >= 0.0 else -6.0
                        az = math.atan2(clear_y - p["y"], (p["x"] + 15.0) - p["x"])
                        power = 0.88
                        elev = 0.24
                        spin = 0.0
                    else:
                        # Advance ball with controlled progressive knock-on
                        nearest_opp = min(
                            opponents,
                            key=lambda o: math.hypot(o["x"] - p["x"], o["y"] - p["y"]),
                        )
                        if math.hypot(nearest_opp["x"] - p["x"], nearest_opp["y"] - p["y"]) < 2.6:
                            kick = True
                            dodge_y = 3.2 if nearest_opp["y"] <= p["y"] else -3.2
                            az = math.atan2(dodge_y, 6.0)
                            power = 0.45
                            elev = 0.04
                            spin = 0.0
            else:
                # Tactical tackle if an opponent controls the ball right next to us
                nearest_opp = min(
                    opponents,
                    key=lambda o: math.hypot(o["x"] - p["x"], o["y"] - p["y"]),
                )
                d_opp = math.hypot(nearest_opp["x"] - p["x"], nearest_opp["y"] - p["y"])
                d_opp_ball = math.hypot(nearest_opp["x"] - bx, nearest_opp["y"] - by)
                if d_opp < 1.12 and d_opp_ball < 1.35 and p["tackle_cd"] <= 0.0:
                    tackle = True

            actions.append({
                "move_x": mx,
                "move_y": my,
                "sprint": dist_ball > 1.4 and p["stamina"] > 0.18,
                "kick": kick,
                "kick_power": power,
                "kick_azimuth": az,
                "kick_elevation": elev,
                "kick_spin": spin,
                "tackle": tackle,
                "dive": False,
            })
        else:
            # Off-ball tactical positioning (maintains wide passing triangles & defense!)
            if role == "DEF":
                anchor_x = _clamp(bx - 9.5, -hl + 5.5, 4.5)
                anchor_y = _clamp(def_side * (hw * 0.56) + by * 0.22, -hw + 2.2, hw - 2.2)
            elif role == "MID":
                anchor_x = _clamp(bx - 1.0, -9.0, 10.5)
                anchor_y = _clamp(-by * 0.45, -hw * 0.52, hw * 0.52)
            else:  # FWD
                anchor_x = _clamp(bx + 9.0, -2.5, hl - 3.2)
                anchor_y = -4.8 if by > 0.0 else 4.8

            mx, my, d_anchor = _move_toward(p["x"], p["y"], anchor_x, anchor_y, slow_radius=1.6)
            actions.append({
                "move_x": mx,
                "move_y": my,
                "sprint": d_anchor > 5.5 and p["stamina"] > 0.45,
                "kick": False,
                "tackle": False,
                "dive": False,
            })

    return actions
'''


BASELINE_SOURCES: Dict[str, str] = {
    "RandomBot": RANDOM_BOT_SOURCE,
    "BeehiveChaserBot": BEEHIVE_CHASER_SOURCE,
    "TacticalPasserBot": TACTICAL_PASSER_SOURCE,
}


def make_baseline_controller(name: str, timeout_ms: float = 25.0) -> SandboxedController:
    if name not in BASELINE_SOURCES:
        raise KeyError(f"Unknown baseline controller: {name!r}. Available: {sorted(BASELINE_SOURCES)}")
    return SandboxedController(BASELINE_SOURCES[name], name=name, timeout_ms=timeout_ms)
