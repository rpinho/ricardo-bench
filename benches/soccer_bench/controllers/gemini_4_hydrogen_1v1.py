import math


def _clamp(val, lo, hi):
    if val < lo:
        return lo
    if val > hi:
        return hi
    return float(val)


def _hypot(dx, dy):
    return math.sqrt(dx * dx + dy * dy)


def _norm_dir(dx, dy):
    d = _hypot(dx, dy)
    if d < 1e-6:
        return 0.0, 0.0
    return _clamp(dx / d, -1.0, 1.0), _clamp(dy / d, -1.0, 1.0)


def _angle_wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _predict_ball(ball, pitch, dt, horizon_s=1.4):
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    goal_half = pitch["goal_width"] * 0.5
    x = float(ball["x"])
    y = float(ball["y"])
    z = float(ball["z"])
    vx = float(ball["vx"])
    vy = float(ball["vy"])
    vz = float(ball["vz"])
    spin = float(ball.get("spin", 0.0))

    steps = int(horizon_s / dt)
    if steps < 1:
        steps = 1
    traj = [(0.0, x, y, z, vx, vy, vz)]
    g = 9.81
    ball_r = 0.11

    for i in range(1, steps + 1):
        # Magnus lateral acceleration from Z-spin
        speed_xy = _hypot(vx, vy)
        if speed_xy > 0.1 and abs(spin) > 0.05:
            magnus_k = 0.018
            ax_m = -magnus_k * spin * vy
            ay_m = magnus_k * spin * vx
            vx += ax_m * dt
            vy += ay_m * dt

        # Light air/ground damping
        damp = 0.992 if z > ball_r + 0.02 else 0.975
        vx *= damp
        vy *= damp
        vz -= g * dt

        x += vx * dt
        y += vy * dt
        z += vz * dt

        if z < ball_r:
            z = ball_r
            if vz < -0.5:
                vz = -vz * 0.62
            else:
                vz = 0.0

        # Sideline bounces
        if y > half_w - ball_r:
            y = half_w - ball_r
            vy = -abs(vy) * 0.72
        elif y < -half_w + ball_r:
            y = -half_w + ball_r
            vy = abs(vy) * 0.72

        # Endline bounces outside goal mouth
        if abs(y) > goal_half:
            if x > half_l - ball_r:
                x = half_l - ball_r
                vx = -abs(vx) * 0.72
            elif x < -half_l + ball_r:
                x = -half_l + ball_r
                vx = abs(vx) * 0.72

        traj.append((i * dt, x, y, z, vx, vy, vz))
    return traj


def _best_intercept(player, traj, can_sprint):
    px = float(player["x"])
    py = float(player["y"])
    stamina = float(player.get("stamina", 1.0))
    speed = 7.1 if (can_sprint and stamina > 0.12) else 4.8

    best = traj[-1]
    for t, bx, by, bz, bvx, bvy, bvz in traj:
        if bz > 1.45 and t < 0.9:
            continue
        dist = _hypot(bx - px, by - py)
        reach_t = max(0.0, dist - 0.65) / speed
        if reach_t <= t + 0.04:
            best = (t, bx, by, bz, bvx, bvy, bvz)
            break
    return best


def _eval_shot(bx, by, bz, target_y, power, elev, spin_norm, half_l, goal_h, opponents):
    dx = half_l - bx
    dy = target_y - by
    dist = _hypot(dx, dy)
    if dist < 0.2:
        return -1e9, 0.0

    az = math.atan2(dy, dx)
    v0 = 22.0 * power
    elev_rad = elev * (46.0 * math.pi / 180.0)
    v_xy = v0 * math.cos(elev_rad)
    vz0 = v0 * math.sin(elev_rad)
    if v_xy < 2.0:
        return -1e9, az

    vx = v_xy * math.cos(az)
    vy = v_xy * math.sin(az)
    spin_rad = spin_norm * 28.0

    # Simulate flight to x = half_l
    t = 0.0
    dt = 1.0 / 30.0
    x, y, z = bx, by, bz
    vz = vz0
    min_opp_clear = 99.0
    crossbar_margin = 99.0

    for _ in range(75):
        if abs(spin_rad) > 0.1:
            vx += (-0.018 * spin_rad * vy) * dt
            vy += (0.018 * spin_rad * vx) * dt
        vx *= 0.992
        vy *= 0.992
        vz -= 9.81 * dt
        x += vx * dt
        y += vy * dt
        z += vz * dt
        t += dt
        if z < 0.11:
            z = 0.11
            vz = -vz * 0.62 if vz < -0.5 else 0.0

        for opp in opponents:
            if opp.get("stun_timer", 0.0) > 0.2:
                continue
            ox = float(opp["x"])
            oy = float(opp["y"])
            ovx = float(opp.get("vx", 0.0))
            ovy = float(opp.get("vy", 0.0))
            # Opponent can move toward ball path
            px_pred = ox + ovx * min(t, 0.35)
            py_pred = oy + ovy * min(t, 0.35)
            d_opp = _hypot(x - px_pred, y - py_pred)
            # Effective reach grows slightly with time
            eff_clear = d_opp - min(t * 4.5, 2.2)
            if eff_clear < min_opp_clear:
                min_opp_clear = eff_clear

        if x >= half_l:
            crossbar_margin = (goal_h - 0.15) - z
            break

    if x < half_l:
        return -1e9, az

    goal_half = 1.6 if half_l < 15.0 else 2.25
    post_margin = (goal_half - 0.18) - abs(y)
    if post_margin < 0.0 or crossbar_margin < 0.0:
        return -1e9, az

    # Score favors high opponent clearance, fast arrival, and safe inside-post placement
    score = (
        min_opp_clear * 3.0
        + min(post_margin, 0.6) * 1.8
        + min(crossbar_margin, 0.5) * 1.2
        - t * 1.5
        + abs(y) * 0.35
    )
    return score, az


def _choose_shot(me, ball, pitch, opponents):
    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])
    half_l = pitch["half_length"]
    goal_half = pitch["goal_width"] * 0.5
    goal_h = pitch["goal_height"]

    dist_goal = _hypot(half_l - bx, by)
    # Candidate target points across goal mouth
    margin = 0.28
    max_y = max(0.2, goal_half - margin)
    targets = [-max_y, -0.5 * max_y, 0.0, 0.5 * max_y, max_y]

    # Elevation scales with distance so ball stays under crossbar
    base_elev = _clamp(0.06 + dist_goal * 0.012, 0.06, 0.26)
    elevs = [base_elev, _clamp(base_elev + 0.09, 0.08, 0.34)]
    spins = [-0.85, -0.4, 0.0, 0.4, 0.85]
    power = 1.0 if dist_goal > 4.0 else 0.92

    best_score = -1e9
    best_params = (power, math.atan2(-by, half_l - bx), base_elev, 0.0)

    for ty in targets:
        for elev in elevs:
            for sp in spins:
                sc, az = _eval_shot(bx, by, bz, ty, power, elev, sp, half_l, goal_h, opponents)
                if sc > best_score:
                    best_score = sc
                    best_params = (power, az, elev, sp)

    return best_score, best_params


def _choose_dribble(me, ball, pitch, opponents):
    bx = float(ball["x"])
    by = float(ball["y"])
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]

    angles = [-1.2, -0.8, -0.45, -0.2, 0.0, 0.2, 0.45, 0.8, 1.2]
    if bx > half_l - 4.0:
        angles.extend([-1.6, 1.6])

    best_score = -1e9
    best_az = math.atan2(-by, half_l - bx)
    best_power = 0.34
    best_elev = 0.04

    for ang in angles:
        # Target point ~2.4m ahead along ang
        nx = bx + 2.4 * math.cos(ang)
        ny = by + 2.4 * math.sin(ang)

        # Keep inside playable bounds
        if abs(ny) > half_w - 0.8 or nx > half_l - 0.6 or nx < -half_l + 0.6:
            continue

        min_opp_d = 99.0
        for opp in opponents:
            ox = float(opp["x"]) + float(opp.get("vx", 0.0)) * 0.25
            oy = float(opp["y"]) + float(opp.get("vy", 0.0)) * 0.25
            d = _hypot(nx - ox, ny - oy)
            if d < min_opp_d:
                min_opp_d = d

        goal_dist_gain = _hypot(half_l - bx, by) - _hypot(half_l - nx, ny)
        center_bonus = -0.12 * abs(ny)
        opp_penalty = -4.0 * max(0.0, 1.75 - min_opp_d)
        sc = goal_dist_gain * 1.6 + min(min_opp_d, 3.5) * 0.9 + center_bonus + opp_penalty

        if sc > best_score:
            best_score = sc
            best_az = ang
            # Faster push if wide open
            best_power = 0.42 if min_opp_d > 2.5 else 0.30
            best_elev = 0.04

    # If heavily pressed in our own half, consider a high flank clear
    nearest_opp_d = min((_hypot(bx - o["x"], by - o["y"]) for o in opponents), default=99.0)
    if bx < -1.5 and nearest_opp_d < 2.2:
        opp = min(opponents, key=lambda o: _hypot(bx - o["x"], by - o["y"]))
        away_y = 1.0 if opp["y"] < by else -1.0
        clear_az = math.atan2(away_y * 2.5 - by * 0.2, 6.0)
        return 0.88, clear_az, 0.38, -away_y * 0.5

    return best_power, best_az, best_elev, 0.0


def _decide_duel(me, obs, traj):
    pitch = obs["pitch"]
    ball = obs["ball"]
    opponents = obs["opponents"]
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    goal_half = pitch["goal_width"] * 0.5

    mx = float(me["x"])
    my = float(me["y"])
    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])
    stamina = float(me.get("stamina", 1.0))
    kick_cd = float(me.get("kick_cd", 0.0))
    tackle_cd = float(me.get("tackle_cd", 0.0))

    dist_ball = _hypot(bx - mx, by - my)
    opp = opponents[0] if opponents else None
    opp_dist_ball = _hypot(bx - opp["x"], by - opp["y"]) if opp else 99.0
    opp_dist_me = _hypot(opp["x"] - mx, opp["y"] - my) if opp else 99.0
    opp_stunned = (opp is not None and opp.get("stun_timer", 0.0) > 0.15)

    # Default action
    kick = False
    kick_power = 0.0
    kick_az = 0.0
    kick_elev = 0.0
    kick_spin = 0.0
    tackle = False
    sprint = False

    # 1. Kick decision if within range
    if dist_ball <= 0.92 and bz <= 1.35 and kick_cd <= 0.0:
        shot_score, shot_params = _choose_shot(me, ball, pitch, opponents)
        # Shoot if we have a good angle/clearance or we are close enough to threaten goal
        in_range = bx > -3.5
        opp_behind = opp is None or opp["x"] < bx - 0.3 or opp_stunned
        if in_range and (shot_score > 0.5 or (bx > 2.5 and shot_score > -1.2) or (opp_behind and bx > -1.5 and shot_score > -1.5)):
            kick = True
            kick_power, kick_az, kick_elev, kick_spin = shot_params
        else:
            kick = True
            kick_power, kick_az, kick_elev, kick_spin = _choose_dribble(me, ball, pitch, opponents)

    # 2. Tackle decision: only when opponent is on the ball and we are close
    if not kick and opp is not None and tackle_cd <= 0.0 and not opp_stunned:
        if opp_dist_me <= 1.12 and opp_dist_ball <= 1.25:
            # Avoid tackling if we are already clearly ahead of ball toward opponent goal
            if mx < bx + 0.5 or opp["x"] < bx + 0.4:
                tackle = True

    # 3. Movement & positioning
    # Determine whether we should contest/attack the ball or shadow goal-side
    we_are_behind = mx > bx + 0.45 and (opp is not None and opp["x"] < bx + 1.0)
    opp_controls = (opp is not None and not opp_stunned and opp_dist_ball + 0.35 < dist_ball and bx < half_l * 0.5)

    if we_are_behind or opp_controls:
        # Goal-side defensive shadow between ball and our goal (-half_l, 0)
        gx, gy = -half_l, 0.0
        vx_gb = bx - gx
        vy_gb = by - gy
        d_gb = _hypot(vx_gb, vy_gb)
        if d_gb < 0.5:
            tx, ty = -half_l + 0.6, 0.0
        else:
            # Stand ~1.5m goal-side of ball, or tighter near our box
            stand_off = 1.45 if bx > -4.0 else 1.05
            tx = bx - (vx_gb / d_gb) * stand_off
            ty = by - (vy_gb / d_gb) * stand_off
            tx = _clamp(tx, -half_l + 0.65, half_l - 1.0)
            ty = _clamp(ty, -half_w + 0.6, half_w - 0.6)
            # If ball is very close to our goal, stay inside goal width
            if bx < -half_l + 4.5:
                ty = _clamp(ty, -goal_half * 0.85, goal_half * 0.85)

        move_x, move_y = _norm_dir(tx - mx, ty - my)
        dist_target = _hypot(tx - mx, ty - my)
        sprint = (stamina > 0.18 and (dist_target > 0.9 or we_are_behind))
    else:
        # Attack / intercept ball
        _, ix, iy, _, _, _, _ = _best_intercept(me, traj, True)
        # Slightly approach from goal-side (-x) when close so we face +x on contact
        approach_offset = 0.0
        if dist_ball > 1.0 and mx > ix - 0.2:
            approach_offset = -0.35
        tx = _clamp(ix + approach_offset, -half_l + 0.4, half_l - 0.3)
        ty = _clamp(iy, -half_w + 0.4, half_w - 0.4)
        move_x, move_y = _norm_dir(tx - mx, ty - my)

        # Smart stamina: sprint on breakaways, 50/50s, or medium/long chases
        breakaway = opp is not None and mx > opp["x"] + 0.5 and bx > 0.0
        sprint = (stamina > 0.14 and (dist_ball > 1.1 or breakaway or abs(opp_dist_ball - dist_ball) < 1.5))

    return {
        "move_x": _clamp(move_x, -1.0, 1.0),
        "move_y": _clamp(move_y, -1.0, 1.0),
        "sprint": bool(sprint),
        "kick": bool(kick),
        "kick_power": _clamp(kick_power, 0.0, 1.0),
        "kick_azimuth": float(_angle_wrap(kick_az)),
        "kick_elevation": _clamp(kick_elev, 0.0, 1.0),
        "kick_spin": _clamp(kick_spin, -1.0, 1.0),
        "tackle": bool(tackle),
        "dive": False,
        "dive_y": 0.0,
    }


def _decide_team_player(me, idx, obs, traj):
    pitch = obs["pitch"]
    ball = obs["ball"]
    teammates = obs["teammates"]
    opponents = obs["opponents"]
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    goal_half = pitch["goal_width"] * 0.5
    role = me.get("role", "MID")

    mx, my = float(me["x"]), float(me["y"])
    bx, by, bz = float(ball["x"]), float(ball["y"]), float(ball["z"])
    bvx, bvy = float(ball["vx"]), float(ball["vy"])
    stamina = float(me.get("stamina", 1.0))
    kick_cd = float(me.get("kick_cd", 0.0))
    tackle_cd = float(me.get("tackle_cd", 0.0))

    dist_ball = _hypot(bx - mx, by - my)
    kick = False
    kick_power = 0.0
    kick_az = 0.0
    kick_elev = 0.0
    kick_spin = 0.0
    tackle = False
    dive = False
    dive_y = 0.0

    # GK logic for 5v5
    if role == "GK":
        # Check incoming shot
        if bvx < -4.5 and bx < -half_l + 9.0:
            t_arr = (mx - bx) / bvx if abs(bvx) > 0.1 else 0.3
            if 0.0 < t_arr < 0.75:
                y_arr = by + bvy * t_arr
                if abs(y_arr) <= goal_half + 0.6 and abs(y_arr - my) > 0.55:
                    dive = True
                    dive_y = 1.0 if y_arr > my else -1.0

        if dist_ball <= 0.92 and bz <= 1.35 and kick_cd <= 0.0:
            # Clear or pass wide to open teammate
            best_mate = None
            best_sc = -1e9
            for tm in teammates:
                if tm["id"] == me["id"]:
                    continue
                sc = tm["x"] - 0.5 * min((_hypot(tm["x"] - o["x"], tm["y"] - o["y"]) for o in opponents), default=5.0)
                if sc > best_sc:
                    best_sc = sc
                    best_mate = tm
            kick = True
            if best_mate is not None and best_mate["x"] > mx + 2.0:
                kick_az = math.atan2(best_mate["y"] - by, best_mate["x"] - bx)
                kick_power = 0.78
                kick_elev = 0.25
            else:
                kick_az = math.atan2((1.0 if by >= 0.0 else -1.0) * 3.0 - by, 10.0)
                kick_power = 0.95
                kick_elev = 0.38

        tx = -half_l + 1.0
        ty = _clamp(by * (goal_half * 0.75 / max(half_w, 1.0)), -goal_half + 0.25, goal_half - 0.25)
        if dist_ball < 3.2 and bx < -half_l + 5.0:
            tx, ty = bx, by
        move_x, move_y = _norm_dir(tx - mx, ty - my)
        sprint = stamina > 0.2 and _hypot(tx - mx, ty - my) > 0.8
        return {
            "move_x": move_x,
            "move_y": move_y,
            "sprint": bool(sprint),
            "kick": bool(kick),
            "kick_power": _clamp(kick_power, 0.0, 1.0),
            "kick_azimuth": float(_angle_wrap(kick_az)),
            "kick_elevation": _clamp(kick_elev, 0.0, 1.0),
            "kick_spin": _clamp(kick_spin, -1.0, 1.0),
            "tackle": False,
            "dive": bool(dive),
            "dive_y": _clamp(dive_y, -1.0, 1.0),
        }

    # Field players in 5v5
    field_mates = [tm for tm in teammates if tm.get("role") != "GK"]
    closest_id = min(field_mates, key=lambda t: _hypot(t["x"] - bx, t["y"] - by))["id"] if field_mates else me["id"]

    if dist_ball <= 0.92 and bz <= 1.35 and kick_cd <= 0.0:
        shot_sc, shot_params = _choose_shot(me, ball, pitch, opponents)
        if bx > half_l * 0.35 and shot_sc > -0.8:
            kick = True
            kick_power, kick_az, kick_elev, kick_spin = shot_params
        else:
            # Check forward passing triangle
            best_pass = None
            best_psc = 0.5
            for tm in teammates:
                if tm["id"] == me["id"] or tm.get("role") == "GK":
                    continue
                d_tm = _hypot(tm["x"] - bx, tm["y"] - by)
                if d_tm < 3.0 or tm["x"] < bx + 1.0:
                    continue
                opp_near = min((_hypot(tm["x"] - o["x"], tm["y"] - o["y"]) for o in opponents), default=9.0)
                psc = (tm["x"] - bx) * 0.5 + min(opp_near, 4.0) * 0.8
                if psc > best_psc:
                    best_psc = psc
                    best_pass = tm
            kick = True
            if best_pass is not None:
                lead_x = best_pass["x"] + best_pass.get("vx", 0.0) * 0.35 + 1.0
                lead_y = best_pass["y"] + best_pass.get("vy", 0.0) * 0.35
                kick_az = math.atan2(lead_y - by, lead_x - bx)
                kick_power = _clamp(_hypot(lead_x - bx, lead_y - by) / 16.0, 0.45, 0.92)
                kick_elev = 0.12
            else:
                kick_power, kick_az, kick_elev, kick_spin = _choose_dribble(me, ball, pitch, opponents)

    if not kick and tackle_cd <= 0.0:
        for opp in opponents:
            if opp.get("stun_timer", 0.0) <= 0.15 and _hypot(opp["x"] - mx, opp["y"] - my) <= 1.12 and _hypot(opp["x"] - bx, opp["y"] - by) <= 1.25:
                tackle = True
                break

    if me["id"] == closest_id:
        _, ix, iy, _, _, _, _ = _best_intercept(me, traj, True)
        tx, ty = ix, iy
        sprint = stamina > 0.15 and dist_ball > 1.0
    else:
        # Role-based spacing
        if role == "DEF":
            def_idx = sum(1 for t in teammates if t.get("role") == "DEF" and t["id"] < me["id"])
            side = -1.0 if def_idx == 0 else 1.0
            tx = _clamp(min(bx - 3.5, half_l * 0.2), -half_l + 3.0, half_l * 0.2)
            ty = _clamp(by * 0.5 + side * 3.8, -half_w + 1.2, half_w - 1.2)
        elif role == "FWD":
            tx = _clamp(max(bx + 3.5, -2.0), -2.0, half_l - 2.2)
            ty = _clamp(-by * 0.45 + (3.0 if by < 0 else -3.0), -half_w + 1.5, half_w - 1.5)
        else:
            tx = _clamp(bx + 1.0, -half_l + 4.0, half_l - 3.5)
            ty = _clamp(by + (-4.0 if by > 0 else 4.0), -half_w + 1.2, half_w - 1.2)
        sprint = stamina > 0.25 and _hypot(tx - mx, ty - my) > 2.5

    move_x, move_y = _norm_dir(tx - mx, ty - my)
    return {
        "move_x": move_x,
        "move_y": move_y,
        "sprint": bool(sprint),
        "kick": bool(kick),
        "kick_power": _clamp(kick_power, 0.0, 1.0),
        "kick_azimuth": float(_angle_wrap(kick_az)),
        "kick_elevation": _clamp(kick_elev, 0.0, 1.0),
        "kick_spin": _clamp(kick_spin, -1.0, 1.0),
        "tackle": bool(tackle),
        "dive": False,
        "dive_y": 0.0,
    }


def decide(obs):
    dt = float(obs.get("dt", 1.0 / 30.0))
    if dt <= 0.0:
        dt = 1.0 / 30.0
    traj = _predict_ball(obs["ball"], obs["pitch"], dt, horizon_s=1.4)
    teammates = obs["teammates"]
    mode = obs.get("mode", "1v1")

    actions = []
    if mode == "1v1" or len(teammates) == 1:
        for tm in teammates:
            actions.append(_decide_duel(tm, obs, traj))
    else:
        for idx, tm in enumerate(teammates):
            actions.append(_decide_team_player(tm, idx, obs, traj))
    return actions
