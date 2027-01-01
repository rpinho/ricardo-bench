import math


def _clamp(v, lo, hi):
    if not math.isfinite(v):
        return lo
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _wrap_angle(a):
    if not math.isfinite(a):
        return 0.0
    two_pi = 2.0 * math.pi
    a = (a + math.pi) % two_pi - math.pi
    return a


def _norm2(x, y):
    d = math.hypot(x, y)
    if d < 1e-9 or not math.isfinite(d):
        return 0.0, 0.0, 0.0
    return x / d, y / d, d


def _make_action(
    mx=0.0,
    my=0.0,
    sprint=False,
    kick=False,
    power=0.0,
    az=0.0,
    elev=0.0,
    spin=0.0,
    tackle=False,
    dive=False,
    dive_y=0.0,
):
    if not math.isfinite(mx):
        mx = 0.0
    if not math.isfinite(my):
        my = 0.0
    mag = math.hypot(mx, my)
    if mag > 1.0:
        mx /= mag
        my /= mag
    return {
        "move_x": float(_clamp(mx, -1.0, 1.0)),
        "move_y": float(_clamp(my, -1.0, 1.0)),
        "sprint": bool(sprint),
        "kick": bool(kick),
        "kick_power": float(_clamp(power, 0.0, 1.0)),
        "kick_azimuth": float(_wrap_angle(az)),
        "kick_elevation": float(_clamp(elev, 0.0, 1.0)),
        "kick_spin": float(_clamp(spin, -1.0, 1.0)),
        "tackle": bool(tackle),
        "dive": bool(dive),
        "dive_y": float(_clamp(dive_y, -1.0, 1.0)),
    }


def _norm_stamina(player, all_players):
    max_s = 1.0
    for p in all_players:
        s = p.get("stamina", 1.0)
        if math.isfinite(s) and s > max_s:
            max_s = s
    scale = 100.0 if max_s > 1.5 else 1.0
    return _clamp(player.get("stamina", scale) / scale, 0.0, 1.0)


def _predict_ball(ball, pitch, dt, steps=58):
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    gw_half = 0.5 * pitch["goal_width"]
    gh = pitch["goal_height"]

    x = ball["x"]
    y = ball["y"]
    z = ball["z"]
    vx = ball["vx"]
    vy = ball["vy"]
    vz = ball["vz"]
    spin = ball.get("spin", 0.0)

    r = 0.11
    g = 9.81
    k_mag = 0.0085
    air_damp = max(0.0, 1.0 - 0.12 * dt)
    roll_damp = max(0.0, 1.0 - 0.65 * dt)
    spin_air_damp = max(0.0, 1.0 - 0.25 * dt)
    spin_gnd_damp = max(0.0, 1.0 - 0.90 * dt)

    traj = [(0.0, x, y, z, vx, vy, vz)]
    own_goal_hit = None
    opp_goal_hit = None

    for i in range(1, steps + 1):
        t = i * dt
        if z > r + 0.02 or vz > 0.05:
            ax = -k_mag * spin * vy
            ay = k_mag * spin * vx
            vx = (vx + ax * dt) * air_damp
            vy = (vy + ay * dt) * air_damp
            vz -= g * dt
            spin *= spin_air_damp
        else:
            z = r
            vz = 0.0
            vx *= roll_damp
            vy *= roll_damp
            spin *= spin_gnd_damp

        x += vx * dt
        y += vy * dt
        z += vz * dt

        if z < r:
            z = r
            if vz < -0.35:
                vz = -vz * 0.62
                vx *= 0.88
                vy *= 0.88
            else:
                vz = 0.0

        if y > hw - r:
            y = hw - r
            vy = -abs(vy) * 0.72
        elif y < -hw + r:
            y = -hw + r
            vy = abs(vy) * 0.72

        if x <= -hl + r:
            if abs(y) <= gw_half + 0.25 and z <= gh + 0.25:
                if own_goal_hit is None:
                    own_goal_hit = (t, x, y, z)
                traj.append((t, x, y, z, vx, vy, vz))
                if x < -hl - 0.35:
                    break
                continue
            x = -hl + r
            vx = abs(vx) * 0.72
        elif x >= hl - r:
            if abs(y) <= gw_half + 0.20 and z <= gh + 0.20:
                if opp_goal_hit is None:
                    opp_goal_hit = (t, x, y, z)
                traj.append((t, x, y, z, vx, vy, vz))
                if x > hl + 0.35:
                    break
                continue
            x = hl - r
            vx = -abs(vx) * 0.72

        traj.append((t, x, y, z, vx, vy, vz))

    return traj, own_goal_hit, opp_goal_hit


def _earliest_intercept(player, traj, all_players, reach=0.86, max_z=1.33):
    px = player["x"]
    py = player["y"]
    pvx = player["vx"]
    pvy = player["vy"]
    stun = max(0.0, player.get("stun_timer", 0.0))
    stam = _norm_stamina(player, all_players)
    v_run = 7.15 if stam > 0.14 else 4.85

    for idx, pt in enumerate(traj):
        t, bx, by, bz, bvx, bvy, bvz = pt
        if bz > max_z:
            continue
        t_avail = t - stun
        if t_avail < 0.0:
            continue
        lead = 0.10 if t_avail > 0.10 else t_avail
        sx = px + pvx * lead
        sy = py + pvy * lead
        d = math.hypot(bx - sx, by - sy)
        move_t = max(0.0, t_avail - 0.03)
        if d - reach <= v_run * move_t:
            return t, bx, by, bz, idx

    last = traj[-1]
    d_last = math.hypot(last[1] - px, last[2] - py)
    est_t = last[0] + max(0.0, d_last - reach) / v_run + stun
    return est_t, last[1], last[2], last[3], len(traj) - 1


def _simulate_shot_once(bx, by, bz, power, az, elev, spin, k_mag, pitch, opponents):
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    gw_half = 0.5 * pitch["goal_width"]
    gh = pitch["goal_height"]

    speed = power * 22.0
    theta = elev * (46.0 * math.pi / 180.0)
    vh = speed * math.cos(theta)
    vx = vh * math.cos(az)
    vy = vh * math.sin(az)
    vz = speed * math.sin(theta)
    w = spin * 28.0

    x = bx
    y = by
    z = max(0.11, bz)
    r = 0.11
    dt = 1.0 / 30.0
    g = 9.81

    min_opp_clear = 99.0
    opp_early_block = False
    cleared_over_opp = False
    t_goal = None
    y_goal = 0.0
    z_goal = 0.0

    for step in range(1, 46):
        t = step * dt
        if z > r + 0.02 or vz > 0.05:
            ax = -k_mag * w * vy
            ay = k_mag * w * vx
            vx = (vx + ax * dt) * 0.996
            vy = (vy + ay * dt) * 0.996
            vz -= g * dt
            w *= 0.992
        else:
            z = r
            vz = 0.0
            vx *= 0.978
            vy *= 0.978
            w *= 0.97

        prev_x = x
        prev_y = y
        prev_z = z
        x += vx * dt
        y += vy * dt
        z += vz * dt

        if z < r:
            z = r
            if vz < -0.35:
                vz = -vz * 0.62
                vx *= 0.88
                vy *= 0.88
            else:
                vz = 0.0

        if abs(y) > hw - r:
            return False, -10.0, 9.9, 0.0, 0.0, True, False

        for opp in opponents:
            ox = opp["x"]
            oy = opp["y"]
            ostun = max(0.0, opp.get("stun_timer", 0.0))
            t_opp = max(0.0, t - ostun - 0.04)
            # Small inertia shift for moving opponent
            ox_p = ox + opp["vx"] * min(t_opp, 0.12)
            oy_p = oy + opp["vy"] * min(t_opp, 0.12)
            d_opp = math.hypot(x - ox_p, y - oy_p)
            opp_reach = 0.94 + 7.25 * t_opp
            is_gk = opp.get("role", "") == "GK"
            block_h = 2.10 if is_gk else 1.42
            if is_gk and ox > hl - 3.5:
                opp_reach += 0.65
            if z <= block_h:
                clear = d_opp - opp_reach
                if clear < min_opp_clear:
                    min_opp_clear = clear
                if t <= 0.27 and d_opp < 1.12:
                    opp_early_block = True
            else:
                if d_opp < opp_reach and z > 1.48:
                    cleared_over_opp = True

        if x >= hl:
            frac = (hl - prev_x) / max(1e-6, x - prev_x)
            y_goal = prev_y + (y - prev_y) * frac
            z_goal = prev_z + (z - prev_z) * frac
            t_goal = (step - 1 + frac) * dt
            if abs(y_goal) <= gw_half - 0.24 and z_goal <= gh - 0.22:
                return (
                    True,
                    min_opp_clear,
                    t_goal,
                    y_goal,
                    z_goal,
                    opp_early_block,
                    cleared_over_opp,
                )
            return False, min_opp_clear, t_goal, y_goal, z_goal, True, False

        if x < -hl + r:
            return False, -10.0, 9.9, 0.0, 0.0, True, False

    return False, min_opp_clear, 9.9, 0.0, 0.0, opp_early_block, False


def _evaluate_best_shot(ball, pitch, opponents):
    hl = pitch["half_length"]
    gw_half = 0.5 * pitch["goal_width"]
    gh = pitch["goal_height"]
    bx = ball["x"]
    by = ball["y"]
    bz = ball["z"]
    d_goal = math.hypot(hl - bx, -by)

    y_margin = gw_half - 0.34
    targets = [
        -y_margin,
        -0.52 * y_margin,
        0.0,
        0.52 * y_margin,
        y_margin,
    ]

    candidates = []
    # 1. Driven low/mid shots
    base_elev = 0.05 if d_goal < 10.5 else 0.12
    for yt in targets:
        az = math.atan2(yt - by, hl - bx)
        candidates.append((1.0, az, base_elev, 0.0))
        if d_goal > 9.0:
            candidates.append((1.0, az, 0.18, 0.0))

    # 2. Inward-curling Magnus shots (robust across unknown Magnus constants)
    spin_scale = 1.0 if d_goal <= 12.5 else _clamp(12.5 / d_goal, 0.45, 1.0)
    curl_elev = 0.15 if d_goal < 11.5 else 0.21
    for side in (-1.0, 1.0):
        # Aim near post on 'side' and curl inward (-side)
        y_aim = side * (gw_half - 0.30)
        az = math.atan2(y_aim - by, hl - bx)
        candidates.append((1.0, az, curl_elev, -side * 0.92 * spin_scale))
        y_aim2 = side * (gw_half - 0.55)
        az2 = math.atan2(y_aim2 - by, hl - bx)
        candidates.append((0.96, az2, curl_elev, -side * 0.72 * spin_scale))

    # 3. Ballistic chip shots over a rushing opponent
    if bx > -2.5 and d_goal >= 3.2:
        has_blocker = False
        for opp in opponents:
            if opp["x"] > bx + 0.6 and opp["x"] < hl - 1.0:
                if abs(opp["y"] - by) < 3.2:
                    has_blocker = True
                    break
        if has_blocker:
            z0 = max(0.11, bz)
            z_tgt = min(gh - 0.55, 0.95)
            for yt in (-0.55 * y_margin, 0.0, 0.55 * y_margin):
                dx = hl - bx
                dy = yt - by
                dist = math.hypot(dx, dy)
                az = math.atan2(dy, dx)
                for elev in (0.64, 0.78, 0.92):
                    theta = elev * (46.0 * math.pi / 180.0)
                    tan_t = math.tan(theta)
                    cos_t = math.cos(theta)
                    denom = dist * tan_t - (z_tgt - z0)
                    if denom > 0.6:
                        v2 = (0.5 * 9.81 * dist * dist) / (cos_t * cos_t * denom)
                        if v2 > 16.0:
                            v_req = math.sqrt(v2)
                            pwr = _clamp(v_req / 22.0, 0.30, 1.0)
                            candidates.append((pwr, az, elev, 0.0))

    best = None
    best_score = -1e9

    for pwr, az, elev, spin in candidates:
        if abs(az) > 1.48:
            continue
        if abs(spin) < 1e-4:
            ok, clr, tg, yg, zg, early, chipped = _simulate_shot_once(
                bx, by, bz, pwr, az, elev, 0.0, 0.0, pitch, opponents
            )
            if not ok:
                continue
        else:
            ok1, clr1, tg1, yg1, zg1, e1, ch1 = _simulate_shot_once(
                bx, by, bz, pwr, az, elev, spin, 0.004, pitch, opponents
            )
            if not ok1:
                continue
            ok2, clr2, tg2, yg2, zg2, e2, ch2 = _simulate_shot_once(
                bx, by, bz, pwr, az, elev, spin, 0.015, pitch, opponents
            )
            if not ok2:
                continue
            clr = min(clr1, clr2)
            tg = 0.5 * (tg1 + tg2)
            yg = 0.5 * (yg1 + yg2)
            zg = max(zg1, zg2)
            early = e1 or e2
            chipped = ch1 and ch2

        post_margin = gw_half - abs(yg)
        bar_margin = gh - zg
        score = 100.0
        score += 36.0 * _clamp(clr, -2.5, 2.5)
        score -= 14.0 * tg
        score += 8.0 * min(post_margin, 0.70)
        score += 6.0 * min(bar_margin, 0.70)
        score += 2.5 * abs(yg)
        if early:
            score -= 65.0
        if chipped and clr > 0.0:
            score += 12.0

        if score > best_score:
            best_score = score
            best = (score, clr, pwr, az, elev, spin, early)

    return best


def _evaluate_dribble_or_clear(me, ball, pitch, opponents, urgent_clear=False):
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    bx = ball["x"]
    by = ball["y"]

    nearest_opp = None
    nearest_opp_d = 99.0
    for opp in opponents:
        d = math.hypot(opp["x"] - bx, opp["y"] - by)
        if d < nearest_opp_d:
            nearest_opp_d = d
            nearest_opp = opp

    candidates = []
    if urgent_clear:
        angles = (-1.15, -0.80, -0.45, -0.15, 0.0, 0.15, 0.45, 0.80, 1.15)
        powers = (0.62, 0.88)
        for az in angles:
            for pwr in powers:
                candidates.append((pwr, az, 0.16, 0.0))
    else:
        angles = (-1.20, -0.88, -0.58, -0.32, 0.0, 0.32, 0.58, 0.88, 1.20)
        p_ctrl = 0.31 if nearest_opp_d > 2.4 else 0.42
        p_fast = 0.46 if nearest_opp_d > 2.4 else 0.56
        for az in angles:
            candidates.append((p_ctrl, az, 0.0, 0.0))
            if abs(az) <= 0.92:
                candidates.append((p_fast, az, 0.0, 0.0))
        # Side-wall bank pass candidates when opponent is ahead blocking center
        if bx > -hl + 3.5 and bx < hl - 2.5:
            for side in (-1.0, 1.0):
                wall_y = side * (hw - 0.15)
                for dx_wall in (3.0, 4.8):
                    az_w = math.atan2(wall_y - by, dx_wall)
                    if abs(az_w) < 1.25:
                        candidates.append((0.62, az_w, 0.0, 0.0))

    best = (0.35, 0.0, 0.0, 0.0)
    best_score = -1e9
    dt = 1.0 / 30.0
    r = 0.11

    for pwr, az, elev, spin in candidates:
        speed = pwr * 22.0
        vx = speed * math.cos(az)
        vy = speed * math.sin(az)
        x = bx
        y = by

        min_opp_gap = 99.0
        blocked = False
        bounced_end = False

        steps = 18 if not urgent_clear else 20
        for step in range(1, steps + 1):
            t = step * dt
            vx *= 0.978
            vy *= 0.978
            x += vx * dt
            y += vy * dt
            if y > hw - r:
                y = hw - r
                vy = -abs(vy) * 0.72
            elif y < -hw + r:
                y = -hw + r
                vy = abs(vy) * 0.72
            if x > hl - r:
                x = hl - r
                vx = -abs(vx) * 0.72
                bounced_end = True
            elif x < -hl + r:
                x = -hl + r
                vx = abs(vx) * 0.72
                bounced_end = True

            for opp in opponents:
                ostun = max(0.0, opp.get("stun_timer", 0.0))
                t_opp = max(0.0, t - ostun - 0.04)
                ox = opp["x"] + opp["vx"] * min(t_opp, 0.12)
                oy = opp["y"] + opp["vy"] * min(t_opp, 0.12)
                d_opp = math.hypot(x - ox, y - oy)
                gap = d_opp - (0.90 + 6.9 * t_opp)
                if gap < min_opp_gap:
                    min_opp_gap = gap
                if step <= 9 and d_opp < 1.15:
                    blocked = True

        # Ownership race at final simulated point
        t_end = steps * dt
        d_me = math.hypot(x - (me["x"] + me["vx"] * 0.10), y - (me["y"] + me["vy"] * 0.10))
        my_arrive = max(0.0, d_me - 0.85) / 7.2
        opp_arrive = 99.0
        for opp in opponents:
            ostun = max(0.0, opp.get("stun_timer", 0.0))
            d_op = math.hypot(x - opp["x"], y - opp["y"])
            oa = ostun + max(0.0, d_op - 0.90) / 7.2
            if oa < opp_arrive:
                opp_arrive = oa

        race_margin = opp_arrive - my_arrive
        progress = x - bx
        wall_pen = 0.0
        if abs(y) > hw - 1.15:
            wall_pen = 2.6 * (abs(y) - (hw - 1.15))

        score = 0.0
        if urgent_clear:
            score += 4.5 * progress
            score += 12.0 * _clamp(min_opp_gap, -2.5, 2.0)
            score += 6.0 * _clamp(race_margin, -1.5, 1.5)
            score -= wall_pen
            if blocked:
                score -= 45.0
            if x < -hl + 2.5:
                score -= 30.0
        else:
            score += 2.8 * progress
            score += 16.0 * _clamp(race_margin, -1.2, 1.2)
            score += 11.0 * _clamp(min_opp_gap, -2.0, 1.8)
            score -= wall_pen
            # Reward attacking center lane when close to goal
            if x > 2.0:
                score -= 0.45 * abs(y)
            # Reward moving opposite opponent's lateral velocity to wrong-foot them
            if nearest_opp is not None and nearest_opp_d < 4.5 and nearest_opp["x"] > bx - 0.5:
                opp_next_y = nearest_opp["y"] + nearest_opp["vy"] * 0.25
                lat_sep = abs(y - opp_next_y)
                score += 2.2 * min(lat_sep, 4.0)
            if blocked:
                score -= 40.0
            if bounced_end and x > hl - 1.5:
                score -= 8.0
            # Never dribble backward into own danger zone
            if x < -hl + 3.0 and x < bx:
                score -= 22.0

        if score > best_score:
            best_score = score
            best = (pwr, az, elev, spin)

    return best


def _move_to(me, tx, ty, sprint, damp=0.14, arrival_r=0.45):
    dx = tx - me["x"]
    dy = ty - me["y"]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0, 0.0, False
    # Light velocity damping prevents orbiting around a moving intercept point
    vx_err = dx - damp * me["vx"]
    vy_err = dy - damp * me["vy"]
    ux, uy, mag = _norm2(vx_err, vy_err)
    if d < arrival_r:
        scale = _clamp(d / arrival_r, 0.0, 1.0)
        return ux * scale, uy * scale, False
    return ux, uy, sprint


def _decide_1v1(obs):
    pitch = obs["pitch"]
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    gw = pitch["goal_width"]
    gw_half = 0.5 * gw
    dt = _clamp(obs.get("dt", 1.0 / 30.0), 0.01, 0.1)

    me = obs["teammates"][0]
    opponents = obs.get("opponents", [])
    opp = opponents[0] if opponents else None
    all_players = obs["teammates"] + opponents
    ball = obs["ball"]

    time_left = max(0.0, obs.get("duration_s", 120.0) - obs.get("time_s", 0.0))
    score = obs.get("score", {"self": 0, "opponent": 0})
    lead = score.get("self", 0) - score.get("opponent", 0)

    stam = _norm_stamina(me, all_players)
    kick_cd = me.get("kick_cd", 0.0)
    tackle_cd = me.get("tackle_cd", 0.0)

    bx = ball["x"]
    by = ball["y"]
    bz = ball["z"]
    bvx = ball["vx"]
    bvy = ball["vy"]
    bspeed = math.hypot(bvx, bvy)

    d_me_ball = math.hypot(bx - me["x"], by - me["y"])
    can_kick = (d_me_ball <= 0.92) and (bz <= 1.35) and (kick_cd <= 0.0)

    traj, own_goal_hit, opp_goal_hit = _predict_ball(ball, pitch, dt, steps=58)
    my_t, my_ix, my_iy, my_iz, my_idx = _earliest_intercept(me, traj, all_players)
    if opp is not None:
        opp_t, opp_ix, opp_iy, opp_iz, opp_idx = _earliest_intercept(opp, traj, all_players)
        d_me_opp = math.hypot(opp["x"] - me["x"], opp["y"] - me["y"])
        d_opp_ball = math.hypot(bx - opp["x"], by - opp["y"])
        opp_stun = max(0.0, opp.get("stun_timer", 0.0))
    else:
        opp_t, opp_ix, opp_iy, opp_iz, opp_idx = 99.0, hl, 0.0, 0.11, 0
        d_me_opp = 99.0
        d_opp_ball = 99.0
        opp_stun = 0.0

    # --- 1. KICK DECISION (when within kick range) ---
    if can_kick:
        # Check if we should tackle a deadlocked opponent right next to us instead
        best_shot = _evaluate_best_shot(ball, pitch, opponents)
        shot_thresh = 0.08
        if lead < 0 and time_left < 18.0:
            shot_thresh = -0.12
        elif lead > 0 and time_left < 12.0:
            shot_thresh = 0.22
        if time_left <= 2.4 and lead <= 0 and bx > -3.0:
            shot_thresh = -0.55

        # Clear unblocked shot or lethal close-range finish
        take_shot = False
        if best_shot is not None:
            s_score, s_clr, s_pwr, s_az, s_elev, s_spin, s_early = best_shot
            if s_clr >= shot_thresh and not s_early:
                take_shot = True
            elif bx > 5.0 and s_clr >= -0.12 and not s_early and d_opp_ball < 2.6:
                take_shot = True
            elif opp is None:
                take_shot = True

        # Check emergency defensive clearance when under pressure near own goal
        in_own_danger = (bx < -hl + 4.8) and (
            (own_goal_hit is not None) or (bvx < -3.0) or (d_opp_ball < 3.6)
        )

        # Should we tackle on a deadlocked 50/50 when no clean shot exists?
        do_tackle = False
        if (
            not take_shot
            and not in_own_danger
            and opp is not None
            and d_me_opp <= 1.12
            and tackle_cd <= 0.0
            and opp_stun <= 0.05
            and d_opp_ball <= 1.25
            and me["x"] < opp["x"] + 0.35
        ):
            do_tackle = True

        if take_shot:
            _, _, s_pwr, s_az, s_elev, s_spin, _ = best_shot
            mx, my, sp = _move_to(me, bx + 1.0, by, stam > 0.12)
            return [_make_action(mx, my, sp, True, s_pwr, s_az, s_elev, s_spin, False)]

        if do_tackle:
            mx, my, _ = _move_to(me, opp["x"], opp["y"], True, damp=0.05, arrival_r=0.1)
            return [_make_action(mx, my, True, False, 0.0, 0.0, 0.0, 0.0, True)]

        # Otherwise choose best dribble / ankle-breaker cut / wall-bank / clearance
        pwr, az, elev, spin = _evaluate_dribble_or_clear(
            me, ball, pitch, opponents, urgent_clear=in_own_danger
        )
        # Move in the direction of our dribble touch to accelerate right onto it
        nx = me["x"] + 2.5 * math.cos(az)
        ny = me["y"] + 2.5 * math.sin(az)
        want_sprint = (stam > 0.14) and (d_opp_ball < 5.5 or in_own_danger or bx > 0.0)
        mx, my, sp = _move_to(me, nx, ny, want_sprint, damp=0.08, arrival_r=0.2)
        return [_make_action(mx, my, sp, True, pwr, az, elev, spin, False)]

    # --- 2. TACKLE OPPORTUNITY (when not yet in kick range) ---
    if (
        opp is not None
        and tackle_cd <= 0.0
        and opp_stun <= 0.05
        and d_me_opp <= 1.13
        and own_goal_hit is None
    ):
        opp_has_or_wins = (d_opp_ball < 1.65) and (opp_t <= my_t + 0.12)
        contested_loose = (d_opp_ball < 1.9) and (d_me_ball < 2.2)
        if opp_has_or_wins or contested_loose:
            mx, my, _ = _move_to(me, opp["x"], opp["y"], True, damp=0.04, arrival_r=0.1)
            return [_make_action(mx, my, True, False, 0.0, 0.0, 0.0, 0.0, True)]

    # --- 3. EMERGENCY OWN-GOAL SAVE / INTERCEPTION ---
    if own_goal_hit is not None:
        t_og, _, y_og, _ = own_goal_hit
        # Find earliest point along trajectory we can intercept before goal line
        save_pt = None
        v_em = 7.30 if stam > 0.04 else 4.90
        for pt in traj:
            t, tx, ty, tz, _, _, _ = pt
            if t > t_og + 0.02:
                break
            if tx < -hl + 0.15:
                continue
            if tz > 1.55:
                continue
            d = math.hypot(tx - me["x"], ty - me["y"])
            if d - 0.88 <= v_em * max(0.0, t - max(0.0, me.get("stun_timer", 0.0))):
                save_pt = (tx, ty)
                break
        if save_pt is not None:
            tx, ty = save_pt
        else:
            tx = -hl + 0.45
            ty = _clamp(y_og, -gw_half + 0.25, gw_half - 0.25)
        mx, my, sp = _move_to(me, tx, ty, stam > 0.03, damp=0.10, arrival_r=0.18)
        return [_make_action(mx, my, sp)]

    # --- 4. OPPONENT CLEARLY WINS BALL -> GOAL-SIDE SHADOW & PRESS ---
    defensive_bias = 0.06 if (lead > 0 and time_left < 15.0) else 0.11
    if lead < 0 and time_left < 15.0:
        defensive_bias = 0.18

    opp_owns = (opp is not None) and (opp_t + defensive_bias < my_t) and (opp_stun <= 0.08)

    if opp_owns:
        # Threat origin is where opponent will touch the ball
        tx0 = opp_ix
        ty0 = opp_iy
        gx = -hl + 0.35
        gy = 0.0
        dx_g = gx - tx0
        dy_g = gy - ty0
        ux_g, uy_g, d_g = _norm2(dx_g, dy_g)

        # Ideal shadow distance: tighter when we have tackle ready or opponent is in shooting range
        if tackle_cd <= 0.15 and d_me_opp < 2.8 and me["x"] < tx0:
            shadow_dist = 0.85
        elif tx0 < 2.0:
            shadow_dist = min(1.55, max(0.95, 0.28 * d_g))
        else:
            shadow_dist = min(2.05, 0.25 * d_g)

        guard_x = tx0 + ux_g * shadow_dist
        guard_y = ty0 + uy_g * shadow_dist
        # Slight lateral lead matching opponent velocity so they cannot cut past us
        guard_y += _clamp(opp["vy"] * 0.16, -0.85, 0.85)
        guard_x = _clamp(guard_x, -hl + 0.70, hl - 1.0)
        guard_y = _clamp(guard_y, -hw + 0.65, hw - 0.65)

        # If we are caught wrong-side (ahead of opponent), sprint hard back to goal-side
        wrong_side = me["x"] > tx0 - 0.25
        if wrong_side:
            # Angle recovery slightly away from opponent's body to avoid collision slowdown
            side_sign = 1.0 if (me["y"] >= ty0) else -1.0
            rec_x = _clamp(tx0 - 2.6, -hl + 0.80, hl - 1.5)
            rec_y = _clamp(ty0 * 0.60 + side_sign * 0.55, -hw + 0.8, hw - 0.8)
            mx, my, sp = _move_to(me, rec_x, rec_y, stam > 0.06, damp=0.10, arrival_r=0.25)
            return [_make_action(mx, my, sp)]

        d_guard = math.hypot(guard_x - me["x"], guard_y - me["y"])
        need_sprint = (
            (d_guard > 1.35 and stam > 0.14)
            or (tx0 < -1.0 and d_guard > 0.65 and stam > 0.08)
            or (tackle_cd <= 0.1 and d_me_opp < 2.2 and stam > 0.12)
        )
        mx, my, sp = _move_to(me, guard_x, guard_y, need_sprint, damp=0.16, arrival_r=0.45)
        return [_make_action(mx, my, sp)]

    # --- 5. ATTACK / INTERCEPT BALL ---
    tx = my_ix
    ty = my_iy

    # Avoid accidentally body-bumping ball toward own goal if approaching from wrong side
    if me["x"] > bx + 0.35 and d_me_ball < 2.4 and (kick_cd > 0.03 or bz > 1.35):
        # Swing around to goal-side cleanly
        avoid_side = 1.0 if me["y"] >= by else -1.0
        if abs(by + avoid_side * 1.1) > hw - 0.5:
            avoid_side = -avoid_side
        tx = _clamp(bx - 0.75, -hl + 0.6, hl - 0.6)
        ty = _clamp(by + avoid_side * 0.95, -hw + 0.6, hw - 0.6)
    elif my_t + 0.16 < opp_t and bx < 0.0 and d_me_ball > 1.0:
        # Slight goal-side bias on comfortable defensive recoveries
        tx = max(-hl + 0.5, tx - 0.25)

    # Smart stamina policy while racing to the ball
    tight_race = abs(my_t - opp_t) < 0.48 or (opp_t < my_t + 0.32)
    breakaway = (opp is None) or (me["x"] > opp["x"] - 0.4 and bx > -2.0)
    kickoff_race = (bspeed < 0.4) and (abs(bx) < 1.5) and (abs(by) < 1.5)
    want_sprint = (
        (stam > 0.06 and (tight_race or kickoff_race))
        or (stam > 0.18 and breakaway and d_me_ball > 0.9)
        or (stam > 0.42 and d_me_ball > 1.8)
    )
    # Conserve stamina when clearly uncontested and stamina is getting low
    if (not tight_race) and (not kickoff_race) and (my_t + 0.55 < opp_t) and stam < 0.68:
        want_sprint = False

    mx, my, sp = _move_to(me, tx, ty, want_sprint, damp=0.12, arrival_r=0.22)
    return [_make_action(mx, my, sp)]


def _evaluate_best_pass(me, ball, pitch, teammates, opponents):
    hl = pitch["half_length"]
    bx = ball["x"]
    by = ball["y"]
    best = None
    best_score = -1e9

    for mate in teammates:
        if mate["id"] == me["id"] or mate.get("role", "") == "GK":
            continue
        if mate.get("stun_timer", 0.0) > 0.1:
            continue
        # Lead teammate slightly
        tx = _clamp(mate["x"] + mate["vx"] * 0.30, -hl + 1.5, hl - 1.0)
        ty = mate["y"] + mate["vy"] * 0.30
        dist = math.hypot(tx - bx, ty - by)
        if dist < 2.2 or dist > 18.0:
            continue
        az = math.atan2(ty - by, tx - bx)
        pwr = _clamp((dist * 1.45 + 3.5) / 22.0, 0.32, 0.85)
        speed = pwr * 22.0
        t_flight = dist / max(1.0, speed * 0.88)

        # Check passing lane clearance against opponents
        min_lane = 99.0
        for opp in opponents:
            ux = math.cos(az)
            uy = math.sin(az)
            rel_x = opp["x"] - bx
            rel_y = opp["y"] - by
            proj = rel_x * ux + rel_y * uy
            if proj < 0.2 or proj > dist + 0.8:
                continue
            perp = abs(rel_x * (-uy) + rel_y * ux)
            t_here = proj / max(1.0, speed * 0.90)
            gap = perp - (0.85 + 5.2 * t_here)
            if gap < min_lane:
                min_lane = gap

        if min_lane < 0.15:
            continue

        # Space around receiver
        rec_space = 99.0
        for opp in opponents:
            d = math.hypot(opp["x"] - tx, opp["y"] - ty)
            if d < rec_space:
                rec_space = d

        gain = tx - bx
        score = 3.2 * gain + 6.5 * min(min_lane, 3.0) + 4.0 * min(rec_space, 5.0) - 2.0 * t_flight
        if tx > 4.0 and abs(ty) < 6.0:
            score += 6.0
        if score > best_score:
            best_score = score
            best = (score, pwr, az, 0.04, 0.0)

    return best


def _decide_5v5(obs):
    pitch = obs["pitch"]
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    gw_half = 0.5 * pitch["goal_width"]
    gh = pitch["goal_height"]
    dt = _clamp(obs.get("dt", 1.0 / 30.0), 0.01, 0.1)

    teammates = obs["teammates"]
    opponents = obs.get("opponents", [])
    all_players = teammates + opponents
    ball = obs["ball"]
    bx = ball["x"]
    by = ball["y"]
    bz = ball["z"]

    traj, own_goal_hit, _ = _predict_ball(ball, pitch, dt, steps=55)

    # Compute earliest intercepts for all teammates
    mate_ints = []
    for p in teammates:
        mate_ints.append(_earliest_intercept(p, traj, all_players))

    # Pick primary outfield chaser
    chaser_idx = -1
    best_chaser_t = 1e9
    for i, p in enumerate(teammates):
        if p.get("role", "") == "GK":
            continue
        if mate_ints[i][0] < best_chaser_t:
            best_chaser_t = mate_ints[i][0]
            chaser_idx = i

    # Determine if our team is likely in possession
    opp_best_t = 1e9
    for opp in opponents:
        ot = _earliest_intercept(opp, traj, all_players)[0]
        if ot < opp_best_t:
            opp_best_t = ot
    we_have_ball = best_chaser_t <= opp_best_t + 0.15

    # Assign formation anchors by role and index
    role_counts = {}
    actions = []

    for i, p in enumerate(teammates):
        role = p.get("role", "MID")
        rc = role_counts.get(role, 0)
        role_counts[role] = rc + 1

        stam = _norm_stamina(p, all_players)
        d_ball = math.hypot(bx - p["x"], by - p["y"])
        can_kick = (d_ball <= 0.92) and (bz <= 1.35) and (p.get("kick_cd", 0.0) <= 0.0)

        # --- GOALKEEPER ---
        if role == "GK":
            if own_goal_hit is not None:
                t_og, _, y_og, z_og = own_goal_hit
                dy_save = y_og - p["y"]
                if t_og <= 0.48 and abs(dy_save) > 0.35 and abs(dy_save) <= 2.15 and z_og <= 2.15:
                    dive_dir = _clamp(dy_save / 1.1, -1.0, 1.0)
                    actions.append(_make_action(0.0, dive_dir, True, False, 0.0, 0.0, 0.0, 0.0, False, True, dive_dir))
                    continue
                tx = -hl + 0.85
                ty = _clamp(y_og, -gw_half + 0.25, gw_half - 0.25)
                mx, my, sp = _move_to(p, tx, ty, stam > 0.05, damp=0.10, arrival_r=0.18)
                actions.append(_make_action(mx, my, sp))
                continue

            if can_kick:
                bp = _evaluate_best_pass(p, ball, pitch, teammates, opponents)
                if bp is not None and bp[0] > 8.0:
                    _, pwr, az, elev, spin = bp
                else:
                    pwr, az, elev, spin = _evaluate_dribble_or_clear(p, ball, pitch, opponents, urgent_clear=True)
                actions.append(_make_action(0.5, 0.0, False, True, pwr, az, elev, spin))
                continue

            # Sweep loose ball inside box if GK is clearly closest
            gk_t, gk_ix, gk_iy, _, _ = mate_ints[i]
            if gk_ix < -hl + 4.8 and abs(gk_iy) < gw_half + 2.8 and gk_t < opp_best_t - 0.15 and gk_t < best_chaser_t:
                mx, my, sp = _move_to(p, gk_ix, gk_iy, stam > 0.10, damp=0.12, arrival_r=0.22)
                actions.append(_make_action(mx, my, sp))
                continue

            # Goal-line bisector positioning
            gk_x = -hl + 1.15 + _clamp((bx + hl) * 0.06, 0.0, 1.4)
            gk_y = _clamp(by * 0.42, -gw_half + 0.35, gw_half - 0.35)
            mx, my, sp = _move_to(p, gk_x, gk_y, abs(gk_y - p["y"]) > 1.2 and stam > 0.20, damp=0.16, arrival_r=0.30)
            actions.append(_make_action(mx, my, sp))
            continue

        # --- OUTFIELD BALL CARRIER / KICKER ---
        if can_kick:
            best_shot = _evaluate_best_shot(ball, pitch, opponents)
            if best_shot is not None and best_shot[1] >= 0.05 and not best_shot[6]:
                _, _, pwr, az, elev, spin, _ = best_shot
                actions.append(_make_action(1.0, 0.0, False, True, pwr, az, elev, spin))
                continue

            best_pass = _evaluate_best_pass(p, ball, pitch, teammates, opponents)
            in_danger = bx < -hl + 7.5
            if best_pass is not None and (best_pass[0] > 14.0 or (in_danger and best_pass[0] > 4.0)):
                _, pwr, az, elev, spin = best_pass
                actions.append(_make_action(math.cos(az), math.sin(az), False, True, pwr, az, elev, spin))
                continue

            pwr, az, elev, spin = _evaluate_dribble_or_clear(p, ball, pitch, opponents, urgent_clear=in_danger)
            actions.append(_make_action(math.cos(az), math.sin(az), stam > 0.18, True, pwr, az, elev, spin))
            continue

        # --- PRIMARY CHASER ---
        if i == chaser_idx:
            # Tackle check on ball-carrying opponent
            if p.get("tackle_cd", 0.0) <= 0.0 and not we_have_ball:
                for opp in opponents:
                    if opp.get("stun_timer", 0.0) <= 0.05:
                        if math.hypot(opp["x"] - p["x"], opp["y"] - p["y"]) <= 1.12 and math.hypot(opp["x"] - bx, opp["y"] - by) <= 1.5:
                            mx, my, _ = _move_to(p, opp["x"], opp["y"], True, damp=0.05, arrival_r=0.1)
                            actions.append(_make_action(mx, my, True, False, 0.0, 0.0, 0.0, 0.0, True))
                            break
                else:
                    _, ix, iy, _, _ = mate_ints[i]
                    mx, my, sp = _move_to(p, ix, iy, stam > 0.10, damp=0.12, arrival_r=0.22)
                    actions.append(_make_action(mx, my, sp))
                continue

            _, ix, iy, _, _ = mate_ints[i]
            mx, my, sp = _move_to(p, ix, iy, stam > 0.12, damp=0.12, arrival_r=0.22)
            actions.append(_make_action(mx, my, sp))
            continue

        # --- OFF-BALL SPACING & PASSING TRIANGLES ---
        if role == "DEF":
            lane_y = -0.36 * hw if rc == 0 else 0.36 * hw
            if we_have_ball:
                tx = _clamp(bx - 5.5, -hl + 4.0, 3.0)
                ty = _clamp(lane_y + 0.25 * by, -hw + 1.5, hw - 1.5)
            else:
                tx = _clamp(min(bx - 3.5, -hl + 7.0), -hl + 3.0, 0.0)
                ty = _clamp(lane_y * 0.7 + 0.45 * by, -hw + 1.5, hw - 1.5)
        elif role == "FWD":
            if we_have_ball:
                # Stretch defense & open opposite passing lane
                opp_side = -1.0 if by > 0.5 else 1.0
                tx = _clamp(max(bx + 6.5, 4.0), -2.0, hl - 2.2)
                ty = _clamp(opp_side * 0.35 * hw, -hw + 1.8, hw - 1.8)
            else:
                tx = _clamp(bx + 3.0, -hl + 6.0, hl - 4.0)
                ty = _clamp(-0.25 * by, -hw + 2.0, hw - 2.0)
        else:
            # MID: triangle support link
            if we_have_ball:
                tri_side = -1.0 if by >= 0.0 else 1.0
                tx = _clamp(bx + 3.2, -hl + 5.0, hl - 3.5)
                ty = _clamp(by + tri_side * 5.2, -hw + 1.6, hw - 1.6)
            else:
                tx = _clamp(bx - 2.8, -hl + 5.0, hl - 5.0)
                ty = _clamp(by * 0.55, -hw + 1.8, hw - 1.8)

        d_t = math.hypot(tx - p["x"], ty - p["y"])
        want_sp = d_t > 4.5 and stam > 0.35
        mx, my, sp = _move_to(p, tx, ty, want_sp, damp=0.15, arrival_r=0.55)
        actions.append(_make_action(mx, my, sp))

    return actions


def decide(obs):
    teammates = obs.get("teammates", [])
    if not teammates:
        return []
    if obs.get("mode") == "1v1" or len(teammates) == 1:
        return _decide_1v1(obs)
    return _decide_5v5(obs)
