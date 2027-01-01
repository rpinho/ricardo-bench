import math


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _hypot(dx, dy):
    return math.hypot(dx, dy)


def _dist_point_to_seg(px, py, ax, ay, bx, by):
    vx = bx - ax
    vy = by - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq < 1e-9:
        return math.hypot(px - ax, py - ay), 0.0
    t = ((px - ax) * vx + (py - ay) * vy) / seg_len_sq
    t = _clamp(t, 0.0, 1.0)
    cx = ax + t * vx
    cy = ay + t * vy
    return math.hypot(px - cx, py - cy), t


def _predict_ball(ball, half_len, half_wid, steps=36, dt=1.0 / 30.0):
    x = ball["x"]
    y = ball["y"]
    z = ball["z"]
    vx = ball["vx"]
    vy = ball["vy"]
    vz = ball["vz"]
    spin = ball.get("spin", 0.0)
    traj = []
    g = 9.81
    drag = 0.015
    magnus_k = 0.0085

    for i in range(1, steps + 1):
        spd = math.hypot(vx, vy)
        if spd > 1e-4:
            # Spin > 0 curves left (+y when moving +x)
            ax = -drag * vx - magnus_k * spin * vy
            ay = -drag * vy + magnus_k * spin * vx
        else:
            ax = 0.0
            ay = 0.0
        vx += ax * dt
        vy += ay * dt
        vz -= g * dt

        x += vx * dt
        y += vy * dt
        z += vz * dt

        if z < 0.0:
            z = -z * 0.62
            vz = abs(vz) * 0.62
            vx *= 0.94
            vy *= 0.94
            if vz < 0.35:
                vz = 0.0
                z = 0.0

        if y > half_wid:
            y = half_wid - (y - half_wid) * 0.7
            vy = -abs(vy) * 0.7
        elif y < -half_wid:
            y = -half_wid + (-half_wid - y) * 0.7
            vy = abs(vy) * 0.7

        traj.append((i * dt, x, y, z, vx, vy, vz))
    return traj


def _move_to(px, py, tx, ty, slow_radius=0.8):
    dx = tx - px
    dy = ty - py
    d = math.hypot(dx, dy)
    if d < 1e-5:
        return 0.0, 0.0, 0.0
    scale = 1.0 if d >= slow_radius else _clamp(d / slow_radius, 0.15, 1.0)
    return (dx / d) * scale, (dy / d) * scale, d


def _best_shot(px, py, half_len, goal_w, goal_h, opponents):
    gx = half_len + 0.15
    dist_goal = math.hypot(gx - px, -py)
    if dist_goal < 1.0:
        dist_goal = 1.0

    # Locate opponent GK or deepest defender
    gk_opp = None
    best_x = -1e9
    for opp in opponents:
        if opp.get("role") == "GK":
            gk_opp = opp
            break
        if opp["x"] > best_x:
            best_x = opp["x"]
            gk_opp = opp

    best_score = -1e9
    best_az = math.atan2(-py, gx - px)
    best_pow = 1.0
    best_elev = 0.18
    best_spin = 0.0

    target_ys = (-goal_w * 0.40, -goal_w * 0.24, 0.0, goal_w * 0.24, goal_w * 0.40)
    spins = (-0.85, -0.45, 0.0, 0.45, 0.85)
    t_flight = _clamp(dist_goal / 20.5, 0.15, 1.15)

    for ty in target_ys:
        for sp in spins:
            # Compensate initial aim for Magnus lateral curve
            # spin > 0 bends +y, so aim slightly -y to land at ty
            curve_offset = 1.65 * sp * (t_flight * t_flight)
            aim_y = ty - curve_offset
            if abs(aim_y) > goal_w * 0.85 and dist_goal > 6.0:
                # Avoid extreme wide aim that hits outside posts early
                pass
            az = math.atan2(aim_y - py, gx - px)

            # Evaluate clearance from all opponents along the curved path
            min_clear = 9.0
            for opp in opponents:
                if opp.get("stun_timer", 0.0) > 0.25:
                    continue
                d_seg, t_frac = _dist_point_to_seg(opp["x"], opp["y"], px, py, gx, aim_y)
                if 0.03 < t_frac < 0.98:
                    # Estimate curved lateral offset at t_frac
                    lat_bend = curve_offset * (t_frac * t_frac)
                    # Approximate perpendicular distance to curved arc
                    arc_y = py + (aim_y - py) * t_frac + lat_bend
                    arc_x = px + (gx - px) * t_frac
                    d_arc = math.hypot(opp["x"] - arc_x, opp["y"] - arc_y)
                    # GK can dive ~1.6m
                    reach = 1.45 if opp.get("role") == "GK" else 0.85
                    clear = d_arc - reach
                    if clear < min_clear:
                        min_clear = clear

            corner_bonus = abs(ty) / (goal_w * 0.45) * 0.65
            gk_bonus = 0.0
            if gk_opp is not None:
                gk_bonus = _clamp(abs(ty - gk_opp["y"]) * 0.45, 0.0, 1.5)

            # Penalize huge spin at very close range
            spin_penalty = 0.15 * abs(sp) if dist_goal < 6.5 else 0.0
            score = min_clear * 2.2 + corner_bonus + gk_bonus - spin_penalty

            if score > best_score:
                best_score = score
                best_az = az
                best_spin = sp
                if dist_goal < 7.0:
                    best_elev = 0.14
                    best_pow = 0.92
                elif dist_goal < 14.0:
                    best_elev = 0.22
                    best_pow = 1.0
                else:
                    best_elev = 0.30
                    best_pow = 1.0

    return best_score, best_az, best_pow, best_elev, best_spin


def _best_pass(me_idx, me, teammates, opponents, half_len, half_wid):
    px, py = me["x"], me["y"]
    best_score = -1e9
    best_az = 0.0
    best_pow = 0.7
    best_elev = 0.08

    # Pressure on carrier
    nearest_opp = 99.0
    for opp in opponents:
        d = math.hypot(opp["x"] - px, opp["y"] - py)
        if d < nearest_opp:
            nearest_opp = d

    for idx, tm in enumerate(teammates):
        if idx == me_idx:
            continue
        if tm.get("stun_timer", 0.0) > 0.2:
            continue
        if tm.get("role") == "GK" and px > -half_len * 0.45:
            continue

        tx, ty = tm["x"], tm["y"]
        d = math.hypot(tx - px, ty - py)
        if d < 2.2 or d > 28.0:
            continue

        # Lead the teammate
        t_lead = _clamp(d / 16.0, 0.1, 0.9)
        lx = _clamp(tx + tm["vx"] * t_lead * 0.65, -half_len + 1.0, half_len - 1.0)
        ly = _clamp(ty + tm["vy"] * t_lead * 0.65, -half_wid + 0.8, half_wid - 0.8)

        # Check passing lane clearance
        lane_clear = 9.0
        for opp in opponents:
            d_seg, t_frac = _dist_point_to_seg(opp["x"], opp["y"], px, py, lx, ly)
            if 0.08 < t_frac < 0.96:
                if d_seg < lane_clear:
                    lane_clear = d_seg

        if lane_clear < 1.15:
            continue

        # Space around receiver
        rec_space = 9.0
        for opp in opponents:
            do = math.hypot(opp["x"] - lx, opp["y"] - ly)
            if do < rec_space:
                rec_space = do

        prog = (lx - px) * 0.45
        # Allow safe outlet pass if under pressure
        if nearest_opp < 2.4 and lx > px - 4.0:
            prog += 1.8

        goal_prox = max(0.0, (lx + half_len) / (2.0 * half_len)) * 2.0
        score = prog + goal_prox + _clamp(lane_clear, 0.0, 4.0) * 0.8 + _clamp(rec_space, 0.0, 4.0) * 0.6

        if score > best_score:
            best_score = score
            best_az = math.atan2(ly - py, lx - px)
            best_pow = _clamp(0.38 + d / 26.0, 0.42, 0.95)
            best_elev = 0.06 if d < 12.0 else 0.16

    return best_score, best_az, best_pow, best_elev


def _dribble_azimuth(px, py, opponents, half_len, half_wid):
    # Base direction toward opponent goal
    gx = half_len
    gy = 0.0
    vx = gx - px
    vy = gy - py
    d = math.hypot(vx, vy)
    if d > 1e-5:
        vx /= d
        vy /= d
    else:
        vx, vy = 1.0, 0.0

    # Repel away from nearby opponents in front
    for opp in opponents:
        dx = opp["x"] - px
        dy = opp["y"] - py
        do = math.hypot(dx, dy)
        if 0.1 < do < 4.5 and dx > -1.0:
            w = (4.5 - do) / 4.5
            vx -= (dx / do) * 0.85 * w
            vy -= (dy / do) * 1.15 * w

    # Keep inside pitch boundaries
    if py > half_wid - 2.0:
        vy -= 0.7
    elif py < -half_wid + 2.0:
        vy += 0.7

    return math.atan2(vy, vx)


def decide(obs):
    pitch = obs["pitch"]
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    gw = pitch["goal_width"]
    gh = pitch["goal_height"]
    dt = obs.get("dt", 1.0 / 30.0)

    ball = obs["ball"]
    bx, by, bz = ball["x"], ball["y"], ball["z"]
    bvx, bvy = ball["vx"], ball["vy"]
    teammates = obs["teammates"]
    opponents = obs["opponents"]

    n_tm = len(teammates)
    if n_tm == 0:
        return []

    traj = _predict_ball(ball, hl, hw, steps=36, dt=dt)

    # Identify best interception point for each teammate
    intercepts = []
    for tm in teammates:
        px, py = tm["x"], tm["y"]
        best_t = 1.2
        best_ix, best_iy = bx, by
        # Also check current ball
        cur_d = math.hypot(bx - px, by - py)
        if cur_d < 1.2 and bz <= 1.35:
            best_t = cur_d / 6.5
            best_ix, best_iy = bx, by
        else:
            for t, tx, ty, tz, _, _, _ in traj:
                if tz > 1.35:
                    continue
                d = math.hypot(tx - px, ty - py)
                req_v = d / max(t, 0.05)
                max_v = 7.1 if tm["stamina"] > 0.15 else 4.9
                if req_v <= max_v:
                    best_t = t
                    best_ix, best_iy = tx, ty
                    break
            else:
                # Fallback to last low trajectory point or current ball
                _, lx, ly, lz, _, _, _ = traj[min(14, len(traj) - 1)]
                best_ix = _clamp(lx, -hl + 0.5, hl - 0.5)
                best_iy = _clamp(ly, -hw + 0.5, hw - 0.5)
                best_t = math.hypot(best_ix - px, best_iy - py) / 5.5
        if tm.get("stun_timer", 0.0) > 0.05:
            best_t += tm["stun_timer"] + 0.5
        intercepts.append((best_t, best_ix, best_iy))

    # Closest opponent time to ball
    opp_best_t = 9.0
    for opp in opponents:
        do = math.hypot(opp["x"] - bx, opp["y"] - by)
        to = do / 6.5 + opp.get("stun_timer", 0.0)
        if to < opp_best_t:
            opp_best_t = to

    # Choose primary outfield chaser
    chaser_idx = -1
    best_chaser_t = 1e9
    outfield_indices = []
    gk_idx = -1
    for i, tm in enumerate(teammates):
        if tm.get("role") == "GK":
            gk_idx = i
        else:
            outfield_indices.append(i)
            t_i = intercepts[i][0]
            if tm.get("role") == "FWD":
                t_i -= 0.05
            if t_i < best_chaser_t:
                best_chaser_t = t_i
                chaser_idx = i

    if chaser_idx == -1:
        chaser_idx = 0

    we_have_control = best_chaser_t <= opp_best_t + 0.15

    # Assign left/right channels for the two DEFs deterministically by y
    def_indices = [i for i in outfield_indices if teammates[i].get("role") == "DEF"]
    def_sides = {}
    if len(def_indices) == 2:
        i0, i1 = def_indices[0], def_indices[1]
        if teammates[i0]["y"] >= teammates[i1]["y"]:
            def_sides[i0] = 1.0
            def_sides[i1] = -1.0
        else:
            def_sides[i0] = -1.0
            def_sides[i1] = 1.0
    elif len(def_indices) == 1:
        def_sides[def_indices[0]] = -1.0 if by > 0.0 else 1.0

    # Ball crossing prediction for GK
    shot_incoming = False
    cross_y = by
    cross_z = bz
    cross_t = 9.0
    if bvx < -1.5:
        for t, tx, ty, tz, _, _, _ in traj:
            if tx <= -hl + 1.4:
                shot_incoming = True
                cross_y = ty
                cross_z = tz
                cross_t = t
                break

    actions = []
    for i, tm in enumerate(teammates):
        role = tm.get("role", "MID")
        px, py = tm["x"], tm["y"]
        stamina = tm.get("stamina", 1.0)
        kick_cd = tm.get("kick_cd", 0.0)
        tackle_cd = tm.get("tackle_cd", 0.0)
        dive_timer = tm.get("dive_timer", 0.0)

        dist_ball = math.hypot(bx - px, by - py)
        can_kick = dist_ball <= 0.91 and bz <= 1.35 and kick_cd <= 0.0

        move_x = 0.0
        move_y = 0.0
        sprint = False
        kick = False
        kick_power = 0.0
        kick_azimuth = 0.0
        kick_elevation = 0.0
        kick_spin = 0.0
        tackle = False
        dive = False
        dive_y = 0.0

        if role == "GK":
            # Goalkeeper logic
            gk_x = -hl + 1.05
            if bx < -hl + 7.5 and by * by < (gw * 0.85) ** 2 and best_chaser_t > 0.5:
                # Come out slightly to narrow angle
                gk_x = _clamp(-hl + 1.0 + max(0.0, (bx + hl - 2.0) * 0.25), -hl + 0.8, -hl + 3.2)

            if shot_incoming and abs(cross_y) < gw * 0.65:
                gk_y = _clamp(cross_y, -gw * 0.45, gw * 0.45)
            else:
                gk_y = _clamp(by * 0.36, -gw * 0.44, gw * 0.44)

            # Sweep if ball is loose inside 6-yard area and GK is closest
            if bx < -hl + 4.8 and abs(by) < gw * 0.85 and best_chaser_t > dist_ball / 6.0:
                _, ix, iy = intercepts[i]
                gk_x = _clamp(ix, -hl + 0.4, -hl + 5.0)
                gk_y = _clamp(iy, -gw * 0.9, gw * 0.9)

            move_x, move_y, d_tgt = _move_to(px, py, gk_x, gk_y, slow_radius=0.45)
            sprint = (d_tgt > 1.0 or shot_incoming) and stamina > 0.08

            # GK Dive check
            if shot_incoming and cross_t <= 0.42 and dive_timer <= 0.0:
                if abs(cross_y) <= gw * 0.55 + 0.4 and cross_z <= 2.2:
                    dy_save = cross_y - py
                    if 0.55 <= abs(dy_save) <= 2.1:
                        dive = True
                        dive_y = 1.0 if dy_save > 0.0 else -1.0

            # GK Kick / Clear
            if can_kick:
                kick = True
                p_score, p_az, p_pow, p_elev = _best_pass(i, tm, teammates, opponents, hl, hw)
                if p_score > 0.5:
                    kick_azimuth = p_az
                    kick_power = p_pow
                    kick_elevation = p_elev
                else:
                    # Safe high clear toward wide flank
                    flank_y = hw * 0.65 if py >= 0.0 else -hw * 0.65
                    kick_azimuth = math.atan2(flank_y - py, 14.0)
                    kick_power = 1.0
                    kick_elevation = 0.42
                    kick_spin = 0.0

        else:
            # Outfield player positioning
            if i == chaser_idx:
                _, tx, ty = intercepts[i]
                tx = _clamp(tx, -hl + 0.4, hl - 0.4)
                ty = _clamp(ty, -hw + 0.4, hw - 0.4)
                move_x, move_y, d_tgt = _move_to(px, py, tx, ty, slow_radius=0.45)
                sprint = d_tgt > 0.9 and stamina > 0.10
            else:
                if role == "FWD":
                    tx = _clamp(max(bx + 5.0, 3.5), -2.0, hl - 2.3)
                    # Drift to open half-space away from ball y and nearest defender
                    ty = -4.6 if by > 1.2 else (4.6 if by < -1.2 else (3.8 if (obs["tick"] // 90) % 2 == 0 else -3.8))
                    if not we_have_control and bx < -4.0:
                        tx = _clamp(bx + 7.5, -5.0, 6.0)
                        ty = _clamp(-by * 0.4, -5.5, 5.5)
                elif role == "MID":
                    if we_have_control:
                        tx = _clamp(bx - 3.2, -hl + 5.5, hl - 4.5)
                        ty = -4.2 if by > 1.5 else (4.2 if by < -1.5 else 0.0)
                    else:
                        # Screen central lane between ball and our goal
                        tx = _clamp(bx * 0.55 - 3.5, -hl + 5.0, 4.0)
                        ty = _clamp(by * 0.55, -hw + 2.5, hw - 2.5)
                else:
                    # DEF
                    side = def_sides.get(i, 1.0)
                    if we_have_control:
                        tx = _clamp(bx - 8.5, -hl + 4.5, 2.5)
                        ty = _clamp(side * 4.5 + by * 0.2, -hw + 2.0, hw - 2.0)
                    else:
                        # Goal-side defensive shape
                        tx = _clamp(bx - 5.5, -hl + 3.2, 0.5)
                        ty = _clamp(by * 0.45 + side * 3.0, -hw + 1.8, hw - 1.8)

                # Anti-clumping separation from teammates
                for j, other in enumerate(teammates):
                    if j == i:
                        continue
                    dx_o = px - other["x"]
                    dy_o = py - other["y"]
                    d_o = math.hypot(dx_o, dy_o)
                    if 0.05 < d_o < 2.6:
                        push = (2.6 - d_o) / 2.6 * 1.5
                        tx += (dx_o / d_o) * push
                        ty += (dy_o / d_o) * push

                tx = _clamp(tx, -hl + 0.8, hl - 0.8)
                ty = _clamp(ty, -hw + 0.8, hw - 0.8)
                move_x, move_y, d_tgt = _move_to(px, py, tx, ty, slow_radius=0.9)
                recovering = (not we_have_control) and (px > bx + 1.5)
                breakaway = we_have_control and role == "FWD" and d_tgt > 2.2
                sprint = ((d_tgt > 2.5 and stamina > 0.28) or (recovering and stamina > 0.14) or (breakaway and stamina > 0.22))

            # Outfield kick decision
            if can_kick:
                kick = True
                dist_to_goal = math.hypot(hl - px, -py)
                s_score, s_az, s_pow, s_elev, s_spin = _best_shot(px, py, hl, gw, gh, opponents)
                p_score, p_az, p_pow, p_elev = _best_pass(i, tm, teammates, opponents, hl, hw)

                nearest_opp = 99.0
                for opp in opponents:
                    do = math.hypot(opp["x"] - px, opp["y"] - py)
                    if do < nearest_opp:
                        nearest_opp = do

                # Shoot if in range with a clean look
                if (dist_to_goal < 16.5 and s_score > 0.4) or (dist_to_goal < 11.0 and s_score > -0.6):
                    kick_azimuth = s_az
                    kick_power = s_pow
                    kick_elevation = s_elev
                    kick_spin = s_spin
                elif p_score > 1.2 and (nearest_opp < 3.0 or p_score > 2.4):
                    kick_azimuth = p_az
                    kick_power = p_pow
                    kick_elevation = p_elev
                    kick_spin = 0.0
                elif px < -hl * 0.35 and nearest_opp < 2.2:
                    # Emergency clear up the flank
                    flank_y = hw * 0.6 if py >= 0.0 else -hw * 0.6
                    kick_azimuth = math.atan2(flank_y - py, 14.0)
                    kick_power = 0.96
                    kick_elevation = 0.38
                    kick_spin = 0.0
                else:
                    # Controlled dribble forward into open space
                    kick_azimuth = _dribble_azimuth(px, py, opponents, hl, hw)
                    kick_power = 0.26 if nearest_opp > 2.5 else 0.34
                    kick_elevation = 0.02
                    kick_spin = 0.0

            # Tackle check
            if tackle_cd <= 0.0 and not can_kick:
                for opp in opponents:
                    if opp.get("stun_timer", 0.0) > 0.1:
                        continue
                    d_opp = math.hypot(opp["x"] - px, opp["y"] - py)
                    d_opp_ball = math.hypot(opp["x"] - bx, opp["y"] - by)
                    if d_opp <= 1.12 and d_opp_ball <= 1.45:
                        tackle = True
                        break

        actions.append({
            "move_x": float(_clamp(move_x, -1.0, 1.0)),
            "move_y": float(_clamp(move_y, -1.0, 1.0)),
            "sprint": bool(sprint),
            "kick": bool(kick),
            "kick_power": float(_clamp(kick_power, 0.0, 1.0)),
            "kick_azimuth": float(kick_azimuth),
            "kick_elevation": float(_clamp(kick_elevation, 0.0, 1.0)),
            "kick_spin": float(_clamp(kick_spin, -1.0, 1.0)),
            "tackle": bool(tackle),
            "dive": bool(dive),
            "dive_y": float(_clamp(dive_y, -1.0, 1.0)),
        })

    return actions
