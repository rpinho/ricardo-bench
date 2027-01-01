import math


def _clamp(v, lo, hi):
    if not math.isfinite(v):
        return lo
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _safe_float(v, default=0.0):
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _dist2(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def _norm2(x, y):
    d = math.hypot(x, y)
    if d < 1e-9 or not math.isfinite(d):
        return 0.0, 0.0, 0.0
    return x / d, y / d, d


def _sign(v):
    return 1.0 if v >= 0.0 else -1.0


def _make_action(
    move_x=0.0,
    move_y=0.0,
    sprint=False,
    kick=False,
    kick_power=0.0,
    kick_azimuth=0.0,
    kick_elevation=0.0,
    kick_spin=0.0,
    tackle=False,
    dive=False,
    dive_y=0.0,
):
    mx = _safe_float(move_x, 0.0)
    my = _safe_float(move_y, 0.0)
    mag = math.hypot(mx, my)
    if mag > 1.0:
        mx /= mag
        my /= mag
    az = _safe_float(kick_azimuth, 0.0)
    az = math.atan2(math.sin(az), math.cos(az))
    return {
        "move_x": _clamp(mx, -1.0, 1.0),
        "move_y": _clamp(my, -1.0, 1.0),
        "sprint": bool(sprint),
        "kick": bool(kick),
        "kick_power": _clamp(_safe_float(kick_power, 0.0), 0.0, 1.0),
        "kick_azimuth": _clamp(az, -math.pi, math.pi),
        "kick_elevation": _clamp(_safe_float(kick_elevation, 0.0), 0.0, 1.0),
        "kick_spin": _clamp(_safe_float(kick_spin, 0.0), -1.0, 1.0),
        "tackle": bool(tackle),
        "dive": bool(dive),
        "dive_y": _clamp(_safe_float(dive_y, 0.0), -1.0, 1.0),
    }


def _steer_to(p, tx, ty, damp=0.0, slow_radius=0.0):
    px = p["x"]
    py = p["y"]
    dx = tx - px - damp * p["vx"]
    dy = ty - py - damp * p["vy"]
    nx, ny, dist = _norm2(dx, dy)
    if dist < 0.06:
        return 0.0, 0.0
    if slow_radius > 0.0 and dist < slow_radius:
        scale = _clamp(dist / slow_radius, 0.12, 1.0)
        return nx * scale, ny * scale
    return nx, ny


def _predict_ball(ball, pitch, dt, steps=48):
    half_w = pitch["half_width"]
    x = ball["x"]
    y = ball["y"]
    z = ball["z"]
    vx = ball["vx"]
    vy = ball["vy"]
    vz = ball["vz"]
    spin = ball["spin"]

    traj = [(0.0, x, y, z, vx, vy, vz)]
    g = 9.81
    ball_r = 0.11
    k_magnus = 0.0072
    air_drag = max(0.0, 1.0 - 0.16 * dt)
    ground_drag = max(0.0, 1.0 - 0.90 * dt)
    spin_drag = max(0.0, 1.0 - 0.95 * dt)

    t = 0.0
    for _ in range(steps):
        t += dt
        ax_m = -k_magnus * spin * vy
        ay_m = k_magnus * spin * vx
        vx = (vx + ax_m * dt) * air_drag
        vy = (vy + ay_m * dt) * air_drag
        vz = (vz - g * dt) * air_drag

        x += vx * dt
        y += vy * dt
        z += vz * dt

        if z < ball_r:
            z = ball_r
            if vz < -0.55:
                vz = -vz * 0.62
            else:
                vz = 0.0
            vx *= ground_drag
            vy *= ground_drag
            spin *= spin_drag

        if y > half_w + 1.5:
            y = half_w + 1.5
            if vy > 0.0:
                vy *= -0.5
        elif y < -(half_w + 1.5):
            y = -(half_w + 1.5)
            if vy < 0.0:
                vy *= -0.5

        traj.append((t, x, y, z, vx, vy, vz))
    return traj


def _best_intercept(p, traj, is_gk=False):
    px = p["x"]
    py = p["y"]
    pvx = p["vx"]
    pvy = p["vy"]
    delay = max(p["stun_timer"], p["dive_timer"], 0.0)
    stamina = p["stamina"]
    v_eff = 6.95 if stamina > 0.12 else 4.70
    max_z = 2.05 if is_gk else 1.35
    reach = 0.98 if is_gk else 0.86

    n = len(traj)
    for idx in range(n):
        if idx > 6 and (idx & 1) == 1 and idx != n - 1:
            continue
        t, bx, by, bz, _, _, _ = traj[idx]
        if bz > max_z:
            continue
        eff_t = t - delay
        if eff_t < 0.0:
            if t == 0.0:
                d0 = _dist2(px, py, bx, by)
                if d0 <= reach and delay <= 0.01:
                    return 0.0, bx, by, bz
            continue
        # Account modestly for current velocity along target direction
        lead_x = px + pvx * min(eff_t, 0.14)
        lead_y = py + pvy * min(eff_t, 0.14)
        d = _dist2(lead_x, lead_y, bx, by)
        if d <= reach + v_eff * eff_t:
            return t, bx, by, bz

    t_last, bx, by, bz, _, _, _ = traj[-1]
    d_last = _dist2(px, py, bx, by)
    est_t = delay + max(t_last, d_last / max(v_eff, 1.0))
    return est_t, bx, by, bz


def _can_kick_now(p, ball, dt):
    if p["kick_cd"] > 0.001 or p["stun_timer"] > 0.001 or p["dive_timer"] > 0.001:
        return False
    bx = ball["x"]
    by = ball["y"]
    bz = ball["z"]
    d_now = _dist2(p["x"], p["y"], bx, by)
    if d_now <= 0.92 and bz <= 1.35:
        return True
    # Next-tick check for move-before-kick ordering without risking distant whiffs
    nx = p["x"] + p["vx"] * dt
    ny = p["y"] + p["vy"] * dt
    nbx = bx + ball["vx"] * dt
    nby = by + ball["vy"] * dt
    nbz = max(0.11, bz + ball["vz"] * dt - 0.5 * 9.81 * dt * dt)
    if _dist2(nx, ny, nbx, nby) <= 0.88 and nbz <= 1.32 and d_now <= 1.08:
        return True
    return False


def _ray_crosses_own_goal(bx, by, az, half_l, goal_hw):
    ca = math.cos(az)
    if ca >= -0.05:
        return False
    tx = -half_l - bx
    if tx > 0.0:
        return False
    t = tx / ca
    if t < 0.0 or t > 26.0:
        return False
    y_hit = by + t * math.sin(az)
    return abs(y_hit) <= goal_hw + 1.65


def _solve_elevation(dist, z0, z_target, power):
    max_el = 46.0 * math.pi / 180.0
    max_sin = math.sin(max_el) * 0.97
    v0 = max(4.5, power * 22.0)
    t_est = dist / max(v0 * 0.91, 2.0)
    vz = (z_target - z0 + 0.5 * 9.81 * t_est * t_est) / max(t_est, 0.08)
    sin_el = _clamp(vz / v0, 0.0, max_sin)
    el_rad = math.asin(sin_el)

    # One refinement iteration
    vx_est = max(2.0, v0 * math.cos(el_rad) * 0.92)
    t_ref = dist / vx_est
    vz_ref = (z_target - z0 + 0.5 * 9.81 * t_ref * t_ref) / max(t_ref, 0.08)
    sin_el2 = _clamp(vz_ref / v0, 0.0, max_sin)
    el_rad = math.asin(sin_el2)
    t_final = dist / max(2.0, v0 * math.cos(el_rad) * 0.92)
    z_end = z0 + v0 * math.sin(el_rad) * t_final - 0.5 * 9.81 * t_final * t_final
    return _clamp(el_rad / max_el, 0.0, 1.0), t_final, z_end, v0 * math.sin(el_rad)


def _find_opp_gk(opponents, half_l):
    if not opponents:
        return None
    for opp in opponents:
        if opp["role"] == "GK":
            return opp
    best = opponents[0]
    for opp in opponents[1:]:
        if opp["x"] > best["x"]:
            best = opp
    if best["x"] > half_l - 8.5:
        return best
    return None


def _evaluate_shot(ball, opponents, pitch, carrier):
    half_l = pitch["half_length"]
    goal_hw = pitch["goal_width"] * 0.5
    goal_h = pitch["goal_height"]
    bx = ball["x"]
    by = ball["y"]
    bz = ball["z"]

    opp_gk = _find_opp_gk(opponents, half_l)
    dist_center = _dist2(bx, by, half_l, 0.0)

    # Allow long open-net shots if GK is far off line; otherwise require reasonable range
    gk_far_out = (opp_gk is None) or (opp_gk["x"] < half_l - 5.5) or (abs(opp_gk["y"]) > goal_hw + 2.2)
    max_range = half_l * 1.38 if gk_far_out else half_l * 1.02
    if dist_center > max_range or bx < (-half_l * 0.35 if gk_far_out else -2.5):
        return -1.0, None

    # Tight byline angle check
    dx_goal = max(0.35, half_l - bx)
    if dx_goal < 2.2 and abs(by) > goal_hw + 3.0:
        return -1.0, None

    safe_hw = max(0.55, goal_hw - 0.40)
    aim_hw = max(0.45, goal_hw - 0.52)

    y_fracs = (-0.96, -0.68, -0.34, 0.0, 0.34, 0.68, 0.96)
    spin_opts = (0.0, 0.72, -0.72)
    z_opts = (0.30, min(goal_h - 0.55, 1.48))

    best_score = -1e9
    best_cmd = None

    # Estimate GK position
    gk_x = opp_gk["x"] if opp_gk is not None else half_l + 5.0
    gk_y = opp_gk["y"] if opp_gk is not None else 0.0
    gk_stun = opp_gk["stun_timer"] if opp_gk is not None else 9.0
    gk_dive = opp_gk["dive_timer"] if opp_gk is not None else 0.0

    # Standard driven & curved shots
    for yf in y_fracs:
        ty = yf * safe_hw
        for z_targ in z_opts:
            for spin in spin_opts:
                if dist_center < 5.2 and spin != 0.0:
                    continue
                power = 0.98 if dist_center > 7.5 else _clamp(0.76 + 0.03 * dist_center, 0.76, 0.96)
                v0 = power * 22.0
                d_raw = _dist2(bx, by, half_l, ty)
                t_approx = d_raw / max(v0 * 0.92, 4.0)
                # Magnus lateral displacement estimate (+spin bends +y when going +x)
                est_bend = 0.5 * (0.0072 * (spin * 28.0) * v0) * t_approx * t_approx
                comp = _clamp(est_bend * 0.68, -0.72, 0.72)
                y_aim = _clamp(ty - comp, -aim_hw, aim_hw)
                y_pred_end = y_aim + est_bend

                # Keep predicted curved endpoint safely inside posts
                if abs(y_pred_end) > goal_hw - 0.22:
                    continue

                az = math.atan2(y_aim - by, half_l - bx)
                d_aim = _dist2(bx, by, half_l, y_aim)
                elev, t_goal, z_end, vz0 = _solve_elevation(d_aim, bz, z_targ, power)
                if z_end > goal_h - 0.28 or z_end < 0.08:
                    continue

                # Check outfielder blocks along curved trajectory
                blocked_pen = 0.0
                for opp in opponents:
                    if opp is opp_gk:
                        continue
                    ox = opp["x"]
                    oy = opp["y"]
                    if ox < bx - 0.5 or ox > half_l + 0.5:
                        continue
                    u = (ox - bx) / max(half_l - bx, 0.5)
                    if u <= 0.04 or u >= 0.99:
                        continue
                    t_u = u * t_goal
                    z_u = bz + vz0 * t_u - 0.5 * 9.81 * t_u * t_u
                    if z_u > 1.38:
                        continue
                    y_u = by + u * (y_aim - by) + (u * u) * est_bend
                    d_opp = abs(oy - y_u)
                    # Also check 2D distance along segment
                    opp_reach = 0.78 + 3.8 * max(0.0, t_u - 0.08)
                    if d_opp < opp_reach:
                        severity = (opp_reach - d_opp) / max(opp_reach, 0.5)
                        blocked_pen = max(blocked_pen, 0.65 + 0.85 * severity)

                # Check GK save chance at GK's x plane
                gk_bonus = 0.55
                if opp_gk is not None and gk_x > bx and gk_x <= half_l + 0.8:
                    u_gk = _clamp((gk_x - bx) / max(half_l - bx, 0.5), 0.05, 1.0)
                    t_gk = u_gk * t_goal
                    y_gk = by + u_gk * (y_aim - by) + (u_gk * u_gk) * est_bend
                    z_gk = bz + vz0 * t_gk - 0.5 * 9.81 * t_gk * t_gk
                    dy_gk = abs(y_gk - gk_y)
                    gk_eff_t = max(0.0, t_gk - max(gk_stun, gk_dive * 0.8, 0.08))
                    # GK can dive 1.68m laterally or run and reach
                    gk_reach = max(1.62, 4.9 * gk_eff_t + 0.65)
                    if gk_stun > 0.25 or gk_dive > 0.20:
                        gk_reach *= 0.45
                    if z_gk > 2.15 and z_end < goal_h - 0.25:
                        gk_bonus = 0.75
                    else:
                        margin = dy_gk - gk_reach
                        gk_bonus = _clamp(0.32 * margin, -0.75, 0.65)
                        # Bonus for bending away from GK
                        if spin != 0.0 and _sign(spin) == _sign(y_gk - gk_y):
                            gk_bonus += 0.10

                # Shot quality score
                angle_cos = (half_l - bx) / max(d_aim, 0.5)
                dist_score = _clamp(1.05 - 0.042 * d_aim, -0.25, 0.90)
                angle_score = _clamp((angle_cos - 0.35) * 0.65, -0.45, 0.42)
                corner_bonus = 0.14 * (abs(y_pred_end) / max(goal_hw, 1.0))
                speed_bonus = _clamp((0.85 - t_goal) * 0.22, -0.15, 0.18)
                top_corner_bonus = 0.06 if (z_targ > 1.0 and d_aim > 6.5) else 0.0

                score = dist_score + angle_score + gk_bonus + corner_bonus + speed_bonus + top_corner_bonus - blocked_pen
                if score > best_score:
                    best_score = score
                    best_cmd = (power, az, elev, spin)

    # Chip / lob shot when opponent GK has rushed far off their line
    if opp_gk is not None and gk_x < half_l - 3.6 and 6.0 <= dist_center <= 18.0:
        for ty in (-0.45 * safe_hw, 0.0, 0.45 * safe_hw):
            az = math.atan2(ty - by, half_l - bx)
            d_aim = _dist2(bx, by, half_l, ty)
            # Moderate power high arc so ball clears GK (>2.25m) and drops into goal (<1.7m)
            chip_power = _clamp(0.42 + 0.025 * d_aim, 0.52, 0.80)
            v0 = chip_power * 22.0
            el_rad = 0.66 * (46.0 * math.pi / 180.0)
            vx0 = v0 * math.cos(el_rad) * 0.91
            vz0 = v0 * math.sin(el_rad)
            t_goal = d_aim / max(vx0, 2.0)
            z_end = bz + vz0 * t_goal - 0.5 * 9.81 * t_goal * t_goal
            u_gk = _clamp((gk_x - bx) / max(half_l - bx, 0.5), 0.1, 0.95)
            t_gk = u_gk * t_goal
            z_gk = bz + vz0 * t_gk - 0.5 * 9.81 * t_gk * t_gk
            if 0.25 <= z_end <= goal_h - 0.35 and z_gk >= 2.25:
                score = 0.92 + 0.08 * (half_l - gk_x - 3.6) / 4.0
                if score > best_score:
                    best_score = score
                    best_cmd = (chip_power, az, 0.66, 0.0)

    return best_score, best_cmd


def _quick_shot_threat(x, y, opponents, pitch):
    half_l = pitch["half_length"]
    goal_hw = pitch["goal_width"] * 0.5
    d = _dist2(x, y, half_l, 0.0)
    if d > half_l * 0.95:
        return 0.0
    ang = (half_l - x) / max(d, 0.5)
    if ang < 0.35:
        return 0.0
    base = _clamp((1.0 - d / (half_l * 0.95)) * (0.4 + 0.6 * ang), 0.0, 1.0)
    opp_gk = _find_opp_gk(opponents, half_l)
    if opp_gk is not None:
        # Reward being on the opposite side of GK for open net finish
        if abs(y - opp_gk["y"]) > 1.8:
            base *= 1.25
    # Check if an opponent is tightly blocking immediately ahead
    for opp in opponents:
        if opp is opp_gk:
            continue
        if opp["x"] > x and _dist2(x, y, opp["x"], opp["y"]) < 2.3:
            base *= 0.65
    return _clamp(base, 0.0, 1.2)


def _evaluate_pass(ball, teammates, opponents, pitch, carrier_idx):
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    goal_hw = pitch["goal_width"] * 0.5
    bx = ball["x"]
    by = ball["y"]
    bz = ball["z"]
    carrier = teammates[carrier_idx]

    best_score = -1e9
    best_cmd = None
    best_recv_idx = -1

    nearest_opp_carrier = 99.0
    for opp in opponents:
        d = _dist2(carrier["x"], carrier["y"], opp["x"], opp["y"])
        if d < nearest_opp_carrier:
            nearest_opp_carrier = d

    for idx, tm in enumerate(teammates):
        if idx == carrier_idx:
            continue
        if tm["stun_timer"] > 0.15 or tm["dive_timer"] > 0.10:
            continue
        is_gk_recv = tm["role"] == "GK"
        if is_gk_recv and nearest_opp_carrier > 3.0:
            continue

        # Candidate target points for this receiver
        cand_pts = [(tm["x"] + tm["vx"] * 0.24, tm["y"] + tm["vy"] * 0.24, 0.0)]
        if not is_gk_recv:
            lead_x = _clamp(tm["x"] + 2.8, -half_l + 2.2, half_l - 2.0)
            lead_y = _clamp(tm["y"] + tm["vy"] * 0.42, -half_w + 1.3, half_w - 1.3)
            cand_pts.append((lead_x, lead_y, 0.10))
            # Cutback target near box when carrier is wide and deep
            if bx > half_l - 8.5 and abs(by) > 3.8 and tm["x"] > half_l - 10.0:
                cb_x = _clamp(tm["x"] + 1.0, half_l - 7.5, half_l - 2.4)
                cb_y = _clamp(tm["y"] * 0.78, -goal_hw - 1.5, goal_hw + 1.5)
                cand_pts.append((cb_x, cb_y, 0.14))

        for tx, ty, style_bonus in cand_pts:
            if abs(tx) > half_l - 1.1 or abs(ty) > half_w - 1.0:
                continue
            dist = _dist2(bx, by, tx, ty)
            if dist < 2.8 or dist > 26.0:
                continue
            az = math.atan2(ty - by, tx - bx)
            if _ray_crosses_own_goal(bx, by, az, half_l, goal_hw):
                continue

            # Pass speed calibrated to distance
            v_pass = _clamp(8.8 + 0.56 * dist, 10.5, 19.8)
            power = _clamp(v_pass / 22.0, 0.44, 0.92)
            t_pass = dist / max(v_pass * 0.90, 4.0)

            # Check ground lane vs lofted lane
            ground_margin = 99.0
            mid_blocked = False
            recv_opp_dist = 99.0
            for opp in opponents:
                ox = opp["x"]
                oy = opp["y"]
                d_end = _dist2(tx, ty, ox, oy)
                if d_end < recv_opp_dist:
                    recv_opp_dist = d_end
                # Sample points along pass lane
                for u in (0.22, 0.44, 0.66, 0.86):
                    px_u = bx + u * (tx - bx)
                    py_u = by + u * (ty - by)
                    t_u = u * t_pass
                    d_o = _dist2(px_u, py_u, ox, oy)
                    margin = d_o - (0.88 + 5.9 * max(0.0, t_u - 0.08))
                    if margin < ground_margin:
                        ground_margin = margin
                    if margin < 0.15 and 0.20 <= u <= 0.72:
                        mid_blocked = True

            # Can receiver actually beat opponents to (tx, ty)?
            tm_dist = _dist2(tm["x"], tm["y"], tx, ty)
            tm_t = tm_dist / (6.8 if tm["stamina"] > 0.15 else 4.7)
            recv_margin = recv_opp_dist - (tm_dist + 0.8)

            # Decide ground vs lofted pass
            use_loft = False
            elev = 0.02
            lane_margin = ground_margin
            if mid_blocked and dist >= 7.5 and recv_opp_dist > 2.2:
                # Try lofted pass over intermediate defender
                loft_power = _clamp(power + 0.08, 0.56, 0.95)
                loft_elev, t_loft, z_end, vz0 = _solve_elevation(dist, bz, 0.35, loft_power)
                # Ensure apex clears 1.55m over midfield while landing receivable
                t_mid = 0.5 * t_loft
                z_mid = bz + vz0 * t_mid - 0.5 * 9.81 * t_mid * t_mid
                if z_mid < 1.55 and loft_elev < 0.62:
                    loft_elev = _clamp(loft_elev + 0.16, 0.32, 0.62)
                    v_l = loft_power * 22.0
                    el_r = loft_elev * (46.0 * math.pi / 180.0)
                    t_loft = dist / max(v_l * math.cos(el_r) * 0.90, 3.0)
                    z_mid = bz + v_l * math.sin(el_r) * (0.5 * t_loft) - 0.5 * 9.81 * (0.25 * t_loft * t_loft)
                if z_mid >= 1.48:
                    # Only check near-start and near-end interception for lofted pass
                    loft_margin = 99.0
                    for opp in opponents:
                        for u in (0.14, 0.88):
                            px_u = bx + u * (tx - bx)
                            py_u = by + u * (ty - by)
                            t_u = u * t_loft
                            m = _dist2(px_u, py_u, opp["x"], opp["y"]) - (0.90 + 5.7 * max(0.0, t_u - 0.08))
                            if m < loft_margin:
                                loft_margin = m
                    if loft_margin > ground_margin + 0.45:
                        use_loft = True
                        power = loft_power
                        elev = loft_elev
                        lane_margin = loft_margin
                        t_pass = t_loft

            if lane_margin < -0.25:
                continue
            if tm_t > t_pass + 0.55:
                continue

            # Value of pass
            prog = (tx - bx) / max(half_l, 1.0)
            shot_val = _quick_shot_threat(tx, ty, opponents, pitch)
            space_val = _clamp((recv_opp_dist - 1.8) * 0.14, -0.35, 0.45)
            lane_val = _clamp(lane_margin * 0.22, -0.25, 0.42)
            relief_val = 0.28 if (nearest_opp_carrier < 2.8 and recv_opp_dist > 3.0) else 0.0
            switch_val = 0.12 if (abs(ty - by) > 6.0 and tx >= bx - 1.5) else 0.0
            gk_pen = -0.65 if is_gk_recv else 0.0
            own_box_pen = -0.45 if (tx < -half_l + 6.5 and abs(ty) < 5.5) else 0.0
            loft_pen = -0.06 if use_loft else 0.0
            recv_race_pen = -0.35 if recv_margin < 0.0 else 0.0

            score = (
                0.24
                + 0.46 * prog
                + 0.62 * shot_val
                + space_val
                + lane_val
                + relief_val
                + switch_val
                + style_bonus
                + gk_pen
                + own_box_pen
                + loft_pen
                + recv_race_pen
            )
            if score > best_score:
                best_score = score
                best_cmd = (power, az, elev, 0.0)
                best_recv_idx = idx

    return best_score, best_cmd, best_recv_idx


def _evaluate_dribble(ball, opponents, pitch, carrier):
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    goal_hw = pitch["goal_width"] * 0.5
    bx = ball["x"]
    by = ball["y"]

    # Ideal target slot shifts smoothly toward shooting zone
    aim_x = half_l - 4.2
    aim_y = _clamp(by * 0.48, -3.2, 3.2)
    base_az = math.atan2(aim_y - by, aim_x - bx)

    offsets = (0.0, 0.30, -0.30, 0.62, -0.62, 0.98, -0.98, 1.42, -1.42, 1.90, -1.90)
    best_score = -1e9
    best_cmd = (0.36, base_az, 0.0, 0.0)

    for off in offsets:
        az = base_az + off
        if _ray_crosses_own_goal(bx, by, az, half_l, goal_hw):
            continue
        ca = math.cos(az)
        sa = math.sin(az)
        nx = bx + 3.4 * ca
        ny = by + 3.4 * sa

        # Boundary safety
        if abs(nx) > half_l - 0.9 or abs(ny) > half_w - 0.9:
            continue
        edge_pen = 0.0
        if abs(nx) > half_l - 2.0:
            edge_pen += 0.25
        if abs(ny) > half_w - 2.0:
            edge_pen += 0.22

        # Opponent clearance along the dribble path
        min_opp = 99.0
        tackle_pen = 0.0
        for opp in opponents:
            d1 = _dist2(bx + 1.5 * ca, by + 1.5 * sa, opp["x"], opp["y"])
            d2 = _dist2(nx, ny, opp["x"], opp["y"])
            dm = min(d1, d2)
            if dm < min_opp:
                min_opp = dm
            if d1 < 1.85:
                tackle_pen += (1.85 - d1) * 0.55

        prog_val = 0.42 * ca
        center_val = 0.10 * (1.0 - abs(ny) / max(half_w, 1.0))
        space_val = _clamp((min_opp - 2.0) * 0.18, -0.65, 0.55)
        align_val = 0.06 * (math.cos(az - carrier["facing"]))
        score = 0.25 + prog_val + center_val + space_val + align_val - edge_pen - tackle_pen

        if score > best_score:
            best_score = score
            if min_opp > 5.2 and bx < half_l - 6.5:
                pwr = 0.45
            elif min_opp > 3.2:
                pwr = 0.37
            else:
                pwr = 0.31
            best_cmd = (pwr, az, 0.0, 0.0)

    return best_score, best_cmd


def _clearance_cmd(ball, opponents, pitch):
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    bx = ball["x"]
    by = ball["y"]

    # Prefer clearing forward and toward the less crowded flank
    best_az = 0.0
    best_val = -1e9
    angles = (-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75)
    for az in angles:
        ca = math.cos(az)
        sa = math.sin(az)
        tx = bx + 11.0 * ca
        ty = by + 11.0 * sa
        if abs(ty) > half_w - 0.6:
            edge_pen = 0.35
        else:
            edge_pen = 0.0
        min_d = 99.0
        for opp in opponents:
            if opp["x"] < bx - 0.5:
                continue
            # Perpendicular distance to ray up to 8m ahead
            dx = opp["x"] - bx
            dy = opp["y"] - by
            proj = dx * ca + dy * sa
            if 0.5 <= proj <= 8.5:
                perp = abs(-dx * sa + dy * ca)
                if perp < min_d:
                    min_d = perp
        # Favor clearing toward sideline when deep in our box
        wide_bonus = 0.20 if (bx < -half_l + 6.0 and _sign(sa) == _sign(by)) else 0.0
        val = 0.55 * ca + _clamp(min_d * 0.25, 0.0, 0.8) + wide_bonus - edge_pen
        if val > best_val:
            best_val = val
            best_az = az
    return 0.96, best_az, 0.38, 0.0


def _decide_gk(gk, gk_idx, ball, traj, teammates, opponents, pitch, dt, gk_it, opp_best_t, out_best_t):
    half_l = pitch["half_length"]
    goal_hw = pitch["goal_width"] * 0.5
    goal_h = pitch["goal_height"]
    bx = ball["x"]
    by = ball["y"]
    bz = ball["z"]

    # 1. If GK can kick right now, distribute cleanly or clear
    if _can_kick_now(gk, ball, dt):
        nearest_opp = 99.0
        for opp in opponents:
            d = _dist2(gk["x"], gk["y"], opp["x"], opp["y"])
            if d < nearest_opp:
                nearest_opp = d
        pass_score, pass_cmd, _ = _evaluate_pass(ball, teammates, opponents, pitch, gk_idx)
        if pass_cmd is not None and pass_score >= (0.38 if nearest_opp > 3.2 else 0.55):
            pwr, az, el, sp = pass_cmd
            mx, my = _steer_to(gk, bx, by)
            return _make_action(mx, my, True, True, pwr, az, el, sp)
        pwr, az, el, sp = _clearance_cmd(ball, opponents, pitch)
        mx, my = _steer_to(gk, bx, by)
        return _make_action(mx, my, True, True, pwr, az, el, sp)

    # 2. Shot trajectory crossing check for diving & shot-stopping
    save_x = max(-half_l + 0.65, min(gk["x"] + 0.25, -half_l + 2.4))
    cross_info = None
    prev = traj[0]
    for cur in traj[1:]:
        t0, x0, y0, z0, vx0, _, _ = prev
        t1, x1, y1, z1, vx1, _, _ = cur
        if vx1 < -0.8 and x0 >= save_x >= x1 and (x0 - x1) > 1e-6:
            alpha = (x0 - save_x) / (x0 - x1)
            tc = t0 + alpha * (t1 - t0)
            yc = y0 + alpha * (y1 - y0)
            zc = z0 + alpha * (z1 - z0)
            cross_info = (tc, yc, zc, vx1)
            break
        prev = cur

    # Also check goal-line crossing in case GK stepped behind or ball is already near line
    if cross_info is None and ball["vx"] < -1.5 and bx > -half_l and bx < -half_l + 8.0:
        t_est = (bx - (-half_l + 0.45)) / max(-ball["vx"], 1.0)
        if 0.01 <= t_est <= 0.65:
            yc = by + ball["vy"] * t_est
            zc = max(0.11, bz + ball["vz"] * t_est - 0.5 * 9.81 * t_est * t_est)
            cross_info = (t_est, yc, zc, ball["vx"])

    if cross_info is not None:
        tc, yc, zc, vxc = cross_info
        on_frame = abs(yc) <= goal_hw + 0.95 and zc <= goal_h + 0.55
        if on_frame:
            dy = yc - gk["y"]
            # Dive window: optimal reaction right before ball arrives
            if (
                gk["dive_timer"] <= 0.001
                and gk["stun_timer"] <= 0.001
                and 0.02 <= tc <= 0.36
                and vxc < -2.2
                and ((abs(dy) >= 0.46 and abs(dy) <= 2.35) or (zc >= 1.22 and abs(dy) <= 1.85))
            ):
                dive_dir = _clamp(dy / 0.80, -1.0, 1.0)
                if abs(dy) < 0.18:
                    dive_dir = 0.25 if dy >= 0.0 else -0.25
                mx, my = _steer_to(gk, save_x, _clamp(yc, -goal_hw, goal_hw))
                return _make_action(mx, my, True, False, 0.0, 0.0, 0.0, 0.0, False, True, dive_dir)

            # Sprint across to intercept incoming shot early
            if tc <= 1.35:
                tx = _clamp(save_x, -half_l + 0.75, -half_l + 1.55)
                ty = _clamp(yc, -goal_hw + 0.28, goal_hw - 0.28)
                mx, my = _steer_to(gk, tx, ty, damp=0.06, slow_radius=0.30)
                return _make_action(mx, my, True)

    # 3. Sweeper claim if ball is loose in our box and GK wins the race
    gk_t, ix, iy, _ = gk_it
    in_sweep_zone = (ix < -half_l + 5.8 and abs(iy) < 5.6) or (bx < -half_l + 4.8 and abs(by) < 4.8)
    if in_sweep_zone and gk_t <= opp_best_t + 0.15 and gk_t < out_best_t - 0.05:
        mx, my = _steer_to(gk, ix, iy)
        return _make_action(mx, my, True)

    # 4. Standard goal-arc angle-bisection positioning
    # Use short lookahead ball position so GK tracks fast lateral movement smoothly
    look = traj[min(6, len(traj) - 1)]
    lbx = look[1]
    lby = look[2]
    lbz = look[3]

    dx_g = max(0.6, lbx - (-half_l))
    dist_g = math.hypot(dx_g, lby)
    if lbz > 1.75 or ball["vz"] > 3.8:
        r_arc = 1.05
    else:
        r_arc = _clamp(0.95 + 0.075 * dist_g, 1.05, 2.30)
        # Drop closer when opponent is right near our box preparing a close shot
        if dist_g < 7.0:
            r_arc = min(r_arc, 1.45)

    ang = math.atan2(lby, dx_g)
    gx = -half_l + max(0.85, r_arc * math.cos(ang))
    gy = _clamp(r_arc * math.sin(ang) * 1.18, -goal_hw + 0.38, goal_hw - 0.38)
    mx, my = _steer_to(gk, gx, gy, damp=0.14, slow_radius=0.55)
    need_sprint = _dist2(gk["x"], gk["y"], gx, gy) > 1.35 and (bx < 4.0 or gk["stamina"] > 0.45)
    return _make_action(mx, my, need_sprint)


def _should_tackle(p, ball, opponents, can_kick_self):
    if p["tackle_cd"] > 0.001 or p["stun_timer"] > 0.001 or p["dive_timer"] > 0.001:
        return False
    if can_kick_self:
        return False
    bx = ball["x"]
    by = ball["y"]
    px = p["x"]
    py = p["y"]
    for opp in opponents:
        if opp["stun_timer"] > 0.25:
            continue
        d_p_opp = _dist2(px, py, opp["x"], opp["y"])
        if d_p_opp <= 1.12:
            d_opp_ball = _dist2(opp["x"], opp["y"], bx, by)
            if d_opp_ball <= 1.95:
                return True
    return False


def _assign_jobs(player_indices, teammates, jobs):
    # jobs: list of (tx, ty, preferred_roles_tuple, sprint_urgency)
    k = min(len(player_indices), len(jobs))
    if k == 0:
        return {}
    if k == 1:
        return {player_indices[0]: jobs[0]}
    if k == 2:
        p0, p1 = player_indices[0], player_indices[1]
        j0, j1 = jobs[0], jobs[1]
        c01 = _job_cost(teammates[p0], j0) + _job_cost(teammates[p1], j1)
        c10 = _job_cost(teammates[p0], j1) + _job_cost(teammates[p1], j0)
        return {p0: j0, p1: j1} if c01 <= c10 else {p0: j1, p1: j0}

    # Exact optimal assignment for 3 players -> 3 jobs (6 permutations)
    if k == 3:
        p0, p1, p2 = player_indices[0], player_indices[1], player_indices[2]
        perms = (
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        )
        best_cost = 1e18
        best_perm = perms[0]
        for pm in perms:
            c = (
                _job_cost(teammates[p0], jobs[pm[0]])
                + _job_cost(teammates[p1], jobs[pm[1]])
                + _job_cost(teammates[p2], jobs[pm[2]])
            )
            if c < best_cost:
                best_cost = c
                best_perm = pm
        return {p0: jobs[best_perm[0]], p1: jobs[best_perm[1]], p2: jobs[best_perm[2]]}

    # Greedy fallback for >3 remaining outfielders
    assigned = {}
    used_jobs = set()
    for pidx in player_indices:
        best_j = -1
        best_c = 1e18
        for jidx, job in enumerate(jobs):
            if jidx in used_jobs:
                continue
            c = _job_cost(teammates[pidx], job)
            if c < best_c:
                best_c = c
                best_j = jidx
        if best_j >= 0:
            used_jobs.add(best_j)
            assigned[pidx] = jobs[best_j]
    return assigned


def _job_cost(p, job):
    tx, ty, pref_roles, _ = job
    d = _dist2(p["x"], p["y"], tx, ty)
    role_bonus = -3.2 if p["role"] in pref_roles else 0.0
    return d + role_bonus


def _open_space_nudge(tx, ty, bx, by, opponents, teammates, self_idx, pitch, avoid_shot_lane=False):
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    ox = tx
    oy = ty

    # Repel from close teammates to avoid clumping
    for idx, tm in enumerate(teammates):
        if idx == self_idx or tm["role"] == "GK":
            continue
        dx = ox - tm["x"]
        dy = oy - tm["y"]
        d = math.hypot(dx, dy)
        if 0.01 < d < 4.0:
            push = (4.0 - d) * 0.45
            ox += (dx / d) * push
            oy += (dy / d) * push

    # Drift slightly away from nearest shadowing defender to open passing lane
    for opp in opponents:
        if opp["role"] == "GK":
            continue
        dx = ox - opp["x"]
        dy = oy - opp["y"]
        d = math.hypot(dx, dy)
        if 0.01 < d < 2.6:
            push = (2.6 - d) * 0.38
            ox += (dx / d) * push
            oy += (dy / d) * push

    # Step out of ball carrier's direct shot lane to goal
    if avoid_shot_lane and bx > 4.0 and ox > bx + 0.5:
        gx = half_l
        dx_g = max(0.5, gx - bx)
        u = (ox - bx) / dx_g
        if 0.05 < u < 0.95:
            lane_y = by * (1.0 - u)
            if abs(oy - lane_y) < 1.65:
                shift_dir = 1.0 if (oy >= lane_y) else -1.0
                oy = lane_y + shift_dir * 2.1

    ox = _clamp(ox, -half_l + 1.5, half_l - 1.5)
    oy = _clamp(oy, -half_w + 1.2, half_w - 1.2)
    return ox, oy


def _decide_on_ball_outfield(p, p_idx, ball, teammates, opponents, pitch, urgency):
    half_l = pitch["half_length"]
    bx = ball["x"]
    by = ball["y"]

    nearest_opp = 99.0
    for opp in opponents:
        d = _dist2(p["x"], p["y"], opp["x"], opp["y"])
        if d < nearest_opp:
            nearest_opp = d

    shot_score, shot_cmd = _evaluate_shot(ball, opponents, pitch, p)
    pass_score, pass_cmd, _ = _evaluate_pass(ball, teammates, opponents, pitch, p_idx)
    drib_score, drib_cmd = _evaluate_dribble(ball, opponents, pitch, p)

    # Deep defensive box under pressure: safe outlet or immediate clearance
    if bx < -half_l + 6.2 and abs(by) < 6.4 and nearest_opp < 3.4:
        if pass_cmd is not None and pass_score >= 0.52:
            return pass_cmd
        return _clearance_cmd(ball, opponents, pitch)

    # Shoot threshold adjusts slightly when trailing late
    shoot_hi = 0.68 - 0.08 * urgency
    shoot_mid = 0.46 - 0.06 * urgency

    if shot_cmd is not None:
        if shot_score >= shoot_hi:
            return shot_cmd
        if shot_score >= shoot_mid and (pass_cmd is None or shot_score >= pass_score - 0.10):
            if bx > half_l - 12.5 or nearest_opp < 3.0:
                return shot_cmd

    if pass_cmd is not None:
        if pass_score >= 0.56 and (pass_score >= drib_score + 0.06 or nearest_opp < 3.1 or p["stamina"] < 0.25):
            return pass_cmd
        if pass_score >= 0.35 and (drib_score < 0.15 or nearest_opp < 2.1):
            return pass_cmd

    if drib_score < -0.25 and bx < 2.0 and nearest_opp < 2.8:
        return _clearance_cmd(ball, opponents, pitch)

    return drib_cmd


def _decide_1v1(obs, traj):
    pitch = obs["pitch"]
    ball = obs["ball"]
    dt = _safe_float(obs.get("dt", 1.0 / 30.0), 1.0 / 30.0)
    if dt <= 0.0:
        dt = 1.0 / 30.0
    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    teammates = obs["teammates"]
    opponents = obs["opponents"]
    p = teammates[0]
    bx = ball["x"]
    by = ball["y"]

    can_kick = _can_kick_now(p, ball, dt)
    if can_kick:
        shot_score, shot_cmd = _evaluate_shot(ball, opponents, pitch, p)
        drib_score, drib_cmd = _evaluate_dribble(ball, opponents, pitch, p)
        if shot_cmd is not None and (shot_score >= 0.42 or (bx > 2.0 and shot_score >= drib_score - 0.10)):
            pwr, az, el, sp = shot_cmd
        else:
            pwr, az, el, sp = drib_cmd
        mx, my = _steer_to(p, bx, by)
        return [_make_action(mx, my, p["stamina"] > 0.10, True, pwr, az, el, sp)]

    my_t, ix, iy, _ = _best_intercept(p, traj, False)
    opp_t = 99.0
    opp_main = opponents[0] if opponents else None
    if opp_main is not None:
        opp_t, _, _, _ = _best_intercept(opp_main, traj, False)

    do_tackle = _should_tackle(p, ball, opponents, False)
    if opp_main is not None and opp_t < my_t - 0.12:
        # Goal-side shadow & press
        gx = -half_l + 0.8
        dx = opp_main["x"] - gx
        dy = opp_main["y"]
        nx, ny, d = _norm2(dx, dy)
        standoff = _clamp(d * 0.25, 0.85, 2.2)
        tx = _clamp(opp_main["x"] - nx * standoff, -half_l + 1.0, half_l - 1.0)
        ty = _clamp(opp_main["y"] - ny * standoff, -half_w + 0.9, half_w - 0.9)
        if _dist2(p["x"], p["y"], opp_main["x"], opp_main["y"]) < 2.4:
            tx = opp_main["x"] - 0.45
            ty = opp_main["y"] * 0.92
        mx, my = _steer_to(p, tx, ty)
        sprint = p["stamina"] > 0.12 and (_dist2(p["x"], p["y"], tx, ty) > 1.2 or bx < 0.0)
        return [_make_action(mx, my, sprint, False, 0.0, 0.0, 0.0, 0.0, do_tackle)]

    # Race for ball, avoiding kicking into own net
    tx = ix
    ty = iy
    if ix < -half_l + 4.0 and p["x"] > ix + 0.25:
        tx = max(-half_l + 0.7, ix - 0.65)
        ty = iy + (0.55 if p["y"] >= iy else -0.55)
    mx, my = _steer_to(p, tx, ty)
    sprint = p["stamina"] > 0.10 and (abs(my_t - opp_t) < 1.2 or _dist2(p["x"], p["y"], tx, ty) > 1.5)
    return [_make_action(mx, my, sprint, False, 0.0, 0.0, 0.0, 0.0, do_tackle)]


def decide(obs):
    teammates = obs.get("teammates", [])
    n_tm = len(teammates)
    if n_tm == 0:
        return []

    pitch = obs["pitch"]
    ball = obs["ball"]
    opponents = obs.get("opponents", [])
    dt = _safe_float(obs.get("dt", 1.0 / 30.0), 1.0 / 30.0)
    if dt <= 0.0:
        dt = 1.0 / 30.0

    traj = _predict_ball(ball, pitch, dt, steps=48)

    if n_tm == 1 or obs.get("mode") == "1v1":
        return _decide_1v1(obs, traj)

    half_l = pitch["half_length"]
    half_w = pitch["half_width"]
    bx = ball["x"]
    by = ball["y"]

    # Game-state awareness (score & clock)
    score = obs.get("score", {})
    score_diff = score.get("self", 0) - score.get("opponent", 0)
    time_left = max(0.0, _safe_float(obs.get("duration_s", 180.0), 180.0) - _safe_float(obs.get("time_s", 0.0), 0.0))
    urgency = 1.0 if (score_diff < 0 and time_left < 40.0) else 0.0
    protect = 1.0 if (score_diff > 0 and time_left < 30.0) else 0.0
    line_shift = 2.4 * urgency - 2.0 * protect

    # Identify GK and outfielders
    gk_idx = -1
    outfield_indices = []
    for i, tm in enumerate(teammates):
        if tm["role"] == "GK" and gk_idx == -1:
            gk_idx = i
        else:
            outfield_indices.append(i)

    # Compute intercept times for everyone
    tm_its = []
    for i, tm in enumerate(teammates):
        tm_its.append(_best_intercept(tm, traj, is_gk=(i == gk_idx)))

    opp_its = []
    opp_best_t = 99.0
    opp_best_idx = -1
    for j, opp in enumerate(opponents):
        it = _best_intercept(opp, traj, is_gk=(opp["role"] == "GK"))
        opp_its.append(it)
        if it[0] < opp_best_t:
            opp_best_t = it[0]
            opp_best_idx = j

    # Best outfield interceptor
    primary_idx = outfield_indices[0] if outfield_indices else 0
    out_best_t = 99.0
    for i in outfield_indices:
        t_i = tm_its[i][0]
        # Slight tie-break preference by role/zone so players don't flicker
        bias = 0.0
        role = teammates[i]["role"]
        if bx < -2.0 and role == "DEF":
            bias = -0.05
        elif bx > 2.0 and role == "FWD":
            bias = -0.05
        if t_i + bias < out_best_t:
            out_best_t = t_i + bias
            primary_idx = i

    our_best_t = tm_its[primary_idx][0]
    if gk_idx >= 0 and tm_its[gk_idx][0] < our_best_t:
        our_best_t = tm_its[gk_idx][0]

    defending = opp_best_t < our_best_t - 0.14
    actions = [None] * n_tm

    # 1. Goalkeeper action
    if gk_idx >= 0:
        actions[gk_idx] = _decide_gk(
            teammates[gk_idx],
            gk_idx,
            ball,
            traj,
            teammates,
            opponents,
            pitch,
            dt,
            tm_its[gk_idx],
            opp_best_t,
            tm_its[primary_idx][0],
        )

    # 2. Primary outfielder (ball carrier / interceptor / presser)
    p_prim = teammates[primary_idx]
    prim_can_kick = _can_kick_now(p_prim, ball, dt)
    if prim_can_kick:
        pwr, az, el, sp = _decide_on_ball_outfield(
            p_prim, primary_idx, ball, teammates, opponents, pitch, urgency
        )
        mx, my = _steer_to(p_prim, bx, by)
        actions[primary_idx] = _make_action(mx, my, p_prim["stamina"] > 0.08, True, pwr, az, el, sp)
    else:
        _, ix, iy, _ = tm_its[primary_idx]
        tx = ix
        ty = iy
        # If defending an opponent holding the ball, close down goal-side
        if defending and opp_best_idx >= 0:
            opp_c = opponents[opp_best_idx]
            if _dist2(opp_c["x"], opp_c["y"], bx, by) < 1.8:
                gx = -half_l
                dx_g = opp_c["x"] - gx
                dy_g = opp_c["y"]
                nx, ny, _ = _norm2(dx_g, dy_g)
                tx = _clamp(opp_c["x"] - nx * 0.65, -half_l + 1.2, half_l - 1.0)
                ty = _clamp(opp_c["y"] - ny * 0.65, -half_w + 0.8, half_w - 0.8)
        # Prevent running ball into own goal from behind
        elif ix < -half_l + 4.5 and p_prim["x"] > ix + 0.25 and abs(iy) < 4.5:
            tx = max(-half_l + 0.9, ix - 0.70)
            ty = iy + (0.65 if p_prim["y"] >= iy else -0.65)

        mx, my = _steer_to(p_prim, tx, ty)
        do_tackle = _should_tackle(p_prim, ball, opponents, False)
        sprint_prim = p_prim["stamina"] > 0.08 and (
            abs(tm_its[primary_idx][0] - opp_best_t) < 1.4
            or _dist2(p_prim["x"], p_prim["y"], tx, ty) > 1.4
            or defending
        )
        actions[primary_idx] = _make_action(mx, my, sprint_prim, False, 0.0, 0.0, 0.0, 0.0, do_tackle)

    # 3. Off-ball outfielders (3 players in 5v5)
    other_out = [i for i in outfield_indices if i != primary_idx]

    # Check if any off-ball player happens to be right on the ball and can kick/tackle
    rem_out = []
    for idx in other_out:
        p = teammates[idx]
        if _can_kick_now(p, ball, dt):
            pwr, az, el, sp = _decide_on_ball_outfield(
                p, idx, ball, teammates, opponents, pitch, urgency
            )
            mx, my = _steer_to(p, bx, by)
            actions[idx] = _make_action(mx, my, p["stamina"] > 0.08, True, pwr, az, el, sp)
        else:
            rem_out.append(idx)

    # Build tactical jobs based on possession phase
    # Future ball anchor (0.45s ahead) keeps off-ball shapes smooth
    f_ball = traj[min(14, len(traj) - 1)]
    fbx = _clamp(f_ball[1], -half_l + 1.0, half_l - 1.0)
    fby = _clamp(f_ball[2], -half_w + 1.0, half_w - 1.0)

    jobs = []
    if not defending:
        # ATTACKING / CONTESTED SHAPE: Striker spearhead + Opposite Wing Triangle + Anchor Cover
        # Choose which flank has fewer defenders for striker run
        left_defs = 0
        right_defs = 0
        for opp in opponents:
            if opp["role"] == "GK":
                continue
            if opp["x"] > fbx - 2.0:
                if opp["y"] >= 0.0:
                    left_defs += 1
                else:
                    right_defs += 1

        if abs(fby) > 3.2:
            wing_side = -_sign(fby)
        else:
            wing_side = 1.0 if left_defs <= right_defs else -1.0

        # Job 0: Striker / Box Penetration Run
        st_x = _clamp(max(fbx + 6.8, 2.5) + 0.5 * line_shift, -2.0, half_l - 2.5)
        if fbx > half_l - 8.5 and abs(fby) > 3.8:
            # Cutback / far-post tap-in run
            st_x = _clamp(half_l - 3.6, 8.0, half_l - 2.4)
            st_y = -_sign(fby) * 2.1
        else:
            st_y = _clamp(-wing_side * 2.8 if abs(fby) <= 3.2 else -_sign(fby) * 2.4, -half_w + 2.2, half_w - 2.2)
        jobs.append((st_x, st_y, ("FWD",), 1))

        # Job 1: Wide Support Triangle
        sup_x = _clamp(fbx + 2.6 + 0.5 * line_shift, -half_l + 7.5, half_l - 4.2)
        sup_y = _clamp(wing_side * 6.4, -half_w + 1.8, half_w - 1.8)
        jobs.append((sup_x, sup_y, ("MID", "FWD"), 1))

        # Job 2: Rest-Defense Anchor (protects against counter-attacks)
        anc_x = _clamp(fbx - 7.8 + line_shift, -half_l + 5.2, 4.5 + line_shift)
        anc_y = _clamp(fby * 0.42, -5.2, 5.2)
        # Shade toward most advanced opponent attacker
        most_adv_opp = None
        for opp in opponents:
            if opp["role"] == "GK":
                continue
            if most_adv_opp is None or opp["x"] < most_adv_opp["x"]:
                most_adv_opp = opp
        if most_adv_opp is not None and most_adv_opp["x"] < anc_x + 3.0:
            anc_x = _clamp(min(anc_x, most_adv_opp["x"] - 1.5), -half_l + 4.5, 4.5)
            anc_y = _clamp(0.55 * anc_y + 0.45 * most_adv_opp["y"], -half_w + 2.2, half_w - 2.2)
        jobs.append((anc_x, anc_y, ("DEF",), 0))
    else:
        # DEFENDING SHAPE: Goal-side Cover + Threat Marker + Counter Outlet / 2nd Marker
        # Job 0: Goal-side cover behind primary presser
        gx = -half_l + 0.5
        dx_g = fbx - gx
        dy_g = fby
        nx, ny, d_g = _norm2(dx_g, dy_g)
        cov_dist = _clamp(d_g * 0.34, 2.8, 5.2)
        cov_x = _clamp(fbx - nx * cov_dist, -half_l + 3.2, half_l - 6.0)
        cov_y = _clamp((fby - ny * cov_dist) * 0.85, -half_w + 2.0, half_w - 2.0)
        jobs.append((cov_x, cov_y, ("DEF",), 1))

        # Rank unmarked dangerous opponents (closest to our goal, excluding opp ball carrier)
        danger_opps = []
        for j, opp in enumerate(opponents):
            if j == opp_best_idx or opp["role"] == "GK":
                continue
            # Lower x = closer to our goal = more dangerous
            threat = -opp["x"] - 0.18 * abs(opp["y"])
            danger_opps.append((threat, opp))
        danger_opps.sort(key=lambda item: item[0], reverse=True)

        # Job 1: Mark #1 dangerous opponent strictly goal-side & slightly ball-side
        if danger_opps:
            m1 = danger_opps[0][1]
            mk_x = _clamp(0.74 * m1["x"] + 0.20 * (-half_l) + 0.06 * fbx, -half_l + 2.8, half_l - 5.0)
            mk_y = _clamp(0.76 * m1["y"] + 0.14 * 0.0 + 0.10 * fby, -half_w + 1.5, half_w - 1.5)
        else:
            mk_x = _clamp(fbx - 6.5, -half_l + 4.0, 2.0)
            mk_y = _clamp(-_sign(fby) * 3.0, -half_w + 2.0, half_w - 2.0)
        jobs.append((mk_x, mk_y, ("DEF", "MID"), 1))

        # Job 2: Counter-attack outlet or 2nd marker when pinned deep
        if fbx < -6.0 and len(danger_opps) >= 2 and urgency < 0.5:
            m2 = danger_opps[1][1]
            out_x = _clamp(0.72 * m2["x"] + 0.22 * (-half_l) + 0.06 * fbx, -half_l + 4.5, 4.0)
            out_y = _clamp(0.78 * m2["y"] + 0.22 * 0.0, -half_w + 1.8, half_w - 1.8)
            jobs.append((out_x, out_y, ("MID", "FWD"), 0))
        else:
            out_x = _clamp(fbx + 5.5 + line_shift, -3.5, half_l - 5.5)
            out_y = _clamp(-_sign(fby) * 5.2 if abs(fby) > 2.0 else 4.2, -half_w + 2.0, half_w - 2.0)
            jobs.append((out_x, out_y, ("FWD", "MID"), 0))

    assigned = _assign_jobs(rem_out, teammates, jobs)

    for idx in rem_out:
        p = teammates[idx]
        job = assigned.get(idx)
        if job is None:
            tx = _clamp(fbx - 3.0, -half_l + 4.0, half_l - 4.0)
            ty = _clamp(-fby * 0.5, -half_w + 2.0, half_w - 2.0)
            urg_flag = 0
        else:
            tx, ty, _, urg_flag = job

        if not defending:
            tx, ty = _open_space_nudge(
                tx, ty, bx, by, opponents, teammates, idx, pitch, avoid_shot_lane=True
            )
        else:
            # Light teammate anti-clumping while preserving goal-side cover
            tx, ty = _open_space_nudge(
                tx, ty, bx, by, [], teammates, idx, pitch, avoid_shot_lane=False
            )

        dist_t = _dist2(p["x"], p["y"], tx, ty)
        mx, my = _steer_to(p, tx, ty, damp=0.06, slow_radius=0.55)
        do_tackle = _should_tackle(p, ball, opponents, False)

        # Disciplined stamina management for off-ball players
        if defending and bx < p["x"] - 1.5:
            # Tracking back behind the ball: sprint unless nearly empty
            do_sprint = p["stamina"] > 0.10 and dist_t > 1.2
        elif urg_flag == 1:
            do_sprint = p["stamina"] > 0.30 and dist_t > 2.6
        else:
            do_sprint = p["stamina"] > 0.48 and dist_t > 4.2

        actions[idx] = _make_action(mx, my, do_sprint, False, 0.0, 0.0, 0.0, 0.0, do_tackle)

    # Safety fallback in case any slot remained None
    for i in range(n_tm):
        if actions[i] is None:
            actions[i] = _make_action()

    return actions
