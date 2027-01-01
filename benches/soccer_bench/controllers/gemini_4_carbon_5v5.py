import math


def clamp(val, lo, hi):
    if not math.isfinite(val):
        return 0.5 * (lo + hi)
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def wrap_angle(ang):
    if not math.isfinite(ang):
        return 0.0
    while ang > math.pi:
        ang -= 2.0 * math.pi
    while ang < -math.pi:
        ang += 2.0 * math.pi
    return ang


def make_action(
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
    mx = clamp(float(move_x), -1.0, 1.0)
    my = clamp(float(move_y), -1.0, 1.0)
    mag = math.hypot(mx, my)
    if mag > 1.0:
        mx /= mag
        my /= mag
    return {
        "move_x": mx,
        "move_y": my,
        "sprint": bool(sprint),
        "kick": bool(kick),
        "kick_power": clamp(float(kick_power), 0.0, 1.0),
        "kick_azimuth": clamp(wrap_angle(float(kick_azimuth)), -math.pi, math.pi),
        "kick_elevation": clamp(float(kick_elevation), 0.0, 1.0),
        "kick_spin": clamp(float(kick_spin), -1.0, 1.0),
        "tackle": bool(tackle),
        "dive": bool(dive),
        "dive_y": clamp(float(dive_y), -1.0, 1.0) if dive else 0.0,
    }


def predict_ball(ball, hl, hw, ghw, gh, dt, steps=45):
    bx = float(ball.get("x", 0.0))
    by = float(ball.get("y", 0.0))
    bz = max(0.0, float(ball.get("z", 0.11)))
    vx = float(ball.get("vx", 0.0))
    vy = float(ball.get("vy", 0.0))
    vz = float(ball.get("vz", 0.0))
    spin = clamp(float(ball.get("spin", 0.0)), -32.0, 32.0)

    r_ball = 0.11
    traj = [(0.0, bx, by, bz, vx, vy, vz)]
    t = 0.0
    for _ in range(steps):
        t += dt
        if bz > r_ball + 0.02 or abs(vz) > 0.15:
            ax_mag = 0.012 * spin * (-vy)
            ay_mag = 0.012 * spin * vx
            vx = (vx + ax_mag * dt) * max(0.0, 1.0 - 0.22 * dt)
            vy = (vy + ay_mag * dt) * max(0.0, 1.0 - 0.22 * dt)
            vz = (vz - 9.81 * dt) * max(0.0, 1.0 - 0.08 * dt)
            spin *= max(0.0, 1.0 - 0.65 * dt)
        else:
            ax_mag = 0.005 * spin * (-vy)
            ay_mag = 0.005 * spin * vx
            vx = (vx + ax_mag * dt) * max(0.0, 1.0 - 0.85 * dt)
            vy = (vy + ay_mag * dt) * max(0.0, 1.0 - 0.85 * dt)
            vz = 0.0
            bz = r_ball
            spin *= max(0.0, 1.0 - 1.4 * dt)

        bx += vx * dt
        by += vy * dt
        bz += vz * dt

        if bz <= r_ball:
            bz = r_ball
            if vz < 0.0:
                vz = -vz * 0.60
                if vz < 0.42:
                    vz = 0.0

        if abs(by) > hw - r_ball:
            by = (hw - r_ball) if by > 0.0 else -(hw - r_ball)
            vy = -vy * 0.68

        if abs(bx) > hl - r_ball:
            in_goal_mouth = (abs(by) < ghw) and (bz < gh)
            if not in_goal_mouth:
                bx = (hl - r_ball) if bx > 0.0 else -(hl - r_ball)
                vx = -vx * 0.68

        traj.append((t, bx, by, bz, vx, vy, vz))
    return traj


def find_intercept(player, traj, max_z, stam_scale, hl, hw, reach_r=0.74):
    px = float(player.get("x", 0.0))
    py = float(player.get("y", 0.0))
    pvx = float(player.get("vx", 0.0))
    pvy = float(player.get("vy", 0.0))
    stun = max(0.0, float(player.get("stun_timer", 0.0)))
    dive_t = max(0.0, float(player.get("dive_timer", 0.0)))
    kcd = max(0.0, float(player.get("kick_cd", 0.0)))
    stam = clamp(float(player.get("stamina", stam_scale)) / stam_scale, 0.0, 1.0)

    wait_move = max(stun, dive_t)
    min_ready_t = max(wait_move, kcd * 0.85)
    v_eff = 5.1 + 1.95 * (0.35 + 0.65 * stam)

    n = len(traj)
    idx = 0
    while idx < n:
        t, bx, by, bz, _, _, _ = traj[idx]
        if bz <= max_z and t >= min_ready_t - 0.02:
            avail = max(0.0, t - wait_move)
            lead_x = px + pvx * min(0.16, avail * 0.5)
            lead_y = py + pvy * min(0.16, avail * 0.5)
            d = max(0.0, math.hypot(bx - lead_x, by - lead_y) - reach_r)
            turn_pen = 0.0
            pspd = math.hypot(pvx, pvy)
            if pspd > 1.5 and d > 0.4:
                dot = ((bx - px) * pvx + (by - py) * pvy) / (math.hypot(bx - px, by - py) * pspd + 1e-6)
                if dot < 0.2:
                    turn_pen = 0.10 * (0.2 - dot)
            if d / v_eff + turn_pen <= avail + 0.025:
                return (t, bx, by, bz)
        idx += 1 if idx < 16 else 2

    t_end, x_end, y_end, z_end, vx_end, vy_end, vz_end = traj[-1]
    t_fall = 0.0
    if z_end > max_z:
        disc = vz_end * vz_end + 2.0 * 9.81 * (z_end - max_z)
        t_fall = max(0.0, (vz_end + math.sqrt(max(0.0, disc))) / 9.81)
    lx = clamp(x_end + vx_end * t_fall * 0.82, -hl + 0.3, hl - 0.3)
    ly = clamp(y_end + vy_end * t_fall * 0.82, -hw + 0.3, hw - 0.3)
    d_land = max(0.0, math.hypot(lx - px, ly - py) - reach_r)
    t_est = max(t_end + t_fall, wait_move + d_land / v_eff, min_ready_t)
    return (t_est, lx, ly, min(z_end, max_z))


def steer_to(player, tx, ty, tvx=0.0, tvy=0.0, arrive_stop=False, sprint=True):
    px = float(player.get("x", 0.0))
    py = float(player.get("y", 0.0))
    pvx = float(player.get("vx", 0.0))
    pvy = float(player.get("vy", 0.0))

    rx = tx - px
    ry = ty - py
    dist = math.hypot(rx, ry)
    v_max = 7.4 if sprint else 4.9

    if arrive_stop:
        if dist < 0.07 and math.hypot(pvx, pvy) < 0.35:
            return (0.0, 0.0)
        des_spd = min(v_max, dist * 5.8)
        inv = 1.0 / max(1e-6, dist)
        dvx = rx * inv * des_spd - 0.24 * pvx
        dvy = ry * inv * des_spd - 0.24 * pvy
        mag = math.hypot(dvx, dvy)
        if mag < 1e-6:
            return (0.0, 0.0)
        scale = min(1.0, mag / v_max)
        return (dvx / mag * scale, dvy / mag * scale)

    if dist < 1e-5:
        return (0.0, 0.0)
    ux = rx / dist
    uy = ry / dist
    rvx = pvx - tvx
    rvy = pvy - tvy
    vfwd = rvx * ux + rvy * uy
    vlat_x = rvx - vfwd * ux
    vlat_y = rvy - vfwd * uy
    sx = ux * v_max - 1.35 * vlat_x
    sy = uy * v_max - 1.35 * vlat_y
    smag = math.hypot(sx, sy)
    if smag < 1e-6:
        return (ux, uy)
    return (sx / smag, sy / smag)


def compute_ballistic_elev(dist_h, speed, z0, z_aim, max_z_target=None):
    deg46 = 46.0 * math.pi / 180.0
    max_sin = math.sin(deg46)
    spd = max(2.0, speed)
    vh = max(3.5, 0.91 * spd)
    t = max(0.07, dist_h / vh)
    vz_req = (z_aim - z0 + 0.5 * 9.81 * t * t) / t
    s1 = clamp(vz_req / spd, 0.0, max_sin)
    th1 = math.asin(s1)

    vh2 = max(3.2, 0.92 * spd * math.cos(th1))
    t2 = max(0.07, dist_h / vh2)
    vz_req2 = (z_aim - z0 + 0.5 * 9.81 * t2 * t2) / t2

    if max_z_target is not None:
        t_early = 0.90 * t2
        z_early = z0 + vz_req2 * t_early - 0.5 * 9.81 * t_early * t_early
        if z_early > max_z_target:
            vz_req2 = (max_z_target - z0 + 0.5 * 9.81 * t_early * t_early) / max(0.06, t_early)

    s2 = clamp(vz_req2 / spd, 0.0, max_sin)
    theta = math.asin(s2)
    return clamp(theta / deg46, 0.0, 1.0)


def evaluate_shot(ball, opponents, hl, ghw, gh, trailing_urg=0.0):
    bx = float(ball.get("x", 0.0))
    by = float(ball.get("y", 0.0))
    bz = max(0.11, float(ball.get("z", 0.11)))

    dx_g = hl - bx
    dist_g = math.hypot(dx_g, by)
    max_range = 16.8 + 1.8 * trailing_urg
    if dx_g < 1.2 or dist_g > max_range:
        return (-999.0, 1.0, 0.0, 0.08, 0.0)

    cos_ang = dx_g / max(0.5, dist_g)
    if cos_ang < 0.26 and dist_g > 5.5:
        return (-999.0, 1.0, 0.0, 0.08, 0.0)

    opp_gk = None
    best_gk_d = 999.0
    for opp in opponents:
        if opp.get("role", "") == "GK":
            opp_gk = opp
            break
        dg = math.hypot(hl - float(opp.get("x", 0.0)), float(opp.get("y", 0.0)))
        if dg < best_gk_d and float(opp.get("x", 0.0)) > hl - 6.5:
            best_gk_d = dg
            opp_gk = opp

    power = 1.0 if dist_g > 4.8 else 0.94
    speed = 22.0 * power
    t_goal = dist_g / max(8.0, speed * 0.91)
    spin_mag = min(0.62, 30.0 / max(46.0, dist_g * dist_g))
    spins = (0.0, spin_mag, -spin_mag)
    fracs = (-0.80, -0.62, -0.44, -0.22, 0.0, 0.22, 0.44, 0.62, 0.80)

    best_score = -999.0
    best_params = (power, 0.0, 0.10, 0.0)

    for fr in fracs:
        yg = fr * ghw
        for sp in spins:
            if abs(sp) > 0.01 and abs(fr) > 0.76:
                continue
            curve_off = 0.36 * (sp * dist_g * dist_g / 30.0)
            y_aim = yg - curve_off
            azim = math.atan2(y_aim - by, dx_g)

            if dist_g < 5.8:
                z_aim = min(gh - 0.55, 0.48 + 0.08 * abs(fr))
            else:
                z_aim = min(gh - 0.55, 1.02 + 0.025 * dist_g)
            elev = compute_ballistic_elev(math.hypot(dx_g, yg - by), speed, bz, z_aim, gh - 0.28)
            vz0 = speed * math.sin(elev * (46.0 * math.pi / 180.0))

            min_field_margin = 9.0
            gk_margin = 2.5

            for opp in opponents:
                ox = float(opp.get("x", 0.0)) + float(opp.get("vx", 0.0)) * 0.11
                oy = float(opp.get("y", 0.0)) + float(opp.get("vy", 0.0)) * 0.11
                u = (ox - bx) / max(0.5, dx_g)
                if u < 0.02 or u > 1.03:
                    continue
                u_c = clamp(u, 0.0, 1.0)
                py_u = by + u_c * (y_aim - by) + (u_c * u_c) * (yg - y_aim)
                t_u = u_c * t_goal
                pz_u = max(0.11, bz + vz0 * t_u - 0.5 * 9.81 * t_u * t_u)
                d_lat = abs(oy - py_u)

                is_gk = (opp is opp_gk)
                if is_gk:
                    if float(opp.get("dive_timer", 0.0)) > 0.05 or float(opp.get("stun_timer", 0.0)) > 0.05:
                        gk_reach = 0.72
                    else:
                        gk_reach = 0.52 + min(1.30, 3.85 * max(0.05, t_u))
                    if pz_u > 2.18:
                        gk_reach *= 0.5
                    m = d_lat - gk_reach
                    if m < gk_margin:
                        gk_margin = m
                else:
                    if pz_u <= 1.52:
                        if float(opp.get("stun_timer", 0.0)) > 0.05:
                            f_reach = 0.40
                        else:
                            f_reach = 0.46 + 4.8 * t_u
                        m = d_lat - f_reach
                        if m < min_field_margin:
                            min_field_margin = m

            if min_field_margin < -0.18:
                continue

            corner_bonus = 0.42 * abs(fr)
            gk_term = clamp(gk_margin, -0.65, 1.45) * 2.35
            field_term = clamp(min_field_margin, -0.2, 1.2) * 0.95
            dist_term = (17.0 - dist_g) * 0.34
            ang_term = (cos_ang - 0.3) * 1.6
            curve_bonus = 0.14 if (abs(sp) > 0.05 and gk_margin > 0.0) else 0.0

            sc = 2.2 + dist_term + gk_term + field_term + corner_bonus + ang_term + curve_bonus
            if sc > best_score:
                best_score = sc
                best_params = (power, azim, elev, sp)

    return (best_score, best_params[0], best_params[1], best_params[2], best_params[3])


def evaluate_passes(shooter_idx, teammates, opponents, ball, hl, hw, stam_scale, is_gk=False):
    bx = float(ball.get("x", 0.0))
    by = float(ball.get("y", 0.0))
    bz = max(0.11, float(ball.get("z", 0.11)))

    best_score = -999.0
    best_out = (0.5, 0.0, 0.05, 0.0)

    for idx, tm in enumerate(teammates):
        if idx == shooter_idx:
            continue
        role = tm.get("role", "")
        if role == "GK":
            if is_gk or bx > -hl + 10.0:
                continue
        if float(tm.get("stun_timer", 0.0)) > 0.25:
            continue

        tmx = float(tm.get("x", 0.0))
        tmy = float(tm.get("y", 0.0))
        tmvx = float(tm.get("vx", 0.0))
        tmvy = float(tm.get("vy", 0.0))
        stam = clamp(float(tm.get("stamina", stam_scale)) / stam_scale, 0.0, 1.0)
        tm_spd = 5.3 + 1.7 * stam

        candidates = [
            (tmx + tmvx * 0.25, tmy + tmvy * 0.25),
            (
                clamp(tmx + 3.6 + 0.35 * max(0.0, tmvx), -hl + 3.5, hl - 2.0),
                clamp(tmy * 0.80, -hw + 1.6, hw - 1.6),
            ),
            (
                clamp(tmx + 2.6, -hl + 3.5, hl - 2.4),
                clamp(tmy + (2.0 if tmy >= 0.0 else -2.0), -hw + 1.5, hw - 1.5),
            ),
        ]
        if role == "GK":
            candidates = [(clamp(tmx + 0.8, -hl + 1.2, -hl + 3.5), clamp(tmy + (2.4 if by >= 0.0 else -2.4), -hw + 3.0, hw - 3.0))]

        for tx, ty in candidates:
            if tx < -hl + 7.5 and abs(ty) < 4.6 and role != "GK":
                continue
            dx = tx - bx
            dy = ty - by
            dp = math.hypot(dx, dy)
            if dp < 2.4 or dp > 25.5:
                continue

            t_tm = math.hypot(tx - (tmx + tmvx * 0.12), ty - (tmy + tmvy * 0.12)) / tm_spd

            for loft in (False, True):
                if loft and dp < 8.5:
                    continue
                if not loft:
                    v_pass = clamp(7.8 + 0.58 * dp, 9.2, 19.8)
                    power = clamp(v_pass / 22.0, 0.40, 0.92)
                    elev = 0.045
                    t_ball = dp / (v_pass * 0.86)
                else:
                    v_pass = clamp(7.5 + 0.62 * dp, 11.5, 20.5)
                    power = clamp(v_pass / 22.0, 0.52, 0.94)
                    elev = compute_ballistic_elev(dp, 22.0 * power, bz, 0.35, 3.6)
                    elev = max(elev, 0.34)
                    vh = 22.0 * power * math.cos(elev * (46.0 * math.pi / 180.0))
                    t_ball = dp / max(5.5, vh * 0.91)

                if t_tm > t_ball + 0.55:
                    continue

                min_lane_margin = 9.0
                for opp in opponents:
                    ox = float(opp.get("x", 0.0)) + float(opp.get("vx", 0.0)) * 0.12
                    oy = float(opp.get("y", 0.0)) + float(opp.get("vy", 0.0)) * 0.12
                    apx = ox - bx
                    apy = oy - by
                    u = (apx * dx + apy * dy) / (dp * dp)
                    u_c = clamp(u, 0.06, 1.05)
                    if loft and 0.20 < u_c < 0.74:
                        continue
                    cx = bx + u_c * dx
                    cy = by + u_c * dy
                    d_opp = math.hypot(ox - cx, oy - cy)
                    t_opp = (max(0.0, d_opp - 0.55)) / 5.9 + max(0.0, float(opp.get("stun_timer", 0.0)))
                    t_arr = u_c * t_ball
                    margin = t_opp - t_arr
                    if margin < min_lane_margin:
                        min_lane_margin = margin

                if min_lane_margin < 0.08:
                    continue

                recv_opp_d = 99.0
                for opp in opponents:
                    d_ro = math.hypot(float(opp.get("x", 0.0)) - tx, float(opp.get("y", 0.0)) - ty)
                    if d_ro < recv_opp_d:
                        recv_opp_d = d_ro

                prog_x = tx - bx
                goal_prox = 20.0 - math.hypot(hl - tx, ty * 0.85)
                sync_pen = abs(t_ball - t_tm) * 0.75
                safety = min(1.6, min_lane_margin) * 2.1 + min(5.0, recv_opp_d) * 0.28
                loft_pen = 0.28 if loft else 0.0

                sc = 1.1 + prog_x * 0.30 + goal_prox * 0.24 + safety - sync_pen - loft_pen
                if tx > hl - 10.5 and abs(ty) < 6.5 and recv_opp_d > 2.4:
                    sc += 1.35
                if is_gk:
                    sc += prog_x * 0.12

                if sc > best_score:
                    azim = math.atan2(dy, dx)
                    best_score = sc
                    best_out = (power, azim, elev, 0.0)

    return (best_score, best_out[0], best_out[1], best_out[2], best_out[3])


def evaluate_dribble_and_clear(player, ball, opponents, hl, hw, ghw):
    bx = float(ball.get("x", 0.0))
    by = float(ball.get("y", 0.0))
    bvx = float(ball.get("vx", 0.0))
    bvy = float(ball.get("vy", 0.0))
    bspd = math.hypot(bvx, bvy)

    nearest_opp = 99.0
    for opp in opponents:
        if float(opp.get("stun_timer", 0.0)) > 0.25:
            continue
        d = math.hypot(float(opp.get("x", 0.0)) - bx, float(opp.get("y", 0.0)) - by)
        if d < nearest_opp:
            nearest_opp = d

    near_wall = (abs(by) > hw - 1.15) or (abs(bx) > hl - 1.15)

    if bx > hl - 5.5 and abs(by) > ghw + 1.8:
        cross_x = hl - 4.5
        cross_y = 0.0
        az = math.atan2(cross_y - by, cross_x - bx)
        dc = math.hypot(cross_x - bx, cross_y - by)
        pwr = clamp((7.5 + 0.65 * dc) / 22.0, 0.42, 0.78)
        return (True, 3.8, pwr, az, 0.22, 0.0, cross_x, cross_y)

    base_ang = math.atan2(-by * 0.55, max(2.5, hl - 1.5 - bx))
    offsets = (0.0, 0.28, -0.28, 0.58, -0.58, 0.92, -0.92, 1.35, -1.35)
    best_drib_sc = -999.0
    best_ang = base_ang
    best_pt = (bx + 2.5, by)

    for off in offsets:
        ang = wrap_angle(base_ang + off)
        look = 3.2
        nx = bx + math.cos(ang) * look
        ny = by + math.sin(ang) * look
        if abs(ny) > hw - 1.25 or nx > hl - 0.8 or nx < -hl + 1.8:
            continue
        if nx < -hl + 7.0 and abs(ny) < 4.5:
            continue

        min_clear = 99.0
        for opp in opponents:
            if float(opp.get("stun_timer", 0.0)) > 0.25:
                continue
            ox = float(opp.get("x", 0.0)) + float(opp.get("vx", 0.0)) * 0.15
            oy = float(opp.get("y", 0.0)) + float(opp.get("vy", 0.0)) * 0.15
            mx = bx + math.cos(ang) * 1.8
            my = by + math.sin(ang) * 1.8
            d1 = math.hypot(ox - nx, oy - ny)
            d2 = math.hypot(ox - mx, oy - my)
            d_min = min(d1, d2)
            if d_min < min_clear:
                min_clear = d_min

        goal_gain = (22.0 - math.hypot(hl - nx, ny * 0.85)) - (22.0 - math.hypot(hl - bx, by * 0.85))
        sc = min(4.8, min_clear) * 1.15 + goal_gain * 0.95 - abs(off) * 0.25
        if sc > best_drib_sc:
            best_drib_sc = sc
            best_ang = ang
            best_pt = (nx, ny)

    if bx < -hl + 8.5 and nearest_opp < 2.5 and best_drib_sc < 3.4:
        flank_y = (hw - 1.7) if by >= 0.0 else -(hw - 1.7)
        cx = min(hl - 3.0, bx + 15.0)
        az = math.atan2(flank_y - by, cx - bx)
        return (True, 4.2, 0.95, az, 0.38, 0.0, cx, flank_y)

    hold_kick = False
    if (not near_wall) and nearest_opp > 2.35 and 2.1 <= bspd <= 6.9:
        b_ang = math.atan2(bvy, bvx)
        if abs(wrap_angle(b_ang - best_ang)) < 0.35:
            hold_kick = True

    drib_pwr = 0.28 if nearest_opp > 2.8 else 0.23
    return (not hold_kick, best_drib_sc, drib_pwr, best_ang, 0.0, 0.0, best_pt[0], best_pt[1])


def decide_gk_5v5(
    gk_idx,
    teammates,
    opponents,
    ball,
    traj,
    gk_inter,
    opp_min_t,
    hl,
    hw,
    ghw,
    gh,
    stam_scale,
):
    gk = teammates[gk_idx]
    gx = float(gk.get("x", -hl + 1.0))
    gy = float(gk.get("y", 0.0))
    stun = float(gk.get("stun_timer", 0.0))
    dive_t = float(gk.get("dive_timer", 0.0))
    kcd = float(gk.get("kick_cd", 0.0))
    stam = clamp(float(gk.get("stamina", stam_scale)) / stam_scale, 0.0, 1.0)

    if stun > 0.0 or dive_t > 0.0:
        return make_action()

    bx = float(ball.get("x", 0.0))
    by = float(ball.get("y", 0.0))
    bz = float(ball.get("z", 0.11))
    bvx = float(ball.get("vx", 0.0))

    dist_ball = math.hypot(bx - gx, by - gy)
    can_kick = (dist_ball <= 0.91) and (bz <= 1.34) and (kcd <= 0.0)

    if can_kick:
        p_sc, p_pwr, p_az, p_el, p_sp = evaluate_passes(gk_idx, teammates, opponents, ball, hl, hw, stam_scale, is_gk=True)
        if p_sc > 2.1:
            mx, my = steer_to(gk, bx, by, 0.0, 0.0, arrive_stop=False, sprint=True)
            return make_action(mx, my, True, True, p_pwr, p_az, p_el, p_sp, False, False, 0.0)
        flank_y = (hw - 2.0) if gy >= -0.2 else -(hw - 2.0)
        if abs(gy) < 1.5:
            opp_pos_y = sum(1 for o in opponents if float(o.get("x", 0.0)) < 0.0 and float(o.get("y", 0.0)) > 0.0)
            opp_neg_y = sum(1 for o in opponents if float(o.get("x", 0.0)) < 0.0 and float(o.get("y", 0.0)) <= 0.0)
            flank_y = (hw - 2.0) if opp_pos_y <= opp_neg_y else -(hw - 2.0)
        az = math.atan2(flank_y - by, 14.0)
        mx, my = steer_to(gk, bx, by, 0.0, 0.0, arrive_stop=False, sprint=True)
        return make_action(mx, my, True, True, 0.95, az, 0.36, 0.0, False, False, 0.0)

    x_plane = clamp(gx + 0.08, -hl + 0.16, -hl + 3.2)
    save_cross = None
    if bvx < -3.0:
        for k in range(1, len(traj)):
            t0, x0, y0, z0, _, _, _ = traj[k - 1]
            t1, x1, y1, z1, vx1, _, _ = traj[k]
            if x0 > x_plane and x1 <= x_plane and vx1 < -2.2:
                denom = max(1e-5, x0 - x1)
                alpha = clamp((x0 - x_plane) / denom, 0.0, 1.0)
                tc = t0 + alpha * (t1 - t0)
                yc = y0 + alpha * (y1 - y0)
                zc = z0 + alpha * (z1 - z0)
                if abs(yc) <= ghw + 0.58 and zc <= gh + 0.25:
                    save_cross = (tc, yc, zc)
                break

    if save_cross is not None:
        tc, yc, zc = save_cross
        dy_save = yc - gy
        if tc <= 0.31:
            easy_foot_save = (abs(dy_save) <= 0.30 + 2.2 * tc) and (zc <= 0.95) and (kcd <= 0.04)
            if not easy_foot_save:
                raw_dy = dy_save / 1.05
                if abs(raw_dy) < 0.22:
                    raw_dy = 0.22 if dy_save >= 0.0 else -0.22
                mx, my = steer_to(gk, x_plane, yc, 0.0, 0.0, arrive_stop=False, sprint=True)
                return make_action(mx, my, True, False, 0.0, 0.0, 0.0, 0.0, False, True, clamp(raw_dy, -1.0, 1.0))

        tx = x_plane
        ty = clamp(yc, -ghw + 0.25, ghw - 0.25)
        mx, my = steer_to(gk, tx, ty, 0.0, 0.0, arrive_stop=False, sprint=True)
        return make_action(mx, my, True, False)

    gt, gix, giy, _ = gk_inter
    if gix < -hl + 6.4 and abs(giy) < ghw + 3.0 and (gt <= opp_min_t - 0.08 or (dist_ball < 3.2 and bvx >= -2.0)):
        mx, my = steer_to(gk, gix, giy, 0.0, 0.0, arrive_stop=False, sprint=(stam > 0.05))
        do_tackle = False
        if float(gk.get("tackle_cd", 0.0)) <= 0.0 and dist_ball < 1.35:
            for opp in opponents:
                if float(opp.get("stun_timer", 0.0)) <= 0.05:
                    if math.hypot(float(opp.get("x", 0.0)) - gx, float(opp.get("y", 0.0)) - gy) <= 1.05:
                        do_tackle = True
                        break
        return make_action(mx, my, stam > 0.05, False, 0.0, 0.0, 0.0, 0.0, do_tackle, False, 0.0)

    ray_dx = max(0.8, bx - (-hl - 0.6))
    ray_dy = by
    ray_len = math.hypot(ray_dx, ray_dy)
    depth = 1.85 if bx > 2.0 else (0.95 if bx < -hl + 9.0 else 1.35)
    tx = -hl + depth
    scale_r = (tx - (-hl - 0.6)) / max(0.8, ray_dx)
    ty = clamp(ray_dy * scale_r, -ghw + 0.42, ghw - 0.42)
    if ray_len < 5.5:
        tx = -hl + 0.78
        ty = clamp(by * 0.72, -ghw + 0.35, ghw - 0.35)

    d_pos = math.hypot(tx - gx, ty - gy)
    want_sprint = (d_pos > 1.1 and bx < 0.0 and stam > 0.12) or (d_pos > 2.5 and stam > 0.35)
    mx, my = steer_to(gk, tx, ty, 0.0, 0.0, arrive_stop=True, sprint=want_sprint)
    return make_action(mx, my, want_sprint, False)


def decide(obs):
    teammates = obs.get("teammates", [])
    n_tm = len(teammates)
    if n_tm == 0:
        return []

    opponents = obs.get("opponents", [])
    ball = obs.get("ball", {})
    pitch = obs.get("pitch", {})
    mode = obs.get("mode", "5v5")

    hl = float(pitch.get("half_length", 20.0 if mode == "5v5" else 12.0))
    hw = float(pitch.get("half_width", 12.0 if mode == "5v5" else 8.0))
    gw = float(pitch.get("goal_width", 4.5 if mode == "5v5" else 3.2))
    gh = float(pitch.get("goal_height", 2.2 if mode == "5v5" else 1.8))
    ghw = 0.5 * gw

    dt = float(obs.get("dt", 1.0 / 30.0))
    if not math.isfinite(dt) or dt <= 0.0:
        dt = 1.0 / 30.0

    score = obs.get("score", {})
    score_diff = int(score.get("self", 0)) - int(score.get("opponent", 0))
    time_s = float(obs.get("time_s", 0.0))
    dur_s = float(obs.get("duration_s", 180.0))
    time_left = max(0.0, dur_s - time_s)
    trailing_urg = 1.0 if (score_diff < 0 and time_left < 40.0) else 0.0
    protect_lead = 1.0 if (score_diff > 0 and time_left < 25.0) else 0.0

    max_stam_seen = 1.0
    for p in teammates:
        s = float(p.get("stamina", 1.0))
        if math.isfinite(s) and s > max_stam_seen:
            max_stam_seen = s
    for p in opponents:
        s = float(p.get("stamina", 1.0))
        if math.isfinite(s) and s > max_stam_seen:
            max_stam_seen = s
    stam_scale = 100.0 if max_stam_seen > 1.5 else 1.0

    traj = predict_ball(ball, hl, hw, ghw, gh, dt, steps=45)

    tm_inter = []
    gk_idx = -1
    for i, tm in enumerate(teammates):
        if mode == "5v5" and tm.get("role", "") == "GK" and gk_idx == -1:
            gk_idx = i
            tm_inter.append(find_intercept(tm, traj, 1.33, stam_scale, hl, hw, reach_r=0.82))
        else:
            tm_inter.append(find_intercept(tm, traj, 1.33, stam_scale, hl, hw, reach_r=0.75))

    opp_inter = []
    opp_min_t = 99.0
    opp_carrier_idx = -1
    for j, opp in enumerate(opponents):
        it = find_intercept(opp, traj, 1.33, stam_scale, hl, hw, reach_r=0.75)
        opp_inter.append(it)
        if it[0] < opp_min_t:
            opp_min_t = it[0]
            opp_carrier_idx = j

    bx = float(ball.get("x", 0.0))
    by = float(ball.get("y", 0.0))
    bz = float(ball.get("z", 0.11))
    bvx = float(ball.get("vx", 0.0))
    bvy = float(ball.get("vy", 0.0))

    field_indices = [i for i in range(n_tm) if i != gk_idx]
    chaser_idx = -1
    us_min_t = 99.0
    if field_indices:
        deepest_def = -1
        min_dx = 999.0
        for i in field_indices:
            if teammates[i].get("role", "") == "DEF":
                px_i = float(teammates[i].get("x", 0.0))
                if px_i < min_dx:
                    min_dx = px_i
                    deepest_def = i

        best_eff_t = 999.0
        for i in field_indices:
            t_i = tm_inter[i][0]
            if t_i < us_min_t:
                us_min_t = t_i
            bias = 0.0
            if i == deepest_def and len(field_indices) >= 3 and bx > -2.0:
                bias = 0.16
            d_now = math.hypot(float(teammates[i].get("x", 0.0)) - bx, float(teammates[i].get("y", 0.0)) - by)
            if d_now < 1.3:
                bias -= 0.07
            if t_i + bias < best_eff_t:
                best_eff_t = t_i + bias
                chaser_idx = i

    we_have_ball = (us_min_t + 0.10 <= opp_min_t)
    they_have_ball = (opp_min_t + 0.14 < us_min_t)

    def_indices = [i for i in field_indices if teammates[i].get("role", "") == "DEF"]
    mid_indices = [i for i in field_indices if teammates[i].get("role", "") == "MID"]
    fwd_indices = [i for i in field_indices if teammates[i].get("role", "") not in ("GK", "DEF", "MID")]

    def_pos_y = -1
    def_neg_y = -1
    if len(def_indices) >= 2:
        d0, d1 = def_indices[0], def_indices[1]
        y0 = float(teammates[d0].get("y", 0.0))
        y1 = float(teammates[d1].get("y", 0.0))
        if y0 - y1 > 1.8:
            def_pos_y, def_neg_y = d0, d1
        elif y1 - y0 > 1.8:
            def_pos_y, def_neg_y = d1, d0
        else:
            def_pos_y, def_neg_y = d0, d1
    elif len(def_indices) == 1:
        def_pos_y = def_indices[0]

    offball_targets = {}
    non_chasers = [i for i in field_indices if i != chaser_idx]

    if we_have_ball:
        line_shift = 2.8 * trailing_urg - 2.2 * protect_lead
        fwd_slot_y = 0.0
        for i in non_chasers:
            role = teammates[i].get("role", "")
            px = float(teammates[i].get("x", 0.0))
            py = float(teammates[i].get("y", 0.0))

            if i in fwd_indices or (not fwd_indices and i in mid_indices and len(non_chasers) >= 2):
                best_fy = 0.0
                best_fsc = -999.0
                tx_f = clamp(max(bx + 5.8, 3.5 + line_shift), -3.5, hl - 2.6)
                for cand_y in (-5.4, -3.2, -1.2, 1.2, 3.2, 5.4):
                    if cand_y > hw - 1.8 or cand_y < -hw + 1.8:
                        continue
                    min_od = 99.0
                    for opp in opponents:
                        if opp.get("role", "") == "GK":
                            continue
                        od = math.hypot(float(opp.get("x", 0.0)) - tx_f, float(opp.get("y", 0.0)) - cand_y)
                        if od < min_od:
                            min_od = od
                    spread_from_ball = min(4.5, abs(cand_y - by) * 0.55)
                    stay_bonus = -abs(cand_y - py) * 0.08
                    fsc = min(6.0, min_od) * 1.1 + spread_from_ball + stay_bonus
                    if fsc > best_fsc:
                        best_fsc = fsc
                        best_fy = cand_y
                fwd_slot_y = best_fy
                offball_targets[i] = (tx_f, best_fy)

        for i in non_chasers:
            if i in offball_targets:
                continue
            if i in mid_indices:
                tx_m = clamp(bx + 3.2 + line_shift * 0.5, -8.5, hl - 4.2)
                if abs(by) > 3.0:
                    ty_m = clamp(by - (5.0 if by > 0.0 else -5.0), -hw + 2.0, hw - 2.0)
                else:
                    ty_m = -4.6 if fwd_slot_y >= 0.0 else 4.6
                    ty_m = clamp(ty_m, -hw + 2.0, hw - 2.0)
                offball_targets[i] = (tx_m, ty_m)

        rem_defs = [i for i in non_chasers if i not in offball_targets]
        deepest_opp_x = 4.0
        deepest_opp_y = 0.0
        for opp in opponents:
            if opp.get("role", "") == "GK":
                continue
            ox = float(opp.get("x", 0.0))
            if ox < deepest_opp_x:
                deepest_opp_x = ox
                deepest_opp_y = float(opp.get("y", 0.0))

        if len(rem_defs) >= 2:
            d_near = rem_defs[0]
            d_far = rem_defs[1]
            if by >= 0.0 and d_far == def_pos_y:
                d_near, d_far = d_far, d_near
            elif by < 0.0 and d_far == def_neg_y:
                d_near, d_far = d_far, d_near

            side_sign = 1.0 if d_near == def_pos_y else -1.0
            tx_sup = clamp(bx - 5.2 + line_shift * 0.6, -hl + 4.5, 4.5 + line_shift)
            ty_sup = clamp(side_sign * 4.8 + by * 0.18, -hw + 2.0, hw - 2.0)
            offball_targets[d_near] = (tx_sup, ty_sup)

            tx_cov = clamp(min(bx - 7.5, deepest_opp_x - 2.4) + line_shift * 0.4, -hl + 3.6, 1.5 + line_shift)
            ty_cov = clamp(deepest_opp_y * 0.60, -4.6, 4.6)
            offball_targets[d_far] = (tx_cov, ty_cov)
        elif len(rem_defs) == 1:
            d_only = rem_defs[0]
            tx_cov = clamp(min(bx - 6.5, deepest_opp_x - 2.2) + line_shift * 0.4, -hl + 3.6, 2.0 + line_shift)
            ty_cov = clamp(deepest_opp_y * 0.55 + by * 0.15, -4.5, 4.5)
            offball_targets[d_only] = (tx_cov, ty_cov)
    else:
        back_pool = list(non_chasers)
        back_pool.sort(key=lambda idx: (0 if teammates[idx].get("role", "") == "DEF" else (1 if teammates[idx].get("role", "") == "MID" else 2), float(teammates[idx].get("x", 0.0))))

        threats = []
        for j, opp in enumerate(opponents):
            if j == opp_carrier_idx or opp.get("role", "") == "GK":
                continue
            ox = float(opp.get("x", 0.0)) + float(opp.get("vx", 0.0)) * 0.20
            oy = float(opp.get("y", 0.0)) + float(opp.get("vy", 0.0)) * 0.20
            if ox < 8.5:
                threats.append((ox, oy))
        threats.sort(key=lambda pt: pt[0])

        if len(back_pool) >= 1:
            b0 = back_pool[0]
            goal_dx = bx - (-hl)
            goal_dy = by
            glen = max(1.0, math.hypot(goal_dx, goal_dy))
            stand_d = clamp(glen * 0.52, 3.4, 11.5)
            tx0 = clamp(-hl + (goal_dx / glen) * stand_d, -hl + 3.1, 1.5)
            ty0 = clamp((goal_dy / glen) * stand_d, -hw + 2.0, hw - 2.0)
            if tx0 < -hl + 4.8 and abs(ty0) < 1.35:
                ty0 = 1.45 if ty0 >= 0.0 else -1.45
            offball_targets[b0] = (tx0, ty0)

        if len(back_pool) >= 2:
            b1 = back_pool[1]
            if threats:
                mx_t, my_t = threats[0]
                gdx = mx_t - (-hl)
                gdy = my_t
                gl = max(1.0, math.hypot(gdx, gdy))
                mark_d = max(3.0, gl - 1.45)
                tx1 = clamp(-hl + (gdx / gl) * mark_d, -hl + 3.0, 2.0)
                ty1 = clamp((gdy / gl) * mark_d * 0.85 + by * 0.15, -hw + 1.8, hw - 1.8)
            else:
                opp_side = -1.0 if by >= 0.0 else 1.0
                tx1 = clamp(bx - 4.8, -hl + 3.4, 1.0)
                ty1 = clamp(opp_side * 3.6, -hw + 2.2, hw - 2.2)
            offball_targets[b1] = (tx1, ty1)

        if len(back_pool) >= 3:
            b2 = back_pool[2]
            if len(threats) >= 2 and bx < 0.0:
                mx_t, my_t = threats[1]
                tx2 = clamp(mx_t - 1.6, -hl + 4.2, 4.0)
                ty2 = clamp(my_t * 0.82, -hw + 2.0, hw - 2.0)
            else:
                tx2 = clamp(bx + 4.5 + 2.0 * trailing_urg, -5.5, 6.5)
                ty2 = clamp(-by * 0.45, -5.2, 5.2)
            offball_targets[b2] = (tx2, ty2)

    ot_keys = list(offball_targets.keys())
    for a_i in range(len(ot_keys)):
        ka = ot_keys[a_i]
        ax, ay = offball_targets[ka]
        for b_i in range(a_i + 1, len(ot_keys)):
            kb = ot_keys[b_i]
            bx_t, by_t = offball_targets[kb]
            dd = math.hypot(ax - bx_t, ay - by_t)
            if dd < 3.8:
                push = 0.5 * (3.8 - dd)
                if dd > 1e-4:
                    ux = (ax - bx_t) / dd
                    uy = (ay - by_t) / dd
                else:
                    ux, uy = 0.0, 1.0
                ax = clamp(ax + ux * push, -hl + 2.6, hl - 2.0)
                ay = clamp(ay + uy * push, -hw + 1.5, hw - 1.5)
                bx_t = clamp(bx_t - ux * push, -hl + 2.6, hl - 2.0)
                by_t = clamp(by_t - uy * push, -hw + 1.5, hw - 1.5)
                offball_targets[ka] = (ax, ay)
                offball_targets[kb] = (bx_t, by_t)

    actions = []
    for i, tm in enumerate(teammates):
        if i == gk_idx:
            actions.append(
                decide_gk_5v5(
                    gk_idx,
                    teammates,
                    opponents,
                    ball,
                    traj,
                    tm_inter[gk_idx],
                    opp_min_t,
                    hl,
                    hw,
                    ghw,
                    gh,
                    stam_scale,
                )
            )
            continue

        stun = float(tm.get("stun_timer", 0.0))
        dive_t = float(tm.get("dive_timer", 0.0))
        if stun > 0.0 or dive_t > 0.0:
            actions.append(make_action())
            continue

        px = float(tm.get("x", 0.0))
        py = float(tm.get("y", 0.0))
        kcd = float(tm.get("kick_cd", 0.0))
        tcd = float(tm.get("tackle_cd", 0.0))
        stam = clamp(float(tm.get("stamina", stam_scale)) / stam_scale, 0.0, 1.0)

        dist_ball = math.hypot(bx - px, by - py)
        can_kick = (dist_ball <= 0.91) and (bz <= 1.34) and (kcd <= 0.0)

        if can_kick:
            sh_sc, sh_pwr, sh_az, sh_el, sh_sp = evaluate_shot(ball, opponents, hl, ghw, gh, trailing_urg)
            pa_sc, pa_pwr, pa_az, pa_el, pa_sp = evaluate_passes(i, teammates, opponents, ball, hl, hw, stam_scale, is_gk=False)
            dr_kick, dr_sc, dr_pwr, dr_az, dr_el, dr_sp, dr_tx, dr_ty = evaluate_dribble_and_clear(tm, ball, opponents, hl, hw, ghw)

            nearest_opp_d = 99.0
            for opp in opponents:
                if float(opp.get("stun_timer", 0.0)) <= 0.2:
                    od = math.hypot(float(opp.get("x", 0.0)) - bx, float(opp.get("y", 0.0)) - by)
                    if od < nearest_opp_d:
                        nearest_opp_d = od

            if nearest_opp_d < 1.85:
                dr_sc -= 1.6

            if sh_sc >= max(pa_sc - 0.35, dr_sc - 0.25) and sh_sc > 2.4:
                mx, my = steer_to(tm, bx + math.cos(sh_az), by + math.sin(sh_az), 0.0, 0.0, arrive_stop=False, sprint=(stam > 0.05))
                actions.append(make_action(mx, my, stam > 0.05, True, sh_pwr, sh_az, sh_el, sh_sp))
                continue

            if pa_sc >= dr_sc + 0.35 and pa_sc > 2.3:
                mx, my = steer_to(tm, bx, by, bvx, bvy, arrive_stop=False, sprint=(stam > 0.05))
                actions.append(make_action(mx, my, stam > 0.05, True, pa_pwr, pa_az, pa_el, pa_sp))
                continue

            if not dr_kick and sh_sc > 1.2 and bx > hl - 8.5:
                mx, my = steer_to(tm, dr_tx, dr_ty, 0.0, 0.0, arrive_stop=False, sprint=(stam > 0.05))
                actions.append(make_action(mx, my, stam > 0.05, True, sh_pwr, sh_az, sh_el, sh_sp))
                continue

            mx, my = steer_to(tm, dr_tx, dr_ty, 0.0, 0.0, arrive_stop=False, sprint=(stam > 0.05))
            if dr_kick:
                actions.append(make_action(mx, my, stam > 0.05, True, dr_pwr, dr_az, dr_el, dr_sp))
            else:
                actions.append(make_action(mx, my, stam > 0.05, False))
            continue

        do_tackle = False
        if tcd <= 0.0 and dist_ball <= 1.75:
            for opp in opponents:
                if float(opp.get("stun_timer", 0.0)) > 0.05:
                    continue
                ox = float(opp.get("x", 0.0))
                oy = float(opp.get("y", 0.0))
                if math.hypot(ox - px, oy - py) <= 1.11 and math.hypot(ox - bx, oy - by) <= 1.60:
                    do_tackle = True
                    break

        if i == chaser_idx:
            my_t, ix, iy, _ = tm_inter[i]
            tx_c, ty_c = ix, iy
            tvx_c, tvy_c = 0.0, 0.0

            if they_have_ball and opp_carrier_idx >= 0 and dist_ball > 2.2:
                _, oix, oiy, _ = opp_inter[opp_carrier_idx]
                gdx = -hl - oix
                gdy = -oiy
                gl = max(0.5, math.hypot(gdx, gdy))
                cushion = min(0.95, max(0.0, (dist_ball - 2.0) * 0.25))
                tx_c = clamp(oix + (gdx / gl) * cushion, -hl + 0.5, hl - 0.5)
                ty_c = clamp(oiy + (gdy / gl) * cushion, -hw + 0.5, hw - 0.5)
            elif math.hypot(bvx, bvy) < 2.2 and (opp_min_t - my_t > 0.32) and px > ix + 0.22 and dist_ball < 2.2:
                tx_c = max(-hl + 0.4, ix - 0.26)
                ty_c = iy + (0.32 if py >= iy else -0.32)
            elif dist_ball < 1.8:
                tvx_c = bvx * 0.35
                tvy_c = bvy * 0.35

            want_sprint = (stam > 0.04) and (math.hypot(tx_c - px, ty_c - py) > 0.35 or dist_ball > 0.5)
            mx, my = steer_to(tm, tx_c, ty_c, tvx_c, tvy_c, arrive_stop=False, sprint=want_sprint)
            actions.append(make_action(mx, my, want_sprint, False, 0.0, 0.0, 0.0, 0.0, do_tackle))
        else:
            tx_o, ty_o = offball_targets.get(i, (clamp(bx - 4.0, -hl + 4.0, hl - 4.0), clamp(-by * 0.5, -hw + 2.0, hw - 2.0)))
            d_goal_target = math.hypot(tx_o - px, ty_o - py)

            emerg_def = (not we_have_ball) and (bx < 2.5) and (px > tx_o + 1.4) and (d_goal_target > 1.3)
            att_run = we_have_ball and (tm.get("role", "") in ("FWD", "MID")) and (tx_o > px + 1.8) and (d_goal_target > 2.2)

            if emerg_def and stam > 0.08:
                want_sprint = True
            elif att_run and stam > (0.34 - 0.12 * trailing_urg):
                want_sprint = True
            elif d_goal_target > 4.2 and stam > 0.55:
                want_sprint = True
            else:
                want_sprint = False

            mx, my = steer_to(tm, tx_o, ty_o, 0.0, 0.0, arrive_stop=True, sprint=want_sprint)
            actions.append(make_action(mx, my, want_sprint, False, 0.0, 0.0, 0.0, 0.0, do_tackle))

    return actions
