import math


def clamp(val, lo, hi):
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def safe_float(val, lo, hi, fallback=0.0):
    if not math.isfinite(val):
        return fallback
    if val < lo:
        return lo
    if val > hi:
        return hi
    return float(val)


def hypot2(dx, dy):
    return math.hypot(dx, dy)


def point_seg_dist(px, py, ax, ay, bx, by):
    abx = bx - ax
    aby = by - ay
    len2 = abx * abx + aby * aby
    if len2 < 1e-9:
        return math.hypot(px - ax, py - ay), 0.0
    u = ((px - ax) * abx + (py - ay) * aby) / len2
    u_clamped = clamp(u, 0.0, 1.0)
    cx = ax + u_clamped * abx
    cy = ay + u_clamped * aby
    return math.hypot(px - cx, py - cy), u_clamped


def predict_ball(ball, pitch, dt, steps=54):
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    gw_half = float(pitch["goal_width"]) * 0.5
    gh = float(pitch["goal_height"])

    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])
    bvx = float(ball["vx"])
    bvy = float(ball["vy"])
    bvz = float(ball["vz"])
    bspin = float(ball.get("spin", 0.0))

    ground_z = bz if (bz < 0.20 and abs(bvz) < 0.04) else 0.0
    ball_r = 0.11

    traj = []
    own_threat = None

    for step in range(1, steps + 1):
        t = step * dt
        prev_x = bx
        prev_y = by
        prev_z = bz

        # Magnus lateral acceleration in horizontal plane: omega_z x v
        ax_m = -0.0105 * bspin * bvy
        ay_m = 0.0105 * bspin * bvx
        bvx += ax_m * dt
        bvy += ay_m * dt

        if bz > ground_z + 0.01 or abs(bvz) > 0.08:
            bvz -= 9.81 * dt
            bvx *= 0.994
            bvy *= 0.994
            bvz *= 0.996
        else:
            bz = ground_z
            bvz = 0.0
            bvx *= 0.984
            bvy *= 0.984

        bspin *= 0.990

        bx += bvx * dt
        by += bvy * dt
        bz += bvz * dt

        if bz <= ground_z:
            bz = ground_z
            if bvz < -0.45:
                bvz = -bvz * 0.60
                bvx *= 0.93
                bvy *= 0.93
            else:
                bvz = 0.0

        # Side walls
        if by > hw - ball_r:
            by = hw - ball_r
            if bvy > 0.0:
                bvy = -bvy * 0.72
        elif by < -hw + ball_r:
            by = -hw + ball_r
            if bvy < 0.0:
                bvy = -bvy * 0.72

        # Check own goal plane crossing (x = -hl + 0.35 save plane and x = -hl goal line)
        save_plane = -hl + 0.45
        if own_threat is None and prev_x > save_plane and bx <= save_plane and bvx < -0.5:
            denom = prev_x - bx
            frac = clamp((prev_x - save_plane) / max(1e-6, denom), 0.0, 1.0)
            yc = prev_y + frac * (by - prev_y)
            zc = prev_z + frac * (bz - prev_z)
            tc = (step - 1 + frac) * dt
            if abs(yc) <= gw_half + 0.65 and zc <= gh + 0.45:
                own_threat = (tc, save_plane, yc, zc)

        in_goal_mouth = (abs(by) < gw_half) and (bz < gh)

        # End walls outside goal mouth
        if bx > hl - ball_r:
            if in_goal_mouth:
                traj.append((t, bx, by, bz, bvx, bvy, bvz, 1))
                break
            bx = hl - ball_r
            if bvx > 0.0:
                bvx = -bvx * 0.70
        elif bx < -hl + ball_r:
            if in_goal_mouth:
                if own_threat is None:
                    own_threat = (t, -hl + 0.25, by, bz)
                traj.append((t, bx, by, bz, bvx, bvy, bvz, -1))
                break
            bx = -hl + ball_r
            if bvx < 0.0:
                bvx = -bvx * 0.70

        traj.append((t, bx, by, bz, bvx, bvy, bvz, 0))

    if not traj:
        traj.append((dt, bx, by, bz, bvx, bvy, bvz, 0))

    return traj, own_threat


def find_intercept(player, ball, traj, can_sprint, reach=0.86):
    px = float(player["x"])
    py = float(player["y"])
    pvx = float(player["vx"])
    pvy = float(player["vy"])
    stun = max(0.0, float(player.get("stun_timer", 0.0)))
    dive_t = max(0.0, float(player.get("dive_timer", 0.0)))
    wait_t = max(stun, dive_t)
    vmax = 7.35 if can_sprint else 4.88

    # Immediate reach check at t = 0
    bx0 = float(ball["x"])
    by0 = float(ball["y"])
    bz0 = float(ball["z"])
    if wait_t <= 1e-4 and bz0 <= 1.34 and math.hypot(bx0 - px, by0 - py) <= reach:
        return 0.0, bx0, by0, bz0, 0

    for idx, pt in enumerate(traj):
        t, bx, by, bz, _, _, _, goal_flag = pt
        if goal_flag != 0:
            break
        if bz > 1.33:
            continue
        eff_t = t - wait_t
        if eff_t <= 0.0:
            continue
        # Account for initial velocity inertia over short horizons
        inertia_tau = min(eff_t, 0.16)
        proj_px = px + pvx * inertia_tau * 0.55
        proj_py = py + pvy * inertia_tau * 0.55
        dist = math.hypot(bx - proj_px, by - proj_py)
        avail_d = reach + vmax * max(0.0, eff_t - 0.045)
        if dist <= avail_d:
            return t, bx, by, bz, idx

    last_t, lbx, lby, lbz, _, _, _, _ = traj[-1]
    extra_t = math.hypot(lbx - px, lby - py) / max(1.0, vmax)
    return last_t + wait_t + extra_t, lbx, lby, lbz, len(traj) - 1


def steer_to(me, tx, ty, tvx=0.0, tvy=0.0, arrive=False, sprint_flag=True):
    px = float(me["x"])
    py = float(me["y"])
    vx = float(me["vx"])
    vy = float(me["vy"])
    vmax = 7.4 if sprint_flag else 4.9

    dx = tx - px
    dy = ty - py
    dist = math.hypot(dx, dy)

    if arrive and dist < 0.04 and math.hypot(vx - tvx, vy - tvy) < 0.25:
        return 0.0, 0.0

    if dist > 1e-6:
        ux = dx / dist
        uy = dy / dist
    else:
        ux = 1.0
        uy = 0.0

    if arrive:
        want_spd = min(vmax, dist * 4.8)
        want_vx = ux * want_spd + tvx * 0.65
        want_vy = uy * want_spd + tvy * 0.65
        cmd_x = (want_vx - 0.42 * vx) / vmax
        cmd_y = (want_vy - 0.42 * vy) / vmax
    else:
        lead_dt = clamp(dist / max(4.0, vmax), 0.0, 0.12)
        ldx = dx + tvx * lead_dt
        ldy = dy + tvy * lead_dt
        ldist = math.hypot(ldx, ldy)
        if ldist > 1e-6:
            lux = ldx / ldist
            luy = ldy / ldist
        else:
            lux, luy = ux, uy
        want_vx = lux * vmax
        want_vy = luy * vmax
        # Counteract lateral velocity drift so player cuts sharply onto ball without orbiting
        cmd_x = (1.36 * want_vx - 0.36 * vx) / vmax
        cmd_y = (1.36 * want_vy - 0.36 * vy) / vmax

    mag = math.hypot(cmd_x, cmd_y)
    if not arrive and dist > 0.22 and mag > 1e-6:
        cmd_x /= mag
        cmd_y /= mag
    elif mag > 1.0:
        cmd_x /= mag
        cmd_y /= mag

    return safe_float(cmd_x, -1.0, 1.0), safe_float(cmd_y, -1.0, 1.0)


def safe_approach_point(me, tx, ty, ball, pitch, can_kick_soon):
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    gw_half = float(pitch["goal_width"]) * 0.5

    px = float(me["x"])
    py = float(me["y"])
    bx = float(ball["x"])
    by = float(ball["y"])
    kick_cd = float(me.get("kick_cd", 0.0))

    # Avoid bumping ball into own goal when recovering from ahead of the ball (+x side)
    near_own_mouth = (bx < -hl + 3.4) and (abs(by) < gw_half + 1.15)
    must_wrap = (px > bx - 0.10) and ((kick_cd > 0.035 and not can_kick_soon) or near_own_mouth)

    if must_wrap:
        dist_pb = math.hypot(bx - px, by - py)
        if dist_pb < 2.4:
            # Choose lateral side that keeps us away from own-goal center ray or uses shorter arc
            if near_own_mouth:
                side = 1.0 if by >= 0.0 else -1.0
                if abs(by) < 0.35:
                    side = 1.0 if py >= by else -1.0
            else:
                side = 1.0 if py >= by else -1.0
            offset = 0.80 if kick_cd > 0.035 else 0.58
            wy = clamp(ty + side * offset, -hw + 0.65, hw - 0.65)
            wx = clamp(tx - 0.28, -hl + 0.45, hl - 0.45)
            return wx, wy

    return tx, ty


def compute_elevation_for_target(dist_2d, speed, ball_z, target_z):
    v_eff = max(6.0, speed * 0.96)
    t_est = (dist_2d / v_eff) * (1.0 + 0.0075 * dist_2d)
    t_est = max(0.05, t_est)
    drop = 0.5 * 9.81 * t_est * t_est
    needed_vz = (target_z - ball_z + drop) / t_est
    sin_theta = clamp(needed_vz / max(6.0, speed), 0.0, 0.70)
    theta = math.asin(sin_theta)
    max_theta = math.radians(46.0)
    return clamp(theta / max_theta, 0.0, 0.82)


def evaluate_shot(me, ball, opponents, pitch, mode, desperate=False):
    hl = float(pitch["half_length"])
    gw_half = float(pitch["goal_width"]) * 0.5
    gh = float(pitch["goal_height"])

    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])

    dx_goal = hl - bx
    if dx_goal <= 0.35:
        return None

    # Check angular goal opening from current ball position (avoid hopeless dead-corner shots)
    post_margin = 0.24 if mode == "1v1" else 0.27
    y_max = max(0.35, gw_half - post_margin)
    ang_left = math.atan2(y_max - by, dx_goal)
    ang_right = math.atan2(-y_max - by, dx_goal)
    cone_angle = ang_left - ang_right

    min_cone = 0.075 if desperate else 0.098
    if cone_angle < min_cone and bx > hl - 2.6 and abs(by) > gw_half + 0.5:
        return None

    max_range_x = -5.0 if (mode == "1v1" or desperate) else -1.5
    if bx < max_range_x:
        # Only shoot from very deep in 1v1 if opponent is completely out of the play (empty net!)
        if mode != "1v1":
            return None

    shot_power = 0.95 if dx_goal < 3.2 else 1.0
    shot_speed = shot_power * 22.0

    num_targets = 11
    spins = (0.0, 0.45, -0.45, 0.82, -0.82)

    best_choice = None
    best_score = -1e9

    for ti in range(num_targets):
        frac_t = (ti / float(num_targets - 1)) * 2.0 - 1.0
        ty_final = frac_t * y_max

        dist_goal = math.hypot(dx_goal, ty_final - by)
        t_goal = (dist_goal / (shot_speed * 0.94)) * (1.0 + 0.007 * dist_goal)

        for sp in spins:
            # Nominal lateral Magnus deflection (+sp curves +y / left)
            a_lat = 0.011 * (sp * 28.0) * (shot_speed * 0.93)
            bend_y = 0.5 * a_lat * t_goal * t_goal
            ty_aim = ty_final - bend_y

            # Post-safety invariant: even if actual Magnus is 0.25x or 1.85x nominal, ball lands inside post!
            land_low = ty_aim + 0.25 * bend_y
            land_high = ty_aim + 1.85 * bend_y
            hard_post = gw_half - (0.19 if desperate else 0.23)
            if abs(ty_aim) > hard_post + 0.14 and (sp * ty_aim >= 0.0):
                continue
            if abs(land_low) > hard_post or abs(land_high) > hard_post:
                continue

            min_margin = 99.0
            for opp in opponents:
                ox = float(opp["x"])
                oy = float(opp["y"])
                ovx = float(opp["vx"])
                ovy = float(opp["vy"])
                ostun = max(0.0, float(opp.get("stun_timer", 0.0)))
                orole = opp.get("role", "")

                if ox < bx - 0.55:
                    continue

                u = clamp((ox - bx) / max(0.5, dx_goal), 0.06, 1.0)
                px_u = bx + u * dx_goal
                py_u = by + u * (ty_aim - by) + (u * u) * bend_y
                t_u = u * t_goal

                eff_t = max(0.0, t_u - ostun)
                tau = min(eff_t, 0.15)
                o_proj_x = ox + ovx * tau * 0.55
                o_proj_y = oy + ovy * tau * 0.55
                d_opp = math.hypot(px_u - o_proj_x, py_u - o_proj_y)

                if mode == "5v5" and orole == "GK":
                    # 5v5 GK has 1.75m lateral dive save radius
                    dive_reach = 1.68 if eff_t >= 0.16 else (0.65 + 6.2 * eff_t)
                    opp_cover = dive_reach + 3.2 * max(0.0, eff_t - 0.14)
                else:
                    opp_cover = 0.56 + 7.2 * max(0.0, eff_t - 0.05)

                margin = d_opp - opp_cover
                if margin < min_margin:
                    min_margin = margin

            # Prefer clear corners, concise flight time, and gentle spin unless spin unlocks clearance
            corner_bonus = 0.22 * (abs(ty_final) / max(0.4, y_max))
            spin_cost = 0.09 * abs(sp)
            dist_penalty = 0.045 * max(0.0, dist_goal - 8.5)
            score = min_margin * 2.4 + corner_bonus - spin_cost - dist_penalty

            if score > best_score:
                best_score = score
                az = math.atan2(ty_aim - by, dx_goal)
                # Aim knee-to-chest height (avoids ground friction, safely under crossbar)
                z_tgt = 0.52 if mode == "1v1" else 0.86
                if dist_goal < 4.2:
                    z_tgt = min(z_tgt, gh * 0.34)
                z_tgt = min(z_tgt, gh - 0.44)
                elev = compute_elevation_for_target(dist_goal, shot_speed, bz, z_tgt)
                best_choice = (shot_power, az, elev, sp, min_margin, score)

    if best_choice is None:
        return None

    shot_power, az, elev, sp, min_margin, _ = best_choice

    # Decide whether this shot beats holding/dribbling closer
    if bx < -0.5:
        req_margin = 0.70 if not desperate else 0.38
    elif bx < 2.5:
        req_margin = 0.36 if not desperate else 0.18
    elif bx < 6.5:
        req_margin = 0.16 if not desperate else 0.02
    else:
        # Inside close danger zone: pull the trigger whenever even a narrow lane exists
        req_margin = -0.04 if not desperate else -0.18

    if min_margin >= req_margin:
        return shot_power, az, elev, sp

    return None


def evaluate_dribble_or_clear(me, ball, opponents, pitch, mode):
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    gw_half = float(pitch["goal_width"]) * 0.5

    bx = float(ball["x"])
    by = float(ball["y"])
    px = float(me["x"])
    py = float(me["y"])
    pvx = float(me["vx"])
    pvy = float(me["vy"])

    # Check if pinned deep in our own danger zone under immediate pressure -> crisp wing clearance!
    nearest_opp_d = 99.0
    nearest_opp = None
    for opp in opponents:
        d = math.hypot(float(opp["x"]) - bx, float(opp["y"]) - by)
        if d < nearest_opp_d:
            nearest_opp_d = d
            nearest_opp = opp

    in_own_danger = (bx < -hl + 4.2) and (nearest_opp_d < 2.4)
    if in_own_danger:
        best_clr = None
        best_clr_score = -1e9
        clr_angles = (-1.15, -0.85, -0.58, -0.35, 0.35, 0.58, 0.85, 1.15)
        for ang in clr_angles:
            # Never clear across our own goal mouth!
            if abs(by) < gw_half + 1.8 and (by * ang < -0.05) and bx < -hl + 3.0:
                continue
            tx = bx + 9.0 * math.cos(ang)
            ty = by + 9.0 * math.sin(ang)
            if abs(ty) > hw + 1.2:
                continue
            min_seg_d = 99.0
            for opp in opponents:
                sd, _ = point_seg_dist(float(opp["x"]), float(opp["y"]), bx, by, tx, ty)
                if sd < min_seg_d:
                    min_seg_d = sd
            wing_pref = 0.35 if (by * math.sin(ang) >= 0.0) else -0.25
            sc = min_seg_d * 2.5 + math.cos(ang) * 1.4 + wing_pref
            if sc > best_clr_score:
                best_clr_score = sc
                best_clr = ang
        if best_clr is not None and best_clr_score > 1.8:
            return 0.84, best_clr, 0.24, 0.0

    # Controlled dribble / ankle-breaker touch evaluation
    angles_deg = (-76, -58, -42, -28, -15, 0, 15, 28, 42, 58, 76, -98, 98)
    touch_dists = (2.3, 3.6) if nearest_opp_d < 3.2 else (3.1, 4.6)

    best_drib = None
    best_score = -1e9

    for deg in angles_deg:
        ang = math.radians(deg)
        ca = math.cos(ang)
        sa = math.sin(ang)

        for td in touch_dists:
            nx = bx + td * ca
            ny = by + td * sa

            # Keep ball comfortably inside playable pitch & away from dead end-line corners
            if nx > hl - 1.15 or nx < -hl + 1.8:
                continue
            if abs(ny) > hw - 0.95:
                continue
            # Never dribble across own goal front
            if nx < -hl + 4.0 and abs(ny) < gw_half + 1.0:
                continue
            # Avoid pushing deeper into dead offensive corners
            if nx > hl - 2.6 and abs(ny) > gw_half + 2.1 and abs(ny) >= abs(by):
                continue

            # Estimate our time vs opponents' time to reach (nx, ny)
            my_tau = 0.14
            my_proj_x = px + pvx * my_tau * 0.5
            my_proj_y = py + pvy * my_tau * 0.5
            t_me_reach = max(0.24, math.hypot(nx - my_proj_x, ny - my_proj_y) / 7.1)

            min_opp_adv = 99.0
            min_ray_clear = 99.0
            ankle_break_bonus = 0.0

            for opp in opponents:
                ox = float(opp["x"])
                oy = float(opp["y"])
                ovx = float(opp["vx"])
                ovy = float(opp["vy"])
                ostun = max(0.0, float(opp.get("stun_timer", 0.0)))

                sd, u_seg = point_seg_dist(ox, oy, bx, by, nx, ny)
                if u_seg > 0.05 and sd < min_ray_clear:
                    min_ray_clear = sd

                o_proj_x = ox + ovx * 0.14 * 0.55
                o_proj_y = oy + ovy * 0.14 * 0.55
                t_opp_reach = ostun + math.hypot(nx - o_proj_x, ny - o_proj_y) / 7.1
                adv = t_opp_reach - t_me_reach
                if adv < min_opp_adv:
                    min_opp_adv = adv

                # Exploit opponent lateral momentum (cut opposite to their rush velocity!)
                if math.hypot(ox - bx, oy - by) < 3.6 and ox > bx - 0.5:
                    opp_lat_v = -sa * ovx + ca * ovy
                    if (sa * ovy) < -0.5:
                        ankle_break_bonus = max(ankle_break_bonus, min(0.65, abs(ovy) * 0.11))
                    _ = opp_lat_v

            if min_ray_clear < 0.72:
                # Blocked straight into opponent body!
                continue

            # Progress toward central attacking slot (x ~ hl - 4.0, |y| ~ 1.0)
            slot_x = hl - 3.6
            curr_slot_d = math.hypot(slot_x - bx, 0.0 - by * 0.75)
            next_slot_d = math.hypot(slot_x - nx, 0.0 - ny * 0.75)
            progress = curr_slot_d - next_slot_d

            safety_weight = 3.2 if min_opp_adv < 0.18 else 1.65
            ray_bonus = min(1.3, (min_ray_clear - 0.72) * 0.9)
            wall_pen = 0.35 if abs(ny) > hw - 1.9 else 0.0

            score = progress * 1.35 + min_opp_adv * safety_weight + ray_bonus + ankle_break_bonus - wall_pen
            if score > best_score:
                best_score = score
                # Calibrate kick power so ball rolls right to ~td without racing out of bounds
                pwr = clamp(0.16 + 0.058 * td, 0.22, 0.46)
                best_drib = (pwr, ang, 0.02, 0.0)

    if best_drib is not None:
        return best_drib

    # Fallback escape touch away from closest opponent
    if nearest_opp is not None:
        away_ang = math.atan2(by - float(nearest_opp["y"]), bx - float(nearest_opp["x"]))
        # Bias slightly away from own goal
        escape_x = math.cos(away_ang) + 0.45
        escape_y = math.sin(away_ang)
        if abs(by) > hw - 1.5:
            escape_y = -0.6 if by > 0.0 else 0.6
        return 0.36, math.atan2(escape_y, escape_x), 0.05, 0.0

    return 0.34, 0.0, 0.0, 0.0


def evaluate_pass_5v5(me, ball, teammates, opponents, pitch):
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    bx = float(ball["x"])
    by = float(ball["y"])
    my_id = me.get("id", -1)

    best_pass = None
    best_score = 1.65  # Threshold so we only pass when clearly better than dribbling

    for tm in teammates:
        if tm.get("id", -2) == my_id:
            continue
        if tm.get("role", "") == "GK":
            continue
        if float(tm.get("stun_timer", 0.0)) > 0.15:
            continue

        tx0 = float(tm["x"])
        ty0 = float(tm["y"])
        # Lead teammate slightly forward into open attacking space
        lead_x = clamp(tx0 + 1.8, -hl + 3.0, hl - 2.0)
        lead_y = clamp(ty0 * 0.92, -hw + 1.4, hw - 1.4)

        dp = math.hypot(lead_x - bx, lead_y - by)
        if dp < 3.2 or dp > 24.0:
            continue
        # Avoid risky backward passes in own half
        if bx < 0.0 and lead_x < bx - 1.0:
            continue

        v_pass = clamp(8.5 + 0.58 * dp, 9.5, 20.5)
        pwr = clamp(v_pass / 22.0, 0.40, 0.94)
        t_ball = (dp / (v_pass * 0.90)) * (1.0 + 0.008 * dp)

        min_lane = 99.0
        opp_at_recv = 99.0
        intercepted = False

        for opp in opponents:
            ox = float(opp["x"])
            oy = float(opp["y"])
            ostun = max(0.0, float(opp.get("stun_timer", 0.0)))
            sd, u_seg = point_seg_dist(ox, oy, bx, by, lead_x, lead_y)
            if 0.05 < u_seg < 0.98:
                t_seg = u_seg * t_ball
                opp_reach = 0.60 + 7.0 * max(0.0, t_seg - ostun)
                if sd < opp_reach:
                    intercepted = True
                    break
                if sd - opp_reach < min_lane:
                    min_lane = sd - opp_reach
            d_recv = math.hypot(ox - lead_x, oy - lead_y)
            if d_recv < opp_at_recv:
                opp_at_recv = d_recv

        if intercepted:
            continue

        x_gain = lead_x - bx
        central_bonus = max(0.0, 1.5 - abs(lead_y) * 0.14) if lead_x > 4.0 else 0.0
        open_bonus = min(3.5, opp_at_recv * 0.45)
        lane_bonus = min(1.5, min_lane * 0.6)

        sc = x_gain * 0.34 + open_bonus + central_bonus + lane_bonus
        if sc > best_score:
            best_score = sc
            az = math.atan2(lead_y - by, lead_x - bx)
            best_pass = (pwr, az, 0.04, 0.0)

    return best_pass


def pack_action(mx, my, sprint, kick, kp, ka, ke, ks, tackle, dive, dy):
    return {
        "move_x": safe_float(mx, -1.0, 1.0, 0.0),
        "move_y": safe_float(my, -1.0, 1.0, 0.0),
        "sprint": bool(sprint),
        "kick": bool(kick),
        "kick_power": safe_float(kp, 0.0, 1.0, 0.0),
        "kick_azimuth": safe_float(ka, -math.pi, math.pi, 0.0),
        "kick_elevation": safe_float(ke, 0.0, 1.0, 0.0),
        "kick_spin": safe_float(ks, -1.0, 1.0, 0.0),
        "tackle": bool(tackle),
        "dive": bool(dive),
        "dive_y": safe_float(dy, -1.0, 1.0, 0.0),
    }


def decide_1v1_duel(obs, pitch, ball, traj, own_threat, me, opponents, stam_norm, desperate, lead_protect):
    dt = float(obs.get("dt", 1.0 / 30.0))
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    gw_half = float(pitch["goal_width"]) * 0.5
    score_sum = int(obs["score"]["self"]) + int(obs["score"]["opponent"])

    px = float(me["x"])
    py = float(me["y"])
    pvx = float(me["vx"])
    pvy = float(me["vy"])
    stun = float(me.get("stun_timer", 0.0))
    kick_cd = float(me.get("kick_cd", 0.0))
    tackle_cd = float(me.get("tackle_cd", 0.0))

    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])
    bvx = float(ball["vx"])
    bvy = float(ball["vy"])

    if stun > 0.04:
        return pack_action(0.0, 0.0, False, False, 0.0, 0.0, 0.0, 0.0, False, False, 0.0)

    opp = opponents[0] if opponents else None
    ox = float(opp["x"]) if opp else (hl - 1.0)
    oy = float(opp["y"]) if opp else 0.0
    ovx = float(opp["vx"]) if opp else 0.0
    ovy = float(opp["vy"]) if opp else 0.0
    ostun = float(opp.get("stun_timer", 0.0)) if opp else 0.0
    okick_cd = float(opp.get("kick_cd", 0.0)) if opp else 0.0

    can_sprint_now = (stam_norm > 0.06)
    t_me, ix_me, iy_me, _, _ = find_intercept(me, ball, traj, can_sprint_now, reach=0.87)
    if opp is not None:
        t_opp, ix_opp, iy_opp, _, _ = find_intercept(opp, ball, traj, True, reach=0.88)
    else:
        t_opp, ix_opp, iy_opp = 99.0, bx, by

    dist_me_ball = math.hypot(bx - px, by - py)
    dist_opp_ball = math.hypot(bx - ox, by - oy) if opp else 99.0
    dist_me_opp = math.hypot(ox - px, oy - py) if opp else 99.0

    # Check immediate or next-substep kick readiness
    next_bx = bx + bvx * dt
    next_by = by + bvy * dt
    next_bz = bz + float(ball["vz"]) * dt
    next_px = px + pvx * dt
    next_py = py + pvy * dt

    can_kick_exact = (dist_me_ball <= 0.92) and (bz <= 1.35) and (kick_cd <= 1e-4)
    can_kick_edge = (
        (math.hypot(next_bx - next_px, next_by - next_py) <= 0.91)
        and (min(bz, next_bz) <= 1.35)
        and (kick_cd <= dt + 1e-4)
    )
    want_kick_eval = can_kick_exact or can_kick_edge

    kick_flag = False
    kp, ka, ke, ks = 0.0, 0.0, 0.0, 0.0
    post_kick_target = None

    if want_kick_eval:
        # Special 50-50 kickoff / head-on duel break: avoid kicking straight into opponent's chest!
        head_on_block = (
            opp is not None
            and ostun <= 0.08
            and (0.35 < ox - bx < 2.25)
            and abs(oy - by) < 0.72
            and bx < 3.0
        )

        shot = None if head_on_block else evaluate_shot(me, ball, opponents, pitch, "1v1", desperate=desperate)
        if shot is not None:
            kp, ka, ke, ks = shot
            kick_flag = True
        elif head_on_block:
            # Diagonal bypass cut past charging opponent!
            if abs(oy - by) > 0.09:
                side = -1.0 if (oy > by) else 1.0
            elif abs(ovy) > 0.35:
                side = -1.0 if (ovy > 0.0) else 1.0
            else:
                side = 1.0 if (score_sum % 2 == 0) else -1.0
            # Keep away from side wall if already near one
            if by > hw - 2.4:
                side = -1.0
            elif by < -hw + 2.4:
                side = 1.0
            ka = side * 0.64
            kp = 0.37
            ke = 0.04
            ks = -side * 0.20
            kick_flag = True
            post_kick_target = (
                clamp(bx + 3.4 * math.cos(ka), -hl + 1.0, hl - 1.0),
                clamp(by + 3.4 * math.sin(ka), -hw + 0.8, hw - 0.8),
            )
        else:
            kp, ka, ke, ks = evaluate_dribble_or_clear(me, ball, opponents, pitch, "1v1")
            kick_flag = True
            est_d = 2.6 + kp * 4.5
            post_kick_target = (
                clamp(bx + est_d * math.cos(ka), -hl + 0.9, hl - 0.9),
                clamp(by + est_d * math.sin(ka), -hw + 0.8, hw - 0.8),
            )

    # Tackle decision: never interfere with an active exact kick; otherwise stun nearby opponent!
    tackle_flag = False
    if (
        not can_kick_exact
        and opp is not None
        and tackle_cd <= 1e-4
        and ostun <= 0.08
        and dist_me_opp <= 1.10
        and (dist_opp_ball <= 2.35 or dist_me_ball <= 2.15)
    ):
        # Predict 1-tick closing distance to ensure lunge lands cleanly within 1.15m
        next_d_opp = math.hypot((ox + ovx * dt) - next_px, (oy + ovy * dt) - next_py)
        if dist_me_opp <= 1.08 or next_d_opp <= 1.05:
            tackle_flag = True
            kick_flag = False

    # Movement & Tactical Positioning
    tx, ty = ix_me, iy_me
    tvx, tvy = 0.0, 0.0
    arrive_mode = False
    sprint_flag = True

    if own_threat is not None:
        # Emergency shot-on-our-goal save!
        tc, sx, sy, _ = own_threat
        # Intercept along shot line at earliest reachable point in front of own goal
        best_save = (sx, clamp(sy, -gw_half - 0.15, gw_half + 0.15))
        for pt in traj:
            pt_t, pbx, pby, pbz, _, _, _, gflag = pt
            if pbx < -hl + 0.25 or gflag != 0:
                break
            if pbz <= 1.33:
                d_s = math.hypot(pbx - px, pby - py)
                if d_s <= 0.82 + 7.35 * pt_t:
                    best_save = (pbx, pby)
                    break
        tx, ty = best_save
        sprint_flag = True
        arrive_mode = False

    elif can_kick_exact and post_kick_target is not None:
        tx, ty = post_kick_target
        sprint_flag = True

    else:
        # Decide whether to contest/attack the ball OR play goal-side defensive jockey
        opp_clearly_first = (
            opp is not None
            and ostun <= 0.08
            and (t_opp < t_me - (0.18 if not desperate else 0.34))
            and not (dist_opp_ball > 1.25 and okick_cd > 0.14)
        )
        if lead_protect and opp is not None and ostun <= 0.08 and t_opp < t_me - 0.08 and bx > -1.0:
            opp_clearly_first = True

        if not opp_clearly_first:
            # Attack / win the ball intercept!
            tx, ty = safe_approach_point(me, ix_me, iy_me, ball, pitch, can_kick_exact or can_kick_edge)
            # Conserve stamina only if opponent is stunned/far behind and we have plenty of margin
            if stam_norm < 0.38 and (t_opp - t_me > 0.85) and bx > -3.0 and not desperate:
                sprint_flag = False
            else:
                sprint_flag = True
        else:
            # Goal-side defensive shadowing & shot-cone bisector protection
            goal_anchor_x = -hl + 0.20
            goal_anchor_y = clamp(iy_opp * 0.30, -gw_half * 0.58, gw_half * 0.58)
            ray_dx = ix_opp - goal_anchor_x
            ray_dy = iy_opp - goal_anchor_y
            ray_len = max(0.25, math.hypot(ray_dx, ray_dy))
            rux = ray_dx / ray_len
            ruy = ray_dy / ray_len

            if px > ix_opp - 0.25:
                # Behind the play! Sprint back toward goal-side intercept point
                rec_d = clamp(ray_len * 0.52, 1.35, max(1.4, ray_len - 1.5))
                tx = goal_anchor_x + rux * rec_d
                ty = goal_anchor_y + ruy * rec_d
                # Slight lateral lane offset if running straight through opponent from behind isn't tackle range
                sprint_flag = True
                arrive_mode = False
            else:
                # Already goal-side! Check trigger-press vs compact shot-blocking stand-off
                lat_err, _ = point_seg_dist(px, py, goal_anchor_x, goal_anchor_y, ix_opp, iy_opp)
                close_trigger = (
                    (dist_me_ball < 2.25 and lat_err < 0.52)
                    or (okick_cd > 0.10 and dist_opp_ball > 0.95)
                    or desperate
                )
                if close_trigger and ix_opp > -hl + 2.0:
                    # Step straight up the goal-cone bisector to tackle / block touch!
                    tx, ty = ix_opp - rux * 0.35, iy_opp - ruy * 0.35
                    sprint_flag = True
                    arrive_mode = False
                else:
                    standoff = 1.85 if ray_len > 4.2 else max(1.10, ray_len * 0.42)
                    hold_d = clamp(ray_len - standoff, 1.25, max(1.30, ray_len - 1.05))
                    tx = goal_anchor_x + rux * hold_d
                    ty = goal_anchor_y + ruy * hold_d
                    tvx = ovx * 0.35
                    tvy = ovy * 0.55
                    err_to_jockey = math.hypot(tx - px, ty - py)
                    arrive_mode = True
                    # Recover stamina when cleanly holding goal-side jockey pocket!
                    sprint_flag = (err_to_jockey > 1.05) or (ray_len < 5.2 and math.hypot(ovx, ovy) > 5.2)

    mx, my = steer_to(me, tx, ty, tvx=tvx, tvy=tvy, arrive=arrive_mode, sprint_flag=sprint_flag)
    return pack_action(mx, my, sprint_flag, kick_flag, kp, ka, ke, ks, tackle_flag, False, 0.0)


def decide_5v5_team(obs, pitch, ball, traj, own_threat, teammates, opponents, stam_scale, desperate):
    dt = float(obs.get("dt", 1.0 / 30.0))
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    gw_half = float(pitch["goal_width"]) * 0.5
    gh = float(pitch["goal_height"])

    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])
    bvx = float(ball["vx"])
    bvy = float(ball["vy"])

    n_tm = len(teammates)
    tm_intercepts = []
    best_field_idx = -1
    best_field_t = 999.0
    second_field_idx = -1
    second_field_t = 999.0

    for idx, tm in enumerate(teammates):
        s_norm = float(tm.get("stamina", 1.0)) / stam_scale
        t_i, ix_i, iy_i, _, _ = find_intercept(tm, ball, traj, s_norm > 0.06, reach=0.87)
        tm_intercepts.append((t_i, ix_i, iy_i))
        if tm.get("role", "") != "GK":
            if t_i < best_field_t:
                second_field_t = best_field_t
                second_field_idx = best_field_idx
                best_field_t = t_i
                best_field_idx = idx
            elif t_i < second_field_t:
                second_field_t = t_i
                second_field_idx = idx

    best_opp_t = 999.0
    ix_opp_best, iy_opp_best = bx, by
    for opp in opponents:
        to_i, oix, oiy, _, _ = find_intercept(opp, ball, traj, True, reach=0.88)
        if to_i < best_opp_t:
            best_opp_t = to_i
            ix_opp_best, iy_opp_best = oix, oiy

    we_attacking = (best_field_t <= best_opp_t + 0.16)

    # Identify left vs right DEF so defenders never stack on top of each other
    def_indices = [i for i, tm in enumerate(teammates) if tm.get("role", "") == "DEF"]
    left_def_idx = -1
    right_def_idx = -1
    if len(def_indices) >= 2:
        d0, d1 = def_indices[0], def_indices[1]
        if float(teammates[d0]["y"]) >= float(teammates[d1]["y"]):
            left_def_idx, right_def_idx = d0, d1
        else:
            left_def_idx, right_def_idx = d1, d0
    elif len(def_indices) == 1:
        left_def_idx = def_indices[0]

    actions = []
    for idx, me in enumerate(teammates):
        role = me.get("role", "")
        px = float(me["x"])
        py = float(me["y"])
        pvx = float(me["vx"])
        pvy = float(me["vy"])
        stun = float(me.get("stun_timer", 0.0))
        dive_timer = float(me.get("dive_timer", 0.0))
        kick_cd = float(me.get("kick_cd", 0.0))
        tackle_cd = float(me.get("tackle_cd", 0.0))
        stam_norm = float(me.get("stamina", 1.0)) / stam_scale

        if stun > 0.04 or dive_timer > 0.04:
            actions.append(pack_action(0.0, 0.0, False, False, 0.0, 0.0, 0.0, 0.0, False, False, 0.0))
            continue

        dist_me_ball = math.hypot(bx - px, by - py)
        next_d_ball = math.hypot((bx + bvx * dt) - (px + pvx * dt), (by + bvy * dt) - (py + pvy * dt))
        can_kick_exact = (dist_me_ball <= 0.92) and (bz <= 1.35) and (kick_cd <= 1e-4)
        can_kick_edge = (next_d_ball <= 0.91) and (bz <= 1.35) and (kick_cd <= dt + 1e-4)

        kick_flag = False
        kp, ka, ke, ks = 0.0, 0.0, 0.0, 0.0
        dive_flag = False
        dive_y = 0.0
        tackle_flag = False

        # Goalkeeper logic with lateral 3D diving saves
        if role == "GK":
            t_gk, ix_gk, iy_gk = tm_intercepts[idx]
            if can_kick_exact or can_kick_edge:
                pass_act = evaluate_pass_5v5(me, ball, teammates, opponents, pitch)
                if pass_act is not None:
                    kp, ka, ke, ks = pass_act
                else:
                    side_ang = 0.52 if by >= 0.0 else -0.52
                    kp, ka, ke, ks = 0.88, side_ang, 0.28, 0.0
                kick_flag = True

            # Check GK dive save on fast incoming shot
            if not kick_flag and own_threat is not None:
                tc, _, yc, zc = own_threat
                dy_save = yc - py
                if (
                    tc <= 0.44
                    and bvx < -3.8
                    and 0.58 < abs(dy_save) <= 2.20
                    and zc <= min(gh + 0.15, 2.18)
                ):
                    dive_flag = True
                    dive_y = 1.0 if dy_save > 0.0 else -1.0

            sweep_ball = (
                ix_gk < -hl + 5.8
                and abs(iy_gk) < gw_half + 3.2
                and (t_gk <= best_opp_t - 0.12 or t_gk < best_field_t - 0.10)
            )
            if own_threat is not None and not dive_flag:
                _, sx, sy, _ = own_threat
                tx, ty = sx, clamp(sy, -gw_half, gw_half)
                mx, my = steer_to(me, tx, ty, arrive=False, sprint_flag=True)
                actions.append(pack_action(mx, my, True, kick_flag, kp, ka, ke, ks, False, False, 0.0))
                continue
            if sweep_ball:
                tx, ty = safe_approach_point(me, ix_gk, iy_gk, ball, pitch, can_kick_exact)
                mx, my = steer_to(me, tx, ty, arrive=False, sprint_flag=True)
                actions.append(pack_action(mx, my, True, kick_flag, kp, ka, ke, ks, False, dive_flag, dive_y))
                continue

            # Standard GK arc positioning bisecting the shot cone
            gk_x = -hl + (1.15 if bx < -6.0 else 1.75)
            gk_y = clamp(by * 0.40, -gw_half + 0.42, gw_half - 0.42)
            sprint_gk = math.hypot(gk_x - px, gk_y - py) > 0.95
            mx, my = steer_to(me, gk_x, gk_y, arrive=True, sprint_flag=sprint_gk)
            actions.append(pack_action(mx, my, sprint_gk, kick_flag, kp, ka, ke, ks, False, dive_flag, dive_y))
            continue

        # Field player on-ball actions: Shot -> Triangle Pass -> Dribble/Clear
        if can_kick_exact or can_kick_edge:
            shot = evaluate_shot(me, ball, opponents, pitch, "5v5", desperate=desperate)
            if shot is not None:
                kp, ka, ke, ks = shot
                kick_flag = True
            else:
                pass_act = evaluate_pass_5v5(me, ball, teammates, opponents, pitch)
                if pass_act is not None:
                    kp, ka, ke, ks = pass_act
                    kick_flag = True
                else:
                    kp, ka, ke, ks = evaluate_dribble_or_clear(me, ball, opponents, pitch, "5v5")
                    kick_flag = True

        # Field player tackle check
        if not can_kick_exact and tackle_cd <= 1e-4:
            for opp in opponents:
                if float(opp.get("stun_timer", 0.0)) > 0.08:
                    continue
                ox = float(opp["x"])
                oy = float(opp["y"])
                d_mo = math.hypot(ox - px, oy - py)
                d_ob = math.hypot(ox - bx, oy - by)
                if d_mo <= 1.08 and d_ob <= 2.15:
                    tackle_flag = True
                    kick_flag = False
                    break

        # Movement assignment: Primary Presser vs Second Cover vs Triangle Spacing / Goal-Side Marking
        t_i, ix_i, iy_i = tm_intercepts[idx]
        arrive_mode = True
        sprint_flag = True

        if idx == best_field_idx:
            tx, ty = safe_approach_point(me, ix_i, iy_i, ball, pitch, can_kick_exact or can_kick_edge)
            arrive_mode = False
            sprint_flag = True
        elif not we_attacking and idx == second_field_idx and bx < 4.0:
            # Second defender provides compact goal-side cover behind presser
            gx = -hl + 0.5
            gy = clamp(iy_opp_best * 0.30, -gw_half * 0.6, gw_half * 0.6)
            rdx = ix_opp_best - gx
            rdy = iy_opp_best - gy
            rlen = max(0.5, math.hypot(rdx, rdy))
            hold = clamp(rlen - 2.8, 2.2, max(2.4, rlen - 1.6))
            tx = gx + (rdx / rlen) * hold
            ty = gy + (rdy / rlen) * hold + (1.3 if py >= iy_opp_best else -1.3)
            ty = clamp(ty, -hw + 1.4, hw - 1.4)
            sprint_flag = math.hypot(tx - px, ty - py) > 1.8
        else:
            if we_attacking:
                # Attacking passing triangles & rest-defense width
                if role == "FWD":
                    tx = clamp(max(bx + 6.8, 3.5), -2.0, hl - 2.8)
                    ty = clamp(-0.48 * by + (2.2 if by <= 0.0 else -2.2), -5.8, 5.8)
                elif role == "MID":
                    tx = clamp(bx + 2.4, -7.0, hl - 4.8)
                    tri_side = -4.6 if by > 0.5 else (4.6 if by < -0.5 else (4.2 if py >= 0.0 else -4.2))
                    ty = clamp(by * 0.4 + tri_side, -hw + 2.0, hw - 2.0)
                elif idx == left_def_idx:
                    tx = clamp(bx - 6.8, -hl + 4.2, 2.8)
                    ty = clamp(by * 0.25 + 4.8, 1.4, hw - 2.0)
                else:
                    tx = clamp(bx - 6.8, -hl + 4.2, 2.8)
                    ty = clamp(by * 0.25 - 4.8, -hw + 2.0, -1.4)
            else:
                # Defensive goal-side block
                if role == "FWD":
                    tx = clamp(max(bx + 2.5, -2.5), -5.0, 6.5)
                    ty = clamp(-by * 0.35, -4.5, 4.5)
                elif role == "MID":
                    tx = clamp(bx - 3.6, -hl + 3.8, 3.5)
                    ty = clamp(by * 0.55, -hw + 2.4, hw - 2.4)
                elif idx == left_def_idx:
                    tx = clamp(min(bx - 3.2, -3.5), -hl + 3.2, 0.5)
                    ty = clamp(max(1.2, by * 0.45 + 2.8), 0.9, hw - 2.4)
                else:
                    tx = clamp(min(bx - 3.2, -3.5), -hl + 3.2, 0.5)
                    ty = clamp(min(-1.2, by * 0.45 - 2.8), -hw + 2.4, -0.9)

            # Anti-clumping spacing repulsion for off-ball support players
            rep_x, rep_y = 0.0, 0.0
            for j in range(n_tm):
                if j == idx or teammates[j].get("role", "") == "GK":
                    continue
                dx_t = tx - float(teammates[j]["x"])
                dy_t = ty - float(teammates[j]["y"])
                d_t = math.hypot(dx_t, dy_t)
                if 1e-4 < d_t < 2.8:
                    push = (2.8 - d_t) * 0.75 / d_t
                    rep_x += dx_t * push
                    rep_y += dy_t * push
            tx = clamp(tx + rep_x, -hl + 1.5, hl - 1.5)
            ty = clamp(ty + rep_y, -hw + 1.2, hw - 1.2)

            d_station = math.hypot(tx - px, ty - py)
            sprint_flag = (d_station > 2.6 and stam_norm > 0.45) or (not we_attacking and px > bx - 1.0)

        mx, my = steer_to(me, tx, ty, arrive=arrive_mode, sprint_flag=sprint_flag)
        actions.append(pack_action(mx, my, sprint_flag, kick_flag, kp, ka, ke, ks, tackle_flag, False, 0.0))

    return actions


def decide(obs):
    teammates = obs.get("teammates", [])
    if not teammates:
        return []

    opponents = obs.get("opponents", [])
    pitch = obs["pitch"]
    ball = obs["ball"]
    dt = float(obs.get("dt", 1.0 / 30.0))
    mode = obs.get("mode", "1v1" if len(teammates) == 1 else "5v5")

    # Auto-detect stamina scale ([0, 1] vs [0, 100])
    max_stam = 1.0
    for p in teammates:
        sv = float(p.get("stamina", 1.0))
        if sv > max_stam:
            max_stam = sv
    for p in opponents:
        sv = float(p.get("stamina", 1.0))
        if sv > max_stam:
            max_stam = sv
    stam_scale = 100.0 if max_stam > 1.05 else 1.0

    time_s = float(obs.get("time_s", 0.0))
    dur_s = float(obs.get("duration_s", 90.0))
    time_left = max(0.0, dur_s - time_s)
    score_info = obs.get("score", {})
    score_diff = int(score_info.get("self", 0)) - int(score_info.get("opponent", 0))

    desperate = (score_diff < 0 and time_left < 22.0) or (score_diff == 0 and time_left < 5.0)
    lead_protect = (score_diff > 0 and time_left < 12.0)

    traj, own_threat = predict_ball(ball, pitch, dt, steps=54)

    if mode == "1v1" or len(teammates) == 1:
        actions = []
        for me in teammates:
            stam_norm = float(me.get("stamina", 1.0)) / stam_scale
            act = decide_1v1_duel(
                obs, pitch, ball, traj, own_threat, me, opponents, stam_norm, desperate, lead_protect
            )
            actions.append(act)
        return actions

    return decide_5v5_team(obs, pitch, ball, traj, own_threat, teammates, opponents, stam_scale, desperate)
