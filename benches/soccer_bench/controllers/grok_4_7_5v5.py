import math

def decide(obs):
    pitch = obs["pitch"]
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    gw = float(pitch["goal_width"])
    ball = obs["ball"]
    mates = obs["teammates"]
    opps = obs["opponents"]
    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])
    bvx = float(ball["vx"])
    bvy = float(ball["vy"])
    bvz = float(ball["vz"])

    def clamp(v, lo, hi):
        if v < lo:
            return lo
        if v > hi:
            return hi
        return v

    def hypot(x, y):
        return math.sqrt(x * x + y * y)

    def nearest_opp_dist(x, y):
        best = 99.0
        for o in opps:
            d = hypot(o["x"] - x, o["y"] - y)
            if d < best:
                best = d
        return best

    n = len(mates)
    ball_d = []
    best_i = 0
    best_d = 1e9
    for i, p in enumerate(mates):
        d = hypot(p["x"] - bx, p["y"] - by)
        ball_d.append(d)
        if d < best_d:
            best_d = d
            best_i = i

    opp_best = 99.0
    opp_carrier = None
    for o in opps:
        d = hypot(o["x"] - bx, o["y"] - by)
        if d < opp_best:
            opp_best = d
            opp_carrier = o

    we_have = best_d + 0.35 < opp_best or (best_d < 1.15 and best_d <= opp_best)

    def_idx = [i for i in range(n) if mates[i]["role"] == "DEF"]
    def_idx.sort(key=lambda i: mates[i]["id"])

    # predicted ball a short time ahead for interception
    pred_x = bx + bvx * 0.28
    pred_y = by + bvy * 0.28

    actions = []
    for i, p in enumerate(mates):
        role = p["role"]
        px = float(p["x"])
        py = float(p["y"])
        stamina = float(p["stamina"])
        is_chaser = i == best_i

        if role == "GK":
            tx = -hl + 1.15
            ty = clamp(by * 0.55, -gw * 0.42, gw * 0.42)
            if bx < -hl + 9.0:
                tx = -hl + 0.7
                ty = clamp(by * 0.7, -gw * 0.46, gw * 0.46)
            if we_have and bx < -6.0 and best_i != i:
                tx = max(-hl + 1.0, min(-hl + 5.5, bx - 4.0))
        elif role == "DEF":
            side = -1.0
            if len(def_idx) >= 2 and i == def_idx[-1]:
                side = 1.0
            elif len(def_idx) == 1:
                side = -1.0 if py < 0 else 1.0
            base_x = clamp(bx - 7.5, -hl + 3.2, 1.5)
            if not we_have:
                base_x = clamp(bx - 9.0, -hl + 2.6, -1.0)
            tx = base_x
            ty = clamp(by * 0.35 + side * 4.2, -hw + 1.6, hw - 1.6)
            # mark a dangerous opponent if not chasing
            if not is_chaser and opp_carrier is not None and not we_have:
                if (side < 0 and opp_carrier["y"] <= 0) or (side > 0 and opp_carrier["y"] > 0):
                    tx = clamp(opp_carrier["x"] - 1.6, -hl + 2.2, bx)
                    ty = clamp(opp_carrier["y"], -hw + 1.2, hw - 1.2)
        elif role == "MID":
            tx = clamp(bx - 1.2, -hl + 6.0, hl - 9.0)
            ty = clamp(-by * 0.25, -7.5, 7.5)
            if we_have:
                tx = clamp(bx + 1.5, -4.0, hl - 7.0)
                ty = clamp(by * 0.15 + (4.5 if by < 0 else -4.5), -hw + 2.0, hw - 2.0)
            else:
                tx = clamp(bx - 3.5, -hl + 5.0, 4.0)
                ty = clamp(by * 0.5, -hw + 2.0, hw - 2.0)
        else:
            tx = clamp(max(bx + 7.0, 6.0), -2.0, hl - 2.2)
            ty = clamp(by * 0.35 + (3.2 if by < 1.0 else -3.2), -hw + 1.8, hw - 1.8)
            if not we_have:
                tx = clamp(bx + 2.0, -6.0, hl - 4.0)
                ty = clamp(by, -hw + 2.0, hw - 2.0)

        if is_chaser and role != "GK":
            # arrive slightly on the goal side of the ball so the touch goes forward
            approach = 0.55
            tx = pred_x - approach if bvx < 6.0 else pred_x
            ty = pred_y
            if bx < px - 0.3 and hypot(bvx, bvy) < 4.0:
                tx = bx
                ty = by
        elif is_chaser and role == "GK":
            if bx < -hl + 11.0 and bz < 1.6:
                tx = clamp(pred_x, -hl + 0.4, -hl + 7.5)
                ty = clamp(pred_y, -gw * 0.55, gw * 0.55)

        dx = tx - px
        dy = ty - py
        mag = hypot(dx, dy)
        if mag > 0.08:
            mx = dx / mag
            my = dy / mag
        else:
            mx = 0.0
            my = 0.0

        sprint = mag > 2.2 and stamina > 0.28
        if stamina < 0.18:
            sprint = False
        if role == "GK":
            sprint = mag > 2.8 and stamina > 0.35 and bx < -hl + 12.0
        if is_chaser and best_d > 1.3 and stamina > 0.22:
            sprint = True

        kick = False
        kp = 0.0
        kaz = 0.0
        kel = 0.0
        ksp = 0.0
        tackle = False
        dive = False
        dive_y = 0.0

        can_kick = (
            float(p["kick_cd"]) <= 0.0
            and ball_d[i] <= 0.90
            and bz <= 1.35
        )

        if can_kick and is_chaser:
            goal_x = hl
            dist_goal = hypot(goal_x - bx, 0.0 - by)
            pressure = opp_best < 2.4
            # shooting window
            open_shot = bx > 4.5 and abs(by) < 9.5 and dist_goal < 24.0
            close_shot = bx > 10.0 and abs(by) < 6.5
            if role == "GK" or (bx < -hl + 8.5 and pressure):
                # clearance: high, toward the less crowded flank, upfield
                flank = -1.0 if by > 0 else 1.0
                kaz = math.atan2(flank * 6.0 - by, 16.0)
                kp = 1.0
                kel = 0.48
                ksp = 0.15 * flank
                kick = True
            elif open_shot and (close_shot or not pressure or bx > 8.0):
                # pick the post with more space; curve the ball toward goal
                post = 1.55 if by < 0 else -1.55
                if abs(by) < 1.2:
                    post = 1.15 if nearest_opp_dist(goal_x - 1.0, 1.2) > nearest_opp_dist(goal_x - 1.0, -1.2) else -1.15
                az = math.atan2(post - by, goal_x - 0.2 - bx)
                # +spin curves toward +y
                ksp = 0.55 if post > by else -0.55
                if close_shot:
                    ksp *= 0.45
                    kel = 0.10
                    kp = 0.78
                else:
                    kel = clamp(0.14 + dist_goal * 0.011, 0.12, 0.40)
                    kp = clamp(0.62 + dist_goal * 0.018, 0.65, 1.0)
                kaz = az
                kick = True
            else:
                best_pass = None
                best_score = -1e9
                for j, m in enumerate(mates):
                    if j == i or m["role"] == "GK":
                        continue
                    mxj = float(m["x"])
                    myj = float(m["y"])
                    # prefer forward runners into space
                    space_x = clamp(mxj + 4.5 + float(m["vx"]) * 0.25, -hl + 4.0, hl - 1.5)
                    space_y = clamp(myj + float(m["vy"]) * 0.2, -hw + 1.5, hw - 1.5)
                    if role != "GK" and space_x < px - 1.0:
                        continue
                    lane = nearest_opp_dist(0.5 * (bx + space_x), 0.5 * (by + space_y))
                    receiver_space = nearest_opp_dist(space_x, space_y)
                    forward = space_x - px
                    score = forward * 1.35 + receiver_space * 1.7 + lane * 0.8
                    if m["role"] == "FWD":
                        score += 2.5
                    if m["role"] == "MID":
                        score += 1.0
                    if score > best_score:
                        best_score = score
                        best_pass = (space_x, space_y, receiver_space)
                if best_pass is not None and best_score > 2.0:
                    sx, sy, rsp = best_pass
                    dpass = hypot(sx - bx, sy - by)
                    kaz = math.atan2(sy - by, sx - bx)
                    kp = clamp(0.32 + dpass * 0.038, 0.34, 0.82)
                    kel = 0.22 if dpass > 12.0 else 0.08
                    ksp = 0.0
                    if rsp < 2.2:
                        kel = 0.12
                        kp = min(kp, 0.62)
                    kick = True
                else:
                    # controlled touch into space toward goal, away from nearest opponent
                    away = 0.0
                    if opp_carrier is not None:
                        away = 0.55 if opp_carrier["y"] < by else -0.55
                    aim_y = clamp(by * 0.15 + away, -5.0, 5.0)
                    kaz = math.atan2(aim_y - by, 6.5)
                    kp = 0.30 if not pressure else 0.48
                    kel = 0.04 if not pressure else 0.12
                    ksp = 0.0
                    kick = True

        if (not kick) and float(p["tackle_cd"]) <= 0.0 and role != "GK":
            for o in opps:
                if hypot(o["x"] - px, o["y"] - py) < 1.12 and hypot(o["x"] - bx, o["y"] - by) < 1.55:
                    tackle = True
                    break

        if role == "GK" and float(p.get("dive_timer", 0.0)) <= 0.0:
            if bvx < -0.8 and bx < -hl + 14.0:
                t_arr = (-hl + 0.35 - bx) / bvx
                if 0.05 < t_arr < 1.15:
                    pred_y = by + bvy * t_arr
                    pred_z = bz + bvz * t_arr - 0.5 * 9.81 * t_arr * t_arr
                    if abs(pred_y) < gw * 0.72 and -0.1 < pred_z < 2.2:
                        need = pred_y - py
                        if abs(need) > 0.55 or (pred_z > 1.15 and abs(need) > 0.25):
                            dive = True
                            dive_y = clamp(need / 1.6, -1.0, 1.0)
                            if abs(dive_y) < 0.35:
                                dive_y = 0.7 if need > 0 else -0.7

        actions.append({
            "move_x": float(clamp(mx, -1.0, 1.0)),
            "move_y": float(clamp(my, -1.0, 1.0)),
            "sprint": bool(sprint),
            "kick": bool(kick),
            "kick_power": float(clamp(kp, 0.0, 1.0)),
            "kick_azimuth": float(kaz),
            "kick_elevation": float(clamp(kel, 0.0, 1.0)),
            "kick_spin": float(clamp(ksp, -1.0, 1.0)),
            "tackle": bool(tackle),
            "dive": bool(dive and role == "GK"),
            "dive_y": float(clamp(dive_y, -1.0, 1.0)),
        })
    return actions
