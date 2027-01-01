import math

def decide(obs):
    team = obs["teammates"]
    rivals = obs["opponents"]
    ball = obs["ball"]
    pitch = obs["pitch"]
    L = float(pitch["half_length"])
    W = float(pitch["half_width"])
    G = float(pitch["goal_width"]) * 0.5
    H = float(pitch["goal_height"])
    bx, by, bz = ball["x"], ball["y"], ball["z"]
    bvx, bvy, bvz = ball["vx"], ball["vy"], ball["vz"]
    speed = math.hypot(bvx, bvy)
    remaining = obs["duration_s"] - obs["time_s"]
    margin = obs["score"]["self"] - obs["score"]["opponent"]
    chasing = margin < 0 and remaining < 42.0
    protecting = margin > 0 and remaining < 35.0
    n = len(team)

    if not n:
        return []

    def clip(x, lo, hi):
        return max(lo, min(hi, x))

    def dist(x, y, a, b):
        return math.hypot(x - a, y - b)

    def unit(x, y):
        r = math.hypot(x, y)
        if r < 0.00001:
            return 0.0, 0.0
        return x / r, y / r

    def point(x, y):
        return clip(x, -L + 0.38, L - 0.38), clip(y, -W + 0.42, W - 0.42)

    def role(p):
        return p["role"]

    def bd(p):
        return math.hypot(p["x"] - bx, p["y"] - by)

    gk = -1
    field = []
    for i in range(n):
        if role(team[i]) == "GK":
            gk = i
        else:
            field.append(i)

    # Forecast the free ball, including flight, curve, bounces and rolling.
    path = [(0.0, bx, by, bz)]
    x, y, z = bx, by, bz
    vx, vy, vz = bvx, bvy, bvz
    spin = ball["spin"]
    t = 0.0
    for k in range(40):
        h = 1.0 / 15.0 if k < 18 else 0.115
        airborne = z > 0.125 or vz > 0.25
        turn = spin * (0.015 if airborne else 0.006) * h
        c, s = math.cos(turn), math.sin(turn)
        vx, vy = c * vx - s * vy, s * vx + c * vy
        if airborne:
            damping = 1.0 - 0.045 * h
            z += vz * h - 4.905 * h * h
            vz -= 9.81 * h
            if z < 0.11:
                z = 0.11
                vz = -vz * 0.52
                damping *= 0.91
                if vz < 0.8:
                    vz = 0.0
        else:
            z = 0.11
            vz = 0.0
            v = math.hypot(vx, vy)
            damping = max(0.0, 1.0 - h * (0.34 + 0.72 / max(0.1, v)))
        x += vx * h
        y += vy * h
        vx *= damping
        vy *= damping
        spin *= max(0.0, 1.0 - h * (0.42 if airborne else 1.7))
        t += h
        if abs(y) > W - 0.11:
            y = clip(y, -W + 0.11, W - 0.11)
            vy *= -0.68
        if abs(x) >= L - 0.08:
            if abs(y) < G and z < H:
                path.append((t, x, y, z))
                break
            x = clip(x, -L + 0.11, L - 0.11)
            vx *= -0.64
        path.append((t, x, y, z))
        if vx * vx + vy * vy < 0.025 and z < 0.13 and vz < 0.2:
            break

    # Estimate earliest controllable contact, including initial momentum.
    def intercept(p):
        px, py = p["x"], p["y"]
        pvx, pvy = p["vx"], p["vy"]
        stun = max(0.0, p["stun_timer"])
        cd = max(0.0, p["kick_cd"])
        vmax = 7.25 if p["stamina"] > 0.12 else 5.65
        best = (99.0, bx, by)
        for tt, xx, yy, zz in path:
            if zz > 1.34:
                continue
            run = max(0.0, tt - stun)
            inertia = min(0.155, run * 0.60)
            dx = xx - px - pvx * inertia
            dy = yy - py - pvy * inertia
            d = math.hypot(dx, dy)
            reach = vmax * (run - inertia)
            radius = 0.89 if tt + 0.035 >= cd else 0.47
            gap = d - radius - reach
            if gap <= 0.0 and tt + 0.025 >= stun:
                eta = max(0.0, tt + max(-0.06, gap / vmax))
                return eta + 0.009 * d, xx, yy
            eta = max(tt, stun) + max(0.0, gap) / vmax
            if eta < best[0]:
                best = (eta, xx, yy)
        tt, xx, yy, zz = path[-1]
        extra = max(0.0, math.hypot(xx - px, yy - py) - 0.88) / vmax
        return max(tt, extra + stun, cd), xx, yy

    own_race = [intercept(p) for p in team]
    opp_race = [intercept(p) for p in rivals]
    our_dist = [bd(p) for p in team]
    opp_dist = [bd(p) for p in rivals]

    if rivals:
        enemy = min(range(len(rivals)), key=lambda j: opp_race[j][0])
        et, ex, ey = opp_race[enemy]
        pressure = min(opp_dist)
    else:
        enemy = -1
        et, ex, ey = 99.0, bx, by
        pressure = 99.0

    def race_cost(i):
        p = team[i]
        tt, xx, yy = own_race[i]
        cost = tt + 0.012 * our_dist[i]
        if p["x"] > xx + 0.9 and xx < 0.0:
            cost += 0.065
        if p["kick_cd"] > tt + 0.1:
            cost += 0.10
        if p["stamina"] < 0.10:
            cost += 0.10
        return cost

    primary = min(field, key=race_cost) if field else gk
    at, ax, ay = own_race[primary]
    winning = at + 0.11 < et
    contested = et < at + 0.19
    if et + 0.08 < at:
        fx, fy = ex, ey
    else:
        fx, fy = ax, ay

    fx = clip(fx, -L + 0.35, L - 0.35)
    fy = clip(fy, -W + 0.35, W - 0.35)
    danger = fx < -6.0 or (bvx < -5.0 and bx < 2.0)
    advance = 1.8 if chasing else (-1.5 if protecting else 0.0)

    # Predict the ball's passage across the goalkeeper's working line.
    gate_x = -L + 0.88
    gate_t, gate_y, gate_z = 99.0, 0.0, 0.0
    if bvx < -0.4:
        prev = path[0]
        for sample in path[1:]:
            tt, xx, yy, zz = sample
            if xx <= gate_x and prev[1] >= gate_x:
                f = (prev[1] - gate_x) / max(0.0001, prev[1] - xx)
                gate_t = prev[0] + f * (tt - prev[0])
                gate_y = prev[2] + f * (yy - prev[2])
                gate_z = prev[3] + f * (zz - prev[3])
                break
            prev = sample

    incoming = gate_t < 1.8 and abs(gate_y) < G + 1.05 and gate_z < H + 0.65
    keeper_rush = False
    keeper_dive = False
    dive_y = 0.0
    targets = [(p["x"], p["y"]) for p in team]
    urgency = [0 for p in team]

    if gk >= 0:
        keeper = team[gk]
        kx, ky = keeper["x"], keeper["y"]
        kt, ix, iy = own_race[gk]
        depth = max(0.3, bx + L)
        stand = clip(0.73 + 0.052 * depth, 0.77, 1.55)
        if depth < 5.0:
            stand = clip(0.58 + 0.14 * depth, 0.70, 1.20)
        gx = -L + stand
        gy = clip(by * stand / max(1.1, depth), -G + 0.54, G - 0.54)
        gy += clip(by * 0.035, -0.32, 0.32)
        if incoming:
            gx = -L + 0.80
            gy = clip(gate_y, -G + 0.12, G - 0.12)
            urgency[gk] = 2
        if (ix < -L + 5.2 and abs(iy) < 5.5 and
                kt + 0.13 < min(et, at) and kt < 0.92 and
                not (incoming and speed > 9.0)):
            keeper_rush = True
        if depth < 2.7 and abs(by) < G + 1.1 and bz <= 1.35:
            if our_dist[gk] < 2.4 or kt < at:
                keeper_rush = True
        if keeper_rush:
            gx, gy = ix, iy
            urgency[gk] = 2
        targets[gk] = point(gx, gy)

        closest = 100.0
        save_y, save_t = by, 0.0
        for tt, xx, yy, zz in path:
            if tt > 0.235:
                break
            if zz > 2.15:
                continue
            dd = math.hypot(xx - kx - keeper["vx"] * tt * 0.45,
                            yy - ky - keeper["vy"] * tt * 0.40)
            if dd < closest:
                closest, save_y, save_t = dd, yy, tt
        if incoming and gate_t < 0.26:
            save_y = gate_y
        dive_y = clip((save_y - ky - 0.075 * keeper["vy"]) * 1.55, -1.0, 1.0)
        if keeper["dive_timer"] <= 0.0 and keeper["stun_timer"] <= 0.0:
            immediate = closest < 1.66 and save_t <= 0.14
            fast_save = incoming and gate_t < 0.205 and closest < 2.35
            close_duel = depth < 3.8 and pressure < 1.35 and our_dist[gk] < 1.78
            if immediate or fast_save or close_duel:
                keeper_dive = (bvx < -0.6 or close_duel or
                               bz > 1.28 or keeper["kick_cd"] > 0.0)
        if keeper_dive and abs(dive_y) < 0.06:
            dive_y = 0.06 if save_y >= ky else -0.06

    # The first defender attacks the predicted contact point.
    if field:
        px, py = ax, ay
        if et + 0.12 < at and et < 0.8:
            ux, uy = unit(-L - ex, -ey)
            offset = clip((at - et) * 2.2, 0.22, 1.35)
            px, py = ex + ux * offset, ey + uy * offset
        if our_dist[primary] < 1.65 and bz < 1.4:
            px = bx + bvx * 0.045
            py = by + bvy * 0.045
        if keeper_rush and kt + 0.08 < at:
            px = min(-L + 3.6, bx + 1.6)
            py = clip(-0.45 * by, -2.5, 2.5)
        targets[primary] = point(px, py)
        urgency[primary] = 2

    # Allocate the remaining players to a covering triangle and outlet.
    free = [i for i in field if i != primary]
    opponents_by_danger = []
    for j in range(len(rivals)):
        q = rivals[j]
        if role(q) == "GK" or j == enemy:
            continue
        qx = q["x"] + q["vx"] * 0.22
        qy = q["y"] + q["vy"] * 0.22
        threat = math.hypot(qx + L, qy * 1.24) + 0.10 * abs(qy - fy)
        opponents_by_danger.append((threat, j))
    opponents_by_danger.sort()

    def mark(j, gap):
        q = rivals[j]
        xx = q["x"] + q["vx"] * 0.18
        yy = q["y"] + q["vy"] * 0.18
        ux, uy = unit(-L - xx, -yy)
        return point(xx + gap * ux, yy + gap * uy + 0.10 * (fy - yy))

    side = 1.0 if fy >= 0.0 else -1.0
    if abs(fy) < 0.8:
        side = 1.0 if by >= 0.0 else -1.0

    cover_x = clip(0.72 * fx - (6.5 if winning else 8.1) + advance,
                   -L + 2.65, 4.6 + advance)
    cover_y = clip(0.40 * fy, -4.2, 4.2)
    if opponents_by_danger:
        q = rivals[opponents_by_danger[0][1]]
        if q["x"] < cover_x + 3.3 and q["x"] < fx - 0.5:
            mx, my = mark(opponents_by_danger[0][1], 1.10 if danger else 1.65)
            weight = 0.84 if danger or contested else 0.65
            cover_x = min(cover_x + 1.4, cover_x * (1.0 - weight) + mx * weight)
            cover_y = cover_y * (1.0 - weight) + my * weight
    if fx < -L + 4.5:
        cover_x = -L + 1.80
        cover_y = clip(-0.23 * fy, -1.85, 1.85)
    cover = point(cover_x, cover_y)

    if contested or danger:
        ux, uy = unit(-L - fx, -fy)
        gap = clip(2.2 + 0.115 * (fx + L), 2.4, 5.3)
        if abs(fy) > 6.0:
            gap += 0.8
        sx, sy = fx + gap * ux, fy + gap * uy
        if danger and abs(fy) > 4.2:
            sy *= 0.71
        if fx < -L + 5.2:
            sx = -L + 2.40
            sy = clip(fy * 0.63, -3.3, 3.3)
        if len(opponents_by_danger) > 1 and fx < -3.5:
            mx, my = mark(opponents_by_danger[1][1], 0.95)
            if dist(mx, my, sx, sy) < 6.0:
                sx, sy = 0.55 * sx + 0.45 * mx, 0.55 * sy + 0.45 * my
        support = point(sx, sy)
    else:
        sx = clip(fx + 5.2 + advance, -8.0, L - 3.7)
        sy = -side * clip(5.4 - 0.12 * max(0.0, fx), 3.1, 5.8)
        if fx > 11.5:
            sx = clip(fx - 3.75, 7.8, L - 4.6)
            sy = -side * 3.65
        support = point(sx, sy)

    ox = clip(8.4 + 0.56 * fx + advance, -2.5, L - 1.9)
    oy = side * (2.65 if abs(fy) < 5.5 else 1.25)
    if fx > 9.0:
        ox = clip(fx + 4.4, 14.0, L - 1.25)
        oy = -side * (1.28 if abs(fy) > 2.1 else 2.15)
    elif fx < -8.0 and contested:
        ox = clip(fx + 9.5 + advance, -7.5, 3.5)
        oy = -side * 4.0
        if protecting and len(opponents_by_danger) > 1:
            ox, oy = mark(opponents_by_danger[1][1], 1.25)
    if bvx > 7.0 and bx > 5.5 and abs(by) < 7.0:
        ox = L - 1.15
        oy = clip(by + bvy * (L - bx) / max(1.0, bvx), -1.9, 1.9)
    outlet = point(ox, oy)

    slots = [cover, support, outlet]
    slot_urgency = [2 if danger else 1, 2 if contested else 1,
                    2 if fx > 8.0 or chasing else 0]

    def assignment_cost(i, slot):
        p = team[i]
        xx, yy = slots[slot]
        dx = xx - p["x"] - p["vx"] * 0.17
        dy = yy - p["y"] - p["vy"] * 0.17
        cost = math.hypot(dx, dy)
        r = role(p)
        if slot == 0:
            cost += 0.0 if r == "DEF" else (1.15 if r == "MID" else 2.3)
            if p["x"] > xx + 4.0 and danger:
                cost += 1.3
        elif slot == 1:
            cost += 0.0 if r == "MID" else 0.45
        else:
            cost += 0.0 if r == "FWD" else (0.9 if r == "MID" else 1.8)
        return cost

    if len(free) == 3:
        best_cost = 1.0e9
        order = free
        for a in free:
            for b in free:
                if a == b:
                    continue
                c = free[0] + free[1] + free[2] - a - b
                cost = assignment_cost(a, 0) + assignment_cost(b, 1) + assignment_cost(c, 2)
                if cost < best_cost:
                    best_cost, order = cost, [a, b, c]
        for slot in range(3):
            i = order[slot]
            targets[i] = slots[slot]
            urgency[i] = slot_urgency[slot]
    else:
        for j in range(len(free)):
            targets[free[j]] = slots[j % 3]
            urgency[free[j]] = slot_urgency[j % 3]

    # Select the likely kicker before evaluating expensive attacking options.
    ready = []
    for i in range(n):
        p = team[i]
        if (our_dist[i] < 1.36 and p["kick_cd"] <= 0.035 and
                p["stun_timer"] <= 0.035 and bz <= 1.48):
            ready.append(i)

    kick_plan = (False, 0.0, 0.0, 0.0, 0.0)
    kicker = -1
    if ready:
        kicker = min(ready, key=lambda i: our_dist[i] + 0.06 * max(0.0, team[i]["kick_cd"]))
        kp = team[kicker]
        goal_d = math.hypot(L - bx, by)
        is_keeper = kicker == gk
        best_value = -1000.0

        # Solve a low ballistic arc and compensate for lateral Magnus drift.
        def flight(tx, ty, power, finish_z, curve):
            dx, dy = tx - bx, ty - by
            d = max(0.05, math.hypot(dx, dy))
            ux, uy = dx / d, dy / d
            along = kp["vx"] * ux + kp["vy"] * uy
            cross = kp["vy"] * ux - kp["vx"] * uy
            v = 22.0 * power
            effective = max(5.0, v + 0.12 * along)
            gravity = 4.905 * d * d / (effective * effective) * (1.0 + 0.0025 * d)
            height = finish_z - max(0.11, bz)
            disc = d * d - 4.0 * gravity * (gravity + height)
            slope = 2.0 * (gravity + height) / (d + math.sqrt(max(0.0, disc)))
            angle = clip(math.atan(max(0.0, slope)), 0.0, 0.795)
            horizontal = max(4.0, v * math.cos(angle) + 0.12 * along)
            duration = d / horizontal * (1.0 + 0.0015 * d)
            bend = 0.0082 * curve * d * d * 22.0 / horizontal
            offset = bend + 0.105 * cross * duration
            az = math.atan2(dy, dx) - math.atan2(offset, d)
            elevation = clip(angle / 0.802851456, 0.0, 1.0)
            return d, ux, uy, duration, bend, az, elevation, v * math.sin(angle)

        # Evaluate the entire kick corridor, with moving defenders and height.
        def corridor(f, shot):
            d, ux, uy, duration, bend, az, elevation, vertical = f
            worst, other, keeper_cost = 0.0, 0.0, 0.0
            for q in rivals:
                qdx, qdy = q["x"] - bx, q["y"] - by
                along = qdx * ux + qdy * uy
                if along < -0.65 or along > d + 2.15:
                    continue
                frac = clip(along / d, 0.0, 1.0)
                tt = duration * frac
                inertia = min(0.18, tt)
                qdx += q["vx"] * inertia
                qdy += q["vy"] * inertia
                along = qdx * ux + qdy * uy
                frac = clip(along / d, 0.0, 1.0)
                tt = duration * frac
                lateral = qdy * ux - qdx * uy + bend * frac * (1.0 - frac)
                miss = math.hypot(lateral, max(0.0, -along, along - d))
                altitude = max(0.11, bz + vertical * tt - 4.905 * tt * tt)
                available = max(0.0, tt - 0.135 - max(0.0, q["stun_timer"]))
                if role(q) == "GK" and shot:
                    if along < 0.0 or along > d + 1.3:
                        continue
                    active = q["stun_timer"] < tt + 0.04
                    radius = 1.71 if active else 0.49
                    if q["dive_timer"] > 0.0:
                        radius = 1.74
                    movement = min(1.45, available * 3.2)
                    penalty = clip(3.0 + 2.65 * (radius - miss) + 0.82 * movement, 0.0, 7.0)
                    if altitude > 2.13:
                        penalty *= clip((2.43 - altitude) / 0.30, 0.05, 1.0)
                    elif altitude > 1.37 and not active:
                        penalty *= 0.35
                    keeper_cost = max(keeper_cost, penalty)
                    continue
                radius = 0.94 if q["kick_cd"] <= tt + 0.04 else 0.56
                if role(q) == "GK":
                    radius = 1.63
                hard = clip((radius + 0.29 - miss) / 0.56, 0.0, 1.0)
                reach = radius + min(5.5, available * 5.6)
                soft = clip((reach + 0.3 - miss) / max(0.5, reach), 0.0, 1.0)
                risk = max(hard, soft * (0.72 if shot else 0.95))
                if altitude > 1.32:
                    risk *= clip((1.98 - altitude) / 0.66, 0.045, 1.0)
                if q["stun_timer"] > tt + 0.06:
                    risk *= 0.45
                if along < 0.11:
                    risk *= 0.38
                if risk > worst:
                    other += worst
                    worst = risk
                else:
                    other += risk
            return worst * 7.0 + min(3.0, other * 2.35), keeper_cost

        # Probe the corners, the keeper's weak side and curved finishing lanes.
        if not is_keeper and bx > -10.5 and L - bx > 0.12:
            lateral_motion = abs(kp["vy"]) * 0.022
            edge = clip(G - 0.285 - 0.013 * goal_d - lateral_motion, 1.43, G - 0.24)
            goal_targets = [-edge, edge, -0.61 * edge, 0.61 * edge, 0.0]
            for ty in goal_targets:
                d = math.hypot(L - bx, ty - by)
                if d < 0.15 or d > 31.0:
                    continue
                cosine = (L - bx) / d
                sgn = 1.0 if ty > 0.0 else -1.0
                curl = min(0.92, 105.0 / max(1.0, d * d))
                curves = [0.0, -sgn * curl, sgn * curl * 0.65]
                if d < 4.0:
                    curves = [0.0]
                for curve in curves:
                    height = clip(1.70 - 0.023 * max(0.0, d - 7.0), 1.12, H - 0.37)
                    if d < 3.8:
                        height = min(height, 0.48 + 0.27 * d)
                    f = flight(L + 0.10, ty, 1.0, height, curve)
                    risk, keeper_cost = corridor(f, True)
                    value = 16.0 - 0.425 * d - 5.2 * (1.0 - cosine)
                    value -= 10.0 * max(0.0, 0.42 - cosine)
                    value -= risk + keeper_cost
                    value -= 0.26 * abs(f[4])
                    value += 0.13 * abs(ty)
                    if curve * ty < 0.0:
                        value += 0.15
                    if d > 21.0:
                        value -= 0.27 * (d - 21.0)
                    if pressure < 1.42:
                        value += 0.7
                    if chasing or remaining < 6.0:
                        value += 1.25
                    if value > best_value:
                        best_value = value
                        kick_plan = (True, 1.0, f[5], f[6], curve)

        # Lead passes, diagonal switches, chips and cutbacks.
        for j in field:
            if j == kicker:
                continue
            mate = team[j]
            if mate["stun_timer"] > 0.55:
                continue
            base_d = dist(bx, by, mate["x"], mate["y"])
            if base_d < 2.15 or base_d > 33.0:
                continue
            travel = base_d / 18.0
            lead_t = min(0.42, travel * 0.62)
            mx = mate["x"] + mate["vx"] * lead_t
            my = mate["y"] + mate["vy"] * lead_t
            forward = clip(0.22 * base_d, 1.3, 4.35)
            options = [(mx, my),
                       (mx + forward, my * 0.84),
                       (mx + 0.45 * forward, my + (1.65 if my >= 0.0 else -1.65))]
            for tx, ty in options:
                tx = clip(tx, -L + 3.0, L - 0.92)
                ty = clip(ty, -W + 0.98, W - 0.98)
                d = math.hypot(tx - bx, ty - by)
                if d < 2.3 or d > 32.0:
                    continue
                progress = tx - bx
                if bx < -5.0 and progress < 0.65:
                    continue
                if tx < -L + 6.0 and abs(ty) < 5.0:
                    continue
                if progress < -5.0 and bx < 10.0:
                    continue
                nearest = 99.0
                arrival = 99.0
                for q in rivals:
                    dd = dist(tx, ty, q["x"] + 0.16 * q["vx"], q["y"] + 0.16 * q["vy"])
                    nearest = min(nearest, dd)
                    arrival = min(arrival, max(0.0, dd - 0.9) / 6.65 + max(0.0, q["stun_timer"]))
                if nearest < 1.12:
                    continue
                power = clip(0.51 + 0.025 * d, 0.58, 1.0)
                choices = [(power, 0.35)]
                if d > 8.0:
                    choices.append((clip(math.sqrt(14.8 * d) / 22.0, 0.62, 1.0), 0.83))
                for powr, height in choices:
                    f = flight(tx, ty, powr, height, 0.0)
                    duration = f[3]
                    receiver_d = dist(tx, ty, mate["x"] + mate["vx"] * 0.13,
                                      mate["y"] + mate["vy"] * 0.13)
                    receiver_t = max(0.0, receiver_d - 0.85) / 6.55 + max(0.0, mate["stun_timer"])
                    if receiver_t > duration + 0.20:
                        continue
                    risk, keeper_cost = corridor(f, False)
                    gain = goal_d - math.hypot(L - tx, ty)
                    value = 1.15 + 0.205 * progress + 0.175 * gain
                    value += 0.31 * min(6.0, nearest)
                    value += clip((arrival - duration) * 2.7, -3.7, 1.05)
                    value -= risk + 0.075 * d
                    value -= 1.8 * max(0.0, receiver_t - duration + 0.04)
                    if tx > L - 7.5 and abs(ty) < 4.3:
                        value += 2.15
                    if bx > L - 6.0 and abs(by) > 3.0 and abs(ty) < 2.6:
                        value += 2.5
                    if progress < -0.5:
                        value -= 0.6
                    if is_keeper or bx < -9.0:
                        value += 0.8
                    if protecting and progress > 3.0:
                        value += 0.65
                    if value > best_value:
                        best_value = value
                        kick_plan = (True, powr, f[5], f[6], 0.0)

        # Carry into a free lane with a touch that can be recovered at speed.
        if not is_keeper and bx > -L + 4.0 and pressure > 1.55 and bz < 0.94:
            base_angle = math.atan2(-by * 0.83, max(2.0, L - bx))
            for delta in [0.0, -0.48, 0.48, -0.91, 0.91]:
                ang = base_angle + delta
                ux, uy = math.cos(ang), math.sin(ang)
                tx, ty = bx + 3.3 * ux, by + 3.3 * uy
                if abs(ty) > W - 0.85 or tx > L - 0.48:
                    continue
                clearance = 20.0
                for q in rivals:
                    qx = q["x"] + q["vx"] * 0.24
                    qy = q["y"] + q["vy"] * 0.24
                    along = clip((qx - bx) * ux + (qy - by) * uy, 0.25, 4.0)
                    dd = dist(qx, qy, bx + ux * along, by + uy * along)
                    clearance = min(clearance, dd)
                if clearance < 1.28:
                    continue
                value = 1.25 + 0.59 * min(clearance, 5.0) + 0.72 * ux
                value += 0.25 * (abs(by) - abs(ty))
                value -= 0.4 * abs(delta)
                if kp["stamina"] < 0.20:
                    value -= 1.25
                if bx < -7.0:
                    value -= 1.2
                if pressure < 2.4:
                    value -= 0.9
                if value > best_value:
                    best_value = value
                    touch = 0.235 if pressure < 3.4 else 0.265
                    kick_plan = (True, touch, ang, 0.018, 0.0)
                    targets[kicker] = point(tx, ty)
                    urgency[kicker] = 2

        # Escape pressure by lifting the ball into the safest forward channel.
        if is_keeper or bx < 3.0 or best_value < -1.0:
            for lane in [-0.78, 0.78, -0.39, 0.39, 0.0]:
                tx = min(L - 2.0, bx + 23.5)
                ty = lane * W
                if tx < bx + 2.0:
                    tx = L - 0.25
                    ty = clip(ty, -G + 0.55, G - 0.55)
                f = flight(tx, ty, 1.0, 0.90, 0.0)
                risk, unused = corridor(f, False)
                friendly = min([dist(tx, ty, team[j]["x"], team[j]["y"])
                                for j in field if j != kicker] + [18.0])
                hostile = min([dist(tx, ty, q["x"], q["y"]) for q in rivals] + [18.0])
                value = -0.8 + 0.12 * (hostile - friendly) - 0.52 * risk
                if bx < -8.0 or is_keeper:
                    value += 1.3 + 0.65 * abs(lane)
                if protecting:
                    value += 0.75
                if value > best_value:
                    best_value = value
                    kick_plan = (True, 1.0, f[5], max(0.20, f[6]), 0.0)

        if not kick_plan[0]:
            kick_plan = (True, 1.0, math.atan2(-by, max(0.1, L - bx)), 0.24, 0.0)

    actions = []
    for i in range(n):
        p = team[i]
        px, py = p["x"], p["y"]
        tx, ty = targets[i]
        dtarget = math.hypot(tx - px, ty - py)

        # Separation keeps passing lanes open without pulling players off a duel.
        if i != primary and i != gk and our_dist[i] > 2.0:
            for j in range(n):
                if i == j:
                    continue
                q = team[j]
                dx, dy = px - q["x"], py - q["y"]
                sep = math.hypot(dx, dy)
                if 0.01 < sep < 1.85:
                    push = (1.85 - sep) * 0.54 / sep
                    tx += dx * push
                    ty += dy * push
            tx, ty = point(tx, ty)

        braking = 0.115 if i == gk else 0.105
        if i == primary and our_dist[i] < 1.55:
            braking = 0.03
        if i == kicker and kick_plan[1] < 0.35:
            braking = 0.015
        dx = tx - px - braking * p["vx"]
        dy = ty - py - braking * p["vy"]
        length = math.hypot(dx, dy)
        scale = max(0.46 if urgency[i] == 2 else 0.85, length)
        move_x, move_y = dx / scale, dy / scale

        stamina = p["stamina"]
        sprint = False
        if urgency[i] == 2:
            sprint = dtarget > 0.74 and (stamina > 0.12 or danger or chasing)
        elif urgency[i] == 1:
            sprint = dtarget > 3.0 and stamina > 0.43
        else:
            sprint = dtarget > 5.0 and stamina > 0.67
        if i == primary and contested and our_dist[i] > 0.85:
            sprint = stamina > 0.055 or danger
        if i == gk:
            sprint = dtarget > 0.68 and (incoming or keeper_rush or dtarget > 1.85)
        if i == kicker and kick_plan[1] < 0.35:
            sprint = True

        kick = i in ready and kick_plan[0]
        tackle = False
        if p["tackle_cd"] <= 0.0 and p["stun_timer"] <= 0.0:
            for j in range(len(rivals)):
                q = rivals[j]
                if q["stun_timer"] > 0.09:
                    continue
                dx, dy = q["x"] - px, q["y"] - py
                separation = math.hypot(dx, dy)
                if separation > 1.145:
                    continue
                duel = opp_dist[j] < 1.70 or our_dist[i] < 1.50
                block = danger and q["x"] < -4.0 and our_dist[i] < 5.6
                press_keeper = role(q) == "GK" and bx > L - 8.5
                if duel or block or press_keeper:
                    if not kick or opp_dist[j] < 1.04 or press_keeper:
                        tackle = True
                        if not kick and separation > 0.06 and duel:
                            move_x, move_y = dx / separation, dy / separation
                    break

        dive = i == gk and keeper_dive
        if dive:
            tackle = False
        if p["stun_timer"] > 0.0:
            sprint = False
            kick = False
            tackle = False
            dive = False

        actions.append({
            "move_x": float(clip(move_x, -1.0, 1.0)),
            "move_y": float(clip(move_y, -1.0, 1.0)),
            "sprint": bool(sprint),
            "kick": bool(kick),
            "kick_power": float(clip(kick_plan[1], 0.0, 1.0)) if kick else 0.0,
            "kick_azimuth": float(kick_plan[2]) if kick else 0.0,
            "kick_elevation": float(clip(kick_plan[3], 0.0, 1.0)) if kick else 0.0,
            "kick_spin": float(clip(kick_plan[4], -1.0, 1.0)) if kick else 0.0,
            "tackle": bool(tackle),
            "dive": bool(dive),
            "dive_y": float(dive_y) if dive else 0.0
        })

    return actions
