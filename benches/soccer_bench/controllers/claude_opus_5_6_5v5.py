import math

K = 0.6
G = 9.81
KR = 0.92


def clamp(v, a, b):
    return a if v < a else (b if v > b else v)


def sig(x):
    if x > 30:
        return 1.0
    if x < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def stam(p):
    s = p.get("stamina", 1.0)
    return s / 100.0 if s > 1.5 else s


def base_action():
    return {"move_x": 0.0, "move_y": 0.0, "sprint": False, "kick": False,
            "kick_power": 0.0, "kick_azimuth": 0.0, "kick_elevation": 0.0,
            "kick_spin": 0.0, "tackle": False, "dive": False, "dive_y": 0.0}


def predict(ball, hl, hw):
    # (t, x, y, z) samples, with rolling drag, simple bounces and side walls
    pts = []
    x, y, z = ball["x"], ball["y"], ball["z"]
    vx, vy, vz = ball["vx"], ball["vy"], ball["vz"]
    h = 0.1
    for i in range(33):
        pts.append((i * h, x, y, z))
        air = z > 0.35 or abs(vz) > 1.0
        f = math.exp(-(0.12 if air else K) * h)
        x += vx * h
        y += vy * h
        vx *= f
        vy *= f
        if air:
            z += vz * h - 0.5 * G * h * h
            vz -= G * h
            if z < 0.12:
                z = 0.12
                vz = -vz * 0.55 if vz < -1.5 else 0.0
        if y > hw:
            y = 2 * hw - y
            vy = -vy * 0.7
        elif y < -hw:
            y = -2 * hw - y
            vy = -vy * 0.7
        if x > hl:
            x = 2 * hl - x
            vx = -vx * 0.7
        elif x < -hl:
            x = -2 * hl - x
            vx = -vx * 0.7
    return pts


def intercept(p, pts):
    sp = 6.7 if stam(p) > 0.12 else 4.8
    px = p["x"] + p["vx"] * 0.12
    py = p["y"] + p["vy"] * 0.12
    stun = max(0.0, p.get("stun_timer", 0.0))
    ready = max(stun, max(0.0, p.get("kick_cd", 0.0)))
    for (t, x, y, z) in pts:
        if z > 1.35 or t < ready - 0.05:
            continue
        d = math.hypot(x - px, y - py) - 0.75
        if d <= sp * max(0.0, t - stun):
            return t, x, y
    t, x, y, z = pts[-1]
    return t + math.hypot(x - px, y - py) / sp, x, y


def value(x, y, hl):
    dx = max(0.0, hl - x)
    d = math.hypot(dx, y) + 0.01
    c = dx / d
    return 0.35 * math.exp(-d / 7.0) * (0.4 + 0.6 * c) + 0.002 * (x + hl)


def opp_time(o, x, y):
    d = math.hypot(o["x"] + o["vx"] * 0.1 - x, o["y"] + o["vy"] * 0.1 - y)
    return max(0.0, d - 0.8) / 6.6 + 0.08 + max(0.0, o.get("stun_timer", 0.0))


def ground_time(s, v):
    q = 1.0 - K * s / max(v, 0.1)
    if q < 0.08:
        q = 0.08
    return -math.log(q) / K


def lane_margin(bx, by, tx, ty, v, ang, opps):
    # smallest (opponent arrival - ball arrival) along the path when playable
    dist = math.hypot(tx - bx, ty - by) + 1e-6
    ux, uy = (tx - bx) / dist, (ty - by) / dist
    best = 9.0
    n = 8
    ca, ta = math.cos(ang), math.tan(ang)
    for i in range(1, n + 1):
        s = dist * i / n
        if ang > 0.05:
            t = s / (v * ca)
            z = 0.12 + s * ta - 0.5 * G * t * t
            if z > 1.55:
                continue
        else:
            t = ground_time(s, v)
        px, py = bx + ux * s, by + uy * s
        for o in opps:
            m = opp_time(o, px, py) - t
            if m < best:
                best = m
    return best


def shot_options(ball, opps, hl, gw, gh):
    bx, by = ball["x"], ball["y"]
    z0 = max(0.1, ball["z"])
    dx = hl - bx
    if dx < 0.3:
        return None
    keeper = None
    for o in opps:
        if o.get("role") == "GK":
            keeper = o
    if keeper is None and opps:
        keeper = min(opps, key=lambda o: math.hypot(hl - o["x"], o["y"]))
    half = gw / 2.0
    ang_w = abs(math.atan2(half - by, dx) - math.atan2(-half - by, dx))
    v = 22.0
    best = None
    for fy in (-0.77, -0.45, 0.0, 0.45, 0.77):
        ty = fy * half
        d = math.hypot(dx, ty - by)
        ux, uy = dx / d, (ty - by) / d
        for tz in (0.35, gh * 0.5, gh * 0.74):
            k = G * d * d / (2 * v * v)
            disc = d * d - 4 * k * (k + tz - z0)
            if disc < 0:
                continue
            T = (d - math.sqrt(disc)) / (2 * k)
            a = clamp(math.atan(T), 0.0, math.radians(46))
            ca, ta = math.cos(a), math.tan(a)
            block = 1.0
            save = 0.0
            for o in opps:
                rx, ry = o["x"] - bx, o["y"] - by
                s = rx * ux + ry * uy
                if s < 0.0 or s > d + 0.3:
                    continue
                lat = abs(-rx * uy + ry * ux)
                t = s / (v * ca)
                if o is keeper:
                    if o.get("stun_timer", 0.0) > t:
                        reach = 0.5
                    else:
                        reach = 1.2 + 4.5 * max(0.0, t - 0.15)
                    save = 0.85 * sig((reach - lat) / 0.4)
                    if tz > gh * 0.7:
                        save *= 0.94
                else:
                    z = z0 + s * ta - 0.5 * G * t * t
                    if z < 1.6:
                        block *= 0.1 + 0.9 * sig((lat - 0.55 - 0.8 * t) / 0.18)
            acc = math.exp(-max(0.0, d - 6.0) / 14.0) * min(1.0, ang_w / 0.25)
            if abs(fy) > 0.7:
                acc *= 0.95
            p = (1.0 - save) * block * acc
            if best is None or p > best[0]:
                sg = 0.0 if abs(fy) < 0.3 else (1.0 if fy > 0 else -1.0)
                # start slightly wide, bend back inside the post
                aim = ty + sg * 0.14
                best = (p, math.atan2(aim - by, dx), a, -sg * 0.25)
    return best


def choose_kick(me, idx, mates, opps, ball, hl, hw, gw, gh):
    bx, by = ball["x"], ball["y"]
    is_gk = me.get("role") == "GK"
    best_u = -9.0
    best = (0.9, 0.0, 0.5, 0.0)

    sh = shot_options(ball, opps, hl, gw, gh)
    if sh is not None:
        u = sh[0] + 0.02 * (1.0 if hl - bx < 14 else 0.0)
        if hl - bx > 22:
            u *= 0.5
        u -= 0.25 * value(-bx, by, hl)
        best_u = u
        best = (1.0, sh[1], sh[2] / math.radians(46), sh[3])

    # passes, on the ground and lofted, to feet and into space
    for j, m in enumerate(mates):
        if j == idx or m.get("stun_timer", 0.0) > 0.3:
            continue
        mgk = m.get("role") == "GK"
        for lead in (0.0, 2.2, 4.2):
            if mgk and lead > 0:
                continue
            d0 = math.hypot(m["x"] - bx, m["y"] - by)
            tt = 0.1 + d0 / 13.0
            tx = m["x"] + m["vx"] * tt * 0.7
            ty = m["y"] + m["vy"] * tt * 0.7
            if lead > 0:
                gx, gy = hl - 2.0 - tx, -ty * 0.6
                gd = math.hypot(gx, gy) + 1e-6
                tx += gx / gd * lead
                ty += gy / gd * lead
            tx = clamp(tx, -hl + 1.0, hl - 1.2)
            ty = clamp(ty, -hw + 0.9, hw - 0.9)
            d = math.hypot(tx - bx, ty - by)
            if d < 3.2 or d > 27:
                continue
            for loft in (False, True):
                if loft:
                    if d < 8.5 or mgk:
                        continue
                    ang = 0.52
                    v = math.sqrt(d * 0.93 * G / math.sin(2 * ang))
                    if v > 22:
                        continue
                    tb = d / (v * math.cos(ang))
                else:
                    ang = 0.0
                    v = min(21.0, 7.0 + 0.72 * d)
                    tb = ground_time(d, v)
                mar = lane_margin(bx, by, tx, ty, v, ang, opps)
                tr = max(0.0, math.hypot(m["x"] - tx, m["y"] - ty) - 0.6) / 6.0
                arr = max(tb, tr)
                for o in opps:
                    mar = min(mar, opp_time(o, tx, ty) - arr + 0.1)
                P = sig(mar / 0.13) * 0.95
                if tr > tb + 0.2:
                    P *= math.exp(-2.0 * (tr - tb - 0.2))
                if loft:
                    P *= 0.82
                lx, ly = 0.5 * (bx + tx), 0.5 * (by + ty)
                u = 0.93 * P * value(tx, ty, hl) - (1 - P) * 0.6 * value(-lx, ly, hl)
                if mgk:
                    u -= 0.03
                if u > best_u:
                    best_u = u
                    best = (v / 22.0, math.atan2(ty - by, tx - bx),
                            ang / math.radians(46), 0.0)

    # dribble touches
    if not is_gk:
        goal_az = math.atan2(-by * 0.8, max(1.0, hl - bx))
        for da in (0.0, 0.4, -0.4, 0.8, -0.8, 1.25, -1.25, 1.8, -1.8, 2.6, -2.6):
            az = goal_az + da
            for reach, pw in ((2.4, 0.27), (3.8, 0.36)):
                tx = bx + math.cos(az) * reach
                ty = by + math.sin(az) * reach
                if abs(ty) > hw - 0.7 or abs(tx) > hl - 0.7:
                    continue
                own = max(0.0, math.hypot(tx - me["x"], ty - me["y"]) - 0.6) / 6.3 + 0.08
                mar = 9.0
                for o in opps:
                    mar = min(mar, opp_time(o, tx, ty) - own)
                    hx, hy = 0.5 * (bx + tx), 0.5 * (by + ty)
                    mar = min(mar, opp_time(o, hx, hy) - own * 0.5 + 0.03)
                P = 0.97 * sig((mar - 0.03) / 0.13)
                u = 0.96 * P * value(tx, ty, hl) - (1 - P) * 0.6 * value(-bx, by, hl)
                if u > best_u:
                    best_u = u
                    best = (pw, az, 0.0, 0.0)

    # clearance up the wings
    if bx < -hl * 0.3:
        for sy in (-1.0, 1.0):
            tx, ty = min(bx + 17.0, hl - 3), sy * hw * 0.6
            d = math.hypot(tx - bx, ty - by)
            ang = 0.6
            v = min(22.0, math.sqrt(d * G / math.sin(2 * ang)))
            mar = lane_margin(bx, by, bx + (tx - bx) * 0.5, by + (ty - by) * 0.5,
                              v, ang, opps)
            P = 0.42 * sig(mar / 0.1)
            u = P * value(tx, ty, hl) - (1 - P) * 0.35 * value(-0.5 * (bx + tx), ty, hl)
            if u > best_u:
                best_u = u
                best = (v / 22.0, math.atan2(ty - by, tx - bx),
                        ang / math.radians(46), 0.0)
    return best


def steer(a, p, tx, ty, urgent, hard=False):
    dx, dy = tx - p["x"], ty - p["y"]
    d = math.hypot(dx, dy)
    if d < 0.08:
        return
    mag = 1.0 if hard else clamp(d / 0.7, 0.0, 1.0)
    a["move_x"] = dx / d * mag
    a["move_y"] = dy / d * mag
    s = stam(p)
    if urgent:
        a["sprint"] = d > 0.7 and s > 0.04
    else:
        a["sprint"] = d > 3.5 and s > 0.4


def keeper_act(a, p, ball, pts, hl, gw, gh, chase, own_ball):
    bx, by = ball["x"], ball["y"]
    vx, vy = ball["vx"], ball["vy"]
    half = gw / 2.0
    if vx < -4.5 and bx > -hl - 0.1:
        tg = (bx + hl) / -vx
        yg = by + vy * tg
        zg = ball["z"] + ball["vz"] * tg - 0.5 * G * tg * tg
        if abs(yg) < half + 0.7 and tg < 1.6 and zg < gh + 0.8:
            tp = (bx - p["x"]) / -vx
            tc = clamp(tp, 0.0, tg)
            yp = by + vy * tc
            dy = yp - p["y"]
            keep_x = max(-hl + 0.35, min(p["x"], -hl + 2.2))
            steer(a, p, keep_x, yp, True, abs(dy) > 0.4)
            bd = math.hypot(bx - p["x"], by - p["y"])
            fast = math.hypot(vx, vy) > 7.0
            if p.get("dive_timer", 0.0) <= 0 and fast and not own_ball:
                if (tc < 0.38 and abs(dy) > 0.4) or tc < 0.17 or bd < 2.0:
                    a["dive"] = True
                    a["dive_y"] = clamp(dy / 1.0, -1.0, 1.0)
            return
    if chase is not None:
        steer(a, p, chase[0], chase[1], True, True)
        return
    # stay on the bisecting line between ball and goal
    gx, gy = bx + hl, by
    d = math.hypot(gx, gy) + 1e-6
    out = clamp(0.5 + d * 0.09, 0.7, 2.3)
    if d < 5.0:
        out = clamp(d * 0.4, 0.5, 1.7)
    tx = -hl + max(0.4, gx / d * out)
    ty = clamp(gy / d * out * 1.05, -half + 0.3, half - 0.3)
    steer(a, p, tx, ty, d < 13)


def best_spot(x, y, bx, by, opps, hl, hw):
    top = None
    for ox in (-2.0, 0.0, 2.0):
        for oy in (-2.0, 0.0, 2.0):
            px = clamp(x + ox, -hl + 3.0, hl - 2.6)
            py = clamp(y + oy, -hw + 1.2, hw - 1.2)
            d = math.hypot(px - bx, py - by)
            near = 9.0
            for o in opps:
                near = min(near, math.hypot(o["x"] - px, o["y"] - py))
            m = lane_margin(bx, by, px, py, min(21.0, 7 + 0.72 * d), 0.0, opps)
            s = (0.25 * min(near, 4.0) + 1.1 * sig(m / 0.2)
                 + 3.0 * value(px, py, hl) - 0.06 * (abs(ox) + abs(oy)))
            if d < 4.0:
                s -= (4.0 - d) * 0.4
            if top is None or s > top[0]:
                top = (s, px, py)
    return top[1], top[2]


def assign(free, slots, mates):
    # slots are ordered by importance
    res = {}
    left = list(free)
    for s in slots:
        if not left:
            break
        j = min(left, key=lambda i: (math.hypot(mates[i]["x"] - s[0],
                                                mates[i]["y"] - s[1]), i))
        res[j] = s
        left.remove(j)
    return res


def think(obs):
    pitch = obs["pitch"]
    hl, hw = pitch["half_length"], pitch["half_width"]
    gw, gh = pitch["goal_width"], pitch["goal_height"]
    ball = obs["ball"]
    mates, opps = obs["teammates"], obs["opponents"]
    n = len(mates)
    acts = [base_action() for _ in range(n)]
    bx, by = ball["x"], ball["y"]
    pts = predict(ball, hl, hw)

    mine = [intercept(p, pts) for p in mates]
    theirs = [intercept(o, pts) for o in opps]
    opp_t = min([t[0] for t in theirs]) if theirs else 9.0
    gk = None
    for i, p in enumerate(mates):
        if p.get("role") == "GK":
            gk = i
    field = [i for i in range(n) if i != gk]

    def key(i):
        return (mine[i][0] + 0.02 * math.hypot(mates[i]["x"] - bx,
                                               mates[i]["y"] - by), i)

    chaser = min(field, key=key) if field else None
    our_t = mine[chaser][0] if chaser is not None else 9.0

    # who can strike the ball this tick
    kicker = None
    kd = 9.0
    if ball["z"] <= 1.35:
        for i, p in enumerate(mates):
            d = math.hypot(p["x"] - bx, p["y"] - by)
            if (d <= KR - 0.01 and p.get("kick_cd", 0.0) <= 0
                    and p.get("stun_timer", 0.0) <= 0 and d < kd):
                kicker, kd = i, d

    # goalkeeper
    gk_chase = None
    if gk is not None:
        t, x, y = mine[gk]
        if (t < opp_t - 0.12 and t < our_t - 0.05
                and x < -hl + 6.5 and abs(y) < 7.0):
            gk_chase = (x, y)
        keeper_act(acts[gk], mates[gk], ball, pts, hl, gw, gh, gk_chase,
                   kicker == gk)

    attacking = our_t <= opp_t + 0.02 or gk_chase is not None or kicker is not None

    if chaser is not None:
        t, x, y = mine[chaser]
        p = mates[chaser]
        if gk_chase is not None:
            steer(acts[chaser], p, clamp(bx + 6, -hl + 3, hl - 3),
                  (1.0 if p["y"] >= 0 else -1.0) * hw * 0.55, False)
        else:
            if not attacking:
                # arrive goal-side of the carrier
                gx, gy = -hl - x, -y
                gd = math.hypot(gx, gy) + 1e-6
                off = 0.45 if math.hypot(p["x"] - x, p["y"] - y) > 1.2 else 0.0
                x += gx / gd * off
                y += gy / gd * off
            steer(acts[chaser], p, clamp(x, -hl, hl), clamp(y, -hw, hw), True, True)

    free = [i for i in field if i != chaser]
    if free:
        if attacking:
            fx, fy = bx, by
            if chaser is not None and gk_chase is None:
                fx, fy = mine[chaser][1], mine[chaser][2]
            side = 1.0 if fy >= 0 else -1.0
            raw = [
                (clamp(fx - 6.5, -hl + 4.5, 5.0), fy * 0.25),
                (clamp(fx + 7.5, -hl + 9.0, hl - 4.0), -side * 2.8),
                (clamp(fx + 3.5, -hl + 6.0, hl - 5.0),
                 -side * 7.0 if abs(fy) < 5 else side * 1.5),
            ]
            slots = [raw[0]]
            for s in raw[1:]:
                slots.append(best_spot(s[0], s[1], fx, fy, opps, hl, hw))
            for j, s in assign(free, slots, mates).items():
                steer(acts[j], mates[j], s[0], s[1], False)
        else:
            carrier = min(range(len(opps)), key=lambda i: (theirs[i][0], i))
            cx, cy = theirs[carrier][1], theirs[carrier][2]
            gx, gy = -hl - cx, -cy * 0.9
            gd = math.hypot(gx, gy) + 1e-6
            back = min(3.4, gd * 0.5)
            slots = [(cx + gx / gd * back, cy + gy / gd * back)]
            threats = []
            for i, o in enumerate(opps):
                if i == carrier or o.get("role") == "GK":
                    continue
                threats.append((math.hypot(o["x"] + hl, o["y"]), i))
            threats.sort()
            for dgo, i in threats:
                o = opps[i]
                ox, oy = o["x"] + o["vx"] * 0.25, o["y"] + o["vy"] * 0.25
                ax, ay = -hl - ox, -oy
                ad = math.hypot(ax, ay) + 1e-6
                qx, qy = cx - ox, cy - oy
                qd = math.hypot(qx, qy) + 1e-6
                sag = 1.0 + 0.08 * min(qd, 15.0)
                mx = ox + ax / ad * sag + qx / qd * 0.7
                my = oy + ay / ad * sag + qy / qd * 0.7
                slots.append((clamp(min(mx, 6.0), -hl + 1.5, hl),
                              clamp(my, -hw + 0.5, hw - 0.5)))
            danger = cx < 2.0
            for j, s in assign(free, slots, mates).items():
                p = mates[j]
                far = math.hypot(p["x"] - s[0], p["y"] - s[1]) > 1.8
                steer(acts[j], p, s[0], s[1],
                      danger and far and stam(p) > 0.2)

    # tackles: stun whoever contests the ball, or a keeper we are crowding
    for i, p in enumerate(mates):
        if i == kicker or p.get("tackle_cd", 0.0) > 0 or p.get("stun_timer", 0.0) > 0:
            continue
        if acts[i]["dive"]:
            continue
        for o in opps:
            if o.get("stun_timer", 0.0) > 0.05:
                continue
            if math.hypot(o["x"] - p["x"], o["y"] - p["y"]) > 1.08:
                continue
            od = math.hypot(o["x"] - bx, o["y"] - by)
            if (od < 1.35 and ball["z"] < 1.6) or (
                    o.get("role") == "GK" and bx > hl - 11.0):
                acts[i]["tackle"] = True
                break

    if kicker is not None:
        a = acts[kicker]
        pw, az, el, sp = choose_kick(mates[kicker], kicker, mates, opps, ball,
                                     hl, hw, gw, gh)
        a["kick"] = True
        a["kick_power"] = clamp(pw, 0.0, 1.0)
        a["kick_azimuth"] = math.atan2(math.sin(az), math.cos(az))
        a["kick_elevation"] = clamp(el, 0.0, 1.0)
        a["kick_spin"] = clamp(sp, -1.0, 1.0)
        a["tackle"] = False
        a["dive"] = False
        if pw < 0.4 and kicker != gk:
            a["move_x"] = math.cos(az)
            a["move_y"] = math.sin(az)
            a["sprint"] = stam(mates[kicker]) > 0.08
    return acts


def fallback(obs):
    ball = obs["ball"]
    hl = obs["pitch"]["half_length"]
    out = []
    for p in obs["teammates"]:
        a = base_action()
        if p.get("role") == "GK":
            tx, ty = -hl + 0.8, clamp(ball["y"] * 0.3, -1.8, 1.8)
        else:
            tx, ty = ball["x"], ball["y"]
        steer(a, p, tx, ty, False)
        if math.hypot(ball["x"] - p["x"], ball["y"] - p["y"]) < KR:
            a["kick"] = True
            a["kick_power"] = 1.0
            a["kick_azimuth"] = math.atan2(-ball["y"], hl - ball["x"] + 0.01)
            a["kick_elevation"] = 0.15
        out.append(a)
    return out


def decide(obs):
    try:
        acts = think(obs)
    except Exception:
        acts = fallback(obs)
    for a in acts:
        for k in ("move_x", "move_y", "kick_power", "kick_azimuth",
                  "kick_elevation", "kick_spin", "dive_y"):
            v = float(a[k])
            if v != v or v in (float("inf"), float("-inf")):
                v = 0.0
            a[k] = v
        a["move_x"] = clamp(a["move_x"], -1.0, 1.0)
        a["move_y"] = clamp(a["move_y"], -1.0, 1.0)
    return acts
