import math

G = 9.81
MAX_V = 22.0
MAX_EL = math.radians(46.0)
MAX_SPIN = 28.0

# Physics constants refined online from the observed ball motion.
MEM = {"tick": -10, "vx": 0.0, "vy": 0.0, "vz": 0.0, "z": 0.0, "spin": 0.0,
       "k": 0.010, "kn": 0, "air": 0.10, "ground": 0.70}


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def learn(obs):
    b = obs["ball"]
    tick = obs["tick"]
    dt = obs.get("dt", 1.0 / 30.0) or 1.0 / 30.0
    if tick == 0:
        MEM["k"] = 0.010
        MEM["kn"] = 0
        MEM["air"] = 0.10
        MEM["ground"] = 0.70
    elif tick - MEM["tick"] == 1:
        ux, uy = MEM["vx"], MEM["vy"]
        vx, vy = b["vx"], b["vy"]
        s0 = math.hypot(ux, uy)
        s1 = math.hypot(vx, vy)
        if s0 > 4.0 and s1 > 3.0 and math.hypot(vx - ux, vy - uy) < 0.09 * s0 + 0.1:
            rate = (1.0 - s1 / s0) / dt
            airborne = MEM["z"] > 0.35 and b["z"] > 0.35
            grounded = MEM["z"] < 0.2 and b["z"] < 0.2 and abs(b["vz"]) < 0.3
            if airborne and 0.0 <= rate < 1.0:
                MEM["air"] += 0.15 * (rate - MEM["air"])
            elif grounded and 0.0 <= rate < 3.0:
                MEM["ground"] += 0.1 * (rate - MEM["ground"])
            sp = MEM["spin"]
            if airborne and abs(sp) > 4.0 and s0 > 6.0:
                turn = (ux * vy - uy * vx) / (s0 * s1)
                k = turn / dt / sp
                if -0.002 <= k <= 0.06:
                    MEM["k"] += 0.25 * (max(0.0, k) - MEM["k"])
                    MEM["kn"] += 1
    MEM["tick"] = tick
    MEM["vx"] = b["vx"]
    MEM["vy"] = b["vy"]
    MEM["vz"] = b["vz"]
    MEM["z"] = b["z"]
    MEM["spin"] = b.get("spin", 0.0)


def stamina_of(p):
    s = p.get("stamina", 1.0)
    return s / 100.0 if s > 1.5 else s


def ball_path(b, hl, hw, gh):
    """Predicted ball positions; also reports whether it enters our goal."""
    x, y, z = b["x"], b["y"], b["z"]
    vx, vy, vz = b["vx"], b["vy"], b["vz"]
    w = MEM["k"] * b.get("spin", 0.0)
    h = 0.05
    out = [(0.0, x, y, z)]
    threat = False
    for i in range(1, 57):
        air = z > 0.2 or abs(vz) > 0.6
        if air:
            vx, vy = vx - w * h * vy, vy + w * h * vx
            f = 1.0 - MEM["air"] * h
            z += vz * h - 0.5 * G * h * h
            vz -= G * h
            if z < 0.11:
                z = 0.11
                vz = -vz * 0.6 if vz < -0.8 else 0.0
        else:
            f = 1.0 - MEM["ground"] * h
            z = 0.11
            vz = 0.0
        vx *= f
        vy *= f
        x += vx * h
        y += vy * h
        if abs(y) > hw:
            y = clamp(y, -hw, hw)
            vy = -vy * 0.65
        if abs(x) > hl:
            if abs(y) < gh and z < 1.9:
                threat = x < 0
                out.append((i * h, clamp(x, -hl, hl), y, z))
                break
            x = clamp(x, -hl, hl)
            vx = -vx * 0.65
        out.append((i * h, x, y, z))
    return out, threat


def reach_time(p, x, y, slack):
    px = p["x"] + p["vx"] * 0.12
    py = p["y"] + p["vy"] * 0.12
    d = math.hypot(x - px, y - py) - slack
    if d < 0.0:
        d = 0.0
    spd = 6.9 if stamina_of(p) > 0.12 else 4.8
    lag = 0.08 if d > 0.05 else 0.0
    return max(0.0, p.get("stun_timer", 0.0)) + lag + d / spd


def intercept(p, path):
    """Earliest reachable point, otherwise the point with the least deficit."""
    best = None
    best_def = 1e9
    for t, x, y, z in path:
        if z > 1.3:
            continue
        need = reach_time(p, x, y, 0.65)
        if need <= t + 0.02:
            return (max(t, need), x, y, True)
        if need - t < best_def:
            best_def = need - t
            best = (need, x, y, False)
    if best is None:
        t, x, y, z = path[-1]
        best = (max(t, reach_time(p, x, y, 0.65)), x, y, False)
    return best


def sim_shot(bx, by, bz, az, el, v, spin, opp, hl, gh, gz):
    """Returns (margin, time) for a shot, or None when it misses the goal."""
    h = 0.045
    vh = v * math.cos(el)
    vx = vh * math.cos(az)
    vy = vh * math.sin(az)
    vz = v * math.sin(el)
    w = MEM["k"] * spin * MAX_SPIN
    fa = 1.0 - MEM["air"] * h
    fg = 1.0 - MEM["ground"] * h
    x, y, z = bx, by, max(bz, 0.11)
    margin = 2.0
    if opp is not None:
        ox, oy = opp["x"], opp["y"]
        ovx, ovy = opp["vx"], opp["vy"]
        react = 0.13 + max(0.0, opp.get("stun_timer", 0.0))
        ocd = opp.get("kick_cd", 0.0)
        stun = opp.get("stun_timer", 0.0)
        osp = 6.4 if stamina_of(opp) > 0.12 else 4.6
    t = 0.0
    for _ in range(50):
        t += h
        lx, ly, lz = x, y, z
        if z > 0.15 or vz > 0.5:
            vx, vy = vx - w * h * vy, vy + w * h * vx
            z += vz * h - 0.5 * G * h * h
            vz -= G * h
            vx *= fa
            vy *= fa
            if z < 0.11:
                z = 0.11
                vz = -vz * 0.6 if vz < -0.8 else 0.0
        else:
            vx *= fg
            vy *= fg
        x += vx * h
        y += vy * h
        if x >= hl:
            q = (hl - lx) / (x - lx) if x > lx else 1.0
            cy = ly + (y - ly) * q
            cz = lz + (z - lz) * q
            if abs(cy) > gh - 0.16 or cz > gz - 0.15:
                return None
            return margin, t
        if vx < 0.3:
            return None
        if opp is not None and z < 1.45:
            m = min(t, 0.2)
            d = math.hypot(x - ox - ovx * m, y - oy - ovy * m)
            r = 0.92 if (t >= ocd and t >= stun) else 0.5
            if t > react:
                r += osp * (t - react)
            if d - r < margin:
                margin = d - r
    return None


def best_shot(b, opp, hl, gh, gz):
    bx, by, bz = b["x"], b["y"], max(b["z"], 0.11)
    best = None
    sp = 1.0 if MEM["kn"] > 5 else 0.5
    for frac in (-0.76, -0.4, 0.0, 0.4, 0.76):
        ty = gh * frac
        dx = hl - bx
        dy = ty - by
        d = math.hypot(dx, dy)
        if dx < 0.05 or d < 0.05:
            continue
        direct = math.atan2(dy, dx)
        options = [(0.0, MAX_V, 0.0)]
        # Driven shots arriving at a chosen height.
        ve = MAX_V * (1.0 - 0.5 * MEM["air"] * d / MAX_V)
        a = G * d * d / (2.0 * ve * ve)
        for tz in (0.75, 1.42):
            disc = d * d - 4.0 * a * (a + tz - bz)
            if disc > 0.0 and a > 1e-6:
                tan = (d - math.sqrt(disc)) / (2.0 * a)
                el = math.atan(tan)
                if 0.0 <= el <= MAX_EL:
                    options.append((el, MAX_V, sp))
        # Lobs dropping in just under the bar.
        for el in (0.42, 0.60, 0.79):
            tan = math.tan(el)
            den = 2.0 * (d * tan - (1.38 - bz))
            if den > 0.05:
                v = math.sqrt(G * d * d * (1.0 + tan * tan) / den)
                v *= 1.0 + 0.5 * MEM["air"] * d / max(1.0, v * math.cos(el))
                if 3.0 < v <= MAX_V:
                    options.append((el, v, 0.0))
        for el, v, smax in options:
            tof = d / max(1.0, v * math.cos(el))
            for s in ((0.0, smax, -smax) if smax > 0.0 else (0.0,)):
                az = direct - 0.5 * MEM["k"] * s * MAX_SPIN * tof
                res = sim_shot(bx, by, bz, az, el, v, s, opp, hl, gh, gz)
                if res is None:
                    continue
                margin, t = res
                score = min(margin, 1.2) - 0.22 * t - 0.12 * abs(frac)
                if el > 0.4:
                    score -= 0.12
                if s != 0.0:
                    score -= 0.04
                if best is None or score > best[0]:
                    best = (score, margin, az, el / MAX_EL, v / MAX_V, s)
    return best


def best_push(b, me, opp, hl, hw):
    """Dribble touch: put the ball where we arrive well before the opponent."""
    bx, by = b["x"], b["y"]
    best = None
    gr = MEM["ground"]
    for i in range(16):
        az = -math.pi + (i + 0.5) * math.pi / 8.0
        ca, sa = math.cos(az), math.sin(az)
        for v in (4.0, 6.5, 9.0):
            x, y, s = bx, by, v
            t = 0.0
            found = False
            for _ in range(18):
                t += 0.08
                s *= 1.0 - gr * 0.08
                x += ca * s * 0.08
                y += sa * s * 0.08
                if abs(x) > hl - 0.6 or abs(y) > hw - 0.6:
                    break
                if t >= 0.32 and reach_time(me, x, y, 0.6) <= t:
                    found = True
                    break
            if not found:
                continue
            adv = 1.0
            lane = 2.0
            if opp is not None:
                adv = min(1.0, reach_time(opp, x, y, 0.9) - t)
                gx, gy = hl - x, -y
                gl = math.hypot(gx, gy) + 1e-6
                rx, ry = opp["x"] - x, opp["y"] - y
                along = (rx * gx + ry * gy) / gl
                if along > 0.0:
                    lane = min(2.0, abs(rx * gy - ry * gx) / gl)
            score = adv + 0.16 * lane
            score -= 0.07 * math.hypot(hl - x, y) + 0.03 * abs(y)
            if x < -hl + 3.5 and abs(y) < 3.0:
                score -= 0.6
            if best is None or score > best[0]:
                best = (score, adv, az, v / MAX_V)
    return best


def control(obs, me, opps):
    pitch = obs["pitch"]
    hl, hw = pitch["half_length"], pitch["half_width"]
    gh, gz = pitch["goal_width"] * 0.5, pitch["goal_height"]
    b = obs["ball"]
    bx, by = b["x"], b["y"]
    opp = None
    if opps:
        opp = min(opps, key=lambda o: math.hypot(o["x"] - bx, o["y"] - by))

    act = {"move_x": 0.0, "move_y": 0.0, "sprint": False, "kick": False,
           "kick_power": 0.0, "kick_azimuth": 0.0, "kick_elevation": 0.0,
           "kick_spin": 0.0, "tackle": False, "dive": False, "dive_y": 0.0}

    path, threat = ball_path(b, hl, hw, gh)
    mt, mx, my, _ = intercept(me, path)
    if opp is not None:
        ot, ox, oy, _ = intercept(opp, path)
    else:
        ot, ox, oy = 99.0, bx, by

    mex, mey = me["x"], me["y"]
    dball = math.hypot(bx - mex, by - mey)

    # ---------- movement ----------
    if threat or mt <= ot + 0.15 or dball < 1.3:
        # Win the ball, arriving slightly on our own goal's side of it.
        gx, gy = -hl - mx, -my
        gl = math.hypot(gx, gy) + 1e-6
        off = 0.0 if threat else min(0.3, gl * 0.3)
        tx, ty = mx + gx / gl * off, my + gy / gl * off
        urgent = threat or ot - mt < 0.9
    else:
        # Opponent arrives first: close down along the ball-to-goal line.
        gx, gy = -hl - ox, -oy
        gl = math.hypot(gx, gy) + 1e-6
        my_goal = math.hypot(mex + hl, mey)
        if my_goal < gl - 0.2:
            gap = min(0.75, 0.5 * gl)
        else:
            gap = min(0.45 * gl, 3.5)
        tx, ty = ox + gx / gl * gap, oy + gy / gl * gap
        urgent = True

    tx = clamp(tx, -hl + 0.2, hl - 0.2)
    ty = clamp(ty, -hw + 0.2, hw - 0.2)
    dx, dy = tx - mex, ty - mey
    d = math.hypot(dx, dy)
    if d > 0.03:
        mag = min(1.0, d / 0.35)
        act["move_x"] = clamp(dx / d * mag, -1.0, 1.0)
        act["move_y"] = clamp(dy / d * mag, -1.0, 1.0)
    st = stamina_of(me)
    act["sprint"] = bool(d > 0.45 and st > 0.05 and (urgent or st > 0.45))

    # ---------- tackling ----------
    if opp is not None and me.get("tackle_cd", 0.0) <= 0.0:
        dopp = math.hypot(opp["x"] - mex, opp["y"] - mey)
        opp_ball = math.hypot(opp["x"] - bx, opp["y"] - by)
        if (dopp < 1.12 and opp.get("stun_timer", 0.0) <= 0.05
                and min(opp_ball, dball) < 1.7):
            act["tackle"] = True

    # ---------- kicking ----------
    if dball <= 1.0 and b["z"] <= 1.36 and me.get("kick_cd", 0.0) <= 0.0:
        shot = best_shot(b, opp, hl, gh, gz)
        goal_d = math.hypot(hl - bx, by)
        use_shot = False
        push = None
        if shot is not None:
            need = 0.05 if goal_d > 9.0 else -0.15
            use_shot = shot[1] > need
        if not use_shot:
            danger = threat and bx < -hl + 5.0
            if not danger:
                push = best_push(b, me, opp, hl, hw)
                if push is not None and push[1] < 0.22:
                    push = None
        act["kick"] = True
        if push is not None:
            act["kick_azimuth"] = push[2]
            act["kick_power"] = clamp(push[3], 0.0, 1.0)
        elif shot is not None:
            act["kick_azimuth"] = shot[2]
            act["kick_elevation"] = clamp(shot[3], 0.0, 1.0)
            act["kick_power"] = clamp(shot[4], 0.0, 1.0)
            act["kick_spin"] = clamp(shot[5], -1.0, 1.0)
        else:
            # No line on goal: hard ball back into the central area.
            act["kick_azimuth"] = math.atan2(-by, max(0.3, hl - 2.0 - bx))
            act["kick_elevation"] = 0.3
            act["kick_power"] = 0.8 if bx < 0.0 else 0.45
    return act


def decide(obs):
    try:
        learn(obs)
    except Exception:
        pass
    out = []
    b = obs["ball"]
    for me in obs["teammates"]:
        try:
            act = control(obs, me, obs["opponents"])
            for key in ("move_x", "move_y", "kick_power", "kick_azimuth",
                        "kick_elevation", "kick_spin", "dive_y"):
                v = float(act[key])
                act[key] = v if math.isfinite(v) else 0.0
        except Exception:
            dx, dy = b["x"] - me["x"], b["y"] - me["y"]
            d = math.hypot(dx, dy) + 1e-6
            hl = obs["pitch"]["half_length"]
            act = {"move_x": dx / d, "move_y": dy / d, "sprint": True,
                   "kick": d < 0.95, "kick_power": 1.0,
                   "kick_azimuth": math.atan2(-b["y"], hl - b["x"] + 0.01),
                   "kick_elevation": 0.15, "kick_spin": 0.0,
                   "tackle": False, "dive": False, "dive_y": 0.0}
        out.append(act)
    return out
