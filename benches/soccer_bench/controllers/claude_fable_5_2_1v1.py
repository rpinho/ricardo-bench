import math


def _f(v, d=0.0):
    try:
        v = float(v)
    except Exception:
        return d
    if v != v or v in (float("inf"), float("-inf")):
        return d
    return v


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _predict(ball, dt, n):
    x = _f(ball.get("x")); y = _f(ball.get("y")); z = _f(ball.get("z"))
    vx = _f(ball.get("vx")); vy = _f(ball.get("vy")); vz = _f(ball.get("vz"))
    path = [(0.0, x, y, z)]
    r = 0.11
    for i in range(1, n + 1):
        vz -= 9.81 * dt
        x += vx * dt
        y += vy * dt
        z += vz * dt
        if z <= r:
            z = r
            if vz < 0.0:
                vz = -vz * 0.55
                if vz < 0.6:
                    vz = 0.0
            vx *= 0.985
            vy *= 0.985
        else:
            vx *= 0.999
            vy *= 0.999
        path.append((i * dt, x, y, z))
    return path


def _intercept(path, px, py, speed, delay, hl, hw):
    for p in path:
        if p[3] > 1.3:
            continue
        bx = _clamp(p[1], -hl, hl)
        by = _clamp(p[2], -hw, hw)
        d = math.hypot(bx - px, by - py) - 0.6
        if d < 0.0:
            d = 0.0
        if d / speed + delay <= p[0]:
            return (p[0], bx, by)
    p = path[-1]
    bx = _clamp(p[1], -hl, hl)
    by = _clamp(p[2], -hw, hw)
    d = math.hypot(bx - px, by - py)
    return (max(p[0], d / speed + delay), bx, by)


def _shot_margin(bx, by, tx, ty, elev, ox, oy, ostun, has_opp):
    dx = tx - bx
    dy = ty - by
    d = math.hypot(dx, dy)
    if d < 0.05:
        return 5.0, True
    ux = dx / d
    uy = dy / d
    th = elev * 46.0 * math.pi / 180.0
    v = 22.0
    vh = v * math.cos(th)
    vz = v * math.sin(th)
    tfl = 2.0 * vz / 9.81
    tg = d / vh
    zg = 0.0
    if tg < tfl:
        zg = vz * tg - 4.905 * tg * tg
    ok = zg < 1.3
    if not has_opp:
        return 5.0, ok
    margin = 5.0
    s = 0.4
    while s <= d:
        t = s / vh
        z = 0.0
        if t < tfl:
            z = vz * t - 4.905 * t * t
        if z < 1.75:
            qx = bx + ux * s
            qy = by + uy * s
            te = t - ostun
            if te < 0.0:
                te = 0.0
            m = math.hypot(ox - qx, oy - qy) - (1.0 + 7.4 * 0.75 * te)
            if m < margin:
                margin = m
        s += 0.5
    return margin, ok


def _idle():
    return {"move_x": 0.0, "move_y": 0.0, "sprint": False, "kick": False,
            "kick_power": 0.0, "kick_azimuth": 0.0, "kick_elevation": 0.0,
            "kick_spin": 0.0, "tackle": False, "dive": False, "dive_y": 0.0}


def _control(obs, me):
    act = _idle()
    pitch = obs.get("pitch", {}) or {}
    hl = _f(pitch.get("half_length"), 12.0)
    hw = _f(pitch.get("half_width"), 8.0)
    gw = _f(pitch.get("goal_width"), 3.2)
    dt = _f(obs.get("dt"), 1.0 / 30.0)
    if dt <= 0.0:
        dt = 1.0 / 30.0
    ball = obs.get("ball", {}) or {}
    bx = _f(ball.get("x")); by = _f(ball.get("y")); bz = _f(ball.get("z"))

    mx = _f(me.get("x")); my = _f(me.get("y"))
    stam = _f(me.get("stamina"), 1.0)
    mstun = max(0.0, _f(me.get("stun_timer")))
    kcd = _f(me.get("kick_cd"))
    tcd = _f(me.get("tackle_cd"))

    opps = obs.get("opponents", []) or []
    has_opp = len(opps) > 0
    ox = hl; oy = 0.0; ovx = 0.0; ovy = 0.0; ostun = 0.0
    if has_opp:
        best = None
        for o in opps:
            d = math.hypot(_f(o.get("x")) - bx, _f(o.get("y")) - by)
            if best is None or d < best:
                best = d
                ox = _f(o.get("x")); oy = _f(o.get("y"))
                ovx = _f(o.get("vx")); ovy = _f(o.get("vy"))
                ostun = max(0.0, _f(o.get("stun_timer")))

    path = _predict(ball, dt, 100)
    can_sprint = stam > 0.12
    myspeed = 7.2 if can_sprint else 4.8
    tm, ix, iy = _intercept(path, mx, my, myspeed, mstun, hl, hw)
    if has_opp:
        to, jx, jy = _intercept(path, ox, oy, 7.2, ostun, hl, hw)
    else:
        to, jx, jy = 99.0, ix, iy

    dball = math.hypot(bx - mx, by - my)
    dopp = math.hypot(ox - mx, oy - my) if has_opp else 99.0
    dopp_ball = math.hypot(ox - bx, oy - by) if has_opp else 99.0

    # ---------------- movement ----------------
    defending = has_opp and (to < tm - 0.2) and dball > 1.0
    if defending:
        gx = -hl - jx
        gy = 0.0 - jy
        gd = math.hypot(gx, gy)
        if gd < 0.01:
            gd = 0.01
        off = 1.3
        # if opponent is slow to arrive, we can press closer
        if to > 0.6:
            off = 0.9
        tx = jx + gx / gd * min(off, gd * 0.8)
        ty = jy + gy / gd * min(off, gd * 0.8)
        # if already goal-side and close, just attack the ball / opponent
        if mx < jx and math.hypot(tx - mx, ty - my) < 0.7:
            tx = jx
            ty = jy
    else:
        gx = -hl - ix
        gy = 0.0 - iy
        gd = math.hypot(gx, gy)
        if gd < 0.01:
            gd = 0.01
        tx = ix + gx / gd * 0.3
        ty = iy + gy / gd * 0.3
    tx = _clamp(tx, -hl + 0.2, hl - 0.2)
    ty = _clamp(ty, -hw + 0.2, hw - 0.2)
    ddx = tx - mx
    ddy = ty - my
    dd = math.hypot(ddx, ddy)
    if dd > 0.05:
        act["move_x"] = _clamp(ddx / dd, -1.0, 1.0)
        act["move_y"] = _clamp(ddy / dd, -1.0, 1.0)
    urgent = (not defending) or dd > 1.0 or dopp_ball < 2.5
    act["sprint"] = bool(can_sprint and dd > 0.6 and urgent)

    # ---------------- tackle ----------------
    if has_opp and tcd <= 0.0 and mstun <= 0.0 and dopp <= 1.08 and ostun <= 0.05:
        if dopp_ball < 3.0 or dball < 3.0:
            act["tackle"] = True

    # ---------------- kick ----------------
    if kcd <= 0.0 and mstun <= 0.0 and dball <= 0.9 and bz <= 1.3:
        pox = ox + ovx * 0.15
        poy = oy + ovy * 0.15
        best_s = None
        best_k = None
        lim = gw * 0.5 - 0.45
        if lim < 0.2:
            lim = 0.2
        tys = (0.0, lim * 0.5, -lim * 0.5, lim, -lim)
        elevs = (0.08, 0.2, 0.32, 0.45, 0.6)
        dgoal = math.hypot(hl - bx, by)
        for ty2 in tys:
            for e in elevs:
                m, ok = _shot_margin(bx, by, hl + 0.3, ty2, e, pox, poy, ostun, has_opp)
                if not ok:
                    continue
                s = m - 0.12 * abs(ty2) - 0.5 * e
                if m > 0.15 and (best_s is None or s > best_s):
                    best_s = s
                    best_k = (math.atan2(ty2 - by, hl + 0.3 - bx), e)
        # very close to goal: just hammer it at the best gap
        if best_k is None and dgoal < 3.0 and bx < hl:
            bm = None
            for ty2 in tys:
                m, ok = _shot_margin(bx, by, hl + 0.3, ty2, 0.08, pox, poy, ostun, has_opp)
                if bm is None or m > bm:
                    bm = m
                    best_k = (math.atan2(ty2 - by, hl + 0.3 - bx), 0.08)
        if best_k is not None:
            act["kick"] = True
            act["kick_power"] = 1.0
            act["kick_azimuth"] = best_k[0]
            act["kick_elevation"] = best_k[1]
            act["kick_spin"] = 0.0
        else:
            # dribble / evade: push ball into space away from the opponent
            danger = bx < -hl * 0.45 and dopp < 3.0
            reach = 6.5 if danger else 3.4
            bs = None
            ba = 0.0
            for k in range(-10, 11):
                a = k * math.pi / 18.0
                px = bx + math.cos(a) * reach
                py = by + math.sin(a) * reach
                od = math.hypot(pox - px, poy - py)
                s = 0.6 * math.cos(a) * reach + 1.3 * min(od, 5.0)
                # avoid kicking straight into the opponent's body
                ux = math.cos(a); uy = math.sin(a)
                al = (pox - bx) * ux + (poy - by) * uy
                if al > 0.0 and al < reach + 1.0:
                    perp = abs((pox - bx) * uy - (poy - by) * ux)
                    if perp < 1.2:
                        s -= 4.0 * (1.2 - perp)
                if abs(py) > hw - 0.8:
                    s -= 5.0
                if px > hl - 0.4 and abs(py) > gw * 0.5 - 0.3:
                    s -= 5.0
                if px < -hl + 1.0:
                    s -= 5.0
                # slight preference for heading toward goal centre
                s -= 0.05 * abs(py)
                if bs is None or s > bs:
                    bs = s
                    ba = a
            act["kick"] = True
            act["kick_power"] = 0.55 if danger else 0.29
            act["kick_azimuth"] = ba
            act["kick_elevation"] = 0.3 if danger else 0.0
            act["kick_spin"] = 0.0

    for k in ("move_x", "move_y", "kick_power", "kick_azimuth", "kick_elevation", "kick_spin", "dive_y"):
        act[k] = _f(act[k], 0.0)
    return act


def decide(obs):
    mates = []
    try:
        mates = obs.get("teammates", []) or []
    except Exception:
        mates = []
    out = []
    for me in mates:
        try:
            out.append(_control(obs, me))
        except Exception:
            out.append(_idle())
    return out
