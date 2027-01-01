import math


def decide(obs):
    pitch = obs.get("pitch", {})
    hl = float(pitch.get("half_length", 20.0))
    hw = float(pitch.get("half_width", 12.0))
    gw = float(pitch.get("goal_width", 4.5))
    ball = obs.get("ball", {})
    mates = obs.get("teammates", [])
    opps = obs.get("opponents", [])
    n = len(mates)

    def fin(v, d=0.0):
        try:
            v = float(v)
        except Exception:
            return d
        if v != v or v > 1e9 or v < -1e9:
            return d
        return v

    def clamp(v, lo, hi):
        if v < lo:
            return lo
        if v > hi:
            return hi
        return v

    bx = fin(ball.get("x", 0.0))
    by = fin(ball.get("y", 0.0))
    bz = fin(ball.get("z", 0.0))
    bvx = fin(ball.get("vx", 0.0))
    bvy = fin(ball.get("vy", 0.0))
    bvz = fin(ball.get("vz", 0.0))

    def P(p):
        return (fin(p.get("x", 0.0)), fin(p.get("y", 0.0)))

    mp = [P(p) for p in mates]
    op = [P(p) for p in opps]

    def stam(p):
        s = fin(p.get("stamina", 1.0), 1.0)
        if s > 1.5:
            s = s / 100.0
        return s

    KF = 0.4

    def ball_at(t):
        f = (1.0 - math.exp(-KF * t)) / KF
        x = clamp(bx + bvx * f, -hl, hl)
        y = clamp(by + bvy * f, -hw, hw)
        z = bz + bvz * t - 4.905 * t * t
        if z < 0.0:
            z = 0.0
        return x, y, z

    traj = [ball_at(i * 0.1) for i in range(31)]

    def intercept(p, pos, speed):
        delay = fin(p.get("stun_timer", 0.0))
        if delay < 0:
            delay = 0.0
        d = 0.0
        x = bx
        y = by
        for i in range(31):
            t = i * 0.1
            x, y, z = traj[i]
            d = math.hypot(x - pos[0], y - pos[1])
            if z > 1.25:
                continue
            tt = t - delay
            if tt < 0:
                tt = 0.0
            if d - 0.8 <= speed * tt:
                return t, x, y
        return 3.0 + delay + d / speed, x, y

    mint = [intercept(mates[i], mp[i], 6.4) for i in range(n)]
    oint = [intercept(opps[j], op[j], 6.4) for j in range(len(opps))]
    opp_best = 9.0
    for r in oint:
        if r[0] < opp_best:
            opp_best = r[0]

    def lane(ax, ay, cx, cy):
        dx = cx - ax
        dy = cy - ay
        L2 = dx * dx + dy * dy
        L = math.sqrt(L2)
        m = 9.0
        for o in op:
            if L2 < 1e-6:
                t = 0.0
            else:
                t = ((o[0] - ax) * dx + (o[1] - ay) * dy) / L2
            t = clamp(t, 0.0, 1.0)
            d = math.hypot(o[0] - (ax + dx * t), o[1] - (ay + dy * t))
            v = d - 0.3 * t * L
            if v < m:
                m = v
        return m

    def near_opp(x, y):
        m = 99.0
        for o in op:
            d = math.hypot(o[0] - x, o[1] - y)
            if d < m:
                m = d
        return m

    # roles
    gk = -1
    for i in range(n):
        if mates[i].get("role", "") == "GK":
            gk = i
            break
    if gk < 0 and n > 1:
        gk = 0
        for i in range(n):
            if mp[i][0] < mp[gk][0]:
                gk = i

    acts = []
    for i in range(n):
        acts.append({
            "move_x": 0.0, "move_y": 0.0, "sprint": False, "kick": False,
            "kick_power": 0.0, "kick_azimuth": 0.0, "kick_elevation": 0.0,
            "kick_spin": 0.0, "tackle": False, "dive": False, "dive_y": 0.0,
        })
    if n == 0:
        return acts

    def go(i, tx, ty, sprint):
        dx = tx - mp[i][0]
        dy = ty - mp[i][1]
        d = math.hypot(dx, dy)
        if d < 0.15:
            return d
        s = min(1.0, d / 0.5)
        acts[i]["move_x"] = fin(dx / d * s)
        acts[i]["move_y"] = fin(dy / d * s)
        acts[i]["sprint"] = bool(sprint)
        return d

    # chaser selection
    chaser = -1
    best = 99.0
    for i in range(n):
        if i == gk:
            continue
        if mint[i][0] < best:
            best = mint[i][0]
            chaser = i
    if gk >= 0:
        g = mint[gk]
        dgb = math.hypot(bx - mp[gk][0], by - mp[gk][1])
        if n == 1:
            chaser = gk
        elif (g[1] < -hl + 8.0 and abs(g[2]) < gw * 0.5 + 4.0 and
              g[0] < opp_best - 0.15 and g[0] <= best + 0.1) or \
                (dgb < 2.2 and math.hypot(bvx, bvy) < 6.0 and bz < 1.3):
            chaser = gk
            best = g[0]

    we_have = best <= opp_best + 0.15

    # ---------------- kick decision ----------------
    def kick_decide(i):
        px, py = mp[i]
        dgoal = math.hypot(hl - bx, by)
        press = near_opp(px, py)
        # shot
        if not (bx > hl - 2.0 and abs(by) > gw * 0.5 + 1.5) and dgoal < 19.0:
            bs = -99.0
            bty = 0.0
            bm = 0.0
            for ty in (-(gw * 0.5 - 0.6), -gw * 0.25, 0.0, gw * 0.25, gw * 0.5 - 0.6):
                m = lane(bx, by, hl, ty)
                sc = m + 0.3 * abs(ty) / (gw * 0.5)
                if sc > bs:
                    bs = sc
                    bty = ty
                    bm = m
            if dgoal < 8.0 or bm > 0.9 or (press < 2.0 and dgoal < 14.0):
                sp = 0.0
                if bty > 0.1:
                    sp = 0.2
                elif bty < -0.1:
                    sp = -0.2
                return (1.0, math.atan2(bty - by, hl - bx), 0.12, sp)
        # pass
        bp = None
        bps = -99.0
        for j in range(n):
            if j == i or j == gk:
                continue
            if fin(mates[j].get("stun_timer", 0.0)) > 0.3:
                continue
            tx = clamp(mp[j][0] + fin(mates[j].get("vx", 0.0)) * 0.4 + 0.8, -hl + 1, hl - 1)
            ty = clamp(mp[j][1] + fin(mates[j].get("vy", 0.0)) * 0.4, -hw + 1, hw - 1)
            d = math.hypot(tx - bx, ty - by)
            if d < 3.0 or d > 24.0:
                continue
            m = lane(bx, by, tx, ty)
            if m < 0.7:
                continue
            opn = min(5.0, near_opp(tx, ty))
            prog = tx - bx
            sc = prog * 1.0 + min(m, 4.0) * 1.5 + opn * 0.8 - d * 0.15
            if tx < -hl * 0.4 and prog < 0:
                sc -= 4.0
            if sc > bps:
                bps = sc
                bp = (tx, ty, d, prog, m)
        if bp is not None:
            do_pass = False
            if press < 3.0 and bps > -2.0:
                do_pass = True
            elif bp[3] > 5.0 and bp[4] > 1.4:
                do_pass = True
            if do_pass:
                v = clamp(6.0 + bp[2] * 0.9, 8.0, 22.0)
                return (v / 22.0, math.atan2(bp[1] - by, bp[0] - bx), 0.0, 0.0)
        # clear under pressure in own half / GK
        if (press < 2.5 and bx < 0.0) or i == gk:
            cu = 0
            for o in op:
                if o[1] > 0:
                    cu += 1
            side = -1.0 if cu * 2 > len(op) else 1.0
            return (1.0, math.atan2(side * hw * 0.6 - by, hl * 0.5 - bx), 0.6, 0.0)
        # dribble
        base = math.atan2(clamp(by, -1.5, 1.5) - by, hl - bx)
        bd = -99.0
        ba = base
        for k in range(-3, 4):
            a = base + k * 0.44
            qx = bx + 4.0 * math.cos(a)
            qy = by + 4.0 * math.sin(a)
            sc = 2.0 * math.cos(k * 0.44)
            if abs(qy) > hw - 1.0 or qx > hl - 0.5 or qx < -hl + 1.0:
                sc -= 5.0
            m = 9.0
            for o in op:
                dx = qx - bx
                dy = qy - by
                t = clamp(((o[0] - bx) * dx + (o[1] - by) * dy) / 16.0, 0.0, 1.0)
                d = math.hypot(o[0] - (bx + dx * t), o[1] - (by + dy * t))
                if d < m:
                    m = d
            sc += 1.5 * min(m, 4.0)
            if sc > bd:
                bd = sc
                ba = a
        pw = 0.3
        if press > 6.0:
            pw = 0.36
        if press < 2.0 and bx > 0.0 and dgoal < 24.0:
            return (1.0, math.atan2(-by, hl - bx), 0.15, 0.0)
        return (pw, ba, 0.0, 0.0)

    # ---------------- GK ----------------
    if gk >= 0 and gk != chaser:
        gx0, gy0 = mp[gk]
        gline = -hl + 0.9
        dball = math.hypot(bx + hl, by)
        out = clamp((14.0 - dball) * 0.15, 0.0, 1.6)
        tx = gline + out
        ty = clamp(by * 0.35, -(gw * 0.5 - 0.3), gw * 0.5 - 0.3)
        if bvx < -1.0:
            t = (gx0 - bx) / bvx
            if 0.0 < t < 2.0:
                yp = by + bvy * t
                zp = bz + bvz * t - 4.905 * t * t
                if abs(yp) < gw * 0.5 + 1.0:
                    ty = clamp(yp, -gw * 0.5, gw * 0.5)
                    tx = gline
                    diff = yp - gy0
                    if bvx < -5.0 and zp < 2.5 and \
                            fin(mates[gk].get("dive_timer", 0.0)) <= 0.0:
                        if (t < 0.5 and abs(diff) > 0.9) or (t < 0.25 and abs(diff) > 0.5):
                            acts[gk]["dive"] = True
                            acts[gk]["dive_y"] = 1.0 if diff > 0 else -1.0
        d = math.hypot(tx - gx0, ty - gy0)
        go(gk, tx, ty, d > 1.5 and stam(mates[gk]) > 0.1)

    # ---------------- chaser ----------------
    if chaser >= 0:
        r = mint[chaser]
        tx, ty = r[1], r[2]
        d = math.hypot(bx - mp[chaser][0], by - mp[chaser][1])
        if d < 1.5:
            tx, ty = bx + bvx * 0.05, by + bvy * 0.05
        go(chaser, tx, ty, stam(mates[chaser]) > 0.12)
        if d < 0.3:
            dd = math.hypot(bx - mp[chaser][0], by - mp[chaser][1])
            if dd > 1e-6:
                acts[chaser]["move_x"] = fin((bx - mp[chaser][0]) / dd)
                acts[chaser]["move_y"] = fin((by - mp[chaser][1]) / dd)

    # ---------------- others ----------------
    pri = {"DEF": 0, "MID": 1, "FWD": 2}
    rest = []
    for i in range(n):
        if i != gk and i != chaser:
            rest.append(i)
    rest.sort(key=lambda i: (pri.get(mates[i].get("role", ""), 1), i))

    def pick(i, x, ys):
        bsc = -99.0
        by_ = ys[0]
        for y in ys:
            y = clamp(y, -hw + 1.5, hw - 1.5)
            sc = min(4.0, lane(bx, by, x, y)) + 0.5 * min(4.0, near_opp(x, y))
            sc -= 0.15 * abs(y - mp[i][1])
            if math.hypot(x - bx, y - by) < 4.0:
                sc -= 3.0
            for k in range(n):
                if k != i and k != gk and math.hypot(x - mp[k][0], y - mp[k][1]) < 3.0:
                    sc -= 1.0
            if sc > bsc:
                bsc = sc
                by_ = y
        return by_

    if we_have:
        fwd_taken = False
        mid_taken = False
        defc = 0
        # iterate forwards-first
        order = sorted(rest, key=lambda i: (-pri.get(mates[i].get("role", ""), 1), i))
        chaser_role = mates[chaser].get("role", "") if chaser >= 0 else ""
        for i in order:
            role = mates[i].get("role", "")
            st = stam(mates[i])
            if role == "FWD" or (role == "MID" and chaser_role == "FWD" and not fwd_taken):
                fwd_taken = True
                x = clamp(bx + 9.0, 0.0, hl - 4.5)
                if bx > hl - 7.0:
                    x = hl - 5.0
                y = pick(i, x, [-5.0, -2.5, 0.0, 2.5, 5.0])
                d = math.hypot(x - mp[i][0], y - mp[i][1])
                go(i, x, y, d > 4.0 and st > 0.4)
            elif role == "MID" or (role == "DEF" and chaser_role == "MID" and not mid_taken):
                mid_taken = True
                x = clamp(bx - 2.0, -hl + 6.0, hl - 8.0)
                if chaser_role == "DEF" or chaser == gk:
                    x = clamp(bx + 6.0, -hl + 6.0, hl - 8.0)
                y = pick(i, x, [by - 9.0, by - 6.0, by + 6.0, by + 9.0])
                d = math.hypot(x - mp[i][0], y - mp[i][1])
                go(i, x, y, d > 4.0 and st > 0.4)
            else:
                sy = 1.0 if defc == 0 else -1.0
                if chaser_role == "DEF":
                    sy = 0.0
                defc += 1
                x = clamp(bx - 9.0, -hl + 5.0, 3.0)
                y = clamp(sy * 4.0 + by * 0.3, -hw + 2, hw - 2)
                d = math.hypot(x - mp[i][0], y - mp[i][1])
                go(i, x, y, d > 5.0 and st > 0.5)
    else:
        # threats
        carrier = -1
        cd = 99.0
        for j in range(len(op)):
            d = math.hypot(op[j][0] - bx, op[j][1] - by)
            if d < cd:
                cd = d
                carrier = j
        threats = []
        for j in range(len(op)):
            if j == carrier or opps[j].get("role", "") == "GK":
                continue
            threats.append(j)
        threats.sort(key=lambda j: op[j][0])
        gdx = -hl - bx
        gdy = -by
        gd = math.hypot(gdx, gdy)
        if gd < 1e-6:
            gd = 1e-6
        cl = min(4.0, gd * 0.5)
        cover = (clamp(bx + gdx / gd * cl, -hl + 1.5, hl), by + gdy / gd * cl)
        pool = []
        for i in rest:
            if mates[i].get("role", "") == "FWD" and len(rest) > 2:
                x = clamp(max(bx + 6.0, -2.0), -4.0, 6.0)
                y = -4.0 if by > 0 else 4.0
                d = math.hypot(x - mp[i][0], y - mp[i][1])
                go(i, x, y, d > 6.0 and stam(mates[i]) > 0.5)
            else:
                pool.append(i)
        if pool:
            ci = pool[0]
            for i in pool:
                if math.hypot(cover[0] - mp[i][0], cover[1] - mp[i][1]) < \
                        math.hypot(cover[0] - mp[ci][0], cover[1] - mp[ci][1]):
                    ci = i
            d = math.hypot(cover[0] - mp[ci][0], cover[1] - mp[ci][1])
            go(ci, cover[0], cover[1], d > 2.5 and stam(mates[ci]) > 0.25)
            others = [i for i in pool if i != ci]
            used = []
            for tj in threats:
                if not others:
                    break
                o = op[tj]
                ux = -hl - o[0]
                uy = -o[1]
                ud = math.hypot(ux, uy)
                if ud < 1e-6:
                    ud = 1e-6
                wx = bx - o[0]
                wy = by - o[1]
                wd = math.hypot(wx, wy)
                if wd < 1e-6:
                    wd = 1e-6
                mx = clamp(o[0] + ux / ud * 1.6 + wx / wd * 0.5, -hl + 1.5, hl - 1)
                my = clamp(o[1] + uy / ud * 1.6 + wy / wd * 0.5, -hw + 1, hw - 1)
                bi = others[0]
                for i in others:
                    if math.hypot(mx - mp[i][0], my - mp[i][1]) < \
                            math.hypot(mx - mp[bi][0], my - mp[bi][1]):
                        bi = i
                d = math.hypot(mx - mp[bi][0], my - mp[bi][1])
                go(bi, mx, my, d > 2.5 and stam(mates[bi]) > 0.3)
                others.remove(bi)
                used.append(bi)
            k = 0
            for i in others:
                x = clamp(bx - 6.0, -hl + 4.0, 0.0)
                y = (3.0 if k == 0 else -3.0) + by * 0.3
                k += 1
                d = math.hypot(x - mp[i][0], y - mp[i][1])
                go(i, x, y, d > 4.0 and stam(mates[i]) > 0.4)

    # ---------------- kicks and tackles ----------------
    for i in range(n):
        p = mates[i]
        if fin(p.get("stun_timer", 0.0)) > 0.0:
            continue
        d = math.hypot(bx - mp[i][0], by - mp[i][1])
        can_kick = d <= 0.9 and bz <= 1.3 and fin(p.get("kick_cd", 0.0)) <= 0.0
        if can_kick:
            pw, az, el, sp = kick_decide(i)
            acts[i]["kick"] = True
            acts[i]["kick_power"] = clamp(fin(pw), 0.0, 1.0)
            acts[i]["kick_azimuth"] = fin(az)
            acts[i]["kick_elevation"] = clamp(fin(el), 0.0, 1.0)
            acts[i]["kick_spin"] = clamp(fin(sp), -1.0, 1.0)
        elif fin(p.get("tackle_cd", 0.0)) <= 0.0:
            for j in range(len(op)):
                o = op[j]
                if fin(opps[j].get("stun_timer", 0.0)) > 0.0:
                    continue
                if math.hypot(o[0] - mp[i][0], o[1] - mp[i][1]) <= 1.1 and \
                        math.hypot(o[0] - bx, o[1] - by) < 1.6:
                    acts[i]["tackle"] = True
                    break

    for a in acts:
        a["move_x"] = clamp(fin(a["move_x"]), -1.0, 1.0)
        a["move_y"] = clamp(fin(a["move_y"]), -1.0, 1.0)
        a["dive_y"] = clamp(fin(a["dive_y"]), -1.0, 1.0)
    return acts
