import math

def decide(obs):
    pitch = obs["pitch"]
    hl = float(pitch["half_length"])
    hw = float(pitch["half_width"])
    gw = float(pitch["goal_width"])
    me = obs["teammates"][0]
    opps = obs["opponents"]
    opp = opps[0] if opps else None
    ball = obs["ball"]

    bx = float(ball["x"])
    by = float(ball["y"])
    bz = float(ball["z"])
    bvx = float(ball["vx"])
    bvy = float(ball["vy"])
    bvz = float(ball["vz"])

    mx = float(me["x"])
    my = float(me["y"])
    mvx = float(me["vx"])
    mvy = float(me["vy"])
    stamina = float(me["stamina"])
    kick_cd = float(me["kick_cd"])
    tackle_cd = float(me["tackle_cd"])
    stun = float(me["stun_timer"])

    if opp is not None:
        ox = float(opp["x"])
        oy = float(opp["y"])
        ovx = float(opp["vx"])
        ovy = float(opp["vy"])
    else:
        ox, oy, ovx, ovy = hl, 0.0, 0.0, 0.0

    def clamp(v, lo, hi):
        if v < lo:
            return lo
        if v > hi:
            return hi
        return v

    def hypot(dx, dy):
        return math.sqrt(dx * dx + dy * dy)

    def ball_xyz(t):
        z = bz + bvz * t - 4.905 * t * t
        return bx + bvx * t, by + bvy * t, z

    speed = 7.15 if stamina > 0.18 else 4.7

    # Short-horizon intercept: first kickable sample we can reach.
    best_t = 0.0
    ix, iy, iz = bx, by, bz
    found = False
    for k in range(0, 16):
        t = k * 0.08
        px, py, pz = ball_xyz(t)
        if pz < -0.05:
            # rough ground clamp after predicted landing
            # solve landing then slide with decaying horizontal speed
            # fall back to last airborne sample projected down
            px, py, pz = bx + bvx * t * 0.55, by + bvy * t * 0.55, 0.2
        if pz > 1.32:
            continue
        d = hypot(px - mx, py - my)
        if d <= speed * t + 0.55:
            best_t = t
            ix, iy, iz = px, py, max(0.0, pz)
            found = True
            break
    if not found:
        # chase a damped lead
        lead = 0.45
        ix = bx + bvx * lead
        iy = by + bvy * lead
        iz = max(0.0, bz)

    ix = clamp(ix, -hl + 0.3, hl - 0.3)
    iy = clamp(iy, -hw + 0.3, hw - 0.3)

    my_d = hypot(mx - bx, my - by)
    opp_d = hypot(ox - bx, oy - by)
    my_id = hypot(mx - ix, my - iy)
    opp_id = hypot(ox - ix, oy - iy)

    ball_low = bz <= 1.32
    can_kick = ball_low and my_d <= 0.90 and kick_cd <= 0.0 and stun <= 0.0
    i_closer = my_id + 0.15 < opp_id or my_d + 0.2 < opp_d
    threat = bx < -1.5 and opp_d < my_d + 0.4

    # Approach offset: arrive on the goal side of the ball so the touch faces +x.
    goal_x = hl
    to_goal_x = goal_x - ix
    to_goal_y = -iy * 0.15
    gnorm = hypot(to_goal_x, to_goal_y) or 1.0
    # stand slightly behind the ball (toward own goal) when attacking
    back = 0.42
    ax = ix - (to_goal_x / gnorm) * back
    ay = iy - (to_goal_y / gnorm) * back

    # If opponent is camping the ball, approach from the open side.
    if opp_d < 2.2 and not can_kick:
        side = 1.0 if (my - oy) >= 0.0 else -1.0
        if abs(my - oy) < 0.25:
            side = 1.0 if oy < 0.0 else -1.0
        ax = ix - 0.15
        ay = iy + side * 0.85

    # Defensive station: goal-side, between ball and our goal.
    if (not i_closer) and (bx < 2.0 or threat or opp_d + 0.3 < my_d):
        # depth: closer to goal as danger rises
        danger = clamp((4.0 - bx) / 10.0, 0.0, 1.0)
        def_x = -hl + 1.15 + (1.0 - danger) * 3.2
        # track ball y but stay inside the posts
        def_y = clamp(by * 0.72 + bvy * 0.12, -gw * 0.42, gw * 0.42)
        # if ball is wide, step toward it but keep goal-side x
        ax = min(def_x, bx - 1.1)
        ay = def_y
        if bx < -hl + 3.0:
            ax = -hl + 0.85
            ay = clamp(by, -gw * 0.46, gw * 0.46)

    # If we are clearly first to a loose ball in their half, attack the intercept.
    if i_closer and bx > -2.0:
        ax = ix - 0.28
        ay = iy

    # Final chase point clamp
    ax = clamp(ax, -hl + 0.25, hl - 0.4)
    ay = clamp(ay, -hw + 0.25, hw - 0.25)

    dx = ax - mx
    dy = ay - my
    dd = hypot(dx, dy)
    if dd < 0.08:
        # small containment jockey
        move_x = 0.0
        move_y = 0.0
    else:
        move_x = clamp(dx / dd, -1.0, 1.0)
        move_y = clamp(dy / dd, -1.0, 1.0)

    urgent = my_d > 1.3 or threat or (opp_d < 2.5 and bx < 6.0)
    sprint = stamina > 0.16 and urgent and stun <= 0.0
    if stamina < 0.12:
        sprint = False
    if dd < 0.55 and not threat:
        sprint = False

    # Tackle if they own the ball and we can reach them.
    tackle = False
    if opp is not None and tackle_cd <= 0.0 and stun <= 0.0:
        od = hypot(mx - ox, my - oy)
        opp_has = opp_d < 1.05 and opp_d <= my_d + 0.15 and bz < 1.4
        if od <= 1.12 and opp_has and not can_kick:
            tackle = True
            # lunge toward opponent
            ldx = ox - mx
            ldy = oy - my
            ld = hypot(ldx, ldy) or 1.0
            move_x = clamp(ldx / ld, -1.0, 1.0)
            move_y = clamp(ldy / ld, -1.0, 1.0)
            sprint = stamina > 0.1

    kick = False
    power = 0.0
    azimuth = 0.0
    elevation = 0.12
    spin = 0.0

    if can_kick:
        kick = True
        # open side relative to opponent
        # positive spin curves to +Y (left)
        rel = oy - by
        # shot geometry from ball to goal mouth
        posts = gw * 0.5 - 0.18
        # prefer the side farther from the opponent
        if oy >= 0.0:
            aim_y = -posts * 0.72
            spin = -0.55  # bend further right, away / around
        else:
            aim_y = posts * 0.72
            spin = 0.55
        # if opponent is not in the lane, aim nearer the center for accuracy
        lane = abs(oy) < 1.3 and ox > bx - 0.2 and ox < bx + 6.5
        if not lane:
            aim_y *= 0.55
            spin *= 0.35

        dist_goal = hypot(goal_x - bx, aim_y - by)
        azimuth = math.atan2(aim_y - by, goal_x - bx)

        # close-range finish
        if bx > 5.5 and abs(by) < 4.5 and not (opp_d < 1.3 and ox > bx):
            power = 0.92
            elevation = 0.10
            # pick the corner farthest from keeper
            if oy >= 0.0:
                aim_y = -posts * 0.88
                spin = -0.25
            else:
                aim_y = posts * 0.88
                spin = 0.25
            azimuth = math.atan2(aim_y - by, goal_x + 0.15 - bx)
        elif bx > 0.0:
            power = 0.84
            elevation = 0.16 if dist_goal < 12.0 else 0.24
            # curve into the far corner when the keeper steps across
            if lane:
                # aim just outside the body and bend back toward goal
                if oy >= by:
                    aim_y = clamp(by - 1.6, -posts, posts)
                    spin = 0.85  # curve left back in if we aimed right? 
                    # if keeper is left of ball (+Y), shoot right and curve is negative to stay right
                    aim_y = -posts * 0.95
                    spin = -0.8
                else:
                    aim_y = posts * 0.95
                    spin = 0.8
                azimuth = math.atan2(aim_y - by, goal_x - bx)
                elevation = 0.18
                power = 0.9
        else:
            # own half: clear hard upfield, away from opponent
            power = 1.0
            elevation = 0.28
            clear_y = -hw * 0.35 if oy > 0.0 else hw * 0.35
            if abs(oy - by) < 1.0:
                clear_y = hw * 0.45 if by < 0.0 else -hw * 0.45
            azimuth = math.atan2(clear_y - by, hl - bx)
            spin = 0.3 if clear_y > by else -0.3

        # opponent glued to us: nudge into space instead of blasting into them
        if opp_d < 1.25 and ox > bx - 0.4 and abs(oy - by) < 0.9 and bx < 7.0:
            side = 1.0 if oy < by else -1.0
            if abs(oy - by) < 0.2:
                side = 1.0 if oy < 0.0 else -1.0
            azimuth = math.atan2(side * 2.2, 3.5)
            power = 0.42
            elevation = 0.08
            spin = 0.35 * side
            # chase the touch
            move_x = clamp(math.cos(azimuth), -1.0, 1.0)
            move_y = clamp(math.sin(azimuth), -1.0, 1.0)
            sprint = True

        # very tight angle near sideline: bend toward goal
        if abs(by) > 4.5 and bx > 2.0:
            aim_y = -posts * 0.4 if by > 0.0 else posts * 0.4
            azimuth = math.atan2(aim_y - by, goal_x - bx)
            spin = -0.9 if by > 0.0 else 0.9
            elevation = 0.20
            power = 0.88

        power = clamp(power, 0.0, 1.0)
        elevation = clamp(elevation, 0.0, 1.0)
        spin = clamp(spin, -1.0, 1.0)

    # If stunned, hold shape and do not act.
    if stun > 0.0:
        kick = False
        tackle = False
        sprint = False

    action = {
        "move_x": float(clamp(move_x, -1.0, 1.0)),
        "move_y": float(clamp(move_y, -1.0, 1.0)),
        "sprint": bool(sprint),
        "kick": bool(kick),
        "kick_power": float(power),
        "kick_azimuth": float(azimuth),
        "kick_elevation": float(elevation),
        "kick_spin": float(spin),
        "tackle": bool(tackle),
        "dive": False,
        "dive_y": 0.0,
    }
    return [action]
