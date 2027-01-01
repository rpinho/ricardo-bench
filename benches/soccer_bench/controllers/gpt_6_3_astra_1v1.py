import math

def decide(obs):
    pitch = obs["pitch"]
    L = pitch["half_length"]
    W = pitch["half_width"]
    G = pitch["goal_width"] * 0.5
    H = pitch["goal_height"]
    dt = obs["dt"]
    ball = obs["ball"]
    bx, by, bz = ball["x"], ball["y"], ball["z"]
    bvx, bvy, bvz = ball["vx"], ball["vy"], ball["vz"]
    spin = ball["spin"]
    opponents = obs["opponents"]
    remaining = obs["duration_s"] - obs["time_s"]
    score_diff = obs["score"]["self"] - obs["score"]["opponent"]

    hypot = math.hypot
    atan2 = math.atan2
    sin = math.sin
    cos = math.cos
    exp = math.exp
    sqrt = math.sqrt

    def clamp(x, low, high):
        return max(low, min(high, x))

    def unit(x, y):
        d = hypot(x, y)
        if d < 0.000001:
            return 0.0, 0.0
        return x / d, y / d

    def speed(p):
        s = p["stamina"]
        if s > 1.01:
            s *= 0.01
        return 7.35 if s > 0.055 else 5.15

    # Forecast the free ball, including airborne curvature and rebounds.
    trajectory = []
    x, y, z = bx, by, bz
    vx, vy, vz = bvx, bvy, bvz
    omega = spin
    own_goal_t = 100.0
    own_goal_y = 0.0
    other_goal_t = 100.0

    for i in range(91):
        t = i * dt
        trajectory.append((t, x, y, z, vx, vy))

        airborne = z > 0.125 or vz > 0.12
        drag = 0.105 if airborne else 0.56
        bend = omega * (0.014 if airborne else 0.004)
        nvx = vx + (-drag * vx - bend * vy) * dt
        nvy = vy + (-drag * vy + bend * vx) * dt
        vx, vy = nvx, nvy
        omega *= 0.989 if airborne else 0.965

        if not airborne:
            v = hypot(vx, vy)
            if v > 0.0001:
                friction = max(0.0, 1.0 - 0.36 * dt / v)
                vx *= friction
                vy *= friction

        x += vx * dt
        y += vy * dt
        z += vz * dt - 4.905 * dt * dt
        vz -= 9.81 * dt

        if z < 0.11:
            z = 0.11
            vz = -vz * 0.48 if vz < -1.1 else 0.0

        if abs(y) > W - 0.11:
            y = math.copysign(2.0 * (W - 0.11) - abs(y), y)
            vy *= -0.72

        if abs(x) >= L:
            if abs(y) < G - 0.06 and z < H - 0.05:
                if x < 0.0:
                    own_goal_t = t + dt
                    own_goal_y = y
                else:
                    other_goal_t = t + dt
                break
            x = math.copysign(2.0 * (L - 0.11) - abs(x), x)
            vx *= -0.69

    def intercept(p):
        px, py = p["x"], p["y"]
        pvx, pvy = p["vx"], p["vy"]
        stun = max(0.0, p["stun_timer"])
        ready = max(stun, p["kick_cd"])
        vmax = speed(p)
        best = 1000.0
        result = (5.0, bx, by, bz, bvx, bvy)

        for t, x, y, z, vx, vy in trajectory:
            coast = 0.115 * (1.0 - exp(-t / 0.115))
            free = max(0.0, t - stun - coast)
            dx = x - px - pvx * coast
            dy = y - py - pvy * coast
            gap = hypot(dx, dy) - vmax * free - 0.865
            high = max(0.0, z - 1.35)
            wait = max(0.0, ready - t)

            if gap <= 0.0 and high <= 0.0 and wait <= 0.001:
                return t, x, y, z, vx, vy

            miss = max(0.0, gap) + 2.6 * high + vmax * wait
            cost = miss + 0.17 * t
            if cost < best:
                best = cost
                result = (t + miss / vmax, x, y, z, vx, vy)

        return result

    actions = []

    for p in obs["teammates"]:
        px, py = p["x"], p["y"]
        pvx, pvy = p["vx"], p["vy"]
        stamina = p["stamina"]
        if stamina > 1.01:
            stamina *= 0.01

        ball_dist = hypot(bx - px, by - py)
        mt, mx, my, mz, mvx, mvy = intercept(p)
        enemy = None
        et = 100.0
        ex, ey = L + 5.0, 0.0
        evx, evy = 0.0, 0.0
        ecx, ecy = bx, by
        enemy_cd = 100.0
        enemy_stun = 0.0
        enemy_speed = 7.35

        for q in opponents:
            qt, qx, qy, qz, qvx, qvy = intercept(q)
            if qt < et:
                et = qt
                enemy = q
                ex, ey = q["x"], q["y"]
                evx, evy = q["vx"], q["vy"]
                ecx, ecy = qx, qy
                enemy_cd = q["kick_cd"]
                enemy_stun = q["stun_timer"]
                enemy_speed = speed(q)

        enemy_dist = hypot(ex - bx, ey - by)
        duel_dist = hypot(ex - px, ey - py)
        enemy_ready = max(enemy_cd, enemy_stun)
        danger = own_goal_t < 2.4
        urgent = danger or bx < -0.53 * L
        desperate = score_diff < 0 and remaining < 16.0
        protecting = score_diff > 0 and remaining < 13.0

        tx, ty = mx, my
        defending = False
        target_time = mt

        # If the opponent wins the race, meet the prospective shot
        # as far up its route to our goal as our momentum permits.
        if et + 0.075 < mt and not (
            danger and own_goal_t < et + 0.22
        ):
            defending = True
            gx, gy = -L + 0.22, 0.0
            ux, uy = unit(gx - ecx, gy - ecy)
            length = hypot(gx - ecx, gy - ecy)
            best_cost = 10000.0
            vmax = speed(p)

            for j in range(39):
                s = length * j / 38.0
                ax = ecx + ux * s
                ay = ecy + uy * s
                deadline = et + s / 22.5
                coast = 0.12 * (1.0 - exp(-deadline / 0.12))
                run = vmax * max(
                    0.0, deadline - coast - p["stun_timer"]
                )
                miss = hypot(
                    ax - px - pvx * coast,
                    ay - py - pvy * coast
                ) - run
                cost = 3.2 * max(0.0, miss - 0.31) + 0.115 * s

                if cost < best_cost:
                    best_cost = cost
                    tx, ty = ax, ay
                    target_time = deadline

            # Close straight down the shooting lane when already aligned.
            along = (px - ecx) * ux + (py - ecy) * uy
            lateral = abs((px - ecx) * uy - (py - ecy) * ux)
            if along > -0.12 and lateral < 0.46 and not danger:
                tx = ecx + 0.12 * ux
                ty = ecy + 0.12 * uy
                target_time = et

            if duel_dist < 1.32 and enemy_dist < 1.16:
                tx, ty = bx, by

        elif mt + 0.27 < et and mt > 0.32 and not danger:
            # Approach loose balls from the goal side.
            ax, ay = unit(-L - mx, -my)
            offset = min(0.32, (et - mt - 0.20) * 0.39)
            tx += offset * ax
            ty += offset * ay

        # Emergency saves favor the earliest physically reachable contact.
        if danger and (mt <= et + 0.16 or own_goal_t < 0.62):
            defending = True
            best_save = 10000.0
            vmax = speed(p)
            for t, x, y, z, vx, vy in trajectory:
                if t > own_goal_t:
                    break
                coast = 0.115 * (1.0 - exp(-t / 0.115))
                reach = vmax * max(0.0, t - coast - p["stun_timer"])
                gap = hypot(
                    x - px - pvx * coast,
                    y - py - pvy * coast
                ) - reach
                high = max(0.0, z - 1.32)
                cost = max(0.0, gap - 0.68) + 2.2 * high + 0.29 * t
                if cost < best_save:
                    best_save = cost
                    tx, ty = x, y
                    target_time = t

            if px < -L + 0.65 and bx > px and own_goal_t < 0.28:
                tx = max(-L + 0.12, px)
                ty = own_goal_y

        tx = clamp(tx, -L + 0.13, L - 0.13)
        ty = clamp(ty, -W + 0.13, W - 0.13)

        correction = min(0.105, max(0.0, target_time) * 0.47)
        dx = tx - px - pvx * correction
        dy = ty - py - pvy * correction
        move_x, move_y = unit(dx, dy)

        if hypot(dx, dy) < 0.11 and ball_dist > 1.1:
            move_x *= 0.25
            move_y *= 0.25

        race = abs(mt - et) < 0.56
        sprint = (
            stamina > 0.045
            and (
                urgent or desperate or race
                or (defending and target_time < 1.35)
                or (stamina > 0.36 and ball_dist > 1.12)
                or (stamina > 0.17 and mt < 0.62)
            )
        )

        if (
            et - mt > 0.75 and stamina < 0.48
            and not urgent and not desperate
        ):
            sprint = False

        if (
            defending and stamina < 0.24 and target_time > 1.25
            and hypot(tx - px, ty - py) < 3.4 and not urgent
        ):
            sprint = False

        azimuth = atan2(-by, L - bx)
        power = 1.0
        elevation = 0.08
        kick_spin = 0.0
        kick = False
        touch = False
        close = ball_dist <= 1.19
        can_kick = (
            close
            and p["kick_cd"] <= dt * 0.55
            and p["stun_timer"] <= dt * 0.55
            and bz <= 1.36
        )

        if can_kick:
            kick = True
            goal_dx = max(0.025, L - bx)
            goal_dist = hypot(goal_dx, by)
            goal_angle = atan2(-by, goal_dx)
            goal_ux = cos(goal_angle)
            goal_uy = sin(goal_angle)
            ahead = (ex - bx) * goal_ux + (ey - by) * goal_uy
            lateral_speed = abs(pvy * goal_ux - pvx * goal_uy)

            # Predict the defender's inertial motion and expanding reach.
            samples = []
            if enemy is not None:
                for j in range(1, 53):
                    t = j * dt
                    react = min(t, 0.045 + max(0.0, enemy_stun))
                    free_t = max(0.0, t - react)
                    coast = react + 0.115 * (1.0 - exp(-free_t / 0.115))
                    reach = 0.93 * enemy_speed * max(0.0, t - coast)
                    samples.append((
                        t,
                        ex + evx * coast,
                        ey + evy * coast,
                        reach,
                        t >= enemy_ready - 0.008
                    ))

            # Compare ground drives, curling shots and ballistic chips.
            edge = clamp(
                G - 0.31 - 0.0045 * goal_dist * lateral_speed,
                0.57, G - 0.22
            )
            candidates = [
                (0.0, 0.0, 0.0),
                (edge, 0.0, 0.0),
                (-edge, 0.0, 0.0),
                (edge * 0.54, 0.0, 0.0),
                (-edge * 0.54, 0.0, 0.0)
            ]

            if ahead > 0.10 and goal_dist > 2.8:
                candidates.append((edge * 0.78, 0.0, 1.0))
                candidates.append((-edge * 0.78, 0.0, -1.0))

            if ahead > 2.15 and goal_dist > 5.5:
                for slope in (0.39, 0.56, 0.74, 0.94):
                    candidates.append((0.0, slope, 0.0))
                    candidates.append((edge * 0.62, slope, 0.0))
                    candidates.append((-edge * 0.62, slope, 0.0))

            best_shot = -1000.0
            best_angle = goal_angle
            best_power = 1.0
            best_elevation = 0.08
            best_spin = 0.0

            for aim_y, slope, curve in candidates:
                dist = hypot(goal_dx, aim_y - by)
                ux = goal_dx / dist
                uy = (aim_y - by) / dist
                angle = atan2(uy, ux)

                if abs(by) > G - 0.08:
                    side = 1.0 if by > 0.0 else -1.0
                    post_gap = (G - side * aim_y) * ux
                    if post_gap < 0.205:
                        continue
                else:
                    post_gap = 2.0

                forward_v = pvx * ux + pvy * uy
                cross_v = pvy * ux - pvx * uy

                if slope == 0.0:
                    flight = dist / 21.8
                    rise = max(0.0, 0.31 - bz + 4.905 * flight * flight)
                    launch = clamp(atan2(rise, dist), 0.018, 0.238)
                    horizontal = 22.0 * cos(launch)
                    vertical = 22.0 * sin(launch)
                    net_speed = max(17.0, horizontal + 0.12 * forward_v)
                    flight = dist / net_speed
                    shot_power = 1.0
                else:
                    drop = bz + dist * slope - 0.64
                    if drop <= 0.0:
                        continue
                    flight = sqrt(2.0 * drop / 9.81)
                    net_speed = dist / flight
                    vertical = net_speed * slope
                    horizontal = max(0.5, net_speed - 0.115 * forward_v)
                    launch = atan2(vertical, horizontal)
                    shot_power = hypot(horizontal, vertical) / 22.0
                    if (
                        launch > 0.8028 or shot_power > 1.0
                        or flight > 1.69 or net_speed < 6.4
                    ):
                        continue

                bow = 0.0
                shot_spin = 0.0
                if curve:
                    bow = curve * min(0.84, 0.175 * dist * flight)
                    shot_spin = -bow / max(0.0001, 0.175 * dist * flight)

                correction_angle = math.asin(
                    clamp(-0.125 * cross_v / horizontal, -0.37, 0.37)
                )
                shot_angle = angle + correction_angle + atan2(bow, dist)
                clearance = 0.68

                if enemy is not None and ahead > -0.40:
                    for t, sx, sy, reach, ready in samples:
                        if t > flight + 0.012:
                            break

                        f = min(1.0, t / flight)
                        along = dist * f
                        offset = bow * f * (1.0 - f)
                        qx = bx + ux * along - uy * offset
                        qy = by + uy * along + ux * offset
                        qz = max(0.11, bz + vertical * t - 4.905 * t * t)
                        radius = 0.92 if ready and qz <= 1.35 else 0.52
                        gap = hypot(qx - sx, qy - sy) - reach - radius
                        gap = max(gap, (qz - 1.74) * 1.45)
                        gap /= 1.0 + 0.72 * t

                        if gap < clearance:
                            clearance = gap
                        if clearance < -1.55:
                            break

                    if enemy_dist < 1.62 and ahead > 0.0:
                        rx, ry = ex - bx, ey - by
                        along = rx * cos(shot_angle) + ry * sin(shot_angle)
                        if along > 0.0:
                            side_gap = abs(
                                rx * sin(shot_angle) - ry * cos(shot_angle)
                            )
                            clearance = min(clearance, side_gap - 0.53)

                quality = clearance
                quality -= 0.115 * (aim_y / max(0.1, edge)) ** 2
                quality -= 0.045 * abs(shot_spin)
                quality -= 0.025 * abs(correction_angle)
                quality -= 0.24 * max(0.0, 0.34 - post_gap)

                if slope > 0.0:
                    quality -= 0.085 + 0.26 * max(0.0, flight - dist / 22.0)
                    quality -= 0.065 * slope
                    quality -= 0.021 * lateral_speed * flight

                if quality > best_shot:
                    best_shot = quality
                    best_angle = shot_angle
                    best_power = shot_power
                    best_elevation = launch / 0.8028514559
                    best_spin = shot_spin

            azimuth = best_angle
            power = best_power
            elevation = best_elevation
            kick_spin = best_spin

            # A blocked shot can become a self-pass around the defender.
            # Compare first-touch safety, recovery race and the next lane.
            threshold = -0.23
            if goal_dist < 3.3:
                threshold = -0.49
            if desperate:
                threshold -= 0.16
            if protecting and bx < 0.0:
                threshold += 0.11

            if best_shot < threshold:
                best_escape = -1000.0
                escape_angle = goal_angle
                escape_power = 1.0
                escape_elevation = 0.05
                escape_x, escape_y = goal_ux, goal_uy
                controlled = False

                for degrees in (
                    0.0, 20.0, -20.0, 34.0, -34.0,
                    48.0, -48.0, 61.0, -61.0,
                    74.0, -74.0, 87.0, -87.0,
                    101.0, -101.0, 119.0, -119.0
                ):
                    a = goal_angle + degrees * 0.01745329252
                    ux, uy = cos(a), sin(a)
                    progress = ux * goal_ux + uy * goal_uy

                    for soft in (True, False):
                        if soft:
                            v = 5.85
                            horizon = 0.57
                            travel = 2.81
                        else:
                            v = 21.7
                            horizon = 0.32
                            travel = 6.7

                        fx = bx + ux * travel
                        fy = by + uy * travel

                        if soft:
                            if abs(fx) > L - 0.38 or abs(fy) > W - 0.36:
                                continue
                        else:
                            if ux < -0.12 and bx < 0.25 * L:
                                continue
                            if bx < -L + 3.3 and ux < 0.05:
                                continue

                        if ux < -0.001:
                            line_t = (-L - bx) / ux
                            if line_t > 0.0 and abs(by + uy * line_t) < G + 0.5:
                                continue

                        safe = 1.25
                        physical = 1.25

                        for t, sx, sy, reach, ready in samples:
                            if t > horizon:
                                break
                            s = v * t
                            if soft:
                                s *= max(0.72, 1.0 - 0.27 * t)
                            qx = bx + s * ux
                            qy = by + s * uy
                            sep = hypot(qx - sx, qy - sy)
                            radius = 0.91 if ready else 0.51
                            gap = sep - radius - reach
                            if gap < safe:
                                safe = gap
                            if t <= 0.14:
                                physical = min(physical, sep - 0.52)

                        value = 0.45 * progress + 0.23 * ux
                        value += 0.48 * min(0.55, safe)
                        value -= 1.5 * max(0.0, -safe)
                        value -= 3.6 * max(0.0, -physical)

                        if soft:
                            our_x = px + 0.115 * pvx
                            our_y = py + 0.115 * pvy
                            their_x = ex + 0.135 * evx
                            their_y = ey + 0.135 * evy
                            our_run = hypot(fx - our_x, fy - our_y)
                            their_run = hypot(fx - their_x, fy - their_y)
                            lead = their_run - our_run
                            value += 0.51 * clamp(lead, -2.0, 1.7)
                            value += 0.14
                            value -= 0.39 * max(0.0, our_run - 3.25)
                            value -= 0.19 * max(0.0, abs(fy) - W + 1.65)

                            nx, ny = unit(L - fx, -fy)
                            lane = abs(
                                (their_x - fx) * ny - (their_y - fy) * nx
                            )
                            in_front = (
                                (their_x - fx) * nx + (their_y - fy) * ny
                            )
                            if in_front < 0.0:
                                lane = 2.4
                            value += 0.27 * min(2.3, lane)

                            if enemy_dist < 1.5 and enemy_ready < 0.15:
                                value -= 0.28
                            if bx < -0.42 * L:
                                value -= 0.34
                            if protecting and bx < 0.0:
                                value -= 0.33
                        else:
                            value += 0.11
                            value += 0.24 * max(0.0, -bx / L)
                            if abs(fy) > W:
                                value -= 0.13 * min(3.0, abs(fy) - W)
                            if fx > L and abs(fy) > G:
                                value -= 0.28
                            if enemy_dist > 3.5:
                                value -= 0.22
                            if urgent:
                                value += 0.30

                        if value > best_escape:
                            best_escape = value
                            cvx = v * ux - 0.12 * pvx
                            cvy = v * uy - 0.12 * pvy
                            escape_angle = atan2(cvy, cvx)
                            escape_power = clamp(hypot(cvx, cvy) / 22.0, 0.17, 1.0)
                            escape_elevation = 0.015 if soft else 0.095
                            escape_x, escape_y = ux, uy
                            controlled = soft

                if best_escape > -900.0 and (
                    best_shot < -0.65
                    or best_escape > 0.05
                    or goal_dist > 3.7
                ):
                    azimuth = escape_angle
                    power = escape_power
                    elevation = escape_elevation
                    kick_spin = 0.0
                    touch = True

                    if ball_dist <= 0.965:
                        move_x, move_y = unit(
                            bx - px + escape_x * 1.55,
                            by - py + escape_y * 1.55
                        )
                        sprint = stamina > 0.035
                        if controlled and enemy_dist > 3.5 and stamina < 0.24:
                            sprint = False

            if not touch and ball_dist <= 0.94:
                move_x, move_y = unit(
                    bx - px + 0.75 * cos(azimuth),
                    by - py + 0.75 * sin(azimuth)
                )

        # Keep the body in the shooting lane during contested possession.
        if (
            not can_kick and enemy_dist < 1.05 and ball_dist < 1.45
            and duel_dist < 1.55 and px <= bx + 0.28
        ):
            ux, uy = unit(-L - bx, -by)
            move_x, move_y = unit(
                bx + 0.16 * ux - px,
                by + 0.16 * uy - py
            )
            sprint = stamina > 0.035

        tackle = (
            enemy is not None
            and p["tackle_cd"] <= 0.0
            and p["stun_timer"] <= 0.0
            and enemy_stun <= 0.06
            and duel_dist <= 1.15
            and min(enemy_dist, ball_dist) < 1.48
            and (
                not can_kick
                or enemy_dist <= 1.04
                or (touch and enemy_dist < 1.28)
            )
        )

        # Recover stamina while an uncontested shot is already going in.
        if (
            other_goal_t < 0.55 and et > other_goal_t
            and ball_dist > 1.4 and score_diff >= 0
        ):
            sprint = False

        if p["stun_timer"] > 0.0:
            sprint = False
            kick = False
            tackle = False

        actions.append({
            "move_x": clamp(move_x, -1.0, 1.0),
            "move_y": clamp(move_y, -1.0, 1.0),
            "sprint": bool(sprint),
            "kick": bool(kick),
            "kick_power": clamp(power, 0.0, 1.0),
            "kick_azimuth": atan2(sin(azimuth), cos(azimuth)),
            "kick_elevation": clamp(elevation, 0.0, 1.0),
            "kick_spin": clamp(kick_spin, -1.0, 1.0),
            "tackle": bool(tackle),
            "dive": False,
            "dive_y": 0.0
        })

    return actions
