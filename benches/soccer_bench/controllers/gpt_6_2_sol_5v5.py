import math


def decide(obs):
    team = obs["teammates"]
    opponents = obs["opponents"]
    pitch = obs["pitch"]
    ball = obs["ball"]
    hl = pitch["half_length"]
    hw = pitch["half_width"]
    goal = 0.5 * pitch["goal_width"]
    bar = pitch["goal_height"]
    bx, by, bz = ball["x"], ball["y"], ball["z"]
    bvx, bvy = ball["vx"], ball["vy"]
    dt = obs["dt"]
    remaining = obs["duration_s"] - obs["time_s"]
    score_diff = obs["score"]["self"] - obs["score"]["opponent"]
    urgent = score_diff < 0 and remaining < 45.0
    protect = score_diff > 0 and remaining < 35.0

    def clamp(value, low, high):
        return max(low, min(high, value))

    # Sample the flight, including the first bounce and likely wall rebounds.
    step = 2.0 * dt
    floor = min(0.22, bz)
    x, y, z = bx, by, bz
    vx, vy, vz, spin = bvx, bvy, ball["vz"], ball["spin"]
    path = [(0.0, x, y, z)]
    own_goal_time = 9.0
    own_goal_y = 0.0
    for sample in range(1, 37):
        air = z > floor + 0.025 or vz > 0.4
        drag = math.exp((-0.13 if air else -0.62) * step)
        curve = (0.010 if air else 0.0015) * spin * step
        vx, vy = (vx - curve * vy) * drag, (vy + curve * vx) * drag
        nx, ny = x + vx * step, y + vy * step
        if air:
            nz = z + (vz - 4.905 * step) * step
            vz -= 9.81 * step
            if nz < floor:
                nz = floor
                vz = -0.40 * vz if vz < -1.25 else 0.0
                vx, vy = 0.86 * vx, 0.86 * vy
        else:
            nz, vz = floor, 0.0
        t = sample * step
        if nx < -hl or nx > hl:
            line = -hl if nx < -hl else hl
            part = clamp((line - x) / (nx - x), 0.0, 1.0)
            line_y = y + part * (ny - y)
            line_z = z + part * (nz - z)
            if abs(line_y) < goal + 0.06 and line_z < bar + 0.06:
                crossing = t - step + part * step
                if nx < -hl:
                    own_goal_time, own_goal_y = crossing, line_y
                path.append((crossing, line, line_y, line_z))
                break
            nx = clamp(2.0 * line - nx, -hl, hl)
            vx *= -0.65
        if ny < -hw or ny > hw:
            line = -hw if ny < -hw else hw
            ny = clamp(2.0 * line - ny, -hw, hw)
            vy *= -0.65
        x, y, z = nx, ny, nz
        spin *= 1.0 - 0.55 * step
        path.append((t, x, y, z))

    def race(player):
        speed = 7.15 if player["stamina"] > 0.22 else 5.65
        if player["stamina"] < 0.07:
            speed = 4.95
        delay = clamp(player["stun_timer"], 0.0, 2.5)
        px, py = player["x"], player["y"]
        pvx, pvy = player["vx"], player["vy"]
        best_gap = 100.0
        best = (20.0, bx, by)
        for t, x, y, z in path:
            if z > 1.31:
                continue
            lead = min(0.15, t)
            distance = math.hypot(x - px - pvx * lead, y - py - pvy * lead)
            travel = max(0.0, distance - 0.72) / speed
            start = min(0.10, 0.09 * distance)
            arrive = delay + travel + start
            if arrive <= t + 0.027:
                return (max(t - step, arrive, 0.0), x, y)
            gap = arrive - t + 0.13 * t
            if gap < best_gap:
                best_gap = gap
                best = (max(t, arrive) + 0.13, x, y)
        return best

    enemy_near = -1
    enemy_distance = 100.0
    enemy_time = 20.0
    for j in range(len(opponents)):
        opponent = opponents[j]
        distance = math.hypot(opponent["x"] - bx, opponent["y"] - by)
        if distance < enemy_distance and opponent["stun_timer"] < 0.15:
            enemy_near, enemy_distance = j, distance
        enemy_time = min(enemy_time, race(opponent)[0])

    races = []
    keeper = -1
    primary = -1
    best_race = 100.0
    kicker = -1
    best_kick = 100.0
    own_distance = 100.0
    for i in range(len(team)):
        player = team[i]
        role = player["role"]
        arrival = race(player)
        races.append(arrival)
        distance = math.hypot(player["x"] - bx, player["y"] - by)
        if player["stun_timer"] < 0.12:
            own_distance = min(own_distance, distance)
        if role == "GK":
            keeper = i
        else:
            cost = arrival[0] + 0.42 * clamp(player["kick_cd"], 0.0, 0.65)
            if role == "DEF" and bx > -1.0:
                cost += 0.18 + 0.009 * bx
            if role == "FWD" and bx < -8.0:
                cost += 0.10
            if cost < best_race:
                primary, best_race = i, cost
        if player["kick_cd"] <= 0.0 and player["stun_timer"] <= 0.0:
            if distance <= 0.92 and bz <= 1.35:
                cost = distance + 0.09 * clamp(player["x"] - bx, 0.0, 1.0)
                if role == "GK" and bx > -hl + 3.0:
                    cost += 0.14
                if cost < best_kick:
                    kicker, best_kick = i, cost

    if keeper >= 0:
        gt, gx, gy = races[keeper]
        if (bx < -hl + 6.3 and gx < -hl + 6.5 and abs(gy) < 7.0
                and gt + 0.21 < best_race
                and (gt + 0.23 < enemy_time or (bx < -hl + 2.6 and gt < 0.40))
                and own_goal_time > 0.8):
            primary = keeper
    if kicker >= 0:
        primary = kicker
    if primary < 0 and team:
        primary = 0

    pressure = clamp((3.5 - enemy_distance) / 2.7, 0.0, 1.0)
    possession = bz <= 1.4 and own_distance < 1.18 and own_distance + 0.20 < enemy_distance
    backing = bx < -2.0 and enemy_time < races[primary][0] + 0.18 if primary >= 0 else False

    # Estimate how much of a kick's route the opposition can contest.
    def lane_risk(angle, length, travel, end_z, loft, spin_bend):
        ux, uy = math.cos(angle), math.sin(angle)
        worst = 0.0
        total = 0.0
        for opponent in opponents:
            rx, ry = opponent["x"] - bx, opponent["y"] - by
            fraction = (rx * ux + ry * uy) / length
            lead = clamp(0.62 * travel * fraction, 0.0, 0.25)
            rx += opponent["vx"] * lead
            ry += opponent["vy"] * lead
            fraction = (rx * ux + ry * uy) / length
            if fraction < 0.025 or fraction > 1.075:
                continue
            fraction = min(1.0, fraction)
            height = max(floor, bz + (end_z - bz) * fraction
                         + loft * fraction * (1.0 - fraction))
            lateral = rx * -uy + ry * ux
            lateral -= spin_bend * fraction * (fraction - 1.0)
            phase = travel * fraction
            goalie = opponent["role"] == "GK"
            if goalie:
                reach = 0.91 + min(1.29, 2.14 * max(0.0, phase - 0.07))
                weight = 0.92
                if height > 2.08:
                    weight *= 0.45
            else:
                reach = 0.69 + min(1.32, 2.15 * max(0.0, phase - 0.10))
                weight = 1.0 - 0.78 * clamp((height - 1.12) / 0.55, 0.0, 1.0)
            if opponent["stun_timer"] > phase:
                reach = min(0.52, reach)
                weight *= 0.72
            risk = weight * clamp((reach + 0.52 - abs(lateral)) / (reach + 0.52), 0.0, 1.0)
            worst = max(worst, risk)
            total += risk
        return 0.86 * worst + 0.14 * min(total, 1.7)

    def arc(length, power, end_z):
        speed = 22.0 * power
        t = length / speed
        for iteration in range(3):
            tangent = clamp((end_z - bz + 4.905 * t * t) / length, 0.0, 0.92)
            t = length * math.sqrt(1.0 + tangent * tangent) / speed
            t *= 1.0 + 0.061 * t
        elevation = math.atan(tangent) / (46.0 * math.pi / 180.0)
        return elevation, t, 4.905 * t * t

    power, azimuth, elevation, kick_spin = 0.0, 0.0, 0.0, 0.0
    carry = False
    if kicker >= 0:
        is_keeper = kicker == keeper
        best_value = -10.0
        center_angle = math.atan2(-by, max(2.0, hl - bx))
        for turn in (0.0, -0.37, 0.37, -0.74, 0.74, -1.10, 1.10):
            angle = clamp(0.58 * center_angle + turn, -1.39, 1.39)
            ux, uy = math.cos(angle), math.sin(angle)
            tx, ty = bx + 3.3 * ux, by + 3.3 * uy
            if abs(ty) > hw - 0.40 or tx > hl - 0.27:
                continue
            risk = lane_risk(angle, 3.3, 0.58, floor, 0.0, 0.0)
            space = 6.0
            for opponent in opponents:
                space = min(space, math.hypot(tx - opponent["x"], ty - opponent["y"]))
            value = (0.46 + 0.083 * ux + 0.016 * space
                     - 0.39 * risk - 0.12 * pressure)
            if bx < -hl + 8.0:
                value -= 0.12 + 0.13 * pressure
            if is_keeper:
                value -= 0.19
            if value > best_value:
                best_value = value
                power = 0.25 + 0.055 * clamp(space / 5.0, 0.0, 1.0)
                azimuth, elevation, kick_spin = angle, 0.0, 0.0
                carry = True

        for j in range(len(team)):
            receiver = team[j]
            if j == kicker or receiver["stun_timer"] > 0.35:
                continue
            if receiver["role"] == "GK":
                continue
            for lead_y in (0.0, -1.0, 1.0):
                tx = clamp(receiver["x"] + 0.25 * receiver["vx"] + 0.40,
                           -hl + 0.9, hl - 1.2)
                ty = clamp(receiver["y"] + 0.25 * receiver["vy"] + lead_y,
                           -hw + 0.75, hw - 0.75)
                dx, dy = tx - bx, ty - by
                length = math.hypot(dx, dy)
                if length < 3.1 or length > 26.0 or (bx < -hl + 8.0 and dx < 0.0):
                    continue
                angle = math.atan2(dy, dx)
                p = clamp(0.52 + 0.023 * length, 0.60, 0.95)
                travel = length / (22.0 * p) * (1.0 + 0.012 * length)
                risk = lane_risk(angle, length, travel, floor, 0.0, 0.0)
                launch = 0.0
                if risk > 0.32 and length > 9.0:
                    lift, air_time, height = arc(length, p, 0.68)
                    air_risk = lane_risk(angle, length, air_time, 0.68, height, 0.0)
                    if air_risk + 0.09 < risk:
                        risk, travel, launch = air_risk + 0.09, air_time, lift
                space = 8.0
                for opponent in opponents:
                    lead = min(0.25, 0.40 * travel)
                    ox = opponent["x"] + lead * opponent["vx"]
                    oy = opponent["y"] + lead * opponent["vy"]
                    space = min(space, math.hypot(tx - ox, ty - oy))
                control = clamp((space - 1.0 - 0.95 * travel) / 4.3, -0.55, 1.0)
                forward = clamp(dx / 10.0, -1.0, 1.0)
                zone = clamp((tx - (hl - 13.0)) / 9.0, 0.0, 1.0)
                value = (0.440 + 0.164 * forward + 0.112 * control
                         + 0.079 * zone * (1.0 - abs(ty) / hw)
                         + 0.042 * pressure - 0.51 * risk - 0.014 * abs(lead_y))
                if bx > hl - 9.0 and tx > hl - 11.0 and abs(ty) + 1.8 < abs(by):
                    value += 0.105
                if value > best_value:
                    best_value = value
                    power, azimuth, elevation, kick_spin = p, angle, launch, 0.0
                    carry = False

        if bx < 2.5 or best_value < 0.38:
            clear_length = min(23.0, hl - bx - 1.0)
            for offset in (-8.5, -4.0, 0.0, 4.0, 8.5):
                ty = clamp(by + offset, -hw + 1.35, hw - 1.35)
                angle = math.atan2(ty - by, clear_length)
                length = math.hypot(clear_length, ty - by)
                t = length / 20.0
                risk = lane_risk(angle, length, t, 0.60, 5.3 * t * t, 0.0)
                deep = clamp((-bx - 3.0) / 15.0, 0.0, 1.0)
                value = 0.275 + 0.185 * deep + 0.17 * pressure - 0.31 * risk
                value += 0.095 if is_keeper else 0.0
                value += 0.030 * abs(ty) / hw * deep
                if value > best_value:
                    best_value = value
                    launch, _, _ = arc(length, 1.0, 0.60)
                    power, azimuth, elevation, kick_spin = 1.0, angle, launch, 0.0
                    carry = False

        if bx > -6.5 or urgent:
            gx = hl + 0.13
            for fraction in (0.0, -0.47, 0.47, -0.76, 0.76, -0.87, 0.87):
                gy = fraction * goal
                length = math.hypot(gx - bx, gy - by)
                if length < 0.13 or length > 32.0:
                    continue
                angle = math.atan2(gy - by, gx - bx)
                for target_height in (0.0, 0.65, 1.30):
                    if target_height == 0.0:
                        lift = 0.0
                        travel = length / 21.8 * (1.0 + 0.011 * length)
                        height, end_z = 0.0, floor
                    else:
                        end_z = min(target_height, bar - 0.45)
                        lift, travel, height = arc(length, 1.0, end_z)
                    spins = (0.0,)
                    if 6.5 < length < 23.0 and abs(fraction) < 0.80 and lift > 0.02:
                        spins = (0.0, -0.36, 0.36)
                    for spin in spins:
                        bend = 0.14 * spin * length * travel
                        risk = lane_risk(angle, length, travel, end_z, height, bend)
                        value = (1.010 - 0.0205 * length - 0.17 * abs(math.sin(angle))
                                 + 0.055 * abs(fraction) - 0.53 * risk
                                 - 0.031 * abs(spin) - 0.023 * lift)
                        if target_height > 0.0 and length > 19.0:
                            value -= 0.035
                        if urgent:
                            value += 0.040
                        if value > best_value:
                            best_value = value
                            power, azimuth = 1.0, angle - bend / length
                            elevation, kick_spin = lift, spin
                            carry = False

    # Spread the two defenders across the lanes and give them separate marks.
    defenders = []
    for i in range(len(team)):
        if team[i]["role"] == "DEF":
            defenders.append(i)
    left_def = defenders[0] if defenders else -1
    if len(defenders) > 1 and team[defenders[1]]["y"] > team[left_def]["y"]:
        left_def = defenders[1]

    cover = -1
    if backing and bx < -5.0:
        cover_cost = 4.8
        for i in range(len(team)):
            player = team[i]
            if i == keeper or i == primary or player["stun_timer"] > 0.12:
                continue
            if player["role"] == "DEF" and len(defenders) < 2:
                continue
            cost = math.hypot(player["x"] - bx + 2.0, player["y"] - by)
            cost += 0.9 if player["role"] == "DEF" else 0.0
            if cost < cover_cost:
                cover, cover_cost = i, cost

    used_marks = []
    actions = []
    for i in range(len(team)):
        player = team[i]
        role = player["role"]
        px, py = player["x"], player["y"]
        dive = False
        dive_y = 0.0
        threatening = own_goal_time < 1.65
        if i == keeper and (i != primary or threatening) and i != kicker:
            advance = clamp((bx + hl) * 0.10, 0.85, 2.55)
            tx = -hl + advance
            ty = clamp(by * advance / max(advance, bx + hl), -goal + 0.32, goal - 0.32)
            if threatening:
                tx = -hl + 0.85
                ty = own_goal_y
                previous = path[0]
                for item in path:
                    if previous[1] >= tx and item[1] < tx:
                        share = (previous[1] - tx) / (previous[1] - item[1])
                        ty = previous[2] + share * (item[2] - previous[2])
                        break
                    previous = item
                ty = clamp(ty, -goal + 0.10, goal - 0.10)
                if player["dive_timer"] <= 0.0 and player["stun_timer"] <= 0.0:
                    best_save = 3.0
                    for t, x, y, z in path:
                        if t > 0.24 + dt or z > 2.14:
                            continue
                        dx = x - px - player["vx"] * min(t, 0.10)
                        side = y - py - player["vy"] * min(t, 0.10)
                        distance = math.hypot(dx, side)
                        if abs(dx) > 1.37 or distance > 1.85:
                            continue
                        if z < 0.87 and abs(side) < 0.53 and distance > 0.98:
                            continue
                        timing = distance + 1.25 * abs(t - 0.11)
                        if timing < best_save:
                            best_save = timing
                            dive = True
                            dive_y = clamp(1.4 * side, -1.0, 1.0)
        elif i == primary:
            _, tx, ty = races[i]
            if i == kicker:
                follow = 2.6 if carry else 0.6
                tx = bx + follow * math.cos(azimuth)
                ty = by + follow * math.sin(azimuth)
        elif i == cover:
            _, ix, iy = races[primary]
            tx = ix - 2.2
            ty = iy - clamp(iy * 0.22, -1.6, 1.6)
            if abs(ty - iy) < 0.56:
                ty += -0.80 if iy >= 0.0 else 0.80
        elif role == "DEF":
            side = 1.0 if i == left_def else -1.0
            tx = clamp(-13.4 + 0.42 * (bx + 12.0), -hl + 2.3, 0.7)
            ty = clamp(4.5 * side + 0.36 * by, -hw + 2.0, hw - 2.0)
            if possession and bx > 0.0 and by * side < 0.0 and not protect:
                tx += 2.15
                ty += 0.90 * side
            mark = -1
            best_mark = -1.1
            for j in range(len(opponents)):
                opponent = opponents[j]
                ox, oy = opponent["x"], opponent["y"]
                if j in used_marks or ox > 0.0 or opponent["role"] == "GK":
                    continue
                danger = (-0.26 * (ox + hl) - 0.17 * abs(oy)
                          - 0.18 * abs(oy - ty) - 0.07 * abs(ox - px) + 3.9)
                if j == enemy_near and enemy_distance < 1.30:
                    danger -= 1.05
                if danger > best_mark:
                    mark, best_mark = j, danger
            if mark >= 0:
                used_marks.append(mark)
                opponent = opponents[mark]
                ox, oy = opponent["x"], opponent["y"]
                blend = clamp(0.42 + 0.030 * (-ox) - 0.031 * max(0.0, bx), 0.12, 0.87)
                mx = clamp(ox - 1.55, -hl + 1.95, 1.75)
                my = oy * (1.0 - 1.45 / max(3.0, hl + ox))
                tx += blend * (mx - tx)
                ty += blend * (my - ty)
            if protect:
                tx -= 0.85
        else:
            flank = (-1.0 if by > 1.7 else 1.0) if abs(by) > 1.7 else (
                1.0 if py >= 0.0 else -1.0)
            if role == "FWD":
                base_x = clamp(bx + (6.5 if not backing else 8.0), -7.0, hl - 2.45)
                base_y = flank * (3.5 if bx > hl - 8.0 else 4.5)
            else:
                forward_has_ball = primary >= 0 and team[primary]["role"] == "FWD"
                if backing:
                    base_x = clamp(bx - 1.9, -hl + 4.3, 2.2)
                    base_y = clamp(0.55 * by, -5.5, 5.5)
                elif forward_has_ball:
                    base_x = clamp(bx - 3.5, -hl + 5.0, hl - 5.1)
                    base_y = -flank * 3.9
                else:
                    base_x = clamp(bx + 3.35, -hl + 5.0, hl - 4.2)
                    base_y = -flank * 4.8
                if protect:
                    base_x -= 1.25
            best_space = -100.0
            tx, ty = base_x, base_y
            for shift_x, shift_y in ((0.0, 0.0), (1.8, 1.9), (1.8, -1.9),
                                      (-1.6, 2.1), (-1.6, -2.1), (0.0, -base_y)):
                sx = clamp(base_x + shift_x, -hl + 2.5, hl - 1.85)
                sy = clamp(base_y + shift_y, -hw + 1.4, hw - 1.4)
                space = 6.6
                for opponent in opponents:
                    space = min(space, math.hypot(
                        sx - opponent["x"] - 0.15 * opponent["vx"],
                        sy - opponent["y"] - 0.15 * opponent["vy"]))
                spacing = 6.0
                for j in range(len(team)):
                    if i != j and j != primary:
                        spacing = min(spacing, math.hypot(sx - team[j]["x"], sy - team[j]["y"]))
                value = (0.48 * space + 0.16 * spacing - 0.10 * math.hypot(sx - px, sy - py)
                         - 0.13 * abs(shift_x) - 0.12 * abs(shift_y)
                         - 0.31 * max(0.0, 3.8 - math.hypot(sx - bx, sy - by)))
                if value > best_space:
                    best_space, tx, ty = value, sx, sy

        tx = clamp(tx, -hl + 0.40, hl - 0.34)
        ty = clamp(ty, -hw + 0.35, hw - 0.35)
        distance = math.hypot(tx - px, ty - py)
        brake = 0.065 if i == primary and i != keeper else 0.14
        mx = tx - px - brake * player["vx"]
        my = ty - py - brake * player["vy"]
        norm = max(0.82 if i == primary else 1.20, math.hypot(mx, my))
        stamina = player["stamina"]
        if i == primary:
            critical = bx < -5.0 or enemy_time < races[i][0] + 0.32 or urgent
            sprint = distance > 1.28 and stamina > (0.055 if critical else 0.22)
        elif i == keeper:
            sprint = threatening and distance > 0.74 and stamina > 0.035
        else:
            recovery = backing and tx < px - 2.5
            sprint = ((distance > 3.0 and recovery and stamina > 0.17)
                      or (distance > 7.0 and stamina > 0.70)
                      or (urgent and distance > 4.2 and stamina > 0.48))

        kick = i == kicker
        tackle = False
        if (enemy_near >= 0 and bz < 1.38 and enemy_distance < 1.15
                and enemy_distance <= own_distance + 0.25 and not kick and not dive
                and player["tackle_cd"] <= 0.0 and player["stun_timer"] <= 0.0):
            opponent = opponents[enemy_near]
            separation = math.hypot(opponent["x"] - px, opponent["y"] - py)
            tackle = separation < 1.14 and (i == primary or i == cover or bx < -3.0)
        actions.append({
            "move_x": mx / norm,
            "move_y": my / norm,
            "sprint": sprint,
            "kick": kick,
            "kick_power": power if kick else 0.0,
            "kick_azimuth": azimuth if kick else 0.0,
            "kick_elevation": elevation if kick else 0.0,
            "kick_spin": kick_spin if kick else 0.0,
            "tackle": tackle,
            "dive": dive,
            "dive_y": dive_y,
        })
    return actions
