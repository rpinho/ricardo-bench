import math


def decide(obs):
    players = obs["teammates"]
    if not players:
        return []

    opponents = obs["opponents"]
    pitch = obs["pitch"]
    length = pitch["half_length"]
    width = pitch["half_width"]
    mouth = 0.5 * pitch["goal_width"]
    bar = pitch["goal_height"]
    duel = obs["mode"] == "1v1"
    dt = obs["dt"]
    ball = obs["ball"]
    bx, by, bz = ball["x"], ball["y"], ball["z"]
    vx, vy, vz = ball["vx"], ball["vy"], ball["vz"]
    floor = 0.11
    angle_limit = 46.0 * math.pi / 180.0

    def clamp(value, low, high):
        if value < low:
            return low
        if value > high:
            return high
        return value

    def pace(player):
        return 7.4 if player["stamina"] > 0.075 else 4.9

    def arrival(player, x, y, speed, reach):
        dx = x - player["x"]
        dy = y - player["y"]
        distance = math.hypot(dx, dy)
        delay = clamp(player["stun_timer"], 0.0, 2.0)
        if distance <= reach:
            return delay
        along = clamp((dx * player["vx"] + dy * player["vy"]) / distance,
                      -speed, speed)
        across = math.fabs(dx * player["vy"] - dy * player["vx"]) / distance
        acceleration = 24.0
        remaining = distance - reach
        ramp = (speed * speed - along * along) / (2.0 * acceleration)
        if remaining <= ramp:
            travel = (math.sqrt(along * along + 2.0 * acceleration * remaining)
                      - along) / acceleration
        else:
            travel = (speed - along) / acceleration + (remaining - ramp) / speed
        return delay + travel + 0.011 * across

    samples = [(0.0, bx, by, bz)]
    own_crossing = None
    t = 0.0
    x, y, z = bx, by, bz
    ux, uy, uz = vx, vy, vz
    spin = ball["spin"]
    step = 2.0 * dt
    while t < 2.35:
        airborne = z > floor + 0.025 or uz > 0.40
        curve = 0.0075 * spin if airborne else 0.0014 * spin
        damping = 1.0 - step * (0.075 if airborne else 0.66)
        nu = (ux - curve * uy * step) * damping
        nv = (uy + curve * ux * step) * damping
        nx = x + 0.5 * (ux + nu) * step
        ny = y + 0.5 * (uy + nv) * step
        nz = z + uz * step - 4.905 * step * step
        uz -= 9.81 * step
        ux, uy = nu, nv
        spin *= 1.0 - 0.65 * step
        if nz < floor:
            nz = floor
            uz = -0.43 * uz if uz < -1.15 else 0.0
            if uz > 0.0:
                ux *= 0.94
                uy *= 0.94
        if ny > width - floor:
            ny = 2.0 * (width - floor) - ny
            uy = -0.72 * uy
        elif ny < -width + floor:
            ny = 2.0 * (-width + floor) - ny
            uy = -0.72 * uy
        if nx < -length or nx > length:
            line = -length if nx < -length else length
            fraction = clamp((line - x) / (nx - x), 0.0, 1.0)
            cy = y + fraction * (ny - y)
            cz = z + fraction * (nz - z)
            if math.fabs(cy) < mouth + 0.03 and cz < bar + 0.03:
                crossing = (t + fraction * step, line, cy, cz)
                samples.append(crossing)
                if line < 0.0:
                    own_crossing = crossing
                break
            nx = 2.0 * line - nx
            ux *= -0.67
        t += step
        x, y, z = nx, ny, nz
        samples.append((t, x, y, z))

    def intercept(player, speed):
        best = (99.0, bx, by, bz)
        best_cost = 99.0
        for tm, x, y, z in samples:
            if z > 1.31:
                continue
            ready = arrival(player, x, y, speed, 0.79)
            if player["kick_cd"] - 0.025 > ready:
                ready = player["kick_cd"] - 0.025
            if ready <= tm + 0.036:
                return (tm, x, y, z)
            cost = ready + 1.35 * (ready - tm)
            if cost < best_cost:
                best_cost = cost
                best = (ready, x, y, z)
        return best

    nearest = None
    nearest_dist = 99.0
    rival_play = (99.0, bx, by, bz)
    for rival in opponents:
        distance = math.hypot(bx - rival["x"], by - rival["y"])
        if distance < nearest_dist:
            nearest_dist, nearest = distance, rival
        play = intercept(rival, pace(rival))
        if play[0] < rival_play[0]:
            rival_play = play

    presser = None
    press_cost = 99.0
    kicker = None
    kick_distance = 99.0
    plays = []
    for player in players:
        play = intercept(player, pace(player))
        plays.append(play)
        cost = play[0]
        if player["role"] == "GK" and bx > -length + 4.5:
            cost += 1.8
        if cost < press_cost:
            press_cost, presser = cost, player

        # Request contact on either side of the engine's movement update.
        dx, dy = bx - player["x"], by - player["y"]
        now = math.hypot(dx, dy)
        soon = math.hypot(dx + (vx - player["vx"]) * dt,
                          dy + (vy - player["vy"]) * dt)
        low_soon = bz + vz * dt - 4.905 * dt * dt <= 1.35
        eligible = ((now <= 0.921 and bz <= 1.35)
                    or (soon <= 0.905 and low_soon))
        if (eligible and player["kick_cd"] <= dt
                and player["stun_timer"] <= dt):
            contact = now if now < soon else soon
            if contact < kick_distance:
                kick_distance, kicker = contact, player

    def lane_margin(dx, dy, flight, lift, bend, start_x, start_y):
        distance = math.hypot(dx, dy)
        if distance < 0.08:
            return -3.0
        across_x, across_y = -dy / distance, dx / distance
        result = 2.0
        for rival in opponents:
            rx = rival["x"] - start_x
            ry = rival["y"] - start_y
            center = (rx * dx + ry * dy) / (distance * distance)
            if center < -0.08 and rx * rx + ry * ry > 1.8:
                continue
            goalie = rival["role"] == "GK" and rival["x"] > length - 2.1
            speed = pace(rival)
            for offset in (-0.11, 0.0, 0.13, 0.26):
                f = clamp(center + offset, clamp(0.038 / flight, 0.045, 0.43), 1.0)
                tm = f * flight
                height = bz + lift * tm - 4.905 * tm * tm
                if height > (2.14 if goalie else 1.66):
                    continue
                drift = clamp(tm, 0.0, 0.18)
                off = bend * f * (f - 1.0)
                sx = f * dx + off * across_x - rx - drift * rival["vx"]
                sy = f * dy + off * across_y - ry - drift * rival["vy"]
                ready = clamp(tm - 0.15 - rival["stun_timer"], 0.0, 2.0)
                reach = 0.61 + 0.82 * speed * ready
                if height > 1.23 and not goalie:
                    reach *= 0.71
                if goalie and tm > 0.10:
                    reach += 0.39
                margin = math.hypot(sx, sy) - reach
                if margin < result:
                    result = margin
        return result

    def choose_kick(player):
        start_x = bx + 0.45 * dt * vx
        start_y = by + 0.45 * dt * vy
        dx = clamp(length + 0.13 - start_x, 0.16, 2.0 * length + 0.5)
        best_score = -99.0
        best = (1.0, math.atan2(-start_y, dx), 0.0, 0.0)
        for target in (0.0, -0.46, 0.46, -0.75, 0.75, -0.23, 0.23):
            dy = mouth * target - start_y
            distance = math.hypot(dx, dy)
            base_time = distance / 22.0
            drag = 1.0 + 0.05 * base_time
            drop = 4.905 * (base_time * drag) ** 2
            heading = math.atan2(dy, dx)
            for goal_z in (0.0, 0.60, bar * 0.60, bar - 0.34):
                elevation = 0.0
                if goal_z > 0.0:
                    delta = goal_z - bz + drop
                    discriminant = distance * distance - 4.0 * drop * delta
                    if delta <= 0.0 or discriminant <= 0.0:
                        continue
                    slope = 2.0 * delta / (distance + math.sqrt(discriminant))
                    elevation = math.atan(slope) / angle_limit
                    if elevation > 1.0:
                        continue
                angle = angle_limit * elevation
                flight = base_time * drag / math.cos(angle)
                lift = 22.0 * math.sin(angle)
                z_at_goal = bz + flight * lift - 4.905 * flight * flight
                if z_at_goal > bar - 0.20:
                    continue

                spins = (0.0,)
                if opponents and distance > 6.0 and goal_z > 0.0:
                    spins = (0.0, -0.36, 0.36)
                for shot_spin in spins:
                    air_fraction = 1.0
                    if goal_z < 0.9:
                        air_fraction = 0.77
                    bend = 0.095 * shot_spin * distance * flight * air_fraction
                    error = 0.38 * math.fabs(bend)
                    if math.fabs(target * mouth) + error > mouth - 0.20:
                        continue
                    margin = lane_margin(dx, dy, flight, lift, bend, start_x, start_y)
                    score = (0.57 + 1.58 * clamp(margin, -3.0, 1.9)
                             - 0.46 * flight - 0.32 * elevation
                             - 0.23 * math.fabs(target) - 0.63 * error)
                    if score > best_score:
                        best_score = score
                        best = (1.0, heading - math.atan2(bend, distance),
                                elevation, shot_spin)

        if bz < 0.70 and bx > -length + 4.0:
            # A touch into space is useful when we can reach it first.
            for heading in (0.0, -0.52, 0.52, -1.02, 1.02, -1.46, 1.46):
                dx = 3.35 * math.cos(heading)
                dy = 3.35 * math.sin(heading)
                tx, ty = start_x + dx, start_y + dy
                if tx > length - 0.55 or math.fabs(ty) > width - 0.65:
                    continue
                ours = arrival(player, tx, ty, pace(player), 0.76)
                theirs = 3.0
                for rival in opponents:
                    ready = arrival(rival, tx, ty, pace(rival), 0.79)
                    if ready < theirs:
                        theirs = ready
                margin = lane_margin(dx, dy, 0.61, 0.0, 0.0, start_x, start_y)
                score = (-0.90 + 2.5 * clamp(theirs - ours, -1.0, 0.65)
                         + 0.13 * dx + 0.75 * clamp(margin, -2.0, 0.55))
                if nearest_dist < 1.3:
                    score -= 0.35
                if score > best_score:
                    best_score = score
                    best = (0.265, heading, 0.0, 0.0)

        if not duel and bz < 0.95:
            for mate in players:
                if mate is player or mate["role"] == "GK":
                    continue
                dx = mate["x"] + 0.22 * mate["vx"] - start_x
                dy = mate["y"] + 0.22 * mate["vy"] - start_y
                distance = math.hypot(dx, dy)
                if distance < 2.4 or distance > 15.0:
                    continue
                flight = clamp(distance / 13.0, 0.27, 1.1)
                margin = lane_margin(dx, dy, flight, 0.0, 0.0, start_x, start_y)
                score = -0.72 + 1.23 * clamp(margin, -3.0, 1.55) + 0.085 * dx
                if score > best_score:
                    best_score = score
                    power = clamp((distance / flight + 0.12 * distance) / 22.0,
                                  0.30, 0.80)
                    best = (power, math.atan2(dy, dx), 0.0, 0.0)

        if bx < -0.31 * length:
            for side in (-1.0, 1.0):
                dy = clamp(0.69 * width * side - start_y, -7.5, 7.5)
                dx = 7.3
                distance = math.hypot(dx, dy)
                for elevation in (0.16, 0.44, 0.75):
                    angle = angle_limit * elevation
                    flight = distance / (22.0 * math.cos(angle))
                    margin = lane_margin(dx, dy, flight, 22.0 * math.sin(angle),
                                         0.0, start_x, start_y)
                    score = -1.12 + 1.14 * clamp(margin, -2.9, 1.5) - 0.16 * elevation
                    if score > best_score:
                        best_score = score
                        best = (1.0, math.atan2(dy, dx), elevation, 0.0)
        return best

    output = []
    index = 0
    left = obs["duration_s"] - obs["time_s"]
    trailing = obs["score"]["self"] < obs["score"]["opponent"]
    for player in players:
        play = plays[index]
        px, py = player["x"], player["y"]
        role = player["role"]
        keeper = not duel and role == "GK"
        active = player is presser or player is kicker
        dive = False
        dive_y = 0.0
        tackle = False
        urgent = False
        tx, ty = play[1], play[2]

        if own_crossing and (duel or keeper):
            gt, gx, gy, gz = own_crossing
            reachable = (play[0] < gt - 0.035
                         and arrival(player, tx, ty, pace(player), 0.84) <= gt)
            if not reachable or keeper:
                tx = -length + (0.54 if keeper else 0.33)
                ty = gy
            urgent = True
            if keeper and gz <= 2.15 and gt < 0.33:
                offset = gy - (py + 0.09 * player["vy"])
                if math.fabs(px - gx) < 1.55 and 0.22 < math.fabs(offset) < 2.45:
                    dive = True
                    dive_y = clamp(offset / 0.85, -1.0, 1.0)

        elif keeper:
            if active and bx < -length + 4.1 and play[0] < rival_play[0] + 0.12:
                urgent = True
            else:
                tx = -length + 0.64 + clamp(0.12 * (bx + length), 0.0, 1.15)
                ty = clamp(0.32 * by, -0.83 * mouth, 0.83 * mouth)

        elif active:
            wins_race = play[0] <= rival_play[0] + 0.14
            if (not wins_race and rival_play[0] < 0.78 and player is not kicker
                    and math.hypot(bx - px, by - py) > 0.87):
                contact_x, contact_y = rival_play[1], rival_play[2]
                gx, gy = contact_x + length, contact_y
                distance = clamp(math.hypot(gx, gy), 0.35, 3.0 * length)
                gap = clamp(0.65 + 1.07 * (play[0] - rival_play[0]), 0.70, 1.43)
                if contact_x < -0.56 * length or (trailing and left < 12.0):
                    gap *= 0.75
                tx = contact_x - gap * gx / distance
                ty = contact_y - gap * gy / distance
                if px < tx + 0.23 and math.fabs(py - ty) < 0.73:
                    tx = contact_x - 0.20 * gx / distance
                    ty = contact_y - 0.20 * gy / distance
                elif px > contact_x + 0.20 and math.fabs(py - contact_y) < 0.85:
                    side = 1.0 if py >= contact_y else -1.0
                    if math.fabs(contact_y + 1.05 * side) > width - 0.38:
                        side = -side
                    ty = contact_y + 1.07 * side
            urgent = (rival_play[0] < play[0] + 0.60 or bx < -0.42 * length
                      or (trailing and left < 15.0))

        else:
            side = 1.0 if index % 2 == 0 else -1.0
            if role == "DEF":
                tx = clamp(bx - 5.0, -length + 2.0, 1.0)
                ty = 0.29 * by + side * 0.30 * width
            elif role == "FWD":
                tx = clamp(bx + 4.0, -0.22 * length, length - 2.1)
                ty = 0.30 * by - side * 0.37 * width
            else:
                tx = clamp(bx - 1.7, -0.63 * length, length - 3.0)
                ty = 0.35 * by + side * 0.44 * width
            urgent = bx < -0.48 * length and role == "DEF"

        if nearest is not None and active and player is not kicker and not dive:
            ex, ey = nearest["x"] - px, nearest["y"] - py
            separation = math.hypot(ex, ey)
            next_separation = math.hypot(ex + dt * (nearest["vx"] - player["vx"]),
                                         ey + dt * (nearest["vy"] - player["vy"]))
            if (player["tackle_cd"] <= 0.0 and player["stun_timer"] <= 0.0
                    and (separation <= 1.13 or next_separation <= 1.09)
                    and nearest_dist < 1.85 and nearest["stun_timer"] < 0.09):
                tackle = True
                tx, ty = nearest["x"] + 0.09 * nearest["vx"], nearest["y"] + 0.09 * nearest["vy"]

        kick = player is kicker
        power, azimuth, elevation, shot_spin = 0.0, 0.0, 0.0, 0.0
        if kick:
            power, azimuth, elevation, shot_spin = choose_kick(player)
            if power < 0.39:
                tx = bx + 2.1 * math.cos(azimuth)
                ty = by + 2.1 * math.sin(azimuth)

        tx = clamp(tx, -length + 0.23, length - 0.22)
        ty = clamp(ty, -width + 0.22, width - 0.22)
        distance = math.hypot(tx - px, ty - py)
        reserve = 0.065 if urgent else 0.35
        sprint = (player["stamina"] > reserve and distance > 0.90
                  and (urgent or distance > 3.1 or (kick and power < 0.39)))
        speed = 7.4 if sprint else 4.9
        braking = 0.082 if distance < 2.2 else 0.025
        if tackle:
            braking = 0.0
        dx = tx - px - braking * player["vx"]
        dy = ty - py - braking * player["vy"]
        scale = clamp(math.hypot(dx, dy), speed / 7.4, 100.0)
        output.append({
            "move_x": clamp(dx / scale, -1.0, 1.0),
            "move_y": clamp(dy / scale, -1.0, 1.0),
            "sprint": sprint,
            "kick": kick,
            "kick_power": power,
            "kick_azimuth": azimuth,
            "kick_elevation": elevation,
            "kick_spin": shot_spin,
            "tackle": tackle,
            "dive": dive,
            "dive_y": dive_y,
        })
        index += 1
    return output
