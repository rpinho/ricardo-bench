"""Broadcast-quality 3D Blueprint Arena renderer for SOCCER-BENCH v1.

Signature Blueprint Scientific Bench aesthetic:
- Deep blueprint navy background (#0B1220) with architectural CAD grid
- Perspective 3D camera projection of the 3D pitch & 3D goal nets
- Articulated 3D wireframe humanoid robots (cyan vs. amber) with floating lab badges
- 3D ball with ground shadow, height drop-line, and glowing Magnus spin curve trail
- Crisp scoreboard HUD, live telemetry strip, event banners, and subtle @rpinho_sci watermark
"""

from __future__ import annotations

import math
import os
import subprocess
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .physics import BALL_RADIUS, MatchConfig, MatchResult


# Signature Blueprint Palette
BG_NAVY = (11, 18, 32)          # #0B1220
PITCH_DARK = (14, 24, 42)       # #0E182A
PITCH_BAND = (17, 29, 50)       # #111D32
GRID_MINOR = (22, 39, 66)       # #162742
GRID_MAJOR = (32, 58, 94)       # #203A5E
CYAN_LINE = (56, 189, 248)      # #38BDF8
CYAN_GLOW = (14, 165, 233)      # #0EA5E9
CYAN_CORE = (224, 242, 254)     # #E0F2FE
AMBER_LINE = (245, 158, 11)     # #F59E0B
AMBER_GLOW = (217, 119, 6)      # #D97706
AMBER_CORE = (254, 243, 199)    # #FEF3C7
SPIN_MAGENTA = (244, 114, 182)  # #F472B6
WHITE_CRISP = (241, 245, 249)   # #F1F5F9
MUTED_TEXT = (148, 163, 184)    # #94A3B8
HUD_BG = (9, 15, 27, 224)
HUD_BORDER = (56, 189, 248, 145)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates: List[str] = []
    if mono:
        candidates = [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/Library/Fonts/JetBrainsMono-Regular.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Avenir Next.ttc",
            "/System/Library/Fonts/SFCompact.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Avenir.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    for path in candidates:
        if os.path.exists(path):
            try:
                index = 1 if (bold and path.endswith("HelveticaNeue.ttc")) else 0
                return ImageFont.truetype(path, size=size, index=index)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


class PerspectiveCamera:
    """Right-handed 3D perspective camera with Z-up world coordinates."""

    def __init__(self, width: int, height: int, fov_y_deg: float = 38.0) -> None:
        self.width = width
        self.height = height
        self.cx = width * 0.5
        self.cy = height * 0.52
        self.fy = (height * 0.5) / math.tan(math.radians(fov_y_deg * 0.5))
        self.fx = self.fy
        self.eye = np.array([0.0, -28.0, 20.0], dtype=np.float64)
        self.right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.forward = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def look_at(self, eye: Tuple[float, float, float], target: Tuple[float, float, float]) -> None:
        self.eye = np.array(eye, dtype=np.float64)
        tgt = np.array(target, dtype=np.float64)
        fwd = tgt - self.eye
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(right, fwd)
        self.forward = fwd
        self.right = right
        self.up = up

    def project(self, x: float, y: float, z: float) -> Optional[Tuple[float, float, float]]:
        dx = x - self.eye[0]
        dy = y - self.eye[1]
        dz = z - self.eye[2]
        cz = dx * self.forward[0] + dy * self.forward[1] + dz * self.forward[2]
        if cz <= 0.4:
            return None
        cx = dx * self.right[0] + dy * self.right[1] + dz * self.right[2]
        cy = dx * self.up[0] + dy * self.up[1] + dz * self.up[2]
        u = self.cx + (cx / cz) * self.fx
        v = self.cy - (cy / cz) * self.fy
        return (u, v, cz)


def _short_tag(name: str) -> str:
    clean = name.replace("Bot", "").replace("Passer", "").replace("Chaser", "").strip()
    if not clean:
        clean = name
    return clean[:6].upper()


class BlueprintArenaRenderer:
    """Renders SOCCER-BENCH frames in the signature 3D Blueprint Scientific Bench style."""

    def __init__(
        self,
        config: MatchConfig,
        home_name: str = "TacticalPasserBot",
        away_name: str = "BeehiveChaserBot",
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.config = config
        self.home_name = home_name
        self.away_name = away_name
        self.home_tag = _short_tag(home_name)
        self.away_tag = _short_tag(away_name)
        self.width = width
        self.height = height
        self.cam = PerspectiveCamera(width, height, fov_y_deg=37.0)

        self.smooth_bx = 0.0
        self.smooth_by = 0.0
        self.ball_trail: Deque[Tuple[float, float, float, float]] = deque(maxlen=18)

        # Fonts
        self.f_score = _load_font(28, bold=True, mono=True)
        self.f_team = _load_font(16, bold=True, mono=False)
        self.f_clock = _load_font(18, bold=True, mono=True)
        self.f_badge = _load_font(11, bold=True, mono=True)
        self.f_hud = _load_font(13, bold=False, mono=True)
        self.f_hud_bold = _load_font(13, bold=True, mono=True)
        self.f_banner = _load_font(24, bold=True, mono=True)
        self.f_ruler = _load_font(11, bold=False, mono=True)
        self.f_watermark = _load_font(14, bold=False, mono=True)

        # Pre-render static radial vignette backdrop
        self._backdrop = self._build_backdrop()

    def _build_backdrop(self) -> Image.Image:
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        nx = (xx - self.width * 0.5) / (self.width * 0.55)
        ny = (yy - self.height * 0.52) / (self.height * 0.6)
        r2 = np.clip(nx * nx + ny * ny, 0.0, 1.5)
        # Subtle radial lift at arena center
        lift = np.clip(1.0 - r2 * 0.45, 0.55, 1.0)
        arr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        arr[:, :, 0] = np.clip(BG_NAVY[0] * lift + 4 * lift, 0, 255).astype(np.uint8)
        arr[:, :, 1] = np.clip(BG_NAVY[1] * lift + 8 * lift, 0, 255).astype(np.uint8)
        arr[:, :, 2] = np.clip(BG_NAVY[2] * lift + 14 * lift, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    def _update_camera(self, bx: float, by: float) -> None:
        self.smooth_bx += (bx - self.smooth_bx) * 0.14
        self.smooth_by += (by - self.smooth_by) * 0.14
        if self.config.mode == "5v5":
            eye = (self.smooth_bx * 0.32, -31.5, 22.0)
            tgt = (self.smooth_bx * 0.42, self.smooth_by * 0.18 - 1.0, 0.3)
        else:
            eye = (self.smooth_bx * 0.30, -21.0, 15.2)
            tgt = (self.smooth_bx * 0.40, self.smooth_by * 0.18 - 0.6, 0.3)
        self.cam.look_at(eye, tgt)

    def _draw_3d_line(
        self,
        draw: ImageDraw.ImageDraw,
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        color: Tuple[int, ...],
        width: int = 2,
    ) -> None:
        q0 = self.cam.project(*p0)
        q1 = self.cam.project(*p1)
        if q0 is None or q1 is None:
            return
        draw.line([(q0[0], q0[1]), (q1[0], q1[1])], fill=color, width=width)

    def _draw_3d_poly(
        self,
        draw: ImageDraw.ImageDraw,
        pts3d: List[Tuple[float, float, float]],
        fill: Optional[Tuple[int, ...]] = None,
        outline: Optional[Tuple[int, ...]] = None,
    ) -> None:
        pts2d = []
        for p in pts3d:
            q = self.cam.project(*p)
            if q is None:
                return
            pts2d.append((q[0], q[1]))
        draw.polygon(pts2d, fill=fill, outline=outline)

    def _draw_pitch(self, base: Image.Image, glow_draw: ImageDraw.ImageDraw) -> None:
        draw = ImageDraw.Draw(base, "RGBA")
        hl = self.config.half_length
        hw = self.config.half_width

        # Extended architectural blueprint floor grid
        grid_x = int(hl) + 12
        grid_y = int(hw) + 10
        step = 2
        for x in range(-grid_x, grid_x + 1, step):
            col = GRID_MAJOR if (x % 10 == 0) else GRID_MINOR
            self._draw_3d_line(draw, (float(x), float(-grid_y), 0.0), (float(x), float(grid_y), 0.0), col, width=1)
        for y in range(-grid_y, grid_y + 1, step):
            col = GRID_MAJOR if (y % 6 == 0) else GRID_MINOR
            self._draw_3d_line(draw, (float(-grid_x), float(y), 0.0), (float(grid_x), float(y), 0.0), col, width=1)

        # Pitch turf bands (subtle CAD stripes)
        n_bands = 10 if self.config.mode == "5v5" else 6
        bw = (2.0 * hl) / n_bands
        for i in range(n_bands):
            x0 = -hl + i * bw
            x1 = x0 + bw
            col = PITCH_BAND if (i % 2 == 0) else PITCH_DARK
            self._draw_3d_poly(
                draw,
                [(x0, -hw, 0.0), (x1, -hw, 0.0), (x1, hw, 0.0), (x0, hw, 0.0)],
                fill=col + (225,),
            )

        # Faint internal 4m blueprint grid over pitch
        for x in range(-int(hl), int(hl) + 1, 4):
            self._draw_3d_line(draw, (float(x), -hw, 0.01), (float(x), hw, 0.01), (26, 48, 78, 120), width=1)
        for y in range(-int(hw), int(hw) + 1, 4):
            self._draw_3d_line(draw, (-hl, float(y), 0.01), (hl, float(y), 0.01), (26, 48, 78, 120), width=1)

        # Glowing tactical cyan pitch lines (drawn both on glow layer & crisp layer)
        def pitch_line(a: Tuple[float, float, float], b: Tuple[float, float, float], w: int = 2) -> None:
            self._draw_3d_line(glow_draw, a, b, CYAN_GLOW + (155,), width=w + 3)
            self._draw_3d_line(draw, a, b, CYAN_LINE + (235,), width=w)

        # Outer touchlines & endlines
        pitch_line((-hl, -hw, 0.02), (hl, -hw, 0.02), 2)
        pitch_line((-hl, hw, 0.02), (hl, hw, 0.02), 2)
        pitch_line((-hl, -hw, 0.02), (-hl, hw, 0.02), 2)
        pitch_line((hl, -hw, 0.02), (hl, hw, 0.02), 2)
        # Halfway line
        pitch_line((0.0, -hw, 0.02), (0.0, hw, 0.02), 2)

        # Center circle
        r_c = 4.2 if self.config.mode == "5v5" else 2.8
        segs = 36
        for k in range(segs):
            a0 = 2.0 * math.pi * k / segs
            a1 = 2.0 * math.pi * (k + 1) / segs
            pitch_line(
                (r_c * math.cos(a0), r_c * math.sin(a0), 0.02),
                (r_c * math.cos(a1), r_c * math.sin(a1), 0.02),
                2,
            )

        # Penalty boxes & 6-yard boxes
        pen_d = 6.2 if self.config.mode == "5v5" else 4.0
        pen_w = 5.8 if self.config.mode == "5v5" else 3.8
        six_d = 2.4 if self.config.mode == "5v5" else 1.6
        six_w = 3.0 if self.config.mode == "5v5" else 2.1
        for sign in (-1.0, 1.0):
            gx = sign * hl
            px = gx - sign * pen_d
            sx = gx - sign * six_d
            pitch_line((gx, -pen_w, 0.02), (px, -pen_w, 0.02), 2)
            pitch_line((px, -pen_w, 0.02), (px, pen_w, 0.02), 2)
            pitch_line((px, pen_w, 0.02), (gx, pen_w, 0.02), 2)
            pitch_line((gx, -six_w, 0.02), (sx, -six_w, 0.02), 1)
            pitch_line((sx, -six_w, 0.02), (sx, six_w, 0.02), 1)
            pitch_line((sx, six_w, 0.02), (gx, six_w, 0.02), 1)

        # Blueprint meter scale ticks along near touchline (y = -hw - 1.0)
        tick_step = 10 if self.config.mode == "5v5" else 6
        for xm in range(-int(hl), int(hl) + 1, tick_step):
            self._draw_3d_line(draw, (float(xm), -hw - 0.15, 0.02), (float(xm), -hw - 0.65, 0.02), CYAN_LINE + (160,), 1)
            q = self.cam.project(float(xm), -hw - 1.25, 0.02)
            if q is not None:
                lbl = f"{xm:+d}m" if xm != 0 else "0m"
                draw.text((q[0] - 12, q[1] - 6), lbl, fill=(100, 155, 200, 190), font=self.f_ruler)

    def _draw_goal(
        self,
        draw: ImageDraw.ImageDraw,
        glow_draw: ImageDraw.ImageDraw,
        side: int,
        highlight: bool = False,
    ) -> None:
        """Draw 3D goal frame & wireframe net (`side = -1` left/Home goal, `+1` right/Away goal)."""
        hl = self.config.half_length
        hgw = self.config.half_goal_width
        gh = self.config.goal_height
        gd = self.config.goal_depth

        gx = side * hl
        bx = side * (hl + gd)
        accent = CYAN_LINE if side < 0 else AMBER_LINE
        if highlight:
            accent = (250, 204, 21)

        net_col = accent + (95 if not highlight else 180,)
        # Translucent net fill on back & roof
        self._draw_3d_poly(
            draw,
            [(bx, -hgw, 0.0), (bx, hgw, 0.0), (bx, hgw, gh), (bx, -hgw, gh)],
            fill=accent + (26 if not highlight else 75,),
        )

        # Net mesh lines (back, roof, sides)
        for k in range(1, 6):
            frac = k / 6.0
            y = -hgw + frac * (2.0 * hgw)
            self._draw_3d_line(draw, (bx, y, 0.0), (bx, y, gh), net_col, 1)
            self._draw_3d_line(draw, (gx, y, gh), (bx, y, gh), net_col, 1)
        for k in range(1, 4):
            z = (k / 4.0) * gh
            self._draw_3d_line(draw, (bx, -hgw, z), (bx, hgw, z), net_col, 1)
            self._draw_3d_line(draw, (gx, -hgw, z), (bx, -hgw, z), net_col, 1)
            self._draw_3d_line(draw, (gx, hgw, z), (bx, hgw, z), net_col, 1)

        # Back stanchions
        self._draw_3d_line(draw, (bx, -hgw, 0.0), (bx, -hgw, gh), accent + (180,), 2)
        self._draw_3d_line(draw, (bx, hgw, 0.0), (bx, hgw, gh), accent + (180,), 2)
        self._draw_3d_line(draw, (bx, -hgw, gh), (bx, hgw, gh), accent + (180,), 2)
        self._draw_3d_line(draw, (gx, -hgw, gh), (bx, -hgw, gh), accent + (180,), 2)
        self._draw_3d_line(draw, (gx, hgw, gh), (bx, hgw, gh), accent + (180,), 2)

        # Front posts & crossbar (bright glowing white/accent)
        for p0, p1 in [
            ((gx, -hgw, 0.0), (gx, -hgw, gh)),
            ((gx, hgw, 0.0), (gx, hgw, gh)),
            ((gx, -hgw, gh), (gx, hgw, gh)),
        ]:
            self._draw_3d_line(glow_draw, p0, p1, accent + (210,), 6)
            self._draw_3d_line(draw, p0, p1, WHITE_CRISP + (255,), 3)

    def _draw_robot(
        self,
        draw: ImageDraw.ImageDraw,
        glow_draw: ImageDraw.ImageDraw,
        p: Dict[str, Any],
    ) -> None:
        """Render an articulated 3D wireframe humanoid robot (Optimus blueprint aesthetic)."""
        px, py = p["x"], p["y"]
        team = p["team"]
        role = p["role"]
        facing = p["facing"]
        speed = math.hypot(p["vx"], p["vy"])
        phase = p["anim_phase"]
        diving = p["dive_timer"] > 0.0
        kicking = p["kick_cd"] > 0.14
        stamina = p["stamina"]

        primary = CYAN_LINE if team == 0 else AMBER_LINE
        core = CYAN_CORE if team == 0 else AMBER_CORE
        tag = self.home_tag if team == 0 else self.away_tag

        # Ground contact ring + stamina arc
        ring_r = 0.56
        ring_pts = []
        for k in range(16):
            a = 2.0 * math.pi * k / 16
            q = self.cam.project(px + ring_r * math.cos(a), py + ring_r * math.sin(a), 0.03)
            if q is not None:
                ring_pts.append((q[0], q[1]))
        if len(ring_pts) >= 4:
            draw.polygon(ring_pts, fill=primary + (28,), outline=primary + (140,))

        # Local -> World transform for articulated 3D skeleton
        cf, sf = math.cos(facing), math.sin(facing)
        # Forward vector = (cf, sf, 0), Left vector = (-sf, cf, 0)
        def to_world(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
            if diving:
                # Rotate torso horizontally along dive_dir_y
                d_sign = 1.0 if p.get("dive_dir_y", 1.0) >= 0 else -1.0
                # Lay robot out horizontally at z=0.65m
                return (px + lx * 0.4, py + d_sign * (lz - 0.85) * 0.95, 0.58 + ly * 0.5)
            wx = px + lx * cf - ly * sf
            wy = py + lx * sf + ly * cf
            return (wx, wy, lz)

        stride = min(1.0, speed / 6.5) * 0.42
        leg_swing = math.sin(phase) * stride
        arm_swing = -math.sin(phase) * stride * 0.85
        bob = abs(math.cos(phase)) * 0.07 * (stride / 0.42 if stride > 0 else 0.0)

        # Articulated joint positions in local robot frame (height ~1.78m)
        hip_l = to_world(0.0, 0.14, 0.92 + bob)
        hip_r = to_world(0.0, -0.14, 0.92 + bob)
        pelvis = to_world(0.0, 0.0, 0.94 + bob)
        chest = to_world(0.04, 0.0, 1.44 + bob)
        sh_l = to_world(0.04, 0.24, 1.44 + bob)
        sh_r = to_world(0.04, -0.24, 1.44 + bob)
        head = to_world(0.06, 0.0, 1.72 + bob)

        # Legs
        knee_l = to_world(leg_swing * 0.65 + 0.06, 0.15, 0.48 + bob * 0.5)
        foot_l = to_world(leg_swing, 0.15, 0.04 + max(0.0, leg_swing * 0.25))
        if kicking:
            knee_r = to_world(0.42, -0.15, 0.56 + bob * 0.5)
            foot_r = to_world(0.74, -0.14, 0.34)
        else:
            knee_r = to_world(-leg_swing * 0.65 + 0.06, -0.15, 0.48 + bob * 0.5)
            foot_r = to_world(-leg_swing, -0.15, 0.04 + max(0.0, -leg_swing * 0.25))

        # Arms
        if diving:
            elb_l = to_world(0.08, 0.22, 1.65)
            hand_l = to_world(0.10, 0.18, 2.02)
            elb_r = to_world(0.08, -0.22, 1.65)
            hand_r = to_world(0.10, -0.18, 2.02)
        else:
            elb_l = to_world(arm_swing * 0.6, 0.29, 1.16 + bob)
            hand_l = to_world(arm_swing + 0.08, 0.26, 0.94 + bob)
            elb_r = to_world(-arm_swing * 0.6, -0.29, 1.16 + bob)
            hand_r = to_world(-arm_swing + 0.08, -0.26, 0.94 + bob)

        # Draw torso wireframe quad
        self._draw_3d_poly(draw, [hip_l, hip_r, sh_r, sh_l], fill=primary + (72,), outline=primary + (235,))

        # Draw glowing skeleton limbs
        limbs = [
            (hip_l, knee_l), (knee_l, foot_l),
            (hip_r, knee_r), (knee_r, foot_r),
            (pelvis, chest), (sh_l, sh_r),
            (sh_l, elb_l), (elb_l, hand_l),
            (sh_r, elb_r), (elb_r, hand_r),
            (chest, head),
        ]
        for a, b in limbs:
            self._draw_3d_line(glow_draw, a, b, primary + (175,), 4)
            self._draw_3d_line(draw, a, b, core + (250,), 2)

        # Head visor sphere
        qh = self.cam.project(*head)
        if qh is not None:
            r_head = max(3.5, 170.0 / qh[2])
            draw.ellipse(
                [qh[0] - r_head, qh[1] - r_head, qh[0] + r_head, qh[1] + r_head],
                fill=BG_NAVY + (235,),
                outline=core + (255,),
                width=2,
            )
            # Visor horizontal glow slit
            draw.line(
                [(qh[0] - r_head * 0.65, qh[1]), (qh[0] + r_head * 0.65, qh[1])],
                fill=primary + (255,),
                width=2,
            )

            # Floating lab badge above robot
            badge_txt = f"{tag}·{role}" if self.config.mode == "5v5" else tag
            bx_c = qh[0]
            by_c = qh[1] - r_head - 17
            tw = len(badge_txt) * 6.8 + 10
            th = 16
            x0, y0, x1, y1 = bx_c - tw * 0.5, by_c - th * 0.5, bx_c + tw * 0.5, by_c + th * 0.5
            draw.rounded_rectangle([x0, y0, x1, y1], radius=4, fill=(9, 15, 27, 210), outline=primary + (200,), width=1)
            draw.text((x0 + 5, y0 + 2), badge_txt, fill=core + (255,), font=self.f_badge)

            # Mini stamina bar beneath badge
            bar_w = tw - 6
            draw.rectangle([x0 + 3, y1 + 2, x0 + 3 + bar_w, y1 + 4], fill=(30, 41, 59, 180))
            st_col = primary if stamina > 0.3 else (239, 68, 68)
            draw.rectangle([x0 + 3, y1 + 2, x0 + 3 + bar_w * stamina, y1 + 4], fill=st_col + (235,))

    def _draw_ball(
        self,
        draw: ImageDraw.ImageDraw,
        glow_draw: ImageDraw.ImageDraw,
        ball: Dict[str, Any],
    ) -> None:
        bx, by, bz = ball["x"], ball["y"], ball["z"]
        spin = ball["spin"]
        self.ball_trail.append((bx, by, bz, spin))

        # 1. Glowing velocity / Magnus spin trail
        pts = list(self.ball_trail)
        for i in range(1, len(pts)):
            frac = i / len(pts)
            p0 = pts[i - 1]
            p1 = pts[i]
            sp = abs(p1[3])
            base_col = SPIN_MAGENTA if sp > 5.5 else CYAN_CORE
            alpha = int(195 * frac * frac)
            w = max(1, int(4 * frac))
            self._draw_3d_line(glow_draw, (p0[0], p0[1], p0[2]), (p1[0], p1[1], p1[2]), base_col + (alpha,), w + 3)
            self._draw_3d_line(draw, (p0[0], p0[1], p0[2]), (p1[0], p1[1], p1[2]), base_col + (alpha,), w)

        # 2. Ground shadow ellipse + height drop-line
        qg = self.cam.project(bx, by, 0.02)
        qb = self.cam.project(bx, by, bz)
        if qg is not None:
            h_scale = max(0.45, 1.0 - bz * 0.16)
            srx = max(4.0, (190.0 / qg[2]) * h_scale)
            sry = srx * 0.55
            draw.ellipse(
                [qg[0] - srx, qg[1] - sry, qg[0] + srx, qg[1] + sry],
                fill=(4, 8, 16, int(175 * h_scale)),
                outline=(56, 189, 248, int(90 * h_scale)),
                width=1,
            )
            if qb is not None and bz > 0.35:
                draw.line([(qg[0], qg[1]), (qb[0], qb[1])], fill=(148, 163, 184, 115), width=1)

        # 3. 3D Ball sphere
        if qb is not None:
            r = max(4.5, (BALL_RADIUS * 1150.0) / qb[2])
            halo_col = SPIN_MAGENTA if abs(spin) > 5.5 else CYAN_LINE
            glow_draw.ellipse(
                [qb[0] - r * 1.9, qb[1] - r * 1.9, qb[0] + r * 1.9, qb[1] + r * 1.9],
                fill=halo_col + (160,),
            )
            draw.ellipse(
                [qb[0] - r, qb[1] - r, qb[0] + r, qb[1] + r],
                fill=(248, 250, 252, 255),
                outline=halo_col + (255,),
                width=2,
            )
            # Inner meridian highlight
            draw.arc(
                [qb[0] - r * 0.7, qb[1] - r * 0.7, qb[0] + r * 0.7, qb[1] + r * 0.7],
                start=20,
                end=160,
                fill=BG_NAVY + (190,),
                width=1,
            )

    def _draw_hud(
        self,
        draw: ImageDraw.ImageDraw,
        frame: Dict[str, Any],
        banner_text: Optional[str] = None,
    ) -> None:
        w, h = self.width, self.height
        score = frame["score"]
        t_s = frame["time_s"]
        mins = int(t_s) // 60
        secs = int(t_s) % 60
        clock_str = f"{mins:02d}:{secs:02d}"

        # Top-center Broadcast Scoreboard
        sb_w, sb_h = 560, 52
        sx0 = (w - sb_w) // 2
        sy0 = 16
        draw.rounded_rectangle(
            [sx0, sy0, sx0 + sb_w, sy0 + sb_h],
            radius=10,
            fill=HUD_BG,
            outline=HUD_BORDER,
            width=1,
        )
        # Mode pill on top-left
        draw.rounded_rectangle([18, 18, 198, 46], radius=7, fill=HUD_BG, outline=HUD_BORDER, width=1)
        draw.text((28, 25), f"SOCCER-BENCH · {self.config.mode.upper()}", fill=CYAN_LINE, font=self.f_hud_bold)

        # Home side (Cyan)
        draw.rectangle([sx0 + 12, sy0 + 11, sx0 + 18, sy0 + sb_h - 11], fill=CYAN_LINE)
        draw.text((sx0 + 28, sy0 + 16), self.home_name[:18], fill=CYAN_CORE, font=self.f_team)
        draw.text((sx0 + 214, sy0 + 10), f"{score[0]}", fill=CYAN_LINE, font=self.f_score)

        # Center clock
        draw.rounded_rectangle([sx0 + 246, sy0 + 10, sx0 + 314, sy0 + sb_h - 10], radius=6, fill=(18, 32, 56, 240))
        draw.text((sx0 + 253, sy0 + 16), clock_str, fill=WHITE_CRISP, font=self.f_clock)

        # Away side (Amber)
        draw.text((sx0 + 328, sy0 + 10), f"{score[1]}", fill=AMBER_LINE, font=self.f_score)
        draw.text((sx0 + 362, sy0 + 16), self.away_name[:18], fill=AMBER_CORE, font=self.f_team)
        draw.rectangle([sx0 + sb_w - 18, sy0 + 11, sx0 + sb_w - 12, sy0 + sb_h - 11], fill=AMBER_LINE)

        # Live event callout banner
        if banner_text:
            bw = max(220, len(banner_text) * 16 + 40)
            bx0 = (w - bw) // 2
            by0 = sy0 + sb_h + 10
            draw.rounded_rectangle(
                [bx0, by0, bx0 + bw, by0 + 38],
                radius=8,
                fill=(15, 28, 48, 235),
                outline=(250, 204, 21, 220),
                width=2,
            )
            draw.text((bx0 + 20, by0 + 6), banner_text, fill=(254, 240, 138), font=self.f_banner)

        # Bottom telemetry strip
        tel = frame.get("telemetry", {})
        poss = tel.get("poss", [1, 1])
        ptot = max(1, poss[0] + poss[1])
        p0 = int(round(100.0 * poss[0] / ptot))
        p1 = 100 - p0
        shots = tel.get("shots", [0, 0])
        passes = tel.get("passes", [0, 0])
        curve = tel.get("curve", [0.0, 0.0])
        saves = tel.get("saves", [0, 0])

        strip_w, strip_h = 680, 32
        tx0 = 18
        ty0 = h - strip_h - 16
        draw.rounded_rectangle(
            [tx0, ty0, tx0 + strip_w, ty0 + strip_h],
            radius=7,
            fill=HUD_BG,
            outline=(56, 189, 248, 95),
            width=1,
        )
        metrics_str = (
            f"POSS {p0}%/{p1}%   |   SHOTS {shots[0]}-{shots[1]}   |   "
            f"PASSES {passes[0]}-{passes[1]}   |   SAVES {saves[0]}-{saves[1]}   |   "
            f"MAX CURVE {curve[0]:.2f}m / {curve[1]:.2f}m"
        )
        draw.text((tx0 + 14, ty0 + 8), metrics_str, fill=MUTED_TEXT, font=self.f_hud)

        # Subtle @rpinho_sci bottom-right watermark
        wm = "@rpinho_sci"
        draw.text((w - 118, h - 28), wm, fill=(148, 163, 184, 165), font=self.f_watermark)

    def render_frame(self, frame: Dict[str, Any], banner_text: Optional[str] = None) -> Image.Image:
        ball = frame["ball"]
        self._update_camera(ball["x"], ball["y"])

        img = self._backdrop.copy()
        glow = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow, "RGBA")

        # 1. Pitch & blueprint grid
        self._draw_pitch(img, glow_draw)

        # 2. Goals
        overlay = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")
        goal_flash = bool(frame.get("goal_freeze", False))
        self._draw_goal(draw, glow_draw, side=-1, highlight=goal_flash and ball["x"] < 0)
        self._draw_goal(draw, glow_draw, side=+1, highlight=goal_flash and ball["x"] > 0)

        # 3. Depth-sorted robots + ball
        entities: List[Tuple[float, str, Any]] = []
        for p in frame["players"]:
            q = self.cam.project(p["x"], p["y"], 0.9)
            depth = q[2] if q is not None else 999.0
            entities.append((depth, "player", p))
        qb = self.cam.project(ball["x"], ball["y"], ball["z"])
        entities.append((qb[2] if qb is not None else 999.0, "ball", ball))
        # Draw farthest first (painter's algorithm)
        entities.sort(key=lambda item: item[0], reverse=True)

        for _, kind, obj in entities:
            if kind == "player":
                self._draw_robot(draw, glow_draw, obj)
            else:
                self._draw_ball(draw, glow_draw, obj)

        # Composite blurred neon blueprint glow + sharp foreground
        glow_blur = glow.filter(ImageFilter.GaussianBlur(radius=3.2))
        composed = Image.alpha_composite(img.convert("RGBA"), glow_blur)
        composed = Image.alpha_composite(composed, overlay)

        # 4. Crisp HUD & Watermark on top
        hud_draw = ImageDraw.Draw(composed, "RGBA")
        self._draw_hud(hud_draw, frame, banner_text=banner_text)
        return composed.convert("RGB")


def _active_banner_for_tick(tick: int, events: List[Dict[str, Any]]) -> Optional[str]:
    for evt in reversed(events):
        etick = evt.get("tick", -999)
        if 0 <= tick - etick <= 42:
            etype = evt.get("type")
            if etype == "goal":
                return "GOAL!"
            if etype == "own_goal":
                return "OWN GOAL!"
            if etype == "save":
                return "GK DIVE SAVE!"
            if etype == "crossbar":
                return "OFF THE CROSSBAR!"
            if etype == "shot" and abs(evt.get("spin", 0.0)) >= 12.0:
                return "MAGNUS CURVE SHOT!"
    return None


def render_match_video(
    result: MatchResult,
    config: MatchConfig,
    output_mp4: str | Path,
    fps: int = 30,
    max_seconds: Optional[float] = 10.0,
    start_tick: int = 0,
    contact_sheet_path: Optional[str | Path] = None,
) -> Path:
    """Render recorded match frames to an H.264 MP4 via ffmpeg (and optional 2x2 contact sheet)."""
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = result.frames[start_tick:]
    if max_seconds is not None:
        max_frames = int(round(max_seconds * fps))
        frames = frames[:max_frames]
    if not frames:
        raise ValueError("No frames recorded in MatchResult; run MatchEngine.run(..., record_frames=True).")

    renderer = BlueprintArenaRenderer(
        config=config,
        home_name=result.home_name,
        away_name=result.away_name,
        width=1280,
        height=720,
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{renderer.width}x{renderer.height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(out_path),
    ]

    keyframe_indices = {
        int(len(frames) * frac)
        for frac in (0.12, 0.38, 0.65, 0.90)
    }
    keyframes: List[Image.Image] = []

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx, fr in enumerate(frames):
            banner = _active_banner_for_tick(fr["tick"], result.events)
            img = renderer.render_frame(fr, banner_text=banner)
            if idx in keyframe_indices:
                keyframes.append(img.copy())
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr[-500:]}")
    finally:
        if proc.poll() is None:
            proc.kill()

    if contact_sheet_path is not None and keyframes:
        cs_path = Path(contact_sheet_path)
        cs_path.parent.mkdir(parents=True, exist_ok=True)
        while len(keyframes) < 4:
            keyframes.append(keyframes[-1])
        tw, th = 640, 360
        sheet = Image.new("RGB", (tw * 2, th * 2), BG_NAVY)
        positions = [(0, 0), (tw, 0), (0, th), (tw, th)]
        for im, (x, y) in zip(keyframes[:4], positions):
            sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        sheet.save(cs_path, optimize=True)

    return out_path
