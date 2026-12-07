import hashlib
import math
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _rng_from_seed(seed_text: str) -> np.random.Generator:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_neon_glow_line(
    draw: ImageDraw.Draw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    core_color: tuple[int, int, int],
    glow_color: tuple[int, int, int],
    width: int = 5,
) -> None:
    draw.line([p1, p2], fill=(*glow_color, 70), width=width * 4)
    draw.line([p1, p2], fill=(*glow_color, 140), width=width * 2)
    draw.line([p1, p2], fill=(*core_color, 255), width=width)


def _draw_standing_watcher(
    draw: ImageDraw.Draw,
    x: float,
    ground_y: float,
    scale: float,
    t_norm: float,
    coat_color: tuple[int, int, int],
    rim_color: tuple[int, int, int],
) -> None:
    # Subtle breathing/head-tilt motion rather than fast walking
    breathe = math.sin(t_norm * math.pi * 2.0) * 3.0 * scale
    hip_y = ground_y - 95 * scale
    shoulder_y = ground_y - 165 * scale + breathe * 0.4
    head_y = ground_y - 205 * scale + breathe

    draw.line([(x - 10 * scale, hip_y), (x - 12 * scale, ground_y)], fill=(14, 16, 24, 245), width=max(4, int(11 * scale)))
    draw.line([(x + 10 * scale, hip_y), (x + 12 * scale, ground_y)], fill=(20, 23, 34, 255), width=max(4, int(11 * scale)))

    torso_pts = [
        (x - 25 * scale, shoulder_y),
        (x + 25 * scale, shoulder_y),
        (x + 32 * scale, hip_y + 18 * scale),
        (x - 32 * scale, hip_y + 18 * scale),
    ]
    draw.polygon(torso_pts, fill=(*coat_color, 248), outline=(*rim_color, 200))

    # Arms held steady / slightly tense
    draw.line([(x - 24 * scale, shoulder_y + 12 * scale), (x - 28 * scale, hip_y + 8 * scale)], fill=(*coat_color, 240), width=max(3, int(9 * scale)))
    draw.line([(x + 24 * scale, shoulder_y + 12 * scale), (x + 28 * scale, hip_y + 8 * scale)], fill=(*coat_color, 240), width=max(3, int(9 * scale)))

    r = 22 * scale
    draw.ellipse([x - r, head_y - r, x + r, head_y + r], fill=(12, 14, 20, 255), outline=(*rim_color, 220), width=max(2, int(3 * scale)))


def _draw_person_walking(
    draw: ImageDraw.Draw,
    x: float,
    ground_y: float,
    scale: float,
    phase: float,
    direction: float,
    coat_color: tuple[int, int, int],
    rim_color: tuple[int, int, int],
) -> None:
    stride = math.sin(phase) * 20 * scale
    arm_swing = math.cos(phase) * 18 * scale
    hip_y = ground_y - 95 * scale
    shoulder_y = ground_y - 165 * scale
    head_y = ground_y - 205 * scale

    draw.line([(x, hip_y), (x - stride * direction, ground_y)], fill=(14, 16, 24, 245), width=max(4, int(11 * scale)))
    draw.line([(x, hip_y), (x + stride * direction, ground_y)], fill=(22, 25, 36, 255), width=max(4, int(12 * scale)))

    torso_pts = [
        (x - 24 * scale, shoulder_y),
        (x + 24 * scale, shoulder_y),
        (x + 32 * scale, hip_y + 18 * scale),
        (x - 32 * scale, hip_y + 18 * scale),
    ]
    draw.polygon(torso_pts, fill=(*coat_color, 245), outline=(*rim_color, 210))

    draw.line(
        [(x, shoulder_y + 10 * scale), (x - arm_swing * direction, hip_y + 10 * scale)],
        fill=(*coat_color, 240),
        width=max(3, int(9 * scale)),
    )

    r = 22 * scale
    draw.ellipse([x - r, head_y - r, x + r, head_y + r], fill=(12, 14, 20, 255), outline=(*rim_color, 225), width=max(2, int(3 * scale)))


def _draw_animal_actor(
    draw: ImageDraw.Draw,
    kind: str,
    x: float,
    y: float,
    scale: float,
    phase: float,
    direction: float,
    accent: tuple[int, int, int],
) -> None:
    if kind == "bird":
        wing_y = math.sin(phase * 1.2) * 16 * scale
        span = 34 * scale
        draw.arc([x - span, y - abs(wing_y) - 10, x, y + abs(wing_y) + 10], start=190, end=350, fill=(*accent, 220), width=max(3, int(4 * scale)))
        draw.arc([x, y - abs(wing_y) - 10, x + span, y + abs(wing_y) + 10], start=190, end=350, fill=(240, 245, 255, 220), width=max(3, int(4 * scale)))
        return

    body_w = 56 * scale if kind == "cat" else 74 * scale
    body_h = 26 * scale if kind == "cat" else 34 * scale
    leg_step = math.sin(phase) * 10 * scale

    draw.rounded_rectangle(
        [x - body_w / 2, y - body_h, x + body_w / 2, y],
        radius=int(10 * scale),
        fill=(14, 15, 22, 250),
        outline=(*accent, 210),
        width=2,
    )
    for lx_off in (-body_w * 0.32, body_w * 0.32):
        draw.line(
            [(x + lx_off * direction, y - 4), (x + lx_off * direction + leg_step, y + 18 * scale)],
            fill=(18, 20, 28, 250),
            width=max(3, int(5 * scale)),
        )

    hx = x + (body_w * 0.45) * direction
    hy = y - body_h - 10 * scale
    hr = 15 * scale
    draw.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(16, 18, 26, 255), outline=(*accent, 220), width=2)
    if kind == "cat":
        draw.polygon([(hx - 10 * scale, hy - 8 * scale), (hx - 4 * scale, hy - 24 * scale), (hx + 2 * scale, hy - 10 * scale)], fill=(16, 18, 26, 255))
        draw.polygon([(hx + 2 * scale, hy - 10 * scale), (hx + 8 * scale, hy - 24 * scale), (hx + 14 * scale, hy - 8 * scale)], fill=(16, 18, 26, 255))

    eye_x = hx + 5 * direction * scale
    draw.ellipse([eye_x - 3, hy - 3, eye_x + 3, hy + 3], fill=(*accent, 255))

    tail_x = x - (body_w * 0.55) * direction
    tail_lift = math.sin(phase * 0.8) * 14 * scale
    draw.line(
        [(x - body_w * 0.45 * direction, y - body_h * 0.7), (tail_x - 22 * direction * scale, y - body_h - tail_lift)],
        fill=(*accent, 220),
        width=max(3, int(5 * scale)),
    )


def _draw_clock(
    draw: ImageDraw.Draw,
    cx: float,
    cy: float,
    radius: float,
    t_norm: float,
    accent: tuple[int, int, int],
) -> None:
    draw.ellipse([cx - radius - 14, cy - radius - 14, cx + radius + 14, cy + radius + 14], fill=(14, 16, 24, 248), outline=(*accent, 235), width=5)
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(20, 24, 36, 245), outline=(235, 240, 250, 220), width=3)
    for i in range(12):
        ang = math.radians(i * 30 - 90)
        p_in = (cx + radius * 0.78 * math.cos(ang), cy + radius * 0.78 * math.sin(ang))
        p_out = (cx + radius * 0.94 * math.cos(ang), cy + radius * 0.94 * math.sin(ang))
        draw.line([p_in, p_out], fill=(240, 245, 255, 230), width=5 if i % 3 == 0 else 2)

    # Realistic clock progression: ~8 seconds of sweep per clip, subtle minute drift
    sec_ticks = math.floor(t_norm * 8.0)
    sec_ang = math.radians((sec_ticks * 6.0) - 90.0)
    min_ang = math.radians(-52.0 + t_norm * 4.0)
    hour_ang = math.radians(210.0 + t_norm * 1.5)

    draw.line([(cx, cy), (cx + radius * 0.46 * math.cos(hour_ang), cy + radius * 0.46 * math.sin(hour_ang))], fill=(210, 218, 232, 245), width=8)
    draw.line([(cx, cy), (cx + radius * 0.68 * math.cos(min_ang), cy + radius * 0.68 * math.sin(min_ang))], fill=(245, 248, 255, 255), width=6)
    draw.line([(cx, cy), (cx + radius * 0.82 * math.cos(sec_ang), cy + radius * 0.82 * math.sin(sec_ang))], fill=(*accent, 255), width=3)
    draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(*accent, 255))


def _draw_neighbor_window_scene(
    draw: ImageDraw.Draw,
    width: int,
    height: int,
    t_norm: float,
    neon_primary: tuple[int, int, int],
    neon_secondary: tuple[int, int, int],
) -> None:
    # Dark wall / night view with a lit apartment window showing the neighbor staring inside
    draw.rectangle([0, 0, width, height], fill=(12, 14, 22, 255))
    wx0, wy0, ww, wh = int(width * 0.16), int(height * 0.22), int(width * 0.68), int(height * 0.48)

    # Outer frame & glowing room interior
    draw.rectangle([wx0 - 18, wy0 - 18, wx0 + ww + 18, wy0 + wh + 18], fill=(22, 25, 36, 255), outline=(*neon_primary, 220), width=4)
    draw.rectangle([wx0, wy0, wx0 + ww, wy0 + wh], fill=(38, 34, 28, 245), outline=(*neon_secondary, 200), width=3)

    # Window muntins / crossbars
    draw.line([(wx0 + ww // 2, wy0), (wx0 + ww // 2, wy0 + wh)], fill=(18, 20, 28, 255), width=10)
    draw.line([(wx0, wy0 + wh // 2), (wx0 + ww, wy0 + wh // 2)], fill=(18, 20, 28, 255), width=10)

    # Neighbor standing motionless staring toward the wall/window
    _draw_standing_watcher(
        draw,
        x=wx0 + ww * 0.56,
        ground_y=wy0 + wh - 12,
        scale=1.65,
        t_norm=t_norm,
        coat_color=(18, 20, 28),
        rim_color=neon_secondary,
    )


def _render_scene_frame(
    idx: int,
    t_norm: float,
    combined_text: str,
    rng: np.random.Generator,
    neon_primary: tuple[int, int, int],
    neon_secondary: tuple[int, int, int],
    font_sign: ImageFont.ImageFont,
    base_sky: np.ndarray,
) -> Image.Image:
    width, height = 1080, 1920
    img = Image.fromarray(base_sky.copy(), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    has_neighbor = any(k in combined_text for k in ("neighbor", "staring at his wall", "across the street"))
    has_clock = any(k in combined_text for k in ("clock", "minute", "second", "countdown"))
    is_indoor = has_neighbor or has_clock or any(k in combined_text for k in ("hallway", "mirror", "sink", "bathroom", "kitchen", "room"))
    is_tidal_city_intro = idx == 0 or "tidal city" in combined_text

    if has_neighbor and not has_clock:
        _draw_neighbor_window_scene(draw, width, height, t_norm, neon_primary, neon_secondary)
        composited = Image.alpha_composite(img, overlay).convert("RGB")
        return composited.filter(ImageFilter.SMOOTH)

    horizon_y = int(height * 0.64)
    vanish_x = int(width * (0.5 + 0.08 * math.sin(idx * 1.7 + t_norm * math.pi)))

    if not is_indoor:
        num_towers = 8
        for b in range(num_towers):
            tw = width / num_towers + 24
            tx0 = b * (width / num_towers) - 10
            th = 340 + ((b * 97 + idx * 53) % 440)
            ty0 = horizon_y - th
            draw.rectangle([tx0, ty0, tx0 + tw, horizon_y], fill=(12, 14, 24, 245), outline=(36, 44, 68, 200), width=2)

            strip_col = neon_primary if b % 2 == 0 else neon_secondary
            if (b + idx) % 2 == 0:
                sx = tx0 + tw * 0.5
                draw.line([(sx, ty0 + 25), (sx, horizon_y - 25)], fill=(*strip_col, 165), width=4)

            for wy in range(int(ty0 + 30), horizon_y - 30, 56):
                for wx in range(int(tx0 + 18), int(tx0 + tw - 24), 42):
                    pulse = 0.5 + 0.5 * math.sin(t_norm * math.pi * 2.0 + b + wy * 0.02)
                    if ((b * 13 + wy) % 5 == 0) and pulse > 0.35:
                        wcol = neon_primary if ((b + wy) % 2 == 0) else neon_secondary
                        draw.rectangle([wx, wy, wx + 18, wy + 28], fill=(*wcol, int(120 + 110 * pulse)))

    if is_tidal_city_intro and not is_indoor:
        sign_pulse = 0.78 + 0.22 * math.sin(t_norm * math.pi * 2.0)
        sign_box = [150, 220, width - 150, 360]
        draw.rounded_rectangle(sign_box, radius=24, fill=(10, 12, 22, 210), outline=(*neon_primary, int(255 * sign_pulse)), width=6)
        bbox = draw.textbbox((0, 0), "TIDAL CITY", font=font_sign)
        tw_txt = bbox[2] - bbox[0]
        th_txt = bbox[3] - bbox[1]
        tx_pos = (width - tw_txt) / 2
        ty_pos = 220 + (140 - th_txt) / 2 - 4
        draw.text((tx_pos, ty_pos), "TIDAL CITY", font=font_sign, fill=(245, 250, 255, int(255 * sign_pulse)))

        draw.rectangle([0, horizon_y, width, height], fill=(8, 12, 22, 255))
        for r_idx in range(28):
            ry = horizon_y + 25 + r_idx * 22
            rw = 140 + (r_idx * 19) % 260
            rx = (width / 2 - rw / 2) + math.sin(t_norm * math.pi * 2.0 + r_idx * 0.6) * 24
            rcol = neon_primary if r_idx % 2 == 0 else neon_secondary
            draw.line([(rx, ry), (rx + rw, ry)], fill=(*rcol, 110), width=4)
    else:
        draw.rectangle([0, horizon_y, width, height], fill=(10, 11, 18, 255))
        for ray in range(-6, 7):
            _draw_neon_glow_line(
                draw,
                (vanish_x, horizon_y),
                (vanish_x + ray * 260, height),
                (210, 235, 255),
                neon_primary if ray % 2 == 0 else neon_secondary,
                width=2,
            )

    # Narrative-specific focal objects
    if has_clock:
        _draw_clock(draw, width * 0.5, height * 0.34, 195, t_norm, neon_primary)
        if has_neighbor:
            # Neighbor silhouette standing in a lit window frame on the side
            wx, wy = int(width * 0.72), int(height * 0.56)
            draw.rectangle([wx - 85, wy - 190, wx + 85, wy + 20], fill=(34, 32, 28, 240), outline=(*neon_secondary, 210), width=3)
            _draw_standing_watcher(draw, wx, wy + 15, scale=0.85, t_norm=t_norm, coat_color=(16, 18, 26), rim_color=neon_secondary)
    elif any(k in combined_text for k in ("door", "hallway", "mirror", "glass", "window")):
        shift_x = math.sin(t_norm * math.pi * 2.0) * 14
        dx0 = width * 0.5 - 165 + shift_x
        dy0 = height * 0.24
        draw.rectangle([dx0 - 14, dy0 - 14, dx0 + 344, dy0 + 574], fill=(14, 16, 26, 245), outline=(*neon_secondary, 240), width=5)
        draw.rectangle([dx0, dy0, dx0 + 330, dy0 + 560], fill=(24, 32, 52, 235), outline=(*neon_primary, 220), width=3)
        scan_y = dy0 + 50 + ((t_norm * 420) % 420)
        draw.line([(dx0 + 20, scan_y), (dx0 + 310, scan_y)], fill=(*neon_primary, 190), width=5)
    elif any(k in combined_text for k in ("lamp", "street", "avenue", "light", "flicker")):
        flicker = 0.55 + 0.45 * abs(math.sin(t_norm * math.pi * 4.0 + idx))
        lx = width * 0.68
        ltop = height * 0.22
        draw.line([(lx, horizon_y + 40), (lx, ltop)], fill=(28, 32, 44, 255), width=14)
        draw.line([(lx, ltop), (lx + 90, ltop + 20)], fill=(28, 32, 44, 255), width=10)
        draw.ellipse([lx + 72, ltop + 10, lx + 114, ltop + 38], fill=(*neon_primary, int(255 * flicker)))
        cone_spread = 165 * flicker
        draw.polygon(
            [(lx + 92, ltop + 26), (lx - cone_spread, horizon_y + 180), (lx + 92 + cone_spread, horizon_y + 180)],
            fill=(*neon_primary, int(68 * flicker)),
        )

    # Outdoor-only elements: vehicles, walking pedestrians, street animals, flying birds
    if not is_indoor:
        car_t = (t_norm * 0.75 + idx * 0.27) % 1.0
        car_x = -180 + car_t * (width + 360)
        car_y = horizon_y + 115 + math.sin(idx * 2.1) * 20
        draw.rounded_rectangle([car_x - 85, car_y - 36, car_x + 85, car_y + 12], radius=12, fill=(16, 18, 28, 250), outline=(*neon_secondary, 220), width=3)
        draw.ellipse([car_x + 72, car_y - 22, car_x + 108, car_y - 4], fill=(255, 240, 180, 220))
        draw.ellipse([car_x - 102, car_y - 22, car_x - 76, car_y - 4], fill=(255, 50, 70, 230))

        p1_x = -80 + t_norm * (width + 160)
        p1_y = horizon_y + 270
        _draw_person_walking(draw, p1_x, p1_y, scale=1.35, phase=t_norm * math.pi * 6.0, direction=1.0, coat_color=(24, 28, 42), rim_color=neon_primary)

        if "cat" in combined_text or is_tidal_city_intro:
            cat_x = width * 0.18 + t_norm * width * 0.62
            cat_y = horizon_y + 330
            _draw_animal_actor(draw, "cat", cat_x, cat_y, scale=1.15, phase=t_norm * math.pi * 6.0, direction=1.0, accent=neon_secondary)

        if "bird" in combined_text or is_tidal_city_intro:
            for b_i in range(3):
                bx = ((t_norm * (width * 0.75 + 240) + b_i * 210) % (width + 240)) - 120
                by = height * 0.16 + b_i * 46 + math.sin(t_norm * math.pi * 2.0 + b_i) * 14
                _draw_animal_actor(draw, "bird", bx, by, scale=0.85 + 0.15 * b_i, phase=t_norm * math.pi * 4.0 + b_i, direction=1.0, accent=neon_primary)

    # Falling rain streaks
    if "rain" in combined_text or not is_indoor:
        for r_i in range(95):
            rx = ((r_i * 97 + int(rng.integers(0, 30)) - t_norm * 55) % width)
            ry = ((r_i * 151 + t_norm * 900) % height)
            rcol = neon_primary if r_i % 5 == 0 else ((215, 235, 255) if r_i % 3 != 0 else neon_secondary)
            draw.line([(rx, ry), (rx - 8, ry + 42)], fill=(*rcol, 85), width=2)

    composited = Image.alpha_composite(img, overlay).convert("RGB")
    return composited.filter(ImageFilter.SMOOTH)


def generate_scene_images(scenes: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    width, height = 1080, 1920
    fps = 15
    num_frames = 30

    neon_pairs = [
        ((0, 235, 255), (255, 45, 155)),
        ((255, 190, 40), (0, 220, 255)),
        ((255, 55, 130), (140, 90, 255)),
        ((50, 255, 190), (255, 95, 55)),
    ]

    font_sign = _load_font(76)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    ny = yy / float(height)
    nx = xx / float(width)

    for idx, scene in enumerate(scenes):
        combined_text = f"{scene.get('visual_prompt', '')} {scene.get('quote_excerpt', '')}".lower()
        rng = _rng_from_seed(f"{idx}-{combined_text}")
        neon_primary, neon_secondary = neon_pairs[idx % len(neon_pairs)]

        sky_r = 14 + 28 * (1.0 - ny) + 18 * np.sin(nx * math.pi * 2.0 + idx)
        sky_g = 12 + 24 * ny + 14 * np.cos(ny * math.pi * 2.0 + idx)
        sky_b = 34 + 56 * (1.0 - ny * 0.5) + 20 * np.sin((nx + ny) * math.pi)
        base_sky = np.clip(np.stack([sky_r, sky_g, sky_b], axis=-1), 0, 255).astype(np.uint8)

        frames_dir = out_dir / f"scene_{idx:02d}_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        for f_idx in range(num_frames):
            t_norm = f_idx / float(num_frames)
            frame = _render_scene_frame(
                idx=idx,
                t_norm=t_norm,
                combined_text=combined_text,
                rng=rng,
                neon_primary=neon_primary,
                neon_secondary=neon_secondary,
                font_sign=font_sign,
                base_sky=base_sky,
            )
            frame.save(frames_dir / f"frame_{f_idx:03d}.png", format="PNG")

        clip_path = out_dir / f"scene_{idx:02d}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frames_dir / "frame_%03d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                str(clip_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        clip_paths.append(clip_path)

    return clip_paths
