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


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _draw_neon_glow_line(
    draw: ImageDraw.Draw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    core_color: tuple[int, int, int],
    glow_color: tuple[int, int, int],
    width: int = 4,
) -> None:
    draw.line([p1, p2], fill=(*glow_color, 65), width=width * 4)
    draw.line([p1, p2], fill=(*glow_color, 135), width=width * 2)
    draw.line([p1, p2], fill=(*core_color, 255), width=width)


def _draw_articulated_character(
    draw: ImageDraw.Draw,
    char_spec: dict,
    t_norm: float,
    default_coat: tuple[int, int, int],
    default_rim: tuple[int, int, int],
) -> None:
    """
    Renders an articulated 2D character driven by screenplay parameters:
    - role / name: e.g., "neighbor", "protagonist", "stranger"
    - pose: "staring" | "walking" | "watching" | "gripping" | "listening"
    - x_start, x_end, y_ground, scale, facing (1 or -1), gaze ("left" | "right" | "forward" | "up")
    """
    pose = str(char_spec.get("pose", "walking")).lower()
    scale = float(char_spec.get("scale", 1.2))
    x0 = float(char_spec.get("x_start", 300.0))
    x1 = float(char_spec.get("x_end", x0))
    ground_y = float(char_spec.get("y_ground", 1460.0))
    facing = float(char_spec.get("facing", 1.0 if x1 >= x0 else -1.0))
    gaze = str(char_spec.get("gaze", "forward")).lower()

    coat = tuple(char_spec.get("coat_color", default_coat))
    rim = tuple(char_spec.get("rim_color", default_rim))

    x = _lerp(x0, x1, t_norm)
    breathe = math.sin(t_norm * math.pi * 2.0) * 3.5 * scale

    hip_y = ground_y - 105 * scale
    shoulder_y = ground_y - 180 * scale + breathe * 0.4
    neck_y = shoulder_y - 14 * scale
    head_y = neck_y - 28 * scale + breathe * 0.7

    # Joints & limbs based on pose
    if pose == "walking":
        cycle = t_norm * math.pi * 6.0
        stride_x = math.sin(cycle) * 26 * scale
        lift_front = max(0.0, -math.cos(cycle)) * 14 * scale
        lift_back = max(0.0, math.cos(cycle)) * 14 * scale
        arm_swing = math.cos(cycle) * 24 * scale

        back_foot = (x - stride_x * facing, ground_y - lift_back)
        front_foot = (x + stride_x * facing, ground_y - lift_front)
        back_knee = ((x + back_foot[0]) * 0.5 - 6 * scale * facing, (hip_y + back_foot[1]) * 0.5)
        front_knee = ((x + front_foot[0]) * 0.5 + 8 * scale * facing, (hip_y + front_foot[1]) * 0.5 - 6 * scale)

        draw.line([(x, hip_y), back_knee, back_foot], fill=(16, 18, 28, 245), width=max(5, int(12 * scale)))
        draw.line([(x, hip_y), front_knee, front_foot], fill=(24, 28, 42, 255), width=max(5, int(13 * scale)))

        # Torso
        torso = [
            (x - 26 * scale, shoulder_y),
            (x + 26 * scale, shoulder_y),
            (x + 34 * scale, hip_y + 18 * scale),
            (x - 34 * scale, hip_y + 18 * scale),
        ]
        draw.polygon(torso, fill=(*coat, 248), outline=(*rim, 215))

        # Arms
        hand_front = (x + arm_swing * facing + 10 * scale * facing, hip_y + 6 * scale)
        hand_back = (x - arm_swing * facing - 8 * scale * facing, hip_y + 14 * scale)
        draw.line([(x, shoulder_y + 12 * scale), hand_back], fill=(*coat, 235), width=max(4, int(10 * scale)))
        draw.line([(x, shoulder_y + 12 * scale), hand_front], fill=(*coat, 250), width=max(4, int(10 * scale)))

    elif pose in ("staring", "watching", "listening"):
        # Planted stance with subtle weight shift & head/ear attentiveness
        lean_x = math.sin(t_norm * math.pi * 2.0) * 5 * scale
        foot_l = (x - 16 * scale, ground_y)
        foot_r = (x + 16 * scale, ground_y)
        knee_l = (x - 18 * scale + lean_x * 0.4, (hip_y + ground_y) * 0.5)
        knee_r = (x + 18 * scale + lean_x * 0.4, (hip_y + ground_y) * 0.5)

        draw.line([(x - 8 * scale, hip_y), knee_l, foot_l], fill=(16, 18, 28, 245), width=max(5, int(12 * scale)))
        draw.line([(x + 8 * scale, hip_y), knee_r, foot_r], fill=(24, 28, 42, 255), width=max(5, int(13 * scale)))

        torso = [
            (x - 28 * scale + lean_x, shoulder_y),
            (x + 28 * scale + lean_x, shoulder_y),
            (x + 35 * scale, hip_y + 18 * scale),
            (x - 35 * scale, hip_y + 18 * scale),
        ]
        draw.polygon(torso, fill=(*coat, 250), outline=(*rim, 220))

        # Arms down / slightly raised if listening
        raise_arm = -18 * scale if pose == "listening" else 0.0
        draw.line(
            [(x - 26 * scale + lean_x, shoulder_y + 12 * scale), (x - 30 * scale, hip_y + 10 * scale + raise_arm)],
            fill=(*coat, 245),
            width=max(4, int(10 * scale)),
        )
        draw.line(
            [(x + 26 * scale + lean_x, shoulder_y + 12 * scale), (x + 30 * scale, hip_y + 10 * scale + raise_arm * 0.5)],
            fill=(*coat, 245),
            width=max(4, int(10 * scale)),
        )
        x = x + lean_x

    elif pose == "gripping":
        # Tense braced posture with hands gripping forward
        brace_y = hip_y - 12 * scale + math.sin(t_norm * math.pi * 4.0) * 2.5 * scale
        draw.line([(x - 18 * scale, hip_y), (x - 22 * scale, ground_y)], fill=(18, 20, 30, 250), width=max(5, int(12 * scale)))
        draw.line([(x + 18 * scale, hip_y), (x + 22 * scale, ground_y)], fill=(24, 28, 42, 255), width=max(5, int(13 * scale)))
        torso = [
            (x - 28 * scale, shoulder_y + 6 * scale),
            (x + 28 * scale, shoulder_y + 6 * scale),
            (x + 34 * scale, hip_y + 18 * scale),
            (x - 34 * scale, hip_y + 18 * scale),
        ]
        draw.polygon(torso, fill=(*coat, 250), outline=(*rim, 225))
        hand_x = x + 36 * scale * facing
        draw.line([(x - 18 * scale, shoulder_y + 14 * scale), (hand_x, brace_y)], fill=(*coat, 245), width=max(4, int(10 * scale)))
        draw.line([(x + 18 * scale, shoulder_y + 14 * scale), (hand_x + 8 * scale * facing, brace_y)], fill=(*coat, 250), width=max(4, int(10 * scale)))
        draw.ellipse([hand_x - 7 * scale, brace_y - 7 * scale, hand_x + 15 * scale * facing, brace_y + 7 * scale], fill=(220, 225, 235, 245))

    # Neck & Head + Eyes
    draw.line([(x, neck_y + 8 * scale), (x, head_y + 18 * scale)], fill=(*coat, 250), width=max(4, int(12 * scale)))
    r = 25 * scale
    draw.ellipse(
        [x - r, head_y - r, x + r, head_y + r],
        fill=(14, 16, 24, 255),
        outline=(*rim, 235),
        width=max(2, int(3.5 * scale)),
    )

    # Eyes with gaze shift
    eye_dx = 6 * scale * facing
    eye_dy = -2 * scale
    if gaze == "left":
        eye_dx = -8 * scale
    elif gaze == "right":
        eye_dx = 8 * scale
    elif gaze == "up":
        eye_dy = -9 * scale

    for ex_off in (-8 * scale, 8 * scale):
        ex = x + ex_off + eye_dx * 0.45
        ey = head_y + eye_dy * 0.45
        draw.ellipse([ex - 4 * scale, ey - 3 * scale, ex + 4 * scale, ey + 3 * scale], fill=(*rim, 255))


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

    sec_ticks = math.floor(t_norm * 8.0)
    sec_ang = math.radians((sec_ticks * 6.0) - 90.0)
    min_ang = math.radians(-52.0 + t_norm * 4.0)
    hour_ang = math.radians(210.0 + t_norm * 1.5)

    draw.line([(cx, cy), (cx + radius * 0.46 * math.cos(hour_ang), cy + radius * 0.46 * math.sin(hour_ang))], fill=(210, 218, 232, 245), width=8)
    draw.line([(cx, cy), (cx + radius * 0.68 * math.cos(min_ang), cy + radius * 0.68 * math.sin(min_ang))], fill=(245, 248, 255, 255), width=6)
    draw.line([(cx, cy), (cx + radius * 0.82 * math.cos(sec_ang), cy + radius * 0.82 * math.sin(sec_ang))], fill=(*accent, 255), width=3)
    draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(*accent, 255))


def _build_screenplay_from_scene(idx: int, scene: dict) -> dict:
    """Converts a scene dict (with or without explicit 'screenplay') into a normalized screenplay beat."""
    if isinstance(scene.get("screenplay"), dict):
        sp = dict(scene["screenplay"])
        sp.setdefault("slugline", scene.get("visual_prompt", "EXT. TIDAL CITY - NIGHT"))
        sp.setdefault("camera", "pan_right" if idx % 2 == 0 else "pan_left")
        sp.setdefault("characters", [])
        sp.setdefault("props", [])
        return sp

    text = f"{scene.get('visual_prompt', '')} {scene.get('quote_excerpt', '')}".lower()
    characters = []
    props = []

    if idx == 0 or "tidal city" in text:
        props.append({"type": "tidal_city_sign"})
        props.append({"type": "harbor_skyline"})
        characters.append({"name": "pedestrian", "pose": "walking", "x_start": -80, "x_end": 1160, "y_ground": 1520, "scale": 1.3})
    elif "neighbor" in text or "across the street" in text:
        props.append({"type": "neighbor_window", "x": 180, "y": 380, "w": 720, "h": 920})
        characters.append({"name": "neighbor", "pose": "staring", "x_start": 560, "x_end": 545, "y_ground": 1270, "scale": 2.1, "facing": -1.0, "gaze": "forward"})
    elif any(k in text for k in ("clock", "minute", "second", "countdown")):
        props.append({"type": "clock", "x": 540, "y": 640, "r": 200})
        if "neighbor" in text:
            props.append({"type": "neighbor_window", "x": 660, "y": 920, "w": 260, "h": 340})
            characters.append({"name": "neighbor", "pose": "staring", "x_start": 790, "x_end": 785, "y_ground": 1245, "scale": 1.1, "facing": -1.0})
    elif any(k in text for k in ("door", "hallway", "mirror", "sink", "bathroom")):
        props.append({"type": "door_or_mirror", "x": 370, "y": 440, "w": 340, "h": 620})
        pose = "gripping" if "sink" in text or "gripped" in text else "watching"
        gaze = "left" if "eyes" in text or "left" in text else "forward"
        characters.append({"name": "protagonist", "pose": pose, "x_start": 540, "x_end": 540, "y_ground": 1520, "scale": 1.45, "gaze": gaze})
    else:
        props.append({"type": "street_avenue"})
        props.append({"type": "streetlamp", "x": 740, "y": 420})
        characters.append({"name": "stranger", "pose": "walking", "x_start": -80, "x_end": 1160, "y_ground": 1520, "scale": 1.35})

    return {
        "slugline": scene.get("visual_prompt", "INT. TIDAL CITY - NIGHT"),
        "camera": "pan_right" if idx % 2 == 0 else "pan_left",
        "characters": characters,
        "props": props,
    }


def _render_screenplay_frame(
    idx: int,
    t_norm: float,
    sp: dict,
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

    props = sp.get("props", [])
    characters = sp.get("characters", [])
    prop_types = {str(p.get("type", "")).lower() for p in props}

    horizon_y = int(height * 0.64)
    vanish_x = int(width * (0.5 + 0.06 * math.sin(idx * 1.5 + t_norm * math.pi)))

    # If neighbor window is the main focal prop, render a dedicated window interior view
    if "neighbor_window" in prop_types and "clock" not in prop_types:
        wprop = next((p for p in props if p.get("type") == "neighbor_window"), {})
        draw.rectangle([0, 0, width, height], fill=(10, 12, 20, 255))
        wx0 = int(wprop.get("x", 180))
        wy0 = int(wprop.get("y", 380))
        ww = int(wprop.get("w", 720))
        wh = int(wprop.get("h", 920))

        draw.rectangle([wx0 - 18, wy0 - 18, wx0 + ww + 18, wy0 + wh + 18], fill=(22, 26, 38, 255), outline=(*neon_primary, 220), width=5)
        draw.rectangle([wx0, wy0, wx0 + ww, wy0 + wh], fill=(42, 36, 30, 245), outline=(*neon_secondary, 200), width=3)
        draw.line([(wx0 + ww // 2, wy0), (wx0 + ww // 2, wy0 + wh)], fill=(16, 18, 26, 255), width=10)
        draw.line([(wx0, wy0 + wh // 2), (wx0 + ww, wy0 + wh // 2)], fill=(16, 18, 26, 255), width=10)

        for ch in characters:
            _draw_articulated_character(draw, ch, t_norm, (18, 20, 30), neon_secondary)

        return Image.alpha_composite(img, overlay).convert("RGB").filter(ImageFilter.SMOOTH)

    # Outdoor / Harbor / Street backdrop
    is_outdoor = ("harbor_skyline" in prop_types) or ("street_avenue" in prop_types) or idx == 0
    if is_outdoor:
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

    if "tidal_city_sign" in prop_types:
        sign_pulse = 0.8 + 0.2 * math.sin(t_norm * math.pi * 2.0)
        sign_box = [150, 220, width - 150, 360]
        draw.rounded_rectangle(sign_box, radius=24, fill=(10, 12, 22, 215), outline=(*neon_primary, int(255 * sign_pulse)), width=6)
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
            rx = (width / 2 - rw / 2) + math.sin(t_norm * math.pi * 2.0 + r_idx * 0.6) * 22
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

    # Render screenplay props
    for p in props:
        ptype = str(p.get("type", "")).lower()
        if ptype == "clock":
            _draw_clock(
                draw,
                float(p.get("x", width * 0.5)),
                float(p.get("y", height * 0.34)),
                float(p.get("r", 195.0)),
                t_norm,
                neon_primary,
            )
        elif ptype == "neighbor_window":
            wx0 = int(p.get("x", 660))
            wy0 = int(p.get("y", 920))
            ww = int(p.get("w", 260))
            wh = int(p.get("h", 340))
            draw.rectangle([wx0 - 10, wy0 - 10, wx0 + ww + 10, wy0 + wh + 10], fill=(22, 25, 36, 245), outline=(*neon_secondary, 210), width=3)
            draw.rectangle([wx0, wy0, wx0 + ww, wy0 + wh], fill=(40, 34, 28, 240))
            draw.line([(wx0 + ww // 2, wy0), (wx0 + ww // 2, wy0 + wh)], fill=(16, 18, 26, 255), width=5)
        elif ptype == "door_or_mirror":
            shift_x = math.sin(t_norm * math.pi * 2.0) * 12
            dx0 = float(p.get("x", 370)) + shift_x
            dy0 = float(p.get("y", 440))
            dw = float(p.get("w", 340))
            dh = float(p.get("h", 620))
            draw.rectangle([dx0 - 14, dy0 - 14, dx0 + dw + 14, dy0 + dh + 14], fill=(14, 16, 26, 245), outline=(*neon_secondary, 235), width=5)
            draw.rectangle([dx0, dy0, dx0 + dw, dy0 + dh], fill=(24, 32, 52, 235), outline=(*neon_primary, 215), width=3)
            scan_y = dy0 + 40 + ((t_norm * (dh - 80)) % max(1.0, dh - 80))
            draw.line([(dx0 + 18, scan_y), (dx0 + dw - 18, scan_y)], fill=(*neon_primary, 185), width=5)
        elif ptype == "streetlamp":
            flicker = 0.6 + 0.4 * abs(math.sin(t_norm * math.pi * 4.0 + idx))
            lx = float(p.get("x", width * 0.68))
            ltop = float(p.get("y", height * 0.22))
            draw.line([(lx, horizon_y + 40), (lx, ltop)], fill=(28, 32, 44, 255), width=14)
            draw.line([(lx, ltop), (lx + 90, ltop + 20)], fill=(28, 32, 44, 255), width=10)
            draw.ellipse([lx + 72, ltop + 10, lx + 114, ltop + 38], fill=(*neon_primary, int(255 * flicker)))
            cone_spread = 165 * flicker
            draw.polygon(
                [(lx + 92, ltop + 26), (lx - cone_spread, horizon_y + 180), (lx + 92 + cone_spread, horizon_y + 180)],
                fill=(*neon_primary, int(68 * flicker)),
            )

    # Render screenplay characters
    for ch in characters:
        _draw_articulated_character(draw, ch, t_norm, (22, 26, 40), neon_primary)

    # Subtle atmospheric rain on outdoor scenes
    if is_outdoor:
        for r_i in range(85):
            rx = ((r_i * 97 + int(rng.integers(0, 25)) - t_norm * 50) % width)
            ry = ((r_i * 151 + t_norm * 850) % height)
            rcol = neon_primary if r_i % 5 == 0 else ((215, 235, 255) if r_i % 3 != 0 else neon_secondary)
            draw.line([(rx, ry), (rx - 8, ry + 40)], fill=(*rcol, 80), width=2)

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
        sp = _build_screenplay_from_scene(idx, scene)
      
