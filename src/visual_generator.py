import hashlib
import math
from pathlib import Path
import subprocess
import numpy as np


def _rng_from_seed(seed_text: str) -> np.random.Generator:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def _cel_shade(canvas: np.ndarray, levels: int = 4) -> np.ndarray:
    step = 255.0 / max(2, levels)
    return np.clip(np.round(canvas / step) * step, 0.0, 255.0)


def _apply_comic_ink(canvas: np.ndarray, ink_color: tuple[float, float, float] = (24.0, 20.0, 24.0)) -> np.ndarray:
    gray = 0.299 * canvas[..., 0] + 0.587 * canvas[..., 1] + 0.114 * canvas[..., 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    edge = np.sqrt(gx * gx + gy * gy)

    thick = edge.copy()
    thick[:, 1:] = np.maximum(thick[:, 1:], edge[:, :-1] * 0.85)
    thick[1:, :] = np.maximum(thick[1:, :], edge[:-1, :] * 0.85)

    mask = np.clip((thick - 18.0) / 28.0, 0.0, 1.0)[..., None]
    ink = np.array(ink_color, dtype=np.float32)[None, None, :]
    return canvas * (1.0 - mask) + ink * mask


def _fill_rect(
    canvas: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[float, float, float],
    alpha_val: float = 1.0,
) -> None:
    h, w, _ = canvas.shape
    ix0 = max(0, int(min(x0, x1)))
    ix1 = min(w, int(max(x0, x1)))
    iy0 = max(0, int(min(y0, y1)))
    iy1 = min(h, int(max(y0, y1)))
    if ix0 >= ix1 or iy0 >= iy1:
        return
    col = np.array(color, dtype=np.float32)[None, None, :]
    canvas[iy0:iy1, ix0:ix1] = canvas[iy0:iy1, ix0:ix1] * (1.0 - alpha_val) + col * alpha_val


def _paint_disc(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[float, float, float],
    alpha_val: float = 1.0,
) -> None:
    h, w, _ = canvas.shape
    x0 = max(0, int(cx - radius - 3))
    x1 = min(w, int(cx + radius + 4))
    y0 = max(0, int(cy - radius - 3))
    y1 = min(h, int(cy + radius + 4))
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = np.clip(1.0 - np.maximum(0.0, dist - radius) / 1.3, 0.0, 1.0) * alpha_val
    alpha = mask[..., None]
    col = np.array(color, dtype=np.float32)[None, None, :]
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - alpha) + col * alpha


def _paint_oval(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[float, float, float],
    alpha_val: float = 1.0,
) -> None:
    h, w, _ = canvas.shape
    x0 = max(0, int(cx - rx - 3))
    x1 = min(w, int(cx + rx + 4))
    y0 = max(0, int(cy - ry - 3))
    y1 = min(h, int(cy + ry + 4))
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    norm_d = np.sqrt(((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2)
    mask = np.clip((1.04 - norm_d) * 6.0, 0.0, 1.0) * alpha_val
    alpha = mask[..., None]
    col = np.array(color, dtype=np.float32)[None, None, :]
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - alpha) + col * alpha


def _paint_stroke(
    canvas: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    width: float,
    color: tuple[float, float, float],
    alpha_val: float = 1.0,
) -> None:
    h, w, _ = canvas.shape
    x1, y1 = p1
    x2, y2 = p2
    pad = width * 0.75 + 4.0
    bx0 = max(0, int(min(x1, x2) - pad))
    bx1 = min(w, int(max(x1, x2) + pad))
    by0 = max(0, int(min(y1, y2) - pad))
    by1 = min(h, int(max(y1, y2) + pad))
    if bx0 >= bx1 or by0 >= by1:
        return

    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    vx = x2 - x1
    vy = y2 - y1
    seg_sq = vx * vx + vy * vy
    if seg_sq < 1e-5:
        proj = np.zeros_like(xx)
    else:
        proj = np.clip(((xx - x1) * vx + (yy - y1) * vy) / seg_sq, 0.0, 1.0)

    cx = x1 + proj * vx
    cy = y1 + proj * vy
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = np.clip(1.0 - np.maximum(0.0, dist - width * 0.5) / 1.3, 0.0, 1.0) * alpha_val
    alpha = mask[..., None]
    col = np.array(color, dtype=np.float32)[None, None, :]
    canvas[by0:by1, bx0:bx1] = canvas[by0:by1, bx0:bx1] * (1.0 - alpha) + col * alpha


def _draw_room_interior(
    canvas: np.ndarray,
    t_norm: float,
    mode: str,
    xx: np.ndarray,
    yy: np.ndarray,
) -> None:
    h, w, _ = canvas.shape
    ink = (26.0, 22.0, 24.0)
    wall_peach = (232.0, 178.0, 142.0)
    wall_shadow = (205.0, 148.0, 114.0)
    floor_col = (146.0, 96.0, 78.0)
    door_wood = (164.0, 108.0, 72.0)
    warm_glow = (255.0, 146.0, 36.0)

    # Warm apartment walls and floor
    floor_y = h * 0.78
    _fill_rect(canvas, 0.0, 0.0, float(w), floor_y, wall_peach)
    _fill_rect(canvas, 0.0, 0.0, float(w) * 0.28, floor_y, wall_shadow)
    _fill_rect(canvas, 0.0, floor_y, float(w), float(h), floor_col)
    _paint_stroke(canvas, (0.0, floor_y), (float(w), floor_y), 5.0, ink)

    if mode == "hallway":
        # Perspective apartment hallway with doors and warm light
        _fill_rect(canvas, w * 0.24, h * 0.08, w * 0.76, floor_y, (238.0, 186.0, 150.0))
        _fill_rect(canvas, w * 0.24, 0.0, w * 0.76, h * 0.09, (118.0, 106.0, 104.0))
        # Center door
        _fill_rect(canvas, w * 0.30, h * 0.20, w * 0.70, floor_y - 12.0, (218.0, 162.0, 124.0))
        _paint_stroke(canvas, (w * 0.30, h * 0.20), (w * 0.70, h * 0.20), 5.0, ink)
        _paint_stroke(canvas, (w * 0.30, h * 0.20), (w * 0.30, floor_y - 12.0), 5.0, ink)
        _paint_stroke(canvas, (w * 0.70, h * 0.20), (w * 0.70, floor_y - 12.0), 5.0, ink)
        # Side door frame on right
        _fill_rect(canvas, w * 0.86, h * 0.05, float(w), floor_y, (168.0, 144.0, 134.0))
        _paint_stroke(canvas, (w * 0.86, h * 0.05), (w * 0.86, floor_y), 6.0, ink)
    else:
        # Cozy living room with open doorway and warm orange light spillover
        _fill_rect(canvas, w * 0.38, h * 0.20, w * 0.90, floor_y, door_wood)
        _fill_rect(canvas, w * 0.56, h * 0.23, w * 0.87, floor_y, warm_glow)
        # Framed wall art
        _fill_rect(canvas, w * 0.04, h * 0.20, w * 0.16, h * 0.33, (235.0, 188.0, 152.0))
        _paint_disc(canvas, w * 0.10, h * 0.26, 28.0, (212.0, 118.0, 68.0))
        # Side table, plant, and small lamp on left
        _fill_rect(canvas, 0.0, h * 0.54, w * 0.26, floor_y, (132.0, 88.0, 64.0))
        _paint_disc(canvas, w * 0.27, h * 0.50, 22.0, warm_glow, 0.85)
        for lx_off, ly_off in [(-18.0, -34.0), (0.0, -44.0), (18.0, -30.0)]:
            _paint_stroke(canvas, (w * 0.14, h * 0.46), (w * 0.14 + lx_off, h * 0.46 + ly_off), 8.0, (86.0, 126.0, 74.0))
        _fill_rect(canvas, w * 0.11, h * 0.46, w * 0.17, h * 0.54, (196.0, 136.0, 96.0))

        # Couch / sofa
        sway_y = math.sin(t_norm * math.pi * 2.0) * 2.0
        _fill_rect(canvas, w * 0.06, h * 0.58 + sway_y, w * 0.92, floor_y + 18.0, (112.0, 114.0, 120.0))
        _fill_rect(canvas, w * 0.02, h * 0.63 + sway_y, w * 0.18, floor_y + 24.0, (92.0, 94.0, 100.0))
        _fill_rect(canvas, w * 0.78, h * 0.63 + sway_y, w * 0.96, floor_y + 24.0, (92.0, 94.0, 100.0))

    # Subtle vignette for comic depth
    ny = yy / float(h)
    nx = xx / float(w)
    vig = np.clip(1.0 - 0.18 * (((nx - 0.5) / 0.55) ** 2 + ((ny - 0.48) / 0.55) ** 2), 0.72, 1.0)
    canvas *= vig[..., None]


def _draw_roundhead_character(
    canvas: np.ndarray,
    cx: float,
    ground_y: float,
    scale: float,
    t_norm: float,
    hoodie_col: tuple[float, float, float] = (128.0, 132.0, 116.0),
    prop_type: str = "phone",
) -> None:
    ink = (24.0, 20.0, 24.0)
    head_white = (248.0, 249.0, 252.0)
    pants_dark = (32.0, 32.0, 38.0)

    bob = math.sin(t_norm * math.pi * 2.0) * 5.0 * scale
    hip_y = ground_y - 145.0 * scale - bob * 0.4
    shoulder_y = ground_y - 255.0 * scale - bob
    head_r = 68.0 * scale
    head_y = shoulder_y - head_r - 6.0 * scale

    # Seated / standing dark pants and white socks/feet
    _paint_stroke(canvas, (cx - 24.0 * scale, hip_y), (cx - 46.0 * scale, ground_y - 24.0 * scale), 34.0 * scale, ink)
    _paint_stroke(canvas, (cx - 24.0 * scale, hip_y), (cx - 46.0 * scale, ground_y - 24.0 * scale), 24.0 * scale, pants_dark)
    _paint_oval(canvas, cx - 56.0 * scale, ground_y - 12.0 * scale, 24.0 * scale, 12.0 * scale, head_white)

    _paint_stroke(canvas, (cx + 22.0 * scale, hip_y), (cx + 4.0 * scale, ground_y - 16.0 * scale), 34.0 * scale, ink)
    _paint_stroke(canvas, (cx + 22.0 * scale, hip_y), (cx + 4.0 * scale, ground_y - 16.0 * scale), 24.0 * scale, pants_dark)
    _paint_oval(canvas, cx - 4.0 * scale, ground_y - 8.0 * scale, 24.0 * scale, 12.0 * scale, head_white)

    # Hoodie torso with ink outline and hood collar
    _paint_oval(canvas, cx, (shoulder_y + hip_y) * 0.5 + 8.0 * scale, 66.0 * scale, 78.0 * scale, ink)
    _paint_oval(canvas, cx, (shoulder_y + hip_y) * 0.5 + 8.0 * scale, 58.0 * scale, 70.0 * scale, hoodie_col)
    _paint_oval(canvas, cx, shoulder_y + 2.0 * scale, 54.0 * scale, 26.0 * scale, (66.0, 68.0, 72.0))

    # Drawstring lines
    _paint_stroke(canvas, (cx - 14.0 * scale, shoulder_y + 18.0 * scale), (cx - 16.0 * scale, shoulder_y + 52.0 * scale), 4.0 * scale, ink)
    _paint_stroke(canvas, (cx + 14.0 * scale, shoulder_y + 18.0 * scale), (cx + 16.0 * scale, shoulder_y + 52.0 * scale), 4.0 * scale, ink)

    # Arms + hands holding device
    hand_x = cx - 22.0 * scale + math.sin(t_norm * math.pi * 2.0) * 3.0 * scale
    hand_y = shoulder_y + 72.0 * scale
    _paint_stroke(canvas, (cx - 46.0 * scale, shoulder_y + 18.0 * scale), (hand_x, hand_y), 24.0 * scale, ink)
    _paint_stroke(canvas, (cx - 46.0 * scale, shoulder_y + 18.0 * scale), (hand_x, hand_y), 16.0 * scale, hoodie_col)
    _paint_disc(canvas, hand_x, hand_y, 13.0 * scale, head_white)

    if prop_type == "laptop":
        _fill_rect(canvas, cx - 54.0 * scale, hand_y - 36.0 * scale, cx + 18.0 * scale, hand_y + 14.0 * scale, (118.0, 122.0, 132.0))
        _paint_stroke(canvas, (cx - 54.0 * scale, hand_y - 36.0 * scale), (cx + 18.0 * scale, hand_y - 36.0 * scale), 4.0 * scale, ink)
        _paint_stroke(canvas, (cx - 54.0 * scale, hand_y + 14.0 * scale), (cx + 34.0 * scale, hand_y + 14.0 * scale), 5.0 * scale, ink)
    else:
        _fill_rect(canvas, hand_x - 24.0 * scale, hand_y - 26.0 * scale, hand_x + 12.0 * scale, hand_y + 20.0 * scale, (46.0, 50.0, 58.0))

    # Plain round white head with dark ink outline, eyes, brows, and subtle frown
    _paint_disc(canvas, cx, head_y, head_r + 5.0 * scale, ink)
    _paint_disc(canvas, cx, head_y, head_r, head_white)

    eye_y = head_y - 4.0 * scale
    for side in (-1.0, 1.0):
        ex = cx + side * 22.0 * scale
        _paint_oval(canvas, ex, eye_y, 7.0 * scale, 11.0 * scale, ink)
        _paint_stroke(
            canvas,
            (ex - 11.0 * scale, eye_y - 20.0 * scale),
            (ex + 11.0 * scale, eye_y - 25.0 * scale * side if side < 0 else eye_y - 16.0 * scale),
            3.5 * scale,
            ink,
        )

    # Small downward expression line
    _paint_stroke(
        canvas,
        (cx - 12.0 * scale, head_y + 26.0 * scale),
        (cx + 12.0 * scale, head_y + 26.0 * scale),
        3.5 * scale,
        ink,
    )


def _draw_companion_character(
    canvas: np.ndarray,
    cx: float,
    ground_y: float,
    scale: float,
    t_norm: float,
) -> None:
    ink = (24.0, 20.0, 24.0)
    skin = (242.0, 198.0, 174.0)
    cardigan = (88.0, 114.0, 66.0)
    hair_col = (182.0, 178.0, 184.0)

    bob = math.sin(t_norm * math.pi * 2.0 + 1.1) * 3.0 * scale
    hip_y = ground_y - 140.0 * scale
    shoulder_y = ground_y - 240.0 * scale - bob
    head_y = shoulder_y - 52.0 * scale

    _paint_stroke(canvas, (cx - 14.0 * scale, hip_y), (cx - 18.0 * scale, ground_y - 12.0 * scale), 20.0 * scale, (36.0, 38.0, 44.0))
    _paint_stroke(canvas, (cx + 14.0 * scale, hip_y), (cx + 18.0 * scale, ground_y - 12.0 * scale), 20.0 * scale, (36.0, 38.0, 44.0))
    _paint_oval(canvas, cx, (shoulder_y + hip_y) * 0.5, 44.0 * scale, 60.0 * scale, cardigan)

    # Shopping bag
    _fill_rect(canvas, cx - 26.0 * scale, hip_y - 24.0 * scale, cx + 26.0 * scale, hip_y + 38.0 * scale, (238.0, 240.0, 245.0))
    _paint_stroke(canvas, (cx - 26.0 * scale, hip_y - 24.0 * scale), (cx + 26.0 * scale, hip_y - 24.0 * scale), 3.0 * scale, ink)

    # Head and bob hair
    _paint_disc(canvas, cx, head_y, 42.0 * scale + 4.0 * scale, ink)
    _paint_disc(canvas, cx, head_y, 42.0 * scale, skin)
    _paint_oval(canvas, cx, head_y - 14.0 * scale, 48.0 * scale, 32.0 * scale, hair_col)
    for side in (-1.0, 1.0):
        _paint_oval(canvas, cx + side * 14.0 * scale, head_y + 4.0 * scale, 5.0 * scale, 8.0 * scale, ink)


def _render_webcomic_frame(
    idx: int,
    t_norm: float,
    combined_text: str,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    h, w = yy.shape
    canvas = np.zeros((h, w, 3), dtype=np.float32)

    is_hallway = any(k in combined_text for k in ("hallway", "door", "stairs", "companion", "bag", "walking"))
    prop = "laptop" if ("laptop" in combined_text or idx % 2 == 1) else "phone"
    hoodie = (128.0, 132.0, 116.0) if idx % 2 == 0 else (92.0, 96.0, 102.0)

    _draw_room_interior(canvas, t_norm, "hallway" if is_hallway else "couch", xx, yy)

    if is_hallway:
        _draw_roundhead_character(canvas, cx=w * 0.42, ground_y=h * 0.88, scale=1.55, t_norm=t_norm, hoodie_col=hoodie, prop_type="phone")
        _draw_companion_character(canvas, cx=w * 0.72, ground_y=h * 0.84, scale=1.45, t_norm=t_norm)
    else:
        _draw_roundhead_character(canvas, cx=w * 0.48, ground_y=h * 0.87, scale=1.65, t_norm=t_norm, hoodie_col=hoodie, prop_type=prop)

    # Subtle letterbox bars for vertical comic framing
    bar_h = int(h * 0.04)
    if bar_h > 0:
        canvas[:bar_h, :, :] = 8.0
        canvas[-bar_h:, :, :] = 8.0

    shaded = _cel_shade(canvas, levels=4)
    inked = _apply_comic_ink(shaded)
    return np.clip(inked, 0.0, 255.0).astype(np.uint8)


def generate_scene_images(scenes: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    width, height = 1080, 1920
    fps = 15
    num_frames = 30

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    for idx, scene in enumerate(scenes):
        sp = scene.get("screenplay") if isinstance(scene.get("screenplay"), dict) else {}
        combined_text = f"{sp.get('slugline', '')} {scene.get('visual_prompt', '')} {scene.get('quote_excerpt', '')}".lower()
        _ = _rng_from_seed(f"{idx}-{combined_text}")

        clip_path = out_dir / f"scene_{idx:02d}.mp4"
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{width}x{height}",
                "-pix_fmt",
                "rgb24",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                str(clip_path),
            ],
            stdin=subprocess.PIPE,
        )

        assert proc.stdin is not None
        for f_idx in range(num_frames):
            t_norm = f_idx / float(num_frames)
            frame = _render_webcomic_frame(
                idx=idx,
                t_norm=t_norm,
                combined_text=combined_text,
                xx=xx,
                yy=yy,
            )
            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed encoding {clip_path} with exit code {ret}")
        clip_paths.append(clip_path)

    return clip_paths
