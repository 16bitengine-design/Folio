import hashlib
import math
from pathlib import Path
import subprocess
import numpy as np


def _rng_from_seed(seed_text: str) -> np.random.Generator:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def _cel_shade(canvas: np.ndarray, levels: int = 5) -> np.ndarray:
    step = 255.0 / max(2, levels)
    return np.clip(np.round(canvas / step) * step, 0.0, 255.0)


def _apply_comic_ink(canvas: np.ndarray, ink_color: tuple[float, float, float] = (20.0, 16.0, 22.0)) -> np.ndarray:
    gray = 0.299 * canvas[..., 0] + 0.587 * canvas[..., 1] + 0.114 * canvas[..., 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    edge = np.sqrt(gx * gx + gy * gy)

    thick = edge.copy()
    thick[:, 1:] = np.maximum(thick[:, 1:], edge[:, :-1] * 0.85)
    thick[1:, :] = np.maximum(thick[1:, :], edge[:-1, :] * 0.85)

    mask = np.clip((thick - 16.0) / 26.0, 0.0, 1.0)[..., None]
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


def _draw_clock(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    t_norm: float,
    rim_col: tuple[float, float, float] = (238.0, 88.0, 72.0),
    hand_col: tuple[float, float, float] = (24.0, 20.0, 24.0),
) -> None:
    ink = (20.0, 16.0, 22.0)
    _paint_disc(canvas, cx, cy, radius + 6.0, ink)
    _paint_disc(canvas, cx, cy, radius, rim_col)
    _paint_disc(canvas, cx, cy, radius * 0.80, (250.0, 248.0, 244.0))

    for hr in range(12):
        ang = math.radians(hr * 30.0 - 90.0)
        p_in = (cx + radius * 0.62 * math.cos(ang), cy + radius * 0.62 * math.sin(ang))
        p_out = (cx + radius * 0.75 * math.cos(ang), cy + radius * 0.75 * math.sin(ang))
        _paint_stroke(canvas, p_in, p_out, 4.0 if hr % 3 == 0 else 2.5, ink)

    sec_ticks = math.floor(t_norm * 12.0)
    sec_ang = math.radians(sec_ticks * 30.0 - 90.0)
    min_ang = math.radians(-60.0 + t_norm * 18.0)

    _paint_stroke(
        canvas,
        (cx, cy),
        (cx + radius * 0.52 * math.cos(min_ang), cy + radius * 0.52 * math.sin(min_ang)),
        6.5,
        hand_col,
    )
    _paint_stroke(
        canvas,
        (cx, cy),
        (cx + radius * 0.70 * math.cos(sec_ang), cy + radius * 0.70 * math.sin(sec_ang)),
        3.5,
        (235.0, 56.0, 56.0),
    )
    _paint_disc(canvas, cx, cy, 7.0, ink)


def _draw_roundhead_figure(
    canvas: np.ndarray,
    cx: float,
    ground_y: float,
    scale: float,
    t_norm: float,
    facing: float = 1.0,
    pose: str = "walk",
    hoodie_col: tuple[float, float, float] = (128.0, 132.0, 116.0),
    accent_col: tuple[float, float, float] = (242.0, 184.0, 74.0),
    holding_mug: bool = False,
    mug_drop_t: float = 0.0,
) -> tuple[float, float]:
    ink = (22.0, 18.0, 24.0)
    head_white = (250.0, 251.0, 254.0)
    pants_dark = (32.0, 34.0, 42.0)

    cycle = t_norm * math.pi * 6.0
    bounce = abs(math.sin(cycle)) * (22.0 if pose == "walk" else 8.0) * scale
    hip_y = ground_y - 135.0 * scale - bounce * 0.5
    shoulder_y = ground_y - 245.0 * scale - bounce
    head_r = 66.0 * scale
    head_y = shoulder_y - head_r - 8.0 * scale

    if pose == "walk":
        stride = math.sin(cycle) * 38.0 * scale
        lift_f = max(0.0, -math.cos(cycle)) * 18.0 * scale
        lift_b = max(0.0, math.cos(cycle)) * 18.0 * scale
        foot_f = (cx + stride * facing, ground_y - lift_f)
        foot_b = (cx - stride * facing, ground_y - lift_b)
    else:
        foot_f = (cx + 24.0 * scale, ground_y)
        foot_b = (cx - 24.0 * scale, ground_y)

    for foot in (foot_b, foot_f):
        _paint_stroke(canvas, (cx, hip_y), foot, 32.0 * scale, ink)
        _paint_stroke(canvas, (cx, hip_y), foot, 22.0 * scale, pants_dark)
        _paint_oval(canvas, foot[0] + 10.0 * scale * facing, foot[1] - 4.0 * scale, 22.0 * scale, 10.0 * scale, head_white)

    _paint_oval(canvas, cx, (shoulder_y + hip_y) * 0.5 + 6.0 * scale, 64.0 * scale, 74.0 * scale, ink)
    _paint_oval(canvas, cx, (shoulder_y + hip_y) * 0.5 + 6.0 * scale, 56.0 * scale, 66.0 * scale, hoodie_col)
    _paint_oval(canvas, cx, shoulder_y + 2.0 * scale, 50.0 * scale, 22.0 * scale, accent_col)

    if pose == "apologize":
        bow = (0.5 + 0.5 * math.sin(t_norm * math.pi * 4.0)) * 16.0 * scale
        head_y += bow
        hand_pos = (cx + 34.0 * scale * facing, shoulder_y + 38.0 * scale)
    elif pose == "stare":
        hand_pos = (cx + 28.0 * scale * facing, hip_y + 8.0 * scale)
    else:
        swing = math.cos(cycle) * 32.0 * scale
        hand_pos = (cx + swing * facing + 22.0 * scale * facing, shoulder_y + 52.0 * scale)

    _paint_stroke(canvas, (cx, shoulder_y + 16.0 * scale), hand_pos, 22.0 * scale, ink)
    _paint_stroke(canvas, (cx, shoulder_y + 16.0 * scale), hand_pos, 14.0 * scale, hoodie_col)
    _paint_disc(canvas, hand_pos[0], hand_pos[1], 12.0 * scale, head_white)

    if holding_mug:
        drop_prog = max(0.0, min(1.0, mug_drop_t))
        mug_x = hand_pos[0] + 12.0 * scale * facing + drop_prog * 22.0 * scale * facing
        mug_y = hand_pos[1] + drop_prog * max(0.0, (ground_y - 24.0 - hand_pos[1]))
        _fill_rect(canvas, mug_x - 12.0 * scale, mug_y - 16.0 * scale, mug_x + 12.0 * scale, mug_y + 14.0 * scale, (245.0, 242.0, 236.0))
        _paint_stroke(canvas, (mug_x - 12.0 * scale, mug_y - 16.0 * scale), (mug_x + 12.0 * scale, mug_y - 16.0 * scale), 3.0 * scale, (92.0, 52.0, 28.0))
        if drop_prog > 0.78:
            splash_r = (drop_prog - 0.78) * 140.0 * scale
            _paint_oval(canvas, mug_x, ground_y - 4.0, splash_r, 10.0 * scale, (88.0, 48.0, 24.0), 0.85)

    _paint_disc(canvas, cx, head_y, head_r + 5.0 * scale, ink)
    _paint_disc(canvas, cx, head_y, head_r, head_white)

    eye_y = head_y - 4.0 * scale
    for side in (-1.0, 1.0):
        ex = cx + side * 20.0 * scale + 6.0 * scale * facing
        _paint_oval(canvas, ex, eye_y, 7.0 * scale, 10.5 * scale, ink)
        brow_tilt = 8.0 * scale if pose == "apologize" else (-5.0 * scale if pose == "stare" else 0.0)
        _paint_stroke(
            canvas,
            (ex - 10.0 * scale, eye_y - 19.0 * scale),
            (ex + 10.0 * scale, eye_y - 19.0 * scale + brow_tilt * side),
            3.5 * scale,
            ink,
        )

    return hand_pos


def _draw_neighbor_figure(
    canvas: np.ndarray,
    cx: float,
    ground_y: float,
    scale: float,
    t_norm: float,
) -> None:
    ink = (22.0, 18.0, 24.0)
    skin = (242.0, 196.0, 172.0)
    coat = (86.0, 118.0, 74.0)
    hair = (64.0, 56.0, 62.0)

    bob = math.sin(t_norm * math.pi * 4.0) * 4.0 * scale
    hip_y = ground_y - 125.0 * scale
    shoulder_y = ground_y - 220.0 * scale - bob
    head_y = shoulder_y - 48.0 * scale

    _paint_stroke(canvas, (cx - 14.0 * scale, hip_y), (cx - 16.0 * scale, ground_y), 18.0 * scale, (36.0, 40.0, 48.0))
    _paint_stroke(canvas, (cx + 14.0 * scale, hip_y), (cx + 16.0 * scale, ground_y), 18.0 * scale, (36.0, 40.0, 48.0))
    _paint_oval(canvas, cx, (shoulder_y + hip_y) * 0.5, 42.0 * scale, 56.0 * scale, coat)

    _paint_disc(canvas, cx, head_y, 40.0 * scale + 4.0 * scale, ink)
    _paint_disc(canvas, cx, head_y, 40.0 * scale, skin)
    _paint_oval(canvas, cx, head_y - 14.0 * scale, 44.0 * scale, 28.0 * scale, hair)
    for side in (-1.0, 1.0):
        _paint_oval(canvas, cx + side * 13.0 * scale, head_y + 2.0 * scale, 5.0 * scale, 7.5 * scale, ink)


def _select_beat_renderer(beat_idx: int, text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("mug", "coffee", "drop", "spill", "cup")):
        return "mug_drop"
    if any(k in t for k in ("neighbor", "across", "street", "window", "stare")):
        return "neighbor_stare"
    if any(k in t for k in ("apolog", "sorry", "goodbye", "forgive", "plead", "talk")):
        return "apologize"
    if any(k in t for k in ("kitchen", "clock", "minute", "second", "countdown", "time", "home", "house")):
        return "kitchen_clock"
    return "focused_beat"


def _render_beat_frame(
    beat_idx: int,
    t_norm: float,
    text: str,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    h, w = yy.shape
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    ink = (22.0, 18.0, 24.0)
    floor_y = h * 0.78

    mode = _select_beat_renderer(beat_idx, text)

    home_walls = [
        (232.0, 178.0, 142.0),
        (198.0, 214.0, 186.0),
        (224.0, 196.0, 152.0),
        (188.0, 204.0, 224.0),
    ]
    wall_col = home_walls[beat_idx % len(home_walls)]
    counter_col = (158.0, 108.0, 74.0) if beat_idx % 2 == 0 else (92.0, 118.0, 128.0)

    _fill_rect(canvas, 0.0, 0.0, float(w), floor_y, wall_col)
    _fill_rect(canvas, 0.0, floor_y, float(w), float(h), (144.0, 96.0, 78.0))
    _paint_stroke(canvas, (0.0, floor_y), (float(w), floor_y), 5.0, ink)

    if mode == "kitchen_clock":
        _fill_rect(canvas, 0.0, h * 0.62, float(w), floor_y, counter_col)
        _paint_stroke(canvas, (0.0, h * 0.62), (float(w), h * 0.62), 5.0, ink)
        _draw_clock(canvas, cx=w * 0.5, cy=h * 0.28, radius=135.0, t_norm=t_norm)
        _draw_roundhead_figure(
            canvas,
            cx=w * 0.42 + math.sin(t_norm * math.pi * 2.0) * 65.0,
            ground_y=h * 0.87,
            scale=1.55,
            t_norm=t_norm,
            facing=1.0,
            pose="walk",
            hoodie_col=(128.0, 132.0, 116.0),
            accent_col=(242.0, 184.0, 74.0),
        )
    elif mode == "neighbor_stare":
        _fill_rect(canvas, w * 0.14, h * 0.18, w * 0.86, h * 0.64, (54.0, 68.0, 96.0))
        _fill_rect(canvas, w * 0.54, h * 0.22, w * 0.82, h * 0.58, (242.0, 192.0, 134.0))
        _draw_clock(canvas, cx=w * 0.68, cy=h * 0.32, radius=64.0, t_norm=t_norm)
        _draw_neighbor_figure(canvas, cx=w * 0.68, ground_y=h * 0.58, scale=1.05, t_norm=t_norm)
        _paint_stroke(canvas, (w * 0.50, h * 0.18), (w * 0.50, h * 0.64), 8.0, ink)
        _paint_stroke(canvas, (w * 0.14, h * 0.40), (w * 0.86, h * 0.40), 8.0, ink)
        _draw_roundhead_figure(
            canvas,
            cx=w * 0.30,
            ground_y=h * 0.88,
            scale=1.55,
            t_norm=t_norm,
            facing=1.0,
            pose="stare",
            hoodie_col=(96.0, 104.0, 118.0),
            accent_col=(72.0, 210.0, 226.0),
        )
    elif mode == "apologize":
        _draw_clock(canvas, cx=w * 0.5, cy=h * 0.22, radius=82.0, t_norm=t_norm)
        _draw_roundhead_figure(
            canvas,
            cx=w * 0.34,
            ground_y=h * 0.88,
            scale=1.55,
            t_norm=t_norm,
            facing=1.0,
            pose="apologize",
            hoodie_col=(128.0, 132.0, 116.0),
            accent_col=(242.0, 184.0, 74.0),
        )
        _draw_neighbor_figure(canvas, cx=w * 0.68, ground_y=h * 0.88, scale=1.55, t_norm=t_norm)
    elif mode == "mug_drop":
        _fill_rect(canvas, 0.0, h * 0.64, float(w), floor_y, counter_col)
        _paint_stroke(canvas, (0.0, h * 0.64), (float(w), h * 0.64), 5.0, ink)
        _draw_clock(canvas, cx=w * 0.76, cy=h * 0.24, radius=84.0, t_norm=t_norm)
        _draw_roundhead_figure(
            canvas,
            cx=w * 0.44,
            ground_y=h * 0.88,
            scale=1.60,
            t_norm=t_norm,
            facing=1.0,
            pose="stare",
            hoodie_col=(128.0, 132.0, 116.0),
            accent_col=(236.0, 118.0, 66.0),
            holding_mug=True,
            mug_drop_t=t_norm,
        )
    else:
        # Purposeful, anchored action beat for lines without a clock/mug/neighbor/apology keyword
        _fill_rect(canvas, w * 0.14, h * 0.22, w * 0.86, h * 0.62, (245.0, 214.0, 168.0))
        _paint_stroke(canvas, (w * 0.14, h * 0.22), (w * 0.86, h * 0.22), 5.0, ink)
        _paint_stroke(canvas, (w * 0.14, h * 0.62), (w * 0.86, h * 0.62), 5.0, ink)
        _draw_roundhead_figure(
            canvas,
            cx=w * 0.50,
            ground_y=h * 0.88,
            scale=1.60,
            t_norm=t_norm,
            facing=1.0,
            pose="stare",
            hoodie_col=(128.0, 132.0, 116.0),
            accent_col=(242.0, 184.0, 74.0),
        )

    ny = yy / float(h)
    nx = xx / float(w)
    vig = np.clip(1.0 - 0.14 * (((nx - 0.5) / 0.58) ** 2 + ((ny - 0.48) / 0.58) ** 2), 0.78, 1.0)
    canvas *= vig[..., None]

    shaded = _cel_shade(canvas, levels=5)
    inked = _apply_comic_ink(shaded)
    return np.clip(inked, 0.0, 255.0).astype(np.uint8)


def generate_scene_images(scenes: list[dict], out_dir: Path, words: list[dict] | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    width, height = 1080, 1920
    fps = 15

    beats: list[tuple[str, float]] = []
    if words:
        chunk_size = 4
        for start_i in range(0, len(words), chunk_size):
            chunk = words[start_i : start_i + chunk_size]
            phrase = " ".join(str(w.get("word", "")).strip() for w in chunk if str(w.get("word", "")).strip())
            t0 = float(chunk[0].get("start", 0.0))
            t1 = float(chunk[-1].get("end", t0 + 1.2))
            dur = max(0.8, min(3.5, t1 - t0 + 0.25))
            beats.append((phrase, dur))

    if not beats:
        for idx, scene in enumerate(scenes):
            sp = scene.get("screenplay") if isinstance(scene.get("screenplay"), dict) else {}
            txt = f"{sp.get('slugline', '')} {scene.get('visual_prompt', '')} {scene.get('quote_excerpt', '')}".strip()
            beats.append((txt or f"scene {idx}", 2.2))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    for b_idx, (phrase, dur) in enumerate(beats):
        _ = _rng_from_seed(f"{b_idx}-{phrase}")
        num_frames = max(10, int(round(dur * fps)))
        clip_path = out_dir / f"scene_{b_idx:02d}.mp4"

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
            t_norm = f_idx / float(max(1, num_frames - 1))
            frame = _render_beat_frame(
                beat_idx=b_idx,
                t_norm=t_norm,
                text=phrase,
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
