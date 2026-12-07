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


def _detect_action(text: str, idx: int) -> str:
    t = text.lower()
    if any(k in t for k in ("run", "running", "sprint", "flee", "chase", "dash", "hurry")):
        return "running"
    if any(k in t for k in ("walk", "walking", "pace", "pacing", "stroll", "march", "step", "hallway", "stairs")):
        return "walking"
    if any(k in t for k in ("jump", "leap", "hop", "bounce", "fall", "drop", "startle", "shock")):
        return "jumping"
    if any(k in t for k in ("type", "typing", "scroll", "scrolling", "swipe", "tap", "text", "phone", "laptop", "screen")):
        return "typing_scrolling"
    if any(k in t for k in ("grip", "grab", "hold", "pull", "push", "reach", "knock", "open", "door", "sink")):
        return "reaching_gripping"
    if any(k in t for k in ("point", "wave", "shout", "call", "react", "look", "stare", "watch", "turn", "spin", "glance")):
        return "gesturing_looking"
    fallback_actions = ["walking", "typing_scrolling", "gesturing_looking", "reaching_gripping", "running"]
    return fallback_actions[idx % len(fallback_actions)]


def _draw_dynamic_backdrop(
    canvas: np.ndarray,
    t_norm: float,
    action: str,
    idx: int,
    xx: np.ndarray,
    yy: np.ndarray,
) -> None:
    h, w, _ = canvas.shape
    ink = (22.0, 18.0, 24.0)
    floor_y = h * 0.78

    if action in ("running", "walking", "jumping"):
        speed = 240.0 if action == "running" else (120.0 if action == "walking" else 80.0)
        scroll = (t_norm * speed) % 240.0
        _fill_rect(canvas, 0.0, 0.0, float(w), floor_y, (236.0, 174.0, 134.0))
        _fill_rect(canvas, 0.0, 0.0, float(w) * 0.24, floor_y, (206.0, 142.0, 108.0))
        _fill_rect(canvas, 0.0, floor_y, float(w), float(h), (138.0, 92.0, 78.0))
        _paint_stroke(canvas, (0.0, floor_y), (float(w), floor_y), 5.0, ink)

        for panel_i in range(-1, 3):
            px = (panel_i * 420.0 - scroll) % (float(w) + 420.0) - 180.0
            _fill_rect(canvas, px, h * 0.22, px + 150.0, floor_y - 10.0, (166.0, 104.0, 68.0))
            _fill_rect(canvas, px + 24.0, h * 0.25, px + 126.0, floor_y - 24.0, (255.0, 152.0, 42.0))
            _paint_stroke(canvas, (px, h * 0.22), (px + 150.0, h * 0.22), 4.0, ink)
            _paint_stroke(canvas, (px, h * 0.22), (px, floor_y - 10.0), 4.0, ink)
            _paint_stroke(canvas, (px + 150.0, h * 0.22), (px + 150.0, floor_y - 10.0), 4.0, ink)

        for plank_i in range(8):
            py = floor_y + 24.0 + plank_i * 44.0
            if py < h:
                _paint_stroke(canvas, (0.0, py), (float(w), py), 3.0, (98.0, 62.0, 52.0))
    else:
        _fill_rect(canvas, 0.0, 0.0, float(w), floor_y, (232.0, 176.0, 140.0))
        _fill_rect(canvas, 0.0, 0.0, float(w) * 0.26, floor_y, (204.0, 144.0, 112.0))
        _fill_rect(canvas, 0.0, floor_y, float(w), float(h), (146.0, 96.0, 78.0))
        _paint_stroke(canvas, (0.0, floor_y), (float(w), floor_y), 5.0, ink)

        beam_shift = math.sin(t_norm * math.pi * 2.0 + idx) * 28.0
        _fill_rect(canvas, w * 0.42, h * 0.20, w * 0.90, floor_y, (164.0, 108.0, 72.0))
        _fill_rect(canvas, w * 0.58 + beam_shift * 0.3, h * 0.23, w * 0.87, floor_y, (255.0, 146.0, 36.0))

        _fill_rect(canvas, w * 0.05, h * 0.20, w * 0.17, h * 0.33, (240.0, 194.0, 156.0))
        _paint_disc(canvas, w * 0.11, h * 0.26, 28.0, (214.0, 114.0, 66.0))
        _fill_rect(canvas, 0.0, h * 0.54, w * 0.24, floor_y, (132.0, 88.0, 64.0))
        for lx_off, ly_off in [(-20.0, -34.0), (0.0, -46.0), (20.0, -32.0)]:
            _paint_stroke(canvas, (w * 0.13, h * 0.46), (w * 0.13 + lx_off, h * 0.46 + ly_off), 8.0, (82.0, 132.0, 74.0))
        _fill_rect(canvas, w * 0.10, h * 0.46, w * 0.16, h * 0.54, (196.0, 136.0, 96.0))

        _fill_rect(canvas, w * 0.08, h * 0.58, w * 0.90, floor_y + 16.0, (112.0, 116.0, 124.0))
        _fill_rect(canvas, w * 0.03, h * 0.63, w * 0.18, floor_y + 22.0, (92.0, 96.0, 104.0))
        _fill_rect(canvas, w * 0.78, h * 0.63, w * 0.95, floor_y + 22.0, (92.0, 96.0, 104.0))

    line_col = (255.0, 228.0, 140.0) if action in ("running", "jumping") else (120.0, 225.0, 255.0)
    for m_i in range(5):
        my = h * (0.24 + m_i * 0.11)
        mx_start = float(w) * (0.12 + 0.06 * m_i) - t_norm * (260.0 if action == "running" else 110.0)
        mx_end = mx_start + 95.0
        _paint_stroke(canvas, (mx_start, my), (mx_end, my), 4.0, line_col, 0.55)

    ny = yy / float(h)
    nx = xx / float(w)
    vig = np.clip(1.0 - 0.16 * (((nx - 0.5) / 0.56) ** 2 + ((ny - 0.48) / 0.56) ** 2), 0.75, 1.0)
    canvas *= vig[..., None]


def _draw_active_character(
    canvas: np.ndarray,
    cx_base: float,
    ground_y: float,
    scale: float,
    t_norm: float,
    action: str,
    hoodie_col: tuple[float, float, float],
    accent_col: tuple[float, float, float],
) -> None:
    ink = (22.0, 18.0, 22.0)
    head_white = (250.0, 251.0, 254.0)
    pants_dark = (30.0, 32.0, 38.0)

    if action == "running":
        cx = cx_base + math.sin(t_norm * math.pi * 2.0) * 180.0
        facing = 1.0 if math.cos(t_norm * math.pi * 2.0) >= 0.0 else -1.0
        phase = t_norm * math.pi * 10.0
        bounce = abs(math.sin(phase)) * 34.0 * scale
        lean = 18.0 * scale * facing
    elif action == "walking":
        cx = cx_base + math.sin(t_norm * math.pi * 2.0) * 140.0
        facing = 1.0 if math.cos(t_norm * math.pi * 2.0) >= 0.0 else -1.0
        phase = t_norm * math.pi * 6.0
        bounce = abs(math.sin(phase)) * 18.0 * scale
        lean = 8.0 * scale * facing
    elif action == "jumping":
        cx = cx_base + math.sin(t_norm * math.pi * 2.0) * 65.0
        facing = 1.0
        phase = t_norm * math.pi * 4.0
        bounce = max(0.0, math.sin(phase)) * 78.0 * scale
        lean = math.cos(phase) * 10.0 * scale
    elif action == "typing_scrolling":
        cx = cx_base + math.sin(t_norm * math.pi * 4.0) * 14.0
        facing = 1.0
        phase = t_norm * math.pi * 12.0
        bounce = abs(math.sin(phase * 0.5)) * 7.0 * scale
        lean = 10.0 * scale
    elif action == "reaching_gripping":
        cx = cx_base + math.sin(t_norm * math.pi * 2.0) * 75.0
        facing = 1.0
        phase = t_norm * math.pi * 4.0
        bounce = abs(math.sin(phase)) * 12.0 * scale
        lean = 14.0 * scale
    else:
        cx = cx_base + math.sin(t_norm * math.pi * 2.0) * 45.0
        facing = 1.0 if math.sin(t_norm * math.pi * 2.0) >= 0.0 else -1.0
        phase = t_norm * math.pi * 6.0
        bounce = abs(math.sin(phase)) * 11.0 * scale
        lean = math.sin(phase) * 9.0 * scale

    hip_y = ground_y - 140.0 * scale - bounce
    shoulder_y = ground_y - 250.0 * scale - bounce + lean * 0.25
    head_r = 68.0 * scale
    head_y = shoulder_y - head_r - 8.0 * scale

    if action in ("running", "walking"):
        stride_x = (56.0 if action == "running" else 36.0) * scale * math.sin(phase)
        stride_y = (34.0 if action == "running" else 18.0) * scale * max(0.0, -math.cos(phase))
        foot_f = (cx + stride_x * facing, ground_y - bounce * 0.35 - stride_y)
        foot_b = (cx - stride_x * facing, ground_y - bounce * 0.35 - max(0.0, math.cos(phase)) * 20.0 * scale)
    elif action == "jumping":
        tuck = max(0.0, math.sin(phase)) * 28.0 * scale
        foot_f = (cx + 22.0 * scale, ground_y - bounce - tuck)
        foot_b = (cx - 22.0 * scale, ground_y - bounce - tuck * 0.8)
    else:
        step_shift = math.sin(phase * 0.5) * 24.0 * scale
        foot_f = (cx + 26.0 * scale + step_shift, ground_y - bounce * 0.25)
        foot_b = (cx - 24.0 * scale - step_shift, ground_y - bounce * 0.25)

    for foot, p_col in [(foot_b, pants_dark), (foot_f, pants_dark)]:
        _paint_stroke(canvas, (cx, hip_y), foot, 34.0 * scale, ink)
        _paint_stroke(canvas, (cx, hip_y), foot, 24.0 * scale, p_col)
        _paint_oval(canvas, foot[0] + 10.0 * scale * facing, foot[1] - 4.0 * scale, 24.0 * scale, 11.0 * scale, head_white)

    torso_cx = cx + lean * 0.4
    _paint_oval(canvas, torso_cx, (shoulder_y + hip_y) * 0.5 + 6.0 * scale, 66.0 * scale, 78.0 * scale, ink)
    _paint_oval(canvas, torso_cx, (shoulder_y + hip_y) * 0.5 + 6.0 * scale, 58.0 * scale, 70.0 * scale, hoodie_col)
    _paint_oval(canvas, torso_cx, shoulder_y + 2.0 * scale, 52.0 * scale, 24.0 * scale, accent_col)

    if action == "typing_scrolling":
        hand_l = (torso_cx - 28.0 * scale + math.sin(phase) * 14.0 * scale, shoulder_y + 62.0 * scale + math.cos(phase) * 8.0 * scale)
        hand_r = (torso_cx + 24.0 * scale + math.cos(phase) * 16.0 * scale, shoulder_y + 58.0 * scale + math.sin(phase) * 9.0 * scale)
        _fill_rect(canvas, torso_cx - 46.0 * scale, shoulder_y + 42.0 * scale, torso_cx + 36.0 * scale, shoulder_y + 84.0 * scale, (60.0, 66.0, 82.0))
    elif action == "reaching_gripping":
        reach_ext = (0.5 + 0.5 * math.sin(phase)) * 68.0 * scale
        hand_l = (torso_cx - 22.0 * scale, shoulder_y + 48.0 * scale)
        hand_r = (torso_cx + 42.0 * scale + reach_ext, shoulder_y + 18.0 * scale - reach_ext * 0.25)
    elif action == "gesturing_looking":
        wave_y = math.sin(phase) * 34.0 * scale
        hand_l = (torso_cx - 44.0 * scale, shoulder_y + 56.0 * scale)
        hand_r = (torso_cx + 54.0 * scale * facing, shoulder_y + 12.0 * scale + wave_y)
    else:
        arm_swing = math.cos(phase) * 48.0 * scale
        hand_l = (torso_cx - arm_swing * facing, shoulder_y + 64.0 * scale)
        hand_r = (torso_cx + arm_swing * facing, shoulder_y + 58.0 * scale)

    for hand in (hand_l, hand_r):
        _paint_stroke(canvas, (torso_cx, shoulder_y + 16.0 * scale), hand, 24.0 * scale, ink)
        _paint_stroke(canvas, (torso_cx, shoulder_y + 16.0 * scale), hand, 16.0 * scale, hoodie_col)
        _paint_disc(canvas, hand[0], hand[1], 13.0 * scale, head_white)

    head_cx = torso_cx + lean * 0.35
    _paint_disc(canvas, head_cx, head_y, head_r + 5.0 * scale, ink)
    _paint_disc(canvas, head_cx, head_y, head_r, head_white)

    eye_shift_x = math.sin(t_norm * math.pi * 4.0) * 10.0 * scale
    eye_y = head_y - 4.0 * scale
    for side in (-1.0, 1.0):
        ex = head_cx + side * 22.0 * scale + eye_shift_x
        _paint_oval(canvas, ex, eye_y, 7.5 * scale, 11.5 * scale, ink)
        brow_angle = 8.0 * scale if action in ("running", "jumping", "reaching_gripping") else -4.0 * scale
        _paint_stroke(
            canvas,
            (ex - 11.0 * scale, eye_y - 20.0 * scale),
            (ex + 11.0 * scale, eye_y - 20.0 * scale + brow_angle * side),
            4.0 * scale,
            ink,
        )

    mouth_open = abs(math.sin(phase)) * 10.0 * scale if action in ("running", "jumping", "gesturing_looking") else 3.0 * scale
    _paint_oval(canvas, head_cx + eye_shift_x * 0.5, head_y + 28.0 * scale, 14.0 * scale, max(2.5 * scale, mouth_open), ink)


def _render_active_frame(
    idx: int,
    t_norm: float,
    combined_text: str,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    h, w = yy.shape
    canvas = np.zeros((h, w, 3), dtype=np.float32)

    action = _detect_action(combined_text, idx)
    hoodie_palette = [
        (78.0, 168.0, 138.0),
        (218.0, 112.0, 64.0),
        (86.0, 134.0, 214.0),
        (198.0, 82.0, 146.0),
    ]
    accent_palette = [
        (255.0, 198.0, 56.0),
        (64.0, 224.0, 236.0),
        (255.0, 110.0, 148.0),
        (132.0, 232.0, 96.0),
    ]
    hoodie = hoodie_palette[idx % len(hoodie_palette)]
    accent = accent_palette[idx % len(accent_palette)]

    _draw_dynamic_backdrop(canvas, t_norm, action, idx, xx, yy)
    _draw_active_character(
        canvas,
        cx_base=w * 0.5,
        ground_y=h * 0.86,
        scale=1.65,
        t_norm=t_norm,
        action=action,
        hoodie_col=hoodie,
        accent_col=accent,
    )

    shaded = _cel_shade(canvas, levels=5)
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
            frame = _render_active_frame(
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
