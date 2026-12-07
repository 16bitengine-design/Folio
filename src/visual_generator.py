import hashlib
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _rng_from_seed(seed_text: str) -> np.random.Generator:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def _draw_light_beam(
    img: Image.Image,
    origin: tuple[float, float],
    angle_deg: float,
    spread_deg: float,
    length: float,
    color: tuple[int, int, int],
    peak_alpha: int = 85,
) -> None:
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    ox, oy = origin
    a1 = math.radians(angle_deg - spread_deg / 2.0)
    a2 = math.radians(angle_deg + spread_deg / 2.0)

    steps = 18
    for s in range(steps):
        t0 = s / steps
        t1 = (s + 1) / steps
        r0 = length * t0
        r1 = length * t1
        alpha = int(peak_alpha * ((1.0 - t0) ** 1.4))
        if alpha <= 2:
            continue
        pts = [
            (ox + r0 * math.cos(a1), oy + r0 * math.sin(a1)),
            (ox + r1 * math.cos(a1), oy + r1 * math.sin(a1)),
            (ox + r1 * math.cos(a2), oy + r1 * math.sin(a2)),
            (ox + r0 * math.cos(a2), oy + r0 * math.sin(a2)),
        ]
        draw.polygon(pts, fill=(color[0], color[1], color[2], alpha))

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=28))
    merged = Image.alpha_composite(img.convert("RGBA"), overlay)
    img.paste(merged.convert("RGB"))


def _draw_clock_motif(
    draw: ImageDraw.Draw,
    cx: int,
    cy: int,
    radius: int,
    accent: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    draw.ellipse(
        [cx - radius - 14, cy - radius - 14, cx + radius + 14, cy + radius + 14],
        fill=(16, 18, 24),
        outline=(220, 224, 232),
        width=5,
    )
    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        fill=(24, 27, 36),
        outline=accent,
        width=3,
    )
    for i in range(12):
        ang = math.radians(i * 30 - 90)
        inner = radius * (0.76 if i % 3 == 0 else 0.85)
        outer = radius * 0.94
        x1, y1 = cx + inner * math.cos(ang), cy + inner * math.sin(ang)
        x2, y2 = cx + outer * math.cos(ang), cy + outer * math.sin(ang)
        draw.line(
            [(x1, y1), (x2, y2)],
            fill=(235, 238, 245),
            width=5 if i % 3 == 0 else 2,
        )

    h_ang = math.radians(float(rng.uniform(0, 360)))
    m_ang = math.radians(float(rng.uniform(0, 360)))
    draw.line(
        [(cx, cy), (cx + radius * 0.52 * math.cos(h_ang), cy + radius * 0.52 * math.sin(h_ang))],
        fill=(245, 245, 250),
        width=8,
    )
    draw.line(
        [(cx, cy), (cx + radius * 0.78 * math.cos(m_ang), cy + radius * 0.78 * math.sin(m_ang))],
        fill=accent,
        width=5,
    )
    draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=accent)


def _draw_doorway_or_window(
    draw: ImageDraw.Draw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    accent: tuple[int, int, int],
    is_window: bool,
) -> None:
    draw.rectangle(
        [x0 - 16, y0 - 16, x0 + w + 16, y0 + h + 16],
        fill=(12, 13, 18),
        outline=(210, 214, 224),
        width=4,
    )
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(32, 38, 52), outline=accent, width=3)
    if is_window:
        draw.line([(x0 + w // 2, y0), (x0 + w // 2, y0 + h)], fill=(14, 15, 20), width=8)
        draw.line([(x0, y0 + h // 2), (x0 + w, y0 + h // 2)], fill=(14, 15, 20), width=8)
    else:
        for step in range(1, 5):
            sy = y0 + int(h * step / 5)
            draw.line([(x0 + 24, sy), (x0 + w - 24, sy)], fill=(15, 17, 23), width=3)


def _draw_silhouette_figure(
    draw: ImageDraw.Draw,
    fx: int,
    fy: int,
    scale: float,
    fill: tuple[int, int, int],
) -> None:
    head_r = int(28 * scale)
    draw.ellipse([fx - head_r, fy - head_r * 2, fx + head_r, fy], fill=fill)
    torso_w = int(68 * scale)
    torso_h = int(150 * scale)
    draw.polygon(
        [
            (fx - torso_w // 2, fy + int(10 * scale)),
            (fx + torso_w // 2, fy + int(10 * scale)),
            (fx + int(torso_w * 0.65), fy + torso_h),
            (fx - int(torso_w * 0.65), fy + torso_h),
        ],
        fill=fill,
    )


def generate_scene_images(scenes: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    width, height = 1080, 1920

    palette = [
        (235, 64, 52),
        (245, 178, 42),
        (56, 198, 232),
        (196, 92, 245),
    ]

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    ny = yy / float(height)
    nx = xx / float(width)

    for idx, scene in enumerate(scenes):
        combined_text = f"{scene.get('visual_prompt', '')} {scene.get('quote_excerpt', '')}".lower()
        rng = _rng_from_seed(f"{idx}-{combined_text}")
        accent = palette[idx % len(palette)]

        base_r = 18 + 38 * ny + 22 * np.sin(nx * math.pi * 2.0 + idx)
        base_g = 20 + 30 * (1.0 - ny * 0.6) + 16 * np.cos(ny * math.pi * 3.0 - idx * 0.7)
        base_b = 32 + 48 * (1.0 - ny * 0.4) + 18 * np.sin((nx + ny) * math.pi * 2.0)

        vx = (nx - 0.5) * 2.0
        vy = (ny - 0.5) * 2.0
        vignette = np.clip(1.0 - 0.45 * (vx * vx + vy * vy), 0.35, 1.0)

        rgb = np.stack([base_r, base_g, base_b], axis=-1) * vignette[..., None]
        grain = rng.normal(0.0, 7.5, size=(height, width, 1)).astype(np.float32)
        img = Image.fromarray(np.clip(rgb + grain, 0, 255).astype(np.uint8), mode="RGB")

        origin_x = float(rng.uniform(0.2, 0.8)) * width
        origin_y = float(rng.uniform(0.12, 0.38)) * height
        beam_angle = float(rng.uniform(55.0, 125.0))
        _draw_light_beam(
            img,
            (origin_x, origin_y),
            beam_angle,
            spread_deg=38.0,
            length=1350.0,
            color=accent,
            peak_alpha=75,
        )

        draw = ImageDraw.Draw(img)

        horizon_y = int(height * float(rng.uniform(0.58, 0.72)))
        vanish_x = int(width * float(rng.uniform(0.32, 0.68)))

        num_blocks = int(rng.integers(5, 9))
        for b_idx in range(num_blocks):
            bx0 = int(b_idx * (width / num_blocks) - 20)
            bw = int(width / num_blocks + 35)
            bh = int(rng.uniform(260, 680))
            by0 = horizon_y - bh + int(rng.uniform(-80, 90))
            shade = int(rng.uniform(14, 28))
            draw.rectangle(
                [bx0, by0, bx0 + bw, horizon_y + 120],
                fill=(shade, shade + 2, shade + 8),
                outline=(8, 9, 13),
                width=3,
            )

            for wy in range(by0 + 35, min(horizon_y - 30, by0 + bh - 40), 68):
                for wx in range(bx0 + 24, bx0 + bw - 36, 56):
                    if rng.random() < 0.28:
                        win_col = accent if rng.random() < 0.35 else (235, 220, 165)
                        draw.rectangle([wx, wy, wx + 22, wy + 34], fill=win_col)

        draw.rectangle([0, horizon_y, width, height], fill=(12, 13, 19))
        for ray in range(-6, 7):
            end_x = vanish_x + ray * 260
            draw.line([(vanish_x, horizon_y), (end_x, height)], fill=(38, 42, 56), width=2)

        if "clock" in combined_text or "minute" in combined_text or "second" in combined_text:
            _draw_clock_motif(draw, width // 2, int(height * 0.34), 210, accent, rng)
        elif "door" in combined_text or "hallway" in combined_text:
            _draw_doorway_or_window(
                draw, width // 2 - 170, int(height * 0.24), 340, 640, accent, is_window=False
            )
        elif "window" in combined_text or "mirror" in combined_text or "glass" in combined_text:
            _draw_doorway_or_window(
                draw, width // 2 - 210, int(height * 0.23), 420, 560, accent, is_window=True
            )
        elif any(
            k in combined_text
            for k in ("lamp", "street", "avenue", "light")
        ):
            pole_x = int(width * float(rng.uniform(0.28, 0.72)))
            pole_top = int(height * 0.22)
            draw.line([(pole_x, horizon_y + 40), (pole_x, pole_top)], fill=(28, 30, 38), width=14)
            draw.line([(pole_x, pole_top), (pole_x + 95, pole_top + 24)], fill=(28, 30, 38), width=10)
            draw.ellipse([pole_x + 75, pole_top + 16, pole_x + 115, pole_top + 42], fill=accent)

        if any(
            k in combined_text
            for k in ("neighbor", "walker", "figure", "person", "sister", "grandfather", "eyes", "hand", "mug", "walk")
        ):
            fig_x = int(width * float(rng.uniform(0.26, 0.74)))
            fig_y = int(horizon_y + 160)
            _draw_silhouette_figure(draw, fig_x, fig_y, scale=1.25, fill=(10, 11, 16))

        rain_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(rain_overlay)
        for _ in range(140):
            rx = int(rng.integers(0, width))
            ry = int(rng.integers(0, height))
            rlen = int(rng.integers(28, 75))
            rdraw.line([(rx, ry), (rx - 8, ry + rlen)], fill=(210, 225, 245, 42), width=2)
        img = Image.alpha_composite(img.convert("RGBA"), rain_overlay).convert("RGB")

        final_draw = ImageDraw.Draw(img)
        final_draw.rectangle([24, 24, width - 24, height - 24], outline=(235, 238, 245), width=4)

        img = img.filter(ImageFilter.SMOOTH)
        img_path = out_dir / f"scene_{idx:02d}.png"
        img.save(img_path, format="PNG")
        image_paths.append(img_path)

    return image_paths
