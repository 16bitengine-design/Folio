import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _rng_from_seed(seed_text: str) -> np.random.Generator:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def generate_scene_images(scenes: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    width, height = 576, 1024

    for idx, scene in enumerate(scenes):
        prompt_text = f"{idx}-{scene.get('visual_prompt', '')}-{scene.get('quote_excerpt', '')}"
        rng = _rng_from_seed(prompt_text)

        accents = [
            (220, 45, 55),
            (245, 175, 35),
            (55, 195, 220),
        ]
        accent = accents[idx % len(accents)]

        y_grid = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        x_grid = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

        r = (14 + 28 * y_grid + 14 * np.sin(x_grid * np.pi)).clip(0, 255)
        g = (16 + 24 * y_grid + 10 * np.cos(y_grid * np.pi * 2)).clip(0, 255)
        b = (24 + 34 * (1.0 - y_grid * 0.5)).clip(0, 255)

        cx = float(rng.uniform(0.25, 0.75)) * width
        cy = float(rng.uniform(0.25, 0.72)) * height
        radius = float(rng.uniform(160, 290))
        xx = np.arange(width, dtype=np.float32)[None, :]
        yy = np.arange(height, dtype=np.float32)[:, None]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        glow = np.exp(-(dist ** 2) / (2 * (radius ** 2)))

        r = (r + glow * accent[0] * 0.55).clip(0, 255)
        g = (g + glow * accent[1] * 0.45).clip(0, 255)
        b = (b + glow * accent[2] * 0.45).clip(0, 255)

        grain = rng.normal(0.0, 9.0, size=(height, width, 1)).astype(np.float32)
        rgb = np.stack([r, g, b], axis=-1) + grain
        img = Image.fromarray(rgb.clip(0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)

        for _ in range(int(rng.integers(3, 7))):
            x0 = int(rng.integers(-60, width - 80))
            y0 = int(rng.integers(80, height - 120))
            w_box = int(rng.integers(90, 280))
            h_box = int(rng.integers(120, 420))
            draw.rectangle(
                [x0, y0, x0 + w_box, y0 + h_box],
                fill=(10, 11, 15),
                outline=(5, 5, 7),
                width=4,
            )

        line_y = int(cy + rng.integers(-90, 90))
        draw.line(
            [(0, line_y), (width, int(line_y + rng.integers(-60, 60)))],
            fill=accent,
            width=5,
        )

        draw.rectangle([12, 12, width - 12, height - 12], outline=(230, 230, 235), width=3)

        img = img.filter(ImageFilter.SMOOTH)
        img_path = out_dir / f"scene_{idx:02d}.png"
        img.save(img_path, format="PNG")
        image_paths.append(img_path)

    return image_paths
