import json
from pathlib import Path

TIDAL_CITY_OPENING = "Welcome to Tidal City, where everything seems to be abnormal."


def ensure_tidal_city_opening(narration: str) -> str:
    text = (narration or "").strip()
    if not text:
        return TIDAL_CITY_OPENING
    if text.lower().startswith("welcome to tidal city"):
        return text
    return f"{TIDAL_CITY_OPENING} {text}"


def _compile_beat_screenplay(idx: int, scene: dict) -> dict:
    """Produces a consistent, deterministic screenplay beat from scene metadata."""
    if isinstance(scene.get("screenplay"), dict):
        sp = dict(scene["screenplay"])
        sp.setdefault("slugline", scene.get("visual_prompt", "EXT. TIDAL CITY - NIGHT"))
        sp.setdefault("camera", "pan_right" if idx % 2 == 0 else "pan_left")
        sp.setdefault("props", [])
        sp.setdefault("characters", [])
        return sp

    text = f"{scene.get('visual_prompt', '')} {scene.get('quote_excerpt', '')}".lower()
    props: list[dict] = []
    characters: list[dict] = []

    if idx == 0 or "tidal city" in text:
        slugline = "EXT. TIDAL CITY HARBOR - NIGHT"
        props = [{"type": "tidal_city_sign"}, {"type": "harbor_skyline"}]
        characters = [
            {
                "name": "resident",
                "pose": "walking",
                "x_start": -70,
                "x_end": 1150,
                "y_ground": 1520,
                "scale": 1.35,
                "facing": 1.0,
            }
        ]
    elif "neighbor" in text or "across the street" in text:
        slugline = "INT. NEIGHBOR APARTMENT WINDOW - NIGHT"
        props = [{"type": "neighbor_window", "x": 180, "y": 380, "w": 720, "h": 920}]
        characters = [
            {
                "name": "neighbor",
                "pose": "staring",
                "x_start": 560,
                "x_end": 545,
                "y_ground": 1270,
                "scale": 2.1,
                "facing": -1.0,
                "gaze": "forward",
            }
        ]
    elif any(k in text for k in ("clock", "minute", "second", "countdown")):
        slugline = "INT. APARTMENT - NIGHT"
        props = [{"type": "clock", "x": 540, "y": 650, "r": 200}]
        if any(k in text for k in ("grip", "hands", "shak", "mug")):
            characters.append(
                {
                    "name": "protagonist",
                    "pose": "gripping",
                    "x_start": 540,
                    "x_end": 540,
                    "y_ground": 1540,
                    "scale": 1.35,
                    "facing": 1.0,
                    "gaze": "up",
                }
            )
    elif any(k in text for k in ("door", "hallway", "mirror", "glass", "sink", "bathroom")):
        slugline = "INT. HALLWAY & MIRROR - NIGHT"
        props = [{"type": "door_or_mirror", "x": 370, "y": 440, "w": 340, "h": 620}]
        pose = "gripping" if "sink" in text or "grip" in text else ("listening" if "footstep" in text or "listen" in text else "watching")
        gaze = "left" if "left" in text or "eyes" in text else "forward"
        characters.append(
            {
                "name": "protagonist",
                "pose": pose,
                "x_start": 540,
                "x_end": 540,
                "y_ground": 1520,
                "scale": 1.45,
                "facing": 1.0,
                "gaze": gaze,
            }
        )
    else:
        slugline = "EXT. TIDAL CITY AVENUE - NIGHT"
        props = [{"type": "street_avenue"}, {"type": "streetlamp", "x": 760, "y": 420}]
        direction = 1.0 if idx % 2 == 0 else -1.0
        characters.append(
            {
                "name": "walker",
                "pose": "walking",
                "x_start": -70 if direction > 0 else 1150,
                "x_end": 1150 if direction > 0 else -70,
                "y_ground": 1520,
                "scale": 1.35,
                "facing": direction,
            }
        )

    return {
        "slugline": slugline,
        "camera": "pan_right" if idx % 2 == 0 else "pan_left",
        "props": props,
        "characters": characters,
    }


def compile_story_screenplay(story: dict) -> dict:
    """Normalizes a story dict so every scene has a complete screenplay beat."""
    compiled = dict(story)
    compiled["narration"] = ensure_tidal_city_opening(compiled.get("narration", ""))

    raw_scenes = compiled.get("scenes") or []
    if not raw_scenes:
        raw_scenes = [
            {"quote_excerpt": "Welcome to Tidal City", "visual_prompt": "EXT. TIDAL CITY HARBOR - NIGHT"},
            {"quote_excerpt": compiled["narration"][:80], "visual_prompt": "EXT. TIDAL CITY AVENUE - NIGHT"},
        ]

    normalized_scenes = []
    for idx, scene in enumerate(raw_scenes):
        sc = dict(scene)
        sc["screenplay"] = _compile_beat_screenplay(idx, sc)
        normalized_scenes.append(sc)

    compiled["scenes"] = normalized_scenes
    return compiled


def load_used_ids_and_premises(history_path: Path) -> tuple[set[str], set[str]]:
    if not history_path.exists():
        return set(), set()
    entries = json.loads(history_path.read_text(encoding="utf-8"))
    used_ids = {str(item.get("script_id", "")) for item in entries if item.get("script_id")}
    used_premises = {
        str(item.get("premise", "")).strip().lower()
        for item in entries
        if item.get("premise")
    }
    return used_ids, used_premises


def get_next_story(scripts_path: Path, history_path: Path) -> dict:
    if not scripts_path.exists():
        raise FileNotFoundError(f"Missing script bank at {scripts_path}")

    scripts = json.loads(scripts_path.read_text(encoding="utf-8"))
    used_ids, used_premises = load_used_ids_and_premises(history_path)

    for idx, story in enumerate(scripts):
        script_id = str(story.get("id") or f"script_{idx:04d}")
        premise_key = str(story.get("premise", "")).strip().lower()
        if script_id not in used_ids and (not premise_key or premise_key not in used_premises):
            story_copy = dict(story)
            story_copy["id"] = script_id
            return compile_story_screenplay(story_copy)

    raise RuntimeError(
        "No unused scripts left in data/scripts.json. Generate a new batch and update the file."
    )


def save_history(history_path: Path, entry: dict) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    entries.append(entry)
    history_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        
