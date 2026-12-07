import json
from pathlib import Path

TIDAL_CITY_OPENING = "Welcome to Tidal City, where everything seems to be abnormal."


def ensure_tidal_city_opening(narration: str) -> str:
    text = (narration or "").strip()
    if not text:
        return TIDAL_CITY_OPENING
    lower = text.lower()
    if lower.startswith("welcome to tidal city"):
        return text
    return f"{TIDAL_CITY_OPENING} {text}"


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
            story_copy["narration"] = ensure_tidal_city_opening(story_copy.get("narration", ""))
            return story_copy

    raise RuntimeError(
        "No unused scripts left in data/scripts.json. Generate a new batch and update the file."
    )


def save_history(history_path: Path, entry: dict) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    entries.append(entry)
    history_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
