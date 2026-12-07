from datetime import datetime, timezone
from pathlib import Path
from src.story_generator import get_next_story, save_history
from src.tts_and_captions import generate_voiceover_and_words
from src.visual_generator import generate_scene_images
from src.video_editor import render_vertical_video
from src.buffer_uploader import publish_to_tiktok_and_youtube


def main() -> None:
    work_dir = Path("build")
    scripts_path = Path("data/scripts.json")
    history_path = Path("data/history.json")
    audio_path = work_dir / "narration.wav"
    scenes_dir = work_dir / "scenes"
    output_mp4 = work_dir / "tidalfolio_short.mp4"

    story = get_next_story(scripts_path, history_path)
    if not story.get("scenes"):
        raise ValueError(f"Story '{story['id']}' has no scenes to render.")

    words = generate_voiceover_and_words(story["narration"], audio_path)
    image_paths = generate_scene_images(story["scenes"], scenes_dir)
    if not image_paths:
        raise RuntimeError(f"No scene clips were generated for story '{story['id']}'.")

    render_vertical_video(
        image_paths,
        words,
        audio_path,
        output_mp4,
        scenes=story["scenes"],
    )

    tags_str = " ".join(f"#{t.lstrip('#')}" for t in story.get("hashtags", []))
    caption = f"{story['title']} {tags_str}".strip()

    buffer_result = publish_to_tiktok_and_youtube(output_mp4, caption)

    save_history(
        history_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "script_id": story["id"],
            "premise": story.get("premise", ""),
            "title": story.get("title", ""),
            "buffer_asset_id": buffer_result.get("asset_id"),
            "tiktok_post_id": buffer_result.get("tiktok_post", {}).get("id"),
            "youtube_post_id": buffer_result.get("youtube_post", {}).get("id"),
        },
    )


if __name__ == "__main__":
    main()
    
