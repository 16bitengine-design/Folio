from pathlib import Path
import re
import subprocess


def _escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\u2019")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _compute_scene_durations(
    num_scenes: int,
    total_duration: float,
    words: list[dict],
    scenes: list[dict] | None = None,
) -> list[float]:
    if num_scenes <= 1:
        return [max(0.5, total_duration)]

    default_dur = total_duration / num_scenes
    if not scenes or len(scenes) != num_scenes or not words:
        return [max(0.4, default_dur) for _ in range(num_scenes)]

    word_tokens = [_normalize_token(str(w.get("word", ""))) for w in words]
    cut_times: list[float] = [0.0]
    search_start = 1

    for idx in range(1, num_scenes):
        excerpt = str(scenes[idx].get("quote_excerpt", ""))
        ex_tokens = [t for t in (_normalize_token(tok) for tok in excerpt.split()) if t]
        matched_time: float | None = None

        if ex_tokens:
            first_tok = ex_tokens[0]
            for w_idx in range(search_start, len(word_tokens)):
                if word_tokens[w_idx] == first_tok:
                    matched_time = float(words[w_idx].get("start", idx * default_dur))
                    search_start = w_idx + 1
                    break

        fallback_time = idx * default_dur
        min_allowed = cut_times[-1] + 0.6
        max_allowed = max(min_allowed, total_duration - (num_scenes - idx) * 0.6)
        chosen = matched_time if matched_time is not None else fallback_time
        chosen = max(min_allowed, min(max_allowed, chosen))
        cut_times.append(chosen)

    cut_times.append(total_duration)
    durations = [max(0.4, cut_times[i + 1] - cut_times[i]) for i in range(num_scenes)]
    scale = total_duration / sum(durations)
    return [d * scale for d in durations]


def render_vertical_video(
    image_paths: list[Path],
    words: list[dict],
    audio_path: Path,
    output_path: Path,
    font_path: str = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    scenes: list[dict] | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_duration = (words[-1]["end"] + 0.6) if words else 30.0
    num_scenes = max(1, len(image_paths))
    scene_durations = _compute_scene_durations(num_scenes, total_duration, words, scenes)

    inputs = []
    filter_parts = []

    for i, (clip_or_img, scene_dur) in enumerate(zip(image_paths, scene_durations)):
        is_video = clip_or_img.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"}
        if is_video:
            inputs.extend(["-stream_loop", "-1", "-t", f"{scene_dur:.3f}", "-i", str(clip_or_img)])
            pan_x = -24 if i % 2 == 0 else 24
            filter_parts.append(
                f"[{i}:v]scale=1160:2040:force_original_aspect_ratio=increase,"
                f"crop=1080:1920:x='40+{pan_x}*(t/{max(0.1, scene_dur):.3f})':y='60',"
                f"fps=30,setsar=1[v{i}]"
            )
        else:
            inputs.extend(["-loop", "1", "-t", f"{scene_dur:.3f}", "-i", str(clip_or_img)])
            frames_per_scene = max(1, int(scene_dur * 30))
            zoom_expr = f"1+0.06*(on/{frames_per_scene})"
            pan_dir = -1 if i % 2 == 0 else 1
            x_expr = f"(iw-iw/zoom)*(0.5+{pan_dir}*0.08*(on/{frames_per_scene}))"
            y_expr = f"(ih-ih/zoom)*(0.48+0.04*(on/{frames_per_scene}))"
            filter_parts.append(
                f"[{i}:v]scale=1080:1920:force_original_aspect_ratio=increase,"
                f"crop=1080:1920,zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':"
                f"d={frames_per_scene}:s=1080x1920:fps=30,setsar=1[v{i}]"
            )

    concat_inputs = "".join(f"[v{i}]" for i in range(num_scenes))
    filter_parts.append(f"{concat_inputs}concat=n={num_scenes}:v=1:a=0[bg]")

    current_label = "[bg]"
    for idx, w in enumerate(words):
        clean_word = w["word"].strip()
        if not clean_word:
            continue
        start = max(0.0, w["start"])
        end = max(start + 0.08, w["end"])
        next_label = f"[c{idx}]"
        safe_word = _escape_drawtext(clean_word.upper())
        filter_parts.append(
            f"{current_label}drawtext=fontfile='{font_path}':text='{safe_word}':"
            f"fontcolor=white:fontsize=96:borderw=7:bordercolor=black:"
            f"shadowx=4:shadowy=4:shadowcolor=black@0.85:"
            f"x=(w-text_w)/2:y=(h-text_h)/2:"
            f"enable='between(t,{start:.3f},{end:.3f})'{next_label}"
        )
        current_label = next_label

    filter_complex = ";".join(filter_parts)
    cmd = [
        "ffmpeg",
        "-y",
        *inputs,
        "-i",
        str(audio_path),
        "-filter_complex",
        filter_complex,
        "-map",
        current_label,
        "-map",
        f"{num_scenes}:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path
