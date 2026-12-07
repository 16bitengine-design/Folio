import os
from pathlib import Path
import re
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def generate_voiceover_and_words(
    text: str,
    audio_path: Path,
    voice: str | None = None,
    speed: float = 1.08,
    model_dir: Path = Path("models/kokoro"),
) -> list[dict]:
    selected_voice = voice or os.environ.get("KOKORO_VOICE", "am_michael")
    model_path = model_dir / "kokoro-v1.0.onnx"
    voices_path = model_dir / "voices-v1.0.bin"

    kokoro = Kokoro(str(model_path), str(voices_path))
    sentences = _split_sentences(text)

    audio_segments: list[np.ndarray] = []
    words_timeline: list[dict] = []
    current_time = 0.0
    sample_rate = 24000

    for sentence in sentences:
        samples, sr = kokoro.create(
            sentence,
            voice=selected_voice,
            speed=speed,
            lang="en-us",
        )
        sample_rate = sr
        seg_duration = len(samples) / float(sr)
        audio_segments.append(samples)

        tokens = [tok for tok in sentence.split() if tok.strip()]
        if tokens:
            weights = [max(1.5, len(re.sub(r"\W+", "", t)) * 0.8 + 1.5) for t in tokens]
            total_weight = sum(weights)
            cursor = current_time
            for tok, w in zip(tokens, weights):
                dur = seg_duration * (w / total_weight)
                words_timeline.append({
                    "word": tok,
                    "start": cursor,
                    "end": cursor + dur,
                })
                cursor += dur

        current_time += seg_duration

    full_audio = np.concatenate(audio_segments) if audio_segments else np.zeros(1, dtype=np.float32)
    wav_path = audio_path.with_suffix(".wav")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), full_audio, sample_rate)

    if audio_path != wav_path and audio_path.exists():
        audio_path.unlink()
    return words_timeline
