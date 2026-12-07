# TidalFolio

Automated vertical short-form video pipeline and Buffer scheduler running on GitHub Actions.

## Architecture
- **Batch Script Bank (`data/scripts.json`):** Stores pre-generated "In this town..." stories and logs posted items in `data/history.json`.
- **Kokoro TTS (`src/tts_and_captions.py`):** Local open-weight neural male voiceover (`am_michael` by default) with word-level caption timing.
- **Noir Visual Generator (`src/visual_generator.py`):** Local `Pillow` + `NumPy` dark graphic novel / noir comic frame generator.
- **FFmpeg Vertical Renderer (`src/video_editor.py`):** Renders `1080x1920` MP4s with bold yellow single-word center captions.
- **Buffer Publisher (`src/buffer_uploader.py`):** Uploads videos and schedules posts to TikTok and YouTube channels via Buffer.

## Required GitHub Repository Secrets
Add these under **Settings -> Secrets and variables -> Actions**:
- `BUFFER_API_KEY`
- `BUFFER_ORG_ID`
- `BUFFER_TIKTOK_CHANNEL_ID`
- `BUFFER_YOUTUBE_CHANNEL_ID`
