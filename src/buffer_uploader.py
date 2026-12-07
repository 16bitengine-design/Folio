import base64
import os
from pathlib import Path
import requests

GRAPHQL_URL = "https://api.buffer.com"
UPLOAD_URL = "https://uploads.buffer.com/uploads"


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _graphql(api_key: str, query: str, variables: dict | None = None) -> dict:
    resp = requests.post(
        GRAPHQL_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={"query": query, "variables": variables or {}},
        timeout=60,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("errors"):
        raise RuntimeError(f"Buffer GraphQL error: {payload['errors']}")
    return payload["data"]


def upload_video_asset(api_key: str, org_id: str, video_path: Path) -> str:
    size = video_path.stat().st_size
    metadata = f"filename {_b64(video_path.name)},organizationId {_b64(org_id)}"

    create_resp = requests.post(
        UPLOAD_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Tus-Resumable": "1.0.0",
            "Upload-Length": str(size),
            "Upload-Metadata": metadata,
        },
        timeout=60,
    )
    create_resp.raise_for_status()
    location = create_resp.headers["Location"]
    patch_url = location if location.startswith("http") else f"https://uploads.buffer.com{location}"

    with open(video_path, "rb") as f:
        patch_resp = requests.patch(
            patch_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Tus-Resumable": "1.0.0",
                "Upload-Offset": "0",
                "Content-Type": "application/offset+octet-stream",
            },
            data=f,
            timeout=300,
        )
    patch_resp.raise_for_status()

    asset_id = patch_resp.headers.get("X-Asset-Id") or create_resp.headers.get("X-Asset-Id")
    if not asset_id and patch_resp.text:
        try:
            body = patch_resp.json()
            asset_id = body.get("id") or body.get("data", {}).get("id")
        except ValueError:
            pass

    if not asset_id:
        data = _graphql(
            api_key,
            """
            query RecentAssets($input: AssetsInput!) {
              assets(input: $input) {
                id
              }
            }
            """,
            {"input": {"organizationId": org_id, "first": 1}},
        )
        assets = data.get("assets") or []
        if not assets:
            raise RuntimeError("Uploaded video to Buffer but could not resolve asset ID.")
        asset_id = assets[0]["id"]

    return asset_id


def schedule_video_on_channel(
    api_key: str,
    channel_id: str,
    asset_id: str,
    text: str,
    due_at_iso: str | None = None,
) -> dict:
    mode = "customScheduled" if due_at_iso else "addToQueue"
    input_obj: dict = {
        "text": text,
        "channelId": channel_id,
        "schedulingType": "automatic",
        "mode": mode,
        "assets": {
            "videos": [{"id": asset_id}],
        },
    }
    if due_at_iso:
        input_obj["dueAt"] = due_at_iso

    query = """
    mutation CreatePost($input: CreatePostInput!) {
      createPost(input: $input) {
        ... on PostActionSuccess {
          post {
            id
            status
            dueAt
          }
        }
        ... on MutationError {
          message
        }
      }
    }
    """
    data = _graphql(api_key, query, {"input": input_obj})
    result = data["createPost"]
    if "message" in result:
        raise RuntimeError(f"Buffer createPost failed: {result['message']}")
    return result["post"]


def publish_to_tiktok_and_youtube(
    video_path: Path,
    caption: str,
    due_at_iso: str | None = None,
) -> dict:
    api_key = os.environ["BUFFER_API_KEY"]
    org_id = os.environ["BUFFER_ORG_ID"]
    tiktok_channel_id = os.environ["BUFFER_TIKTOK_CHANNEL_ID"]
    youtube_channel_id = os.environ["BUFFER_YOUTUBE_CHANNEL_ID"]

    asset_id = upload_video_asset(api_key, org_id, video_path)
    tt_post = schedule_video_on_channel(
        api_key, tiktok_channel_id, asset_id, caption, due_at_iso=due_at_iso
    )
    yt_post = schedule_video_on_channel(
        api_key, youtube_channel_id, asset_id, caption, due_at_iso=due_at_iso
    )
    return {
        "asset_id": asset_id,
        "tiktok_post": tt_post,
        "youtube_post": yt_post,
    }
