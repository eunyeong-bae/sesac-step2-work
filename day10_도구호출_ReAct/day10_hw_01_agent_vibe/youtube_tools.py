"""YouTube 영상 검색과 상세 조회 도구."""

import re
from pathlib import Path

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field

API_URL = "https://youtube.googleapis.com/youtube/v3"
WATCH_URL = "https://www.youtube.com/watch?v="
VIDEO_UNAVAILABLE = "이 ID로 볼 수 있는 영상을 찾지 못했어요. 영상 주소를 확인해 주세요."
INVALID_RESPONSE = "YouTube API 응답을 읽지 못했어요. 잠시 후 다시 시도해 주세요."
DURATION_PATTERN = re.compile(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?")


class VideoSearchInput(BaseModel):
    query: str = Field(description="찾고 싶은 YouTube 영상의 검색어")
    max_results: int = Field(default=3, ge=1, le=50, description="가져올 영상 개수")


class VideoDetailsInput(BaseModel):
    video_id: str = Field(description="검색 결과의 video_id 또는 시청 주소의 v 값 하나")


def _load_api_key() -> str:
    for folder in Path(__file__).resolve().parent.parents[:3]:
        env_file = folder / ".env"
        if env_file.is_file():
            key = (dotenv_values(env_file).get("YOUTUBE_API_KEY") or "").strip()
            if key:
                return key
    return ""


def _get_items(endpoint: str, params: dict) -> list[dict] | str:
    try:
        key = _load_api_key()
    except OSError:
        return "YouTube API 키 설정을 읽지 못했어요."
    if not key:
        return "YouTube API 키가 설정되어 있지 않아요."

    try:
        response = requests.get(
            f"{API_URL}/{endpoint}",
            params={**params, "key": key},
            timeout=10,
            allow_redirects=False,
        )
    except requests.RequestException:
        return "YouTube에 연결하지 못했어요. 잠시 후 다시 시도해 주세요."

    try:
        data = response.json()
    except ValueError:
        return INVALID_RESPONSE
    if not isinstance(data, dict):
        return INVALID_RESPONSE

    if not 200 <= response.status_code < 300:
        error = data.get("error")
        errors = error.get("errors") if isinstance(error, dict) else None
        reasons = []
        if isinstance(errors, list):
            reasons = [item.get("reason") for item in errors if isinstance(item, dict)]
        if "quotaExceeded" in reasons:
            return "YouTube API의 오늘 사용 한도에 도달했어요."
        if "videoNotFound" in reasons:
            return VIDEO_UNAVAILABLE
        return f"YouTube API가 요청을 처리하지 못했어요(HTTP {response.status_code})."

    items = data.get("items", [])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        return INVALID_RESPONSE
    return items


def _failure(message: str) -> dict:
    return {"ok": False, "message": message}


def _count(value: str | None) -> int | None:
    return int(value) if isinstance(value, str) and value.isdecimal() else None


def _format_duration(value: str | None) -> str | None:
    if not value:
        return None
    match = DURATION_PATTERN.fullmatch(value)
    if not match or not any(match.groups()):
        return None
    amounts = (int(group or 0) for group in match.groups())
    parts = [f"{amount}{unit}" for amount, unit in zip(amounts, ("일", "시간", "분", "초")) if amount]
    return " ".join(parts) or "0초"


@tool(args_schema=VideoSearchInput)
def search_youtube_videos(query: str, max_results: int = 3) -> dict:
    """검색어로 YouTube 영상을 찾고 제목, 채널, 영상 ID, 시청 주소를 돌려준다."""
    query = query.strip()
    if not query:
        return _failure("검색할 단어를 입력해 주세요.")

    items = _get_items(
        "search",
        {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": max_results,
            "fields": "items(id(videoId),snippet(title,channelTitle))",
        },
    )
    if isinstance(items, str):
        return _failure(items)
    if not items:
        return _failure("이 검색어로 찾은 영상이 없어요. 다른 검색어로 찾아볼 수 있어요.")

    videos = []
    for item in items:
        video_id = item.get("id", {}).get("videoId")
        if not video_id:
            continue
        snippet = item.get("snippet", {})
        videos.append(
            {
                "video_id": video_id,
                "title": snippet.get("title"),
                "channel": snippet.get("channelTitle"),
                "url": f"{WATCH_URL}{video_id}",
            }
        )
    return {"ok": True, "videos": videos} if videos else _failure(INVALID_RESPONSE)


@tool(args_schema=VideoDetailsInput)
def get_youtube_video_details(video_id: str) -> dict:
    """영상 ID 하나로 YouTube 영상의 조회수, 좋아요 수, 길이를 조회한다."""
    video_id = video_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
        return _failure("YouTube 영상 ID 하나를 입력해 주세요.")

    items = _get_items(
        "videos",
        {
            "part": "snippet,statistics,contentDetails",
            "id": video_id,
            "fields": "items(id,snippet(title),statistics(viewCount,likeCount),contentDetails(duration))",
        },
    )
    if isinstance(items, str):
        return _failure(items)
    if not items:
        return _failure(VIDEO_UNAVAILABLE)

    video = items[0]
    statistics = video.get("statistics", {})
    duration = video.get("contentDetails", {}).get("duration")
    return {
        "ok": True,
        "video": {
            "video_id": video_id,
            "title": video.get("snippet", {}).get("title"),
            "url": f"{WATCH_URL}{video_id}",
            "view_count": _count(statistics.get("viewCount")),
            "like_count": _count(statistics.get("likeCount")),
            "duration": _format_duration(duration),
        },
    }


search_youtube_videos.handle_validation_error = "검색어와 1개부터 50개 사이의 결과 개수를 입력해 주세요."
get_youtube_video_details.handle_validation_error = "YouTube 영상 ID 하나를 입력해 주세요."
