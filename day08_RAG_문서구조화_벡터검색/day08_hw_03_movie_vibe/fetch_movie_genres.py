"""TMDB 영화 장르 목록을 한국어로 가져와 outputs에 저장합니다."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


API_URL = "https://api.themoviedb.org/3/genre/movie/list"
OUTPUT_PATH = Path(__file__).resolve().parent / "outputs" / "movie_genres_ko.json"


def main():
    load_dotenv()
    token = os.getenv("TMDB_ACCESS_TOKEN")
    print(f"TMDB_ACCESS_TOKEN 설정 여부: {bool(token)}")

    if not token:
        print("8일차 폴더의 .env에 TMDB_ACCESS_TOKEN을 설정해 주세요.")
        return

    try:
        response = requests.get(
            API_URL,
            headers={"Authorization": f"Bearer {token}"},
            params={"language": "ko-KR"},
            timeout=30,
        )
    except requests.RequestException as error:
        print(f"TMDB 요청에 실패했습니다: {error}")
        return

    print(f"TMDB 응답 상태 코드: {response.status_code}")
    if not response.ok:
        print("요청이 성공하지 않아 장르 목록을 저장하지 않았습니다.")
        return

    try:
        genres = response.json()["genres"]
        genre_list = [{"id": genre["id"], "name": genre["name"]} for genre in genres]
    except (ValueError, KeyError, TypeError):
        print("응답에서 장르 목록을 읽지 못해 저장하지 않았습니다.")
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(genre_list, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("한국어 장르 이름:")
    for genre in genre_list:
        print(f"- {genre['name']}")
    print(f"저장 위치: {OUTPUT_PATH.relative_to(Path(__file__).resolve().parent)}")


if __name__ == "__main__":
    main()
