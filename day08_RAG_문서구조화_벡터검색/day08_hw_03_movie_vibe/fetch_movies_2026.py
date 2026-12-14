"""TMDB에서 2026년 개봉 영화를 모아 outputs에 저장합니다."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


API_URL = "https://api.themoviedb.org/3/discover/movie"
OUTPUT_PATH = Path(__file__).resolve().parent / "outputs" / "movies_2026_ko.json"
MINIMUM_MOVIES = 30
MAX_PAGE = 500


def main():
    load_dotenv()
    token = os.getenv("TMDB_ACCESS_TOKEN")
    print(f"TMDB_ACCESS_TOKEN 설정 여부: {bool(token)}")

    if not token:
        print("8일차 폴더의 .env에 TMDB_ACCESS_TOKEN을 설정해 주세요.")
        return 1

    movies = []
    page = 1
    last_page = MAX_PAGE

    while page <= last_page and len(movies) < MINIMUM_MOVIES:
        try:
            response = requests.get(
                API_URL,
                headers={"Authorization": f"Bearer {token}"},
                params={
                    "primary_release_date.gte": "2026-01-01",
                    "primary_release_date.lte": "2026-12-31",
                    "language": "ko-KR",
                    "include_adult": "false",
                    "page": page,
                },
                timeout=30,
            )
        except requests.RequestException as error:
            print(f"TMDB 요청에 실패했습니다 ({type(error).__name__}).")
            return 1

        print(f"{page}페이지 응답 상태 코드: {response.status_code}")
        if not response.ok:
            print("요청이 성공하지 않아 결과 파일을 저장하지 않았습니다.")
            return 1

        try:
            data = response.json()
            results = data["results"]
            total_pages = data["total_pages"]
        except (ValueError, KeyError, TypeError):
            print("응답에서 영화 목록을 읽지 못해 결과 파일을 저장하지 않았습니다.")
            return 1

        if not isinstance(results, list) or not isinstance(total_pages, int):
            print("응답 형식이 예상과 달라 결과 파일을 저장하지 않았습니다.")
            return 1

        last_page = min(total_pages, MAX_PAGE)
        page_movies = []
        for movie in results:
            release_date = movie.get("release_date", "")
            overview = movie.get("overview", "")
            if (
                isinstance(release_date, str)
                and release_date.startswith("2026-")
                and isinstance(overview, str)
                and overview.strip()
            ):
                page_movies.append(movie)

        movies.extend(page_movies)
        print(f"현재까지 줄거리가 있는 2026년 영화: {len(movies)}편")
        page += 1

    if len(movies) < MINIMUM_MOVIES:
        print(
            f"조건을 만족하는 영화가 {len(movies)}편이라 "
            f"{MINIMUM_MOVIES}편에 미달합니다. 결과 파일을 저장하지 않았습니다."
        )
        return 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(movies, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    first_movie = movies[0]
    print(f"수집 완료: {len(movies)}편")
    print(
        "첫 영화: {} ({})".format(
            first_movie.get("title", "제목 없음"),
            first_movie.get("release_date", "개봉일 없음"),
        )
    )
    print(f"저장 위치: {OUTPUT_PATH.relative_to(Path(__file__).resolve().parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
