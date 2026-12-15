"""1단계: 영화 하나를 Document 하나로 만듭니다.

이 폴더에서 실행합니다: uv run python movie_docs.py
"""

import json
from pathlib import Path

from langchain_core.documents import Document

HERE = Path(__file__).resolve().parent  # 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다
MOVIES_PATH = HERE / "data" / "movies_2026.jsonl"

# 데이터에 있는 원어 코드 12개를 글에 쓸 한국어 이름으로 바꾸는 표
LANGUAGES = {"en": "영어", "ko": "한국어", "es": "스페인어", "ta": "타밀어", "hi": "힌디어", "sv": "스웨덴어",
             "ja": "일본어", "th": "태국어", "ro": "루마니아어", "zh": "중국어", "tl": "타갈로그어", "fr": "프랑스어"}

# metadata 에 그대로 옮길 필드. 검색 조건, 이름 맞추기, 화면 카드에 씁니다
METADATA_FIELDS = ["id", "title", "release_date", "genres", "directors", "directors_original", "cast", "cast_original",
                   "original_language", "vote_average", "runtime", "poster_path"]


def load_movies():
    """영화 데이터를 한 줄에 하나씩 읽어 딕셔너리 목록으로 돌려줍니다."""
    with open(MOVIES_PATH, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def with_original(name, original):
    """이름 뒤 괄호에 원래 표기를 붙입니다. 두 표기가 같으면 한 번만 씁니다."""
    return name if name == original else f"{name} ({original})"


def join_names(names, originals):
    """이름 목록을 원래 표기와 함께 쉼표로 잇습니다."""
    return ", ".join(with_original(name, original) for name, original in zip(names, originals))


def make_document(movie):
    """영화 하나를 Document 하나로 만듭니다."""
    page_content = "\n".join([
        f"제목: {with_original(movie['title'], movie['original_title'])}",
        f"개봉일: {movie['release_date']}",
        f"장르: {', '.join(movie['genres'])}",
        f"감독: {join_names(movie['directors'], movie['directors_original'])}",
        f"출연: {join_names(movie['cast'], movie['cast_original'])}",
        f"상영 시간: {movie['runtime']}분 / 평점: {movie['vote_average']:.1f} / 원어: {LANGUAGES[movie['original_language']]}",
        f"줄거리: {movie['overview']}",
    ])
    metadata = {field: movie[field] for field in METADATA_FIELDS}
    metadata["release_month"] = int(movie["release_date"][5:7])  # "2026-12-15" 의 12. 계절로 거를 때 씁니다
    return Document(page_content=page_content, metadata=metadata)


def make_documents():
    """모든 영화를 Document 로 만듭니다."""
    return [make_document(movie) for movie in load_movies()]


if __name__ == "__main__":
    movies = load_movies()
    documents = make_documents()
    print("영화 수:", len(movies), "Document 수:", len(documents))

    # 영어로만 저장된 감독이 있는 첫 영화(이름이 모두 ASCII 글자)
    sample = next(doc for doc in documents if any(name.isascii() for name in doc.metadata["directors"]))
    print("\n[page_content]")
    print(sample.page_content)
    print("\n[metadata]")
    print(json.dumps(sample.metadata, ensure_ascii=False, indent=2))
