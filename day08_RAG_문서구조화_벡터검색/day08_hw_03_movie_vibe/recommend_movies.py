"""질문 조건을 추출하고 검색된 영화만 근거로 추천 답을 만듭니다."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field, model_validator

from search_movies import TOP_K, search_movies


PROJECT_DIR = Path(__file__).resolve().parent
GENRES_PATH = PROJECT_DIR / "outputs" / "movie_genres_ko.json"
FIRST_QUESTION = "가을에 개봉한 영화 중에 평점 7점 이상인 스릴러 추천해 줘"
EXTRACTION_ERROR = "질문 조건을 파악하지 못했습니다. 장르, 개봉 시기, 평점 조건을 조금 더 구체적으로 적어 주세요."
ANSWER_ERROR = "조건에 맞는 영화를 찾았습니다. 아래 추천 목록을 확인해 주세요."


class MovieSearchConditions(BaseModel):
    """질문에서 추출한 의미 검색어와 영화 필터 조건."""

    search_query: str = Field(description="줄거리의 의미 검색에 사용할 한국어 검색 문장")
    genre_names: list[str] = Field(
        default_factory=list,
        description="질문에서 명시한 한국어 장르명 목록",
    )
    genre_match: Literal["any", "all"] = Field(
        default="any",
        description="여러 장르 중 하나라도 포함되면 any, 모두 포함되어야 하면 all",
    )
    release_months: list[int] = Field(
        default_factory=list,
        description="질문에 나온 개봉 월 목록. 월 조건이 없으면 빈 목록",
    )
    vote_average_operator: Literal["gt", "gte"] | None = Field(
        default=None,
        description="평점 기준이 초과면 gt, 이상이면 gte. 조건이 없으면 null",
    )
    vote_average_value: float | None = Field(
        default=None,
        description="평점 기준값. 평점 조건이 없으면 null",
    )
    min_vote_count: int | None = Field(
        default=None,
        ge=0,
        description="최소 투표 수. 조건이 없으면 null",
    )

    @model_validator(mode="after")
    def validate_conditions(self):
        if any(month < 1 or month > 12 for month in self.release_months):
            raise ValueError("개봉 월은 1부터 12 사이여야 합니다.")
        if (self.vote_average_operator is None) != (self.vote_average_value is None):
            raise ValueError("평점 연산자와 기준값은 함께 지정해야 합니다.")
        if self.search_query and not self.search_query.strip():
            raise ValueError("의미 검색어는 공백일 수 없습니다.")
        return self


@lru_cache(maxsize=1)
def load_chat_model():
    """Upstage 채팅 모델을 한 번 만들어 재사용합니다."""
    load_dotenv()
    return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")


@lru_cache(maxsize=1)
def load_genres():
    """한국어 장르명과 TMDB 장르 ID의 매핑을 읽습니다."""
    genres = json.loads(GENRES_PATH.read_text(encoding="utf-8"))
    return {genre["name"]: int(genre["id"]) for genre in genres}


def _extract_conditions(question):
    genre_names = list(load_genres())
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """영화 검색을 위해 질문을 구조화한다.
`search_query`에는 줄거리 의미 검색에 적합한 짧은 한국어 문장을 쓴다.
장르는 제공된 장르명에서만 고르고, 질문에 없는 metadata 조건은 비운다.
여러 장르 중 하나라는 뜻이면 `genre_match`를 `any`, 모두 필요하면 `all`로 한다.
평점의 '이상'은 `gte`, '초과' 또는 '넘는'은 `gt`로 정확히 구분한다.
조건이 없어도 `search_query`는 비우지 않는다.

사용 가능한 장르명: {genre_names}""",
            ),
            ("human", "사용자 질문: {question}"),
        ]
    )
    structured_model = load_chat_model().with_structured_output(MovieSearchConditions)
    return (prompt | structured_model).invoke(
        {"question": question, "genre_names": ", ".join(genre_names)}
    )


def _genre_filter(genre_names, genre_match, genre_ids_by_name):
    unknown_genres = [name for name in genre_names if name not in genre_ids_by_name]
    if unknown_genres:
        raise ValueError("지원하지 않는 장르명: {}".format(", ".join(unknown_genres)))

    genre_conditions = [
        {"genre_ids": {"$contains": genre_ids_by_name[name]}}
        for name in genre_names
    ]
    if not genre_conditions:
        return None
    if len(genre_conditions) == 1:
        return genre_conditions[0]
    operator = "$or" if genre_match == "any" else "$and"
    return {operator: genre_conditions}


def _build_filter(conditions, genre_ids_by_name):
    clauses = []
    genre_clause = _genre_filter(
        conditions.genre_names,
        conditions.genre_match,
        genre_ids_by_name,
    )
    if genre_clause:
        clauses.append(genre_clause)

    if conditions.release_months:
        clauses.append({"release_month": {"$in": conditions.release_months}})

    if conditions.vote_average_operator is not None:
        operator = "$gt" if conditions.vote_average_operator == "gt" else "$gte"
        clauses.append(
            {"vote_average": {operator: conditions.vote_average_value}}
        )

    if conditions.min_vote_count is not None:
        clauses.append({"vote_count": {"$gte": conditions.min_vote_count}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _describe_conditions(conditions):
    descriptions = []
    if conditions.genre_names:
        joiner = " 또는 " if conditions.genre_match == "any" else " 그리고 "
        descriptions.append("장르: {}".format(joiner.join(conditions.genre_names)))
    if conditions.release_months:
        months = ", ".join(str(month) for month in conditions.release_months)
        descriptions.append("개봉 월: {}월".format(months))
    if conditions.vote_average_operator is not None:
        symbol = ">" if conditions.vote_average_operator == "gt" else "≥"
        descriptions.append(
            "평점 {} {}".format(symbol, conditions.vote_average_value)
        )
    if conditions.min_vote_count is not None:
        descriptions.append("투표 수 ≥ {}".format(conditions.min_vote_count))
    return descriptions


def _movie_context(document, distance, genre_names_by_id):
    metadata = document.metadata
    _, separator, overview = document.page_content.partition("\n줄거리: ")
    if not separator:
        overview = document.page_content
    return {
        "title": metadata["title"],
        "overview": overview,
        "release_date": metadata["release_date"],
        "genres": [
            genre_names_by_id[genre_id]
            for genre_id in metadata["genre_ids"]
            if genre_id in genre_names_by_id
        ],
        "vote_average": float(metadata["vote_average"]),
        "vote_count": int(metadata["vote_count"]),
        "similarity": 1.0 - float(distance),
    }


def _write_answer(question, conditions, applied_conditions, movies):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """너는 영화 추천 도우미다. 한국어로 두세 문장으로 답한다.
아래 검색된 영화만 근거로 사용하고, 영화 목록에 없는 제목이나 사실을 만들지 않는다.
조건에 맞는 영화가 없으면 없다고 답한다. 사용자의 취향에 맞는 이유는 줄거리와 장르에서 확인되는 내용만 설명한다.""",
            ),
            (
                "human",
                "질문: {question}\n검색어: {search_query}\n적용 조건: {conditions}\n검색된 영화: {movies}",
            ),
        ]
    )
    response = (prompt | load_chat_model()).invoke(
        {
            "question": question,
            "search_query": conditions.search_query,
            "conditions": json.dumps(applied_conditions, ensure_ascii=False),
            "movies": json.dumps(movies, ensure_ascii=False),
        }
    )
    return response.content.strip()


def _empty_response(answer, applied_conditions=None):
    return {
        "answer": answer,
        "applied_conditions": applied_conditions or [],
        "recommendations": [],
    }


def recommend_movie(question):
    """질문에서 조건을 뽑아 영화를 검색하고 추천 응답을 반환합니다."""
    if not question or not question.strip():
        return _empty_response("질문을 입력해 주세요.")

    try:
        conditions = _extract_conditions(question)
        genres_by_name = load_genres()
        genres_by_id = {genre_id: name for name, genre_id in genres_by_name.items()}
        filter = _build_filter(conditions, genres_by_name)
        applied_conditions = _describe_conditions(conditions)
    except Exception:
        return _empty_response(EXTRACTION_ERROR)

    search_query = conditions.search_query.strip() or question.strip()
    matches = search_movies(search_query, filter=filter, k=TOP_K)
    movies = [
        _movie_context(document, distance, genres_by_id)
        for document, distance in matches
    ]

    if not movies:
        return _empty_response("조건에 맞는 영화를 찾지 못했습니다.", applied_conditions)

    try:
        answer = _write_answer(question, conditions, applied_conditions, movies)
    except Exception:
        answer = ANSWER_ERROR

    return {
        "answer": answer,
        "applied_conditions": applied_conditions,
        "recommendations": movies,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            recommend_movie(FIRST_QUESTION),
            ensure_ascii=False,
            indent=2,
        )
    )
