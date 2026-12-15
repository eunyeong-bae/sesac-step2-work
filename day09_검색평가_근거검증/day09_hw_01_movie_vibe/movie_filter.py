"""6단계: 질문에서 메타데이터 필터를 만들고, 거른 영화 안에서 의미 검색을 합니다.

이 폴더에서 실행합니다: uv run python movie_filter.py
"""

import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Literal, Optional

from pydantic import BaseModel, Field

from movie_answer import get_llm
from movie_docs import LANGUAGES, load_movies
from movie_store import get_store, search_semantic

NAME_THRESHOLD = 0.7  # 영어 철자가 이만큼 비슷하면 같은 사람으로 봅니다. 시험 질문의 결과를 보고 정한 값입니다

GENRES = sorted({genre for movie in load_movies() for genre in movie["genres"]})  # 데이터에 있는 장르 이름
PEOPLE = sorted({pair for movie in load_movies() for field in ("directors", "cast")
                 for pair in zip(movie[field], movie[field + "_original"])})  # (저장된 이름, 원래 표기)

# 질문에 이 낱말이 있으면 그 원어의 영화로 거릅니다. 한국어 -> "한국 영화", "한국어 영화". 영어는 "영"만 남으면 "영화"와 겹쳐 그대로 둡니다
LANGUAGE_WORDS = {code: name if code == "en" else name.removesuffix("어") for code, name in LANGUAGES.items()}


class Person(BaseModel):
    name: str = Field(description="질문에 적힌 사람 이름 그대로")
    english: str = Field(description="그 이름의 영어 철자. 모르면 소리대로 로마자로 적는다")


class Conditions(BaseModel):
    """질문에서 뽑은 영화 조건"""
    # 기본값을 주면 LLM 이 이름을 가끔 빠뜨려서, 이 칸만 반드시 채우게 합니다
    people: list[Person] = Field(description="질문에 적힌 감독이나 배우 이름. '~ 감독', '배우 ~', '~이 나오는'처럼 물었으면 모르는 이름이어도 반드시 적는다. 없으면 빈 목록")
    genres: list[Literal[tuple(GENRES)]] = Field(default_factory=list, description="질문이 장르로 직접 말한 것만. 없으면 빈 목록")
    months: list[int] = Field(default_factory=list, description="질문이 말한 개봉 월. 봄 3,4,5 여름 6,7,8 가을 9,10,11 겨울 12,1,2. 없으면 빈 목록")
    min_vote: Optional[float] = Field(default=None, description="평점 하한. 예: 8점 이상이면 8")
    max_vote: Optional[float] = Field(default=None, description="평점 상한. 예: 6점 이하면 6")


CONDITION_PROMPT = """질문에서 영화를 거를 조건을 뽑는다. 질문에 직접 적힌 조건만 뽑고 짐작하지 않는다.
영화 제목에 든 말이나 줄거리 설명은 조건이 아니다. 모든 영화가 2026년 개봉이므로 2026년은 조건이 아니다.
장르는 "공포 영화", "액션물"처럼 영화 종류로 말했을 때만 뽑는다. 사람 이름은 감독이나 배우로 물었을 때만 뽑고, 영화 제목은 사람으로 뽑지 않는다.

예시
- 엄마를 잃은 가족이 로봇과 싸우는 영화가 뭐야? → 조건 없음
- 타이타닉 감독 누구야? → 조건 없음
- 겨울에 개봉한 로맨스 영화 중 평점 7점 이상 → 로맨스, 12월 1월 2월, 평점 7 이상
- 마틴 스코세이지 감독의 영화 → 사람 마틴 스코세이지(Martin Scorsese)"""


def simplify(name):
    """이름을 비교하기 쉽게 소문자로 바꾸고 띄어쓰기, 문장 부호, 발음 기호를 뺍니다."""
    return "".join(letter for letter in unicodedata.normalize("NFKD", name.lower()) if letter.isalnum())


def match_person(name, english):
    """질문의 이름을 저장된 표기로 맞춥니다. 같은 이름이 없으면 영어 철자가 가장 비슷한 사람을 찾고, 그래도 없으면 None 입니다."""
    for stored, original in PEOPLE:
        if simplify(name) in (simplify(stored), simplify(original)):
            return stored
    scored = [(SequenceMatcher(None, simplify(english), simplify(original)).ratio(), stored) for stored, original in PEOPLE]
    score, stored = max(scored)
    return stored if score >= NAME_THRESHOLD else None


@lru_cache(maxsize=256)  # 같은 질문은 LLM 을 다시 부르지 않습니다. 9단계에서 네 설정이 같은 필터를 쓰게 됩니다
def make_filter(question):
    """질문의 조건으로 Chroma 필터를 만듭니다. 조건이 없거나 맞는 영화가 없으면 None 입니다."""
    found = get_llm().with_structured_output(Conditions).invoke([("system", CONDITION_PROMPT), ("human", question)])
    parts = []
    for person in found.people:
        stored = match_person(person.name, person.english)
        if stored:
            parts.append({"$or": [{"directors": {"$contains": stored}}, {"cast": {"$contains": stored}}]})
    for genre in found.genres:
        if genre in question:  # LLM 이 줄거리를 보고 짐작한 장르는 쓰지 않습니다
            parts.append({"genres": {"$contains": genre}})
    if found.months:
        parts.append({"release_month": {"$in": found.months}})
    for code, word in LANGUAGE_WORDS.items():
        if word + " 영화" in question or LANGUAGES[code] + " 영화" in question:  # 원어는 LLM 이 자주 틀려 낱말로 찾습니다
            parts.append({"original_language": code})
    if found.min_vote is not None:
        parts.append({"vote_average": {"$gte": found.min_vote}})
    if found.max_vote is not None:
        parts.append({"vote_average": {"$lte": found.max_vote}})

    if not parts:
        return None
    movie_filter = parts[0] if len(parts) == 1 else {"$and": parts}
    return movie_filter if count_movies(movie_filter) else None


def count_movies(movie_filter):
    """필터에 맞는 영화 수를 셉니다. None 이면 전체 영화 수입니다."""
    return len(get_store().get(where=movie_filter, include=[])["ids"])


def search_filtered(question, k=3):
    """질문의 조건으로 거른 영화 안에서 가까운 영화 k편을 (Document, 유사도) 목록으로 돌려줍니다."""
    return search_semantic(question, k=k, filter=make_filter(question))


if __name__ == "__main__":
    for question in ("카일 발다가 감독한 영화 알려 줘",           # 영어로만 저장된 감독을 한글로
                     "겨울에 개봉한 로맨스 영화 알려 줘",         # 계절과 장르
                     "평점 7점 이상인 한국 영화 알려 줘"):        # 원어와 평점
        movie_filter = make_filter(question)
        print("\n질문:", question)
        print("필터:", movie_filter, "| 맞는 영화 수:", count_movies(movie_filter))
        for doc, score in search_filtered(question):
            meta = doc.metadata
            print(f"  {score:.3f} {meta['title']} | 감독 {meta['directors']} | {meta['release_month']}월 | {meta['genres']} | {meta['original_language']} | 평점 {meta['vote_average']}")
