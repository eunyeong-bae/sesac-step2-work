"""9단계: 검색 설정 4개 가운데 하나로 영화를 찾고, 그 영화 정보만 보고 답합니다. 네 설정 모두 6단계 필터를 먼저 겁니다."""

from movie_answer import answer_grounded
from movie_filter import make_filter
from movie_hybrid import search_hybrid
from movie_rerank import rerank
from movie_store import search_semantic

CANDIDATES = 10  # 리랭킹 앞에 뽑는 후보 수
SETTINGS = ["기법 없음", "하이브리드만", "리랭킹만", "둘 다"]


def search_movies(question, setting, k=3):
    """질문의 조건으로 거른 뒤 setting 방법으로 찾은 영화 k편을 Document 목록으로 돌려줍니다."""
    if setting not in SETTINGS:
        raise ValueError(f"setting 은 {SETTINGS} 가운데 하나입니다.")
    movie_filter = make_filter(question)
    use_rerank = setting in ("리랭킹만", "둘 다")
    count = CANDIDATES if use_rerank else k  # 리랭킹을 하면 후보를 넉넉히 뽑습니다
    if setting in ("하이브리드만", "둘 다"):
        documents = search_hybrid(question, k=count, filter=movie_filter)
    else:
        documents = [doc for doc, _ in search_semantic(question, k=count, filter=movie_filter)]
    return [doc for doc, _ in rerank(question, documents, k=k)] if use_rerank else documents


def answer_with(question, setting):
    """setting 으로 찾은 영화만 보고 답합니다. {"answer": 답, "documents": 답의 근거로 준 영화 목록} 을 돌려줍니다."""
    documents = search_movies(question, setting)
    return {"answer": answer_grounded(question, documents), "documents": documents}


FINAL_SETTING = "하이브리드만"  # 설정 4개를 견줘 고른 검색 설정


def answer_movie(question):
    """고른 설정으로 찾아 답하는 최종 답 함수입니다. 10단계 화면이 부릅니다. 돌려주는 값은 answer_with 와 같습니다."""
    return answer_with(question, FINAL_SETTING)


if __name__ == "__main__":  # 실행: uv run python movie_search.py
    for question in ("카일 발다가 감독한 영화 알려 줘", "12월에 개봉한 SF 영화 알려 줘", "기생충 감독이 누구야?"):
        result = answer_movie(question)
        print("\n질문:", question)
        print("검색된 영화:", [doc.metadata["title"] for doc in result["documents"]])
        print("답:", result["answer"])
