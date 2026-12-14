"""Chroma에서 의미 검색과 metadata 필터 검색을 실행합니다."""

import json
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings


PROJECT_DIR = Path(__file__).resolve().parent
PERSIST_DIRECTORY = PROJECT_DIR / "chroma_db"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "search_results_abc.json"
COLLECTION_NAME = "movies_2026"
TOP_K = 3

MISSIONS = {
    "A": {
        "question": "우주나 미래를 배경으로 한 이야기",
        "filter": None,
    },
    "B": {
        "question": "긴장감 넘치는 영화",
        "filter": {"vote_average": {"$gte": 7}},
    },
    "C": {
        "question": "가을에 볼 만한 영화",
        "filter": {
            "$and": [
                {"release_month": {"$in": [9, 10, 11]}},
                {"vote_average": {"$gte": 7}},
                {"vote_count": {"$gte": 100}},
            ]
        },
    },
}


@lru_cache(maxsize=1)
def get_vector_store():
    """이미 적재한 영화 컬렉션을 엽니다."""
    load_dotenv()
    embeddings = UpstageEmbeddings(model="solar-embedding-2")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIRECTORY),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def search_movies(question, filter=None, k=TOP_K):
    """질문과 선택적 Chroma metadata 필터로 영화를 검색합니다."""
    if not question.strip():
        raise ValueError("검색 질문을 입력해 주세요.")
    return get_vector_store().similarity_search_with_score(
        question,
        k=k,
        filter=filter,
    )


def run_missions():
    """A, B, C 검색 결과를 JSON 파일로 저장합니다."""
    saved_results = {}

    for mission_id, mission in MISSIONS.items():
        matches = search_movies(
            mission["question"],
            filter=mission["filter"],
            k=TOP_K,
        )
        saved_results[mission_id] = {
            "question": mission["question"],
            "filter": mission["filter"],
            "top_k": TOP_K,
            "results": [
                {
                    "rank": rank,
                    "id": document.id,
                    "cosine_distance": float(distance),
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                }
                for rank, (document, distance) in enumerate(matches, start=1)
            ],
        }

    OUTPUT_PATH.write_text(
        json.dumps(saved_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for mission_id, mission_result in saved_results.items():
        print("미션 {}: {}편".format(mission_id, len(mission_result["results"])))
        for result in mission_result["results"]:
            print(
                "  {}. {} (거리 {:.4f})".format(
                    result["rank"],
                    result["metadata"]["title"],
                    result["cosine_distance"],
                )
            )
    print("저장 위치: outputs/search_results_abc.json")


if __name__ == "__main__":
    run_missions()
