"""8단계: 리랭커로 질문과 후보 영화를 한 편씩 짝지어 관련도 점수를 매기고 다시 정렬합니다.

이 폴더에서 실행합니다: uv run python movie_rerank.py
"""

from functools import lru_cache
from threading import Lock

from sentence_transformers import CrossEncoder

RERANK_MODEL = "dragonkue/bge-reranker-v2-m3-ko"

_lock = Lock()  # 여러 질문을 동시에 처리해도 모델은 한 번만 불러오고, 한 질문씩 점수를 매깁니다


@lru_cache(maxsize=1)
def get_reranker():
    """리랭커 모델을 처음 한 번만 불러옵니다."""
    return CrossEncoder(RERANK_MODEL, max_length=512)  # 질문과 영화 글을 합쳐 512토큰까지 읽습니다


def rerank(question, documents, k=3):
    """후보 Document 목록에서 질문과 관련도 점수가 높은 k편을 (Document, 점수) 목록으로 돌려줍니다."""
    if not documents:
        return []
    with _lock:
        scores = get_reranker().predict([(question, doc.page_content) for doc in documents])
    pairs = [(doc, float(score)) for doc, score in zip(documents, scores)]
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)[:k]


if __name__ == "__main__":
    from movie_eval import load_goldens
    from movie_store import search_semantic

    goldens = {golden["id"]: golden for golden in load_goldens()}
    for golden_id in (12, 34, 3):  # 순위가 오르는 감독 질문과 조건 질문, 후보에 근거 영화가 없는 질문
        golden = goldens[golden_id]
        question = golden["input"]
        candidates = [doc for doc, _ in search_semantic(question, k=10)]  # 리랭킹 효과만 보려고 필터 없이 뽑습니다
        print(f"\n질문 {golden_id}: {question}\n근거 영화: {golden['movie_titles']}")
        print("리랭킹 전 후보 10편:")
        for rank, doc in enumerate(candidates, start=1):
            print(f"  {rank}위 {doc.metadata['title']}{' <- 근거 영화' if doc.metadata['id'] in golden['movie_ids'] else ''}")
        print("리랭킹 뒤 상위 3편:")
        for rank, (doc, score) in enumerate(rerank(question, candidates), start=1):
            print(f"  {rank}위 {score:.4f} {doc.metadata['title']}{' <- 근거 영화' if doc.metadata['id'] in golden['movie_ids'] else ''}")
