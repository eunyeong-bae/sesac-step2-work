"""7단계: 키워드 검색(BM25)과 의미 검색(Chroma)의 순위를 RRF 로 합칩니다.

이 폴더에서 실행합니다: uv run python movie_hybrid.py
"""

from functools import lru_cache

from kiwipiepy import Kiwi
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.runnables import RunnableLambda

from movie_docs import make_documents
from movie_filter import make_filter
from movie_store import get_store, search_semantic

CANDIDATES = 10  # 검색마다 이만큼 뽑아 순위를 합칩니다
KEEP_TAGS = ("NNG", "NNP", "SL", "SN")  # 일반 명사, 고유 명사, 영문("SF"), 숫자

kiwi = Kiwi()  # 형태소 분석기


def split_words(text):
    """글을 Kiwi 로 나눠 명사, 영문, 숫자만 돌려줍니다. 조사는 빠집니다."""
    return [token.form for token in kiwi.tokenize(text) if token.tag in KEEP_TAGS]


@lru_cache(maxsize=1)
def get_bm25():
    """영화 87편의 낱말로 BM25 검색기를 한 번만 만듭니다."""
    return BM25Retriever.from_documents(make_documents(), preprocess_func=split_words)


def search_keyword(question, k=3, filter=None):
    """질문의 낱말이 많이 나오는 영화 k편을 Document 목록으로 돌려줍니다. 겹치는 낱말이 없는 영화는 빼므로 k편보다 적을 수 있습니다."""
    bm25 = get_bm25()
    scores = bm25.vectorizer.get_scores(split_words(question))  # 흔한 낱말과 드문 낱말을 구별하게 전체 영화로 점수를 매깁니다
    ranked = sorted(zip(scores, bm25.docs), key=lambda pair: pair[0], reverse=True)
    allowed = set(get_store().get(where=filter, include=[])["ids"])  # 필터에 맞는 영화. None 이면 전체입니다
    return [doc for score, doc in ranked if score > 0 and str(doc.metadata["id"]) in allowed][:k]


def search_hybrid(question, k=3, filter=None):
    """키워드 검색과 의미 검색의 순위를 RRF 로 합쳐 상위 k편을 Document 목록으로 돌려줍니다. 필터는 두 검색에 모두 겁니다."""
    keyword = RunnableLambda(lambda text: search_keyword(text, k=CANDIDATES, filter=filter))
    semantic = RunnableLambda(lambda text: [doc for doc, _ in search_semantic(text, k=CANDIDATES, filter=filter)])
    ensemble = EnsembleRetriever(retrievers=[keyword, semantic],
                                 weights=[0.5, 0.5],  # 두 검색을 같은 비율로 봅니다
                                 c=60,                # 순위에 더하는 상수(기본값)
                                 id_key="id")         # 같은 영화를 metadata 의 id 로 알아봅니다
    return ensemble.invoke(question)[:k]


if __name__ == "__main__":
    from movie_eval import load_goldens

    def rank_of(documents, movie_id):
        """영화의 순위를 돌려줍니다. 후보에 없으면 "없음" 입니다."""
        ids = [doc.metadata["id"] for doc in documents]
        return f"{ids.index(movie_id) + 1}위" if movie_id in ids else "없음"

    goldens = {golden["id"]: golden for golden in load_goldens()}
    for golden_id in (12, 3, 17):  # 한글로 저장된 감독, 영어로만 저장된 감독, 줄거리
        golden = goldens[golden_id]
        question = golden["input"]
        print(f"\n질문 {golden_id}: {question}\n근거 영화: {golden['movie_titles']}")
        for label, movie_filter in (("필터 없음", None), ("필터 있음", make_filter(question))):
            if label == "필터 있음" and movie_filter is None:
                print("  [필터 있음] 뽑힌 조건이 없어 필터 없음과 같습니다")
                continue
            results = {"의미": [doc for doc, _ in search_semantic(question, k=CANDIDATES, filter=movie_filter)],
                       "키워드": search_keyword(question, k=CANDIDATES, filter=movie_filter),
                       "하이브리드": search_hybrid(question, k=CANDIDATES, filter=movie_filter)}
            for name, documents in results.items():
                ranks = ", ".join(rank_of(documents, movie_id) for movie_id in golden["movie_ids"])
                print(f"  [{label}] {name}: 근거 영화 {ranks} | 상위 3편 {[doc.metadata['title'] for doc in documents[:3]]}")
