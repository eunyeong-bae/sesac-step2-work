"""2단계: 영화 Document 를 Chroma 에 적재하고 의미 검색을 합니다.

이 폴더에서 실행합니다: uv run python movie_store.py
"""

from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from movie_docs import make_documents

HERE = Path(__file__).resolve().parent  # 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다
CHROMA_DIR = HERE / "chroma_db"  # .gitignore 에 있어 GitHub 에 올라가지 않습니다
EMBEDDING_MODEL = "hotchpotch/bekko-embedding-v1-a25m"


@lru_cache(maxsize=1)  # 처음 한 번만 실행하고 다음부터는 만들어 둔 것을 돌려줍니다
def get_store():
    """임베딩 모델을 불러오고 chroma_db/ 의 벡터 DB 를 엽니다."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
                                       encode_kwargs={"normalize_embeddings": True})  # 벡터 길이를 1로 맞춤
    return Chroma(collection_name="movies",
                  embedding_function=embeddings,
                  persist_directory=str(CHROMA_DIR),
                  collection_configuration={"hnsw": {"space": "cosine"}})  # 코사인 유사도로 비교


def load_to_store():
    """Document 를 모두 적재하고 그 수를 돌려줍니다. 영화 id 가 저장 번호라 다시 적재하면 덮어씁니다."""
    documents = make_documents()
    get_store().add_documents(documents, ids=[str(doc.metadata["id"]) for doc in documents])
    return len(documents)


def search_semantic(question, k=3, filter=None):
    """질문과 가까운 영화 k편을 (Document, 유사도) 목록으로 돌려줍니다. 유사도는 1에 가까울수록 비슷합니다.

    filter 는 Chroma 필터입니다. 주면 조건에 맞는 영화 안에서만 찾습니다(6단계).
    """
    return get_store().similarity_search_with_relevance_scores(question, k=k, filter=filter)


if __name__ == "__main__":
    for turn in (1, 2):  # 두 번 적재해도 영화가 늘지 않는지 봅니다
        document_count = load_to_store()
        stored_count = len(get_store().get(include=[])["ids"])
        print(f"{turn}번째 적재 | Document 수: {document_count} 벡터 DB 의 영화 수: {stored_count}")

    question = "가게 지하에서 끝없이 이어지는 노란 방을 발견하는 무서운 영화"
    print("\n질문:", question)
    for rank, (doc, score) in enumerate(search_semantic(question), start=1):
        print(f"{rank}위 | 유사도 {score:.3f} | {doc.metadata['title']}")
