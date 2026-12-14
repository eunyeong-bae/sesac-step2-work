import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from embeddings import get_embeddings


BASE_DIR = Path(__file__).parent
CHUNKS_PATH = BASE_DIR / "outputs" / "chunks.jsonl"
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "youth_welfare_2026"


def load_chunks():
    chunks = []
    for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        chunks.append(
            Document(
                page_content=record["page_content"],
                metadata=record["metadata"],
            )
        )
    return chunks


def chunk_ids(chunks):
    ids = [
        f"page-{chunk.metadata['page']}-element-{chunk.metadata['id']}"
        for chunk in chunks
    ]
    if len(ids) != len(set(ids)):
        raise ValueError("page와 id를 조합한 청크 ID가 중복됩니다.")
    return ids


def main():
    chunks = load_chunks()
    ids = chunk_ids(chunks)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_PATH),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    vector_store.add_documents(documents=chunks, ids=ids)
    stored_ids = vector_store.get(include=["metadatas"])["ids"]

    print(f"입력 청크 수: {len(chunks)}")
    print(f"Chroma 저장 수: {len(stored_ids)}")
    print(f"컬렉션: {COLLECTION_NAME}")
    print(f"저장 위치: {CHROMA_PATH}")


if __name__ == "__main__":
    main()
