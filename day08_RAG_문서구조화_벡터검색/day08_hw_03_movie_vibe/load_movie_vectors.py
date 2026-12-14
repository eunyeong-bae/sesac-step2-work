"""영화 Document를 Solar Embedding 2로 임베딩해 Chroma에 적재합니다."""

import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_upstage import UpstageEmbeddings


PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENTS_PATH = PROJECT_DIR / "outputs" / "movie_documents.json"
PERSIST_DIRECTORY = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "movies_2026"


def main():
    load_dotenv()
    records = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    documents = [
        Document(
            id=record["id"],
            page_content=record["page_content"],
            metadata=record["metadata"],
        )
        for record in records
    ]
    document_ids = [document.id for document in documents]

    embeddings = UpstageEmbeddings(model="solar-embedding-2")
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIRECTORY),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    store.add_documents(documents, ids=document_ids)
    stored_ids = store.get(include=[])["ids"]

    print("적재한 Document 수: {}편".format(len(documents)))
    print("Chroma 컬렉션의 현재 영화 수: {}편".format(len(stored_ids)))
    print("저장 위치: chroma_db/ ({})".format(COLLECTION_NAME))


if __name__ == "__main__":
    main()
