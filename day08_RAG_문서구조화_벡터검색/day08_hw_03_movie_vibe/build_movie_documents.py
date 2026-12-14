"""수집한 영화를 LangChain Document로 만들어 JSON에 저장합니다."""

import json
from pathlib import Path

from langchain_core.documents import Document


OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
MOVIES_PATH = OUTPUTS_DIR / "movies_2026_ko.json"
DOCUMENTS_PATH = OUTPUTS_DIR / "movie_documents.json"


def main():
    movies = json.loads(MOVIES_PATH.read_text(encoding="utf-8"))
    documents = []

    for movie in movies:
        release_date = movie["release_date"]
        metadata = {
            "tmdb_id": int(movie["id"]),
            "title": movie["title"],
            "release_date": release_date,
            "release_year": int(release_date[:4]),
            "release_month": int(release_date[5:7]),
            "genre_ids": [int(genre_id) for genre_id in movie["genre_ids"]],
            "vote_average": float(movie["vote_average"]),
            "vote_count": int(movie["vote_count"]),
            "popularity": float(movie["popularity"]),
        }
        document = Document(
            id=str(movie["id"]),
            page_content="제목: {}\n줄거리: {}".format(movie["title"], movie["overview"]),
            metadata=metadata,
        )
        documents.append(
            {
                "id": document.id,
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
        )

    DOCUMENTS_PATH.write_text(
        json.dumps(documents, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Document 수: {}편".format(len(documents)))
    print("저장 위치: outputs/movie_documents.json")


if __name__ == "__main__":
    main()
