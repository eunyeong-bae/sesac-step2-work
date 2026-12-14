import json
from pathlib import Path

from langchain_chroma import Chroma

from embeddings import get_embeddings


BASE_DIR = Path(__file__).parent
CHROMA_PATH = BASE_DIR / "chroma_db"
OUTPUT_PATH = BASE_DIR / "outputs" / "search_results.jsonl"
COLLECTION_NAME = "youth_welfare_2026"
TOP_K = 3

EVALUATION_QUESTIONS = [
    (
        "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?",
        "고용지원",
    ),
    (
        "국민내일배움카드로 훈련을 받을 때 근로장려금 수급자는 훈련비를 최대 몇 퍼센트까지 지원받습니까?",
        "고용지원",
    ),
    (
        "창업기숙사 서울센터의 정원은 몇 명입니까?",
        "고용지원",
    ),
    (
        "해외일경험지원사업(WELL)으로 호주에 가면 국가별 지원금은 얼마입니까?",
        "고용지원",
    ),
    (
        "청년월세 지원으로 받을 수 있는 임대료 지원 한도는 모두 얼마입니까?",
        "주거대출",
    ),
]


def search_chunks(vector_store, question, section=None, k=TOP_K):
    metadata_filter = {"section": section} if section else None
    return vector_store.similarity_search_with_score(
        question,
        k=k,
        filter=metadata_filter,
    )


def main():
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_PATH),
    )
    output_records = []

    for question_number, (question, selected_section) in enumerate(
        EVALUATION_QUESTIONS, start=1
    ):
        search_modes = [
            ("필터 없음", None),
            ("절 필터", selected_section),
        ]
        for mode, section in search_modes:
            results = search_chunks(vector_store, question, section=section)
            if section and any(doc.metadata.get("section") != section for doc, _ in results):
                raise ValueError(f"{question_number}번 필터 결과에 다른 절이 포함됐습니다.")

            summary = []
            for rank, (document, distance) in enumerate(results, start=1):
                distance = float(distance)
                output_records.append(
                    {
                        "question_number": question_number,
                        "question": question,
                        "filter_mode": mode,
                        "section_filter": section,
                        "rank": rank,
                        "distance": distance,
                        "cosine_similarity": 1.0 - distance,
                        "page_content": document.page_content,
                        "metadata": document.metadata,
                    }
                )
                summary.append(
                    f"{rank}위: {document.metadata.get('page')}쪽 "
                    f"{document.metadata.get('section')} "
                    f"(거리 {distance:.4f})"
                )
            print(f"{question_number}번 {mode}: " + ", ".join(summary))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for record in output_records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"결과 수: {len(output_records)}")
    print(f"저장 위치: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
